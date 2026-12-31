// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    fs::{self, File, OpenOptions, TryLockError},
    future::Future,
    io,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, SystemTime},
};

use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::{
    ConfigStore, MimirSettings, json_io,
    provider_models::{ModelsDevProviders, convert_models_dev_providers},
};

const DEFAULT_MODELS_DEV_URL: &str = "https://models.dev/catalog.json";
const MODELS_DEV_URL_ENV: &str = "MIMIR_MODELS_URL";
const MODELS_DEV_PATH_ENV: &str = "MIMIR_MODELS_PATH";
const DISABLE_MODELS_FETCH_ENV: &str = "MIMIR_DISABLE_MODELS_FETCH";
const CACHE_TTL: Duration = Duration::from_mins(5);
const REFRESH_TIMEOUT: Duration = Duration::from_secs(10);
const LOCK_RETRY_INTERVAL: Duration = Duration::from_millis(25);

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ModelsDevCatalog {
    document: Arc<CatalogDocument>,
}

#[derive(Debug, PartialEq)]
struct CatalogDocument {
    value: Value,
    providers: ModelsDevProviders,
}

impl ModelsDevCatalog {
    fn parse(value: Value) -> Result<Self, String> {
        let root = value
            .as_object()
            .ok_or_else(|| "catalog root must be an object".to_string())?;
        let Some(providers) = root.get("providers").and_then(Value::as_object) else {
            return Err("catalog.providers must be an object".to_string());
        };
        let Some(models) = root.get("models").and_then(Value::as_object) else {
            return Err("catalog.models must be an object".to_string());
        };
        let providers = convert_models_dev_providers(providers, models);
        Ok(Self {
            document: Arc::new(CatalogDocument { value, providers }),
        })
    }

    pub(super) fn providers(&self) -> &Map<String, Value> {
        self.document.value["providers"]
            .as_object()
            .expect("validated catalog providers must remain an object")
    }

    pub(super) fn models(&self) -> &Map<String, Value> {
        self.document.value["models"]
            .as_object()
            .expect("validated catalog models must remain an object")
    }

    /// Call before models.json and discovery, which layer over these providers.
    pub(super) fn apply(
        &self,
        settings: &mut MimirSettings,
        warnings: &mut Vec<String>,
        label: &str,
    ) {
        self.document.providers.apply(label, settings, warnings);
    }
}

pub(super) fn load_models_dev_catalog(
    store: &ConfigStore,
    warnings: &mut Vec<String>,
) -> Option<ModelsDevCatalog> {
    let options = ModelsDevOptions::from_env(store.models_dev_cache_path());
    load_local_catalog(&options, warnings)
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelsDevCatalogSnapshot {
    catalog: ModelsDevCatalog,
    durability_warning: Option<String>,
}

impl ModelsDevCatalogSnapshot {
    pub(crate) fn apply(&self, settings: &mut MimirSettings, warnings: &mut Vec<String>) {
        self.catalog.apply(settings, warnings, "models.dev refresh");
        if let Some(warning) = &self.durability_warning {
            warnings.push(warning.clone());
        }
    }

    pub(crate) const fn catalog(&self) -> &ModelsDevCatalog {
        &self.catalog
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ModelsDevOptions {
    url: String,
    cache_path: PathBuf,
    disable_fetch: bool,
    ttl: Duration,
    timeout: Duration,
}

impl ModelsDevOptions {
    fn from_env(default_cache_path: PathBuf) -> Self {
        let url = std::env::var(MODELS_DEV_URL_ENV).ok().map_or_else(
            || DEFAULT_MODELS_DEV_URL.to_string(),
            |url| models_dev_catalog_url(&url),
        );
        let cache_path =
            std::env::var_os(MODELS_DEV_PATH_ENV).map_or(default_cache_path, PathBuf::from);
        Self {
            url,
            cache_path,
            disable_fetch: env_fetch_disabled(),
            ttl: CACHE_TTL,
            timeout: REFRESH_TIMEOUT,
        }
    }

    #[cfg(test)]
    pub(super) fn for_test(cache_path: PathBuf) -> Self {
        Self {
            url: DEFAULT_MODELS_DEV_URL.to_string(),
            cache_path,
            disable_fetch: false,
            ttl: CACHE_TTL,
            timeout: REFRESH_TIMEOUT,
        }
    }

    #[cfg(test)]
    pub(super) fn with_url(mut self, url: impl Into<String>) -> Self {
        self.url = url.into();
        self
    }

    #[cfg(test)]
    pub(super) const fn with_ttl(mut self, ttl: Duration) -> Self {
        self.ttl = ttl;
        self
    }
}

pub(crate) async fn refresh_models_dev_catalog(
    store: &ConfigStore,
    cancellation: &CancellationToken,
) -> Result<Option<ModelsDevCatalogSnapshot>, String> {
    let options = ModelsDevOptions::from_env(store.models_dev_cache_path());
    refresh_models_dev_catalog_with_fetch(&options, cancellation, |url| {
        let url = url.to_string();
        async move { fetch_models_dev_catalog(&url).await }
    })
    .await
}

pub(super) fn load_local_catalog(
    options: &ModelsDevOptions,
    warnings: &mut Vec<String>,
) -> Option<ModelsDevCatalog> {
    read_cached_catalog(&options.cache_path, warnings)
}

pub(super) async fn refresh_models_dev_catalog_with_fetch<F, Fut>(
    options: &ModelsDevOptions,
    cancellation: &CancellationToken,
    fetch: F,
) -> Result<Option<ModelsDevCatalogSnapshot>, String>
where
    F: FnOnce(&str) -> Fut,
    Fut: Future<Output = Result<String, String>>,
{
    if options.disable_fetch || cache_is_fresh(&options.cache_path, options.ttl) {
        return Ok(None);
    }
    let refresh = async {
        let _lock = acquire_cache_lock(&options.cache_path, cancellation).await?;
        if cache_is_fresh(&options.cache_path, options.ttl) {
            return Ok(None);
        }
        let text = fetch(&options.url).await?;
        let catalog = parse_catalog_text(&text)?;
        let durability_warning =
            json_io::write_atomic(&options.cache_path, &catalog.document.value).map_err(
                |error| {
                    format!(
                        "failed to write models.dev cache {}: {error}",
                        options.cache_path.display()
                    )
                },
            )?;
        Ok(Some(ModelsDevCatalogSnapshot {
            catalog,
            durability_warning,
        }))
    };

    tokio::select! {
        () = cancellation.cancelled() => Err("models.dev refresh cancelled".to_string()),
        result = tokio::time::timeout(options.timeout, refresh) => {
            result.map_err(|_| "models.dev refresh timed out".to_string())?
        }
    }
}

fn models_dev_catalog_url(source: &str) -> String {
    let source = source.trim();
    if Path::new(source)
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("json"))
    {
        source.to_string()
    } else {
        format!("{}/catalog.json", source.trim_end_matches('/'))
    }
}

fn env_fetch_disabled() -> bool {
    #[cfg(test)]
    if std::env::var_os("MIMIR_ENABLE_MODELS_FETCH_TEST").is_none() {
        return true;
    }

    std::env::var(DISABLE_MODELS_FETCH_ENV).is_ok_and(|value| {
        let value = value.trim();
        !value.is_empty() && value != "0" && !value.eq_ignore_ascii_case("false")
    })
}

fn cache_is_fresh(path: &Path, ttl: Duration) -> bool {
    fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .and_then(|modified| modified.elapsed().map_err(io::Error::other))
        .is_ok_and(|age| age < ttl)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CacheStamp {
    modified: SystemTime,
    len: u64,
}

impl CacheStamp {
    /// File times are coarse, so a same-length rewrite just after a read can keep its stamp.
    fn is_settled(self) -> bool {
        self.modified
            .elapsed()
            .is_ok_and(|age| age >= STAMP_SETTLE_TIME)
    }
}

/// Longer than the modification-time granularity of common filesystems.
const STAMP_SETTLE_TIME: Duration = Duration::from_secs(3);

/// Bounds the paths remembered when `MIMIR_MODELS_PATH` overrides or tests read more files.
const PARSED_CAPACITY: usize = 4;

/// Avoids reparsing an unchanged multi-megabyte file on every settings load.
static PARSED: Mutex<Vec<(PathBuf, CacheStamp, ModelsDevCatalog)>> = Mutex::new(Vec::new());

fn read_cached_catalog(path: &Path, warnings: &mut Vec<String>) -> Option<ModelsDevCatalog> {
    let stamp = match fs::metadata(path).and_then(|metadata| {
        Ok(CacheStamp {
            modified: metadata.modified()?,
            len: metadata.len(),
        })
    }) {
        Ok(stamp) => stamp,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return None,
        Err(error) => {
            warnings.push(format!(
                "failed to read models.dev cache {}: {error}",
                path.display()
            ));
            return None;
        }
    };
    let mut parsed = PARSED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((_, cached, catalog)) = parsed.iter().find(|(cached, _, _)| cached == path)
        && *cached == stamp
    {
        return Some(catalog.clone());
    }
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return None,
        Err(error) => {
            warnings.push(format!(
                "failed to read models.dev cache {}: {error}",
                path.display()
            ));
            return None;
        }
    };
    parsed.retain(|(cached, _, _)| cached != path);
    match parse_catalog_text(&text) {
        Ok(catalog) => {
            if stamp.is_settled() {
                if parsed.len() >= PARSED_CAPACITY {
                    parsed.remove(0);
                }
                parsed.push((path.to_path_buf(), stamp, catalog.clone()));
            }
            Some(catalog)
        }
        Err(error) => {
            warnings.push(format!(
                "failed to parse models.dev cache {}: {error}",
                path.display()
            ));
            None
        }
    }
}

fn parse_catalog_text(text: &str) -> Result<ModelsDevCatalog, String> {
    let value: Value = serde_json::from_str(text).map_err(|error| error.to_string())?;
    ModelsDevCatalog::parse(value)
}

async fn acquire_cache_lock(
    cache_path: &Path,
    cancellation: &CancellationToken,
) -> Result<File, String> {
    let lock_path = cache_path.with_extension("json.lock");
    if let Some(parent) = lock_path.parent() {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(|error| error.to_string())?;
    loop {
        match lock.try_lock() {
            Ok(()) => return Ok(lock),
            Err(TryLockError::WouldBlock) => {
                tokio::select! {
                    () = cancellation.cancelled() => {
                        return Err("models.dev refresh cancelled".to_string());
                    }
                    () = tokio::time::sleep(LOCK_RETRY_INTERVAL) => {}
                }
            }
            Err(TryLockError::Error(error)) => return Err(error.to_string()),
        }
    }
}

async fn fetch_models_dev_catalog(url: &str) -> Result<String, String> {
    let client = reqwest::Client::builder()
        .timeout(REFRESH_TIMEOUT)
        .user_agent("mimir/models.dev")
        .build()
        .map_err(|error| error.to_string())?;
    let response = client
        .get(url)
        .send()
        .await
        .map_err(|error| error.to_string())?
        .error_for_status()
        .map_err(|error| error.to_string())?;
    response.text().await.map_err(|error| error.to_string())
}
