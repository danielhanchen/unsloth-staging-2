// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{collections::HashMap, hash::BuildHasher, sync::Arc, time::Duration};

use mimir_provider::{
    DiscoveredModel,
    catalog::{CatalogModel, ModelProviderCatalog},
    registry::{
        ApiFormat, AuthStore, ModelRow, ProviderCredential, ProviderRegistry, ProviderSpec,
        ResolvedModel,
    },
};
use mimir_types::MimirError;

use tokio_util::sync::CancellationToken;

const MODEL_LIST_TIMEOUT: Duration = Duration::from_secs(10);
const LOCAL_CONTEXT_TIMEOUT: Duration = Duration::from_secs(2);
/// Windows retries a refused connection for seconds, which must not delay every start.
const LOOPBACK_CONNECT_TIMEOUT: Duration = Duration::from_millis(300);

#[derive(Debug, Clone, PartialEq)]
pub struct ConnectionDraft {
    provider: ProviderSpec,
    auth: AuthStore,
    models: ModelSource,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelSource {
    Known,
    /// Falls back to known models unless authentication failed.
    LiveOrKnown,
    /// Live only: it validates an endpoint the known models never reached.
    Live,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchedModels {
    pub models: Vec<DiscoveredModel>,
    pub live: bool,
}

#[derive(Clone)]
pub struct Connection {
    model: ConnectionModel,
}

#[derive(Clone)]
enum ConnectionModel {
    Native { resolved: Box<ResolvedModel> },
    Contributed { descriptor: Box<CatalogModel> },
}

impl std::fmt::Debug for Connection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Connection")
            .field("provider", &self.provider_id())
            .field("model", &self.model())
            .finish_non_exhaustive()
    }
}

impl PartialEq for Connection {
    fn eq(&self, other: &Self) -> bool {
        self.provider_id() == other.provider_id()
            && self.model() == other.model()
            && match (&self.model, &other.model) {
                (
                    ConnectionModel::Contributed {
                        descriptor: left, ..
                    },
                    ConnectionModel::Contributed {
                        descriptor: right, ..
                    },
                ) => left.generation == right.generation && left.model == right.model,
                (ConnectionModel::Native { .. }, ConnectionModel::Native { .. }) => true,
                _ => false,
            }
    }
}

impl ConnectionDraft {
    pub fn new(provider: ProviderSpec, auth: AuthStore) -> Self {
        Self {
            provider,
            auth,
            models: ModelSource::LiveOrKnown,
        }
    }

    pub fn use_cached_models(mut self) -> Self {
        self.models = ModelSource::Known;
        self
    }

    pub fn require_live_models(mut self) -> Self {
        self.models = ModelSource::Live;
        self
    }

    pub fn provider_id(&self) -> &str {
        &self.provider.id
    }

    pub fn provider(&self) -> &ProviderSpec {
        &self.provider
    }

    #[cfg(test)]
    pub fn with_model(&self, model: impl Into<String>) -> Result<Connection, String> {
        let model = model.into();
        let registry = ProviderRegistry::with_configured([self.provider.clone()]);
        let resolved = registry
            .resolve_model(&self.provider.id, &model, &self.auth)
            .map_err(|error| error.to_string())?;
        Ok(Connection::native(resolved))
    }

    pub fn status_label(&self) -> String {
        self.provider.name.clone()
    }
}

impl Connection {
    fn native(resolved: ResolvedModel) -> Self {
        Self {
            model: ConnectionModel::Native {
                resolved: Box::new(resolved),
            },
        }
    }

    fn contributed(descriptor: CatalogModel) -> Self {
        Self {
            model: ConnectionModel::Contributed {
                descriptor: Box::new(descriptor),
            },
        }
    }

    pub fn provider_id(&self) -> &str {
        match &self.model {
            ConnectionModel::Native { resolved, .. } => resolved.provider_id(),
            ConnectionModel::Contributed { descriptor, .. } => &descriptor.provider_id,
        }
    }

    pub fn model(&self) -> &str {
        match &self.model {
            ConnectionModel::Native { resolved, .. } => resolved.model_id(),
            ConnectionModel::Contributed { descriptor, .. } => &descriptor.model.id,
        }
    }

    /// What to call the model on screen. Studio's IDs for its local models are hashes.
    pub fn model_name(&self) -> &str {
        match &self.model {
            ConnectionModel::Contributed { descriptor }
                if self.provider_id() == crate::runtime::studio_local::PROVIDER =>
            {
                descriptor.model.name.as_deref().unwrap_or(self.model())
            }
            _ => self.model(),
        }
    }

    #[cfg(test)]
    pub fn resolved(&self) -> Option<&ResolvedModel> {
        match &self.model {
            ConnectionModel::Native { resolved, .. } => Some(resolved),
            ConnectionModel::Contributed { .. } => None,
        }
    }

    pub fn thinking_level_map(&self) -> Option<&mimir_provider::registry::ThinkingLevelMap> {
        match &self.model {
            ConnectionModel::Native { resolved, .. } => resolved.model.thinking_level_map.as_ref(),
            ConnectionModel::Contributed { descriptor, .. } => {
                descriptor.model.thinking_level_map.as_ref()
            }
        }
    }

    pub fn thinking_toggle(&self) -> bool {
        match &self.model {
            ConnectionModel::Native { resolved, .. } => resolved.model.thinking_toggle,
            ConnectionModel::Contributed { descriptor, .. } => descriptor.model.thinking_toggle,
        }
    }

    pub fn capabilities(&self) -> mimir_provider::ProviderCapabilities {
        match &self.model {
            ConnectionModel::Native { resolved, .. } => resolved.capabilities(),
            ConnectionModel::Contributed { descriptor, .. } => descriptor.model.capabilities,
        }
    }

    pub fn context_window(&self) -> u64 {
        match &self.model {
            ConnectionModel::Native { resolved, .. } => {
                resolved.context_window().unwrap_or_default()
            }
            ConnectionModel::Contributed { descriptor, .. } => {
                descriptor.model.context_window.unwrap_or_default()
            }
        }
    }

    pub fn max_output_tokens(&self) -> Option<u32> {
        match &self.model {
            ConnectionModel::Native { resolved, .. } => resolved.max_output_tokens(),
            ConnectionModel::Contributed { descriptor, .. } => descriptor.model.max_output_tokens,
        }
    }

    pub fn display_label(&self) -> String {
        format!("{}/{}", self.provider_id(), self.model())
    }

    /// A retired plugin descriptor must not turn into a same-named native model.
    pub(crate) fn native_selection(&self) -> Option<(&str, &str)> {
        if let ConnectionModel::Contributed { descriptor } = &self.model
            && !descriptor.owner.starts_with("native-session:")
        {
            return None;
        }
        Some((self.provider_id(), self.model()))
    }

    pub async fn register_native_if_missing(
        &self,
        catalog: &ModelProviderCatalog,
        owner: impl Into<String>,
    ) -> mimir_types::Result<Option<mimir_provider::catalog::ProviderRegistration>> {
        let qualified = self.display_label();
        if catalog.models().iter().any(|model| model.id == qualified) {
            return Ok(None);
        }
        if self.provider_id() == crate::runtime::studio_local::PROVIDER {
            return Err(MimirError::Provider(
                "This Studio local model is not available. Refresh models and try again.".into(),
            ));
        }
        let ConnectionModel::Native { resolved } = &self.model else {
            return Err(MimirError::Provider(format!(
                "selected model `{qualified}` is no longer registered"
            )));
        };
        let model = resolved.model_id().to_string();
        let descriptor = mimir_provider::catalog::ModelDescriptor {
            id: model.clone(),
            name: Some(model),
            context_window: resolved.context_window(),
            context_window_measured: resolved.model.context_window_measured,
            max_output_tokens: resolved.max_output_tokens(),
            capabilities: resolved.capabilities(),
            thinking_level_map: resolved.model.thinking_level_map.clone(),
            thinking_toggle: resolved.model.thinking_toggle,
            cache_hints: resolved.cache_hints,
        };
        let provider = Arc::from(ProviderRegistry::build_provider(resolved));
        catalog
            .register(
                owner,
                resolved.provider_id(),
                Arc::new(mimir_provider::catalog::NativeProviderFactory::from_models(
                    vec![(descriptor, provider)],
                )),
            )
            .await
            .map(Some)
    }

    pub fn model_supports_image_input(&self) -> bool {
        match &self.model {
            ConnectionModel::Native { resolved, .. } => resolved.supports_image_input(),
            ConnectionModel::Contributed { descriptor, .. } => descriptor.model.capabilities.vision,
        }
    }
}

pub fn registry_for_session(session_config: &crate::session::SessionConfig) -> ProviderRegistry {
    ProviderRegistry::with_configured(session_config.custom_providers.values().cloned())
}

pub(crate) fn provider_is_externally_registered(
    session_config: &crate::session::SessionConfig,
    provider_id: &str,
) -> bool {
    session_config
        .model_catalog
        .0
        .provider_owner(provider_id)
        .is_some_and(|owner| !owner.starts_with("native-session:"))
}

const PERPLEXITY_PROVIDER_ID: &str = "perplexity";

pub(crate) fn model_provider_is_enabled<S: BuildHasher>(
    provider_id: &str,
    credentials: &HashMap<String, ProviderCredential, S>,
) -> bool {
    provider_id != PERPLEXITY_PROVIDER_ID
        || credentials
            .get(provider_id)
            .is_some_and(ProviderCredential::has_auth_material)
}

/// Absence is valid when opening a session for non-model commands.
pub(crate) fn available_environment_connection_for_session(
    session_config: &crate::session::SessionConfig,
) -> Result<Option<Connection>, String> {
    available_environment_connection_with_auth(
        &registry_for_session(session_config),
        &AuthStore::environment(),
    )
}

fn available_environment_connection_with_auth(
    registry: &ProviderRegistry,
    auth: &AuthStore,
) -> Result<Option<Connection>, String> {
    let available = registry
        .available_providers(auth)
        .into_iter()
        .filter(|entry| entry.id != PERPLEXITY_PROVIDER_ID)
        .filter(|entry| environment_default_model(entry).is_some())
        .collect::<Vec<_>>();
    let Some(entry) = available
        .iter()
        .copied()
        .find(|entry| entry.requires_auth())
        .or_else(|| available.first().copied())
    else {
        return Ok(None);
    };
    let model = environment_default_model(entry)
        .ok_or_else(|| format!("No models registered for {}", entry.name))?;
    let resolved = registry
        .resolve_model(&entry.id, &model, auth)
        .map_err(|error| error.to_string())?;
    Ok(Some(Connection::native(resolved)))
}

pub fn saved_default_connection<S: BuildHasher>(
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, S>,
) -> mimir_types::Result<Option<Connection>> {
    let Some(provider_id) = session_config.default_provider.as_deref() else {
        return Ok(None);
    };
    let Some(model) = session_config.default_model.as_deref() else {
        return Ok(None);
    };

    connection_for_saved_model(provider_id, model, session_config, credentials).map(Some)
}

pub fn configured_summary_connection<S: BuildHasher>(
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, S>,
) -> (Option<Connection>, Option<String>) {
    let Some(summary_model) = &session_config.summary_model else {
        return (None, None);
    };
    let connection = match session_config.summary_default {
        crate::session::SummaryDefault::Inherit => connection_for_saved_model(
            &summary_model.provider,
            &summary_model.model,
            session_config,
            credentials,
        ),
        // Resolving a hidden or withdrawn model from disk would break the primary agent build.
        crate::session::SummaryDefault::Hosted(_) => session_config
            .model_catalog
            .0
            .model(&format!(
                "{}/{}",
                summary_model.provider, summary_model.model
            ))
            .map(Connection::contributed)
            .ok_or_else(|| MimirError::Provider("not in the session catalog".into())),
    };
    match connection {
        Ok(connection) => (Some(connection), None),
        Err(error) => (
            None,
            Some(format!(
                "summary model {}/{} unavailable; using active model: {error}",
                summary_model.provider, summary_model.model
            )),
        ),
    }
}

pub fn first_available_connection<S: BuildHasher>(
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, S>,
) -> Option<Connection> {
    let registry = registry_for_session(session_config);
    let auth = AuthStore::with_credentials(credentials);
    let mut rows = registry.available_model_rows(&auth);

    rows.retain(|row| {
        row.provider_id != crate::runtime::studio_local::PROVIDER
            && !provider_is_externally_registered(session_config, &row.provider_id)
            && model_provider_is_enabled(&row.provider_id, credentials)
    });
    rows.sort_by_key(|row| {
        (
            !row.is_default,
            row.provider_name.clone(),
            row.model_name
                .clone()
                .unwrap_or_else(|| row.model_id.clone()),
        )
    });
    for row in rows {
        if model_is_hidden(session_config, &row.provider_id, &row.model_id) {
            continue;
        }
        if let Ok(resolved) = registry.resolve_model(&row.provider_id, &row.model_id, &auth) {
            return Some(Connection::native(resolved));
        }
    }
    session_config
        .model_catalog
        .0
        .models()
        .into_iter()
        .find(|model| !model_is_hidden(session_config, &model.provider_id, &model.model.id))
        .map(Connection::contributed)
}

pub fn connection_for_saved_model<SAuth: BuildHasher>(
    provider_id: &str,
    model: &str,
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, SAuth>,
) -> mimir_types::Result<Connection> {
    let qualified = format!("{provider_id}/{model}");
    if let Some(descriptor) = session_config
        .model_catalog
        .0
        .models()
        .into_iter()
        .find(|candidate| candidate.id == qualified)
    {
        return Ok(Connection::contributed(descriptor));
    }
    if provider_is_externally_registered(session_config, provider_id) {
        return Err(MimirError::Provider(
            "selected external model is unavailable".into(),
        ));
    }
    let registry = registry_for_session(session_config);
    if provider_id == crate::runtime::studio_local::PROVIDER {
        return Err(MimirError::Provider(
            "Selected Studio local model is unavailable; refresh and explicitly retry.".into(),
        ));
    }
    let auth = AuthStore::with_credentials(credentials);
    registry
        .resolve_model(provider_id, model, &auth)
        .map(Connection::native)
}

type ProviderModels = Vec<(
    mimir_provider::catalog::ModelDescriptor,
    Arc<dyn mimir_provider::Provider>,
)>;

pub async fn prepare_session_catalog<SAuth: BuildHasher>(
    session_config: &mut crate::session::SessionConfig,
    runtime_catalog: ModelProviderCatalog,
    credentials: &HashMap<String, ProviderCredential, SAuth>,
    selected: Option<(&str, &str)>,
    studio: Option<&crate::runtime::studio_local::StudioLocal>,
) -> mimir_types::Result<Vec<mimir_provider::catalog::ProviderRegistration>> {
    let external_catalog = runtime_catalog.clone();
    if external_catalog
        .provider_owner(crate::runtime::studio_local::PROVIDER)
        .is_some()
    {
        return Err(MimirError::Provider(
            "Plugins cannot provide the Studio local provider.".into(),
        ));
    }
    let catalog = ModelProviderCatalog::scoped(runtime_catalog);
    let registry = registry_for_session(session_config);
    let mut auth = AuthStore::with_credentials(credentials);
    if let Some(provider) = registry.provider(crate::runtime::studio_local::PROVIDER) {
        studio
            .ok_or_else(|| {
                MimirError::Provider("Studio local models are not available here.".into())
            })?
            .authenticate_native(provider, &mut auth)
            .map_err(MimirError::Provider)?;
    }
    let mut providers: HashMap<String, ProviderModels> = HashMap::new();
    let mut rows = registry.available_model_rows(&auth);
    rows.retain(|row| {
        external_catalog.provider_owner(&row.provider_id).is_none()
            && model_provider_is_enabled(&row.provider_id, credentials)
            && !model_is_hidden(session_config, &row.provider_id, &row.model_id)
    });
    // Explicit selection requires valid local metadata and auth, not a reachable endpoint.
    if let Some((provider, model)) = selected
        && external_catalog.provider_owner(provider).is_none()
        && catalog.model(&format!("{provider}/{model}")).is_none()
        && !rows
            .iter()
            .any(|row| row.provider_id == provider && row.model_id == model)
        && let Some(row) = registry
            .model_rows()
            .into_iter()
            .find(|row| row.provider_id == provider && row.model_id == model)
    {
        rows.push(row);
    }
    for row in rows {
        let resolved = registry.resolve_model(&row.provider_id, &row.model_id, &auth)?;
        let capabilities = resolved.capabilities();
        let descriptor = mimir_provider::catalog::ModelDescriptor {
            id: row.model_id,
            name: row.model_name,
            context_window: resolved.context_window(),
            context_window_measured: resolved.model.context_window_measured,
            max_output_tokens: resolved.max_output_tokens(),
            capabilities,
            thinking_level_map: resolved.model.thinking_level_map.clone(),
            thinking_toggle: resolved.model.thinking_toggle,
            cache_hints: resolved.cache_hints,
        };
        providers.entry(row.provider_id).or_default().push((
            descriptor,
            Arc::from(ProviderRegistry::build_provider(&resolved)),
        ));
    }
    let mut registrations = Vec::new();
    for (provider_id, models) in providers {
        let native: Arc<dyn mimir_provider::catalog::ProviderFactory> = Arc::new(
            mimir_provider::catalog::NativeProviderFactory::from_models(models),
        );
        let factory = if provider_id == crate::runtime::studio_local::PROVIDER {
            studio
                .ok_or_else(|| {
                    MimirError::Provider("Studio local models are not available here.".into())
                })?
                .guard(
                    native,
                    session_config.id.clone(),
                    registry
                        .provider(&provider_id)
                        .expect("native provider resolved"),
                )
        } else {
            native
        };
        registrations.push(
            catalog
                .register(
                    format!("native-session:{}", session_config.id),
                    provider_id,
                    factory,
                )
                .await?,
        );
    }
    session_config.model_catalog.0 = catalog;
    Ok(registrations)
}

/// Probes unauthenticated endpoints synchronously, so it must not run on the UI thread.
pub fn selectable_model_rows<SAuth: BuildHasher>(
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, SAuth>,
) -> Vec<ModelRow> {
    model_rows(
        session_config,
        credentials,
        ProviderRegistry::available_model_rows,
    )
}

/// Does not probe endpoints; the model dialog verifies reachability in the background.
pub fn authenticated_model_rows<SAuth: BuildHasher>(
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, SAuth>,
) -> Vec<ModelRow> {
    model_rows(
        session_config,
        credentials,
        ProviderRegistry::authenticated_model_rows,
    )
}

fn model_rows<SAuth: BuildHasher>(
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, SAuth>,
    native_rows: fn(&ProviderRegistry, &AuthStore) -> Vec<ModelRow>,
) -> Vec<ModelRow> {
    let registry = registry_for_session(session_config);
    let auth = AuthStore::with_credentials(credentials);
    let native_provider_ids = registry
        .providers()
        .iter()
        .filter(|provider| !provider_is_externally_registered(session_config, &provider.id))
        .map(|provider| provider.id.as_str())
        .collect::<std::collections::HashSet<_>>();
    let mut rows = native_rows(&registry, &auth)
        .into_iter()
        .filter(|row| {
            !provider_is_externally_registered(session_config, &row.provider_id)
                && model_provider_is_enabled(&row.provider_id, credentials)
        })
        .collect::<Vec<_>>();
    // Only `prepare_session_catalog` can inject Studio's private key into the guarded factory.
    for row in registry
        .model_rows()
        .into_iter()
        .filter(|row| row.provider_id == crate::runtime::studio_local::PROVIDER)
    {
        if !rows.iter().any(|existing| {
            existing.provider_id == row.provider_id && existing.model_id == row.model_id
        }) {
            rows.push(row);
        }
    }
    rows.extend(
        session_config
            .model_catalog
            .0
            .models()
            .into_iter()
            .filter(|model| {
                !model.owner.starts_with("native-session:")
                    && !native_provider_ids.contains(model.provider_id.as_str())
            })
            .map(|model| ModelRow {
                provider_name: model.provider_display_name,
                provider_id: model.provider_id,
                model_id: model.model.id,
                model_name: model.model.name,
                api_format: ApiFormat::OpenAiChatCompletions,
                is_default: false,
            }),
    );
    rows
}

pub(crate) fn model_is_hidden(
    session_config: &crate::session::SessionConfig,
    provider_id: &str,
    model_id: &str,
) -> bool {
    session_config
        .hidden_models
        .get(provider_id)
        .is_some_and(|models| models.iter().any(|model| model == model_id))
}
pub async fn saved_default_connection_with_discovery<S: BuildHasher>(
    store: &crate::config::ConfigStore,
    session_config: &mut crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, S>,
    cancellation: &CancellationToken,
) -> mimir_types::Result<(Option<Connection>, Vec<String>)> {
    let has_saved_default =
        session_config.default_provider.is_some() && session_config.default_model.is_some();
    if has_saved_default {
        match saved_default_connection(session_config, credentials) {
            Ok(Some(connection)) => return Ok((Some(connection), Vec::new())),
            Err(error)
                if session_config.default_provider.as_deref()
                    == Some(crate::runtime::studio_local::PROVIDER) =>
            {
                return Err(error);
            }
            Err(error @ MimirError::Auth(_)) => return Err(error),
            _ => {}
        }
    } else if let Some(connection) = first_available_connection(session_config, credentials) {
        return Ok((Some(connection), Vec::new()));
    }

    let (settings, mut warnings) = match store.refresh_models_dev_catalog(cancellation).await {
        Ok(Some(snapshot)) => session_config.load_settings(store, Some(&snapshot)),
        Ok(None) => session_config.load_settings(store, None),
        Err(_) if cancellation.is_cancelled() => return Err(MimirError::Cancelled),
        Err(error) => {
            let (settings, mut warnings) = session_config.load_settings(store, None);
            warnings.push(format!("models.dev refresh failed: {error}"));
            (settings, warnings)
        }
    };
    session_config.apply_settings(settings);
    if has_saved_default {
        if let Ok(Some(connection)) = saved_default_connection(session_config, credentials) {
            return Ok((Some(connection), warnings));
        }
    } else {
        return Ok((
            first_available_connection(session_config, credentials),
            warnings,
        ));
    }

    let resolution_error = saved_default_connection(session_config, credentials)
        .and_then(|connection| {
            connection.ok_or_else(|| {
                MimirError::Config("saved provider and model must both be configured".into())
            })
        })
        .expect_err("saved default was checked before provider discovery");
    let provider_id = session_config
        .default_provider
        .as_deref()
        .expect("saved provider presence was checked");
    let registry = registry_for_session(session_config);
    let Some(provider) = registry.provider(provider_id).cloned() else {
        return Err(resolution_error);
    };
    if !supports_live_model_listing(provider.api_format) {
        return Err(resolution_error);
    }

    let draft = ConnectionDraft::new(provider.clone(), AuthStore::with_credentials(credentials));
    let models = bounded_list_provider_models(&draft, cancellation).await?;
    store.replace_discovered_provider_models(&provider, models)?;
    let (settings, refresh_warnings) = session_config.load_settings(store, None);
    session_config.apply_settings(settings);
    warnings.extend(refresh_warnings);
    saved_default_connection(session_config, credentials)
        .and_then(|connection| {
            connection.ok_or_else(|| {
                MimirError::Config("saved provider and model must both be configured".into())
            })
        })
        .map(|connection| (Some(connection), warnings))
}

/// Run before the session's catalog takes over the window; the notice means a local server left it unknown.
pub(crate) async fn read_selected_context_window(
    store: &crate::config::ConfigStore,
    session_config: &mut crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential>,
    selected: Option<(&str, &str)>,
) -> Option<String> {
    let saved = session_config
        .default_provider
        .as_deref()
        .zip(session_config.default_model.as_deref());
    let selection = selected
        .or(saved)
        .map(|(provider, model)| (provider.to_string(), model.to_string()));
    let (provider, model) = match selection {
        Some(selection) => selection,
        None if session_config
            .custom_providers
            .values()
            .any(|provider| is_local_server(&provider.base_url)) =>
        {
            let first = first_available_connection(session_config, credentials)?;
            (first.provider_id().to_string(), first.model().to_string())
        }
        None => return None,
    };
    read_local_context_window(store, session_config, credentials, &provider, &model).await
}

/// A server can restart with another window at any time, so a remembered answer is not enough.
async fn read_local_context_window(
    store: &crate::config::ConfigStore,
    session_config: &mut crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential>,
    provider_id: &str,
    model_id: &str,
) -> Option<String> {
    if provider_id == crate::runtime::studio_local::PROVIDER
        || provider_is_externally_registered(session_config, provider_id)
        || store.context_window_is_configured(provider_id, model_id)
    {
        return None;
    }
    let mut provider = registry_for_session(session_config)
        .provider(provider_id)?
        .clone();
    if !is_local_server(&provider.base_url) || !supports_live_model_listing(provider.api_format) {
        return None;
    }
    let listed = list_local_models(&provider, credentials).await;
    let failure = listed.as_ref().err().cloned();
    if let Ok(listed) = listed {
        let model = Arc::make_mut(&mut provider.models)
            .iter_mut()
            .find(|model| model.id == model_id)?;
        let wire_id = model.api_model_id.as_deref().unwrap_or(&model.id);
        let entry = listed_model(&listed, wire_id);
        let window = entry.and_then(|entry| entry.metadata.context_length);
        if entry.and_then(|entry| entry.metadata.thinking_switch) == Some(true)
            && !model.thinking_toggle
            && model.thinking_level_map.is_none()
        {
            session_config.thinking_switch = Some((provider_id.into(), model_id.into()));
            // Without a choice of the person the server's default holds.
            if session_config.thinking_chosen {
                enable_thinking_toggle(model);
            }
        }
        if window.is_some() || model.thinking_toggle {
            if window.is_some() {
                model.context_window = window;
                model.context_window_measured = true;
            }
            session_config
                .custom_providers
                .insert(provider_id.to_string(), provider.clone());
        }
        if window.is_some() {
            return None;
        }
    }
    let known = provider
        .model(model_id)
        .is_some_and(|model| model.context_window.is_some());
    (!known).then(|| {
        // A later turn asks again: see `ask_local_server`.
        if let Some(failure) = failure {
            let name = &provider.name;
            return super::advice::next_step(&failure, Some(&provider.base_url)).map_or_else(
                || format!("{name}: {failure}"),
                |step| format!("{name}: {step}"),
            );
        }
        format!(
            "{provider_id}/{model_id}: the server does not say how large its context window is, so long sessions are only compressed after it refuses a request. Set limit.context for this model in {}.",
            store.models_path().display()
        )
    })
}

/// Turns the thinking switch of a local server into the model's control, once
/// the person uses it.
pub(crate) fn use_thinking_switch(session_config: &mut crate::session::SessionConfig) {
    session_config.thinking_chosen = true;
    let Some((provider_id, model_id)) = session_config.thinking_switch.clone() else {
        return;
    };
    let Some(mut provider) = registry_for_session(session_config)
        .provider(&provider_id)
        .cloned()
    else {
        return;
    };
    for model in Arc::make_mut(&mut provider.models) {
        if model.id == model_id {
            enable_thinking_toggle(model);
        }
    }
    session_config
        .custom_providers
        .insert(provider_id, provider);
}

fn enable_thinking_toggle(model: &mut mimir_provider::registry::ModelSpec) {
    model.thinking_toggle = true;
    // Requests carry a thinking option only for a model that can think.
    model.capabilities.thinking = true;
}

fn listed_model<'a>(listed: &'a [DiscoveredModel], wire_id: &str) -> Option<&'a DiscoveredModel> {
    listed
        .iter()
        .find(|entry| entry.id == wire_id)
        // A llama-server lists its one model by file name and serves any name.
        .or_else(|| listed.first().filter(|_| listed.len() == 1))
}

async fn list_local_models(
    provider: &ProviderSpec,
    credentials: &HashMap<String, ProviderCredential>,
) -> Result<Vec<DiscoveredModel>, String> {
    if loopback_refuses(&provider.base_url).await {
        return Err("connection refused".into());
    }
    let draft = ConnectionDraft::new(provider.clone(), AuthStore::with_credentials(credentials));
    tokio::time::timeout(LOCAL_CONTEXT_TIMEOUT, list_provider_models(&draft))
        .await
        .map_err(|_| "the server does not answer in time".to_string())?
        .map_err(|error| error.to_string())
}

/// What a local server says when asked before a turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LocalServer {
    Loading,
    /// No answer; the turn itself reports that.
    Silent,
    /// Answered, or not a local server.
    Ready {
        window: Option<u64>,
    },
}

/// Asks the selected local server whether its model is loaded.
pub(crate) async fn ask_local_server(
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential>,
    provider_id: &str,
    model_id: &str,
) -> LocalServer {
    let registry = registry_for_session(session_config);
    let Some(provider) = registry.provider(provider_id).filter(|provider| {
        provider_id != crate::runtime::studio_local::PROVIDER
            && is_local_server(&provider.base_url)
            && supports_live_model_listing(provider.api_format)
    }) else {
        return LocalServer::Ready { window: None };
    };
    let wire_id = provider
        .model(model_id)
        .and_then(|model| model.api_model_id.as_deref())
        .unwrap_or(model_id);
    match list_local_models(provider, credentials).await {
        Ok(models) => LocalServer::Ready {
            window: listed_model(&models, wire_id).and_then(|entry| entry.metadata.context_length),
        },
        Err(error) if super::advice::is_loading(&error) => LocalServer::Loading,
        Err(_) => LocalServer::Silent,
    }
}

/// Whether `base_url` names this machine or its private network.
pub(crate) fn is_local_server(base_url: &str) -> bool {
    url::Url::parse(base_url).is_ok_and(|url| match url.host() {
        Some(url::Host::Ipv4(ip)) => ip.is_loopback() || ip.is_private(),
        Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
        Some(url::Host::Domain(name)) => name.eq_ignore_ascii_case("localhost"),
        None => false,
    })
}

async fn loopback_refuses(base_url: &str) -> bool {
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

    let Ok(url) = url::Url::parse(base_url) else {
        return false;
    };
    let addresses: Vec<IpAddr> = match url.host() {
        Some(url::Host::Ipv4(ip)) if ip.is_loopback() => vec![ip.into()],
        Some(url::Host::Ipv6(ip)) if ip.is_loopback() => vec![ip.into()],
        Some(url::Host::Domain(name)) if name.eq_ignore_ascii_case("localhost") => {
            vec![Ipv4Addr::LOCALHOST.into(), Ipv6Addr::LOCALHOST.into()]
        }
        _ => return false,
    };
    let port = url.port_or_known_default().unwrap_or(80);
    let connects = addresses
        .into_iter()
        .map(|ip| Box::pin(tokio::net::TcpStream::connect((ip, port))));
    !matches!(
        tokio::time::timeout(
            LOOPBACK_CONNECT_TIMEOUT,
            futures::future::select_ok(connects)
        )
        .await,
        Ok(Ok(_))
    )
}

fn environment_default_model(entry: &ProviderSpec) -> Option<String> {
    let default_model = entry.default_model.trim();
    if !default_model.is_empty() && entry.model(default_model).is_some() {
        return Some(default_model.to_string());
    }
    entry.models.first().map(|model| model.id.clone())
}

pub async fn fetch_models_detailed(draft: ConnectionDraft) -> Result<FetchedModels, String> {
    if draft.models != ModelSource::Known && supports_live_model_listing(draft.provider.api_format)
    {
        match bounded_list_provider_models(&draft, &CancellationToken::new()).await {
            Ok(models) => return Ok(FetchedModels { models, live: true }),
            Err(error) if is_auth_error(&error) || draft.models == ModelSource::Live => {
                return Err(super::advice::setup_error(
                    &error.to_string(),
                    &draft.provider.base_url,
                )
                .unwrap_or_else(|| {
                    format!(
                        "Could not list models from {}: {error}",
                        draft.provider.name
                    )
                }));
            }
            Err(_) => {}
        }
    }

    let models = registry_model_rows(&draft.provider);
    if models.is_empty() {
        Err(format!("No models registered for {}", draft.provider.name))
    } else {
        Ok(FetchedModels {
            models: models
                .into_iter()
                .map(|id| DiscoveredModel {
                    id,
                    metadata: mimir_provider::DiscoveredModelMetadata::default(),
                })
                .collect(),
            live: false,
        })
    }
}

pub async fn fetch_listed_models_cancellable(
    draft: ConnectionDraft,
    cancellation: &CancellationToken,
) -> Result<Vec<DiscoveredModel>, String> {
    if !supports_live_model_listing(draft.provider.api_format) {
        return Err(format!(
            "{} does not support live model listing",
            draft.provider.name
        ));
    }
    bounded_list_provider_models(&draft, cancellation)
        .await
        .map_err(|error| error.to_string())
}

async fn bounded_list_provider_models(
    draft: &ConnectionDraft,
    cancellation: &CancellationToken,
) -> mimir_types::Result<Vec<DiscoveredModel>> {
    tokio::select! {
        () = cancellation.cancelled() => Err(MimirError::Cancelled),
        result = tokio::time::timeout(MODEL_LIST_TIMEOUT, list_provider_models(draft)) => {
            result.map_err(|_| MimirError::Config("provider model listing timed out".to_string()))?
        }
    }
}

async fn list_provider_models(
    draft: &ConnectionDraft,
) -> mimir_types::Result<Vec<DiscoveredModel>> {
    let mut provider = draft.provider.clone();
    // OpenAI Responses endpoints share the chat-completions `/models` listing.
    if provider.api_format == ApiFormat::OpenAiResponses {
        provider.api_format = ApiFormat::OpenAiChatCompletions;
    }
    let listing = ProviderRegistry::build_provider_for_listing(&provider, &draft.auth)?;
    listing.list_models().await
}

pub(crate) const fn supports_live_model_listing(api_format: ApiFormat) -> bool {
    matches!(
        api_format,
        ApiFormat::OpenAiChatCompletions | ApiFormat::OpenAiResponses | ApiFormat::ChatGptResponses
    )
}

fn registry_model_rows(provider: &ProviderSpec) -> Vec<String> {
    normalize_models(provider.models.iter().map(|model| model.id.clone()))
}

fn normalize_models(models: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut models = models
        .into_iter()
        .map(|model| model.trim().to_string())
        .filter(|model| !model.is_empty())
        .collect::<Vec<_>>();
    models.sort();
    models.dedup();
    models
}

fn is_auth_error(error: &MimirError) -> bool {
    matches!(
        error,
        MimirError::Auth(_)
            | MimirError::ProviderStatus {
                status: 401 | 403,
                ..
            }
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{config::ConfigStore, session::SessionConfig};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[test]
    fn only_servers_on_this_machine_or_network_are_local() {
        for (url, local) in [
            ("http://127.0.0.1:8080/v1", true),
            ("http://localhost:11434/v1", true),
            ("http://[::1]:8080/v1", true),
            ("http://192.168.1.20:8000/v1", true),
            ("https://api.example.com/v1", false),
            ("http://localhost.example.com/v1", false),
            ("http://8.8.8.8/v1", false),
            ("", false),
        ] {
            assert_eq!(is_local_server(url), local, "{url}");
        }
    }

    #[tokio::test]
    async fn a_stopped_local_server_does_not_hold_up_the_start() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        for host in ["127.0.0.1", "localhost"] {
            assert!(!loopback_refuses(&format!("http://{host}:{port}/v1")).await);
        }
        assert!(!loopback_refuses("http://192.168.1.20:8000/v1").await);
        drop(listener);

        let tempdir = tempfile::tempdir().unwrap();
        let store = ConfigStore::from_agent_dir(tempdir.path());
        for host in ["127.0.0.1", "localhost"] {
            std::fs::write(
                store.models_path(),
                serde_json::json!({"providers": {"local": {
                    "baseUrl": format!("http://{host}:{port}/v1"),
                    "api": "openai-chat-completions", "auth": "none", "models": {"m": {}}
                }}})
                .to_string(),
            )
            .unwrap();
            let mut session = SessionConfig::with_id(tempdir.path(), "stopped-server");
            session.apply_settings(store.load_global_settings().0);
            let started = std::time::Instant::now();
            let told =
                read_local_context_window(&store, &mut session, &HashMap::new(), "local", "m")
                    .await;
            assert!(told.is_some());
            assert!(started.elapsed() < Duration::from_secs(1), "{host}");
        }
    }

    async fn serve(entry: &'static str) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let mut request = [0_u8; 2048];
                let read = stream.read(&mut request).await.unwrap_or(0);
                let request = String::from_utf8_lossy(&request[..read]).into_owned();
                let body = if request.starts_with("GET /props ") {
                    r#"{"default_generation_settings":{"n_ctx":16384},"total_slots":4}"#.to_string()
                } else {
                    format!(r#"{{"data":[{entry}]}}"#)
                };
                let _ = stream
                    .write_all(
                        format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        )
                        .as_bytes(),
                    )
                    .await;
            }
        });
        format!("http://{address}/v1")
    }

    #[tokio::test]
    async fn a_local_servers_context_window_is_read_unless_configured() {
        for (entry, limit, window, notice) in [
            (
                r#"{"id":"m","meta":{"n_ctx":32768,"n_ctx_train":262144}}"#,
                None,
                32_768,
                false,
            ),
            (
                r#"{"id":"file.gguf","owned_by":"llamacpp","meta":{"n_ctx_train":262144}}"#,
                None,
                16_384,
                false,
            ),
            (r#"{"id":"m","max_model_len":40960}"#, None, 40_960, false),
            (
                r#"{"id":"m","meta":{"n_ctx":32768}}"#,
                Some(8192),
                8_192,
                false,
            ),
            (r#"{"id":"m"}"#, None, 0, true),
        ] {
            let base_url = serve(entry).await;
            let tempdir = tempfile::tempdir().unwrap();
            let store = ConfigStore::from_agent_dir(tempdir.path());
            let mut model = serde_json::json!({});
            if let Some(limit) = limit {
                model["limit"] = serde_json::json!({"context": limit});
            }
            std::fs::write(
                store.models_path(),
                serde_json::json!({"providers": {"local": {
                    "baseUrl": base_url, "api": "openai-chat-completions",
                    "auth": "none", "models": {"m": model}
                }}})
                .to_string(),
            )
            .unwrap();
            let (settings, warnings) = store.load_global_settings();
            assert!(warnings.is_empty(), "{warnings:?}");
            let mut session = SessionConfig::with_id(tempdir.path(), "local-window");
            session.apply_settings(settings);
            let credentials = HashMap::new();
            let told =
                read_local_context_window(&store, &mut session, &credentials, "local", "m").await;
            assert_eq!(told.is_some(), notice, "{entry}: {told:?}");
            let connection =
                connection_for_saved_model("local", "m", &session, &credentials).unwrap();
            assert_eq!(connection.context_window(), window, "{entry}");
            let measured = session.custom_providers["local"]
                .model("m")
                .is_some_and(|model| model.context_window_measured);
            assert_eq!(measured, window > 0 && limit.is_none(), "{entry}");
        }
    }
}
