// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use base64::{Engine as _, engine::general_purpose::STANDARD};
use color_eyre::eyre::{Result, bail, eyre};
use mimir_plugin::{INSTALL_RECEIPT_FILE_NAME, InstallReceipt, MANIFEST_FILE_NAME};
use sha2::{Digest, Sha256, Sha512};
use std::{
    collections::BTreeSet,
    fs,
    io::{Cursor, Read},
    path::{Component, Path, PathBuf},
    time::Duration,
};

const MAX_DOWNLOAD: usize = 128 * 1024 * 1024;
const MAX_EXPANDED: u64 = 512 * 1024 * 1024;
const MAX_ENTRIES: usize = 10_000;

#[derive(Debug, PartialEq, Eq)]
enum Source {
    Local(PathBuf),
    Https(url::Url),
    Npm {
        name: String,
        version: Option<String>,
    },
}

impl Source {
    fn parse(input: &str) -> Result<Self> {
        if let Some(spec) = input.strip_prefix("npm:") {
            let split = spec.rfind('@').filter(|index| *index > 0);
            let (name, version) =
                split.map_or((spec, None), |i| (&spec[..i], Some(&spec[i + 1..])));
            let parts: Vec<_> = name.strip_prefix('@').unwrap_or(name).split('/').collect();
            let valid_part = |s: &&str| {
                !s.is_empty()
                    && !s.starts_with('.')
                    && s.bytes().all(|c| {
                        c.is_ascii_lowercase() || c.is_ascii_digit() || b"-_.".contains(&c)
                    })
            };
            if !parts.iter().all(valid_part)
                || parts.len() != if name.starts_with('@') { 2 } else { 1 }
            {
                bail!("invalid npm package name");
            }
            if let Some(version) = version {
                let parsed = semver::Version::parse(version).map_err(|_| {
                    eyre!("npm version must be exact SemVer; omit it to resolve latest once")
                })?;
                if parsed.to_string() != version {
                    bail!("npm version must be exact SemVer");
                }
            }
            return Ok(Self::Npm {
                name: name.into(),
                version: version.map(str::to_owned),
            });
        }
        if input.contains("://") {
            let url = https_url(input)?;
            if !Path::new(url.path())
                .extension()
                .and_then(std::ffi::OsStr::to_str)
                .is_some_and(|extension| extension.eq_ignore_ascii_case("tgz"))
            {
                bail!("release URL must name a .tgz archive");
            }
            return Ok(Self::Https(url));
        }
        Ok(Self::Local(input.into()))
    }
}

fn https_url(input: &str) -> Result<url::Url> {
    let url = url::Url::parse(input)?;
    if url.scheme() != "https"
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.fragment().is_some()
    {
        bail!("remote plugin sources require HTTPS without credentials or fragments");
    }
    Ok(url)
}

fn npm_tarball_url(input: &str) -> Result<url::Url> {
    #[cfg(test)]
    if input.starts_with("http://127.0.0.1:") {
        return Ok(url::Url::parse(input)?);
    }
    https_url(input)
}

pub(super) struct Resolved {
    pub directory: PathBuf,
    pub receipt: InstallReceipt,
    pub expected_version: Option<String>,
    _stage: Option<tempfile::TempDir>,
}

pub(super) async fn resolve(
    input: &str,
    sha256: Option<&str>,
    staging_parent: &Path,
) -> Result<Resolved> {
    let source = Source::parse(input)?;
    if let Some(digest) = sha256 {
        if digest.len() != 64 || !digest.bytes().all(|c| c.is_ascii_hexdigit()) {
            bail!("--sha256 requires 64 hexadecimal digits");
        }
        if !matches!(source, Source::Https(_)) {
            bail!("--sha256 is only supported for HTTPS release archives");
        }
    }
    if let Source::Local(directory) = &source {
        let directory = fs::canonicalize(directory)?;
        return Ok(Resolved {
            receipt: InstallReceipt {
                requested: input.into(),
                resolved: directory.display().to_string(),
                archive_sha256: None,
            },
            directory,
            expected_version: None,
            _stage: None,
        });
    }
    let client = reqwest::Client::builder()
        .https_only(true)
        .timeout(Duration::from_mins(2))
        .redirect(reqwest::redirect::Policy::limited(5))
        .build()?;
    resolve_remote(
        source,
        input,
        sha256,
        staging_parent,
        &client,
        "https://registry.npmjs.org",
    )
    .await
}

async fn resolve_remote(
    source: Source,
    requested: &str,
    sha256: Option<&str>,
    staging_parent: &Path,
    client: &reqwest::Client,
    npm_registry: &str,
) -> Result<Resolved> {
    let (archive_url, resolved, integrity, expected_version) = match source {
        Source::Https(url) => (url.clone(), url.to_string(), None, None),
        Source::Npm { name, version } => {
            let metadata_url = format!(
                "{}/{}/{}",
                npm_registry.trim_end_matches('/'),
                urlencoding::encode(&name),
                version.as_deref().unwrap_or("latest")
            );
            let metadata =
                download(client, &url::Url::parse(&metadata_url)?, 4 * 1024 * 1024).await?;
            let metadata: NpmMetadata = serde_json::from_slice(&metadata)?;
            validate_metadata(&metadata, &name, version.as_deref())?;
            let resolved = format!("npm:{name}@{}", metadata.version);
            (
                npm_tarball_url(&metadata.dist.tarball)?,
                resolved,
                Some(metadata.dist.integrity),
                Some(metadata.version),
            )
        }
        Source::Local(_) => unreachable!(),
    };
    let bytes = download(client, &archive_url, MAX_DOWNLOAD).await?;
    let digest = Sha256::digest(&bytes)
        .iter()
        .fold(String::with_capacity(64), |mut hex, byte| {
            use std::fmt::Write as _;
            write!(hex, "{byte:02x}").expect("writing to a String cannot fail");
            hex
        });
    if sha256.is_some_and(|expected| !digest.eq_ignore_ascii_case(expected)) {
        bail!("archive SHA-256 mismatch");
    }
    if let Some(integrity) = integrity {
        verify_integrity(&bytes, &integrity)?;
    }
    fs::create_dir_all(staging_parent)?;
    let stage = tempfile::Builder::new()
        .prefix(".mimir-plugin-download-")
        .tempdir_in(staging_parent)?;
    let directory = extract(&bytes, stage.path())?;
    if let Some(version) = &expected_version {
        let npm: serde_json::Value =
            serde_json::from_slice(&fs::read(directory.join("package.json"))?)?;
        let name = resolved
            .strip_prefix("npm:")
            .and_then(|s| s.rsplit_once('@'))
            .map(|(name, _)| name)
            .unwrap();
        if npm.get("name").and_then(serde_json::Value::as_str) != Some(name)
            || npm.get("version").and_then(serde_json::Value::as_str) != Some(version.as_str())
        {
            bail!("npm archive package name/version does not match registry metadata");
        }
    }
    Ok(Resolved {
        directory,
        receipt: InstallReceipt {
            requested: requested.into(),
            resolved,
            archive_sha256: Some(digest),
        },
        expected_version,
        _stage: Some(stage),
    })
}

#[derive(serde::Deserialize)]
struct NpmMetadata {
    name: String,
    version: String,
    dist: NpmDist,
}
#[derive(serde::Deserialize)]
struct NpmDist {
    tarball: String,
    integrity: String,
}

fn validate_metadata(metadata: &NpmMetadata, name: &str, version: Option<&str>) -> Result<()> {
    semver::Version::parse(&metadata.version)?;
    if metadata.name != name || version.is_some_and(|v| v != metadata.version) {
        bail!("npm registry package name/version does not match requested source");
    }
    Ok(())
}

async fn download(client: &reqwest::Client, url: &url::Url, limit: usize) -> Result<Vec<u8>> {
    let mut response = client.get(url.clone()).send().await?.error_for_status()?;
    if response
        .content_length()
        .is_some_and(|length| length > limit as u64)
    {
        bail!("plugin download exceeds size limit");
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await? {
        if chunk.len() > limit.saturating_sub(bytes.len()) {
            bail!("plugin download exceeds size limit");
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

fn verify_integrity(bytes: &[u8], integrity: &str) -> Result<()> {
    // Do not fall back to a weaker algorithm after a mismatch.
    for algorithm in ["sha512", "sha256"] {
        let candidates: Vec<_> = integrity
            .split_whitespace()
            .filter_map(|entry| entry.strip_prefix(&format!("{algorithm}-")))
            .collect();
        if candidates.is_empty() {
            continue;
        }
        let actual = if algorithm == "sha512" {
            STANDARD.encode(Sha512::digest(bytes))
        } else {
            STANDARD.encode(Sha256::digest(bytes))
        };
        if candidates.contains(&actual.as_str()) {
            return Ok(());
        }
        bail!("npm tarball integrity mismatch ({algorithm})");
    }
    bail!("npm tarball requires sha512 or sha256 integrity metadata")
}

fn extract(bytes: &[u8], destination: &Path) -> Result<PathBuf> {
    let decoder = flate2::read::GzDecoder::new(Cursor::new(bytes));
    let mut expanded_bytes = Vec::new();
    decoder
        .take(MAX_EXPANDED + 1)
        .read_to_end(&mut expanded_bytes)?;
    if expanded_bytes.len() as u64 > MAX_EXPANDED {
        bail!("expanded plugin archive exceeds size limit");
    }
    let mut archive = tar::Archive::new(Cursor::new(expanded_bytes));
    let mut seen = BTreeSet::new();
    let mut expanded = 0_u64;
    let mut roots = Vec::new();
    for (index, entry) in archive.entries()?.enumerate() {
        if index >= MAX_ENTRIES {
            bail!("plugin archive has too many entries");
        }
        let mut entry = entry?;
        let path = entry.path()?.into_owned();
        if path.to_string_lossy().contains(['\\', ':'])
            || path
                .components()
                .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
        {
            bail!("unsafe archive path: {}", path.display());
        }
        let path: PathBuf = path
            .components()
            .filter(|c| !matches!(c, Component::CurDir))
            .collect();
        if path.as_os_str().is_empty() {
            if entry.header().entry_type().is_dir() {
                continue;
            }
            bail!("empty archive file path");
        }
        if !seen.insert(path.clone()) {
            bail!("duplicate archive path: {}", path.display());
        }
        if path
            .file_name()
            .is_some_and(|name| name == INSTALL_RECEIPT_FILE_NAME)
        {
            bail!("archive contains reserved host install receipt");
        }
        let kind = entry.header().entry_type();
        if !kind.is_file() && !kind.is_dir() {
            bail!("archive may contain only ordinary files and directories");
        }
        expanded = expanded
            .checked_add(entry.size())
            .ok_or_else(|| eyre!("archive size overflow"))?;
        if expanded > MAX_EXPANDED {
            bail!("expanded plugin archive exceeds size limit");
        }
        let target = destination.join(&path);
        if kind.is_dir() {
            fs::create_dir_all(&target)?;
        } else {
            fs::create_dir_all(target.parent().unwrap())?;
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&target)?;
            std::io::copy(&mut entry, &mut file)?;
            if path
                .file_name()
                .is_some_and(|name| name == MANIFEST_FILE_NAME)
            {
                roots.push(path.parent().unwrap().to_path_buf());
            }
        }
    }
    if roots.len() != 1 || !(roots[0].as_os_str().is_empty() || roots[0] == Path::new("package")) {
        bail!("archive must contain one plugin at its root or under package/");
    }
    if roots[0] == Path::new("package") && seen.iter().any(|path| !path.starts_with("package")) {
        bail!("archive contains files outside package/");
    }
    Ok(destination.join(&roots[0]))
}
