// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::PluginRuntime;

mod installation;
#[cfg(test)]
mod mutation_tests;
mod transaction;
pub use installation::{INSTALL_RECEIPT_FILE_NAME, InstallReceipt, PackageCheck};
use installation::{catalog_lock, installed_package_path};

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt, fs,
    path::{Path, PathBuf},
};

use semver::Version;
use serde::Deserialize;

pub const MANIFEST_FILE_NAME: &str = "mimir-plugin.toml";
pub const SUPPORTED_MANIFEST_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd)]
#[serde(rename_all = "lowercase")]
pub enum Frontend {
    Tui,
    Headless,
}

impl Frontend {
    pub const ALL: [Self; 2] = [Self::Tui, Self::Headless];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tui => "tui",
            Self::Headless => "headless",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum PluginLifetime {
    #[default]
    Session,
    Runtime,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiagnosticStage {
    Catalog,
    Manifest,
    Artifact,
}

impl DiagnosticStage {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Catalog => "catalog",
            Self::Manifest => "manifest",
            Self::Artifact => "artifact",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Diagnostic {
    pub stage: DiagnosticStage,
    pub package_path: PathBuf,
    pub plugin_id: Option<String>,
    pub message: String,
}

impl Diagnostic {
    fn new(
        stage: DiagnosticStage,
        package_path: impl Into<PathBuf>,
        plugin_id: Option<&str>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            stage,
            package_path: package_path.into(),
            plugin_id: plugin_id.map(str::to_owned),
            message: message.into(),
        }
    }

    #[must_use]
    pub fn attributed(&self) -> String {
        let subject = self
            .plugin_id
            .clone()
            .unwrap_or_else(|| self.package_path.display().to_string());
        format!("{subject} · {}: {}", self.stage.as_str(), self.message)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Package {
    pub id: String,
    pub version: Version,
    pub artifact: PathBuf,
    pub frontends: Vec<Frontend>,
    pub lifetime: PluginLifetime,

    /// Default configuration, overridden by global then project settings.
    pub configuration: Option<serde_json::Value>,
    /// JSON Schema the effective configuration must satisfy.
    pub configuration_schema: Option<serde_json::Value>,
    pub package_path: PathBuf,
    pub manifest_path: PathBuf,
    pub metadata: PackageMetadata,
    pub services: PackageServices,
}

impl Package {
    /// Rejects invalid artifact and asset declarations before writing any staging bytes.
    pub fn stage_built(source: &Path, wasm: &Path, destination: &Path) -> Result<Self, String> {
        if !ordinary_entry(source)?.is_dir() {
            return Err("build source must be an ordinary directory".into());
        }
        let manifest_path = source.join(MANIFEST_FILE_NAME);
        ordinary_file(&manifest_path)?;
        ordinary_file(wasm)?;
        let manifest: Manifest =
            toml::from_str(&fs::read_to_string(&manifest_path).map_err(|error| error.to_string())?)
                .map_err(|error| error.to_string())?;
        let payload = BuildPayload::from_manifest(&manifest)?;
        for asset in &payload.assets {
            let mut path = source.to_path_buf();
            for component in asset.components() {
                path.push(component);
                ordinary_entry(&path)?;
            }
            validate_asset_tree(&path)?;
        }
        fs::create_dir(destination).map_err(|error| error.to_string())?;
        copy_package_file(&manifest_path, &destination.join(MANIFEST_FILE_NAME))?;
        for asset in payload.assets {
            let target = destination.join(&asset);
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent).map_err(|error| error.to_string())?;
            }
            copy_package_entry(&source.join(asset), &target)?;
        }
        let artifact = destination.join(payload.artifact);
        if let Some(parent) = artifact.parent() {
            fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        }
        copy_package_file(wasm, &artifact)?;
        validated_package(destination)
    }

    #[must_use]
    pub fn display_name(&self) -> &str {
        self.metadata.name.as_deref().unwrap_or(&self.id)
    }
}

/// Plugin-to-plugin services (`mimir:bus`), by name.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PackageServices {
    /// Served by this plugin's `bus-provider` export.
    #[serde(default)]
    pub provides: Vec<String>,
    /// The plugin activates only once each has a provider.
    #[serde(default)]
    pub requires: Vec<String>,
    /// Used when present; the plugin reactivates when one appears or goes away.
    #[serde(default)]
    pub optional: Vec<String>,
}

impl PackageServices {
    fn validate(&self) -> Result<(), String> {
        let mut seen = BTreeSet::new();
        for name in self
            .provides
            .iter()
            .chain(&self.requires)
            .chain(&self.optional)
        {
            if name.is_empty() || name.chars().any(char::is_whitespace) {
                return Err(format!("invalid service name {name:?}"));
            }
            if !seen.insert(name) {
                return Err(format!("service {name} is listed more than once"));
            }
        }
        Ok(())
    }
}

/// Descriptive manifest fields that never affect loading.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PackageMetadata {
    pub name: Option<String>,
    pub description: Option<String>,
    pub authors: Vec<String>,
    pub homepage: Option<String>,
    pub license: Option<String>,
    pub keywords: Vec<String>,
}

#[derive(Debug, Default)]
pub struct CatalogScan {
    pub packages: Vec<Package>,
    pub diagnostics: Vec<Diagnostic>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    clippy::struct_field_names,
    reason = "field names retain explicit units and domain identity in serialized data or contract assertions"
)]
struct Manifest {
    manifest_version: u32,
    id: String,
    version: String,
    artifact: String,
    #[serde(default)]
    assets: Vec<String>,
    frontends: Option<Vec<Frontend>>,
    #[serde(default)]
    lifetime: PluginLifetime,

    configuration: Option<serde_json::Value>,
    configuration_schema: Option<serde_json::Value>,
    name: Option<String>,
    description: Option<String>,
    #[serde(default)]
    authors: Vec<String>,
    homepage: Option<String>,
    license: Option<String>,
    #[serde(default)]
    keywords: Vec<String>,
    #[serde(default)]
    services: PackageServices,
}

impl CatalogScan {
    #[must_use]
    pub fn scan(root: &Path) -> Self {
        let _lock = match catalog_lock(root) {
            Ok(lock) => lock,
            Err(error) => {
                return Self {
                    packages: Vec::new(),
                    diagnostics: vec![Diagnostic::new(DiagnosticStage::Catalog, root, None, error)],
                };
            }
        };
        Self::scan_locked(root)
    }

    /// The caller must hold the catalog lock for the entire scan and mutation.
    #[expect(
        clippy::too_many_lines,
        reason = "catalog scanning preserves per-package diagnostics while resolving duplicate identities as one pass"
    )]
    fn scan_locked(root: &Path) -> Self {
        let metadata = match fs::symlink_metadata(root) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Self::default(),
            Err(error) => {
                return Self {
                    packages: Vec::new(),
                    diagnostics: vec![Diagnostic::new(
                        DiagnosticStage::Catalog,
                        root,
                        None,
                        format!("cannot inspect catalog: {error}"),
                    )],
                };
            }
        };
        if metadata.file_type().is_symlink() || !metadata.is_dir() {
            return Self {
                packages: Vec::new(),
                diagnostics: vec![Diagnostic::new(
                    DiagnosticStage::Catalog,
                    root,
                    None,
                    "catalog root must be an ordinary directory",
                )],
            };
        }

        let entries = match fs::read_dir(root) {
            Ok(entries) => entries,
            Err(error) => {
                return Self {
                    packages: Vec::new(),
                    diagnostics: vec![Diagnostic::new(
                        DiagnosticStage::Catalog,
                        root,
                        None,
                        format!("cannot enumerate catalog: {error}"),
                    )],
                };
            }
        };
        let mut paths = Vec::new();
        let mut diagnostics = Vec::new();
        for entry in entries {
            match entry {
                Ok(entry) => paths.push(entry.path()),
                Err(error) => diagnostics.push(Diagnostic::new(
                    DiagnosticStage::Catalog,
                    root,
                    None,
                    format!("cannot inspect catalog entry: {error}"),
                )),
            }
        }
        paths.sort();

        let mut packages = Vec::new();
        let mut manifest_id_paths: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
        for path in paths {
            match validate_package(&path) {
                PackageValidation::Valid(package) => {
                    manifest_id_paths
                        .entry(package.id.clone())
                        .or_default()
                        .push(path);
                    packages.push(*package);
                }
                PackageValidation::Invalid {
                    diagnostic,
                    manifest_id,
                } => {
                    if let Some(id) = manifest_id {
                        manifest_id_paths.entry(id).or_default().push(path);
                    }
                    diagnostics.push(diagnostic);
                }
            }
        }

        let duplicate_ids = manifest_id_paths
            .iter()
            .filter(|(_, paths)| paths.len() > 1)
            .map(|(id, _)| id.clone())
            .collect::<BTreeSet<_>>();
        packages.retain(|package| !duplicate_ids.contains(&package.id));
        for id in duplicate_ids {
            for path in &manifest_id_paths[&id] {
                diagnostics.push(Diagnostic::new(
                    DiagnosticStage::Manifest,
                    path,
                    Some(&id),
                    "duplicate plugin identity in catalog",
                ));
            }
        }
        packages.sort_by(|left, right| left.id.cmp(&right.id));
        diagnostics.sort_by(|left, right| {
            left.package_path
                .cmp(&right.package_path)
                .then_with(|| left.stage.as_str().cmp(right.stage.as_str()))
                .then_with(|| left.message.cmp(&right.message))
        });
        Self {
            packages,
            diagnostics,
        }
    }
}

impl PluginRuntime {
    /// Errors before commit restore the prior package; cleanup errors after commit keep the new bytes.
    pub fn install_with_receipt(
        &self,
        source: &Path,
        catalog_root: &Path,
        receipt: Option<&InstallReceipt>,
    ) -> Result<Package, String> {
        let catalog_root = &std::path::absolute(catalog_root).map_err(|error| error.to_string())?;
        let _lock = catalog_lock(catalog_root)?;
        let source_package = validated_package(source)?;
        self.compile(&source_package)
            .map_err(|diagnostic| diagnostic.attributed())?;

        ensure_catalog_root(catalog_root)?;
        let catalog_root = &fs::canonicalize(catalog_root).map_err(|error| error.to_string())?;
        let installed = installed_package_path(catalog_root, &source_package.id)?;
        let replaced = installed.is_some();
        let target = installed.unwrap_or_else(|| catalog_root.join(&source_package.id));
        if !replaced {
            match fs::symlink_metadata(&target) {
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => {
                    return Err(format!("cannot inspect installed package target: {error}"));
                }
                Ok(_) => {
                    return Err(format!(
                        "package target {} is occupied by unrelated bytes",
                        target.display()
                    ));
                }
            }
        }
        let transaction = transaction::Transaction::begin(
            catalog_root,
            &target,
            &source_package.id,
            transaction::Mutation::Install { replaces: replaced },
        )?;
        let result = (|| {
            let staged_path = transaction.candidate();
            fs::create_dir(&staged_path).map_err(|error| error.to_string())?;
            for entry in fs::read_dir(source).map_err(|error| error.to_string())? {
                let entry = entry.map_err(|error| error.to_string())?;
                if entry.file_name() == INSTALL_RECEIPT_FILE_NAME {
                    ordinary_file(&entry.path())?;
                } else {
                    copy_package_entry(&entry.path(), &staged_path.join(entry.file_name()))?;
                }
            }
            installation::prepare_receipt(receipt, &staged_path)?;
            let staged_package = validated_package(&staged_path)?;
            if staged_package.id != source_package.id
                || staged_package.version != source_package.version
            {
                return Err(
                    "package identity/version changed while staging installation".to_string(),
                );
            }
            self.compile(&staged_package)
                .map_err(|diagnostic| diagnostic.attributed())?;
            transaction.publish()?;
            let package = validated_package(&target)?;
            transaction.commit()?;
            Ok(package)
        })();
        match result {
            Ok(package) => Ok(package),
            Err(error) => {
                transaction
                    .recover()
                    .map_err(|recovery| format!("{error}; package recovery failed: {recovery}"))?;
                Err(error)
            }
        }
    }
}

fn ensure_catalog_root(root: &Path) -> Result<(), String> {
    match fs::symlink_metadata(root) {
        Ok(metadata) if !metadata.file_type().is_symlink() && metadata.is_dir() => Ok(()),
        Ok(_) => Err(format!(
            "catalog root {} must be an ordinary directory",
            root.display()
        )),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => fs::create_dir_all(root)
            .map_err(|error| format!("cannot create catalog root {}: {error}", root.display())),
        Err(error) => Err(format!(
            "cannot inspect catalog root {}: {error}",
            root.display()
        )),
    }
}

fn artifact_relative(raw: &str) -> Result<PathBuf, String> {
    use std::path::Component;
    let mut relative = PathBuf::new();
    for component in Path::new(raw).components() {
        match component {
            Component::Normal(part) => relative.push(part),
            Component::CurDir => {}
            Component::ParentDir if relative.pop() => {}
            Component::ParentDir => {
                return Err("artifact resolves outside its package directory".into());
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err("artifact must be a non-empty package-relative path".into());
            }
        }
    }
    if relative.as_os_str().is_empty() {
        return Err("artifact must be a non-empty package-relative path".into());
    }
    if relative.extension().and_then(|value| value.to_str()) != Some("wasm") {
        return Err("artifact must have the .wasm extension".into());
    }
    Ok(relative)
}

struct BuildPayload {
    artifact: PathBuf,
    assets: Vec<PathBuf>,
}

impl BuildPayload {
    fn from_manifest(manifest: &Manifest) -> Result<Self, String> {
        let artifact = artifact_relative(&manifest.artifact)?;
        let mut assets = Vec::new();
        let mut occupied = vec![
            artifact.to_string_lossy().to_ascii_lowercase(),
            MANIFEST_FILE_NAME.into(),
            INSTALL_RECEIPT_FILE_NAME.into(),
        ];
        for raw in &manifest.assets {
            if raw.split('/').any(|part| {
                part.is_empty()
                    || part == "."
                    || part == ".."
                    || part.ends_with(['.', ' '])
                    || part.contains(['\\', ':', '*', '?', '<', '>', '|', '"', '\0'])
            }) {
                return Err(format!(
                    "asset {raw:?} must be an unambiguous package-relative path"
                ));
            }
            let path = PathBuf::from(raw);
            let folded = raw.to_ascii_lowercase();
            let key = Path::new(&folded);
            if occupied
                .iter()
                .any(|existing| key.starts_with(existing) || Path::new(existing).starts_with(key))
            {
                return Err(format!(
                    "asset {raw:?} overlaps another asset or a reserved package path"
                ));
            }
            occupied.push(folded);
            assets.push(path);
        }
        Ok(Self { artifact, assets })
    }
}

fn ordinary_entry(path: &Path) -> Result<fs::Metadata, String> {
    let metadata = fs::symlink_metadata(path)
        .map_err(|error| format!("cannot inspect package entry {}: {error}", path.display()))?;
    if !metadata.is_file() && !metadata.is_dir() {
        return Err(format!(
            "package entry {} must be an ordinary file or directory",
            path.display()
        ));
    }
    Ok(metadata)
}

fn ordinary_file(path: &Path) -> Result<(), String> {
    if !ordinary_entry(path)?.is_file() {
        return Err(format!(
            "package entry {} must be an ordinary file",
            path.display()
        ));
    }
    Ok(())
}

fn validate_asset_tree(path: &Path) -> Result<(), String> {
    if ordinary_entry(path)?.is_dir() {
        for entry in fs::read_dir(path).map_err(|error| error.to_string())? {
            validate_asset_tree(&entry.map_err(|error| error.to_string())?.path())?;
        }
    }
    Ok(())
}

fn copy_package_entry(source: &Path, destination: &Path) -> Result<(), String> {
    if ordinary_entry(source)?.is_dir() {
        fs::create_dir(destination).map_err(|error| error.to_string())?;
        for entry in fs::read_dir(source).map_err(|error| error.to_string())? {
            let entry = entry.map_err(|error| error.to_string())?;
            copy_package_entry(&entry.path(), &destination.join(entry.file_name()))?;
        }
        Ok(())
    } else {
        copy_package_file(source, destination)
    }
}

fn copy_package_file(source: &Path, destination: &Path) -> Result<(), String> {
    let mut input = fs::File::open(source)
        .map_err(|error| format!("cannot read package file {}: {error}", source.display()))?;
    let permissions = input
        .metadata()
        .map_err(|error| error.to_string())?
        .permissions();
    let mut output = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(destination)
        .map_err(|error| error.to_string())?;
    std::io::copy(&mut input, &mut output)
        .and_then(|_| output.sync_all())
        .and_then(|()| output.set_permissions(permissions))
        .and_then(|()| output.sync_all())
        .map_err(|error| format!("cannot copy package file {}: {error}", source.display()))
}

fn validated_package(path: &Path) -> Result<Package, String> {
    match validate_package(path) {
        PackageValidation::Valid(package) => Ok(*package),
        PackageValidation::Invalid { diagnostic, .. } => Err(format!(
            "stage={} path={}: {}",
            diagnostic.stage.as_str(),
            diagnostic.package_path.display(),
            diagnostic.message
        )),
    }
}

enum PackageValidation {
    Valid(Box<Package>),
    Invalid {
        diagnostic: Diagnostic,
        manifest_id: Option<String>,
    },
}

fn invalid(
    stage: DiagnosticStage,
    path: &Path,
    id: Option<&str>,
    message: impl Into<String>,
) -> PackageValidation {
    PackageValidation::Invalid {
        diagnostic: Diagnostic::new(stage, path, id, message),
        manifest_id: id.map(str::to_owned),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "manifest and artifact validation produce one attributed package admission result"
)]
fn validate_package(path: &Path) -> PackageValidation {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) => {
            return invalid(
                DiagnosticStage::Catalog,
                path,
                None,
                format!("cannot inspect package: {error}"),
            );
        }
    };
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return invalid(
            DiagnosticStage::Catalog,
            path,
            None,
            "package must be an ordinary directory",
        );
    }
    let manifest_path = path.join(MANIFEST_FILE_NAME);
    let manifest_metadata = match fs::symlink_metadata(&manifest_path) {
        Ok(metadata) => metadata,
        Err(error) => {
            return invalid(
                DiagnosticStage::Manifest,
                path,
                None,
                format!("cannot inspect {}: {error}", manifest_path.display()),
            );
        }
    };
    if manifest_metadata.file_type().is_symlink() || !manifest_metadata.is_file() {
        return invalid(
            DiagnosticStage::Manifest,
            path,
            None,
            format!("{} must be an ordinary file", manifest_path.display()),
        );
    }
    let source = match fs::read_to_string(&manifest_path) {
        Ok(source) => source,
        Err(error) => {
            return invalid(
                DiagnosticStage::Manifest,
                path,
                None,
                format!("cannot read {}: {error}", manifest_path.display()),
            );
        }
    };
    let manifest: Manifest = match toml::from_str(&source) {
        Ok(manifest) => manifest,
        Err(error) => {
            return invalid(
                DiagnosticStage::Manifest,
                path,
                None,
                format!("invalid strict manifest: {error}"),
            );
        }
    };
    let id = manifest.id.as_str();
    if !valid_plugin_id(id) {
        return invalid(
            DiagnosticStage::Manifest,
            path,
            Some(id),
            "id must be a lowercase reverse-DNS identity with at least two labels",
        );
    }
    if manifest.manifest_version != SUPPORTED_MANIFEST_VERSION {
        return invalid(
            DiagnosticStage::Manifest,
            path,
            Some(id),
            format!(
                "unsupported manifest version {}; expected {}",
                manifest.manifest_version, SUPPORTED_MANIFEST_VERSION
            ),
        );
    }
    let version = match Version::parse(&manifest.version) {
        Ok(version) => version,
        Err(error) => {
            return invalid(
                DiagnosticStage::Manifest,
                path,
                Some(id),
                format!("author version is not SemVer: {error}"),
            );
        }
    };
    if let Err(error) = manifest.services.validate() {
        return invalid(DiagnosticStage::Manifest, path, Some(id), error);
    }
    let payload = match BuildPayload::from_manifest(&manifest) {
        Ok(payload) => payload,
        Err(error) => return invalid(DiagnosticStage::Artifact, path, Some(id), error),
    };
    let frontends = manifest.frontends.unwrap_or_else(|| Frontend::ALL.to_vec());
    if frontends.is_empty() {
        return invalid(
            DiagnosticStage::Manifest,
            path,
            Some(id),
            "frontends must not be empty",
        );
    }
    if frontends.iter().copied().collect::<BTreeSet<_>>().len() != frontends.len() {
        return invalid(
            DiagnosticStage::Manifest,
            path,
            Some(id),
            "frontends must not contain duplicates",
        );
    }
    let relative_artifact = payload.artifact;
    let canonical_package = match fs::canonicalize(path) {
        Ok(path) => path,
        Err(error) => {
            return invalid(
                DiagnosticStage::Artifact,
                path,
                Some(id),
                format!("cannot canonicalize package: {error}"),
            );
        }
    };
    let unresolved_artifact = path.join(relative_artifact);
    let artifact_metadata = match fs::symlink_metadata(&unresolved_artifact) {
        Ok(metadata) => metadata,
        Err(error) => {
            return invalid(
                DiagnosticStage::Artifact,
                path,
                Some(id),
                format!(
                    "cannot inspect artifact {}: {error}",
                    unresolved_artifact.display()
                ),
            );
        }
    };
    if artifact_metadata.file_type().is_symlink() || !artifact_metadata.is_file() {
        return invalid(
            DiagnosticStage::Artifact,
            path,
            Some(id),
            format!(
                "artifact {} must be an ordinary file",
                unresolved_artifact.display()
            ),
        );
    }
    let artifact = match fs::canonicalize(&unresolved_artifact) {
        Ok(artifact) => artifact,
        Err(error) => {
            return invalid(
                DiagnosticStage::Artifact,
                path,
                Some(id),
                format!("cannot canonicalize artifact: {error}"),
            );
        }
    };
    if !artifact.starts_with(&canonical_package) {
        return invalid(
            DiagnosticStage::Artifact,
            path,
            Some(id),
            "artifact resolves outside its canonical package directory",
        );
    }

    PackageValidation::Valid(Box::new(Package {
        lifetime: manifest.lifetime,
        id: manifest.id,
        version,
        artifact,
        frontends,

        configuration: manifest.configuration,
        configuration_schema: manifest.configuration_schema,
        package_path: canonical_package,
        manifest_path,
        metadata: PackageMetadata {
            name: manifest.name,
            description: manifest.description,
            authors: manifest.authors,
            homepage: manifest.homepage,
            license: manifest.license,
            keywords: manifest.keywords,
        },
        services: manifest.services,
    }))
}

#[must_use]
pub fn valid_plugin_id(id: &str) -> bool {
    let labels = id.split('.').collect::<Vec<_>>();
    labels.len() >= 2
        && labels.iter().all(|label| {
            let bytes = label.as_bytes();
            !bytes.is_empty()
                && bytes[0]
                    .is_ascii_lowercase()
                    .then_some(())
                    .or_else(|| bytes[0].is_ascii_digit().then_some(()))
                    .is_some()
                && bytes.last().is_some_and(u8::is_ascii_alphanumeric)
                && bytes
                    .iter()
                    .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'-')
        })
}

impl fmt::Display for Frontend {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn install(root: &Path, directory: &str, manifest: &str, artifact: &str) {
        let package = root.join(directory);
        fs::create_dir_all(&package).unwrap();
        fs::write(package.join(MANIFEST_FILE_NAME), manifest).unwrap();
        fs::write(package.join(artifact), b"component").unwrap();
    }

    fn manifest(id: &str) -> String {
        format!(
            "manifest_version = 1\nid = {id:?}\nversion = \"1.2.3\"\nartifact = \"plugin.wasm\"\n"
        )
    }

    #[test]
    fn valid_packages_are_lexically_ordered_and_default_to_all_frontends() {
        let temp = tempfile::tempdir().unwrap();
        install(
            temp.path(),
            "org.example.zed",
            &manifest("org.example.zed"),
            "plugin.wasm",
        );
        install(
            temp.path(),
            "com.example.alpha",
            &format!(
                "{}configuration = {{ schema = \"settings-v1\", description = \"Example settings\" }}\n",
                manifest("com.example.alpha")
            ),
            "plugin.wasm",
        );

        let scan = CatalogScan::scan(temp.path());

        assert!(scan.diagnostics.is_empty());
        assert_eq!(
            scan.packages
                .iter()
                .map(|package| package.id.as_str())
                .collect::<Vec<_>>(),
            ["com.example.alpha", "org.example.zed"]
        );
        assert_eq!(scan.packages[0].frontends, Frontend::ALL);
        assert_eq!(
            scan.packages[0].configuration,
            Some(serde_json::json!({
                "description": "Example settings",
                "schema": "settings-v1"
            }))
        );
    }

    #[test]
    fn malformed_siblings_each_produce_diagnostics_without_hiding_valid_packages() {
        let temp = tempfile::tempdir().unwrap();
        install(
            temp.path(),
            "com.example.good",
            &manifest("com.example.good"),
            "plugin.wasm",
        );
        install(
            temp.path(),
            "com.example.unknown",
            &format!("{}unknown = true\n", manifest("com.example.unknown")),
            "plugin.wasm",
        );

        install(
            temp.path(),
            "com.example.legacy",
            &format!(
                "{}contract = \"mimir:plugin@0.1.0\"\ncapabilities = [\"tool-catalog\"]\n",
                manifest("com.example.legacy")
            ),
            "plugin.wasm",
        );

        let scan = CatalogScan::scan(temp.path());

        assert_eq!(scan.packages.len(), 1);
        assert_eq!(scan.diagnostics.len(), 2);
        assert!(
            scan.diagnostics
                .iter()
                .any(|diagnostic| diagnostic.stage == DiagnosticStage::Manifest)
        );
        assert!(
            scan.diagnostics
                .iter()
                .all(|diagnostic| diagnostic.stage == DiagnosticStage::Manifest)
        );
    }

    #[test]
    fn receipt_reinstall_and_remove_preserve_user_data() {
        let temp = tempfile::tempdir().unwrap();
        let catalog = temp.path().join("catalog");
        let source_root = temp.path().join("source");
        let id = "dev.example.receipt";
        install(&source_root, id, &manifest(id), "plugin.wasm");
        let source = source_root.join(id);
        fs::write(
            source.join("plugin.wasm"),
            mimir_test_support::guest("tool_catalog"),
        )
        .unwrap();
        fs::write(
            source.join(INSTALL_RECEIPT_FILE_NAME),
            "package-supplied junk",
        )
        .unwrap();
        let receipt = InstallReceipt {
            requested: "./source".into(),
            resolved: source.display().to_string(),
            archive_sha256: None,
        };
        let runtime = PluginRuntime::new(None).unwrap();
        let package = runtime
            .install_with_receipt(&source, &catalog, Some(&receipt))
            .unwrap();
        assert_eq!(
            InstallReceipt::read(&package.package_path).unwrap(),
            Some(receipt)
        );
        // Installing an installed local directory must not inherit stale provenance.
        runtime
            .install_with_receipt(&package.package_path, &catalog, None)
            .unwrap();
        assert_eq!(InstallReceipt::read(&package.package_path).unwrap(), None);
        assert_eq!(CatalogScan::scan(&catalog).packages.len(), 1);
        assert!(CatalogScan::scan(&catalog).diagnostics.is_empty());
        fs::write(temp.path().join("settings.json"), "settings").unwrap();
        fs::create_dir(temp.path().join("plugin-state")).unwrap();
        fs::write(temp.path().join("plugin-state/value"), "state").unwrap();
        runtime.remove_package(id, &catalog).unwrap();
        assert!(!package.package_path.exists());
        assert_eq!(
            fs::read_to_string(temp.path().join("settings.json")).unwrap(),
            "settings"
        );
        assert_eq!(
            fs::read_to_string(temp.path().join("plugin-state/value")).unwrap(),
            "state"
        );
        assert!(runtime.remove_package("../escape", &catalog).is_err());
    }

    #[test]
    fn managed_update_validates_before_replacing_installed_bytes() {
        static COMPONENT: std::sync::LazyLock<Vec<u8>> =
            std::sync::LazyLock::new(|| mimir_test_support::guest("tool_catalog"));
        let temp = tempfile::tempdir().unwrap();
        let catalog = temp.path().join("catalog");
        let initial_root = temp.path().join("initial");
        let update_root = temp.path().join("update");
        let id = "com.example.transactional";
        install(&initial_root, id, &manifest(id), "plugin.wasm");
        fs::write(
            initial_root.join(id).join("plugin.wasm"),
            COMPONENT.as_slice(),
        )
        .unwrap();

        let runtime = PluginRuntime::new(None).unwrap();
        let installed = runtime
            .install_with_receipt(&initial_root.join(id), &catalog, None)
            .unwrap();
        let installed_bytes = fs::read(&installed.artifact).unwrap();

        install(
            &update_root,
            id,
            &manifest(id).replace("1.2.3", "2.0.0"),
            "plugin.wasm",
        );
        fs::write(update_root.join(id).join("plugin.wasm"), b"not a component").unwrap();
        let error = runtime
            .install_with_receipt(&update_root.join(id), &catalog, None)
            .unwrap_err();

        assert!(error.contains("cannot compile Component Model artifact"));
        assert_eq!(
            fs::read(catalog.join(id).join("plugin.wasm")).unwrap(),
            installed_bytes
        );
        assert_eq!(
            CatalogScan::scan(&catalog).packages[0].version,
            Version::new(1, 2, 3)
        );
    }

    #[test]
    fn manifest_names_packages_and_artifact_escape_is_rejected() {
        let temp = tempfile::tempdir().unwrap();
        install(
            temp.path(),
            "com.example.wrong",
            &manifest("com.example.other"),
            "plugin.wasm",
        );
        let outside = temp.path().join("outside.wasm");
        fs::write(&outside, b"outside").unwrap();
        let escape = temp.path().join("com.example.escape");
        fs::create_dir_all(&escape).unwrap();
        fs::write(
            escape.join(MANIFEST_FILE_NAME),
            manifest("com.example.escape").replace("plugin.wasm", "../outside.wasm"),
        )
        .unwrap();

        let scan = CatalogScan::scan(temp.path());

        assert_eq!(scan.packages.len(), 1);
        assert_eq!(scan.packages[0].id, "com.example.other");
        assert!(
            scan.diagnostics
                .iter()
                .any(|diagnostic| diagnostic.message.contains("outside"))
        );
    }
}
