// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

use mimir_plugin::{CatalogScan, DiagnosticSeverity, FoundationDiagnostic, Frontend, Package};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value};

use crate::{config::ConfigStore, trust::ProjectResource};

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum PluginUsageGrant {
    Denied,
    CurrentSession,
    #[default]
    Global,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SelectedPlugin {
    pub(crate) package: Package,
    pub(crate) config: Value,
    pub(crate) usage: PluginUsageGrant,
    pub(crate) memory_limit: mimir_plugin::GuestMemoryLimit,
    /// `None` keeps the runtime default.
    pub(crate) activation_timeout: Option<std::time::Duration>,
    pub(crate) artifact: ArtifactStamp,
}

/// Size, modification time and (on Unix) inode of `plugin.wasm`; a rebuild or replacement changes it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ArtifactStamp {
    len: u64,
    modified: Option<std::time::SystemTime>,
    inode: u64,
}

impl ArtifactStamp {
    pub(crate) fn read(path: &Path) -> Self {
        let Ok(metadata) = fs::metadata(path) else {
            return Self::default();
        };
        #[cfg(unix)]
        let inode = std::os::unix::fs::MetadataExt::ino(&metadata);
        #[cfg(not(unix))]
        let inode = 0;
        Self {
            len: metadata.len(),
            modified: metadata.modified().ok(),
            inode,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct PluginSelectionPlan {
    selected: Vec<SelectedPlugin>,
    diagnostics: Vec<String>,
    blocked_ids: BTreeSet<String>,
    block_all: bool,
    disabled_ids: BTreeSet<String>,
    service_selection_failed: bool,
}

impl PluginSelectionPlan {
    pub(crate) fn selected(&self) -> &[SelectedPlugin] {
        &self.selected
    }

    pub(crate) fn diagnostics(&self) -> &[String] {
        &self.diagnostics
    }

    pub(crate) fn service_selection_failed(&self) -> bool {
        self.service_selection_failed
    }

    pub(crate) fn blocks_removal(&self, id: &str) -> bool {
        self.block_all || self.blocked_ids.contains(id)
    }

    /// Invalid sources retain old mounts.
    pub(crate) fn desired(&self) -> super::host::Desired<SelectedPlugin> {
        use super::host::Retained;
        super::host::Desired {
            items: self.selected.clone(),
            retained: if self.block_all {
                Retained::All
            } else {
                Retained::Ids(self.blocked_ids.clone())
            },
            diagnostics: self.diagnostics.clone(),
        }
    }
}

pub(crate) fn log_directory(agent_dir: &Path) -> PathBuf {
    agent_dir.join("logs").join("plugins")
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "startup drains owned diagnostics into frontend-attributed messages"
)]
pub(crate) fn startup_diagnostic(
    diagnostic: FoundationDiagnostic,
    frontend: Frontend,
) -> Option<String> {
    tracing::debug!(diagnostic = %diagnostic.attributed(frontend), "plugin startup diagnostic");
    match diagnostic.severity {
        DiagnosticSeverity::Info => None,
        DiagnosticSeverity::Warning | DiagnosticSeverity::Error => Some(format!(
            "{} {} ({}): {}",
            diagnostic.plugin_id,
            diagnostic.severity.as_str(),
            diagnostic.code,
            diagnostic.message,
        )),
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct SettingsEnvelope {
    enabled: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_config")]
    config: ConfigOverride,
    usage: Option<PluginUsageGrant>,
    #[serde(rename = "memoryLimitMiB")]
    memory_limit: Option<mimir_plugin::GuestMemoryLimit>,
    #[serde(rename = "activationTimeoutSecs")]
    activation_timeout_secs: Option<u32>,
}

#[derive(Clone, Debug, Default)]
struct PluginSettings {
    entries: BTreeMap<String, SettingsEnvelope>,
    invalid_ids: std::collections::BTreeSet<String>,
    invalid_all: bool,
}

impl PluginSettings {
    fn invalid_for(&self, id: &str) -> bool {
        self.invalid_all || self.invalid_ids.contains(id)
    }
}

#[derive(Clone, Debug, Default)]
struct ConfigOverride(Option<Value>);

fn deserialize_config<'de, D>(deserializer: D) -> Result<ConfigOverride, D::Error>
where
    D: Deserializer<'de>,
{
    Value::deserialize(deserializer).map(|value| ConfigOverride(Some(value)))
}

/// Rereads both trusted sources on every call so revocation applies to already-mounted plugins.
pub(crate) fn current_plugin_usage_grant(
    store: &ConfigStore,
    cwd: &Path,
    project_trusted: bool,
    plugin_id: &str,
) -> PluginUsageGrant {
    let mut diagnostics = Vec::new();
    let global = read_plugin_settings(&store.settings_path(), &mut diagnostics);
    let project = if project_trusted {
        read_plugin_settings(&ProjectResource::Settings.path(cwd), &mut diagnostics)
    } else {
        PluginSettings::default()
    };
    if global.invalid_for(plugin_id) || project.invalid_for(plugin_id) {
        return PluginUsageGrant::Denied;
    }
    let global = global.entries.get(plugin_id);
    let project = project.entries.get(plugin_id);
    let enabled = global.and_then(|entry| entry.enabled).unwrap_or(true)
        && project.and_then(|entry| entry.enabled).unwrap_or(true);
    if !enabled {
        return PluginUsageGrant::Denied;
    }
    project
        .and_then(|entry| entry.usage)
        .or_else(|| global.and_then(|entry| entry.usage))
        .unwrap_or_default()
}

pub(crate) fn select_plugins(
    store: &ConfigStore,
    cwd: &Path,
    project_trusted: bool,
    frontend: Frontend,
    lifetime: mimir_plugin::PluginLifetime,
) -> PluginSelectionPlan {
    PluginSelectionPlan::from_catalog(
        store,
        cwd,
        project_trusted,
        frontend,
        lifetime,
        &CatalogScan::scan(&store.agent_dir().join("plugins")),
    )
}

impl PluginSelectionPlan {
    pub(crate) fn from_catalog(
        store: &ConfigStore,
        cwd: &Path,
        project_trusted: bool,
        frontend: Frontend,
        lifetime: mimir_plugin::PluginLifetime,
        catalog: &CatalogScan,
    ) -> Self {
        let catalog_root = store.agent_dir().join("plugins");
        let CatalogScan {
            packages,
            diagnostics: catalog_diagnostics,
        } = catalog;
        let mut blocked_ids = catalog_diagnostics
            .iter()
            .filter_map(|diagnostic| {
                diagnostic.plugin_id.clone().or_else(|| {
                    diagnostic
                        .package_path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .filter(|id| mimir_plugin::valid_plugin_id(id))
                        .map(str::to_owned)
                })
            })
            .collect::<BTreeSet<_>>();
        let mut block_all = catalog_diagnostics.iter().any(|diagnostic| {
            diagnostic.plugin_id.is_none() && diagnostic.package_path == catalog_root
        });
        let mut diagnostics = catalog_diagnostics
            .iter()
            .map(mimir_plugin::Diagnostic::attributed)
            .collect::<Vec<_>>();

        let global = read_plugin_settings(&store.settings_path(), &mut diagnostics);
        let project = if project_trusted && lifetime == mimir_plugin::PluginLifetime::Session {
            read_plugin_settings(&ProjectResource::Settings.path(cwd), &mut diagnostics)
        } else {
            PluginSettings::default()
        };

        block_all |= global.invalid_all || project.invalid_all;
        blocked_ids.extend(global.invalid_ids.iter().cloned());
        blocked_ids.extend(project.invalid_ids.iter().cloned());
        let explicitly_disabled = global
            .entries
            .iter()
            .filter_map(|(id, settings)| (settings.enabled == Some(false)).then_some(id.clone()))
            .chain(project.entries.iter().filter_map(|(id, settings)| {
                (settings.enabled == Some(false)).then_some(id.clone())
            }))
            .collect::<BTreeSet<_>>();
        for id in &explicitly_disabled {
            blocked_ids.remove(id);
        }
        // A lifetime or frontend mismatch is a declaration, not a problem, so it gets no diagnostic.
        let mut selected = packages
            .iter()
            .filter(|package| package.lifetime == lifetime && package.frontends.contains(&frontend))
            .filter_map(|package| {
                select_package(
                    package,
                    &global,
                    &project,
                    &mut diagnostics,
                    &mut blocked_ids,
                )
            })
            .collect::<Vec<_>>();
        selected.sort_by(|left, right| left.package.id.cmp(&right.package.id));
        let admitted = selected.len();
        reject_service_cycles(&mut selected, &mut diagnostics);
        let service_selection_failed = selected.len() != admitted;
        diagnostics.sort();
        PluginSelectionPlan {
            selected,
            diagnostics,
            blocked_ids,
            block_all,
            disabled_ids: explicitly_disabled,
            service_selection_failed,
        }
    }
}

/// Drops plugins in a service loop: `requires` never activates, `optional` reactivates forever.
fn reject_service_cycles(selected: &mut Vec<SelectedPlugin>, diagnostics: &mut Vec<String>) {
    // The first plugin (by id) to provide a service keeps it.
    let mut providers = BTreeMap::new();
    let mut duplicates = BTreeSet::new();
    for plugin in selected.iter() {
        for service in &plugin.package.services.provides {
            if let Some(owner) = providers.get(service.as_str()) {
                diagnostics.push(attributed(
                    &plugin.package.id,
                    "services",
                    &format!("service {service} is already provided by {owner}"),
                ));
                duplicates.insert(plugin.package.id.clone());
            } else {
                providers.insert(service.as_str(), plugin.package.id.as_str());
            }
        }
    }
    let uses = |plugin: &SelectedPlugin| {
        let services = &plugin.package.services;
        services
            .requires
            .iter()
            .chain(&services.optional)
            .filter_map(|service| providers.get(service.as_str()).copied())
            .collect::<BTreeSet<_>>()
    };
    let edges = selected
        .iter()
        .map(|plugin| (plugin.package.id.as_str(), uses(plugin)))
        .collect::<BTreeMap<_, _>>();
    let reaches = |from: &str, to: &str| {
        let mut stack = vec![from];
        let mut seen = BTreeSet::new();
        while let Some(id) = stack.pop() {
            for next in edges.get(id).into_iter().flatten().copied() {
                if next == to {
                    return true;
                }
                if seen.insert(next) {
                    stack.push(next);
                }
            }
        }
        false
    };
    let cyclic = edges
        .keys()
        .copied()
        .filter(|id| reaches(id, id))
        .collect::<BTreeSet<_>>();
    let mut cyclic = cyclic
        .into_iter()
        .map(str::to_owned)
        .collect::<BTreeSet<_>>();
    for plugin in selected
        .iter()
        .filter(|plugin| cyclic.contains(&plugin.package.id))
    {
        let others = cyclic
            .iter()
            .filter(|id| {
                **id != plugin.package.id
                    && reaches(id, &plugin.package.id)
                    && reaches(&plugin.package.id, id)
            })
            .map(String::as_str)
            .collect::<Vec<_>>();
        diagnostics.push(attributed(
            &plugin.package.id,
            "services",
            &format!(
                "[services] form a dependency cycle with {}",
                others.join(", ")
            ),
        ));
    }
    cyclic.extend(duplicates);
    selected.retain(|plugin| !cyclic.contains(&plugin.package.id));
}

pub(crate) fn check_configuration_schema(package: &Package) -> Result<(), String> {
    package
        .configuration_schema
        .as_ref()
        .map_or(Ok(()), |schema| {
            jsonschema::validator_for(schema)
                .map(drop)
                .map_err(|error| format!("invalid configuration_schema: {error}"))
        })
}

fn validate_configuration(schema: &Value, config: &Value) -> Result<(), String> {
    let validator = jsonschema::validator_for(schema)
        .map_err(|error| format!("invalid configuration_schema: {error}"))?;
    let errors = validator
        .iter_errors(config)
        .map(|error| {
            let path = error.instance_path().to_string();
            if path.is_empty() {
                error.to_string()
            } else {
                format!("{path}: {error}")
            }
        })
        .collect::<Vec<_>>();
    if errors.is_empty() {
        Ok(())
    } else {
        Err(format!("invalid configuration: {}", errors.join("; ")))
    }
}

fn select_package(
    package: &Package,
    global: &PluginSettings,
    project: &PluginSettings,
    diagnostics: &mut Vec<String>,
    blocked_ids: &mut BTreeSet<String>,
) -> Option<SelectedPlugin> {
    if global.invalid_for(&package.id) || project.invalid_for(&package.id) {
        return None;
    }
    let global = global.entries.get(&package.id);
    let project = project.entries.get(&package.id);
    let enabled = global.and_then(|settings| settings.enabled).unwrap_or(true)
        && project
            .and_then(|settings| settings.enabled)
            .unwrap_or(true);
    if !enabled {
        diagnostics.push(attributed(
            &package.id,
            "selection",
            "disabled by effective settings",
        ));
        return None;
    }
    let mut config = Value::Object(Map::new());
    if let Some(defaults) = &package.configuration {
        merge_json(&mut config, defaults);
    }
    if let Some(value) = global.and_then(|settings| settings.config.0.as_ref()) {
        merge_json(&mut config, value);
    }
    if let Some(value) = project.and_then(|settings| settings.config.0.as_ref()) {
        merge_json(&mut config, value);
    }
    config.sort_all_objects();
    if let Some(schema) = &package.configuration_schema
        && let Err(error) = validate_configuration(schema, &config)
    {
        diagnostics.push(attributed(&package.id, "configuration", &error));
        // Like invalid settings, a bad configuration keeps the working mount.
        blocked_ids.insert(package.id.clone());
        return None;
    }
    // Trusted project settings override global ones field by field.
    Some(SelectedPlugin {
        memory_limit: project
            .and_then(|settings| settings.memory_limit)
            .or_else(|| global.and_then(|settings| settings.memory_limit))
            .unwrap_or_default(),
        activation_timeout: project
            .and_then(|settings| settings.activation_timeout_secs)
            .or_else(|| global.and_then(|settings| settings.activation_timeout_secs))
            .map(|secs| std::time::Duration::from_secs(u64::from(secs))),
        artifact: ArtifactStamp::read(&package.artifact),
        package: package.clone(),
        config,
        usage: project
            .and_then(|settings| settings.usage)
            .or_else(|| global.and_then(|settings| settings.usage))
            .unwrap_or_default(),
    })
}

/// Saving does not apply the settings to live plugins.
pub(crate) fn save_plugin_settings(
    store: &ConfigStore,
    cwd: &Path,
    project_trusted: bool,
    entry: &crate::config::JsonEntry,
    value: Value,
) -> Result<(), String> {
    let id = entry.key();
    let document = entry.document();
    if !mimir_plugin::valid_plugin_id(id) {
        return Err("invalid plugin ID".into());
    }
    let is_at = |path: &Path| document.is_at(path).map_err(|error| error.to_string());
    if !is_at(&store.settings_path())? {
        if !project_trusted || !is_at(&ProjectResource::Settings.path(cwd))? {
            return Err("plugin policy target is not a trusted settings source".into());
        }
        let catalog = CatalogScan::scan(&store.agent_dir().join("plugins"));
        if catalog.packages.iter().any(|package| {
            package.id == id && package.lifetime == mimir_plugin::PluginLifetime::Runtime
        }) {
            return Err("runtime-lifetime plugin policy is global only".into());
        }
    }
    serde_json::from_value::<SettingsEnvelope>(value.clone())
        .map_err(|_| "invalid plugin settings envelope".to_string())?;
    entry
        .write(Some(value))
        .map(drop)
        .map_err(|error| error.to_string())
}

fn read_plugin_settings(path: &Path, diagnostics: &mut Vec<String>) -> PluginSettings {
    let source = match fs::read_to_string(path) {
        Ok(source) => source,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return PluginSettings::default();
        }
        Err(error) => {
            diagnostics.push(attributed(
                &path.display().to_string(),
                "settings",
                &format!("cannot read settings: {error}"),
            ));
            return PluginSettings {
                invalid_all: true,
                ..PluginSettings::default()
            };
        }
    };
    let root: Value = match serde_json::from_str(&source) {
        Ok(root) => root,
        Err(error) => {
            diagnostics.push(attributed(
                &path.display().to_string(),
                "settings",
                &format!("invalid settings JSON: {error}"),
            ));
            return PluginSettings {
                invalid_all: true,
                ..PluginSettings::default()
            };
        }
    };
    let Some(entries) = root.get("plugins") else {
        return PluginSettings::default();
    };
    let Some(entries) = entries.as_object() else {
        diagnostics.push(attributed(
            &path.display().to_string(),
            "settings",
            "plugins must be an object keyed by plugin ID",
        ));
        return PluginSettings {
            invalid_all: true,
            ..PluginSettings::default()
        };
    };

    let mut parsed = PluginSettings::default();
    for (id, value) in entries {
        if !mimir_plugin::valid_plugin_id(id) {
            diagnostics.push(attributed(
                id,
                "settings",
                &format!(
                    "settings key in {} is not a valid plugin ID",
                    path.display()
                ),
            ));
            parsed.invalid_ids.insert(id.clone());
            continue;
        }
        match serde_json::from_value::<SettingsEnvelope>(value.clone()) {
            Ok(envelope) => {
                parsed.entries.insert(id.clone(), envelope);
            }
            Err(error) => {
                diagnostics.push(attributed(
                    id,
                    "settings",
                    &format!("invalid plugin settings in {}: {error}", path.display()),
                ));
                parsed.invalid_ids.insert(id.clone());
            }
        }
    }
    parsed
}

fn merge_json(base: &mut Value, overlay: &Value) {
    match (base, overlay) {
        (Value::Object(base), Value::Object(overlay)) => {
            for (key, value) in overlay {
                match base.get_mut(key) {
                    Some(base_value) => merge_json(base_value, value),
                    None => {
                        base.insert(key.clone(), value.clone());
                    }
                }
            }
        }
        (base, overlay) => base.clone_from(overlay),
    }
}

fn attributed(subject: &str, stage: &str, message: &str) -> String {
    format!("{subject} · {stage}: {message}")
}
