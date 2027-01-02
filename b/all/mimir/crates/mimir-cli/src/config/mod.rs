// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::HashMap,
    io,
    path::{Path, PathBuf},
};

use mimir_provider::registry::{ApiFormat, AuthRequirement, ProviderCredential, ProviderSpec};
use mimir_tools::web_search::WebSearchProvider;
use serde_json::{Map, Value, json};

use crate::{
    session::{SummaryDefault, SummaryModelSettings, ThinkingEffort},
    trust::{DefaultProjectTrust, ProjectResource},
};

pub(crate) use self::entry::JsonEntry;
pub(crate) use self::hooks::{HookCatalog, HookEdit};
pub(crate) use self::json_io::{DocumentSnapshot, replace_if_unchanged};
use self::json_io::{object_field, read_optional_json};
pub(crate) use self::models_dev::ModelsDevCatalogSnapshot;
pub(crate) use self::skills::SkillPolicyDocument;

use self::models_dev::{load_models_dev_catalog, refresh_models_dev_catalog};
pub(crate) use self::provider_discovery::same_provider_endpoint;
use self::provider_models::{apply_host_file, apply_models_file};
use self::settings::apply_settings_file;

mod hooks;

mod entry;
mod json_io;
mod model_settings;
mod models_dev;
pub(crate) use model_settings::NativeModelSettings;
mod provider_models;

mod provider_discovery;
mod settings;
mod skills;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum AgentWidgetMode {
    #[default]
    Background,
    Off,
}

impl AgentWidgetMode {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Background => "background",
            Self::Off => "off",
        }
    }

    pub(crate) fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "background" => Some(Self::Background),
            "off" => Some(Self::Off),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SubagentSettings {
    /// Off by default: the subagent tools add tokens to every request.
    pub(crate) enabled: bool,
    pub(crate) widget_mode: AgentWidgetMode,
    pub(crate) max_concurrent: usize,
}

impl Default for SubagentSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            widget_mode: AgentWidgetMode::Background,
            max_concurrent: crate::subagents::runs::DEFAULT_MAX_CONCURRENT,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MimirSettings {
    pub thinking_effort: ThinkingEffort,
    /// Whether a settings file names the effort.
    pub thinking_chosen: bool,
    pub default_provider: Option<String>,
    pub default_model: Option<String>,
    pub summary_model: Option<SummaryModelSettings>,
    pub hidden_models: HashMap<String, Vec<String>>,
    pub custom_providers: HashMap<String, ProviderSpec>,
    pub default_project_trust: DefaultProjectTrust,
    pub web_search_provider: WebSearchProvider,
    pub web_tools: bool,
    /// Whether shell commands and file writes and edits wait for the person's approval; off by default.
    pub approve_changes: bool,
    pub(crate) subagents: SubagentSettings,

    pub theme_name: String,
}

impl Default for MimirSettings {
    fn default() -> Self {
        Self {
            thinking_effort: ThinkingEffort::default(),
            thinking_chosen: false,
            default_provider: None,
            default_model: None,
            summary_model: None,
            hidden_models: HashMap::new(),
            custom_providers: HashMap::new(),
            default_project_trust: DefaultProjectTrust::default(),
            web_search_provider: WebSearchProvider::default(),
            web_tools: false,
            approve_changes: false,
            subagents: SubagentSettings::default(),

            theme_name: crate::ui::theme::DEFAULT_THEME_NAME.to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigStore {
    agent_dir: PathBuf,
}

impl ConfigStore {
    pub fn from_env() -> Self {
        Self::from_agent_dir(mimir_memory::agent_dir())
    }

    pub fn from_agent_dir(agent_dir: impl Into<PathBuf>) -> Self {
        Self {
            agent_dir: agent_dir.into(),
        }
    }

    #[cfg(test)]
    pub fn for_test() -> Self {
        Self::from_agent_dir(std::env::temp_dir().join(format!(
            "mimir-agent-test-{}-{}",
            std::process::id(),
            mimir_memory::new_session_id()
        )))
    }

    pub fn agent_dir(&self) -> &Path {
        &self.agent_dir
    }

    pub fn usage_journal_path(&self) -> PathBuf {
        self.agent_dir.join("usage.jsonl")
    }

    pub fn settings_path(&self) -> PathBuf {
        self.agent_dir.join("settings.json")
    }

    pub fn auth_path(&self) -> PathBuf {
        self.agent_dir.join("auth.json")
    }

    pub fn models_path(&self) -> PathBuf {
        self.agent_dir.join("models.json")
    }

    pub(crate) fn context_window_is_configured(&self, provider_id: &str, model_id: &str) -> bool {
        // Whoever lends a provider also sets its limits.
        let lent = mimir_tools::host_config::path()
            .and_then(|host| read_optional_json(&host, &mut Vec::new()))
            .is_some_and(|host| host["providers"].get(provider_id).is_some());
        lent || read_optional_json(&self.models_path(), &mut Vec::new())
            .as_ref()
            .and_then(|root| {
                root.get("providers")?
                    .get(provider_id)?
                    .get("models")?
                    .as_object()
            })
            .and_then(|models| models.iter().rev().find(|(key, _)| key.trim() == model_id))
            .is_some_and(|(_, model)| {
                model
                    .pointer("/limit/context")
                    .is_some_and(|v| !v.is_null())
            })
    }

    pub fn models_dev_cache_path(&self) -> PathBuf {
        self.agent_dir.join("cache").join("models.dev.catalog.json")
    }

    pub fn provider_discovery_cache_path(&self) -> PathBuf {
        self.agent_dir.join("cache").join("provider-models.json")
    }

    pub(crate) fn provider_discovery_is_stale(&self, provider: &ProviderSpec) -> bool {
        provider_discovery::discovery_is_stale(
            &self.provider_discovery_cache_path(),
            provider,
            std::time::SystemTime::now(),
        )
    }

    pub(crate) fn replace_discovered_provider_models(
        &self,
        provider: &ProviderSpec,
        models: impl IntoIterator<Item = mimir_provider::DiscoveredModel>,
    ) -> io::Result<()> {
        provider_discovery::replace_provider_models(
            &self.provider_discovery_cache_path(),
            provider,
            models,
            std::time::SystemTime::now(),
        )
    }

    pub(crate) async fn refresh_models_dev_catalog(
        &self,
        cancellation: &tokio_util::sync::CancellationToken,
    ) -> Result<Option<ModelsDevCatalogSnapshot>, String> {
        refresh_models_dev_catalog(self, cancellation).await
    }

    pub fn load_settings_with_project(
        &self,
        cwd: &Path,
        include_project: bool,
    ) -> (MimirSettings, Vec<String>) {
        self.load_settings_with_catalog(cwd, include_project, None, &SummaryDefault::Inherit)
    }

    pub(crate) fn load_settings_with_snapshot(
        &self,
        cwd: &Path,
        include_project: bool,
        snapshot: &ModelsDevCatalogSnapshot,
    ) -> (MimirSettings, Vec<String>) {
        self.load_settings_with_catalog(
            cwd,
            include_project,
            Some(snapshot),
            &SummaryDefault::Inherit,
        )
    }

    pub(crate) fn load_settings_with_catalog(
        &self,
        cwd: &Path,
        include_project: bool,
        snapshot: Option<&ModelsDevCatalogSnapshot>,
        summary_default: &SummaryDefault,
    ) -> (MimirSettings, Vec<String>) {
        let mut settings = MimirSettings::default();
        let mut warnings = Vec::new();

        apply_settings_file(&self.settings_path(), &mut settings, &mut warnings);
        summary_default.apply(&mut settings);
        if include_project {
            Self::apply_project_settings(cwd, &mut settings, &mut warnings);
        }
        let cached_catalog;
        let catalog = if let Some(snapshot) = snapshot {
            snapshot.apply(&mut settings, &mut warnings);
            Some(snapshot.catalog())
        } else {
            cached_catalog = load_models_dev_catalog(self, &mut warnings);
            if let Some(catalog) = &cached_catalog {
                catalog.apply(&mut settings, &mut warnings, "models.dev cache");
            }
            cached_catalog.as_ref()
        };
        apply_models_file(&self.models_path(), &mut settings, &mut warnings, catalog);
        if let Some(host) = mimir_tools::host_config::path() {
            apply_host_file(&host, &mut settings, &mut warnings, catalog);
        }

        provider_discovery::apply_cached_provider_discovery(
            &self.provider_discovery_cache_path(),
            &mut settings,
            catalog,
            &mut warnings,
        );
        provider_models::reapply_model_overrides(&self.models_path(), &mut settings, &mut warnings);

        (settings, warnings)
    }

    pub(crate) fn load_global_settings(&self) -> (MimirSettings, Vec<String>) {
        self.load_settings_with_project(Path::new("."), false)
    }

    pub(crate) fn apply_project_settings(
        cwd: &Path,
        settings: &mut MimirSettings,
        warnings: &mut Vec<String>,
    ) {
        apply_settings_file(&ProjectResource::Settings.path(cwd), settings, warnings);
    }

    pub fn save_global_web_search_provider(&self, provider: WebSearchProvider) -> io::Result<()> {
        self.update_global_settings(|root| {
            let runtime_json = object_field(root, "runtime");
            runtime_json.insert(
                "webSearchProvider".to_string(),
                Value::String(provider.as_str().to_string()),
            );
        })
    }

    pub fn save_global_thinking_effort(&self, effort: ThinkingEffort) -> io::Result<()> {
        self.update_global_settings(|root| {
            let model_json = object_field(root, "model");
            model_json.insert(
                "thinkingEffort".to_string(),
                Value::String(effort.as_str().to_string()),
            );
        })
    }

    pub fn save_global_theme(&self, theme_name: &str) -> io::Result<()> {
        self.update_global_settings(|root| {
            let ui_json = object_field(root, "ui");
            ui_json.insert("theme".to_string(), Value::String(theme_name.to_string()));
        })
    }

    pub(crate) fn save_global_subagent_settings(
        &self,
        settings: &SubagentSettings,
    ) -> io::Result<()> {
        self.update_global_settings(|root| {
            let subagents = object_field(root, "subagents");
            subagents.insert("enabled".to_string(), Value::Bool(settings.enabled));
            subagents.insert(
                "widget".to_string(),
                Value::String(settings.widget_mode.as_str().to_string()),
            );
            subagents.insert("maxConcurrent".to_string(), json!(settings.max_concurrent));
        })
    }

    pub fn save_global_default_model(&self, provider_id: &str, model: &str) -> io::Result<()> {
        self.update_global_settings(|root| {
            root.insert(
                "defaultProvider".to_string(),
                Value::String(provider_id.to_string()),
            );
            root.insert("defaultModel".to_string(), Value::String(model.to_string()));
        })
    }

    #[cfg(test)]
    pub fn clear_global_default_model(&self) -> io::Result<()> {
        self.update_global_settings(|root| {
            root.remove("defaultProvider");
            root.remove("defaultModel");
        })
    }

    pub fn toggle_hidden_model(&self, provider_id: &str, model: &str) -> io::Result<bool> {
        self.update_global_settings(|root| {
            let hidden_models = object_field(root, "hiddenModels");
            let mut models = hidden_models
                .get(provider_id)
                .and_then(Value::as_array)
                .map_or_else(Vec::new, |models| {
                    models
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect::<Vec<_>>()
                });

            let hidden = if models.iter().any(|hidden_model| hidden_model == model) {
                models.retain(|hidden_model| hidden_model != model);
                false
            } else {
                models.push(model.to_string());
                models.sort();
                models.dedup();
                true
            };

            if models.is_empty() {
                hidden_models.remove(provider_id);
            } else {
                hidden_models.insert(
                    provider_id.to_string(),
                    Value::Array(models.into_iter().map(Value::String).collect()),
                );
            }
            hidden
        })
    }

    pub fn load_auth(&self) -> (HashMap<String, ProviderCredential>, Vec<String>) {
        let path = self.auth_path();
        let mut warnings = Vec::new();
        let Some(value) = read_optional_json(&path, &mut warnings) else {
            return (HashMap::new(), warnings);
        };

        let Some(providers) = value.as_object() else {
            return (
                HashMap::new(),
                vec![format!("{} is not a JSON object", path.display())],
            );
        };

        let mut credentials = HashMap::new();
        for (provider, auth) in providers {
            match serde_json::from_value::<ProviderCredential>(auth.clone()) {
                Ok(credential) if credential.has_auth_material() => {
                    credentials.insert(provider.clone(), credential);
                }
                Ok(_) => warnings.push(format!(
                    "{} auth entry for {provider} is missing usable credential material",
                    path.display()
                )),
                Err(error) => warnings.push(format!(
                    "{} auth entry for {provider} is invalid: {error}",
                    path.display()
                )),
            }
        }

        (credentials, warnings)
    }

    pub fn save_provider_api_key(&self, provider_id: &str, api_key: &str) -> io::Result<()> {
        self.save_provider_credential(provider_id, &ProviderCredential::api_key(api_key))
    }

    pub fn save_provider_credential(
        &self,
        provider_id: &str,
        credential: &ProviderCredential,
    ) -> io::Result<()> {
        DocumentSnapshot::modify(&self.auth_path(), |root| {
            root.insert(provider_id.to_string(), json!(credential));
            Ok(())
        })
        .map(drop)
    }

    #[cfg(test)]
    pub fn remove_provider_api_key(&self, provider_id: &str) -> io::Result<()> {
        DocumentSnapshot::modify(&self.auth_path(), |root| {
            root.remove(provider_id);
            Ok(())
        })
        .map(drop)
    }

    /// `default_model` is `None` when an edit keeps the provider's saved default.
    pub fn save_custom_provider(
        &self,
        provider_id: &str,
        name: &str,
        base_url: &str,
        auth: AuthRequirement,
        default_model: Option<&str>,
        discovered_models: &[mimir_provider::DiscoveredModel],
    ) -> io::Result<()> {
        if default_model.is_some_and(|model| model.trim().is_empty()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "selected model must not be empty",
            ));
        }
        DocumentSnapshot::modify(&self.models_path(), |root| {
            let providers = object_field(root, "providers");
            let provider = object_field(providers, provider_id);
            provider.insert("name".to_string(), Value::String(name.to_string()));
            provider.insert("baseUrl".to_string(), Value::String(base_url.to_string()));
            provider.insert(
                "api".to_string(),
                Value::String(ApiFormat::OpenAiChatCompletions.as_str().to_string()),
            );
            provider.insert("auth".to_string(), Value::String(auth.as_str().to_string()));
            if let Some(selected_model) = default_model {
                provider.insert(
                    "defaultModel".to_string(),
                    Value::String(selected_model.to_string()),
                );
                // A manually entered model stays explicit even if /models omits it.
                if !discovered_models
                    .iter()
                    .any(|model| model.id == selected_model)
                {
                    object_field(provider, "models")
                        .entry(selected_model.to_string())
                        .or_insert_with(|| Value::Object(Map::new()));
                }
            }
            provider.remove("apiKey");
            Ok(())
        })?;
        let mut endpoint = provider_models::empty_provider(provider_id);
        endpoint.base_url = base_url.to_string();
        self.replace_discovered_provider_models(&endpoint, discovered_models.iter().cloned())
            .map_err(|error| {
                io::Error::new(
                    error.kind(),
                    format!("Provider definition saved, but model cache was not: {error}"),
                )
            })
    }

    fn update_global_settings<T>(
        &self,
        update: impl FnOnce(&mut Map<String, Value>) -> T,
    ) -> io::Result<T> {
        let snapshot = DocumentSnapshot::read(&self.settings_path())?;
        let mut result = None;
        snapshot.update(|root| {
            result = Some(update(root));
            Ok(())
        })?;
        Ok(result.expect("successful update ran the edit"))
    }
}

/// Whether trusted project settings define `hiddenModels`, which replaces the global map.
pub fn project_overrides_hidden_models(cwd: &Path) -> bool {
    std::fs::read_to_string(ProjectResource::Settings.path(cwd))
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .is_some_and(|value| {
            value
                .get("hiddenModels")
                .is_some_and(serde_json::Value::is_object)
        })
}

#[cfg(test)]
mod tests;
