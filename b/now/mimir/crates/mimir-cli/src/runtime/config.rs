// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::{runtime::SessionHost, session::ThinkingEffort};
use mimir_agent::SessionMode;

/// Setup diagnostics are private: keep them separate until the frontend boundary.
#[derive(Debug, Clone)]
pub(crate) enum ConfigurationError {
    InvalidSelection(String),
    InvalidState(String),
    Setup(std::sync::Arc<color_eyre::eyre::Report>),
}

impl std::fmt::Display for ConfigurationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidSelection(message) | Self::InvalidState(message) => {
                formatter.write_str(message)
            }
            Self::Setup(error) => std::fmt::Display::fmt(error, formatter),
        }
    }
}

impl std::error::Error for ConfigurationError {}

impl From<ConfigurationError> for String {
    fn from(error: ConfigurationError) -> Self {
        error.to_string()
    }
}

impl From<color_eyre::eyre::Report> for ConfigurationError {
    fn from(error: color_eyre::eyre::Report) -> Self {
        Self::Setup(std::sync::Arc::new(error))
    }
}

#[derive(Debug, Clone)]
pub(crate) struct SessionConfiguration {
    pub(crate) settings: crate::session::SessionConfig,
    pub(crate) selected: EffectiveConfig,
    pub(crate) providers: Vec<ProviderChoice>,
    /// Exact selection kept for explicit recovery, not a fallback identity.
    pub(crate) unavailable: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct ProviderChoice {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) default_model: String,
    pub(crate) models: Vec<ModelChoice>,
}

#[derive(Debug, Clone)]
pub(crate) struct ModelChoice {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) api_model: String,
    pub(crate) context_window: Option<u64>,
    pub(crate) max_output_tokens: Option<u32>,
    pub(crate) supports_images: bool,
    pub(crate) default_reasoning: Option<ThinkingEffort>,
    pub(crate) preserve_thinking: Option<bool>,
    pub(crate) reasoning: Vec<ThinkingEffort>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EffectiveConfig {
    pub(crate) mode: SessionMode,
    pub(crate) provider: Option<String>,
    pub(crate) model: Option<String>,
    pub(crate) reasoning: ThinkingEffort,
    pub(crate) preserve_thinking: Option<bool>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct SessionConfigChange {
    pub(crate) settings: Option<crate::session::SessionConfig>,
    pub(crate) mode: Option<SessionMode>,
    pub(crate) provider: Option<String>,
    pub(crate) model: Option<String>,
    pub(crate) reasoning: Option<ThinkingEffort>,
    pub(crate) preserve_thinking: Option<bool>,
}

impl EffectiveConfig {
    pub(crate) fn apply_model_preferences(&self, config: &mut crate::session::SessionConfig) {
        if let Some(value) = self.preserve_thinking
            && self.provider.as_deref() == Some(super::host::studio_local::PROVIDER)
            && let Some(provider) = config
                .custom_providers
                .get_mut(super::host::studio_local::PROVIDER)
            && let Some(model) = std::sync::Arc::make_mut(&mut provider.models)
                .iter_mut()
                .find(|model| Some(model.id.as_str()) == self.model.as_deref())
        {
            model
                .body_params
                .insert("preserve_thinking".into(), serde_json::json!(value));
        }
    }

    pub(crate) fn persistence_entries(&self) -> Vec<mimir_memory::SessionAppendItem> {
        let mut entries = Vec::new();
        if let (Some(provider), Some(model)) = (&self.provider, &self.model) {
            entries.push(mimir_memory::SessionAppendItem::BranchState(
                mimir_types::SessionBranchState {
                    provider: provider.clone(),
                    model: model.clone(),
                    reasoning: Some(self.reasoning.as_str().to_string()),
                    preserve_thinking: self.preserve_thinking,
                },
            ));
        }
        entries.push(mimir_memory::SessionAppendItem::Mode(self.mode));
        entries
    }
}

impl SessionConfiguration {
    pub(crate) fn from_host(host: &SessionHost, mode: SessionMode) -> Self {
        let providers = provider_choices(host.config());
        let mut state = Self {
            settings: host.config().clone(),
            selected: EffectiveConfig {
                mode,
                provider: host
                    .connected_provider
                    .as_ref()
                    .map(|connection| connection.provider_id().into()),
                model: host
                    .connected_provider
                    .as_ref()
                    .map(|connection| connection.model().into()),
                reasoning: host.config().thinking_effort,
                preserve_thinking: None,
            },
            providers,
            unavailable: None,
        };
        state.selected.preserve_thinking = state
            .current_model()
            .and_then(|model| model.preserve_thinking);
        if state.selected.provider.as_deref() == Some(super::host::studio_local::PROVIDER) {
            state.selected.preserve_thinking = state
                .settings
                .custom_providers
                .get(super::host::studio_local::PROVIDER)
                .and_then(|provider| {
                    provider
                        .models
                        .iter()
                        .find(|model| Some(model.id.as_str()) == state.selected.model.as_deref())
                })
                .and_then(|model| model.body_params.get("preserve_thinking"))
                .and_then(serde_json::Value::as_bool)
                .or(state.selected.preserve_thinking);
        }
        if state.selected.model.is_some() {
            state.selected.reasoning = state
                .selected
                .reasoning
                .clamp_to(state.current_reasoning())
                .unwrap_or(state.selected.reasoning);
        }
        state
    }

    pub(crate) fn effective(&self) -> EffectiveConfig {
        self.selected.clone()
    }

    pub(crate) fn restore_projection(
        &mut self,
        projection: &mimir_memory::SessionProjectionSnapshot,
    ) -> Result<(), String> {
        let mut restored = self.clone();
        if let Some(mode) = projection.mode {
            restored.selected.mode = mode;
        }
        if let Some(branch) = &projection.branch_state {
            restored.unavailable = None;
            if restored
                .select_model(&branch.provider, Some(&branch.model))
                .is_err()
            {
                restored.selected.provider = Some(branch.provider.clone());
                restored.selected.model = Some(branch.model.clone());
                restored.unavailable = Some("Selected model is unavailable. Refresh models, then retry or select a replacement.".into());
            }
            restored.selected.preserve_thinking = if restored.unavailable.is_some() {
                branch.preserve_thinking
            } else {
                restored
                    .current_model()
                    .and_then(|model| model.preserve_thinking)
                    .map(|default| branch.preserve_thinking.unwrap_or(default))
            };
            if let Some(value) = branch.reasoning.as_deref() {
                let requested = ThinkingEffort::parse(value)
                    .ok_or_else(|| "saved reasoning level is invalid".to_string())?;
                restored.selected.reasoning = requested
                    .clamp_to(restored.current_reasoning())
                    .unwrap_or(requested);
            }
        }
        *self = restored;
        Ok(())
    }

    pub(crate) fn apply(&mut self, change: &SessionConfigChange) -> Result<(), String> {
        let mut next = self.clone();
        if let Some(settings) = &change.settings {
            next.settings = settings.clone();
        }
        if change.settings.is_some() || change.provider.is_some() || change.model.is_some() {
            next.providers = provider_choices(&next.settings);
        }
        if change.provider.is_some() || change.model.is_some() {
            let provider = change
                .provider
                .as_deref()
                .or(self.selected.provider.as_deref())
                .ok_or("select a provider before selecting a model")?;
            next.select_model(provider, change.model.as_deref())?;
        }
        if change.settings.is_some() {
            next.reconcile_preservation();
        }
        let mut selected = next.effective();
        // A settings reload can withdraw a saved level; explicit user effort below is never clamped.
        if change.settings.is_some() {
            selected.reasoning = selected
                .reasoning
                .clamp_to(next.current_reasoning())
                .unwrap_or(selected.reasoning);
        }
        if let Some(mode) = change.mode {
            selected.mode = mode;
        }
        if let Some(reasoning) = change.reasoning {
            if next.selected.model.is_some() && next.current_reasoning().is_empty() {
                return Err("selected model has no declared reasoning controls".into());
            }
            selected.reasoning = reasoning;
        }
        if let Some(preserve) = change.preserve_thinking {
            selected.preserve_thinking = Some(preserve);
        }
        next.set(selected)?;
        *self = next;
        Ok(())
    }

    pub(crate) fn set(&mut self, selected: EffectiveConfig) -> Result<(), String> {
        let (Some(provider_id), Some(model_id)) = (&selected.provider, &selected.model) else {
            if selected.provider.is_some() || selected.model.is_some() {
                return Err("provider and model must be selected together".into());
            }
            if selected.preserve_thinking.is_some() {
                return Err("select a model before preserving thinking".into());
            }
            self.selected = selected;
            return Ok(());
        };
        let model = self
            .providers
            .iter()
            .find(|provider| &provider.id == provider_id)
            .ok_or("selected provider is unavailable")?
            .models
            .iter()
            .find(|model| &model.id == model_id)
            .ok_or("selected model is unavailable")?;
        if selected.preserve_thinking.is_some() && model.preserve_thinking.is_none() {
            return Err("selected model does not support preserving thinking".into());
        }
        if !model.reasoning.is_empty() && !model.reasoning.contains(&selected.reasoning) {
            return Err("selected reasoning level is unavailable for this model".into());
        }
        self.selected = selected;
        self.unavailable = None;
        Ok(())
    }

    /// A different model resets to its native default, never a remembered override.
    pub(crate) fn select_model(
        &mut self,
        provider: &str,
        model: Option<&str>,
    ) -> Result<(), String> {
        let provider = self
            .providers
            .iter()
            .find(|choice| choice.id == provider)
            .ok_or("selected provider is unavailable")?;
        let id = model.unwrap_or(&provider.default_model);
        let model = provider
            .models
            .iter()
            .find(|choice| choice.id == id)
            .ok_or("selected model is unavailable")?;
        let changed = self.selected.provider.as_deref() != Some(provider.id.as_str())
            || self.selected.model.as_deref() != Some(model.id.as_str());
        self.selected.provider = Some(provider.id.clone());
        self.selected.model = Some(model.id.clone());
        if changed {
            self.selected.reasoning = model.default_reasoning.unwrap_or_default();
            self.selected.preserve_thinking = model.preserve_thinking;
        }
        Ok(())
    }

    pub(crate) fn reconcile_preservation(&mut self) {
        if let Some(model) = self.current_model() {
            self.selected.preserve_thinking = model
                .preserve_thinking
                .map(|default| self.selected.preserve_thinking.unwrap_or(default));
        }
    }

    pub(crate) fn current_models(&self) -> &[ModelChoice] {
        self.providers
            .iter()
            .find(|provider| Some(provider.id.as_str()) == self.selected.provider.as_deref())
            .map_or(&[], |provider| provider.models.as_slice())
    }

    pub(crate) fn current_model(&self) -> Option<&ModelChoice> {
        self.current_models()
            .iter()
            .find(|model| Some(model.id.as_str()) == self.selected.model.as_deref())
    }

    pub(crate) fn current_reasoning(&self) -> &[ThinkingEffort] {
        self.current_model()
            .map_or(&[], |model| model.reasoning.as_slice())
    }
}

pub(crate) fn provider_choices(config: &crate::session::SessionConfig) -> Vec<ProviderChoice> {
    let registry = crate::llm::connection::registry_for_session(config);
    let mut providers = registry
        .providers()
        .iter()
        .filter(|provider| {
            !crate::llm::connection::provider_is_externally_registered(config, &provider.id)
        })
        .cloned()
        .map(|provider| {
            let mut models = std::sync::Arc::unwrap_or_clone(provider.models);
            if models
                .iter()
                .all(|model| model.id != provider.default_model)
            {
                models.push(mimir_provider::registry::ModelSpec::new(
                    provider.default_model.clone(),
                ));
            }
            let models = models
                .into_iter()
                .map(|model| {
                    let reasoning = ThinkingEffort::supported_for_model(
                        model.thinking_toggle,
                        model.thinking_level_map.as_ref(),
                    );
                    let preserve_thinking = (provider.id == super::host::studio_local::PROVIDER)
                        .then_some(model.preserve_thinking_default)
                        .flatten();
                    ModelChoice {
                        preserve_thinking,
                        name: model.name.unwrap_or_else(|| model.id.clone()),
                        api_model: model.api_model_id.unwrap_or_else(|| model.id.clone()),
                        context_window: model.context_window,
                        max_output_tokens: model.max_output_tokens,
                        supports_images: model.capabilities.vision,
                        id: model.id,
                        default_reasoning: config.default_thinking_effort.clamp_to(&reasoning),
                        reasoning,
                    }
                })
                .collect::<Vec<_>>();
            ProviderChoice {
                id: provider.id,
                name: provider.name,
                default_model: provider.default_model,
                models,
            }
        })
        .collect::<Vec<_>>();

    for contributed in config.model_catalog.0.models() {
        // Retained session generations must not resurrect models removed by a settings refresh.
        if contributed.owner.starts_with("native-session:") {
            continue;
        }
        let provider = if let Some(provider) = providers
            .iter_mut()
            .find(|provider| provider.id == contributed.provider_id)
        {
            provider
        } else {
            providers.push(ProviderChoice {
                id: contributed.provider_id.clone(),
                name: contributed.provider_display_name,
                default_model: contributed.model.id.clone(),
                models: Vec::new(),
            });
            providers
                .last_mut()
                .expect("contributed provider was inserted")
        };
        if provider
            .models
            .iter()
            .any(|model| model.id == contributed.model.id)
        {
            continue;
        }
        let model = contributed.model;
        let reasoning = ThinkingEffort::supported_for_model(
            model.thinking_toggle,
            model.thinking_level_map.as_ref(),
        );
        provider.models.push(ModelChoice {
            preserve_thinking: None,
            name: model.name.unwrap_or_else(|| model.id.clone()),
            api_model: model.id.clone(),
            context_window: model.context_window,
            max_output_tokens: model.max_output_tokens,
            supports_images: model.capabilities.vision,
            id: model.id,
            default_reasoning: config.default_thinking_effort.clamp_to(&reasoning),
            reasoning,
        });
    }

    for provider in &mut providers {
        provider
            .models
            .sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.id.cmp(&b.id)));
    }
    providers.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.id.cmp(&b.id)));
    providers
}
