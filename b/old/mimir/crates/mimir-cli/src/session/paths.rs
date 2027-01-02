// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use mimir_provider::registry::{ProviderSpec, ThinkingLevelMap};
use mimir_tools::web_search::WebSearchProvider;

use crate::config::ConfigStore;
use crate::observability::AgentTraceSettings;
use crate::trust::{DefaultProjectTrust, ProjectTrustInteraction, ProjectTrustStore};

pub(crate) fn tool_output_artifact_dir(
    session_dir: &Path,
    session_id: &str,
) -> mimir_types::Result<PathBuf> {
    mimir_memory::validate_session_id(session_id)?;
    Ok(session_dir
        .join("artifacts")
        .join("sessions")
        .join(session_id))
}

pub(crate) fn subagent_journal_dir(session_dir: &Path, session_id: &str) -> PathBuf {
    session_dir.join("subagents").join(session_id)
}

pub(crate) fn subagent_tool_output_artifact_dir(
    session_artifact_dir: &Path,
    run_id: &str,
) -> mimir_types::Result<PathBuf> {
    mimir_memory::validate_session_id(run_id)?;
    Ok(session_artifact_dir.join("subagents").join(run_id))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SummaryModelSettings {
    pub provider: String,
    pub model: String,
    pub thinking_effort: Option<ThinkingEffort>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) enum SummaryDefault {
    #[default]
    Inherit,
    Hosted(Option<SummaryModelSettings>),
}

impl SummaryDefault {
    pub(crate) fn apply(&self, settings: &mut crate::config::MimirSettings) {
        if let Self::Hosted(target) = self {
            settings.summary_model.clone_from(target);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThinkingEffort {
    Off,
    Minimal,
    Low,
    Medium,
    #[default]
    High,
    XHigh,
    Max,
}

impl ThinkingEffort {
    const VALUES: [Self; 7] = [
        Self::Off,
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::XHigh,
        Self::Max,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }

    pub fn next(self) -> Self {
        let index = Self::VALUES
            .iter()
            .position(|effort| *effort == self)
            .unwrap_or_default();
        Self::VALUES[(index + 1) % Self::VALUES.len()]
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Some(Self::Off),
            "minimal" | "min" => Some(Self::Minimal),
            "low" => Some(Self::Low),
            "medium" | "med" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" | "extra-high" | "extra_high" => Some(Self::XHigh),
            "max" | "maximum" => Some(Self::Max),
            _ => None,
        }
    }

    pub fn supported_for_model(
        thinking_toggle: bool,
        thinking_level_map: Option<&ThinkingLevelMap>,
    ) -> Vec<Self> {
        let mut available = Self::VALUES
            .into_iter()
            .filter(|effort| {
                thinking_level_map.is_some_and(|map| map.supports_effort(effort.reasoning_effort()))
            })
            .collect::<Vec<_>>();
        if thinking_toggle {
            if !available.contains(&Self::Off) {
                available.insert(0, Self::Off);
            }
            if !available.iter().any(|effort| *effort != Self::Off) {
                available.push(Self::High);
            }
        }
        available
    }

    pub fn clamp_to(self, available: &[Self]) -> Option<Self> {
        if available.contains(&self) {
            return Some(self);
        }

        let index = Self::VALUES
            .iter()
            .position(|effort| *effort == self)
            .unwrap_or_default();
        Self::VALUES[index..]
            .iter()
            .chain(Self::VALUES[..index].iter().rev())
            .copied()
            .find(|candidate| available.contains(candidate))
    }

    pub fn next_for_model(
        self,
        thinking_toggle: bool,
        thinking_level_map: Option<&ThinkingLevelMap>,
    ) -> Option<Self> {
        let available = Self::supported_for_model(thinking_toggle, thinking_level_map);
        if available.is_empty() {
            return None;
        }
        let index = available
            .iter()
            .position(|effort| *effort == self)
            .map_or(0, |index| index + 1);
        available.get(index % available.len()).copied()
    }

    pub const fn reasoning_effort(self) -> mimir_provider::registry::ReasoningEffort {
        match self {
            Self::Off => mimir_provider::registry::ReasoningEffort::Off,
            Self::Minimal => mimir_provider::registry::ReasoningEffort::Minimal,
            Self::Low => mimir_provider::registry::ReasoningEffort::Low,
            Self::Medium => mimir_provider::registry::ReasoningEffort::Medium,
            Self::High => mimir_provider::registry::ReasoningEffort::High,
            Self::XHigh => mimir_provider::registry::ReasoningEffort::XHigh,
            Self::Max => mimir_provider::registry::ReasoningEffort::Max,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct SessionModelCatalog(pub(crate) mimir_provider::catalog::ModelProviderCatalog);

impl PartialEq for SessionModelCatalog {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

#[derive(Debug, Clone, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag records an independent setting"
)]
pub struct SessionConfig {
    pub id: String,
    pub dir: PathBuf,
    pub cwd: PathBuf,
    pub agent_dir: PathBuf,
    pub thinking_effort: ThinkingEffort,
    pub(crate) default_thinking_effort: ThinkingEffort,
    /// Whether the person set the effort, so a server's own default is not overridden.
    pub(crate) thinking_chosen: bool,
    /// The provider and model whose local server offers a thinking switch.
    pub(crate) thinking_switch: Option<(String, String)>,
    pub default_provider: Option<String>,
    pub default_model: Option<String>,
    pub summary_model: Option<SummaryModelSettings>,
    pub(crate) summary_default: SummaryDefault,
    pub hidden_models: HashMap<String, Vec<String>>,
    pub custom_providers: HashMap<String, ProviderSpec>,

    pub(crate) model_catalog: SessionModelCatalog,
    pub default_project_trust: DefaultProjectTrust,
    pub web_search_provider: WebSearchProvider,
    pub web_tools: bool,
    pub approve_changes: bool,
    pub(crate) subagents: crate::config::SubagentSettings,

    pub theme_name: String,
    /// Trust resolved at launch; read it through [`Self::project_trusted_now`].
    pub project_trusted: bool,
    /// Replaces launch trust once resources appear in a folder trusted only because nothing needed trust.
    pub(crate) project_trust_fallback: Option<bool>,
    pub trace: AgentTraceSettings,
}

impl SessionConfig {
    pub fn new() -> Self {
        Self::new_with_config_warnings().0
    }

    pub fn new_with_config_warnings() -> (Self, Vec<String>) {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let store = ConfigStore::from_env();
        Self::for_cwd_with_launch_options(&store, cwd, None, ProjectTrustInteraction::Headless)
    }

    pub fn new_with_launch_options(
        store: &ConfigStore,
        project_trust_override: Option<bool>,
        interaction: ProjectTrustInteraction,
    ) -> (Self, Vec<String>) {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        Self::for_cwd_with_launch_options(store, cwd, project_trust_override, interaction)
    }

    pub fn for_cwd_with_launch_options(
        store: &ConfigStore,
        cwd: impl Into<PathBuf>,
        project_trust_override: Option<bool>,
        interaction: ProjectTrustInteraction,
    ) -> (Self, Vec<String>) {
        Self::for_cwd_with_summary_default(
            store,
            cwd,
            project_trust_override,
            interaction,
            SummaryDefault::Inherit,
        )
    }

    pub(crate) fn for_cwd_with_summary_default(
        store: &ConfigStore,
        cwd: impl Into<PathBuf>,
        project_trust_override: Option<bool>,
        interaction: ProjectTrustInteraction,
        summary_default: SummaryDefault,
    ) -> (Self, Vec<String>) {
        // One folder identity for every frontend, so a session started in one is found by the others.
        let cwd = mimir_memory::session_cwd(&cwd.into());
        let mut config = Self::with_id(&cwd, mimir_memory::new_session_id());
        config.agent_dir = store.agent_dir().to_path_buf();

        let (mut settings, mut warnings) = store.load_global_settings();
        summary_default.apply(&mut settings);
        config.summary_default = summary_default;
        let trust_store = ProjectTrustStore::new(store.agent_dir());
        let (project_trusted, trust_warnings) = crate::trust::resolve_project_trust(
            &cwd,
            &trust_store,
            settings.default_project_trust,
            project_trust_override,
            interaction,
        );
        warnings.extend(trust_warnings);

        if project_trusted {
            ConfigStore::apply_project_settings(&cwd, &mut settings, &mut warnings);
        }
        config.project_trusted = project_trusted;
        config.project_trust_fallback = crate::trust::unneeded_trust_fallback(
            &cwd,
            &trust_store,
            settings.default_project_trust,
            project_trust_override,
        );
        config.apply_settings(settings);
        (config, warnings)
    }

    pub fn with_id(cwd: impl Into<PathBuf>, id: impl Into<String>) -> Self {
        let cwd = cwd.into();
        let dir = mimir_memory::session_dir_for_cwd(&cwd);
        Self {
            id: id.into(),
            dir,
            cwd,
            agent_dir: ConfigStore::from_env().agent_dir().to_path_buf(),
            thinking_effort: ThinkingEffort::default(),
            default_thinking_effort: ThinkingEffort::default(),
            thinking_chosen: false,
            thinking_switch: None,
            default_provider: None,
            default_model: None,
            summary_model: None,
            summary_default: SummaryDefault::Inherit,
            hidden_models: HashMap::new(),
            custom_providers: HashMap::new(),

            model_catalog: SessionModelCatalog::default(),
            default_project_trust: DefaultProjectTrust::default(),
            web_search_provider: WebSearchProvider::default(),
            web_tools: false,
            approve_changes: false,
            subagents: crate::config::SubagentSettings::default(),

            theme_name: crate::ui::theme::DEFAULT_THEME_NAME.to_string(),
            project_trusted: true,
            project_trust_fallback: None,
            trace: AgentTraceSettings::from_env(),
        }
    }
    /// Fails when the session id is not one safe path component.
    pub fn tool_output_artifact_dir(&self) -> mimir_types::Result<PathBuf> {
        tool_output_artifact_dir(&self.dir, &self.id)
    }

    pub(crate) fn subagent_tool_output_artifact_dir(
        &self,
        run_id: &str,
    ) -> mimir_types::Result<PathBuf> {
        subagent_tool_output_artifact_dir(&self.tool_output_artifact_dir()?, run_id)
    }

    pub(crate) fn subagent_journal_dir(&self) -> PathBuf {
        subagent_journal_dir(&self.dir, &self.id)
    }

    /// Defaults to `traces/`: every `.jsonl` file beside the journals is listed as a session.
    pub fn trace_path(&self) -> PathBuf {
        self.trace
            .dir
            .clone()
            .unwrap_or_else(|| self.dir.join("traces"))
            .join(format!("{}.trace.jsonl", self.id))
    }

    pub fn project_trusted_now(&self) -> bool {
        crate::trust::trusted_now(&self.cwd, self.project_trusted, self.project_trust_fallback)
    }

    pub(crate) fn load_settings(
        &self,
        store: &ConfigStore,
        snapshot: Option<&crate::config::ModelsDevCatalogSnapshot>,
    ) -> (crate::config::MimirSettings, Vec<String>) {
        store.load_settings_with_catalog(
            &self.cwd,
            self.project_trusted_now(),
            snapshot,
            &self.summary_default,
        )
    }

    pub(crate) fn apply_settings(&mut self, settings: crate::config::MimirSettings) {
        self.thinking_effort = settings.thinking_effort;
        self.default_thinking_effort = settings.thinking_effort;
        self.thinking_chosen = settings.thinking_chosen;
        self.default_provider = settings.default_provider;
        self.default_model = settings.default_model;
        self.summary_model = settings.summary_model;
        self.hidden_models = settings.hidden_models;
        // Only Studio knows its local models; settings files never hold them.
        let studio = self
            .custom_providers
            .remove_entry(crate::runtime::studio_local::PROVIDER);
        self.custom_providers = settings.custom_providers;
        self.custom_providers.extend(studio);
        self.default_project_trust = settings.default_project_trust;
        self.web_search_provider = settings.web_search_provider;
        self.web_tools = settings.web_tools;
        self.approve_changes = settings.approve_changes;
        self.subagents = settings.subagents;

        self.theme_name = settings.theme_name;
    }
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self::new()
    }
}
