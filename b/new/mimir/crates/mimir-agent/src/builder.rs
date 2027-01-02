// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::path::PathBuf;
use std::sync::Arc;

use mimir_memory::{JsonlSessionStore, UsageJournal};
use mimir_provider::Provider;
#[cfg(test)]
use mimir_tools::Tool;

use crate::{
    Agent, AgentIntegrations, ConversationState, Message, MimirError, ModelSettings,
    PromptSettings, RuntimeSettings, Usage, observations::ObservationPublisher,
};

pub struct AgentBuilder {
    provider: Option<Arc<dyn Provider>>,

    model_catalog: Option<mimir_provider::catalog::ModelProviderCatalog>,

    summary_provider: Option<Arc<dyn Provider>>,
    summary_model: Option<String>,
    summary_max_output_tokens: Option<u32>,
    summary_options: mimir_provider::ProviderOptions,
    execution_provider_id: Option<String>,
    tools: mimir_tools::ToolCatalogView,
    prompt_context: mimir_tools::prompt_context::PromptContextRegistry,
    model: ModelSettings,
    prompts: PromptSettings,
    runtime: BuilderRuntimeSettings,
    integrations: BuilderIntegrations,
    conversation: BuilderConversationState,
    interception: crate::AgentInterception,

    observation_broker: Option<crate::SessionObservationBroker>,
    observation_agent_id: Option<String>,
    observation_parent_agent_id: Option<String>,
}

struct BuilderRuntimeSettings {
    tools: Option<Arc<crate::ToolExecutionRuntime>>,
    tool_runtime_state: Option<mimir_tools::ToolRuntimeState>,
    working_dir: Option<PathBuf>,
    tool_output_artifact_dir: Option<PathBuf>,
    cancel_token: Option<tokio_util::sync::CancellationToken>,
    boundary_input_source: Option<Arc<dyn Fn() -> Vec<crate::RunInput> + Send + Sync>>,

    tool_extensions: mimir_tools::Extensions,
}

struct BuilderIntegrations {
    memory: Option<Arc<JsonlSessionStore>>,
    usage_journal: Option<Arc<UsageJournal>>,
}

#[derive(Default)]
struct BuilderConversationState {
    session_id: Option<String>,

    root_session_id: Option<String>,
    cache_scope_id: Option<String>,
    initial_messages: Option<Vec<Message>>,
}

impl Default for AgentBuilder {
    fn default() -> Self {
        Self {
            provider: None,

            model_catalog: None,

            summary_provider: None,
            summary_model: None,
            summary_max_output_tokens: None,
            summary_options: mimir_provider::ProviderOptions::default(),
            execution_provider_id: None,
            tools: mimir_tools::ToolCatalog::new().view(),

            prompt_context: mimir_tools::prompt_context::PromptContextRegistry::new(),
            model: ModelSettings {
                model: None,
                max_tokens: 16384,
                temperature: None,
                reasoning: parking_lot::Mutex::default(),
                openai: mimir_provider::OpenAiProviderOptions::default(),
            },
            prompts: PromptSettings::default(),
            runtime: BuilderRuntimeSettings {
                tools: None,
                tool_runtime_state: None,
                working_dir: None,
                tool_output_artifact_dir: None,
                cancel_token: None,
                boundary_input_source: None,

                tool_extensions: mimir_tools::Extensions::default(),
            },
            integrations: BuilderIntegrations {
                memory: None,
                usage_journal: None,
            },
            observation_broker: None,
            observation_agent_id: None,
            observation_parent_agent_id: None,

            interception: crate::AgentInterception::default(),

            conversation: BuilderConversationState::default(),
        }
    }
}

impl AgentBuilder {
    /// `source` must not block and must claim inputs once; the host keeps them until `SteeringApplied` or failure.
    #[must_use]
    pub fn boundary_input_source(
        mut self,
        source: Arc<dyn Fn() -> Vec<crate::RunInput> + Send + Sync>,
    ) -> Self {
        self.runtime.boundary_input_source = Some(source);
        self
    }

    #[must_use]
    pub fn provider(mut self, provider: impl Provider + 'static) -> Self {
        self.provider = Some(Arc::new(provider));
        self
    }

    #[must_use]
    pub fn shared_provider(mut self, provider: Arc<dyn Provider>) -> Self {
        self.provider = Some(provider);
        self
    }

    #[must_use]
    pub fn model_catalog(mut self, catalog: mimir_provider::catalog::ModelProviderCatalog) -> Self {
        self.model_catalog = Some(catalog);
        self
    }

    #[must_use]
    pub fn shared_summary_provider(
        mut self,
        provider: Arc<dyn Provider>,
        model: impl Into<String>,
        max_output_tokens: Option<u32>,
        options: mimir_provider::ProviderOptions,
    ) -> Self {
        self.summary_provider = Some(provider);
        self.summary_model = Some(model.into());
        self.summary_max_output_tokens = max_output_tokens;
        self.summary_options = options;
        self
    }

    /// Selects an auxiliary summary model from the same session catalog.
    #[must_use]
    pub fn shared_summary_model(
        mut self,
        model: impl Into<String>,
        max_output_tokens: Option<u32>,
        options: mimir_provider::ProviderOptions,
    ) -> Self {
        self.summary_model = Some(model.into());
        self.summary_max_output_tokens = max_output_tokens;
        self.summary_options = options;
        self
    }

    #[must_use]
    pub fn execution_provider_id(mut self, provider_id: impl Into<String>) -> Self {
        self.execution_provider_id = Some(provider_id.into());
        self
    }

    #[must_use]
    pub fn tool_catalog(mut self, tools: mimir_tools::ToolCatalogView) -> Self {
        self.tools = tools;
        self
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn tool(self, tool: impl Tool + 'static) -> Self {
        self.tools
            .catalog()
            .add(
                mimir_tools::ToolOwner::new("mimir.agent.test"),
                Arc::new(tool),
            )
            .expect("test tool name must be unique");
        self
    }

    #[must_use]
    pub fn prompt_context_registry(
        mut self,
        registry: mimir_tools::prompt_context::PromptContextRegistry,
    ) -> Self {
        self.prompt_context = registry;
        self
    }

    /// Sets role instructions rendered separately from project guidelines.
    #[must_use]
    pub fn role_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.prompts.role_prompt = Some(prompt.into());
        self
    }

    #[must_use]
    pub fn model(mut self, m: impl Into<String>) -> Self {
        self.model.model = Some(m.into());
        self
    }

    #[must_use]
    pub fn max_tokens(mut self, n: u32) -> Self {
        self.model.max_tokens = n;
        self
    }

    #[must_use]
    pub fn temperature(mut self, t: f32) -> Self {
        self.model.temperature = Some(t);
        self
    }

    #[must_use]
    pub fn thinking_budget(mut self, tokens: u32) -> Self {
        self.model.reasoning.get_mut().thinking_budget = Some(tokens);
        self
    }

    #[must_use]
    pub fn reasoning_effort(mut self, effort: mimir_provider::registry::ReasoningEffort) -> Self {
        self.model.reasoning.get_mut().effort = Some(effort);
        self
    }

    #[must_use]
    pub fn openai_options(mut self, options: mimir_provider::OpenAiProviderOptions) -> Self {
        self.model.openai = options;
        self
    }

    #[must_use]
    pub fn openai_reasoning_summary(
        mut self,
        summary: mimir_provider::OpenAiReasoningSummary,
    ) -> Self {
        self.model.openai.reasoning_summary = Some(summary);
        self
    }

    #[must_use]
    pub fn openai_text_verbosity(mut self, verbosity: mimir_provider::OpenAiTextVerbosity) -> Self {
        self.model.openai.text_verbosity = Some(verbosity);
        self
    }

    #[must_use]
    pub fn openai_service_tier(mut self, tier: mimir_provider::OpenAiServiceTier) -> Self {
        self.model.openai.service_tier = Some(tier);
        self
    }

    #[must_use]
    pub fn openai_oauth_transport(
        mut self,
        transport: mimir_provider::OpenAiOauthTransport,
    ) -> Self {
        self.model.openai.oauth_transport = Some(transport);
        self
    }

    #[must_use]
    pub fn working_dir(mut self, p: impl Into<PathBuf>) -> Self {
        self.runtime.working_dir = Some(p.into());
        self
    }

    #[must_use]
    pub fn tool_output_artifact_dir(mut self, p: impl Into<PathBuf>) -> Self {
        self.runtime.tool_output_artifact_dir = Some(p.into());
        self
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn memory(mut self, memory: JsonlSessionStore) -> Self {
        self.integrations.memory = Some(Arc::new(memory));
        self
    }

    #[must_use]
    pub fn shared_memory(mut self, memory: Arc<JsonlSessionStore>) -> Self {
        self.integrations.memory = Some(memory);
        self
    }

    #[must_use]
    pub fn shared_usage_journal(mut self, journal: Arc<UsageJournal>) -> Self {
        self.integrations.usage_journal = Some(journal);
        self
    }

    #[must_use]
    pub fn root_session_id(mut self, id: impl Into<String>) -> Self {
        self.conversation.root_session_id = Some(id.into());
        self
    }
    #[must_use]
    pub fn session_id(mut self, id: impl Into<String>) -> Self {
        self.conversation.session_id = Some(id.into());
        self
    }

    /// Uses a shared logical prompt-cache scope independently of session persistence.
    #[must_use]
    pub fn cache_scope_id(mut self, id: impl Into<String>) -> Self {
        self.conversation.cache_scope_id = Some(id.into());
        self
    }

    #[must_use]
    pub fn agent_interception(mut self, interception: crate::AgentInterception) -> Self {
        self.interception = interception;
        self
    }

    #[must_use]
    pub fn observation_broker(
        mut self,
        broker: crate::SessionObservationBroker,
        agent_id: impl Into<String>,
        parent_agent_id: Option<String>,
    ) -> Self {
        self.observation_broker = Some(broker);
        self.observation_agent_id = Some(agent_id.into());
        self.observation_parent_agent_id = parent_agent_id;
        self
    }

    #[must_use]
    pub fn cancel_token(mut self, token: tokio_util::sync::CancellationToken) -> Self {
        self.runtime.cancel_token = Some(token);
        self
    }

    #[must_use]
    pub fn with_messages(mut self, msgs: Vec<Message>) -> Self {
        self.conversation.initial_messages = Some(msgs);
        self
    }

    #[must_use]
    pub fn tool_extensions(mut self, extensions: mimir_tools::Extensions) -> Self {
        self.runtime.tool_extensions = extensions;
        self
    }

    /// A runtime shared through [`Self::tool_runtime`] keeps its own state and ignores this.
    #[must_use]
    pub fn tool_runtime_state(mut self, state: mimir_tools::ToolRuntimeState) -> Self {
        self.runtime.tool_runtime_state = Some(state);
        self
    }

    /// Shares the owning session's tool state with this agent.
    #[must_use]
    pub fn tool_runtime(mut self, runtime: Arc<crate::ToolExecutionRuntime>) -> Self {
        self.runtime.tools = Some(runtime);
        self
    }

    /// Returns an error when no provider is configured.
    #[expect(
        clippy::too_many_lines,
        reason = "agent assembly validates and transfers each configured service in one construction boundary"
    )]
    pub fn build(mut self) -> mimir_types::Result<Agent> {
        let execution_model = self
            .model
            .model
            .clone()
            .unwrap_or_else(|| "claude-sonnet-4-6".to_string());
        let mut model_registrations = Vec::new();
        let (model_catalog, execution_model) = if let Some(catalog) = self.model_catalog {
            let selection = catalog.model(&execution_model).ok_or_else(|| {
                MimirError::Config(format!(
                    "Selected model `{execution_model}` is not in the Model Provider Catalog"
                ))
            })?;
            (catalog, selection.id)
        } else {
            let provider = self
                .provider
                .ok_or_else(|| MimirError::Config("Provider is required".into()))?;
            let provider_id = self
                .execution_provider_id
                .unwrap_or_else(|| provider.name().to_string());
            let execution_model = execution_model
                .strip_prefix(&format!("{provider_id}/"))
                .unwrap_or(&execution_model)
                .to_string();
            let descriptor = mimir_provider::catalog::ModelDescriptor {
                id: execution_model.clone(),
                name: None,
                context_window: Some(provider.context_window(&execution_model)),
                context_window_measured: false,
                max_output_tokens: None,
                capabilities: provider.capabilities(&execution_model),
                thinking_level_map: None,
                thinking_toggle: false,
                cache_hints: provider.cache_hint_policy(),
            };
            let catalog = mimir_provider::catalog::ModelProviderCatalog::new();
            let factory = Arc::new(mimir_provider::catalog::NativeProviderFactory::from_models(
                vec![(descriptor.clone(), Arc::clone(&provider))],
            ));
            model_registrations.push(catalog.register_models(
                "native-agent",
                &provider_id,
                factory,
                vec![descriptor],
            )?);
            (catalog, format!("{provider_id}/{execution_model}"))
        };
        self.model.model = Some(execution_model.clone());
        let summary_provider = self.summary_provider;
        let summary_model = self
            .summary_model
            .unwrap_or_else(|| execution_model.clone());
        let working_dir = self
            .runtime
            .working_dir
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

        let session_id = self
            .conversation
            .session_id
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        let cache_scope_id = self
            .conversation
            .cache_scope_id
            .unwrap_or_else(|| session_id.clone());
        let root_session_id = self
            .conversation
            .root_session_id
            .unwrap_or_else(|| session_id.clone());
        let cumulative_usage = Arc::new(parking_lot::Mutex::new(Usage::default()));
        let usage_recorder = crate::UsageRecorder::new(
            self.integrations.usage_journal.clone(),
            root_session_id.clone(),
            session_id.clone(),
        );
        let summary = Arc::new(
            match summary_provider {
                Some(provider) => crate::summary_runtime::SummaryRuntime::new(
                    provider,
                    &summary_model,
                    self.summary_max_output_tokens,
                    self.summary_options,
                    cache_scope_id.clone(),
                    session_id.clone(),
                ),
                None => crate::summary_runtime::SummaryRuntime::new_catalog(
                    model_catalog.clone(),
                    &summary_model,
                    self.summary_max_output_tokens,
                    self.summary_options,
                    cache_scope_id.clone(),
                    session_id.clone(),
                    working_dir.clone(),
                )?,
            }
            .with_usage_recorder(usage_recorder),
        );
        let tools = if let Some(tools) = self.runtime.tools {
            tools
        } else {
            let mut runtime = crate::ToolExecutionRuntime::new(
                working_dir,
                &session_id,
                self.runtime.tool_output_artifact_dir,
                self.integrations.memory.clone(),
            )?;
            if let Some(state) = self.runtime.tool_runtime_state {
                runtime.tool_runtime = state;
            }
            Arc::new(runtime)
        };

        let observation_agent_id = self
            .observation_agent_id
            .unwrap_or_else(|| session_id.clone());
        let observations = ObservationPublisher::new(
            self.observation_broker.unwrap_or_default(),
            root_session_id.clone(),
            observation_agent_id,
            self.observation_parent_agent_id,
        );

        Ok(Agent {
            model_runtime: crate::model_runtime::ModelRuntime::new(model_catalog)
                .pin_primary(&execution_model)?,
            _model_registrations: model_registrations,
            tools: self.tools,
            interception: self.interception,

            prompt_context: self.prompt_context,
            model: self.model,
            prompts: self.prompts,
            runtime: Arc::new(RuntimeSettings {
                tools,

                tool_extensions: self.runtime.tool_extensions,

                image_cache: parking_lot::Mutex::new(std::collections::HashMap::new()),
                history_compression: crate::history_compression::HistoryProcessor::new(),
                summary,
                cancel_token: self.runtime.cancel_token.unwrap_or_default(),
                active_run_cancel: Arc::new(parking_lot::Mutex::new(None)),
                active_run_idle: tokio::sync::Notify::new(),
                active_run_tasks: parking_lot::Mutex::new(Vec::new()),
                latest_plan_lifecycle: parking_lot::Mutex::new(None),
                boundary_input_source: self.runtime.boundary_input_source,
            }),
            integrations: AgentIntegrations {
                memory: self.integrations.memory,
                usage_journal: self.integrations.usage_journal,
            },

            observations,

            conversation: ConversationState {
                session_id: Some(session_id),

                root_session_id,
                cache_scope_id,
                messages: Arc::new(parking_lot::Mutex::new(
                    self.conversation.initial_messages.unwrap_or_default(),
                )),
                cumulative_usage,
                auxiliary_usage: Arc::new(parking_lot::Mutex::new(Usage::default())),
            },
        })
    }
}
