// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

pub(crate) mod command_interception;

pub(crate) mod guest_interception;

pub(crate) mod guest_interception_codec;
pub(crate) mod guest_presentation_codec;

pub(crate) mod guest_tools;

pub(crate) mod tools;

#[cfg(test)]
mod tests;

use crate::config::ConfigStore;

use crate::llm::connection::Connection;
use crate::mcp::{McpRuntime, McpToolAccess};
use crate::observability::AgentTraceRecorder;
use crate::session::SessionConfig;
use crate::subagents::runs::{SubagentBuildRequest, SubagentRuns};

use mimir_agent::profiles::{AgentMcpScope, AgentToolFilter};
use mimir_memory::{JsonlSessionStore, UsageJournal};
use std::{path::Path, sync::Arc};

#[cfg(test)]
use self::tools::session_tool_catalog;
use self::tools::{
    catalog_available_tool_names, catalog_installed_tool_names, tool_view_for_agent,
};

#[derive(Clone)]
pub(crate) struct MimirAgentBuilder {
    session: SessionConfig,

    explicit_summary_connection: Option<Connection>,

    usage_journal: Arc<UsageJournal>,
    mcp: McpRuntime,

    tool_catalog: mimir_tools::ToolCatalog,

    prompt_context: mimir_tools::prompt_context::PromptContextRegistry,

    observation_broker: mimir_agent::SessionObservationBroker,

    interception: mimir_agent::AgentInterception,

    tool_extensions: mimir_tools::Extensions,
    tool_runtime: Option<Arc<mimir_agent::ToolExecutionRuntime>>,
    #[cfg(test)]
    provider_registrations: Vec<Arc<mimir_provider::catalog::ProviderRegistration>>,
}

impl std::fmt::Debug for MimirAgentBuilder {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MimirAgentBuilder")
            .field("session_id", &self.session.id)
            .finish_non_exhaustive()
    }
}

impl MimirAgentBuilder {
    fn new_with_catalog(
        session: SessionConfig,
        mcp: McpRuntime,
        tool_catalog: mimir_tools::ToolCatalog,
        prompt_context: mimir_tools::prompt_context::PromptContextRegistry,
    ) -> Self {
        let artifact_sessions = session.dir.join("artifacts").join("sessions");
        if let Err(error) =
            mimir_agent::recover_pending_artifact_deletions(&artifact_sessions, &session.dir)
        {
            tracing::warn!(
                target: "mimir_cli",
                error = %error,
                "artifact tombstone startup recovery failed"
            );
        }
        let usage_journal = Arc::new(UsageJournal::new(session.dir.join("usage.jsonl")));
        Self {
            session,
            explicit_summary_connection: None,
            usage_journal,
            mcp,
            tool_catalog,

            prompt_context,

            observation_broker: mimir_agent::SessionObservationBroker::new(),
            interception: mimir_agent::AgentInterception::default(),
            tool_extensions: mimir_tools::Extensions::default(),
            tool_runtime: None,
            #[cfg(test)]
            provider_registrations: Vec::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn new(
        session: SessionConfig,
        mcp: McpRuntime,
        prompt_context: mimir_tools::prompt_context::PromptContextRegistry,
    ) -> Self {
        let runs = SubagentRuns::new(session.id.clone(), session.subagents.max_concurrent, |_| {});
        let tools = session_tool_catalog(&session, runs, mcp.clone(), false);
        Self::new_with_catalog(session, mcp, tools.catalog, prompt_context)
    }

    pub(crate) fn with_tool_runtime(
        mut self,
        runtime: Arc<mimir_agent::ToolExecutionRuntime>,
    ) -> Self {
        self.tool_runtime = Some(runtime);
        self
    }

    pub(crate) fn with_tool_extensions(mut self, extensions: mimir_tools::Extensions) -> Self {
        self.tool_extensions = extensions;
        self
    }

    fn agent_tool_extensions(&self) -> mimir_tools::Extensions {
        self.tool_extensions.fork()
    }

    pub(crate) fn for_session(
        session: SessionConfig,
        mcp: McpRuntime,
        tool_catalog: mimir_tools::ToolCatalog,
        prompt_context: mimir_tools::prompt_context::PromptContextRegistry,
        config_store: &ConfigStore,
        credentials: &std::collections::HashMap<
            String,
            mimir_provider::registry::ProviderCredential,
        >,
    ) -> (Self, Option<String>) {
        let (explicit_summary_connection, warning) =
            crate::llm::connection::configured_summary_connection(&session, credentials);
        let mut builder = Self::new_with_catalog(session, mcp, tool_catalog, prompt_context);
        builder.usage_journal = Arc::new(UsageJournal::new(config_store.usage_journal_path()));
        builder.explicit_summary_connection = explicit_summary_connection;
        (builder, warning)
    }
    #[cfg(test)]
    pub(crate) fn with_test_provider(
        mut self,
        provider_id: impl Into<String>,
        model_id: &str,
        thinking_level_map: Option<mimir_provider::registry::ThinkingLevelMap>,
        provider: Arc<dyn mimir_provider::Provider>,
    ) -> Self {
        let models = vec![(
            mimir_provider::catalog::ModelDescriptor {
                context_window: Some(provider.context_window(model_id)),
                context_window_measured: false,
                capabilities: provider.capabilities(model_id),
                thinking_level_map,
                thinking_toggle: false,
                cache_hints: provider.cache_hint_policy(),
                id: model_id.to_string(),
                name: None,
                max_output_tokens: None,
            },
            provider,
        )];
        let descriptors = models.iter().map(|(model, _)| model.clone()).collect();
        let registration = self
            .session
            .model_catalog
            .0
            .register_models(
                "cli-test-provider",
                provider_id,
                Arc::new(mimir_provider::catalog::NativeProviderFactory::from_models(
                    models,
                )),
                descriptors,
            )
            .expect("test provider identity must be unique");
        self.provider_registrations.push(Arc::new(registration));
        self
    }

    pub(crate) fn session(&self) -> &SessionConfig {
        &self.session
    }

    pub(crate) fn mcp_runtime(&self) -> McpRuntime {
        self.mcp.clone()
    }

    pub(crate) fn tool_catalog(&self) -> &mimir_tools::ToolCatalog {
        &self.tool_catalog
    }

    pub(crate) fn prompt_context_snapshot(
        &self,
    ) -> mimir_tools::prompt_context::PromptContextSnapshot {
        self.prompt_context.snapshot()
    }

    pub(crate) fn with_observation_broker(
        mut self,
        broker: mimir_agent::SessionObservationBroker,
    ) -> Self {
        self.observation_broker = broker;
        self
    }

    pub(crate) fn with_agent_interception(
        mut self,
        interception: mimir_agent::AgentInterception,
    ) -> Self {
        self.interception = interception;
        self
    }

    pub(crate) fn build_parent(
        &self,
        request: ParentAgentBuild<'_>,
    ) -> color_eyre::Result<mimir_agent::Agent> {
        self.build(AgentBuild {
            connection: request.connection,
            trace_recorder: request.trace_recorder,
            interactive: request.interactive,
            session_memory: request.session_memory,
            subagents: request.subagents,
            tool_policy: None,
            mcp_access: Some(McpToolAccess::all(false)),
            role_prompt: None,

            thinking_effort: None,
            artifact_dir: self.session.tool_output_artifact_dir()?,

            session_id: self.session.id.clone(),

            observation_agent_id: self.session.id.clone(),
            observation_parent_agent_id: None,
            cache_scope_id: workspace_cache_scope(&self.session.cwd),
            child_attempt: None,
        })
    }

    pub(crate) fn build_subagent(
        &self,
        request: SubagentBuildRequest,
    ) -> color_eyre::Result<mimir_agent::Agent> {
        let SubagentBuildRequest {
            run_id,
            launch,
            attempt,
        } = request;
        let artifact_dir = self.session.subagent_tool_output_artifact_dir(&run_id)?;

        let thinking_effort = launch
            .reasoning_level
            .as_deref()
            .and_then(crate::session::ThinkingEffort::parse);
        let policy = AgentToolFilter::only(launch.effective_tools, std::iter::empty::<String>());
        let mcp_access = self.mcp_access(&launch.mcp_servers)?;
        let role_prompt = subagent_role_prompt(
            &launch.role_prompt,
            launch.role.is_some(),
            launch.plan_eligible,
        );
        self.build(AgentBuild {
            connection: &launch.connection,
            trace_recorder: None,
            interactive: false,
            session_memory: Arc::new(JsonlSessionStore::with_cwd(
                self.session.subagent_journal_dir(),
                &self.session.cwd,
            )),
            subagents: None,
            tool_policy: Some(&policy),
            mcp_access,
            role_prompt: Some(&role_prompt),

            thinking_effort,
            artifact_dir,
            session_id: run_id.clone(),
            observation_agent_id: run_id,
            observation_parent_agent_id: Some(self.session.id.clone()),
            cache_scope_id: workspace_cache_scope(&self.session.cwd),
            child_attempt: Some(attempt),
        })
    }

    fn mcp_access(&self, scope: &AgentMcpScope) -> color_eyre::Result<Option<McpToolAccess>> {
        match scope {
            AgentMcpScope::None => Ok(None),
            AgentMcpScope::All => Ok(Some(McpToolAccess::all(false))),
            AgentMcpScope::Named(names) => {
                let configured = self.mcp.configured_names();
                let unknown = names.difference(&configured).cloned().collect::<Vec<_>>();
                if !unknown.is_empty() {
                    return Err(color_eyre::eyre::eyre!(
                        "subagent references unconfigured MCP server(s): {}",
                        unknown.join(", ")
                    ));
                }
                Ok(Some(McpToolAccess::named(names.clone(), false)))
            }
        }
    }
}

pub(crate) struct ParentAgentBuild<'a> {
    pub(crate) connection: &'a Connection,
    pub(crate) trace_recorder: Option<AgentTraceRecorder>,
    pub(crate) interactive: bool,
    pub(crate) session_memory: Arc<JsonlSessionStore>,
    pub(crate) subagents: Option<SubagentRuns>,
}

struct AgentBuild<'a> {
    connection: &'a Connection,
    trace_recorder: Option<AgentTraceRecorder>,
    interactive: bool,
    session_memory: Arc<JsonlSessionStore>,
    subagents: Option<SubagentRuns>,
    tool_policy: Option<&'a AgentToolFilter>,
    mcp_access: Option<McpToolAccess>,
    role_prompt: Option<&'a str>,

    thinking_effort: Option<crate::session::ThinkingEffort>,
    artifact_dir: std::path::PathBuf,

    session_id: String,

    observation_agent_id: String,
    observation_parent_agent_id: Option<String>,
    cache_scope_id: String,
    child_attempt: Option<Arc<dyn Fn() -> u32 + Send + Sync>>,
}

impl MimirAgentBuilder {
    #[expect(
        clippy::too_many_lines,
        reason = "one composition root keeps provider, tools, cache, and hooks auditable"
    )]
    fn build(&self, request: AgentBuild<'_>) -> color_eyre::Result<mimir_agent::Agent> {
        let AgentBuild {
            connection,
            trace_recorder,
            interactive,
            session_memory,
            subagents,
            tool_policy,
            mcp_access,
            role_prompt,

            thinking_effort,
            artifact_dir,

            session_id,

            observation_agent_id,
            observation_parent_agent_id,
            cache_scope_id,
            child_attempt,
        } = request;
        let session = &self.session;
        let summary_connection = self
            .explicit_summary_connection
            .as_ref()
            .unwrap_or(connection);
        let summary_options = reasoning_options_for_connection(
            summary_connection,
            self.explicit_summary_connection.as_ref().and_then(|_| {
                session
                    .summary_model
                    .as_ref()
                    .and_then(|settings| settings.thinking_effort)
            }),
        );

        let capabilities = connection.capabilities();
        let subagents = subagents.filter(|_| session.subagents.enabled);
        let has_subagents = subagents.is_some();
        let delegation = subagents.clone().map(|runs| {
            mimir_agent::DelegationCatalog::new(move || {
                crate::subagents::tools::delegation_catalog(&runs)
            })
        });
        let mcp_access = mcp_access.map(|access| access.with_vision_support(capabilities.vision));
        let mcp_enabled = mcp_access.is_some();
        let catalog = &self.tool_catalog;
        let root = session_id == self.session.id;
        let can_ask_user = root
            && (interactive
                || self
                    .tool_extensions
                    .get::<mimir_tools::ask_user::UserResponderHandle>()
                    .is_some());
        let tool_view = tool_view_for_agent(
            catalog,
            root,
            can_ask_user,
            capabilities.vision,
            has_subagents,
            session.web_tools,
            tool_policy,
            mcp_enabled,
        );
        let installed_tool_names = catalog_installed_tool_names(&tool_view);
        let available_tools = catalog_available_tool_names(&tool_view);

        let mut builder = mimir_agent::Agent::builder()
            .model_catalog(session.model_catalog.0.clone())
            .shared_summary_model(
                summary_connection.display_label(),
                summary_connection.max_output_tokens(),
                summary_options,
            )
            .model(connection.display_label())
            .tool_catalog(tool_view)
            .prompt_context_registry(self.prompt_context.clone())
            .working_dir(session.cwd.clone())
            .shared_memory(session_memory)
            .shared_usage_journal(Arc::clone(&self.usage_journal))
            .root_session_id(session.id.clone())
            .tool_output_artifact_dir(artifact_dir)
            .cache_scope_id(cache_scope_id)
            .session_id(session_id.clone())
            .observation_broker(
                self.observation_broker.clone(),
                observation_agent_id.clone(),
                observation_parent_agent_id,
            )
            .agent_interception(self.interception.clone());

        let notices = root
            .then(|| {
                self.tool_extensions
                    .get::<crate::runtime::notices::SessionNotices>()
            })
            .flatten();
        let follow_ups = root
            .then(|| self.tool_extensions.get::<crate::session::FollowUpQueue>())
            .flatten();
        if subagents.is_some() || notices.is_some() || follow_ups.is_some() {
            builder = builder.boundary_input_source(Arc::new(move || {
                let mut inputs = follow_ups
                    .as_ref()
                    .map_or_else(Vec::new, |queue| queue.claim_realtime(capabilities.vision));
                inputs.extend(boundary_follow_up(subagents.as_ref(), notices.as_deref()));
                inputs
            }));
        }

        if let Some(runtime) = &self.tool_runtime {
            builder = match child_attempt {
                None => builder.tool_runtime(runtime.clone()),
                Some(attempt) => {
                    // Subagents share the root's file access, so no agent reads another's half-done write.
                    let root = runtime.state();
                    builder.tool_runtime_state(
                        mimir_tools::ToolRuntimeState::new()
                            .with_file_access(root.file_access().clone())
                            .with_child_requests(
                                root.user_requests().clone(),
                                session_id.clone(),
                                attempt,
                            ),
                    )
                }
            };
        }
        let tool_extensions = self.agent_tool_extensions();
        if !root {
            // Children answer to their parent, not the session's user or wakeups.
            tool_extensions.remove::<mimir_tools::ask_user::UserResponderHandle>();
            tool_extensions.remove::<mimir_tools::BoundarySignal>();
            tool_extensions.remove::<crate::runtime::notices::SessionNotices>();
        }
        if let Some(access) = mcp_access {
            tool_extensions.insert(access);
        }
        if let Some(delegation) = delegation {
            tool_extensions.insert(delegation);
        }
        builder = builder.tool_extensions(tool_extensions);

        if let Some(role_prompt) = role_prompt {
            builder = builder.role_prompt(role_prompt);
        }

        if let Some(tokens) = connection.max_output_tokens() {
            builder = builder.max_tokens(tokens);
        }

        builder = with_reasoning_limits(builder, session, connection, thinking_effort);

        builder = with_trace(
            builder,
            trace_recorder,
            &self.observation_broker,
            &installed_tool_names,
            &available_tools,
        );

        Ok(builder.build()?)
    }
}

pub(crate) fn boundary_follow_up(
    runs: Option<&SubagentRuns>,
    notices: Option<&crate::runtime::notices::SessionNotices>,
) -> Option<mimir_agent::RunInput> {
    let completions = runs.map(SubagentRuns::take_pending_completions);
    let notices = notices.map(crate::runtime::notices::SessionNotices::take);
    let actions = runs.map(SubagentRuns::take_user_actions);
    let completions = completions.unwrap_or_default();
    let notices = notices.unwrap_or_default();
    let actions = actions.unwrap_or_default();
    if completions.is_empty() && notices.is_empty() && actions.is_empty() {
        return None;
    }
    let workers = runs
        .filter(|_| !completions.is_empty())
        .map(SubagentRuns::session_worker_presentations);
    let input = mimir_agent::RunInput::boundary_follow_up(completions, notices)
        .with_user_subagent_actions(actions);
    Some(match workers {
        Some(workers) => input.with_session_workers(workers),
        None => input,
    })
}

fn subagent_role_prompt(instructions: &str, built_in: bool, read_only: bool) -> String {
    if built_in {
        return instructions.trim().to_string();
    }
    let outcome = if read_only {
        "Return concise findings with concrete evidence and any remaining concerns. Do not modify files."
    } else {
        "Return a concise result that names changed files, verification performed, and any remaining concerns."
    };
    format!(
        "You share the parent agent's working tree. A launch starts a fresh conversation; a continuation reuses retained or restored conversation history.\n\n{}\n\nStay within the delegated scope and preserve existing user changes. {outcome}",
        instructions.trim()
    )
}

fn with_reasoning_limits(
    mut builder: mimir_agent::AgentBuilder,
    session: &SessionConfig,
    connection: &Connection,
    requested_effort: Option<crate::session::ThinkingEffort>,
) -> mimir_agent::AgentBuilder {
    let options = reasoning_options_for_connection(
        connection,
        Some(requested_effort.unwrap_or(session.thinking_effort)),
    );
    if let Some(effort) = options.reasoning_effort {
        builder = builder.reasoning_effort(effort);
    }
    if let Some(tokens) = options.thinking_budget {
        builder = builder.thinking_budget(tokens);
    }
    builder
}

pub(crate) fn reasoning_options_for_connection(
    connection: &Connection,
    requested_effort: Option<crate::session::ThinkingEffort>,
) -> mimir_provider::ProviderOptions {
    let Some(requested_effort) = requested_effort else {
        return mimir_provider::ProviderOptions::default();
    };
    let Some(thinking_effort) =
        requested_effort.clamp_to(&crate::session::ThinkingEffort::supported_for_model(
            connection.thinking_toggle(),
            connection.thinking_level_map(),
        ))
    else {
        return mimir_provider::ProviderOptions::default();
    };
    mimir_provider::ProviderOptions {
        thinking_budget: connection
            .thinking_level_map()
            .and_then(|map| map.budget(thinking_effort.reasoning_effort())),
        reasoning_effort: Some(thinking_effort.reasoning_effort()),
        ..mimir_provider::ProviderOptions::default()
    }
}

fn with_trace(
    builder: mimir_agent::AgentBuilder,
    trace_recorder: Option<AgentTraceRecorder>,
    observation_broker: &mimir_agent::SessionObservationBroker,
    installed_tools: &[String],
    available_tools: &[String],
) -> mimir_agent::AgentBuilder {
    if let Some(trace) = trace_recorder {
        let installed_tools = installed_tools.to_vec();
        let available_tools = available_tools.to_vec();
        observation_broker.enqueue_after_drain(move || {
            trace.record_agent_rebuilt(&installed_tools, &available_tools);
        });
    }
    builder
}

fn workspace_cache_scope(cwd: &Path) -> String {
    cwd.canonicalize()
        .unwrap_or_else(|_| cwd.to_path_buf())
        .to_string_lossy()
        .into_owned()
}

pub(crate) fn guideline_context(cwd: &Path) -> String {
    let files = mimir_memory::instructions::load_all_instruction_files(cwd);
    mimir_memory::instructions::build_instruction_prompt(&files)
}
