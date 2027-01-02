// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod attachments;
mod configuration;
mod plan;
mod process;
pub(crate) mod studio_local;

mod configured_hooks;
pub(crate) use configured_hooks::ConfiguredHooksSnapshot;

mod plugin_reconcile;
mod reconcile;
use attachments::{ServiceAttachment, TuiAttachment};
pub(crate) use plugin_reconcile::{PluginLoaderSnapshot, ReconcileOutcome};
pub(crate) use reconcile::{Desired, Retained};
mod agent_adapter;
use agent_adapter::{guest_agent_profile_contribution, guest_agent_run_service};
mod mcp;
use mcp::mcp_runtime_service;
mod model;
mod model_configuration;
use model::{model_catalog_source, model_runtime_service};
pub(crate) mod observation;
use observation::guest_observation;
mod subscriptions;
use subscriptions::{
    SessionPersistenceContext, register_persistence_observer, register_trace_observer,
};

#[cfg(test)]
use std::collections::VecDeque;
use std::{
    collections::HashMap,
    sync::{Arc, RwLock},
};

use crate::plan::PlanDocument;
use async_trait::async_trait;
use color_eyre::eyre::{Result, eyre};
#[cfg(test)]
use mimir_agent::events::SessionEvent;
use mimir_agent::{ExecutionWindow, RunInput, SessionMode};

use mimir_plugin::{FoundationHost, PluginRuntime};
use mimir_provider::registry::ProviderCredential;
use mimir_runtime::{
    ActivationScope, Component, ComponentResult, ComponentSpec, Context, MountHandle,
};

#[cfg(test)]
use mimir_runtime::ServiceKey;
use tokio::sync::mpsc;

use crate::{
    agent::{self, ParentAgentBuild},
    config::ConfigStore,
    llm::connection::{self, Connection},
    mcp::{McpRuntime, SessionMcpServer},
    observability::AgentTraceRecorder,
    plan::PlanStore,
    session::{MimirSession, SessionConfig},
    subagents::runs::{
        COMPLETION_FOLLOW_UP_MAX_ITEMS, SubagentCompletion, SubagentRunStatus, SubagentRuns,
    },
};

use super::{PluginSelectionPlan, SessionEventPersistence, SessionFrontend, select_plugins};

/// Created exactly once for one CLI invocation.
#[derive(Clone, Debug)]
pub(crate) struct RuntimeHost {
    config_store: Arc<ConfigStore>,
    pub(crate) frontend: super::SessionFrontend,
    pub(crate) sessions: Arc<super::session_registry::LiveSessions>,
    pub(crate) session_discovery: Arc<mimir_memory::SessionDiscovery>,

    pub(crate) studio_local: Option<studio_local::StudioLocal>,
    model_catalog: mimir_provider::catalog::ModelProviderCatalog,
    agent_profiles: mimir_agent::profiles::AgentProfileCatalog,

    required_session_plugins: Arc<[String]>,
    plugin_runtime: Result<Arc<PluginRuntime>, Arc<str>>,
    commands: crate::commands::HumanCommandRegistry,
    process_plugins: Arc<tokio::sync::Mutex<Option<process::RuntimePlugins>>>,

    plugin_operation: Arc<tokio::sync::Mutex<()>>,
    process_plugin_names: Arc<std::sync::RwLock<Vec<String>>>,
}

const GUEST_OBSERVATION_CAPACITY: usize = 64;

pub(crate) struct SessionHostOpen {
    pub(crate) session_config: SessionConfig,
    pub(crate) mode: SessionMode,

    pub(crate) frontend: SessionFrontend,
    pub(crate) interactive: bool,
    pub(crate) connection: Option<Connection>,

    pub(crate) resolve_default: bool,
    pub(crate) mcp_servers: Vec<SessionMcpServer>,
    pub(crate) require_trace: bool,

    pub(crate) tool_extensions: mimir_tools::Extensions,
}

#[cfg(test)]
pub(crate) struct OpenFault {
    pub(crate) component: Arc<dyn Component>,
    pub(crate) parent_error: Option<&'static str>,
}

pub(crate) enum SessionOpenError {
    /// Validation failed before anything was acquired.
    Rejected(color_eyre::Report),
    /// The host owns everything acquired before the error.
    Composed {
        host: Box<SessionHost>,
        error: color_eyre::Report,
    },
}

struct SessionAcquisition {
    credentials: HashMap<String, ProviderCredential>,
    required_mcp: Vec<String>,
}

impl std::fmt::Debug for SessionOpenError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Rejected(error) => formatter.debug_tuple("Rejected").field(error).finish(),
            Self::Composed { error, .. } => formatter
                .debug_struct("Composed")
                .field("error", error)
                .finish_non_exhaustive(),
        }
    }
}

#[derive(Debug)]
pub(crate) enum SessionHostFollowUp {
    Ready(Vec<mimir_agent::PromptCommandSubagentCompletion>),
    Finished,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SessionHostShutdownOutcome {
    pub(crate) parent: mimir_agent::HostCleanupStatus,
    pub(crate) subagents_settled: bool,
    pub(crate) mcp_settled: bool,

    pub(crate) retired_settled: bool,
    pub(crate) composition: mimir_runtime::Retirement,
}

impl SessionHostShutdownOutcome {
    pub(crate) fn completed(&self) -> bool {
        self.host_completed()
            && self.retired_settled
            && self.composition == mimir_runtime::Retirement::Clean
    }

    pub(crate) fn incomplete_reason(&self) -> String {
        match &self.composition {
            mimir_runtime::Retirement::Failed(failures) => format!(
                "session composition recovery failed: {}",
                failures
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join("; ")
            ),
            _ => "session cleanup did not settle".to_string(),
        }
    }

    const fn host_completed(&self) -> bool {
        matches!(self.parent, mimir_agent::HostCleanupStatus::Completed)
            && self.subagents_settled
            && self.mcp_settled
    }

    const fn already_completed() -> Self {
        Self {
            parent: mimir_agent::HostCleanupStatus::Completed,
            subagents_settled: true,
            mcp_settled: true,

            retired_settled: true,
            composition: mimir_runtime::Retirement::Clean,
        }
    }
}

/// Owns the Context, native resources and agent generations of exactly one logical session.
pub(crate) struct SessionHost {
    pub(crate) session_config: SessionConfig,
    pub(crate) mode: SessionMode,
    /// A session created by plugins is headless even inside a TUI process, so it mounts no TUI-only plugins.
    frontend: SessionFrontend,

    interactive: bool,
    pub(crate) connected_provider: Option<Connection>,
    /// Credential the live agent was built under, used to detect a since-replaced key or login.
    connected_credential: Option<ProviderCredential>,
    pub(crate) trace_recorder: Option<AgentTraceRecorder>,
    pub(crate) memory: Arc<mimir_memory::JsonlSessionStore>,
    pub(crate) session: MimirSession,
    pub(crate) plan_store: PlanStore,
    event_persistence: Arc<tokio::sync::Mutex<SessionEventPersistence>>,

    persistence_context: Arc<RwLock<SessionPersistenceContext>>,
    pub(super) observation_broker: mimir_agent::SessionObservationBroker,
    observation_registrations: Vec<mimir_agent::ObservationRegistration>,

    pub(super) agent_interception: mimir_agent::AgentInterception,
    configured_hooks: configured_hooks::ConfiguredHooks,
    pub(crate) subagents: SubagentRuns,
    pub(crate) mcp: McpRuntime,

    pub(crate) tool_catalog: mimir_tools::ToolCatalog,
    pub(super) tool_runtime: Arc<mimir_agent::ToolExecutionRuntime>,

    prompt_context: mimir_tools::prompt_context::PromptContextRegistry,

    pub(super) commands: crate::commands::HumanCommandRegistry,

    native_prompt_context: crate::skills::NativePromptContext,

    retired_agent_generations: Vec<Arc<mimir_agent::Agent>>,

    web_search: mimir_tools::web_search::WebSearchTool,
    context: Context,
    tui_broker: Option<mimir_plugin::TuiBrokerService>,
    tui_mount: Option<MountHandle>,

    model_catalog_source: Arc<std::sync::RwLock<mimir_provider::catalog::ModelProviderCatalog>>,

    model_runtime_service: mimir_plugin::ModelRuntimeService,

    model_provider_registrations: Vec<mimir_provider::catalog::ProviderRegistration>,

    foundation: Arc<FoundationHost>,
    plugin_loader: plugin_reconcile::PluginLoader,

    pub(super) tool_extensions: mimir_tools::Extensions,
    pub(super) updates: super::controller::delivery::SessionDelivery,
    pub(super) completion_rx: Arc<tokio::sync::Mutex<mpsc::UnboundedReceiver<SubagentCompletion>>>,
    shutdown: bool,

    #[cfg(test)]
    forced_shutdown_outcomes: VecDeque<SessionHostShutdownOutcome>,

    #[cfg(test)]
    forced_retired_agent_outcomes: VecDeque<mimir_agent::HostCleanupStatus>,
}

impl RuntimeHost {
    pub(crate) fn studio(&self) -> Option<&studio_local::StudioLocal> {
        self.studio_local.as_ref()
    }

    pub(crate) fn model_catalog(&self) -> &mimir_provider::catalog::ModelProviderCatalog {
        &self.model_catalog
    }
}

impl std::fmt::Debug for SessionHost {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SessionHost")
            .field("session_id", &self.session_config.id)
            .field("mode", &self.mode)
            .field("connected", &self.connected_provider.is_some())
            .finish_non_exhaustive()
    }
}

fn session_tui_broker(
    memory: Arc<mimir_memory::JsonlSessionStore>,
    session_id: String,
) -> mimir_plugin::TuiBrokerService {
    let composer_session_id = session_id.clone();
    let broker = mimir_plugin::TuiBrokerService::with_snapshot_saver(move |snapshot, _anchor| {
        let memory = Arc::clone(&memory);
        let session_id = session_id.clone();
        async move {
            memory
                .append_entries(
                    &session_id,
                    mimir_memory::SessionAppendParent::Active,
                    &[mimir_memory::SessionAppendItem::PluginSnapshot(snapshot)],
                )
                .await
                .map(|_| ())
                .map_err(|error| error.to_string())
        }
    })
    .with_markdown_renderer(crate::ui::scenes::markdown_rows);
    broker.sync_composer(
        mimir_plugin::ComposerDraft {
            session_id: composer_session_id,
            text: String::new(),
            cursor: 0,
            revision: 0,
        },
        Vec::new(),
    );
    broker
}

fn usage_query_service(
    config_store: ConfigStore,
    cwd: std::path::PathBuf,
    project_trusted: bool,
    project_trust_fallback: Option<bool>,
    journal_path: std::path::PathBuf,
    root_session_id: String,
) -> mimir_plugin::UsageQueryService {
    let usage = mimir_memory::UsageService::new(journal_path);
    mimir_plugin::UsageQueryService::new(move |plugin_id, request, cancellation| {
        let config_store = config_store.clone();
        let cwd = cwd.clone();
        let usage = usage.clone();
        let root_session_id = root_session_id.clone();
        async move {
            use super::plugins::{PluginUsageGrant, current_plugin_usage_grant};
            let trusted = crate::trust::trusted_now(&cwd, project_trusted, project_trust_fallback);
            let grant = current_plugin_usage_grant(&config_store, &cwd, trusted, &plugin_id);
            let authorized = match (grant, request.scope) {
                (PluginUsageGrant::Global, _)
                | (PluginUsageGrant::CurrentSession, mimir_plugin::UsageScope::CurrentRoot) => true,
                (PluginUsageGrant::Denied | PluginUsageGrant::CurrentSession, _) => false,
            };
            if !authorized {
                return Err(format!(
                    "plugin `{plugin_id}` is not granted the requested usage scope"
                ));
            }
            let parse_date = |value: &str| {
                chrono::NaiveDate::parse_from_str(value, "%Y-%m-%d")
                    .map_err(|error| format!("invalid usage date `{value}`: {error}"))
            };
            let start_date = request.start_date.as_deref().map(parse_date).transpose()?;
            let end_date = parse_date(&request.end_date)?;
            let as_of = chrono::DateTime::parse_from_rfc3339(&request.as_of)
                .map_err(|error| format!("invalid usage as-of timestamp: {error}"))?
                .with_timezone(&chrono::Utc);
            let result = usage
                .query(
                    &mimir_memory::UsageQuery {
                        scope: match request.scope {
                            mimir_plugin::UsageScope::CurrentRoot => {
                                mimir_memory::UsageQueryScope::CurrentRoot
                            }
                            mimir_plugin::UsageScope::Global => {
                                mimir_memory::UsageQueryScope::Global
                            }
                        },
                        root_session_id,
                        start_date,
                        end_date,
                        as_of,
                        timezone_offset_minutes: request.timezone_offset_minutes,
                    },
                    cancellation,
                )
                .await
                .map_err(|error| error.to_string())?;
            Ok(mimir_plugin::UsageQueryResponse {
                totals: plugin_usage_totals(&result.totals),
                models: result
                    .models
                    .into_iter()
                    .map(|model| mimir_plugin::UsageModel {
                        provider: model.provider,
                        model: model.model,
                        totals: plugin_usage_totals(&model.totals),
                    })
                    .collect(),
                daily: result
                    .daily
                    .into_iter()
                    .map(|day| mimir_plugin::UsageDay {
                        date: day.date.format("%Y-%m-%d").to_string(),
                        tokens: day.tokens,
                        requests: day.requests,
                    })
                    .collect(),
            })
        }
    })
}

fn plugin_usage_totals(value: &mimir_memory::UsageTotals) -> mimir_plugin::UsageTotals {
    mimir_plugin::UsageTotals {
        input_tokens: value.input_tokens,
        output_tokens: value.output_tokens,
        reasoning_tokens: value.reasoning_tokens,
        cache_read_tokens: value.cache_read_tokens,
        cache_write_tokens: value.cache_write_tokens,
        requests: value.requests,
        sessions: value.sessions,
        active_days: value.active_days,
    }
}

impl SessionHost {
    pub(crate) fn composition_context(&self) -> Context {
        self.context.clone()
    }
    /// Does not acquire the controller's `host_operation` or model execution lease.
    pub(crate) async fn plugin_snapshot(
        &self,
        selection: &PluginSelectionPlan,
    ) -> PluginLoaderSnapshot {
        self.plugin_loader.snapshot(selection).await
    }

    pub(crate) fn plugin_names(&self) -> Vec<String> {
        self.plugin_loader.display_names()
    }

    pub(crate) const fn frontend(&self) -> SessionFrontend {
        self.frontend
    }

    async fn reconcile_plugins(
        &mut self,
        runtime: &RuntimeHost,
    ) -> Result<plugin_reconcile::ReconcileOutcome, String> {
        let selection = select_plugins(
            runtime.config_store(),
            &self.session_config.cwd,
            self.session_config.project_trusted_now(),
            self.frontend,
            mimir_plugin::PluginLifetime::Session,
        );
        let outcome = self
            .plugin_loader
            .reconcile(
                runtime,
                &self.context,
                self.foundation.as_ref(),
                &selection,
                self.frontend,
            )
            .await;
        self.plugin_loader
            .guard_required(
                &runtime.required_session_plugins,
                &selection,
                &self.agent_interception,
            )
            .await?;
        Ok(outcome)
    }

    #[cfg(test)]
    fn plugin_mounts(&self) -> Vec<(String, Arc<mimir_runtime::MountHandle>)> {
        self.plugin_loader.mounts()
    }

    pub(crate) fn pending_skill_names(&self) -> std::collections::HashSet<String> {
        self.native_prompt_context.pending_skill_names(
            &self.session_config.cwd,
            self.session_config.project_trusted_now(),
        )
    }

    /// Includes policy-disabled contributions and exact owners.
    pub(crate) fn prompt_context_inventory(
        &self,
    ) -> mimir_tools::prompt_context::PromptContextSnapshot {
        self.prompt_context.inventory_snapshot()
    }

    /// Call only at a quiescent configuration boundary; also valid without a connected provider.
    pub(crate) fn refresh_extension_skills(&mut self) -> Vec<String> {
        let session = self.session_config.clone();
        let connection = self.connected_provider.clone();
        let subagents = self.subagents.clone();
        self.refresh_native_context(
            &ConfigStore::from_agent_dir(&session.agent_dir),
            &session,
            connection.as_ref(),
            self.interactive,
            &subagents,
        )
    }

    pub(crate) fn prompt_context_snapshot(
        &self,
    ) -> mimir_tools::prompt_context::PromptContextSnapshot {
        self.prompt_context.snapshot()
    }

    pub(crate) async fn attach_tui(&mut self) -> Result<mimir_plugin::TuiBrokerService> {
        if let Some(broker) = &self.tui_broker {
            return Ok(broker.clone());
        }
        let broker = session_tui_broker(Arc::clone(&self.memory), self.session_config.id.clone());
        self.tui_mount = Some(
            self.context
                .mount(Arc::new(TuiAttachment {
                    broker: broker.clone(),
                    commands: self.commands.clone(),
                }))
                .await?,
        );
        self.tui_broker = Some(broker.clone());
        Ok(broker)
    }

    pub(crate) async fn detach_tui(&mut self) {
        if let Some(mount) = self.tui_mount.take() {
            mount.detach().await;
        }
        self.tui_broker = None;
    }

    #[cfg(test)]
    pub(crate) fn tui_broker(&self) -> Option<&mimir_plugin::TuiBrokerService> {
        self.tui_broker.as_ref()
    }

    pub(crate) fn command_snapshot(&self) -> crate::commands::CommandSnapshot {
        self.commands.snapshot()
    }

    /// After a failed acquisition the caller must shut down the returned host to retire what was acquired.
    pub(crate) async fn open(
        runtime: &RuntimeHost,
        request: SessionHostOpen,
        memory: Option<Arc<mimir_memory::JsonlSessionStore>>,
    ) -> std::result::Result<(Self, Vec<String>), SessionOpenError> {
        let (mut host, mut warnings, acquisition) =
            Box::pin(Self::assemble(runtime, request, memory))
                .await
                .map_err(SessionOpenError::Rejected)?;
        match Box::pin(host.acquire(runtime, acquisition)).await {
            Ok(acquired) => {
                warnings.extend(acquired);
                Ok((host, warnings))
            }
            Err(error) => Err(SessionOpenError::Composed {
                host: Box::new(host),
                error,
            }),
        }
    }

    /// Acquires nothing another party can reach, so a rejection needs no cleanup.
    #[expect(
        clippy::too_many_lines,
        reason = "assembly keeps validation ahead of connection resolution and host ownership visible"
    )]
    async fn assemble(
        runtime: &RuntimeHost,
        mut request: SessionHostOpen,
        memory: Option<Arc<mimir_memory::JsonlSessionStore>>,
    ) -> Result<(Self, Vec<String>, SessionAcquisition)> {
        let config_store = runtime.config_store();
        request.session_config.agent_dir = config_store.agent_dir().to_path_buf();
        let (mcp, mcp_warnings, required_mcp) = McpRuntime::load_for_session(
            config_store.agent_dir(),
            &request.session_config.cwd,
            request.session_config.project_trusted,
            request.session_config.project_trust_fallback,
            request.mcp_servers,
        )
        .map_err(|error| eyre!(error))?;
        let delegation_store = mimir_memory::DelegationStore::new(
            request.session_config.dir.join("delegations"),
            &request.session_config.id,
        )?;
        let delegation_records = delegation_store.load()?;
        let trace_recorder = AgentTraceRecorder::start(&request.session_config)?;
        if request.require_trace && trace_recorder.is_none() {
            return Err(eyre!("agent trace did not start"));
        }
        let memory = memory.unwrap_or_else(|| {
            Arc::new(mimir_memory::JsonlSessionStore::with_cwd(
                request.session_config.dir.clone(),
                &request.session_config.cwd,
            ))
        });
        let tool_runtime = Arc::new(mimir_agent::ToolExecutionRuntime::new(
            request.session_config.cwd.clone(),
            &request.session_config.id,
            Some(request.session_config.tool_output_artifact_dir()?),
            Some(memory.clone()),
        )?);
        let commands = runtime
            .commands
            .for_session(request.session_config.id.as_str());
        crate::commands::register_session_commands(&commands).map_err(|error| eyre!(error))?;

        let (credentials, mut warnings) = config_store.load_auth();
        let local_selection = request
            .connection
            .as_ref()
            .map(Connection::provider_id)
            .or_else(|| {
                request
                    .resolve_default
                    .then_some(request.session_config.default_provider.as_deref())
                    .flatten()
            })
            == Some(studio_local::PROVIDER);
        if !local_selection {
            request
                .session_config
                .custom_providers
                .remove(studio_local::PROVIDER);
        } else if request.connection.is_none() {
            runtime
                .refresh_studio_catalog(&mut request.session_config)
                .await
                .map_err(|error| eyre!(error))?;
        }
        let requested_connection = request.connection.take();
        warnings.extend(
            crate::llm::connection::read_selected_context_window(
                config_store,
                &mut request.session_config,
                &credentials,
                requested_connection
                    .as_ref()
                    .and_then(Connection::native_selection),
            )
            .await,
        );
        let mut model_provider_registrations = crate::llm::connection::prepare_session_catalog(
            &mut request.session_config,
            runtime.model_catalog.clone(),
            &credentials,
            requested_connection
                .as_ref()
                .and_then(Connection::native_selection),
            runtime.studio(),
        )
        .await?;
        if let Some(connection) = &requested_connection
            && let Some(registration) = connection
                .register_native_if_missing(
                    &request.session_config.model_catalog.0,
                    format!("native-session:{}", request.session_config.id),
                )
                .await?
        {
            model_provider_registrations.push(registration);
        }
        let requested_connection = requested_connection.map(|connection| {
            (
                connection.provider_id().to_string(),
                connection.model().to_string(),
            )
        });
        let mut connection = if let Some((provider, model)) = requested_connection {
            Some(crate::llm::connection::connection_for_saved_model(
                &provider,
                &model,
                &request.session_config,
                &credentials,
            )?)
        } else if request.resolve_default {
            let (connection, resolution_warnings) =
                resolve_default_connection(config_store, &mut request.session_config, &credentials)
                    .await?;
            warnings.extend(resolution_warnings);
            connection
        } else {
            None
        };
        if let Some(selected) = connection.take() {
            let provider = selected.provider_id().to_string();
            let model = selected.model().to_string();
            if let Some(registration) = selected
                .register_native_if_missing(
                    &request.session_config.model_catalog.0,
                    format!("native-session:{}", request.session_config.id),
                )
                .await?
            {
                model_provider_registrations.push(registration);
            }
            connection = Some(crate::llm::connection::connection_for_saved_model(
                &provider,
                &model,
                &request.session_config,
                &credentials,
            )?);
        }
        warnings.extend(
            mcp_warnings
                .into_iter()
                .map(|warning| format!("MCP configuration: {warning}")),
        );

        let (completion_tx, completion_rx) = mpsc::unbounded_channel();
        let updates = super::controller::delivery::SessionDelivery::default();
        let boundary = mimir_tools::BoundarySignal::default();
        request.tool_extensions.insert(boundary.clone());
        request
            .tool_extensions
            .insert(super::notices::SessionNotices::new(boundary.clone()));
        request
            .tool_extensions
            .insert(crate::session::FollowUpQueue::default());
        if !request.interactive {
            request
                .tool_extensions
                .insert(mimir_tools::ask_user::NoApprover);
        }
        if request.session_config.approve_changes {
            request
                .tool_extensions
                .insert(mimir_tools::ask_user::ChangeApproval {
                    can_ask: request.interactive,
                });
        }
        let subagents = SubagentRuns::new(
            request.session_config.id.clone(),
            request.session_config.subagents.max_concurrent,
            completion_sink(completion_tx, updates.clone(), boundary),
        );
        if let Err(error) = subagents
            .profiles()
            .inherit_guest_profiles(&runtime.agent_profiles)
        {
            warnings.push(format!("process plugin profiles unavailable: {error}"));
        }
        subagents.set_journal(delegation_store);
        subagents.restore(delegation_records);
        let session_tools = crate::agent::tools::session_tool_catalog(
            &request.session_config,
            subagents.clone(),
            mcp.clone(),
            request.frontend == SessionFrontend::Headless && !request.interactive,
        );

        let plan_store = PlanStore::for_cwd(&request.session_config.cwd);
        let event_persistence =
            Arc::new(tokio::sync::Mutex::new(SessionEventPersistence::default()));
        let persistence_context = Arc::new(RwLock::new(SessionPersistenceContext {
            mode: request.mode,
            session: request.session_config.clone(),
            plan_store: plan_store.clone(),
            memory: Arc::clone(&memory),
        }));

        let model_catalog_source = model_catalog_source(&request.session_config);
        let model_runtime_service = model_runtime_service(
            &request.session_config,
            Arc::clone(&model_catalog_source),
            Arc::clone(&memory),
            trace_recorder.clone(),
        );
        let model_runtime_service =
            model_configuration::attach(model_runtime_service, runtime.clone());

        let native_prompt_context =
            crate::skills::NativePromptContext::for_session(&request.session_config);
        let prompt_context = native_prompt_context.registry();

        let foundation = Arc::new(
            FoundationHost::new(
                config_store.agent_dir().join("plugin-state"),
                request.frontend,
                &request.session_config.id,
                &request.session_config.cwd,
                prompt_context.clone(),
            )
            .with_log_directory(crate::runtime::plugin_log_directory(
                config_store.agent_dir(),
            )),
        );
        let plugin_loader =
            plugin_reconcile::PluginLoader::reporting_to(super::notices::plugin_status_sink(
                Arc::downgrade(&runtime.sessions),
                Some(request.session_config.id.clone()),
            ));

        Ok((
            Self {
                session_config: request.session_config,
                mode: request.mode,
                frontend: request.frontend,

                interactive: request.interactive,
                connected_credential: connection
                    .as_ref()
                    .and_then(|connection| credentials.get(connection.provider_id()).cloned()),
                connected_provider: connection,

                model_provider_registrations,
                trace_recorder,
                memory,
                session: MimirSession::new(),
                plan_store,
                event_persistence,

                persistence_context,
                observation_broker: mimir_agent::SessionObservationBroker::new(),
                observation_registrations: Vec::new(),

                agent_interception: mimir_agent::AgentInterception::default(),
                configured_hooks: configured_hooks::ConfiguredHooks::default(),
                subagents,
                mcp,

                tool_catalog: session_tools.catalog,
                tool_runtime,

                prompt_context,

                commands,

                native_prompt_context,

                retired_agent_generations: Vec::new(),
                web_search: session_tools.web_search,
                context: Context::new(),
                tui_broker: None,
                tui_mount: None,

                model_catalog_source,

                model_runtime_service,

                foundation,
                plugin_loader,

                tool_extensions: request.tool_extensions,
                completion_rx: Arc::new(tokio::sync::Mutex::new(completion_rx)),
                updates,
                shutdown: false,

                #[cfg(test)]
                forced_shutdown_outcomes: VecDeque::new(),

                #[cfg(test)]
                forced_retired_agent_outcomes: VecDeque::new(),
            },
            warnings,
            SessionAcquisition {
                credentials,
                required_mcp,
            },
        ))
    }

    /// Everything acquired before an error stays owned by this host.
    #[expect(
        clippy::too_many_lines,
        reason = "acquisition keeps service attachment, plugin activation, and parent startup ordering visible"
    )]
    async fn acquire(
        &mut self,
        runtime: &RuntimeHost,
        acquisition: SessionAcquisition,
    ) -> Result<Vec<String>> {
        self.mcp
            .connect_required(&acquisition.required_mcp)
            .await
            .map_err(|error| eyre!(error))?;
        self.context
            .mount(Arc::new(ServiceAttachment::new(
                mimir_plugin::session_control::SESSION_CONTROL_SERVICE,
                mimir_plugin::session_control::SessionControlService(Arc::new(runtime.clone())),
            )))
            .await?;
        let config_store = runtime.config_store();
        let mut warnings = configured_hooks::start(
            &mut self.configured_hooks,
            &self.context,
            &config_store.hook_catalog(
                &self.session_config.cwd,
                self.session_config.project_trusted_now(),
            ),
            &self.agent_interception,
            &self.observation_broker,
            &self.session_config,
        )
        .await;

        let guest_broker = self.observation_broker.clone();
        let observation_service =
            mimir_plugin::SessionObservationService::new(move |plugin_id, activation, observer| {
                let overflow = observer.clone();
                let registration = guest_broker.observe_fail_stop(
                    mimir_agent::ObservationOwner::guest(plugin_id, activation),
                    GUEST_OBSERVATION_CAPACITY,
                    move |observation| {
                        let observer = observer.clone();
                        async move {
                            if let Some(observation) = guest_observation(&observation)? {
                                observer.observe(observation).await?;
                            }
                            Ok(())
                        }
                    },
                    move |message| overflow.fail(message),
                );
                Ok(mimir_plugin::SessionObservationRegistration::new(
                    move || async move {
                        registration.retire().await;
                        Ok(())
                    },
                ))
            });
        let subagents = self.subagents.clone();
        let services: [Arc<dyn Component>; 6] = [
            Arc::new(ServiceAttachment::new(
                mimir_plugin::USAGE_QUERY_SERVICE,
                usage_query_service(
                    config_store.clone(),
                    self.session_config.cwd.clone(),
                    self.session_config.project_trusted,
                    self.session_config.project_trust_fallback,
                    config_store.usage_journal_path(),
                    self.session_config.id.clone(),
                ),
            )),
            Arc::new(ServiceAttachment::new(
                mimir_plugin::MODEL_RUNTIME_SERVICE,
                self.model_runtime_service.clone(),
            )),
            Arc::new(ServiceAttachment::new(
                mimir_plugin::MCP_RUNTIME_SERVICE,
                mcp_runtime_service(self.mcp.clone(), &self.session_config),
            )),
            Arc::new(ServiceAttachment::new(
                mimir_plugin::AGENT_RUNTIME_SERVICE,
                mimir_plugin::AgentRuntimeService::new(
                    guest_agent_profile_contribution(self.subagents.profiles()),
                    guest_agent_run_service(
                        self.subagents.clone(),
                        Arc::clone(&self.persistence_context),
                    ),
                    move || {
                        let capacity = subagents.capacity();
                        Ok(mimir_plugin::AgentCapacitySnapshot {
                            max_concurrent: capacity.max_concurrent as u64,
                            running: capacity.running as u64,
                            queued: capacity.queued as u64,
                        })
                    },
                    observation_service,
                    crate::agent::guest_interception::service(
                        self.agent_interception.clone(),
                        self.interactive,
                    ),
                ),
            )),
            Arc::new(ServiceAttachment::new(
                mimir_plugin::HUMAN_COMMANDS_SERVICE,
                crate::commands::guest_service(
                    self.commands.clone(),
                    Arc::downgrade(&runtime.sessions),
                ),
            )),
            Arc::new(ServiceAttachment::new(
                mimir_plugin::TOOL_CATALOG_SERVICE,
                crate::agent::guest_tools::service(self.tool_catalog.clone()),
            )),
        ];
        for service in services {
            self.context.mount(service).await?;
        }
        self.context.mount(self.foundation.clone()).await?;
        if self.frontend == SessionFrontend::Tui {
            self.attach_tui().await?;
        }

        warnings.extend(
            self.reconcile_plugins(runtime)
                .await
                .map_err(color_eyre::eyre::Error::msg)?
                .diagnostics,
        );
        #[cfg(test)]
        if let Some(fault) = self.tool_extensions.get::<OpenFault>() {
            self.context
                .mount(Arc::clone(&fault.component))
                .await
                .expect("test opening fault mounts");
        }
        self.observation_registrations
            .push(register_persistence_observer(
                &self.observation_broker,
                Arc::clone(&self.event_persistence),
                Arc::clone(&self.persistence_context),
            ));
        if let Some(trace) = self.trace_recorder.clone() {
            self.observation_registrations
                .push(register_trace_observer(&self.observation_broker, trace));
        }
        warnings.extend(self.start_parent(config_store, &acquisition.credentials)?);
        Ok(warnings)
    }

    fn start_parent(
        &mut self,
        config_store: &ConfigStore,
        credentials: &HashMap<String, ProviderCredential>,
    ) -> Result<Vec<String>> {
        let mut warnings = Vec::new();
        if let Some(connection) = self.connected_provider.clone() {
            let (builder, summary_warning) = agent::MimirAgentBuilder::for_session(
                self.session_config.clone(),
                self.mcp.clone(),
                self.tool_catalog.clone(),
                self.prompt_context.clone(),
                config_store,
                credentials,
            );
            let builder = builder
                .with_observation_broker(self.observation_broker.clone())
                .with_agent_interception(self.agent_interception.clone())
                .with_tool_extensions(self.tool_extensions.clone())
                .with_tool_runtime(self.tool_runtime.clone());
            warnings.extend(summary_warning);
            warnings.extend(
                crate::subagents::runtime::configure(
                    &self.subagents,
                    &connection,
                    &builder,
                    credentials,
                    self.interactive,
                )
                .into_iter()
                .map(|warning| format!("subagent configuration: {warning}")),
            );
            let built = builder.build_parent(ParentAgentBuild {
                connection: &connection,
                trace_recorder: self.trace_recorder.clone(),
                interactive: self.interactive,
                session_memory: Arc::clone(&self.memory),
                subagents: Some(self.subagents.clone()),
            });
            #[cfg(test)]
            let built = match self
                .tool_extensions
                .get::<OpenFault>()
                .and_then(|fault| fault.parent_error)
            {
                Some(error) => Err(eyre!(error)),
                None => built,
            };
            self.session.attach_agent(Arc::new(built?));
            self.session.set_mode(self.mode);
        }
        self.mcp.start_connecting();
        Ok(warnings)
    }

    #[cfg(test)]
    fn test_tool_runtime(
        session: &SessionConfig,
        memory: Arc<mimir_memory::JsonlSessionStore>,
    ) -> Arc<mimir_agent::ToolExecutionRuntime> {
        Arc::new(
            mimir_agent::ToolExecutionRuntime::new(
                session.cwd.clone(),
                &session.id,
                None,
                Some(memory),
            )
            .expect("test tool runtime"),
        )
    }

    #[cfg(test)]
    pub(crate) fn for_test(session_config: SessionConfig) -> Self {
        let (completion_tx, completion_rx) = mpsc::unbounded_channel();
        let updates = super::controller::delivery::SessionDelivery::default();
        let tool_extensions = mimir_tools::Extensions::default();
        let boundary = mimir_tools::BoundarySignal::default();
        tool_extensions.insert(boundary.clone());
        tool_extensions.insert(super::notices::SessionNotices::new(boundary.clone()));
        tool_extensions.insert(crate::session::FollowUpQueue::default());
        let subagents = SubagentRuns::new(
            session_config.id.clone(),
            session_config.subagents.max_concurrent,
            completion_sink(completion_tx, updates.clone(), boundary),
        );
        let mcp = McpRuntime::empty();
        let session_tools = crate::agent::tools::session_tool_catalog(
            &session_config,
            subagents.clone(),
            mcp.clone(),
            false,
        );
        let memory = Arc::new(mimir_memory::JsonlSessionStore::with_cwd(
            session_config.dir.clone(),
            &session_config.cwd,
        ));
        let tool_runtime = Self::test_tool_runtime(&session_config, memory.clone());
        let plan_store = PlanStore::for_cwd(&session_config.cwd);
        let persistence_context = Arc::new(RwLock::new(SessionPersistenceContext {
            mode: SessionMode::Build,
            session: session_config.clone(),
            plan_store: plan_store.clone(),
            memory: Arc::clone(&memory),
        }));

        let event_persistence =
            Arc::new(tokio::sync::Mutex::new(SessionEventPersistence::default()));
        let observation_broker = mimir_agent::SessionObservationBroker::new();
        let observation_registrations = vec![register_persistence_observer(
            &observation_broker,
            Arc::clone(&event_persistence),
            Arc::clone(&persistence_context),
        )];

        let native_prompt_context =
            crate::skills::NativePromptContext::for_session(&session_config);
        let prompt_context = native_prompt_context.registry();

        let commands = crate::commands::HumanCommandRegistry::new();
        crate::commands::register_test_tui_commands(&commands);

        let model_catalog_source = model_catalog_source(&session_config);
        let model_runtime_service = model_runtime_service(
            &session_config,
            Arc::clone(&model_catalog_source),
            Arc::clone(&memory),
            None,
        );
        let foundation = Arc::new(FoundationHost::new(
            session_config.agent_dir.join("plugin-state"),
            SessionFrontend::Tui,
            &session_config.id,
            &session_config.cwd,
            prompt_context.clone(),
        ));

        Self {
            mode: SessionMode::Build,
            frontend: SessionFrontend::Tui,

            interactive: true,
            memory,
            plan_store,
            session_config,
            connected_provider: None,
            connected_credential: None,

            model_provider_registrations: Vec::new(),
            trace_recorder: None,
            session: MimirSession::new(),
            event_persistence,

            persistence_context,
            observation_broker,
            observation_registrations,

            agent_interception: mimir_agent::AgentInterception::default(),
            configured_hooks: configured_hooks::ConfiguredHooks::default(),
            subagents,
            mcp,
            tool_catalog: session_tools.catalog,
            tool_runtime,

            prompt_context,

            commands,

            native_prompt_context,

            retired_agent_generations: Vec::new(),
            web_search: session_tools.web_search,
            context: Context::new(),
            tui_broker: Some(mimir_plugin::TuiBrokerService::new()),
            tui_mount: None,

            model_catalog_source,

            model_runtime_service,

            foundation,
            plugin_loader: plugin_reconcile::PluginLoader::default(),

            tool_extensions,
            completion_rx: Arc::new(tokio::sync::Mutex::new(completion_rx)),
            updates,
            shutdown: false,

            forced_shutdown_outcomes: VecDeque::new(),

            forced_retired_agent_outcomes: VecDeque::new(),
        }
    }

    pub(crate) fn config(&self) -> &SessionConfig {
        &self.session_config
    }

    pub(crate) fn observation_broker(&self) -> mimir_agent::SessionObservationBroker {
        self.observation_broker.clone()
    }

    pub(crate) async fn record_run_finished(
        &self,
        payload: &serde_json::Value,
    ) -> std::io::Result<()> {
        // Only drain here: another attachment may retain resources, so full quiescence belongs to shutdown.
        self.observation_broker.drain().await;
        self.trace_recorder
            .as_ref()
            .ok_or_else(|| std::io::Error::other("agent trace did not start"))?
            .record_run_finished(payload)
    }

    #[cfg(test)]
    pub(crate) fn context(&self) -> &Context {
        &self.context
    }

    pub(crate) fn refresh_persistence_context(&self) {
        *self
            .persistence_context
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = SessionPersistenceContext {
            mode: self.mode,
            session: self.session_config.clone(),
            plan_store: self.plan_store.clone(),
            memory: Arc::clone(&self.memory),
        };
    }

    /// Call only after every fallible generation-build step has succeeded.
    pub(crate) fn commit_agent_generation_context(
        &mut self,
        runtime: &RuntimeHost,
        session_config: &SessionConfig,
        connection: Option<&Connection>,
        interactive: bool,
        configured_subagents: &SubagentRuns,
    ) -> Vec<String> {
        self.refresh_native_context(
            runtime.config_store(),
            session_config,
            connection,
            interactive,
            configured_subagents,
        )
    }

    fn refresh_native_context(
        &mut self,
        store: &ConfigStore,
        session_config: &SessionConfig,
        connection: Option<&Connection>,
        interactive: bool,
        configured_subagents: &SubagentRuns,
    ) -> Vec<String> {
        let mut warnings = self.native_prompt_context.refresh(store, session_config);
        let Some(connection) = connection else {
            return warnings;
        };
        let (credentials, auth_warnings) = store.load_auth();
        warnings.extend(auth_warnings);
        warnings.extend(crate::subagents::runtime::refresh_catalog(
            configured_subagents,
            connection,
            session_config,
            &credentials,
            self.mcp.clone(),
            &self.tool_catalog,
            &self.prompt_context.snapshot(),
            interactive,
        ));
        warnings
    }

    /// Retires a replaced agent generation without losing retry ownership.
    pub(crate) async fn retire_agent_generation(&mut self, agent: Arc<mimir_agent::Agent>) -> bool {
        self.retired_agent_generations.push(agent);
        self.retry_retired_agent_generations(std::time::Duration::from_secs(5))
            .await
    }

    async fn retry_retired_agent_generations(&mut self, timeout: std::time::Duration) -> bool {
        #[cfg(test)]
        if !self.forced_retired_agent_outcomes.is_empty() {
            self.retired_agent_generations.retain(|_| {
                self.forced_retired_agent_outcomes
                    .pop_front()
                    .unwrap_or(mimir_agent::HostCleanupStatus::Completed)
                    != mimir_agent::HostCleanupStatus::Completed
            });
            return self.retired_agent_generations.is_empty();
        }
        // Keep ownership in the host across cancellation of a cleanup wait.
        let outcomes = futures::future::join_all(
            self.retired_agent_generations
                .iter()
                .map(|agent| agent.quiesce_for_host(timeout)),
        )
        .await;
        let mut outcomes = outcomes.into_iter();
        self.retired_agent_generations.retain(|_| {
            outcomes
                .next()
                .expect("one outcome per retired generation")
                .cleanup
                != mimir_agent::HostCleanupStatus::Completed
        });
        self.retired_agent_generations.is_empty()
    }

    #[cfg(test)]
    fn retired_agent_generation_count(&self) -> usize {
        self.retired_agent_generations.len()
    }

    pub(crate) fn memory(&self) -> &mimir_memory::JsonlSessionStore {
        self.memory.as_ref()
    }

    pub(crate) fn subagents(&self) -> &SubagentRuns {
        &self.subagents
    }

    pub(crate) fn set_web_search_provider(
        &mut self,
        provider: mimir_tools::web_search::WebSearchProvider,
    ) {
        self.web_search.set_provider(provider);
        self.session_config.web_search_provider = provider;
    }

    /// Does not replace the session's Context, resources or Tool Catalog.
    pub(crate) async fn prepare_agent_generation(
        &mut self,
        runtime: &RuntimeHost,
        mut session_config: SessionConfig,
    ) -> Result<(
        SessionConfig,
        Connection,
        mimir_agent::Agent,
        SubagentRuns,
        Vec<String>,
    )> {
        let (credentials, mut warnings) = runtime.config_store().load_auth();
        let (connection, connection_warnings) =
            resolve_default_connection(runtime.config_store(), &mut session_config, &credentials)
                .await?;
        warnings.extend(connection_warnings);
        let connection = connection.ok_or_else(|| eyre!("No model selected for this session"))?;
        let connection = self
            .connected_provider
            .as_ref()
            .filter(|current| **current == connection)
            .cloned()
            .unwrap_or(connection);
        let staged_subagents = SubagentRuns::with_profiles(
            session_config.id.clone(),
            session_config.subagents.max_concurrent,
            |_| {},
            self.subagents.profiles(),
        );
        let (agent, agent_warnings) = self.build_agent_generation_for_config(
            runtime,
            &session_config,
            &connection,
            &credentials,
            &staged_subagents,
        )?;
        warnings.extend(agent_warnings);
        Ok((
            session_config,
            connection,
            agent,
            staged_subagents,
            warnings,
        ))
    }

    fn build_agent_generation_for_config(
        &mut self,
        runtime: &RuntimeHost,
        session_config: &SessionConfig,
        connection: &Connection,
        credentials: &HashMap<String, ProviderCredential>,
        configured_subagents: &SubagentRuns,
    ) -> Result<(mimir_agent::Agent, Vec<String>)> {
        let mut warnings = Vec::new();
        let trace_recorder = self.trace_recorder_for_current_session()?;
        let (builder, summary_warning) = agent::MimirAgentBuilder::for_session(
            session_config.clone(),
            self.mcp.clone(),
            self.tool_catalog.clone(),
            self.prompt_context.clone(),
            runtime.config_store(),
            credentials,
        );
        let builder = builder
            .with_observation_broker(self.observation_broker.clone())
            .with_agent_interception(self.agent_interception.clone())
            .with_tool_extensions(self.tool_extensions.clone())
            .with_tool_runtime(self.tool_runtime.clone());
        if let Some(warning) = summary_warning {
            warnings.push(warning);
        }
        let _ = crate::subagents::runtime::configure(
            configured_subagents,
            connection,
            &builder,
            credentials,
            self.interactive,
        );
        let agent = builder.build_parent(ParentAgentBuild {
            connection,
            trace_recorder,
            interactive: self.interactive,
            session_memory: Arc::clone(&self.memory),
            subagents: Some(self.subagents.clone()),
        })?;
        Ok((agent, warnings))
    }

    fn trace_recorder_for_current_session(&mut self) -> Result<Option<AgentTraceRecorder>> {
        if !self.session_config.trace.enabled {
            self.trace_recorder = None;
            return Ok(None);
        }
        let session_id = self.session_config.id.as_str();
        if self
            .trace_recorder
            .as_ref()
            .is_some_and(|recorder| recorder.session_id() != session_id)
        {
            self.trace_recorder = None;
        }
        if self.trace_recorder.is_none() {
            self.trace_recorder = AgentTraceRecorder::start(&self.session_config)?;
        }
        Ok(self.trace_recorder.clone())
    }

    pub(crate) fn session(&self) -> &MimirSession {
        &self.session
    }

    pub(crate) fn session_mut(&mut self) -> &mut MimirSession {
        &mut self.session
    }

    pub(crate) fn start(
        &mut self,
        input: RunInput,
        execution_window: Option<&ExecutionWindow>,
    ) -> Result<mimir_agent::AgentStream> {
        let input = match execution_window {
            Some(window) => input.with_execution_window(window.clone()),
            None => input,
        }
        .with_session_workers(self.subagents.session_worker_presentations());
        self.session.start(input)
    }

    pub(crate) async fn observed_plan_document(&self, proposal_id: &str) -> Option<PlanDocument> {
        let receipt = self
            .event_persistence
            .lock()
            .await
            .plan_outcome_receipt(proposal_id);
        receipt.await.unwrap_or(None)
    }

    pub(crate) async fn restore_agent_generation(
        &self,
        agent: &mimir_agent::Agent,
        target: mimir_memory::SessionLeafTarget,
    ) -> Result<Arc<mimir_memory::SessionProjectionSnapshot>> {
        let target = if target == mimir_memory::SessionLeafTarget::Default {
            self.memory
                .active_leaf_target(&self.session_config.id)
                .await?
        } else {
            target
        };
        let projection = self
            .memory
            .project_session(&self.session_config.id, target)
            .await?;
        agent.restore_session_projection(&projection);
        Ok(projection)
    }

    /// Persists ready Plan-mode completion notices and stops remaining children.
    pub(crate) async fn finish_plan_turn(
        &mut self,
    ) -> Result<Vec<mimir_agent::PromptCommandSubagentCompletion>> {
        let completions = self.ready_plan_completions().await;
        for batch in completions.chunks(COMPLETION_FOLLOW_UP_MAX_ITEMS) {
            let command_id = format!("prompt-headless-{}", mimir_memory::new_session_id());
            let command = RunInput::boundary_follow_up(batch.to_vec(), [])
                .prompt_command(command_id, mimir_memory::PromptCommandStatus::Started);
            self.session.append_prompt_command(command).await?;
        }
        let _ = self.stop_active_subagents();
        Ok(completions)
    }

    pub(crate) async fn settle_local_request_producers(&mut self) -> Result<(), String> {
        let timeout = std::time::Duration::from_secs(5);
        if let Some(agent) = self.session.agent()
            && !agent.quiesce_for_host(timeout).await.cleanup_completed()
        {
            return Err(
                "The request did not stop in time, so the local model is still in use. Try again in a moment.".into(),
            );
        }
        if !self.retry_retired_agent_generations(timeout).await {
            return Err(
                "An earlier request did not stop in time, so the local model is still in use. Try again in a moment."
                    .into(),
            );
        }
        if !self.tool_runtime.settle_request(timeout).await {
            return Err(
                "A tool did not stop in time, so the local model is still in use. Try again in a moment.".into(),
            );
        }
        Ok(())
    }

    async fn quiesce_observation_producers(
        &mut self,
    ) -> (mimir_agent::HostCleanupStatus, bool, bool) {
        self.session.hard_cancel();
        let mut parent = if let Some(agent) = self.session.agent() {
            agent
                .quiesce_for_host(std::time::Duration::from_secs(5))
                .await
                .cleanup
        } else {
            mimir_agent::HostCleanupStatus::Completed
        };
        let retired_settled = self
            .retry_retired_agent_generations(std::time::Duration::from_secs(5))
            .await;
        let subagent_ids = self.stop_active_subagents();
        let wait_for_subagents = async {
            for id in subagent_ids {
                let _ = self.subagents.wait(&id).await;
            }
        };
        let subagents_settled =
            tokio::time::timeout(std::time::Duration::from_secs(5), wait_for_subagents)
                .await
                .is_ok();
        if matches!(parent, mimir_agent::HostCleanupStatus::Completed)
            && subagents_settled
            && retired_settled
            && tokio::time::timeout(
                std::time::Duration::from_secs(5),
                self.tool_runtime.shutdown(),
            )
            .await
            .is_err()
        {
            parent = mimir_agent::HostCleanupStatus::TimedOut;
        }
        (parent, subagents_settled, retired_settled)
    }

    pub(crate) async fn shutdown(&mut self) -> SessionHostShutdownOutcome {
        #[cfg(test)]
        if let Some(mut outcome) = self.forced_shutdown_outcomes.pop_front() {
            if outcome.completed()
                && let Err(error) = self.subagents.retire_session_runtime().await
            {
                tracing::warn!(target: "mimir_cli", %error, "subagent retirement incomplete");
                outcome.subagents_settled = false;
            }
            self.shutdown = outcome.completed();
            return outcome;
        }
        if self.shutdown {
            return SessionHostShutdownOutcome::already_completed();
        }
        let (parent, mut subagents_settled, retired_settled) =
            self.quiesce_observation_producers().await;
        if matches!(parent, mimir_agent::HostCleanupStatus::Completed)
            && subagents_settled
            && retired_settled
            && let Err(error) = self.subagents.retire_session_runtime().await
        {
            tracing::warn!(target: "mimir_cli", %error, "subagent retirement incomplete");
            subagents_settled = false;
        }
        let producers_settled = matches!(parent, mimir_agent::HostCleanupStatus::Completed)
            && retired_settled
            && subagents_settled;
        let (mcp_settled, composition) = if producers_settled
            && tokio::time::timeout(
                std::time::Duration::from_secs(5),
                self.observation_broker.drain(),
            )
            .await
            .is_ok()
        {
            for registration in std::mem::take(&mut self.observation_registrations) {
                registration.retire().await;
            }
            let composition = self.context.shutdown().await;
            (self.mcp.shutdown().await, composition)
        } else {
            (false, mimir_runtime::Retirement::Pending)
        };
        let outcome = SessionHostShutdownOutcome {
            parent,
            subagents_settled,
            mcp_settled,

            retired_settled,
            composition,
        };
        self.shutdown = outcome.completed();
        outcome
    }
    #[cfg(test)]
    fn force_shutdown_outcomes(
        &mut self,
        outcomes: impl IntoIterator<Item = SessionHostShutdownOutcome>,
    ) {
        self.forced_shutdown_outcomes.extend(outcomes);
    }

    #[cfg(test)]
    fn force_retired_agent_outcomes(
        &mut self,
        outcomes: impl IntoIterator<Item = mimir_agent::HostCleanupStatus>,
    ) {
        self.forced_retired_agent_outcomes.extend(outcomes);
    }

    async fn ready_plan_completions(&self) -> Vec<mimir_agent::PromptCommandSubagentCompletion> {
        let mut completions = Vec::new();
        let mut receiver = self.completion_rx.lock().await;
        while let Ok(completion) = receiver.try_recv() {
            if let Some(context) =
                claimed_completion_context(&self.subagents, &self.session_config.id, &completion)
            {
                completions.push(context);
            }
        }
        completions
    }

    fn stop_active_subagents(&self) -> Vec<String> {
        let active = self
            .subagents
            .snapshots()
            .into_iter()
            .filter(|snapshot| {
                matches!(
                    snapshot.status,
                    SubagentRunStatus::Queued | SubagentRunStatus::Running
                )
            })
            .map(|snapshot| (snapshot.id, snapshot.attempt))
            .collect::<Vec<_>>();
        for (id, attempt) in &active {
            let _ =
                self.subagents
                    .stop(id, *attempt, crate::subagents::runs::ControlSource::Parent);
        }
        active.into_iter().map(|(id, _)| id).collect()
    }
}
fn completion_sink(
    completions: mpsc::UnboundedSender<SubagentCompletion>,
    updates: super::controller::delivery::SessionDelivery,
    boundary: mimir_tools::BoundarySignal,
) -> impl Fn(SubagentCompletion) + Send + Sync + 'static {
    move |completion| {
        let _ = completions.send(completion.clone());
        boundary.signal(mimir_tools::BoundaryUpdate::SubagentCompletion);
        let _ = updates.send((
            None,
            super::controller::SessionUpdate::WorkerCompleted(completion.run_id),
        ));
    }
}

pub(crate) async fn next_subagent_follow_up_for(
    subagents: &SubagentRuns,
    completion_rx: &mut mpsc::UnboundedReceiver<SubagentCompletion>,
    session_id: &str,
    execution_window: Option<&ExecutionWindow>,
) -> SessionHostFollowUp {
    loop {
        if execution_window.is_some_and(|window| window.remaining().is_zero()) {
            return SessionHostFollowUp::Finished;
        }
        let first = match completion_rx.try_recv() {
            Ok(completion) => completion,
            Err(mpsc::error::TryRecvError::Empty) if subagents.has_background_work() => {
                let completion = if let Some(window) = execution_window {
                    tokio::select! {
                        biased;
                        () = tokio::time::sleep_until(window.deadline()) => {
                            return SessionHostFollowUp::Finished;
                        }
                        completion = completion_rx.recv() => completion,
                    }
                } else {
                    completion_rx.recv().await
                };
                let Some(completion) = completion else {
                    return SessionHostFollowUp::Finished;
                };
                completion
            }
            Err(mpsc::error::TryRecvError::Empty | mpsc::error::TryRecvError::Disconnected) => {
                return SessionHostFollowUp::Finished;
            }
        };
        let mut completed = vec![first];
        while completed.len() < COMPLETION_FOLLOW_UP_MAX_ITEMS
            && let Ok(completion) = completion_rx.try_recv()
        {
            completed.push(completion);
        }
        let completions: Vec<_> = completed
            .into_iter()
            .filter_map(|completion| claimed_completion_context(subagents, session_id, &completion))
            .collect();
        if !completions.is_empty() {
            // Do not yield after claiming: cancellation must not lose a consumed result.
            return SessionHostFollowUp::Ready(completions);
        }
        // Let cancellation run between batches whose notifications were all already consumed.
        tokio::task::yield_now().await;
    }
}

fn claimed_completion_context(
    subagents: &SubagentRuns,
    session_id: &str,
    completion: &SubagentCompletion,
) -> Option<mimir_agent::PromptCommandSubagentCompletion> {
    if completion.session_id != session_id {
        return None;
    }
    subagents.claim_completion_context(&completion.run_id)
}

pub(crate) async fn resolve_default_connection(
    store: &ConfigStore,
    session: &mut SessionConfig,
    credentials: &HashMap<String, ProviderCredential>,
) -> Result<(Option<Connection>, Vec<String>)> {
    let cancellation = tokio_util::sync::CancellationToken::new();
    let (saved, warnings) = connection::saved_default_connection_with_discovery(
        store,
        session,
        credentials,
        &cancellation,
    )
    .await
    .map_err(|error| eyre!(error))?;
    if let Some(connection) = saved {
        return Ok((Some(connection), warnings));
    }
    resolve_connection(session, credentials)
        .map(|connection| (connection, warnings))
        .map_err(|error| eyre!(error))
}

fn resolve_connection(
    session: &SessionConfig,
    credentials: &HashMap<String, ProviderCredential>,
) -> Result<Option<Connection>, String> {
    if let Some(connection) = connection::saved_default_connection(session, credentials)
        .ok()
        .flatten()
        .or_else(|| connection::first_available_connection(session, credentials))
    {
        Ok(Some(connection))
    } else {
        connection::available_environment_connection_for_session(session)
    }
}

#[cfg(test)]
mod shutdown_outcome_tests;
