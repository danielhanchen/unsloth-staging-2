// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod commands;
mod quiescence;
pub(crate) use commands::{
    CommandCompletion, MAX_PROMPT_IMAGES, RequestCompletion, SessionCommandCompletion,
    lower_session_command, plugin_input,
};
mod extensions;
mod goals;
pub(crate) use goals::UserCancellationFailure;
mod execution;
mod models;
mod open;
mod plan;
mod plugin;
mod plugin_watch;
mod requests;
pub(crate) use requests::InputDelivery;
mod compression;
pub(crate) mod delivery;
mod presentation;
pub(crate) mod view;
pub(crate) use presentation::SessionPresentation;

#[cfg(test)]
#[path = "controller/native_provider_vcr_tests.rs"]
mod native_provider_vcr_tests;

use std::{
    sync::{Arc, Mutex as StdMutex},
    time::Duration,
};

use mimir_agent::{
    RunInput, SessionMode,
    events::{RunEvent, SessionEvent},
};
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

use crate::runtime::{RuntimeHost, SessionHost, SessionHostFollowUp};

use crate::runtime::config::{SessionConfigChange, SessionConfiguration};
use mimir_types::StopReason;

#[derive(Clone, Debug)]
pub(crate) enum SessionUpdate {
    State,
    Checkpoint(Arc<delivery::DeliveryCheckpoint>),
    Started(Arc<RunInput>),
    FollowUpAccepted {
        input: Arc<RunInput>,
    },
    Finished(Result<PromptOutcome, PromptError>),
    ShellFinished(Arc<Result<mimir_agent::FinishedTool, String>>),
    CompressionFinished(Result<mimir_agent::HistoryCompressionOutcome, String>),
    Event {
        event: Arc<SessionEvent>,
        kind: crate::session::ActiveStreamKind,
        plan: Option<crate::plan::PlanDocument>,
    },
    Display(String),
    Goal(Option<mimir_types::GoalRecord>),
    ContextWindow(u64),
    WorkersChanged,
    WorkerCompleted(String),
    SubagentCompletion(Arc<mimir_agent::PromptCommandSubagentCompletion>),
    PlanChanged(mimir_memory::SessionPlanLifecycle),
}

#[derive(Clone, Debug)]
pub(crate) enum PromptError {
    InvalidInput(String),
    InvalidState(String),
    NoModel,
    ImageUnsupported,
    Configuration(super::config::ConfigurationError),
    RunFailed {
        message: String,
        diagnostic: mimir_types::FailureDiagnostic,
    },
    Failed(String),
}

impl PromptError {
    pub(crate) fn failure_diagnostic(&self) -> mimir_types::FailureDiagnostic {
        match self {
            Self::RunFailed { diagnostic, .. } => *diagnostic,
            _ => mimir_types::FailureDiagnostic::Internal,
        }
    }
}

impl From<String> for PromptError {
    fn from(message: String) -> Self {
        Self::Failed(message)
    }
}

impl From<super::config::ConfigurationError> for PromptError {
    fn from(error: super::config::ConfigurationError) -> Self {
        Self::Configuration(error)
    }
}

impl std::fmt::Display for PromptError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoModel => formatter.write_str("No model selected for this session"),
            Self::ImageUnsupported => {
                formatter.write_str("selected model does not accept image input")
            }
            Self::Configuration(error) => error.fmt(formatter),
            Self::InvalidInput(message)
            | Self::InvalidState(message)
            | Self::RunFailed { message, .. }
            | Self::Failed(message) => formatter.write_str(message),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct PromptOutcome {
    pub(crate) stop_reason: StopReason,
    pub(crate) interaction: Option<mimir_types::GoalRecord>,
}

impl PromptOutcome {
    fn new(stop_reason: StopReason) -> Self {
        Self {
            stop_reason,
            interaction: None,
        }
    }
}

const CANCEL_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Default)]
struct ControllerLifecycle {
    goal_control_epoch: u64,
    epoch: u64,
    active_commands: usize,
    retiring: bool,
    configuring: bool,
    active_request: Option<String>,
    /// An ended root whose terminal journal classification still needs recovery.
    failed_terminal_settlement: Option<(RunInput, String)>,
    running_configuration: Option<SessionConfiguration>,
    execution_preparation: Option<mimir_plugin::session_control::ExecutionPreparation>,
    protection_cleanup_pending: bool,
    user_cancellation: goals::UserCancellationState,
}

impl ControllerLifecycle {
    fn begin_prompt(&mut self, id: String) -> Result<(), String> {
        if self.retiring {
            return Err(String::from("session is retiring"));
        }
        if self.configuring {
            return Err("extensions are being applied; retry when application finishes".into());
        }
        if self.active_request.is_some()
            || self.user_cancellation.is_pending()
            || self.failed_terminal_settlement.is_some()
        {
            return Err(String::from(
                "a prompt or terminal persistence recovery is already active for this session",
            ));
        }
        self.epoch = self.epoch.saturating_add(1);
        self.active_request = Some(id);
        self.goal_control_epoch += 1;
        Ok(())
    }
    fn ensure_active(&self) -> Result<(), String> {
        if self.retiring {
            Err(String::from("session is retiring"))
        } else {
            Ok(())
        }
    }

    fn check_config(&self) -> Result<bool, String> {
        if self.retiring {
            Err(String::from("session is retiring"))
        } else {
            Ok(self.active_request.is_some()
                || self.user_cancellation.is_pending()
                || self.failed_terminal_settlement.is_some())
        }
    }

    fn retire(&mut self) {
        self.retiring = true;
        self.goal_control_epoch += 1;
    }

    fn finish_prompt(&mut self) {
        self.active_request = None;
        self.goal_control_epoch += 1;
        self.running_configuration = None;
    }
}

pub(crate) struct SessionController {
    runtime: RuntimeHost,
    host: Mutex<Option<SessionHost>>,
    lifecycle: StdMutex<ControllerLifecycle>,
    composition: mimir_runtime::Context,
    idle: tokio::sync::Notify,
    host_operation: super::activity::OperationBoundary,
    cancelled_flush: super::activity::OperationBoundary,
    keyed_admission: super::activity::OperationBoundary,
    #[cfg(test)]
    goal_edit_steering_barrier: StdMutex<Option<(CancellationToken, CancellationToken)>>,
    prompt_cancel: Arc<StdMutex<CancellationToken>>,
    command_lifetime: StdMutex<CancellationToken>,
    request_completions: StdMutex<commands::RequestCompletions>,
    config: StdMutex<crate::runtime::config::SessionConfiguration>,
    config_pending: StdMutex<Option<crate::runtime::config::SessionConfiguration>>,
    capabilities_dirty: std::sync::atomic::AtomicBool,
    memory: mimir_memory::JsonlSessionStore,
    session_id: String,
    goal_control_owner: uuid::Uuid,
    cwd: std::path::PathBuf,
    frontend: crate::runtime::SessionFrontend,
    child_journal_dir: std::path::PathBuf,
    tool_output_artifact_dir: Option<std::path::PathBuf>,
    supports_images: std::sync::atomic::AtomicBool,
    context_window: std::sync::atomic::AtomicU64,
    presentation: StdMutex<Arc<SessionPresentation>>,
    stream_control: StdMutex<Option<mimir_agent::AgentStreamControl>>,
    user_requests: StdMutex<mimir_tools::ask_user::UserRequests>,
    commands: crate::commands::HumanCommandRegistry,
    tool_runtime: Arc<mimir_agent::ToolExecutionRuntime>,
    tool_catalog: mimir_tools::ToolCatalog,
    tool_interception: mimir_agent::AgentInterception,
    observation_broker: mimir_agent::SessionObservationBroker,
    pub(crate) tool_extensions: mimir_tools::Extensions,
    pub(crate) mcp: crate::mcp::McpRuntime,
    pub(crate) follow_ups: crate::session::FollowUpQueue,
    notices: crate::runtime::notices::SessionNotices,
    completion_rx: Arc<
        Mutex<tokio::sync::mpsc::UnboundedReceiver<crate::subagents::runs::SubagentCompletion>>,
    >,

    updates: delivery::SessionDelivery,
    _native_delivery: mimir_agent::NativeDeliveryRegistration,

    subagents: StdMutex<crate::subagents::runs::SubagentRuns>,
    plugin_watch: StdMutex<Option<notify::RecommendedWatcher>>,
    /// Cross-process execution ownership, released only after cleanup settles.
    lease: StdMutex<Option<mimir_memory::SessionLease>>,
    /// A human reload is pending, including its deferred idle retry.
    plugin_reload_pending: std::sync::atomic::AtomicBool,
}

fn reload_message(outcome: &super::host::ReconcileOutcome) -> String {
    if outcome.changed == 0 && outcome.diagnostics.is_empty() {
        "Plugins are already up to date.".into()
    } else {
        let summary = format!(
            "Plugin reconciliation changed {} mount(s).",
            outcome.changed
        );
        if outcome.diagnostics.is_empty() {
            summary
        } else {
            format!("{summary}\n{}", outcome.diagnostics.join("\n"))
        }
    }
}

const RETAINED_TERMINAL_LIMIT: usize = 32;

impl SessionController {
    pub(crate) fn terminal_owners(
        &self,
    ) -> Vec<(mimir_tools::SessionAgent, mimir_tools::ToolRuntimeState)> {
        std::iter::once((mimir_tools::SessionAgent::Main, self.tool_runtime.state()))
            .chain(self.subagents().child_tool_runtimes().into_iter().map(
                |(handle, attempt, runtime)| {
                    (
                        mimir_tools::SessionAgent::Child { handle, attempt },
                        runtime,
                    )
                },
            ))
            .collect()
    }

    pub(crate) fn retained_terminals(
        &self,
    ) -> Vec<(
        mimir_tools::SessionAgent,
        mimir_tools::RetainedTerminalSnapshot,
    )> {
        let mut terminals = self
            .terminal_owners()
            .into_iter()
            .flat_map(|(agent, runtime)| {
                runtime
                    .retained_terminal_snapshots(RETAINED_TERMINAL_LIMIT)
                    .into_iter()
                    .map(move |terminal| (agent.clone(), terminal))
            })
            .collect::<Vec<_>>();
        terminals.sort_by_key(|(_, terminal)| {
            (
                terminal.status != mimir_tools::RetainedTerminalStatus::Running,
                std::cmp::Reverse(terminal.started_at_ms),
            )
        });
        terminals.truncate(RETAINED_TERMINAL_LIMIT);
        terminals
    }

    /// Does not consume output the agent's model has not read.
    pub(crate) fn retained_terminal_tail(
        &self,
        launch_id: uuid::Uuid,
        max_bytes: usize,
    ) -> std::io::Result<Option<String>> {
        for (_, runtime) in self.terminal_owners() {
            if let Some(tail) = runtime.retained_terminal_tail(launch_id, max_bytes)? {
                return Ok(Some(tail));
            }
        }
        Ok(None)
    }

    #[cfg(test)]
    pub(crate) fn tool_runtime_for_test(&self) -> mimir_tools::ToolRuntimeState {
        self.tool_runtime.state()
    }

    #[cfg(test)]
    pub(crate) fn host_for_test(&self) -> tokio::sync::MappedMutexGuard<'_, SessionHost> {
        tokio::sync::MutexGuard::map(self.host.try_lock().expect("test host is idle"), |host| {
            host.as_mut().expect("test session is open")
        })
    }

    #[cfg(test)]
    pub(crate) async fn host_for_test_async(
        &self,
    ) -> tokio::sync::MappedMutexGuard<'_, SessionHost> {
        tokio::sync::MutexGuard::map(self.host.lock().await, |host| {
            host.as_mut().expect("test session is open")
        })
    }

    #[cfg(test)]
    pub(crate) fn attach_test_agent(&self, agent: Arc<mimir_agent::Agent>) {
        let mut host = self.host_for_test();
        host.session.attach_agent(agent);
        if let Some(agent) = host.session.agent() {
            *self.user_requests.lock().unwrap() =
                agent.tool_runtime_state().user_requests().clone();
        }
        self.publish_presentation(&host);
    }

    pub(crate) fn new(
        runtime: RuntimeHost,
        host: SessionHost,
        prompt_cancel: Arc<StdMutex<CancellationToken>>,
    ) -> Self {
        let config = SessionConfiguration::from_host(&host, host.mode);
        let subagents = host.subagents().clone();
        let memory = host.memory().clone();
        let session_id = host.config().id.clone();
        let cwd = host.config().cwd.clone();
        let frontend = host.frontend();
        let child_journal_dir = host.config().subagent_journal_dir();
        let tool_output_artifact_dir = host.config().tool_output_artifact_dir().ok();
        let supports_images = std::sync::atomic::AtomicBool::new(
            host.connected_provider
                .as_ref()
                .is_some_and(crate::llm::connection::Connection::model_supports_image_input),
        );
        let commands = host.commands.clone();
        let tool_extensions = host.tool_extensions.clone();
        let follow_ups = tool_extensions
            .get::<crate::session::FollowUpQueue>()
            .expect("session hosts install their follow-up queue")
            .as_ref()
            .clone();
        let notices = tool_extensions
            .get::<crate::runtime::notices::SessionNotices>()
            .expect("session hosts install their plugin notice queue")
            .as_ref()
            .clone();
        let mcp = host.mcp.clone();
        let completion_rx = host.completion_rx.clone();
        let context_window = std::sync::atomic::AtomicU64::new(
            host.connected_provider
                .as_ref()
                .map_or(0, crate::llm::connection::Connection::context_window),
        );
        let user_requests = host.tool_runtime.state().user_requests().clone();

        let mut presentation = SessionPresentation::from_host(&host);
        presentation.mode = config.selected.mode;
        let presentation = StdMutex::new(Arc::new(presentation));
        let updates = host.updates.clone();
        let native_delivery = updates.attach_native(&host.observation_broker(), &session_id);
        let children = updates.clone();
        subagents.observe_changes(move |runs, handle| children.child_changed(runs, handle));
        Self {
            runtime,
            tool_runtime: host.tool_runtime.clone(),
            tool_catalog: host.tool_catalog.clone(),
            tool_interception: host.agent_interception.clone(),
            observation_broker: host.observation_broker.clone(),
            composition: host.composition_context(),
            host: Mutex::new(Some(host)),
            lifecycle: StdMutex::new(ControllerLifecycle::default()),
            idle: tokio::sync::Notify::new(),
            host_operation: super::activity::OperationBoundary::default(),
            cancelled_flush: super::activity::OperationBoundary::default(),
            keyed_admission: super::activity::OperationBoundary::default(),
            #[cfg(test)]
            goal_edit_steering_barrier: StdMutex::new(None),
            prompt_cancel,
            command_lifetime: StdMutex::new(CancellationToken::new()),
            request_completions: StdMutex::new(commands::RequestCompletions::default()),
            config_pending: StdMutex::new(None),
            capabilities_dirty: std::sync::atomic::AtomicBool::new(false),
            config: StdMutex::new(config),
            memory,
            session_id,
            goal_control_owner: uuid::Uuid::new_v4(),
            cwd,
            frontend,
            child_journal_dir,
            tool_output_artifact_dir,
            supports_images,
            context_window,
            presentation,
            stream_control: StdMutex::new(None),
            user_requests: StdMutex::new(user_requests),
            commands,
            tool_extensions,
            mcp,
            follow_ups,
            notices,
            completion_rx,

            updates,
            _native_delivery: native_delivery,
            subagents: StdMutex::new(subagents),
            plugin_watch: StdMutex::new(None),
            lease: StdMutex::new(None),
            plugin_reload_pending: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Views rebuild from the branch even when its saved configuration cannot be applied.
    async fn restore_branch(
        &self,
        projection: &mimir_memory::SessionProjectionSnapshot,
        change: delivery::BranchChange,
    ) -> Result<(), String> {
        let _boundary = self.host_operation.lock().await;
        let restored = async {
            {
                let mut locked = self.host.lock().await;
                let host = locked.as_mut().ok_or("session is closed")?;
                host.session_mut()
                    .restore_goal_projection(projection.goal.clone());
                self.publish_presentation(host);
            }
            let mut selected = self
                .config
                .lock()
                .expect("session config mutex poisoned")
                .clone();
            selected.restore_projection(projection)?;
            let applied = if let Some(reason) = selected.unavailable.as_ref() {
                let error = selected
                    .clone()
                    .set(selected.effective())
                    .err()
                    .unwrap_or_else(|| reason.clone());
                Err(super::config::ConfigurationError::InvalidSelection(error))
            } else {
                self.update_host(&selected, false, None, false).await
            };
            if let Err(error) = applied {
                // Navigation has already committed, so keep that branch's selection and block model work.
                selected.unavailable.get_or_insert_with(|| {
                    "Selected model cannot be configured. Retry it or select a replacement.".into()
                });
                *self.config.lock().expect("session config mutex poisoned") = selected;
                let host = self.host.lock().await;
                if let Some(host) = host.as_ref() {
                    self.publish_presentation(host);
                }
                return Err(error.to_string());
            }
            Ok::<_, String>(())
        }
        .await;
        change.reset(
            &projection.active_leaf,
            plugin::view_state(self, &projection.control_state()),
        );
        restored
    }

    pub(crate) fn configuration(&self) -> SessionConfiguration {
        self.config_pending
            .lock()
            .expect("session pending config mutex poisoned")
            .clone()
            .unwrap_or_else(|| {
                self.config
                    .lock()
                    .expect("session config mutex poisoned")
                    .clone()
            })
    }

    pub(crate) fn input_context(&self) -> Result<(std::path::PathBuf, bool), String> {
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .ensure_active()?;
        // Pending configuration applies to the next turn, so validate new input against it.
        let pending = self
            .config_pending
            .lock()
            .expect("session pending config mutex poisoned");
        let supports_images = pending.as_ref().map_or_else(
            || {
                self.supports_images
                    .load(std::sync::atomic::Ordering::Acquire)
            },
            |next| {
                next.current_model()
                    .is_some_and(|model| model.supports_images)
            },
        );
        Ok((self.cwd.clone(), supports_images))
    }

    fn accepts_image_submission(&self) -> Result<bool, String> {
        let (_, supports_images) = self.input_context()?;
        Ok(supports_images
            || self.configuration().selected.provider.as_deref()
                == Some(super::studio_local::PROVIDER))
    }

    pub(crate) fn answer_user_request(
        &self,
        id: &str,
        response: mimir_tools::ask_user::AskUserResponse,
    ) -> bool {
        let answered = {
            // Match Stop's lock order and hold the lock so Stop cannot race between validation and waiter consumption.
            let lifecycle = self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            if lifecycle.ensure_active().is_err()
                || self
                    .prompt_cancel
                    .lock()
                    .expect("prompt cancellation mutex poisoned")
                    .is_cancelled()
            {
                return false;
            }
            self.user_requests
                .lock()
                .expect("session question state mutex poisoned")
                .answer(id, lifecycle.active_request.clone(), response)
        };
        if answered {
            self.publish_update(SessionUpdate::State);
        }
        answered
    }

    pub(crate) fn context_window(&self) -> u64 {
        self.context_window
            .load(std::sync::atomic::Ordering::Acquire)
    }

    pub(crate) fn is_retiring(&self) -> bool {
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .retiring
    }

    /// Takes effect at the next prompt and preserves any model or mode change already queued.
    pub(crate) fn refresh_capabilities(&self) {
        self.capabilities_dirty
            .store(true, std::sync::atomic::Ordering::Release);
    }

    pub(crate) fn subscribe(&self) -> delivery::DeliveryReceiver {
        self.updates.subscribe()
    }

    pub(crate) async fn delivery_snapshot(
        &self,
    ) -> Result<
        (
            Arc<mimir_memory::SessionProjectionSnapshot>,
            delivery::DeliveryReceiver,
        ),
        String,
    > {
        let (target, receiver) = self.updates.snapshot();
        let projection = self.projection_at(target.target.clone()).await?;
        Ok((projection, receiver))
    }

    fn publish_update(&self, update: SessionUpdate) {
        let request_id = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .active_request
            .clone();
        let _ = self.updates.send((request_id, update));
    }

    pub(crate) fn display(&self, message: impl Into<String>) {
        self.publish_update(SessionUpdate::Display(message.into()));
    }

    pub(crate) async fn reconcile_plugins(&self) -> Result<super::host::ReconcileOutcome, String> {
        // Lock order: the runtime plugin operation is always taken before `host_operation`.
        let cancellation = self.command_token();
        // Retirement releases a reload waiting for either boundary, but a started application is always awaited.
        let _plugin_operation = tokio::select! {
            biased;
            () = cancellation.cancelled() => return Err("session is closed".into()),
            operation = self.runtime.begin_plugin_operation() => operation,
        };
        let _host_operation = tokio::select! {
            biased;
            () = cancellation.cancelled() => return Err("session is closed".into()),
            operation = self.host_operation.lock() => operation,
        };
        let _admission = self.begin_extension_application()?;
        let mut host = self.host.lock().await;
        let host = host.as_mut().ok_or("session is closed")?;
        let outcome = self.runtime.reconcile_plugins_locked(host).await;
        // Publish the post-pass skill registrations before the reload can be reported finished.
        self.publish_presentation(host);
        Ok(outcome)
    }

    async fn persist_display(&self, text: &str) -> Result<mimir_memory::SessionLeafTarget, String> {
        let outcome = self
            .memory
            .append_entries(
                &self.session_id,
                mimir_memory::SessionAppendParent::Active,
                &[mimir_memory::SessionAppendItem::Message(
                    mimir_types::Message::assistant_blocks(vec![
                        mimir_types::ContentBlock::DisplayText {
                            text: text.to_string(),
                        },
                    ]),
                )],
            )
            .await
            .map_err(|error| format!("failed to save public response: {error}"))?;
        let target =
            mimir_memory::SessionLeafTarget::from_entry_id(outcome.entry_ids.last().cloned());
        if let Some(entry_id) = outcome.entry_ids.into_iter().next() {
            self.publish_update(SessionUpdate::Event {
                event: Arc::new(SessionEvent::Run(RunEvent::MessageCommitted { entry_id })),
                kind: crate::session::ActiveStreamKind::AgentTurn,
                plan: None,
            });
        }
        Ok(target)
    }

    async fn display_response(&self, text: &str) -> Result<(), String> {
        let _commit = self.observation_broker.projection_commit().await;
        let target = self.persist_display(text).await?;
        self.display(text);
        self.updates.checkpoint(target);
        Ok(())
    }

    async fn display_goal(&self, record: Option<mimir_types::GoalRecord>) -> Result<(), String> {
        let message = record.as_ref().map_or_else(
            || "No goal exists in this session.".to_string(),
            crate::goal::render,
        );
        let _commit = self.observation_broker.projection_commit().await;
        let target = self.persist_display(&message).await?;
        self.publish_update(SessionUpdate::Goal(record));
        self.updates.checkpoint(target);
        Ok(())
    }

    pub(crate) async fn connected_context(
        &self,
    ) -> Result<
        (
            crate::session::SessionConfig,
            crate::llm::connection::Connection,
        ),
        String,
    > {
        let host = self.host.lock().await;
        let host = host.as_ref().ok_or("session is closed")?;
        Ok((
            host.config().clone(),
            host.connected_provider.clone().ok_or(
                "no model is set up. Start `mimir` in a terminal and choose one with /model",
            )?,
        ))
    }

    pub(crate) async fn has_agent(&self) -> bool {
        self.host
            .lock()
            .await
            .as_ref()
            .is_some_and(|host| host.session().agent().is_some())
    }

    pub(crate) fn subagents(&self) -> crate::subagents::runs::SubagentRuns {
        self.subagents
            .lock()
            .expect("session subagents mutex poisoned")
            .clone()
    }

    pub(crate) fn command_snapshot(&self) -> Result<crate::commands::CommandSnapshot, String> {
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .ensure_active()?;
        Ok(self.commands.snapshot())
    }

    pub(crate) async fn reload_native_model_settings(&self) -> Result<(), String> {
        let current = self.configuration();
        let mut settings = current.settings.clone();
        let (loaded, _) = settings.load_settings(self.runtime.config_store(), None);
        settings.apply_settings(loaded);
        self.configure(SessionConfigChange {
            settings: Some(settings),
            provider: current.selected.provider,
            model: current.selected.model,
            ..Default::default()
        })
        .await
        .map(drop)
        .map_err(|error| error.to_string())
    }

    pub(crate) async fn configure(
        &self,
        mut change: SessionConfigChange,
    ) -> Result<SessionConfiguration, super::config::ConfigurationError> {
        use super::config::ConfigurationError;
        let _serialized = self.host_operation.lock().await;
        let prompt_active = self
            .lifecycle
            .lock()
            .expect("Session lifecycle mutex poisoned")
            .check_config()
            .map_err(ConfigurationError::InvalidState)?;
        if !prompt_active && self.has_local_protection() {
            self.finish_local_protection(None)
                .await
                .map_err(ConfigurationError::InvalidState)?;
        }
        if let Some(settings) = change.settings.as_mut() {
            self.runtime
                .refresh_studio_catalog(settings)
                .await
                .map_err(ConfigurationError::InvalidState)?;
        }
        let current = self.configuration();
        let mut next = current.clone();
        next.apply(&change)
            .map_err(ConfigurationError::InvalidSelection)?;
        if prompt_active {
            let entries = next.effective().persistence_entries();
            self.memory
                .append_entries(
                    &self.session_id,
                    mimir_memory::SessionAppendParent::Active,
                    &entries,
                )
                .await
                .map_err(|error| ConfigurationError::from(color_eyre::eyre::Report::new(error)))?;
            *self
                .config_pending
                .lock()
                .expect("Session pending config mutex poisoned") = Some(next.clone());
            let mut presentation = self.presentation().as_ref().clone();
            presentation.mode = next.selected.mode;
            presentation.config = next.settings.clone();
            presentation.config.thinking_effort = next.selected.reasoning;
            let presentation = Arc::new(presentation);
            *self
                .presentation
                .lock()
                .expect("session presentation mutex poisoned") = presentation.clone();
            self.publish_update(SessionUpdate::State);
            return Ok(next);
        }
        if let Err(error) = self.update_host(&next, true, None, false).await {
            // A failed retry of the same model keeps that selection and marks it unavailable.
            if matches!(&error, ConfigurationError::Setup(_))
                && current.selected.provider == next.selected.provider
                && current.selected.model == next.selected.model
            {
                let mut retained = current;
                retained.unavailable = Some(
                    "Selected model cannot be configured. Retry it or select a replacement.".into(),
                );
                let mut pending = self
                    .config_pending
                    .lock()
                    .expect("session pending config mutex poisoned");
                if pending.is_some() {
                    *pending = Some(retained);
                } else {
                    *self.config.lock().expect("session config mutex poisoned") = retained;
                }
                drop(pending);
                self.publish_update(SessionUpdate::State);
            }
            return Err(error);
        }
        *self
            .config_pending
            .lock()
            .expect("Session pending config mutex poisoned") = None;
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .execution_preparation = None;
        self.publish_update(SessionUpdate::State);
        Ok(next)
    }

    async fn update_host(
        &self,
        selected: &crate::runtime::config::SessionConfiguration,
        persist: bool,
        prompt_cancel: Option<&CancellationToken>,
        rebuild: bool,
    ) -> Result<(), super::config::ConfigurationError> {
        use super::config::ConfigurationError;
        self.ensure_rebuild_allowed(prompt_cancel)
            .map_err(ConfigurationError::InvalidState)?;

        let mut locked = self.host.lock().await;
        let host = locked
            .as_mut()
            .ok_or_else(|| ConfigurationError::InvalidState("session is closed".into()))?;
        let updated = !rebuild
            && host
                .update_request_configuration(
                    &self.runtime,
                    &selected.effective(),
                    &selected.settings,
                    persist,
                )
                .await?;
        let warnings = if updated {
            Vec::new()
        } else {
            host.apply_configuration(
                &self.runtime,
                &selected.effective(),
                &selected.settings,
                persist,
                prompt_cancel,
            )
            .await?
        };
        for warning in warnings {
            if self.runtime.frontend == crate::runtime::SessionFrontend::Tui {
                self.display(format!("Session configuration warning: {warning}"));
            } else {
                eprintln!("Session configuration warning: {warning}");
            }
        }
        *self
            .user_requests
            .lock()
            .expect("session question state mutex poisoned") = host
            .session()
            .agent()
            .map_or_else(
                || host.tool_runtime.state(),
                |agent| agent.tool_runtime_state(),
            )
            .user_requests()
            .clone();
        let context_window = host
            .connected_provider
            .as_ref()
            .map_or(0, crate::llm::connection::Connection::context_window);
        self.context_window
            .store(context_window, std::sync::atomic::Ordering::Release);
        self.supports_images.store(
            host.connected_provider
                .as_ref()
                .is_some_and(crate::llm::connection::Connection::model_supports_image_input),
            std::sync::atomic::Ordering::Release,
        );
        let mut committed = selected.clone();
        committed.settings = host.config().clone();
        *self.config.lock().expect("Session config mutex poisoned") = committed;
        self.publish_update(SessionUpdate::ContextWindow(context_window));
        self.publish_presentation(host);
        Ok(())
    }

    fn ensure_rebuild_allowed(
        &self,
        prompt_cancel: Option<&CancellationToken>,
    ) -> Result<(), String> {
        self.lifecycle
            .lock()
            .expect("Session lifecycle mutex poisoned")
            .ensure_active()?;
        if prompt_cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(String::from(
                "prompt was cancelled before configuration applied",
            ));
        }
        Ok(())
    }

    async fn recover_after_hard_cancel(&self) -> Result<(), String> {
        let _host_operation = self.host_operation.lock().await;
        let pending = self
            .config_pending
            .lock()
            .expect("Session pending config mutex poisoned")
            .clone();
        let selected = pending.clone().unwrap_or_else(|| {
            self.config
                .lock()
                .expect("Session config mutex poisoned")
                .clone()
        });
        self.update_host(&selected, pending.is_some(), None, true)
            .await?;
        if pending.is_some() {
            *self
                .config_pending
                .lock()
                .expect("Session pending config mutex poisoned") = None;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Session prompt handling keeps command routing, execution, and response settlement together"
    )]
    async fn run_prompt(
        self: &Arc<Self>,
        input: RunInput,
        token: &CancellationToken,
        request_id: &str,
        prepared_goal: Option<crate::goal::PreparedGoal>,
    ) -> Result<PromptOutcome, PromptError> {
        self.flush_cancelled_requests().await?;
        if token.is_cancelled() {
            return Ok(PromptOutcome::new(StopReason::Cancelled));
        }
        if let Err(error) = self.refresh_command_configuration(token).await {
            if token.is_cancelled() {
                return Ok(PromptOutcome::new(StopReason::Cancelled));
            }
            return Err(error.into());
        }
        // Command callbacks may select models, so resolve the next choice only after dispatch.
        let mut execution_window = input.execution_window().cloned();
        let mut use_outer_window = true;
        // Lowering a command replaces the input, not the request it answers.
        let submission_key = input.submission_key().map(str::to_owned);
        let mut input = input;
        let mut command_mode = None;

        let is_prepared_goal = prepared_goal.is_some();
        let mut pending_goal = prepared_goal;
        let accepted = {
            let locked = self.host.lock().await;
            let host = locked
                .as_ref()
                .ok_or_else(|| String::from("session is closed"))?;
            if is_prepared_goal {
                None
            } else {
                host.command_snapshot().accept(input.visible_text())
            }
        };
        let ordinary_prompt = !is_prepared_goal && accepted.is_none();
        if let Some(accepted) = accepted {
            let accepted =
                accepted.map_err(|error| PromptError::InvalidInput(error.to_string()))?;
            let outcome = tokio::select! {
                biased;
                () = token.cancelled() => {
                    return Ok(PromptOutcome::new(StopReason::Cancelled));
                }
                outcome = accepted.dispatch_with_deadline(execution_window.as_ref().map(mimir_agent::ExecutionWindow::deadline)) => {
                    outcome.map_err(PromptError::InvalidInput)?
                }
            };
            match outcome {
                crate::commands::CommandOutcome::Display(message) => {
                    self.display_response(&message).await?;
                    return Ok(PromptOutcome::new(StopReason::EndTurn));
                }
                crate::commands::CommandOutcome::Handled => {
                    return Ok(PromptOutcome::new(StopReason::EndTurn));
                }
                crate::commands::CommandOutcome::Submit { .. } => {
                    return Err(PromptError::InvalidState(
                        "human submission reached model-turn dispatch".into(),
                    ));
                }
                crate::commands::CommandOutcome::Native(crate::commands::TuiCommand::Session(
                    command,
                )) => match commands::lower_session_command(command, input) {
                    commands::SessionCommandAction::ReloadPlugins => {
                        let message = self.reload_plugins().await?;
                        self.display_response(&message).await?;
                        return Ok(PromptOutcome::new(StopReason::EndTurn));
                    }
                    commands::SessionCommandAction::Compress => {
                        let result = self.compress_history(token).await;
                        return if token.is_cancelled() {
                            Ok(PromptOutcome::new(StopReason::Cancelled))
                        } else {
                            result
                                .map_err(|error| {
                                    PromptError::Failed(format!(
                                        "failed to compress context: {error}"
                                    ))
                                })
                                .map(|_| PromptOutcome::new(StopReason::EndTurn))
                        };
                    }
                    commands::SessionCommandAction::Goal {
                        command,
                        input: start_input,
                    } => {
                        let action = self
                            .host
                            .lock()
                            .await
                            .as_mut()
                            .ok_or_else(|| String::from("session is closed"))?
                            .session_mut()
                            .lower_goal(
                                command,
                                start_input,
                                execution_window
                                    .as_ref()
                                    .map(mimir_agent::ExecutionWindow::remaining),
                                None,
                            )
                            .map_err(|message| PromptError::InvalidState(message.into()))?;
                        match action {
                            crate::goal::GoalAction::Start(goal)
                            | crate::goal::GoalAction::Resume(goal) => {
                                command_mode = Some(SessionMode::Build);
                                input = goal.input();
                                use_outer_window = false;
                                pending_goal = Some(goal);
                            }
                            crate::goal::GoalAction::Show(record) => {
                                self.display_goal(record).await?;
                                return Ok(PromptOutcome::new(StopReason::EndTurn));
                            }
                            crate::goal::GoalAction::Changed(record) => {
                                self.persist_goal_changes().await?;
                                self.display_goal(Some(record.clone())).await?;
                                return if crate::goal::interaction(&record).is_some() {
                                    Ok(interaction_required_response(&record))
                                } else {
                                    Ok(PromptOutcome::new(StopReason::EndTurn))
                                };
                            }
                            crate::goal::GoalAction::Cleared(record) => {
                                self.persist_goal_changes().await?;
                                self.display_goal(Some(record.clone())).await?;
                                return Ok(PromptOutcome::new(StopReason::EndTurn));
                            }
                        }
                    }
                    commands::SessionCommandAction::SetMode(mode) => {
                        self.ensure_mode_available(mode)
                            .await
                            .map_err(PromptError::InvalidState)?;
                        // Use `configure` so a mode command merges with pending configuration and leaves no stale pending mode.
                        self.configure(SessionConfigChange {
                            mode: Some(mode),
                            ..Default::default()
                        })
                        .await?;
                        self.display_response(match mode {
                            SessionMode::Plan => "Plan mode enabled.",
                            SessionMode::Build => "Build mode enabled.",
                        })
                        .await?;
                        return Ok(PromptOutcome::new(StopReason::EndTurn));
                    }
                    commands::SessionCommandAction::Start {
                        mode,
                        input: lowered,
                    } => {
                        self.ensure_mode_available(mode)
                            .await
                            .map_err(PromptError::InvalidState)?;
                        command_mode = Some(mode);
                        input = lowered;
                    }
                },
                crate::commands::CommandOutcome::Native(_) => {
                    return Err(PromptError::InvalidInput(
                        "frontend-specific command reached session dispatch".into(),
                    ));
                }
            }
        }
        if ordinary_prompt {
            input = self
                .host
                .lock()
                .await
                .as_ref()
                .ok_or_else(|| String::from("session is closed"))?
                .session()
                .route_goal_prompt(input);
            execution_window = input.execution_window().cloned();
            use_outer_window = false;
        }

        self.wait_for_local_server(
            token,
            execution_window
                .as_ref()
                .map(mimir_agent::ExecutionWindow::remaining),
        )
        .await;
        let execution = match self.prepare_execution(token, command_mode).await {
            Ok(execution) => execution,
            Err(_) if token.is_cancelled() => {
                return Ok(PromptOutcome::new(StopReason::Cancelled));
            }
            Err(error) => return Err(error.into()),
        };
        if !input.images().is_empty()
            && execution.configuration.selected.provider.as_deref()
                == Some(super::studio_local::PROVIDER)
            && !execution
                .configuration
                .current_model()
                .is_some_and(|model| model.supports_images)
        {
            return Err(PromptError::ImageUnsupported);
        }
        let prompt_mode = execution.configuration.effective().mode;
        let root_goal_id = match input.task_intent() {
            mimir_types::TaskIntent::Goal { goal } => Some(goal.id.clone()),
            _ => None,
        };

        let accepted_input = input.clone();
        let mut locked = self.host.lock().await;
        let host = locked
            .as_mut()
            .ok_or_else(|| String::from("session is closed"))?;
        let mut stream = {
            let mut lifecycle = self
                .lifecycle
                .lock()
                .expect("Session lifecycle mutex poisoned");
            lifecycle.ensure_active()?;
            if token.is_cancelled() {
                return Ok(PromptOutcome::new(StopReason::Cancelled));
            }
            if host.session().agent().is_none() {
                return Err(PromptError::NoModel);
            }
            let mut input = input.with_prompt_command_id(request_id);
            if let Some(key) = submission_key {
                input = input.with_submission_key(key);
            }
            let stream = host
                .start(
                    input,
                    use_outer_window
                        .then_some(execution_window.as_ref())
                        .flatten(),
                )
                .map_err(|error| format!("prompt could not start: {error}"))?;
            lifecycle.running_configuration = Some(execution.configuration.clone());
            lifecycle.execution_preparation = None;
            *self
                .stream_control
                .lock()
                .expect("session stream control mutex poisoned") = host.session().stream_control();
            stream
        };

        if let Some(goal) = pending_goal {
            host.session_mut().commit_goal(goal);
        }

        self.publish_update(SessionUpdate::ContextWindow(
            host.connected_provider
                .as_ref()
                .map_or(0, crate::llm::connection::Connection::context_window),
        ));
        self.publish_presentation(host);
        self.publish_update(SessionUpdate::Started(Arc::new(accepted_input)));
        drop(locked);
        drop(execution);
        let mut hard_cancelled = false;
        let result: Result<PromptOutcome, PromptError> = async {
            let mut cancel_deadline = None;
            loop {
                let event = if let Some(deadline) = cancel_deadline {
                    if let Ok(event) = tokio::time::timeout_at(deadline, stream.next()).await { event } else {
                        hard_cancelled = true;
                        self.host.lock().await.as_mut().ok_or_else(|| String::from("session is closed"))?.session_mut().hard_cancel();
                        return Ok(PromptOutcome::new(StopReason::Cancelled));
                    }
                } else {
                    tokio::select! {
                        biased;
                        () = token.cancelled() => {
                            // Retirement is the owner releasing the session, not a cancel request.
                            if self.is_retiring() {
                                stream.control().cancel_as_owner();
                            } else {
                                stream.control().cancel();
                            }
                            cancel_deadline = Some(tokio::time::Instant::now() + CANCEL_DRAIN_TIMEOUT);
                            continue;
                        }
                        event = stream.next() => event,
                    }
                };
                let mut locked = self.host.lock().await;
                let host = locked.as_mut().ok_or_else(|| String::from("session is closed"))?;
                host.session_mut().clear_if_stream_finished(event.as_ref());
                if host.session().active_stream_kind().is_none() { self.publish_presentation(host); }
                let Some(event) = event else {
                    // A dropped/failed driver is not proof that cancellation settled.
                    return Err(PromptError::Failed("Mimir event stream ended without completion".into()));
                };
                let plan = if let SessionEvent::Plan(mimir_agent::events::PlanEvent::Proposed { id, .. }) = &event
                {
                    host.observed_plan_document(id).await
                } else { None };
                if let SessionEvent::Turn(mimir_agent::TurnEvent::SteeringApplied { command_id: Some(id), .. }) = &event
                    && let Err(error) = self.settle_steering(id).await {
                    self.display(error);
                }
                self.publish_update(SessionUpdate::Event { event: Arc::new(event.clone()), kind: crate::session::ActiveStreamKind::AgentTurn, plan });

                match event {
                    SessionEvent::Run(RunEvent::Complete(output)) => {
                        self.stream_control.lock().expect("session stream control mutex poisoned").take();
                        if cancel_deadline.is_some() {
                            // Validate native terminal failure before applying a Stop race.
                            terminal_reason(&output.stop_reason)?;
                            return Ok(PromptOutcome::new(StopReason::Cancelled));
                        }

                        if let Some(record) = host.session().goal_record()
                            .filter(|record| {
                                crate::goal::interaction(record).is_some()
                            })
                        {
                            return Ok(interaction_required_response(&record));
                        }
                        if output.goal_completion.is_some() {
                            return Ok(PromptOutcome::new(StopReason::EndTurn));
                        }
                        let stop_reason = terminal_reason(&output.stop_reason)?;

                        if prompt_mode == SessionMode::Plan {
                            let completions = host.finish_plan_turn().await.map_err(|error| {
                                format!("failed to finish Session plan turn: {error}")
                            })?;
                            for completion in completions {
                                self.publish_update(SessionUpdate::SubagentCompletion(Arc::new(completion)));
                            }
                            return Ok(PromptOutcome::new(stop_reason));
                        }
                        if root_goal_id
                            .as_ref()
                            .is_some_and(|goal_id| !host.session().goal_record().is_some_and(|record| &record.id == goal_id && record.phase == mimir_types::GoalPhase::Active))
                        {
                            return Ok(PromptOutcome::new(stop_reason));
                        }

                        drop(locked);
                        let subagents = self.subagents();
                        let mut completions = self.completion_rx.lock().await;
                        // Background work keeps this request open; a wake notice continues it early.
                        let follow_up = loop {
                            let follow_up = tokio::select! {
                                biased;
                                () = token.cancelled() => {
                                    return Ok(PromptOutcome::new(StopReason::Cancelled));
                                }
                                () = self.follow_ups.realtime_ready() => {
                                    return Ok(PromptOutcome::new(stop_reason));
                                }
                                follow_up = crate::runtime::host::next_subagent_follow_up_for(&subagents, &mut completions, &self.session_id, execution_window.as_ref()) => follow_up,
                                () = self.notices.wake_pending() => SessionHostFollowUp::Ready(Vec::new()),
                            };
                            match follow_up {
                                SessionHostFollowUp::Ready(completions) => {
                                    let notices = self.notices.take();
                                    if completions.is_empty() && notices.is_empty() {
                                        continue;
                                    }
                                    break Some(RunInput::boundary_follow_up(completions, notices));
                                }
                                SessionHostFollowUp::Finished => break None,
                            }
                        };

                        drop(completions);
                        let mut locked = self.host.lock().await;
                        let host = locked.as_mut().ok_or_else(|| String::from("session is closed"))?;
                        self.publish_update(SessionUpdate::WorkersChanged);
                        match follow_up {
                            Some(follow_up) => {
                                let input = host.session().preserve_active_goal(follow_up);
                                stream = host.start(
                                    input.clone(),
                                    execution_window.as_ref(),
                                )
                                .map_err(|error| {
                                    format!(
                                        "failed to integrate subagent completion: {error}"
                                    )
                                })?;
                                *self.stream_control.lock().expect("session stream control mutex poisoned") = host.session().stream_control();
                                self.publish_presentation(host);
                                self.publish_update(SessionUpdate::Started(Arc::new(input)));
                            }
                            None => {
                                return Ok(PromptOutcome::new(stop_reason));
                            }
                        }
                    }
                    SessionEvent::Run(RunEvent::Error { message, diagnostic }) => {
                        return run_failure_outcome(cancel_deadline.is_some(), message, diagnostic);
                    }
                    _ => {}
                }
            }
        }
        .await;

        if hard_cancelled {
            self.recover_after_hard_cancel().await?;
        }
        result
    }

    /// A wake notice also ends a boundary wait or, when the session is idle, starts a delivery run.
    pub(crate) fn notify(
        self: &Arc<Self>,
        plugin: &str,
        notice: crate::runtime::notices::PluginNotice,
    ) -> Result<(), String> {
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .ensure_active()?;
        if self.notices.post(plugin, notice)? {
            self.start_next();
        }
        Ok(())
    }

    pub(crate) async fn persist_goal_changes(&self) -> Result<(), String> {
        let Some(context) = self
            .host
            .lock()
            .await
            .as_ref()
            .and_then(|host| host.session().goal_context())
        else {
            return Ok(());
        };
        crate::goal::persist_changes(&self.memory, &self.session_id, &context)
            .await
            .map_err(|error| format!("failed to persist goal command: {error}"))
    }

    pub(crate) fn hold_lease(&self, lease: mimir_memory::SessionLease) {
        *self.lease.lock().expect("session lease mutex poisoned") = Some(lease);
    }

    pub(crate) fn seal_runtime_admission(&self) {
        self.lifecycle
            .lock()
            .expect("Session lifecycle mutex poisoned")
            .retire();
        // Seal admission permanently so retained handles cannot reopen it during cleanup.
        self.tool_runtime.close_admission();
        self.mcp.close_admission();
        self.subagents().close_admission();
    }

    pub(crate) fn retire(&self) {
        self.seal_runtime_admission();
        self.updates.close_view();
        self.cancel();
    }

    pub(crate) fn cancel(&self) {
        {
            let mut commands = self
                .command_lifetime
                .lock()
                .expect("command lifetime mutex poisoned");
            commands.cancel();
            *commands = CancellationToken::new();
        }
        let subagents = self
            .subagents
            .lock()
            .expect("Session subagent mutex poisoned");
        subagents.stop_all();
        self.cancel_requests();
    }

    pub(crate) async fn projection(
        &self,
    ) -> Result<Arc<mimir_memory::SessionProjectionSnapshot>, String> {
        self.flush_cancelled_requests().await?;
        let target = self
            .memory
            .active_leaf_target(&self.session_id)
            .await
            .map_err(|error| format!("failed to read active branch: {error}"))?;
        self.projection_at(target).await
    }

    pub(crate) async fn projection_at(
        &self,
        target: mimir_memory::SessionLeafTarget,
    ) -> Result<Arc<mimir_memory::SessionProjectionSnapshot>, String> {
        self.memory
            .project_session(&self.session_id, target)
            .await
            .map_err(|error| format!("failed to project session replay: {error}"))
    }

    pub(crate) async fn shutdown(&self) -> Result<(), String> {
        self.retire();
        loop {
            let idle = self.idle.notified();
            tokio::pin!(idle);
            idle.as_mut().enable();
            {
                let lifecycle = self
                    .lifecycle
                    .lock()
                    .expect("session lifecycle mutex poisoned");
                if lifecycle.active_request.is_none()
                    && lifecycle.active_commands == 0
                    && !lifecycle.user_cancellation.is_settling()
                {
                    break;
                }
            }
            idle.await;
        }
        self.retry_failed_terminal_settlement().await?;
        self.settle_claimed_steering(&Ok(PromptOutcome::new(StopReason::Cancelled)))
            .await?;
        self.flush_cancelled_requests().await?;
        let _host_operation = self.host_operation.lock().await;
        {
            let mut locked = self.host.lock().await;
            if let Some(host) = locked.as_mut() {
                let outcome = self.runtime.close_session(host).await;
                if !outcome.completed() {
                    return Err(outcome.incomplete_reason());
                }
                locked.take();
            }
        }
        self.finish_local_protection(None).await?;
        // Release the lease only after this process, its children and its tools have settled.
        self.lease
            .lock()
            .expect("session lease mutex poisoned")
            .take();
        // The controller owns failed interruption recovery; its claims were settled before resources closed.
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .user_cancellation = goals::UserCancellationState::Idle;
        Ok(())
    }
}

pub(crate) use requests::PromptLease;

fn interaction_required_response(record: &mimir_types::GoalRecord) -> PromptOutcome {
    PromptOutcome {
        stop_reason: StopReason::EndTurn,
        interaction: Some(record.clone()),
    }
}

fn run_failure_outcome(
    cancel_requested: bool,
    message: String,
    diagnostic: mimir_types::FailureDiagnostic,
) -> Result<PromptOutcome, PromptError> {
    // Classify by typed outcome: a requested Stop must not hide concurrent provider or persistence failures.
    if cancel_requested && diagnostic == mimir_types::FailureDiagnostic::Cancelled {
        Ok(PromptOutcome::new(StopReason::Cancelled))
    } else {
        Err(PromptError::RunFailed {
            message,
            diagnostic,
        })
    }
}

fn terminal_reason(reason: &mimir_types::StopReason) -> Result<StopReason, String> {
    match reason {
        mimir_types::StopReason::EndTurn | mimir_types::StopReason::StopSequence => {
            Ok(StopReason::EndTurn)
        }
        mimir_types::StopReason::MaxTokens => Ok(StopReason::MaxTokens),
        mimir_types::StopReason::ContentFilter => Ok(StopReason::ContentFilter),
        mimir_types::StopReason::Cancelled => Ok(StopReason::Cancelled),
        mimir_types::StopReason::Deadline => Ok(StopReason::Deadline),
        mimir_types::StopReason::ToolUse | mimir_types::StopReason::Error => Err(String::from(
            "Mimir ended in an impossible terminal tool/error state",
        )),
    }
}
