// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::sync::Arc;

use async_trait::async_trait;
use mimir_runtime::ServiceKey;

pub use crate::carrier::bindings::mimir::sessions::session_control::{
    AcceptedAnswer, Answer, ApprovalDetails, ChildAttemptRef, ChildControl, ChildEnd, ChildHeader,
    ChildInfo, ChildOutcome, CommandResult, Compaction, CompactionBasis, CompactionMeasurement,
    CompactionTrigger, Completion, Configuration, ConfigurationChange, ContextRevision,
    ContextSelection, ContextSnapshot, ControlSource, Delivery, DisplayEntry, DisplayItem,
    EntryAnchor, EntryHeader, EntryPage, EntrySelection, ExecutionPreparation,
    ExecutionPreparationPhase, FilePage, FollowUpKind, GoalAction, GoalAdmission, GoalCause,
    GoalChange, GoalControls, GoalCriterion, GoalEvent, GoalEventKind, GoalGuidance, GoalInfo,
    GoalPhase, GoalTerms, Input, JournalCut, JournalRef, McpRemote, McpServer, McpStdio,
    McpTransport, Mode, ModelChoice, Notice, PageEntry, PendingFollowUp, PendingUserRequest,
    PlanArtifact, PlanDecision, PlanLifecycle, PlanStatus, PluginSnapshot, ProjectFile,
    ProviderChoice, Question, QuestionOption, Quiescence, ReasoningControl, RequestInfo,
    RequestStatus, Retirement, SessionAgent, SessionError, SessionInfo, SessionPage,
    SkillDescription, SnapshotEmphasis, SnapshotSpan, SnapshotTone, SubagentCompletion,
    SubagentDescription, SummaryDefault, SummaryTarget, TerminalInfo, TerminalStatus,
    TerminationReason, TodoItem, TodoList, TodoStatus, UserRequest, ViewActivity, ViewActivityItem,
    ViewCheckpoint, ViewChild, ViewDetail, ViewEvent, ViewItem, ViewObservation, ViewStart,
    ViewState,
};
pub use crate::input_types::{
    FileSelection, Image, ReferenceKind, SkillSelection, SubagentSelection, TextRange,
};

pub const SESSION_CONTROL_SERVICE: ServiceKey<SessionControlService> =
    ServiceKey::new("mimir.session-control");

/// Drop starts cleanup; close awaits it.
#[async_trait]
pub trait PluginMcpAttachment: Send + Sync {
    async fn close(&self) -> Result<(), SessionError>;
}

/// Items keep coming until the session closes; a reader that falls behind receives a reset rather than a gap.
#[async_trait]
pub trait SessionView: Send {
    async fn next(&mut self) -> Option<ViewEvent>;
}

/// Only dropping the last owning attachment retires its runtime resources.
#[async_trait]
pub trait PluginSession: Send + Sync {
    async fn models(&self) -> Result<Vec<ProviderChoice>, SessionError>;
    async fn files(
        &self,
        query: String,
        max_results: u32,
        cancel: tokio_util::sync::CancellationToken,
    ) -> Result<FilePage, SessionError>;
    async fn refresh_models(&self) -> Result<Vec<ProviderChoice>, SessionError>;
    fn quiescence(&self) -> Result<Quiescence, SessionError>;
    /// Conditional retirement of an owning attachment; failed cleanup remains retry-owned.
    async fn close_if_quiescent(&self, epoch: u64) -> Result<Retirement, SessionError>;
    /// Lists host-resolved human commands, omitting those that need the native terminal UI.
    fn commands(&self) -> Result<Vec<crate::human_commands::Descriptor>, SessionError>;
    /// Pin execution to the controller: a pending callback must not block last-owner close.
    fn command(
        &self,
        name: String,
        tail: String,
        cancel: tokio_util::sync::CancellationToken,
    ) -> futures::future::BoxFuture<'static, Result<CommandResult, SessionError>>;
    async fn tools(
        self: Arc<Self>,
        call: crate::ToolCallContext,
    ) -> Result<crate::ToolInvocation, String>;

    /// The caller must join this through cancellation to observe cleanup errors; None means rolled back.
    async fn attach_mcp(
        self: Arc<Self>,
        servers: Vec<McpServer>,
        cancel: tokio_util::sync::CancellationToken,
    ) -> Result<Option<Arc<dyn PluginMcpAttachment>>, SessionError>;
    /// Awaits any retirement this release starts, including release of the session's cross-process execution lease.
    async fn release(self: Arc<Self>) -> Result<(), String>;
    /// Captures state, the saved root cut and the live cursor together.
    fn open_view(&self, detail: ViewDetail) -> Result<Box<dyn SessionView>, SessionError>;
    async fn state(&self) -> Result<ViewState, SessionError>;
    /// Only while its exact approval is pending.
    fn approval_details(
        &self,
        user_request_id: &str,
    ) -> Result<Option<ApprovalDetails>, SessionError>;
    async fn read_entries(&self, selection: EntrySelection) -> Result<EntryPage, SessionError>;
    async fn public_entry(
        &self,
        cut: JournalCut,
        id: String,
        output: tokio::sync::mpsc::Sender<String>,
        cancel: tokio_util::sync::CancellationToken,
    ) -> Result<(), SessionError>;
    async fn context_snapshot(
        &self,
        selection: ContextSelection,
    ) -> Result<ContextSnapshot, SessionError>;
    fn skills(&self) -> Result<Vec<SkillDescription>, SessionError>;
    fn subagents(&self) -> Result<Vec<SubagentDescription>, SessionError>;
    async fn submitted_request(
        &self,
        submission_key: String,
    ) -> Result<Option<String>, SessionError>;
    async fn prompt(
        &self,
        input: Input,
        delivery: Delivery,
        submission_key: Option<String>,
    ) -> Result<String, SessionError>;
    async fn steer_prompt(
        &self,
        input: Input,
        submission_key: Option<String>,
    ) -> Result<String, SessionError>;
    fn pending_follow_ups(&self) -> Result<Vec<PendingFollowUp>, SessionError>;
    fn steer(&self, text: String) -> Result<(), SessionError>;
    /// Queues `plugin`'s coalesced status notice for the model; the transcript attributes it to `plugin_name`.
    fn notify(&self, plugin: &str, plugin_name: &str, notice: Notice) -> Result<(), SessionError>;
    async fn configure(&self, change: ConfigurationChange) -> Result<Configuration, SessionError>;
    async fn decide_plan(
        &self,
        plan_id: String,
        fingerprint: String,
        status: PlanStatus,
        decision: PlanDecision,
    ) -> Result<Option<String>, SessionError>;
    async fn change_goal(
        &self,
        revision: String,
        change: GoalChange,
    ) -> Result<Option<String>, SessionError>;
    fn answer(&self, user_request_id: &str, answers: Vec<Answer>) -> Result<(), SessionError>;
    async fn withdraw(&self, id: &str) -> Result<bool, SessionError>;
    async fn cancel_request(&self, id: &str) -> Result<bool, SessionError>;
    fn cancel_all(&self);
    async fn children(&self) -> Result<Vec<ChildInfo>, SessionError>;
    /// A continuation never replaces an earlier attempt's outcome.
    fn child_outcome(
        &self,
        handle: &str,
        attempt: u32,
    ) -> Result<Option<ChildOutcome>, SessionError>;
    fn steer_child(
        &self,
        handle: &str,
        attempt: u32,
        text: String,
        source: ControlSource,
    ) -> Result<ChildControl, SessionError>;
    fn stop_child(
        &self,
        handle: &str,
        attempt: u32,
        source: ControlSource,
    ) -> Result<ChildControl, SessionError>;
    fn terminals(&self) -> Result<Vec<TerminalInfo>, SessionError>;
    fn terminal_tail(
        &self,
        launch_id: &str,
        max_bytes: u32,
    ) -> Result<Option<String>, SessionError>;
    async fn stop_terminal(&self, launch_id: &str) -> Result<bool, SessionError>;
}

/// Implementations reuse one live controller per session identity, including frontend-attached sessions.
#[async_trait]
pub trait SessionControl: Send + Sync {
    /// Seals admission, awaits cleanup; idle-only refuses if any is busy, cancels nothing; keeps calling frontend.
    async fn drain(&self, idle_only: bool) -> Result<Vec<String>, SessionError>;
    /// Implementations must not acquire an owning attachment.
    fn current(&self, id: &str) -> Result<Arc<dyn PluginSession>, SessionError>;
    /// Uses `cwd`'s effective settings; explicit trust overrides saved path/ancestor policy and is not persisted.
    async fn catalog(
        &self,
        cwd: String,
        project_trust: Option<bool>,
    ) -> Result<Vec<ProviderChoice>, SessionError>;
    async fn list(
        &self,
        cwd: Option<String>,
        cursor: Option<String>,
    ) -> Result<SessionPage, SessionError>;
    async fn create(
        &self,
        cwd: String,
        configuration: ConfigurationChange,
        project_trust: Option<bool>,
    ) -> Result<Arc<dyn PluginSession>, SessionError> {
        self.create_with_summary(cwd, configuration, project_trust, SummaryDefault::Inherit)
            .await
    }
    async fn create_with_summary(
        &self,
        cwd: String,
        configuration: ConfigurationChange,
        project_trust: Option<bool>,
        summary: SummaryDefault,
    ) -> Result<Arc<dyn PluginSession>, SessionError>;
    /// Reuse a live controller only with matching effective trust.
    async fn open(
        &self,
        id: String,
        project_trust: Option<bool>,
    ) -> Result<Arc<dyn PluginSession>, SessionError> {
        self.open_with_summary(id, project_trust, SummaryDefault::Inherit)
            .await
    }
    async fn open_with_summary(
        &self,
        id: String,
        project_trust: Option<bool>,
        summary: SummaryDefault,
    ) -> Result<Arc<dyn PluginSession>, SessionError>;
    async fn delete(&self, id: String) -> Result<(), SessionError>;
}

impl SessionError {
    #[must_use]
    pub fn message(&self) -> String {
        match self {
            Self::Closed => "session has closed".into(),
            Self::NotReady => "session is not ready yet".into(),
            Self::Cancelled => "session operation cancelled".into(),
            Self::NotFound(message)
            | Self::Busy(message)
            | Self::Invalid(message)
            | Self::Failed(message) => message.clone(),
        }
    }
}

#[derive(Clone)]
pub struct SessionControlService(pub Arc<dyn SessionControl>);

pub mod public_rows {
    use crate::carrier::bindings::mimir::{
        agent::agent_types as agent, presentation::types as presentation,
        sessions::session_control as api,
    };
    use crate::json_types as json;
    include!("../../mimir-plugin-sdk/src/public_rows.rs");
}
