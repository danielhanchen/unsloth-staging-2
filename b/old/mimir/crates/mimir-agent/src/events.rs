// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_memory::SessionProjectionSnapshot;
use mimir_tools::ToolPresentation;
use mimir_types::{MimirError, StopReason, ThinkingKind, Usage};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{AgentOutput, ExecutionSnapshot, ExecutionSummary, FinishedTool, SessionMode};

#[allow(
    clippy::large_enum_variant,
    reason = "variant sizes depend on workspace feature unification; retain the inline authoritative tool completion event contract"
)]
#[derive(Debug, Clone, serde::Serialize)]
pub enum SessionEvent {
    Stream(StreamEvent),
    Tool(ToolEvent),
    Plan(PlanEvent),
    Turn(TurnEvent),
    Context(ContextEvent),
    Tree(TreeEvent),
    Usage(UsageEvent),
    Cache(mimir_types::CacheDecision),
    Lifecycle(LifecycleEvent),
    Run(RunEvent),
}

impl SessionEvent {
    #[must_use]
    pub fn category(&self) -> &'static str {
        match self {
            Self::Stream(_) => "stream",
            Self::Tool(_) => "tool",
            Self::Plan(_) => "plan",
            Self::Turn(_) => "turn",
            Self::Context(_) => "context",
            Self::Tree(_) => "tree",
            Self::Usage(_) => "usage",
            Self::Cache(_) => "cache",
            Self::Lifecycle(_) => "lifecycle",
            Self::Run(_) => "run",
        }
    }

    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Stream(event) => event.kind(),
            Self::Tool(event) => event.kind(),
            Self::Plan(event) => event.kind(),
            Self::Turn(event) => event.kind(),
            Self::Context(event) => event.kind(),
            Self::Tree(event) => event.kind(),
            Self::Usage(event) => event.kind(),
            Self::Cache(_) => "cache_decision",
            Self::Lifecycle(event) => event.kind(),
            Self::Run(event) => event.kind(),
        }
    }
}

#[expect(
    clippy::large_enum_variant,
    reason = "stream events carry rich tool-start metadata without boxing on every consumer path"
)]
#[derive(Debug, Clone, serde::Serialize)]
pub enum StreamEvent {
    ContentBlockStart {
        index: usize,
        block_type: String,
        id: Option<String>,
        name: Option<String>,
        presentation: Option<ToolPresentation>,
        provider_data: serde_json::Value,
    },
    TextDelta {
        index: usize,
        text: String,
    },
    ThinkingDelta {
        index: usize,
        thinking: String,
        kind: ThinkingKind,
    },
    InputJsonDelta {
        index: usize,
        partial_json: String,
    },
    ContentBlockStop {
        index: usize,
    },
}

impl StreamEvent {
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::ContentBlockStart { .. } => "content_block_start",
            Self::TextDelta { .. } => "text_delta",
            Self::ThinkingDelta { .. } => "thinking_delta",
            Self::InputJsonDelta { .. } => "input_json_delta",
            Self::ContentBlockStop { .. } => "content_block_stop",
        }
    }
}

#[expect(
    clippy::large_enum_variant,
    reason = "tool completion events intentionally carry their authoritative projection inline"
)]
#[derive(Debug, Clone, serde::Serialize)]
pub enum ToolEvent {
    /// A question waiter is installed and can accept this exact request identity.
    UserRequestReady {
        tool_call_id: String,
        request: mimir_tools::ask_user::UserRequest,
    },

    ApprovalRequested {
        id: String,
        name: String,
        questions: Vec<mimir_tools::ask_user::AskUserQuestion>,
    },
    ApprovalSettled {
        id: String,
    },
    Started {
        invocation_id: String,
        name: String,
        id: String,
        input: serde_json::Value,
        presentation: ToolPresentation,
        /// Workspace file this call writes, relative to the working directory; `None` without a single target.
        target_path: Option<String>,
    },
    Finished(FinishedTool),

    CompletionStatus {
        id: String,
        is_error: bool,
    },

    OutputDelta(mimir_tools::ShellOutputDelta),
    Progress {
        id: String,
        text: String,
    },
    Styled {
        id: String,
        style: mimir_types::ToolRowStyle,
    },
    ResultCompacted(ToolResultCompaction),
}

impl ToolEvent {
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::UserRequestReady { .. } => "user_request_ready",
            Self::ApprovalRequested { .. } => "tool_approval_requested",
            Self::ApprovalSettled { .. } => "tool_approval_settled",
            Self::Started { .. } => "tool_started",
            Self::Finished { .. } => "tool_finished",

            Self::CompletionStatus { .. } => "tool_completion_status",

            Self::OutputDelta(_) => "tool_output_delta",
            Self::Progress { .. } => "tool_progress",
            Self::Styled { .. } => "tool_styled",
            Self::ResultCompacted(_) => "tool_result_compacted",
        }
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub enum PlanEvent {
    /// The host decides whether this revises the plan under review or starts one.
    Proposed {
        id: String,
        session_id: String,
        markdown: String,
    },
}

impl PlanEvent {
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Proposed { .. } => "plan_proposed",
        }
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub enum TurnEvent {
    ModeSelected {
        mode: SessionMode,
        previous_mode: Option<SessionMode>,
    },

    InputAccepted {
        visible_text: String,
    },
    SteeringApplied {
        command_id: Option<String>,
        visible_text: String,
    },
    PluginNoticesDelivered {
        notices: Vec<mimir_types::PluginNotice>,
    },
    Started {
        turn: u32,
    },
    Completed {
        turn: u32,
        stop_reason: StopReason,
        usage: Usage,
    },
    ModelRequestStarted {
        model: String,
        reasoning_effort: Option<mimir_provider::registry::ReasoningEffort>,
        turn: u32,
        message_count: usize,
        token_estimate: u64,
        system_prompt_tokens: u64,
        tool_definitions_tokens: u64,
        conversation_history_tokens: u64,
        tool_results_tokens: u64,
        attachments_tokens: u64,
        request_local_guidance: Vec<String>,
        acceptance_pack_ids: Vec<String>,
        workspace_revision: u64,
        current_validation_count: usize,
        stale_validation_count: usize,
        stable_instructions_hash: String,
        tool_schema_hash: String,
        prompt_cache_key_hash: Option<String>,
        provider_session_id_hash: Option<String>,
    },
    ModelResponseStarted {
        turn: u32,
        model: String,
    },
}

impl TurnEvent {
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::ModeSelected { .. } => "mode_selected",

            Self::InputAccepted { .. } => "turn_input_accepted",
            Self::SteeringApplied { .. } => "steering_applied",
            Self::PluginNoticesDelivered { .. } => "plugin_notices_delivered",
            Self::Started { .. } => "turn_started",
            Self::Completed { .. } => "turn_completed",
            Self::ModelRequestStarted { .. } => "model_request_started",
            Self::ModelResponseStarted { .. } => "model_response_started",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum HistoryCheckpointPhase {
    Running,
    Applied,
    Skipped,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct HistoryCheckpointEvent {
    pub checkpoint_id: Option<String>,
    pub trigger: mimir_memory::SessionCompactionTrigger,
    pub phase: HistoryCheckpointPhase,
    pub reason: Option<String>,
    pub duration_ms: Option<u64>,
    pub execution: Option<crate::ExecutionSnapshot>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct HistoryCheckpointMeasurement {
    pub checkpoint_id: String,
    pub basis: mimir_memory::SessionCompactionMeasurementBasis,
    pub trigger: mimir_memory::SessionCompactionTrigger,
    pub cause: String,
    pub before_request_tokens: u64,
    pub after_request_tokens: u64,
    pub execution: crate::ExecutionSnapshot,
}

#[derive(Debug, Clone, serde::Serialize)]
pub enum ContextEvent {
    Snapshot(ContextSnapshot),
    Checkpoint(HistoryCheckpointEvent),

    CheckpointMeasurement(HistoryCheckpointMeasurement),
    Projection {
        projection: Arc<SessionProjectionSnapshot>,
        usage: crate::context_analyzer::PromptTokenUsage,
        context_window: u64,
    },
    TokenWarning {
        pct_used: f64,
        state: WarningState,
    },
}

impl ContextEvent {
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Snapshot(_) => "context_snapshot",
            Self::Checkpoint(_) => "history_checkpoint",

            Self::CheckpointMeasurement(_) => "history_checkpoint_measurement",
            Self::Projection { .. } => "context_projection",
            Self::TokenWarning { .. } => "token_warning",
        }
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub enum TreeEvent {
    NavigationFinished(TreeNavigationOutcome),
}

impl TreeEvent {
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::NavigationFinished(_) => "tree_navigation_finished",
        }
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub enum TreeNavigationOutcome {
    Succeeded {
        projection: Arc<SessionProjectionSnapshot>,
        editor_text: Option<String>,
    },
    Cancelled,
    Failed(String),
}

#[derive(Debug, Clone, serde::Serialize)]
pub enum LifecycleEvent {
    Loaded {
        session_id: String,
        message_count: usize,
    },
    Saved {
        session_id: String,
    },
}

impl LifecycleEvent {
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Loaded { .. } => "session_loaded",
            Self::Saved { .. } => "session_saved",
        }
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub enum UsageEvent {
    Cumulative { request: Usage, cumulative: Usage },
}

impl UsageEvent {
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Cumulative { .. } => "cumulative_usage",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct ModelAttemptReset {
    pub turn: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ModelRetryScheduled {
    pub attempt: u32,
    pub max_attempts: u32,
    pub delay: Duration,
    pub retry_after: Option<Duration>,
    pub reason: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub enum RunEvent {
    /// Emitted only after the entry is durable; consumers must not project past this entry.
    MessageCommitted {
        entry_id: String,
    },
    Status(String),
    ModelAttemptReset(ModelAttemptReset),
    ModelRetryScheduled(ModelRetryScheduled),
    ExecutionStarted(ExecutionSnapshot),
    ExecutionFinished(ExecutionSummary),
    Error {
        message: String,
        diagnostic: mimir_types::FailureDiagnostic,
    },
    Complete(Box<AgentOutput>),
}

impl RunEvent {
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Status(_) => "status",
            Self::MessageCommitted { .. } => "message_committed",
            Self::ModelAttemptReset(_) => "model_attempt_reset",
            Self::ModelRetryScheduled(_) => "model_retry_scheduled",
            Self::ExecutionStarted(_) => "execution_started",
            Self::ExecutionFinished(_) => "execution_finished",
            Self::Error { .. } => "error",
            Self::Complete(_) => "complete",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ToolResultCompaction {
    pub stage: ToolResultCompactionStage,
    pub kind: crate::OutputReductionKind,
    pub tool_call_id: Option<String>,
    pub tool_name: String,
    pub original_bytes: u64,
    pub compacted_bytes: u64,
    pub strategy: String,
    pub detail: String,
    pub profile_kind: String,
    pub artifact_path: Option<String>,
    pub artifact_strategy: Option<String>,
}

impl ToolResultCompaction {
    #[must_use]
    pub fn new(
        stage: ToolResultCompactionStage,
        tool_name: &str,
        original_bytes: usize,
        compacted_bytes: usize,
        strategy: &str,
        profile_kind: &str,
    ) -> Self {
        Self {
            stage,

            kind: crate::OutputReductionKind::GenericExcerpt,
            tool_call_id: None,
            tool_name: tool_name.to_string(),
            original_bytes: usize_to_u64(original_bytes),
            compacted_bytes: usize_to_u64(compacted_bytes),
            strategy: strategy.to_string(),
            detail: String::new(),

            profile_kind: profile_kind.to_string(),
            artifact_path: None,
            artifact_strategy: None,
        }
    }

    #[must_use]
    pub fn from_reduction(
        tool_call_id: &str,
        tool_name: &str,
        profile_kind: &str,
        reduction: &crate::OutputReduction,
        artifact: Option<&crate::RawOutputArtifact>,
    ) -> Self {
        Self {
            stage: ToolResultCompactionStage::OutputCap,
            kind: reduction.kind,
            tool_call_id: Some(tool_call_id.to_string()),
            tool_name: tool_name.to_string(),
            original_bytes: reduction.original_bytes,
            compacted_bytes: reduction.reduced_bytes,
            strategy: reduction.strategy.clone(),
            detail: reduction.detail.clone(),
            profile_kind: profile_kind.to_string(),
            artifact_path: artifact.map(|artifact| artifact.path.clone()),
            artifact_strategy: None,
        }
    }

    #[must_use]
    pub fn with_tool_call_id(mut self, tool_call_id: impl Into<String>) -> Self {
        self.tool_call_id = Some(tool_call_id.into());
        self
    }

    #[must_use]
    pub fn with_artifact(mut self, path: impl Into<String>, strategy: impl Into<String>) -> Self {
        self.artifact_path = Some(path.into());
        self.artifact_strategy = Some(strategy.into());
        self
    }

    #[must_use]
    pub fn saved_bytes(&self) -> usize {
        let saved = self.original_bytes.saturating_sub(self.compacted_bytes);
        usize::try_from(saved).unwrap_or(usize::MAX)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum ToolResultCompactionStage {
    OutputCap,
}

impl ToolResultCompactionStage {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OutputCap => "output_cap",
        }
    }
}

fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct ContextSnapshot {
    pub turn: u32,
    pub message_count: usize,
    pub usage: crate::context_analyzer::PromptTokenUsage,

    pub system_prompt_tokens: u64,
    pub tool_definitions_tokens: u64,
    pub conversation_history_tokens: u64,
    pub tool_results_tokens: u64,
    pub attachments_tokens: u64,
    pub context_window: u64,
    pub tool_result_chars: usize,
    pub tool_results_by_tool: Vec<ToolResultStats>,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct ToolResultStats {
    pub tool_name: String,
    pub count: usize,
    pub chars: usize,
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub enum WarningState {
    Normal,
    Warning,
    Critical,
}

#[derive(Clone, Default)]
pub(crate) struct RunCancellation {
    pub(crate) graceful: CancellationToken,
    /// Set before `graceful` when the session's owner releases the run.
    pub(crate) by_owner: CancellationToken,
}

/// Controls one agent run, independent of its event receiver; clones refer to that run only, not later runs.
#[derive(Clone)]
pub struct AgentStreamControl {
    control_tx: mpsc::Sender<AgentControl>,
    steering_tx: Option<mpsc::UnboundedSender<crate::RunInput>>,
    steering_boundary: Option<mimir_tools::BoundarySignal>,
    cancellation: RunCancellation,
}

impl AgentStreamControl {
    pub fn cancel(&self) {
        self.cancellation.graceful.cancel();
        let _ = self.control_tx.try_send(AgentControl::Cancel);
    }

    /// For release by the session's owner: the run records `ParentCancelled`.
    pub fn cancel_as_owner(&self) {
        self.cancellation.by_owner.cancel();
        self.cancel();
    }

    /// Queues guidance for the next model boundary; `false` if unsupported, finished or empty.
    #[must_use]
    pub fn steer(&self, message: crate::RunInput) -> bool {
        if message.visible_text().trim().is_empty() && message.images().is_empty() {
            return false;
        }
        let sent = self
            .steering_tx
            .as_ref()
            .is_some_and(|sender| sender.send(message).is_ok());
        if sent && let Some(boundary) = &self.steering_boundary {
            boundary.signal(mimir_tools::BoundaryUpdate::Steering);
        }
        sent
    }
}

pub struct AgentStream {
    rx: mpsc::UnboundedReceiver<SessionEvent>,
    control: AgentStreamControl,
    _observation: Option<crate::ObservationRegistration>,
}

impl AgentStream {
    pub(crate) fn new(
        rx: mpsc::UnboundedReceiver<SessionEvent>,
        control_tx: mpsc::Sender<AgentControl>,
        steering_tx: Option<mpsc::UnboundedSender<crate::RunInput>>,

        observation: Option<crate::ObservationRegistration>,
        steering_boundary: Option<mimir_tools::BoundarySignal>,
        cancellation: RunCancellation,
    ) -> Self {
        Self {
            rx,
            control: AgentStreamControl {
                control_tx,
                steering_tx,
                steering_boundary,
                cancellation,
            },
            _observation: observation,
        }
    }

    #[must_use]
    pub const fn control(&self) -> &AgentStreamControl {
        &self.control
    }

    pub async fn next(&mut self) -> Option<SessionEvent> {
        self.rx.recv().await
    }

    pub fn try_next(&mut self) -> Result<SessionEvent, tokio::sync::mpsc::error::TryRecvError> {
        self.rx.try_recv()
    }

    /// Returns an error if the stream emits an error event or ends before completion.
    pub async fn collect(mut self) -> mimir_types::Result<AgentOutput> {
        while let Some(event) = self.rx.recv().await {
            match event {
                SessionEvent::Run(RunEvent::Complete(output)) => return Ok(*output),
                SessionEvent::Run(RunEvent::Error { message: e, .. }) => {
                    return Err(MimirError::Other(anyhow::anyhow!(e)));
                }
                _ => {}
            }
        }
        Err(MimirError::Cancelled)
    }
}

#[derive(Debug)]
pub(crate) enum AgentControl {
    Cancel,
}
