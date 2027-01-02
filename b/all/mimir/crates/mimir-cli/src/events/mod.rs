// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_agent::{
    AgentOutput, FinishedTool, SessionMode,
    events::{
        ContextEvent, ContextSnapshot, HistoryCheckpointEvent, HistoryCheckpointMeasurement,
        LifecycleEvent, ModelAttemptReset, ModelRetryScheduled, PlanEvent, RunEvent, SessionEvent,
        StreamEvent, ToolEvent, ToolResultCompaction, TreeEvent, TreeNavigationOutcome, TurnEvent,
        UsageEvent,
    },
};
use mimir_tools::ToolPresentation;
use mimir_types::{StopReason, ThinkingKind, Usage};

#[derive(Debug, Clone, Copy)]
pub(crate) enum EventOutcome<'a> {
    UserRequestReady {
        tool_call_id: &'a str,
        request: &'a mimir_tools::ask_user::UserRequest,
    },
    ContentBlockStart {
        index: usize,
        block_type: &'a str,
        id: Option<&'a str>,
        name: Option<&'a str>,
        presentation: Option<&'a ToolPresentation>,
        provider_data: &'a serde_json::Value,
    },
    TextDelta {
        index: usize,
        text: &'a str,
    },
    ThinkingDelta {
        index: usize,
        thinking: &'a str,
        kind: ThinkingKind,
    },
    InputJsonDelta {
        index: usize,
        partial_json: &'a str,
    },
    ContentBlockStop {
        index: usize,
    },
    ToolStarted(ToolStarted<'a>),
    ToolApprovalRequested {
        id: &'a str,
        name: &'a str,
        questions: &'a [mimir_tools::ask_user::AskUserQuestion],
    },
    ToolApprovalSettled {
        id: &'a str,
    },
    ToolFinished(&'a FinishedTool),

    ToolCompletionStatus {
        id: &'a str,
        is_error: bool,
    },

    ToolOutputDelta(&'a mimir_tools::ShellOutputDelta),
    ToolProgress {
        id: &'a str,
        text: &'a str,
    },
    ToolStyled {
        id: &'a str,
        style: &'a mimir_types::ToolRowStyle,
    },
    ToolResultCompacted(&'a ToolResultCompaction),
    PlanProposed(ProposedPlan<'a>),
    ModeSelected {
        mode: SessionMode,
        previous_mode: Option<SessionMode>,
    },

    InputAccepted {
        visible_text: &'a str,
    },
    SteeringApplied {
        command_id: Option<&'a str>,
        visible_text: &'a str,
    },
    PluginNoticesDelivered(&'a [mimir_types::PluginNotice]),
    TurnStarted {
        turn: u32,
    },
    TurnCompleted {
        turn: u32,
        stop_reason: &'a StopReason,
        usage: &'a Usage,
    },
    ModelRequestStarted(ModelRequestStarted<'a>),
    ModelResponseStarted {
        turn: u32,
        model: &'a str,
    },
    ContextSnapshot(&'a ContextSnapshot),
    HistoryCheckpoint(&'a HistoryCheckpointEvent),

    HistoryCheckpointMeasurement(&'a HistoryCheckpointMeasurement),
    ContextProjection {
        projection: &'a mimir_memory::SessionProjectionSnapshot,
        usage: &'a mimir_agent::context_analyzer::PromptTokenUsage,
        context_window: u64,
    },
    TreeNavigationFinished(&'a TreeNavigationOutcome),
    TokenWarning,
    CumulativeUsage(CumulativeUsage),
    MessageCommitted {
        entry_id: &'a str,
    },
    RunStatus(&'a str),
    ModelAttemptReset(&'a ModelAttemptReset),

    ModelRetryScheduled(&'a ModelRetryScheduled),

    ExecutionStarted(&'a mimir_agent::ExecutionSnapshot),
    ExecutionFinished(&'a mimir_agent::ExecutionSummary),
    RunError(&'a str),
    RunComplete(&'a AgentOutput),
    Lifecycle(&'a LifecycleEvent),
    CacheDecision(&'a mimir_types::CacheDecision),
}

impl<'a> EventOutcome<'a> {
    #[must_use]
    pub(crate) fn from_event(event: &'a SessionEvent) -> Self {
        match event {
            SessionEvent::Stream(event) => Self::from_stream(event),
            SessionEvent::Tool(event) => Self::from_tool(event),
            SessionEvent::Plan(event) => Self::from_plan(event),
            SessionEvent::Turn(event) => Self::from_turn(event),
            SessionEvent::Context(event) => Self::from_context(event),
            SessionEvent::Tree(event) => Self::from_tree(event),
            SessionEvent::Usage(event) => Self::from_usage(event),
            SessionEvent::Lifecycle(event) => Self::Lifecycle(event),
            SessionEvent::Cache(event) => Self::CacheDecision(event),
            SessionEvent::Run(event) => Self::from_run(event),
        }
    }

    fn from_stream(event: &'a StreamEvent) -> Self {
        match event {
            StreamEvent::ContentBlockStart {
                index,
                block_type,
                id,
                name,
                presentation,
                provider_data,
            } => Self::ContentBlockStart {
                index: *index,
                block_type,
                id: id.as_deref(),
                name: name.as_deref(),
                presentation: presentation.as_ref(),
                provider_data,
            },
            StreamEvent::TextDelta { index, text } => Self::TextDelta {
                index: *index,
                text,
            },
            StreamEvent::ThinkingDelta {
                index,
                thinking,
                kind,
            } => Self::ThinkingDelta {
                index: *index,
                thinking,
                kind: *kind,
            },
            StreamEvent::InputJsonDelta {
                index,
                partial_json,
            } => Self::InputJsonDelta {
                index: *index,
                partial_json,
            },
            StreamEvent::ContentBlockStop { index } => Self::ContentBlockStop { index: *index },
        }
    }

    fn from_tool(event: &'a ToolEvent) -> Self {
        match event {
            ToolEvent::UserRequestReady {
                tool_call_id,
                request,
            } => Self::UserRequestReady {
                tool_call_id,
                request,
            },
            ToolEvent::ApprovalRequested {
                id,
                name,
                questions,
            } => Self::ToolApprovalRequested {
                id,
                name,
                questions,
            },
            ToolEvent::ApprovalSettled { id } => Self::ToolApprovalSettled { id },
            ToolEvent::Started {
                name,
                id,
                invocation_id,
                input,
                presentation,
                target_path: _,
            } => Self::ToolStarted(ToolStarted {
                name,
                id,
                invocation_id,
                input,
                presentation,
            }),
            ToolEvent::Finished(tool) => Self::ToolFinished(tool),

            ToolEvent::CompletionStatus { id, is_error } => Self::ToolCompletionStatus {
                id,
                is_error: *is_error,
            },

            ToolEvent::OutputDelta(delta) => Self::ToolOutputDelta(delta),
            ToolEvent::Progress { id, text } => Self::ToolProgress { id, text },
            ToolEvent::Styled { id, style } => Self::ToolStyled { id, style },
            ToolEvent::ResultCompacted(compaction) => Self::ToolResultCompacted(compaction),
        }
    }

    fn from_plan(event: &'a PlanEvent) -> Self {
        match event {
            PlanEvent::Proposed {
                session_id,
                markdown,
                ..
            } => Self::PlanProposed(ProposedPlan {
                session_id,
                markdown,
            }),
        }
    }

    fn from_turn(event: &'a TurnEvent) -> Self {
        match event {
            TurnEvent::ModeSelected {
                mode,
                previous_mode,
            } => Self::ModeSelected {
                mode: *mode,
                previous_mode: *previous_mode,
            },

            TurnEvent::InputAccepted { visible_text } => Self::InputAccepted { visible_text },
            TurnEvent::SteeringApplied {
                command_id,
                visible_text,
            } => Self::SteeringApplied {
                command_id: command_id.as_deref(),
                visible_text,
            },
            TurnEvent::PluginNoticesDelivered { notices } => Self::PluginNoticesDelivered(notices),
            TurnEvent::Started { turn } => Self::TurnStarted { turn: *turn },
            TurnEvent::Completed {
                turn,
                stop_reason,
                usage,
            } => Self::TurnCompleted {
                turn: *turn,
                stop_reason,
                usage,
            },
            TurnEvent::ModelRequestStarted {
                model,
                reasoning_effort,
                turn,
                message_count,
                token_estimate,
                system_prompt_tokens,
                tool_definitions_tokens,
                conversation_history_tokens,
                tool_results_tokens,
                attachments_tokens,
                request_local_guidance,
                acceptance_pack_ids,
                workspace_revision,
                current_validation_count,
                stale_validation_count,
                stable_instructions_hash,
                tool_schema_hash,
                prompt_cache_key_hash,
                provider_session_id_hash,
                ..
            } => Self::ModelRequestStarted(ModelRequestStarted {
                model,
                reasoning_effort: *reasoning_effort,
                turn: *turn,
                message_count: *message_count,
                token_estimate: *token_estimate,
                system_prompt_tokens: *system_prompt_tokens,
                tool_definitions_tokens: *tool_definitions_tokens,
                conversation_history_tokens: *conversation_history_tokens,
                tool_results_tokens: *tool_results_tokens,
                attachments_tokens: *attachments_tokens,
                request_local_guidance,
                acceptance_pack_ids,
                workspace_revision: *workspace_revision,
                current_validation_count: *current_validation_count,
                stale_validation_count: *stale_validation_count,
                stable_instructions_hash,
                tool_schema_hash,
                prompt_cache_key_hash: prompt_cache_key_hash.as_deref(),
                provider_session_id_hash: provider_session_id_hash.as_deref(),
            }),
            TurnEvent::ModelResponseStarted { turn, model } => {
                Self::ModelResponseStarted { turn: *turn, model }
            }
        }
    }

    fn from_context(event: &'a ContextEvent) -> Self {
        match event {
            ContextEvent::Snapshot(snapshot) => Self::ContextSnapshot(snapshot),
            ContextEvent::Checkpoint(checkpoint) => Self::HistoryCheckpoint(checkpoint),

            ContextEvent::CheckpointMeasurement(measurement) => {
                Self::HistoryCheckpointMeasurement(measurement)
            }
            ContextEvent::Projection {
                projection,
                usage,
                context_window,
            } => Self::ContextProjection {
                projection,
                usage,
                context_window: *context_window,
            },
            ContextEvent::TokenWarning { .. } => Self::TokenWarning,
        }
    }

    fn from_tree(event: &'a TreeEvent) -> Self {
        match event {
            TreeEvent::NavigationFinished(outcome) => Self::TreeNavigationFinished(outcome),
        }
    }

    fn from_usage(event: &UsageEvent) -> Self {
        match event {
            UsageEvent::Cumulative { cumulative, .. } => Self::CumulativeUsage(CumulativeUsage {
                input_tokens: cumulative.input_tokens,
                output_tokens: cumulative.output_tokens,
                reasoning_tokens: cumulative.reasoning_tokens,
                cache_read_tokens: cumulative.cache_read_tokens,
                cache_write_tokens: cumulative.cache_write_tokens,
                cache_prompt_tokens: cumulative.input_tokens,
            }),
        }
    }

    fn from_run(event: &'a RunEvent) -> Self {
        match event {
            RunEvent::MessageCommitted { entry_id } => Self::MessageCommitted { entry_id },
            RunEvent::Status(status) => Self::RunStatus(status),

            RunEvent::ModelAttemptReset(reset) => Self::ModelAttemptReset(reset),
            RunEvent::ModelRetryScheduled(retry) => Self::ModelRetryScheduled(retry),

            RunEvent::ExecutionStarted(snapshot) => Self::ExecutionStarted(snapshot),
            RunEvent::ExecutionFinished(summary) => Self::ExecutionFinished(summary),
            RunEvent::Error { message, .. } => Self::RunError(message),
            RunEvent::Complete(output) => Self::RunComplete(output),
        }
    }

    #[must_use]
    pub(crate) const fn turn(self) -> Option<u32> {
        match self {
            Self::TurnStarted { turn }
            | Self::TurnCompleted { turn, .. }
            | Self::ModelRequestStarted(ModelRequestStarted { turn, .. })
            | Self::ModelResponseStarted { turn, .. } => Some(turn),

            Self::ModelAttemptReset(reset) => Some(reset.turn),
            Self::ContextSnapshot(snapshot) => Some(snapshot.turn),
            Self::RunComplete(output) => Some(output.turns),
            Self::ContentBlockStart { .. }
            | Self::TextDelta { .. }
            | Self::ThinkingDelta { .. }
            | Self::InputJsonDelta { .. }
            | Self::ContentBlockStop { .. }
            | Self::ToolStarted(_)
            | Self::UserRequestReady { .. }
            | Self::ToolApprovalRequested { .. }
            | Self::ToolApprovalSettled { .. }
            | Self::ToolFinished(_)
            | Self::ToolCompletionStatus { .. }
            | Self::ToolOutputDelta(_)
            | Self::ToolProgress { .. }
            | Self::ToolStyled { .. }
            | Self::ToolResultCompacted(_)
            | Self::PlanProposed(_)
            | Self::ModeSelected { .. }
            | Self::InputAccepted { .. }
            | Self::SteeringApplied { .. }
            | Self::PluginNoticesDelivered(_)
            | Self::HistoryCheckpoint(_)
            | Self::HistoryCheckpointMeasurement(_)
            | Self::ContextProjection { .. }
            | Self::TreeNavigationFinished(_)
            | Self::TokenWarning
            | Self::CumulativeUsage(_)
            | Self::MessageCommitted { .. }
            | Self::RunStatus(_)
            | Self::ModelRetryScheduled(_)
            | Self::ExecutionStarted(_)
            | Self::ExecutionFinished(_)
            | Self::RunError(_)
            | Self::CacheDecision(_)
            | Self::Lifecycle(_) => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ToolStarted<'a> {
    pub(crate) name: &'a str,
    pub(crate) id: &'a str,
    pub(crate) invocation_id: &'a str,
    pub(crate) input: &'a serde_json::Value,
    pub(crate) presentation: &'a ToolPresentation,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ProposedPlan<'a> {
    pub(crate) session_id: &'a str,
    pub(crate) markdown: &'a str,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ModelRequestStarted<'a> {
    pub(crate) model: &'a str,
    pub(crate) reasoning_effort: Option<mimir_provider::registry::ReasoningEffort>,
    pub(crate) turn: u32,
    pub(crate) message_count: usize,
    pub(crate) token_estimate: u64,
    pub(crate) system_prompt_tokens: u64,
    pub(crate) tool_definitions_tokens: u64,
    pub(crate) conversation_history_tokens: u64,
    pub(crate) tool_results_tokens: u64,
    pub(crate) attachments_tokens: u64,
    pub(crate) request_local_guidance: &'a [String],
    pub(crate) acceptance_pack_ids: &'a [String],
    pub(crate) workspace_revision: u64,
    pub(crate) current_validation_count: usize,
    pub(crate) stale_validation_count: usize,
    pub(crate) stable_instructions_hash: &'a str,
    pub(crate) tool_schema_hash: &'a str,
    pub(crate) prompt_cache_key_hash: Option<&'a str>,
    pub(crate) provider_session_id_hash: Option<&'a str>,
}

#[derive(Debug, Clone, Copy)]
#[expect(
    clippy::struct_field_names,
    reason = "field names retain explicit units and domain identity in serialized data or contract assertions"
)]
pub(crate) struct CumulativeUsage {
    pub(crate) input_tokens: u64,
    pub(crate) output_tokens: u64,
    pub(crate) reasoning_tokens: u64,
    pub(crate) cache_read_tokens: u64,
    pub(crate) cache_write_tokens: u64,
    pub(crate) cache_prompt_tokens: u64,
}

impl CumulativeUsage {
    #[must_use]
    pub(crate) fn to_usage(self) -> Usage {
        Usage {
            input_tokens: self.input_tokens,
            output_tokens: self.output_tokens,
            reasoning_tokens: self.reasoning_tokens,
            cache_read_tokens: self.cache_read_tokens,
            cache_write_tokens: self.cache_write_tokens,
            total_tokens: self
                .input_tokens
                .saturating_add(self.output_tokens)
                .saturating_add(self.reasoning_tokens),
            provider_usage: serde_json::json!({
                "cache_read_tokens": self.cache_read_tokens,
                "cache_write_tokens": self.cache_write_tokens,
                "cache_prompt_tokens": self.cache_prompt_tokens,
            }),
        }
    }
}

#[derive(Debug)]
struct PinnedTerminalResult {
    streamed_text: String,
    output: Option<AgentOutput>,
    error: Option<String>,
}

#[derive(Debug, Default)]
pub(crate) struct EventRunState {
    text: String,

    model_attempt_text_start: usize,
    output: Option<AgentOutput>,

    latest_execution: Option<mimir_agent::ExecutionSummary>,
    aggregate_execution: Option<mimir_agent::ExecutionSummary>,
    total_turns: u32,
    usage: Option<Usage>,
    error: Option<String>,
    mode: Option<SessionMode>,
    tools: Vec<EventToolSummary>,
    stats: EventRunStats,

    pinned_primary: Option<PinnedTerminalResult>,
}

impl EventRunState {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn pin_primary_result(&mut self) {
        if self.pinned_primary.is_none() {
            self.pinned_primary = Some(PinnedTerminalResult {
                streamed_text: self.text.clone(),
                output: self.output.clone(),
                error: self.error.clone(),
            });
        }
    }

    pub(crate) fn refresh_primary_result(&mut self) {
        self.pinned_primary = Some(PinnedTerminalResult {
            streamed_text: self.text.clone(),
            output: self.output.clone(),
            error: self.error.clone(),
        });
    }

    #[must_use]
    pub(crate) const fn primary_result_is_pinned(&self) -> bool {
        self.pinned_primary.is_some()
    }

    pub(crate) fn record_outcome(&mut self, outcome: EventOutcome<'_>, initial_mode: SessionMode) {
        if self.mode.is_none() {
            self.mode = Some(initial_mode);
        }
        self.stats.record_outcome(outcome);
        match outcome {
            EventOutcome::TextDelta { text, .. } => self.text.push_str(text),

            EventOutcome::ModelResponseStarted { .. } => {
                self.model_attempt_text_start = self.text.len();
            }
            EventOutcome::ModelAttemptReset(_) => {
                self.text.truncate(self.model_attempt_text_start);
            }
            EventOutcome::ToolFinished(tool) => self.tools.push(EventToolSummary {
                name: tool.name.clone(),
                is_error: tool.is_error,
                duration_ms: tool.duration_ms(),
                result_bytes: tool.result_bytes(),
            }),
            EventOutcome::ToolCompletionStatus { .. }
            | EventOutcome::ContentBlockStart { .. }
            | EventOutcome::ThinkingDelta { .. }
            | EventOutcome::InputJsonDelta { .. }
            | EventOutcome::ContentBlockStop { .. }
            | EventOutcome::ToolStarted(_)
            | EventOutcome::UserRequestReady { .. }
            | EventOutcome::ToolApprovalRequested { .. }
            | EventOutcome::ToolApprovalSettled { .. }
            | EventOutcome::ToolOutputDelta(_)
            | EventOutcome::ToolProgress { .. }
            | EventOutcome::ToolStyled { .. }
            | EventOutcome::ToolResultCompacted(_)
            | EventOutcome::PlanProposed(_)
            | EventOutcome::InputAccepted { .. }
            | EventOutcome::SteeringApplied { .. }
            | EventOutcome::PluginNoticesDelivered(_)
            | EventOutcome::TurnStarted { .. }
            | EventOutcome::ModelRequestStarted(_)
            | EventOutcome::ContextSnapshot(_)
            | EventOutcome::HistoryCheckpoint(_)
            | EventOutcome::HistoryCheckpointMeasurement(_)
            | EventOutcome::ContextProjection { .. }
            | EventOutcome::TreeNavigationFinished(_)
            | EventOutcome::TokenWarning
            | EventOutcome::MessageCommitted { .. }
            | EventOutcome::RunStatus(_)
            | EventOutcome::ModelRetryScheduled(_)
            | EventOutcome::ExecutionStarted(_)
            | EventOutcome::Lifecycle(_)
            | EventOutcome::CacheDecision(_) => {}
            EventOutcome::ModeSelected { mode, .. } => {
                self.mode = Some(mode);
            }
            EventOutcome::TurnCompleted { usage, .. } => {
                self.usage.get_or_insert_with(|| usage.clone());
            }
            EventOutcome::CumulativeUsage(usage) => {
                self.usage = Some(usage.to_usage());
            }
            EventOutcome::ExecutionFinished(summary) => {
                self.latest_execution = Some(summary.clone());
            }

            EventOutcome::RunError(message) => self.error = Some(message.to_string()),
            EventOutcome::RunComplete(output) => {
                self.usage = Some(output.usage.clone());
                self.total_turns = self.total_turns.saturating_add(output.turns);
                merge_execution_summary(&mut self.aggregate_execution, &output.execution);
                self.output = Some(output.clone());
            }
        }
    }

    #[must_use]
    pub(crate) fn final_text(&self) -> String {
        self.pinned_primary.as_ref().map_or_else(
            || {
                self.output
                    .as_ref()
                    .map_or_else(|| self.text.clone(), |output| output.text().to_string())
            },
            |primary| {
                primary.output.as_ref().map_or_else(
                    || primary.streamed_text.clone(),
                    |output| output.text().to_string(),
                )
            },
        )
    }

    #[must_use]
    pub(crate) fn output(&self) -> Option<&AgentOutput> {
        self.pinned_primary
            .as_ref()
            .map_or_else(|| self.output.as_ref(), |primary| primary.output.as_ref())
    }
    #[must_use]
    pub(crate) fn execution(&self) -> Option<&mimir_agent::ExecutionSummary> {
        self.aggregate_execution
            .as_ref()
            .or(self.latest_execution.as_ref())
    }

    #[must_use]
    pub(crate) const fn total_turns(&self) -> u32 {
        self.total_turns
    }

    #[must_use]
    pub(crate) const fn usage(&self) -> Option<&Usage> {
        self.usage.as_ref()
    }

    #[must_use]
    pub(crate) fn error(&self) -> Option<&str> {
        self.pinned_primary
            .as_ref()
            .map_or_else(|| self.error.as_deref(), |primary| primary.error.as_deref())
    }

    #[must_use]
    pub(crate) const fn mode(&self) -> Option<SessionMode> {
        self.mode
    }

    #[must_use]
    pub(crate) fn tools(&self) -> &[EventToolSummary] {
        &self.tools
    }

    #[must_use]
    pub(crate) const fn stats(&self) -> &EventRunStats {
        &self.stats
    }

    #[must_use]
    pub(crate) fn is_complete(&self) -> bool {
        self.pinned_primary
            .as_ref()
            .map_or_else(|| self.output.is_some(), |primary| primary.output.is_some())
    }
}

fn merge_execution_summary(
    aggregate: &mut Option<mimir_agent::ExecutionSummary>,
    incoming: &mimir_agent::ExecutionSummary,
) {
    let Some(current) = aggregate else {
        *aggregate = Some(incoming.clone());
        return;
    };
    current.consumed_ms = if current.started_at == incoming.started_at {
        current.consumed_ms.max(incoming.consumed_ms)
    } else {
        current.consumed_ms.saturating_add(incoming.consumed_ms)
    };
    current.model_calls = current.model_calls.saturating_add(incoming.model_calls);
    current.tool_calls = current.tool_calls.saturating_add(incoming.tool_calls);
    current.terminal_cause = incoming.terminal_cause;
}

#[derive(Debug, Clone)]
pub(crate) struct EventToolSummary {
    pub(crate) name: String,
    pub(crate) is_error: bool,
    pub(crate) duration_ms: u64,
    pub(crate) result_bytes: usize,
}

#[derive(Debug, Default)]
pub(crate) struct EventRunStats {
    observed_turns: Option<u32>,
    max_token_estimate: u64,
    observed_tool_result_bytes: u64,
    original_tool_result_bytes: u64,
    compacted_tool_result_bytes: u64,
    compaction_count: u64,
    tool_error_count: u64,
    evidence_anchor_count: u64,
    largest_tool_result: Option<LargestToolResult>,
    final_output_length: usize,
}

impl EventRunStats {
    pub(crate) fn record_outcome(&mut self, outcome: EventOutcome<'_>) {
        match outcome {
            EventOutcome::ToolFinished(tool) => {
                let original_bytes = tool.result_bytes();
                let model_bytes = tool.model_result.len();
                self.observed_tool_result_bytes = self
                    .observed_tool_result_bytes
                    .saturating_add(usize_to_u64(original_bytes));
                self.original_tool_result_bytes = self
                    .original_tool_result_bytes
                    .saturating_add(usize_to_u64(original_bytes));
                self.compacted_tool_result_bytes = self
                    .compacted_tool_result_bytes
                    .saturating_add(usize_to_u64(model_bytes));
                self.record_largest_tool_result(&tool.name, original_bytes);
                if tool.is_error {
                    self.tool_error_count = self.tool_error_count.saturating_add(1);
                }
                self.evidence_anchor_count = self
                    .evidence_anchor_count
                    .saturating_add(evidence_anchor_count(&tool.details));
            }
            EventOutcome::ToolResultCompacted(_) => {
                self.compaction_count = self.compaction_count.saturating_add(1);
            }
            EventOutcome::ModelRequestStarted(request) => {
                self.max_token_estimate = self.max_token_estimate.max(request.token_estimate);
                self.record_turn(Some(request.turn));
            }
            EventOutcome::ContextSnapshot(snapshot) => {
                self.max_token_estimate = self
                    .max_token_estimate
                    .max(snapshot.usage.used_prompt_tokens);
                self.record_turn(Some(snapshot.turn));
            }
            EventOutcome::HistoryCheckpoint(_)
            | EventOutcome::HistoryCheckpointMeasurement(_)
            | EventOutcome::ContextProjection { .. }
            | EventOutcome::TreeNavigationFinished(_)
            | EventOutcome::CacheDecision(_) => {}
            EventOutcome::RunComplete(output) => {
                self.final_output_length = output.text().len();
                self.record_turn(Some(output.turns));
            }
            EventOutcome::ContentBlockStart { .. }
            | EventOutcome::TextDelta { .. }
            | EventOutcome::ThinkingDelta { .. }
            | EventOutcome::InputJsonDelta { .. }
            | EventOutcome::ContentBlockStop { .. }
            | EventOutcome::ToolStarted(_)
            | EventOutcome::UserRequestReady { .. }
            | EventOutcome::ToolApprovalRequested { .. }
            | EventOutcome::ToolApprovalSettled { .. }
            | EventOutcome::ToolCompletionStatus { .. }
            | EventOutcome::ToolOutputDelta(_)
            | EventOutcome::ToolProgress { .. }
            | EventOutcome::ToolStyled { .. }
            | EventOutcome::PlanProposed(_)
            | EventOutcome::ModeSelected { .. }
            | EventOutcome::InputAccepted { .. }
            | EventOutcome::SteeringApplied { .. }
            | EventOutcome::PluginNoticesDelivered(_)
            | EventOutcome::TurnStarted { .. }
            | EventOutcome::TurnCompleted { .. }
            | EventOutcome::ModelResponseStarted { .. }
            | EventOutcome::TokenWarning
            | EventOutcome::CumulativeUsage(_)
            | EventOutcome::MessageCommitted { .. }
            | EventOutcome::RunStatus(_)
            | EventOutcome::ModelAttemptReset(_)
            | EventOutcome::ModelRetryScheduled(_)
            | EventOutcome::ExecutionStarted(_)
            | EventOutcome::ExecutionFinished(_)
            | EventOutcome::RunError(_)
            | EventOutcome::Lifecycle(_) => {
                self.record_turn(outcome.turn());
            }
        }
    }

    #[must_use]
    pub(crate) fn finish(&self, final_text: &str) -> EventRunStatsSummary {
        EventRunStatsSummary {
            max_token_estimate: self.max_token_estimate,
            observed_tool_result_bytes: self.observed_tool_result_bytes,
            original_tool_result_bytes: self.original_tool_result_bytes,
            compacted_tool_result_bytes: self.compacted_tool_result_bytes,
            compaction_count: self.compaction_count,
            tool_error_count: self.tool_error_count,
            evidence_anchor_count: self.evidence_anchor_count,
            largest_tool_result: self.largest_tool_result.clone(),
            final_output_length: self.final_output_length.max(final_text.len()),
            observed_turns: self.observed_turns,
        }
    }

    fn record_turn(&mut self, turn: Option<u32>) {
        if let Some(turn) = turn {
            self.observed_turns = Some(self.observed_turns.map_or(turn, |last| last.max(turn)));
        }
    }

    fn record_largest_tool_result(&mut self, name: &str, bytes: usize) {
        let bytes = usize_to_u64(bytes);
        if self
            .largest_tool_result
            .as_ref()
            .is_some_and(|largest| largest.bytes >= bytes)
        {
            return;
        }

        self.largest_tool_result = Some(LargestToolResult {
            name: name.to_string(),
            bytes,
        });
    }
}

#[derive(Debug, Clone)]
pub(crate) struct LargestToolResult {
    pub(crate) name: String,
    pub(crate) bytes: u64,
}

#[derive(Debug)]
pub(crate) struct EventRunStatsSummary {
    pub(crate) observed_turns: Option<u32>,
    pub(crate) max_token_estimate: u64,
    pub(crate) observed_tool_result_bytes: u64,
    pub(crate) original_tool_result_bytes: u64,
    pub(crate) compacted_tool_result_bytes: u64,
    pub(crate) compaction_count: u64,
    pub(crate) tool_error_count: u64,
    pub(crate) evidence_anchor_count: u64,
    pub(crate) largest_tool_result: Option<LargestToolResult>,
    pub(crate) final_output_length: usize,
}

#[must_use]
pub(crate) fn context_snapshot_record(snapshot: &ContextSnapshot) -> serde_json::Value {
    serde_json::json!({
        "turn": snapshot.turn,
        "message_count": snapshot.message_count,
        "used_prompt_tokens": snapshot.usage.used_prompt_tokens,
        "confirmed_prompt_tokens": snapshot.usage.confirmed_prompt_tokens,
        "estimated_tail_tokens": snapshot.usage.estimated_tail_tokens,
        "source": if snapshot.usage.provider_confirmed { "provider_anchored" } else { "estimated" },
        "system_prompt_tokens": snapshot.system_prompt_tokens,
        "tool_definitions_tokens": snapshot.tool_definitions_tokens,
        "conversation_history_tokens": snapshot.conversation_history_tokens,
        "tool_results_tokens": snapshot.tool_results_tokens,
        "attachments_tokens": snapshot.attachments_tokens,
        "context_window": snapshot.context_window,
        "tool_result_chars": snapshot.tool_result_chars,
        "tool_results_by_tool": snapshot.tool_results_by_tool.iter().map(|stats| serde_json::json!({
            "tool_name": stats.tool_name,
            "count": stats.count,
            "chars": stats.chars,
        })).collect::<Vec<_>>(),
    })
}

#[must_use]
pub(crate) fn evidence_anchor_count(details: &serde_json::Value) -> u64 {
    details
        .get("anchor_count")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0)
}

fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}
