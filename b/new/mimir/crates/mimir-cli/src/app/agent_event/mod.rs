// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod context;
mod lifecycle;
mod stream;

use mimir_agent::events::{LifecycleEvent, SessionEvent};

use super::App;
use crate::events::EventOutcome;
use crate::session::ActiveStreamKind;

impl App {
    #[cfg(test)]
    pub(super) fn handle_agent_event(&mut self, event: Option<SessionEvent>) {
        self.handle_agent_event_for_stream(Some(ActiveStreamKind::AgentTurn), event, None);
    }

    pub(super) fn handle_agent_event_for_stream(
        &mut self,
        stream_kind: Option<ActiveStreamKind>,
        event: Option<SessionEvent>,
        plan: Option<crate::plan::PlanDocument>,
    ) {
        let Some(event) = event else {
            self.handle_agent_stream_closed(stream_kind);
            return;
        };

        self.handle_event_outcome(stream_kind, EventOutcome::from_event(&event), plan);
    }

    // Keeping every variant in this flat match makes enum growth a compile error.
    #[expect(
        clippy::too_many_lines,
        reason = "the event outcome dispatcher preserves frontend effect ordering across all variants"
    )]
    fn handle_event_outcome(
        &mut self,
        stream_kind: Option<ActiveStreamKind>,
        outcome: EventOutcome<'_>,
        document: Option<crate::plan::PlanDocument>,
    ) {
        match outcome {
            EventOutcome::ContentBlockStart {
                index,
                block_type,
                id,
                name,
                presentation,
                provider_data,
            } => self.apply_content_block_start(
                index,
                block_type,
                id,
                name,
                presentation,
                provider_data,
            ),
            EventOutcome::TextDelta { index, text } => self.apply_text_delta(index, text),
            EventOutcome::ThinkingDelta {
                index,
                thinking,
                kind,
            } => self.apply_thinking_delta(index, thinking, kind),
            EventOutcome::InputJsonDelta {
                index,
                partial_json,
            } => self.apply_input_json_delta(index, partial_json),
            EventOutcome::ContentBlockStop { index } => self.apply_content_block_stop(index),
            EventOutcome::UserRequestReady {
                tool_call_id,
                request,
            } => {
                self.state
                    .transcript
                    .user_request_ready(tool_call_id, &request.id);
                self.state.request_redraw();
            }
            EventOutcome::ToolStarted(tool) => self.handle_tool_started(tool),
            EventOutcome::ToolApprovalRequested {
                id,
                name,
                questions,
            } => {
                self.state
                    .transcript
                    .start_tool_approval(id, name, questions);
                self.state.request_redraw();
            }
            EventOutcome::ToolApprovalSettled { id } => {
                self.state.transcript.settle_tool_approval(id);
                self.state.request_redraw();
            }
            EventOutcome::ToolFinished(tool) => self.handle_tool_finished(tool),

            EventOutcome::ToolCompletionStatus { id, is_error } => {
                self.state.update_tool_completion_status(id, is_error);
            }

            EventOutcome::ModelRequestStarted(_) => {
                self.state.view.unanswered_since = Some(std::time::Instant::now());
                self.state.transcript.begin_model_request();
            }
            EventOutcome::CacheDecision(_)
            | EventOutcome::TokenWarning
            | EventOutcome::MessageCommitted { .. }
            | EventOutcome::RunStatus(_)
            | EventOutcome::Lifecycle(
                LifecycleEvent::Loaded { .. } | LifecycleEvent::Saved { .. },
            ) => {}

            EventOutcome::ToolOutputDelta(delta) => self
                .state
                .append_tool_output(&delta.tool_call_id, &delta.bytes),
            EventOutcome::ToolProgress { id, text } => self.state.update_tool_progress(id, text),
            EventOutcome::ToolStyled { id, style } => self.state.style_tool(id, style),
            EventOutcome::ToolResultCompacted(compaction) => {
                self.state.apply_tool_result_compaction(compaction.clone());
            }
            EventOutcome::PlanProposed(plan) => {
                self.handle_plan_proposal(plan.session_id, document);
            }
            EventOutcome::ModeSelected { mode, .. } => {
                self.sync_input_mode_to_session_mode(mode);
            }

            EventOutcome::InputAccepted { visible_text } => {
                if let Some(original) = self.pending_turn_input_echo.take()
                    && original.content() != visible_text
                {
                    self.state
                        .replace_last_user_text(original.content(), visible_text);
                }
            }
            EventOutcome::SteeringApplied {
                command_id,
                visible_text,
            } => self.handle_steering_applied(command_id, visible_text),
            EventOutcome::PluginNoticesDelivered(notices) => {
                if self.state.transcript.commit_assistant() {
                    self.state.stats.record_assistant_turn();
                }
                self.state
                    .transcript
                    .push_plugin_notices(notices.iter().map(Into::into).collect());
            }
            EventOutcome::TurnCompleted { usage, .. } => self.handle_turn_completed(usage),
            EventOutcome::ContextSnapshot(snapshot) => self.handle_context_snapshot(snapshot),
            EventOutcome::HistoryCheckpoint(checkpoint) => {
                self.handle_history_checkpoint(checkpoint);
            }

            EventOutcome::HistoryCheckpointMeasurement(measurement) => {
                self.handle_history_checkpoint_measurement(measurement);
            }
            EventOutcome::ContextProjection {
                projection,
                usage,
                context_window,
            } => self.handle_context_projection(projection, usage, context_window),
            EventOutcome::TreeNavigationFinished(outcome) => {
                self.handle_tree_navigation_finished(outcome);
            }
            EventOutcome::CumulativeUsage(usage) => self.handle_cumulative_usage(usage),
            EventOutcome::ModelAttemptReset(_) => {
                self.state.transcript.reset_model_attempt();
                self.state.request_redraw();
            }

            EventOutcome::ModelRetryScheduled(retry) => {
                self.state.view.set_model_retry(
                    retry.attempt,
                    retry.max_attempts,
                    retry.delay,
                    crate::llm::advice::is_loading(&retry.reason),
                );
            }
            EventOutcome::ExecutionFinished(_) => self.handle_execution_finished(stream_kind),
            EventOutcome::ExecutionStarted(snapshot) => self.handle_execution_started(snapshot),
            EventOutcome::RunError(message) => {
                self.pending_turn_input_echo = None;
                self.handle_run_error(stream_kind, message);
            }
            EventOutcome::RunComplete(output) => {
                self.pending_turn_input_echo = None;
                self.handle_run_complete(stream_kind, output);
            }
            EventOutcome::ModelResponseStarted { .. } => {
                self.state.transcript.begin_model_attempt();
                self.state.view.clear_model_retry();
            }
            EventOutcome::TurnStarted { .. } => self.refresh_status_from_session(),
        }
    }
}
