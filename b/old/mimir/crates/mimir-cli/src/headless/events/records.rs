// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_agent::SessionMode;
use serde_json::{Value, json};

use crate::{
    events::{EventOutcome, EventToolSummary, LargestToolResult, evidence_anchor_count},
    llm::connection::Connection,
    session::SessionConfig,
};

use super::super::{mode_name, path_string};
use super::state::RunState;
use crate::plan::PlanDocument;

fn plan_json(plan: &PlanDocument) -> Value {
    json!({
        "name": plan.display_name(),
        "path": path_string(&plan.path),
        "markdown": crate::plan::strip_frontmatter(&plan.markdown).trim(),
        "sections": plan.proposal.tabs,
        "stages": plan.proposal.delivery_steps,
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "keeping the event-to-json schema in one exhaustive match is easier to audit"
)]
pub(in crate::headless) fn event_record(
    event: &mimir_agent::events::SessionEvent,
    state: &RunState,
) -> Value {
    match EventOutcome::from_event(event) {
        EventOutcome::UserRequestReady {
            tool_call_id,
            request,
        } => {
            json!({"event": "user_request_ready", "tool_call_id": tool_call_id, "request": request})
        }
        EventOutcome::ToolApprovalRequested {
            id,
            name,
            questions,
        } => {
            json!({"event": "tool_approval_requested", "id": id, "name": name, "questions": questions})
        }
        EventOutcome::ToolApprovalSettled { id } => {
            json!({"event": "tool_approval_settled", "id": id})
        }
        EventOutcome::ContentBlockStart {
            index,
            block_type,
            id,
            name,
            presentation,
            provider_data,
        } => json!({
            "event": "content_block_start",
            "index": index,
            "block_type": block_type,
            "id": id,
            "name": name,
            "presentation": presentation,
            "provider_data": provider_data,
        }),
        EventOutcome::TextDelta { index, text } => json!({
            "event": "text_delta",
            "index": index,
            "text": text,
        }),
        EventOutcome::ThinkingDelta {
            index,
            thinking,
            kind,
        } => json!({
            "event": "thinking_delta",
            "index": index,
            "kind": kind,
            "bytes": thinking.len(),
            "preview": preview(thinking),
        }),
        EventOutcome::InputJsonDelta {
            index,
            partial_json,
        } => json!({
            "event": "input_json_delta",
            "index": index,
            "bytes": partial_json.len(),
            "preview": preview(partial_json),
        }),
        EventOutcome::ContentBlockStop { index } => json!({
            "event": "content_block_stop",
            "index": index,
        }),
        EventOutcome::ToolStarted(tool) => json!({
            "event": "tool_start",
            "name": tool.name,
            "id": tool.id,
        }),
        EventOutcome::ToolFinished(tool) => json!({
            "event": "tool_end",
            "name": tool.name,
            "id": tool.id,
            "is_error": tool.is_error,
            "duration_ms": tool.duration_ms(),
            "result_bytes": tool.result_bytes(),
            "evidence_anchor_count": evidence_anchor_count(&tool.details),

            "shell": shell_metadata(&tool.details),
            "result_preview": preview(&tool.result),
        }),
        EventOutcome::ToolCompletionStatus { id, is_error } => json!({
            "event": "tool_completion_status",
            "id": id,
            "is_error": is_error,
        }),

        EventOutcome::ToolOutputDelta(delta) => json!({
            "event": "tool_output_delta",
            "id": &delta.tool_call_id,
            "stream": format!("{:?}", delta.stream).to_ascii_lowercase(),
            "bytes": delta.bytes.len(),
            "text": String::from_utf8_lossy(&delta.bytes),
        }),

        EventOutcome::ToolProgress { id, text } => json!({
            "event": "tool_progress",
            "id": id,
            "text": text,
        }),
        EventOutcome::ToolStyled { id, style } => json!({
            "event": "tool_styled",
            "id": id,
            "style": style,
        }),
        EventOutcome::ToolResultCompacted(compaction) => json!({
            "event": "tool_result_compacted",
            "stage": compaction.stage.as_str(),
            "tool_name": &compaction.tool_name,
            "original_bytes": compaction.original_bytes,
            "compacted_bytes": compaction.compacted_bytes,
            "saved_bytes": compaction.original_bytes.saturating_sub(compaction.compacted_bytes),
            "strategy": &compaction.strategy,
            "profile_kind": &compaction.profile_kind,
            "tool_call_id": &compaction.tool_call_id,
            "artifact_path": &compaction.artifact_path,
            "artifact_strategy": &compaction.artifact_strategy,
        }),
        EventOutcome::PlanProposed(_) => json!({
            "event": "plan_proposed",
            "plan": state.plan().map(plan_json),
        }),
        EventOutcome::ModeSelected {
            mode,
            previous_mode,
        } => json!({
            "event": "mode_selected",
            "mode": mode_name(mode),
            "previous_mode": previous_mode.map(SessionMode::as_str),
        }),

        EventOutcome::InputAccepted { visible_text } => json!({
            "event": "turn_input_accepted",
            "text": visible_text,
        }),
        EventOutcome::SteeringApplied {
            command_id,
            visible_text,
        } => json!({ "event": "steering_applied", "command_id": command_id, "text": visible_text }),
        EventOutcome::PluginNoticesDelivered(notices) => json!({
            "event": "plugin_notices",
            "count": notices.len(),
        }),
        EventOutcome::TurnStarted { turn } => json!({
            "event": "turn_start",
            "turn": turn,
        }),
        EventOutcome::TurnCompleted {
            turn,
            stop_reason,
            usage,
        } => json!({
            "event": "turn_complete",
            "turn": turn,
            "stop_reason": stop_reason,
            "usage": usage,
        }),
        EventOutcome::ModelRequestStarted(request) => json!({
            "event": "model_request_start",
            "model": request.model,
            "reasoning_effort": request.reasoning_effort,
            "turn": request.turn,
            "message_count": request.message_count,
            "token_estimate": request.token_estimate,
            "system_prompt_tokens": request.system_prompt_tokens,
            "tool_definitions_tokens": request.tool_definitions_tokens,
            "conversation_history_tokens": request.conversation_history_tokens,
            "tool_results_tokens": request.tool_results_tokens,
            "attachments_tokens": request.attachments_tokens,
            "request_local_guidance": request.request_local_guidance,

            "acceptance_pack_ids": request.acceptance_pack_ids,
            "workspace_revision": request.workspace_revision,
            "current_validation_count": request.current_validation_count,
            "stale_validation_count": request.stale_validation_count,
            "cache": {
                "stable_instructions_hash": request.stable_instructions_hash,
                "tool_schema_hash": request.tool_schema_hash,
                "prompt_cache_key_hash": request.prompt_cache_key_hash,
                "provider_session_id_hash": request.provider_session_id_hash,
            },
        }),
        EventOutcome::ModelResponseStarted { turn, model } => json!({
            "event": "model_response_start",
            "turn": turn,
            "model": model,
        }),
        EventOutcome::ContextSnapshot(snapshot) => {
            let mut record = crate::events::context_snapshot_record(snapshot);
            record["event"] = json!("context_snapshot");
            record
        }
        EventOutcome::HistoryCheckpoint(checkpoint) => json!({
            "event": "history_checkpoint",
            "trigger": format!("{:?}", checkpoint.trigger),
            "phase": format!("{:?}", checkpoint.phase),
            "reason": checkpoint.reason,

            "duration_ms": checkpoint.duration_ms,
            "execution": checkpoint.execution,
        }),

        EventOutcome::HistoryCheckpointMeasurement(measurement) => json!({
            "event": "history_checkpoint_measurement",
            "trigger": format!("{:?}", measurement.trigger),
            "cause": measurement.cause,
            "before_request_tokens": measurement.before_request_tokens,
            "after_request_tokens": measurement.after_request_tokens,
            "execution": measurement.execution,
        }),
        EventOutcome::ContextProjection {
            projection,
            usage,
            context_window,
        } => json!({
            "event": "context_projection",
            "session_id": &projection.session_id,
            "generation": projection.generation,
            "active_leaf": format!("{:?}", projection.active_leaf),
            "projected_entry_count": projection.projected_entries.len(),
            "model_message_count": projection.model_messages.len(),
            "used_prompt_tokens": usage.used_prompt_tokens,
            "confirmed_prompt_tokens": usage.confirmed_prompt_tokens,
            "estimated_tail_tokens": usage.estimated_tail_tokens,
            "source": if usage.provider_confirmed { "provider_anchored" } else { "estimated" },
            "context_window": context_window,
        }),
        EventOutcome::TreeNavigationFinished(outcome) => match outcome {
            mimir_agent::events::TreeNavigationOutcome::Succeeded {
                projection,
                editor_text,
            } => json!({
                "event": "tree_navigation_finished",
                "status": "succeeded",
                "session_id": &projection.session_id,
                "generation": projection.generation,
                "active_leaf": format!("{:?}", projection.active_leaf),
                "editor_text_restored": editor_text.is_some(),
            }),
            mimir_agent::events::TreeNavigationOutcome::Cancelled => json!({
                "event": "tree_navigation_finished",
                "status": "cancelled",
            }),
            mimir_agent::events::TreeNavigationOutcome::Failed(message) => json!({
                "event": "tree_navigation_finished",
                "status": "failed",
                "message": message,
            }),
        },
        EventOutcome::MessageCommitted { entry_id } => json!({
            "event": "message_committed",
            "entry_id": entry_id,
        }),
        EventOutcome::RunStatus(status) => json!({
            "event": "status",
            "status": status,
        }),
        EventOutcome::ModelAttemptReset(reset) => json!({
            "event": "model_attempt_reset",
            "turn": reset.turn,
        }),

        EventOutcome::ModelRetryScheduled(retry) => json!({
            "event": "model_retry_scheduled",
            "attempt": retry.attempt,
            "max_attempts": retry.max_attempts,
            "delay_ms": retry.delay.as_millis(),
            "retry_after_ms": retry.retry_after.map(|delay| delay.as_millis()),
        }),

        EventOutcome::ExecutionStarted(snapshot) => json!({
            "event": "execution_started",
            "execution": snapshot,
        }),
        EventOutcome::ExecutionFinished(summary) => json!({
            "event": "execution_finished",
            "execution": summary,
        }),
        EventOutcome::RunError(message) => json!({
            "event": "error",
            "message": message,
        }),
        EventOutcome::RunComplete(output) => json!({
            "event": "complete",
            "turns": output.turns,
            "stop_reason": &output.stop_reason,
            "usage": &output.usage,
            "tool_calls": output.tool_calls.len(),
            "execution": &output.execution,
        }),
        EventOutcome::TokenWarning
        | EventOutcome::CumulativeUsage(_)
        | EventOutcome::Lifecycle(_) => json!({
            "event": "diagnostic",
            "kind": format!("{event:?}"),
        }),
        EventOutcome::CacheDecision(decision) => json!({
            "event": "cache_decision",
            "cache": decision,
        }),
    }
}

pub(in crate::headless) fn summary_record(
    session: &SessionConfig,
    initial_mode: SessionMode,
    connection: &Connection,
    state: &RunState,
) -> Value {
    let mode = state.mode().unwrap_or(initial_mode);
    let final_text = state.final_text();
    let run_stats = state.stats_summary(&final_text);
    let output = state.output();

    let terminal_error = state.terminal_error();

    let execution = state
        .execution()
        .or_else(|| output.map(|output| &output.execution));
    let turns = (state.total_turns() > 0)
        .then_some(state.total_turns())
        .or(run_stats.observed_turns);
    let tool_call_count = output.map_or(state.tools().len(), |output| {
        output.tool_calls.len().max(state.tools().len())
    });
    json!({
        "schema": "mimir.run.v2",
        "event": "run_finished",
        "outcome": if state.is_cancelled() {
            "cancelled"
        } else if terminal_error.is_some() || !state.is_complete() {
            "error"
        } else {
            "completed"
        },
        "session_id": &session.id,
        "mode": mode_name(mode),
        "provider": connection.display_label(),
        "trace_path": path_string(session.trace_path()),
        "plan": state.plan().map(plan_json),
        "goal_completion": output.and_then(|output| output.goal_completion.as_ref()).map(|completion| json!({
            "checklist": completion.checklist,
            "limitations": completion.limitations,
            "completed_at": completion.completed_at,
        })),
        "output_text": final_text,
        "usage": state.usage(),
        "turns": turns,
        "stop_reason": state.stop_reason(),
        "execution": execution,
        "tool_calls": tool_call_count,
        "tools": state.tools().iter().map(tool_summary).collect::<Vec<_>>(),
        "max_token_estimate": run_stats.max_token_estimate,
        "observed_tool_result_bytes": run_stats.observed_tool_result_bytes,
        "original_tool_result_bytes": run_stats.original_tool_result_bytes,
        "compacted_tool_result_bytes": run_stats.compacted_tool_result_bytes,
        "compaction_count": run_stats.compaction_count,
        "tool_error_count": run_stats.tool_error_count,
        "evidence_anchor_count": run_stats.evidence_anchor_count,
        "largest_tool_result": run_stats.largest_tool_result.as_ref().map(largest_tool_result),
        "final_output_length": run_stats.final_output_length,
        "error": terminal_error,
    })
}

fn tool_summary(tool: &EventToolSummary) -> Value {
    json!({
        "name": &tool.name,
        "is_error": tool.is_error,
        "duration_ms": tool.duration_ms,
        "result_bytes": tool.result_bytes,
    })
}

fn shell_metadata(details: &Value) -> Value {
    let Some(details) = details.as_object() else {
        return Value::Null;
    };
    let fields = [
        "cwd",
        "newCwd",
        "envChangedKeys",
        "envRemoved",
        "exitCode",
        "timedOut",
        "duration_ms",
        "requestedYieldTimeMs",
        "effectiveYieldTimeMs",
        "waitOutcome",
        "requestedTimeoutSeconds",
        "grantedTimeoutSeconds",
        "deadlineLimited",
        "terminationReason",
        "sessionId",
        "status",
        "hasUnreadOutput",
    ]
    .into_iter()
    .filter_map(|field| {
        details
            .get(field)
            .map(|value| (field.to_string(), value.clone()))
    })
    .collect::<serde_json::Map<_, _>>();
    if fields.is_empty() {
        Value::Null
    } else {
        Value::Object(fields)
    }
}

fn largest_tool_result(largest: &LargestToolResult) -> Value {
    json!({
        "name": &largest.name,
        "bytes": largest.bytes,
    })
}

fn preview(text: &str) -> String {
    const MAX_PREVIEW_BYTES: usize = 512;
    if text.len() <= MAX_PREVIEW_BYTES {
        return text.to_string();
    }

    let mut end = MAX_PREVIEW_BYTES;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}
