// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_agent::{
    AgentOutput,
    events::{
        ContextEvent, ContextSnapshot, LifecycleEvent, PlanEvent, RunEvent, SessionEvent,
        StreamEvent, ToolEvent, TreeEvent, TreeNavigationOutcome, TurnEvent, UsageEvent,
        WarningState,
    },
};
use serde_json::{Map, Value, json};

const TEXT_PREVIEW_BYTES: usize = 4 * 1024;
const TOOL_INPUT_PREVIEW_BYTES: usize = 4 * 1024;
const TOOL_INPUT_FIELD_PREVIEW_BYTES: usize = 512;
const TOOL_DETAILS_PREVIEW_BYTES: usize = 4 * 1024;
const TOOL_DETAILS_ANCHOR_LIMIT: usize = 8;

pub(crate) fn event_payload(event: &SessionEvent) -> (&'static str, Value) {
    match event {
        SessionEvent::Stream(event) => stream_event_payload(event),
        SessionEvent::Tool(event) => tool_event_payload(event),
        SessionEvent::Plan(event) => plan_event_payload(event),
        SessionEvent::Turn(event) => turn_event_payload(event),
        SessionEvent::Context(event) => context_event_payload(event),
        SessionEvent::Tree(event) => tree_event_payload(event),
        SessionEvent::Usage(event) => usage_event_payload(event),
        SessionEvent::Cache(decision) => ("cache_decision", json!(decision)),
        SessionEvent::Lifecycle(event) => lifecycle_event_payload(event),
        SessionEvent::Run(event) => run_event_payload(event),
    }
}

fn stream_event_payload(event: &StreamEvent) -> (&'static str, Value) {
    match event {
        StreamEvent::ContentBlockStart {
            index,
            block_type,
            id,
            name,
            presentation,
            provider_data,
        } => (
            "content_block_start",
            content_block_start_payload(
                *index,
                block_type,
                id.as_deref(),
                name.as_deref(),
                presentation.as_ref(),
                provider_data,
            ),
        ),
        StreamEvent::TextDelta { index, text } => {
            ("text_delta", indexed_text_capture(*index, text))
        }
        StreamEvent::ThinkingDelta {
            index,
            thinking,
            kind,
        } => {
            let mut payload = indexed_text_capture(*index, thinking);
            if let Value::Object(fields) = &mut payload {
                fields.insert("kind".to_string(), json!(kind));
            }
            ("thinking_delta", payload)
        }
        StreamEvent::InputJsonDelta {
            index,
            partial_json,
        } => (
            "input_json_delta",
            indexed_text_capture(*index, partial_json),
        ),
        StreamEvent::ContentBlockStop { index } => {
            ("content_block_stop", json!({ "index": index }))
        }
    }
}

fn content_block_start_payload(
    index: usize,
    block_type: &str,
    id: Option<&str>,
    name: Option<&str>,
    presentation: Option<&mimir_tools::ToolPresentation>,
    provider_data: &Value,
) -> Value {
    let mut fields = Map::new();
    fields.insert("index".to_string(), Value::from(index));
    fields.insert(
        "block_type".to_string(),
        Value::String(block_type.to_string()),
    );
    if let Some(id) = id {
        fields.insert("id".to_string(), Value::String(id.to_string()));
    }
    if let Some(name) = name {
        fields.insert("name".to_string(), Value::String(name.to_string()));
    }
    if let Some(presentation) = presentation {
        fields.insert("presentation".to_string(), json!(presentation));
    }
    if !provider_data.is_null() {
        fields.insert("provider_data".to_string(), provider_data.clone());
    }
    Value::Object(fields)
}

fn tool_event_payload(event: &ToolEvent) -> (&'static str, Value) {
    match event {
        ToolEvent::UserRequestReady {
            tool_call_id,
            request,
        } => (
            "user_request_ready",
            json!({"tool_call_id": tool_call_id, "request_id": request.id}),
        ),
        ToolEvent::ApprovalRequested { id, name, .. } => {
            ("tool_approval_requested", json!({"id": id, "name": name}))
        }
        ToolEvent::ApprovalSettled { id } => ("tool_approval_settled", json!({"id": id})),
        ToolEvent::Started {
            name, id, input, ..
        } => (
            "tool_start",
            json!({
                "name": name,
                "id": id,
                "input": tool_input_capture(input),
                "otel_operation": "execute_tool",
            }),
        ),
        ToolEvent::Finished(tool) => (
            "tool_end",
            json!({
                "name": &tool.name,
                "id": &tool.id,
                "is_error": tool.is_error,
                "duration_ms": tool.duration.as_millis(),
                "result": text_capture(&tool.result),
                "details": tool_details_capture(&tool.details),
                "otel_operation": "execute_tool",
            }),
        ),

        ToolEvent::CompletionStatus { id, is_error } => (
            "tool_completion_status",
            json!({
                "id": id,
                "is_error": is_error,
                "otel_operation": "execute_tool",
            }),
        ),

        ToolEvent::OutputDelta(delta) => (
            "tool_output_delta",
            json!({
                "id": &delta.tool_call_id,
                "stream": format!("{:?}", delta.stream).to_ascii_lowercase(),
                "bytes": delta.bytes.len(),
                "otel_operation": "execute_tool",
            }),
        ),

        ToolEvent::Progress { id, text } => (
            "tool_progress",
            json!({
                "id": id,
                "text": text_capture(text),
                "otel_operation": "execute_tool",
            }),
        ),
        ToolEvent::Styled { id, style } => (
            "tool_styled",
            json!({
                "id": id,
                "quiet": style.quiet,
                "grouped": style.group.is_some(),
                "otel_operation": "execute_tool",
            }),
        ),
        ToolEvent::ResultCompacted(compaction) => (
            "tool_result_compacted",
            json!({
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
        ),
    }
}

fn plan_event_payload(event: &PlanEvent) -> (&'static str, Value) {
    match event {
        PlanEvent::Proposed {
            id,
            session_id,
            markdown,
        } => (
            "plan_proposed",
            json!({
                "id": id,
                "session_id": session_id,
                "markdown": markdown,
            }),
        ),
    }
}

fn turn_event_payload(event: &TurnEvent) -> (&'static str, Value) {
    match event {
        TurnEvent::ModeSelected {
            mode,
            previous_mode,
        } => (
            "mode_selected",
            json!({
                "mode": mode.as_str(),
                "previous_mode": previous_mode.map(mimir_agent::SessionMode::as_str),
            }),
        ),

        TurnEvent::InputAccepted { visible_text } => {
            ("turn_input_accepted", json!({ "text": visible_text }))
        }
        TurnEvent::SteeringApplied {
            command_id,
            visible_text,
        } => (
            "steering_applied",
            json!({"command_id": command_id, "text": visible_text}),
        ),
        TurnEvent::PluginNoticesDelivered { notices } => {
            ("plugin_notices_delivered", plugin_notices(notices))
        }
        TurnEvent::Started { turn } => ("turn_start", json!({ "turn": turn })),
        TurnEvent::Completed {
            turn,
            stop_reason,
            usage,
        } => (
            "turn_complete",
            json!({
                "turn": turn,
                "stop_reason": stop_reason,
                "usage": usage,
            }),
        ),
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
        } => (
            "model_request_start",
            json!({
                "model": model,
                "reasoning_effort": reasoning_effort,
                "turn": turn,
                "message_count": message_count,
                "token_estimate": token_estimate,
                "system_prompt_tokens": system_prompt_tokens,
                "tool_definitions_tokens": tool_definitions_tokens,
                "conversation_history_tokens": conversation_history_tokens,
                "tool_results_tokens": tool_results_tokens,
                "attachments_tokens": attachments_tokens,
                "request_local_guidance": request_local_guidance,

                "acceptance_pack_ids": acceptance_pack_ids,
                "workspace_revision": workspace_revision,
                "current_validation_count": current_validation_count,
                "cache": {
                    "stable_instructions_hash": stable_instructions_hash,
                    "tool_schema_hash": tool_schema_hash,
                    "prompt_cache_key_hash": prompt_cache_key_hash,
                    "provider_session_id_hash": provider_session_id_hash,
                },
                "stale_validation_count": stale_validation_count,
                "otel_operation": "chat",
            }),
        ),
        TurnEvent::ModelResponseStarted { turn, model } => (
            "model_response_start",
            json!({
                "turn": turn,
                "model": model,
                "otel_operation": "chat",
            }),
        ),
    }
}

/// Bodies stay out of traces.
fn plugin_notices(notices: &[mimir_types::PluginNotice]) -> Value {
    json!({
        "notices": notices
            .iter()
            .map(|notice| json!({"plugin": notice.plugin, "key": notice.key, "title": notice.title}))
            .collect::<Vec<_>>(),
    })
}

fn context_event_payload(event: &ContextEvent) -> (&'static str, Value) {
    match event {
        ContextEvent::Snapshot(snapshot) => ("context_snapshot", context_snapshot(snapshot)),
        ContextEvent::Checkpoint(checkpoint) => (
            "history_checkpoint",
            json!({
                "trigger": format!("{:?}", checkpoint.trigger),
                "phase": format!("{:?}", checkpoint.phase),
                "reason": checkpoint.reason,
                "duration_ms": checkpoint.duration_ms,
                "execution": checkpoint.execution,
            }),
        ),

        ContextEvent::CheckpointMeasurement(measurement) => (
            "history_checkpoint_measurement",
            json!({
                "trigger": format!("{:?}", measurement.trigger),
                "cause": measurement.cause,
                "before_request_tokens": measurement.before_request_tokens,
                "after_request_tokens": measurement.after_request_tokens,
                "execution": measurement.execution,
            }),
        ),

        ContextEvent::Projection {
            projection,
            usage,
            context_window,
        } => (
            "context_projection",
            json!({
                "session_id": projection.session_id,
                "generation": projection.generation,
                "active_leaf": format!("{:?}", projection.active_leaf),
                "projected_entry_count": projection.projected_entries.len(),
                "model_message_count": projection.model_messages.len(),
                "assistant_turns": projection.transcript_counts.assistant_turns,
                "tool_results": projection.transcript_counts.tool_results,
                "used_prompt_tokens": usage.used_prompt_tokens,
                "confirmed_prompt_tokens": usage.confirmed_prompt_tokens,
                "estimated_tail_tokens": usage.estimated_tail_tokens,
                "source": if usage.provider_confirmed { "provider_anchored" } else { "estimated" },
                "context_window": context_window,
            }),
        ),
        ContextEvent::TokenWarning { pct_used, state } => (
            "token_warning",
            json!({
                "pct_used": pct_used,
                "state": warning_state(*state),
            }),
        ),
    }
}

fn tree_event_payload(event: &TreeEvent) -> (&'static str, Value) {
    match event {
        TreeEvent::NavigationFinished(outcome) => (
            "tree_navigation_finished",
            match outcome {
                TreeNavigationOutcome::Succeeded {
                    projection,
                    editor_text,
                } => json!({
                    "status": "succeeded",
                    "session_id": projection.session_id,
                    "generation": projection.generation,
                    "active_leaf": format!("{:?}", projection.active_leaf),
                    "editor_text_restored": editor_text.is_some(),
                }),
                TreeNavigationOutcome::Cancelled => json!({
                    "status": "cancelled",
                }),
                TreeNavigationOutcome::Failed(message) => json!({
                    "status": "failed",
                    "message": message,
                }),
            },
        ),
    }
}

fn lifecycle_event_payload(event: &LifecycleEvent) -> (&'static str, Value) {
    match event {
        LifecycleEvent::Loaded {
            session_id,
            message_count,
        } => (
            "session_loaded",
            json!({
                "session_id": session_id,
                "message_count": message_count,
            }),
        ),
        LifecycleEvent::Saved { session_id } => {
            ("session_saved", json!({ "session_id": session_id }))
        }
    }
}

fn usage_event_payload(event: &UsageEvent) -> (&'static str, Value) {
    match event {
        UsageEvent::Cumulative {
            request,
            cumulative,
        } => (
            "usage_update",
            json!({
                "request": request,
                "cumulative": cumulative,
            }),
        ),
    }
}

fn run_event_payload(event: &RunEvent) -> (&'static str, Value) {
    match event {
        RunEvent::MessageCommitted { entry_id } => {
            ("message_committed", json!({ "entry_id": entry_id }))
        }
        RunEvent::Status(status) => ("status", text_capture(status)),

        RunEvent::ModelAttemptReset(reset) => (
            "model_attempt_reset",
            serde_json::json!({ "turn": reset.turn }),
        ),
        RunEvent::ModelRetryScheduled(retry) => (
            "model_retry_scheduled",
            serde_json::json!({
                "attempt": retry.attempt,
                "maxAttempts": retry.max_attempts,
                "delayMs": retry.delay.as_millis(),
                "retryAfterMs": retry.retry_after.map(|delay| delay.as_millis()),
                "reason": retry.reason,
            }),
        ),

        RunEvent::ExecutionStarted(snapshot) => ("execution_started", json!(snapshot)),
        RunEvent::ExecutionFinished(summary) => ("execution_finished", json!(summary)),
        RunEvent::Error {
            message,
            diagnostic,
        } => {
            let mut payload = text_capture(message);
            if let Value::Object(fields) = &mut payload {
                fields.insert("diagnostic".to_string(), json!(diagnostic));
            }
            ("error", payload)
        }
        RunEvent::Complete(output) => ("complete", agent_output(output)),
    }
}

fn context_snapshot(snapshot: &ContextSnapshot) -> Value {
    crate::events::context_snapshot_record(snapshot)
}

fn agent_output(output: &AgentOutput) -> Value {
    json!({
        "turns": output.turns,
        "stop_reason": output.stop_reason,
        "usage": output.usage,
        "tool_calls": output.tool_calls.len(),
        "execution": output.execution,
    })
}

fn text_capture(text: &str) -> Value {
    let preview = text_preview(text, TEXT_PREVIEW_BYTES);
    json!({
        "bytes": text.len(),
        "preview": preview,
        "truncated": preview.len() < text.len(),
    })
}

fn indexed_text_capture(index: usize, text: &str) -> Value {
    let mut payload = text_capture(text);
    if let Value::Object(fields) = &mut payload {
        fields.insert("index".to_string(), Value::from(index));
    }
    payload
}

fn tool_input_capture(input: &Value) -> Value {
    let redacted = redact_value(input);
    let rendered = serde_json::to_string(&redacted).unwrap_or_else(|_| "null".to_string());
    let preview = text_preview(&rendered, TOOL_INPUT_PREVIEW_BYTES);
    json!({
        "bytes": rendered.len(),
        "preview": preview,
        "truncated": preview.len() < rendered.len(),
        "fields": common_tool_input_fields(input),
    })
}

fn tool_details_capture(details: &Value) -> Value {
    let redacted = redact_value(details);
    let rendered = serde_json::to_string(&redacted).unwrap_or_else(|_| "null".to_string());
    let preview = text_preview(&rendered, TOOL_DETAILS_PREVIEW_BYTES);
    let mut capture = Map::new();
    capture.insert("bytes".to_string(), Value::from(rendered.len()));
    capture.insert("preview".to_string(), Value::String(preview.clone()));
    capture.insert(
        "truncated".to_string(),
        Value::Bool(preview.len() < rendered.len()),
    );

    if let Some(object) = redacted.as_object() {
        copy_detail_fields(object, &mut capture);
    }

    Value::Object(capture)
}

fn copy_detail_fields(details: &Map<String, Value>, capture: &mut Map<String, Value>) {
    const DETAIL_FIELDS: [&str; 22] = [
        "source",
        "tool",
        "format",
        "project",
        "total",
        "shown",
        "matches",
        "has_more",
        "zero_result",
        "anchor_count",
        "path_filter",
        "retry_policy",
        "profile_kind",
        "start_line",
        "end_line",
        "requestedYieldTimeMs",
        "effectiveYieldTimeMs",
        "waitOutcome",
        "requestedTimeoutSeconds",
        "grantedTimeoutSeconds",
        "deadlineLimited",
        "terminationReason",
    ];

    for field in DETAIL_FIELDS {
        if let Some(value) = details.get(field) {
            capture.insert(field.to_string(), value.clone());
        }
    }

    if let Some(arguments) = details.get("arguments") {
        capture.insert("arguments".to_string(), common_tool_input_fields(arguments));
    }

    if let Some(profile) = details.get("output_profile") {
        capture.insert(
            "output_profile".to_string(),
            output_profile_capture(profile),
        );
    }
}

fn output_profile_capture(profile: &Value) -> Value {
    let Some(object) = profile.as_object() else {
        return profile.clone();
    };

    let mut capture = Map::new();
    for field in [
        "kind",
        "profile",
        "shown",
        "subject",
        "total",
        "start_line",
        "end_line",
        "total_lines",
        "lines_returned",
        "requested_offset",
        "requested_limit",
    ] {
        if let Some(value) = object.get(field) {
            capture.insert(field.to_string(), value.clone());
        }
    }

    if let Some(anchors) = object.get("anchors").and_then(Value::as_array) {
        capture.insert("anchor_count".to_string(), Value::from(anchors.len()));
        capture.insert(
            "anchors".to_string(),
            Value::Array(
                anchors
                    .iter()
                    .take(TOOL_DETAILS_ANCHOR_LIMIT)
                    .map(anchor_capture)
                    .collect(),
            ),
        );
        capture.insert(
            "anchors_truncated".to_string(),
            Value::Bool(anchors.len() > TOOL_DETAILS_ANCHOR_LIMIT),
        );
    }

    Value::Object(capture)
}

fn anchor_capture(anchor: &Value) -> Value {
    let Some(object) = anchor.as_object() else {
        return anchor.clone();
    };

    let mut capture = Map::new();
    for field in ["label", "read_path", "start_line", "end_line"] {
        if let Some(value) = object.get(field) {
            capture.insert(field.to_string(), value.clone());
        }
    }
    Value::Object(capture)
}

fn common_tool_input_fields(input: &Value) -> Value {
    const COMMON_FIELDS: [&str; 12] = [
        "command",
        "file_path",
        "paths",
        "path",
        "path_filter",
        "query",
        "pattern",
        "name",
        "qualified_name",
        "function_name",
        "mode",
        "limit",
    ];

    let Some(object) = input.as_object() else {
        return Value::Object(Map::new());
    };

    let fields = COMMON_FIELDS
        .into_iter()
        .filter_map(|field| {
            object
                .get(field)
                .map(|value| (field.to_string(), redact_common_field(field, value)))
        })
        .collect();

    Value::Object(fields)
}

fn redact_common_field(field: &str, value: &Value) -> Value {
    if is_sensitive_key(field) {
        return Value::String("[redacted]".to_string());
    }

    match redact_value(value) {
        Value::String(text) => Value::String(text_preview(&text, TOOL_INPUT_FIELD_PREVIEW_BYTES)),
        redacted => redacted,
    }
}

pub(crate) fn redact_value(value: &Value) -> Value {
    match value {
        Value::Object(object) => Value::Object(
            object
                .iter()
                .map(|(key, value)| {
                    let value = if is_sensitive_key(key) {
                        Value::String("[redacted]".to_string())
                    } else {
                        redact_value(value)
                    };
                    (key.clone(), value)
                })
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(redact_value).collect()),
        Value::String(text) if looks_secret_like(text) => Value::String("[redacted]".to_string()),
        other => other.clone(),
    }
}
pub(crate) fn redact_text(text: &str) -> String {
    if let Ok(value) = serde_json::from_str::<Value>(text) {
        return serde_json::to_string(&redact_value(&value))
            .unwrap_or_else(|_| "[redacted]".to_string());
    }
    if looks_secret_like(text) {
        "[redacted]".to_string()
    } else {
        text.to_string()
    }
}

fn is_sensitive_key(key: &str) -> bool {
    let key = key.to_ascii_lowercase();
    key == "provider_data"
        || key == "provider_metadata"
        || key.contains("api_key")
        || key.contains("apikey")
        || key.contains("authorization")
        || key.contains("credential")
        || key.contains("password")
        || key.contains("secret")
        || key.contains("token")
}

fn looks_secret_like(text: &str) -> bool {
    let lowered = text.to_ascii_lowercase();
    lowered.starts_with("sk-")
        || lowered.contains("api_key=")
        || lowered.contains("apikey=")
        || lowered.contains("authorization:")
        || lowered.contains("bearer ")
        || lowered.contains("password=")
        || lowered.contains("token=")
}

fn text_preview(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let boundary = char_boundary_at_or_before(text, max_bytes);
    text[..boundary].to_string()
}

fn char_boundary_at_or_before(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn warning_state(state: WarningState) -> &'static str {
    match state {
        WarningState::Normal => "normal",
        WarningState::Warning => "warning",
        WarningState::Critical => "critical",
    }
}
