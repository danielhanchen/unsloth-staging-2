// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt::Write as _;

use mimir_provider::{CompletionRequest, CompletionResponse};
use mimir_types::{Message, Result, StopReason, ToolResultContent, Usage};

use super::history;
use crate::{
    Agent,
    context_analyzer::ContextAnalysis,
    events::{
        ContextEvent, ContextSnapshot, RunEvent, SessionEvent, ToolResultStats, TurnEvent,
        UsageEvent,
    },
};

pub(super) async fn emit_turn_start(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    turn: u32,
) {
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Turn(TurnEvent::Started { turn }),
    )
    .await;
}

#[expect(
    clippy::too_many_arguments,
    reason = "the orchestration boundary names each service, policy input, and lifecycle authority explicitly"
)]
pub(super) async fn emit_model_request_start(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    turn: u32,
    message_count: usize,
    analysis: &ContextAnalysis,
    request_local_guidance: Vec<String>,
    acceptance_pack_ids: Vec<String>,
    request: &CompletionRequest,
) {
    let workspace = agent.runtime.tools.tool_runtime.workspace_runtime_state();
    let current_validation_count = workspace
        .validations
        .iter()
        .filter(|validation| validation.revision == workspace.revision)
        .count();
    let stale_validation_count = workspace
        .validations
        .len()
        .saturating_sub(current_validation_count);

    let event = SessionEvent::Turn(TurnEvent::ModelRequestStarted {
        model: request.model.clone(),
        reasoning_effort: request.options.reasoning_effort,
        turn,
        message_count,
        token_estimate: analysis.total_tokens,
        system_prompt_tokens: analysis.system_prompt_tokens,
        tool_definitions_tokens: analysis.tool_definitions_tokens,
        conversation_history_tokens: analysis.conversation_history_tokens,
        tool_results_tokens: analysis.tool_results_tokens,
        attachments_tokens: analysis.attachments_tokens,
        request_local_guidance,
        acceptance_pack_ids,
        workspace_revision: workspace.revision,
        current_validation_count,
        stale_validation_count,
        stable_instructions_hash: diagnostic_hash(
            request.instructions.stable.as_deref().unwrap_or_default(),
        ),
        tool_schema_hash: diagnostic_hash(
            &serde_json::to_string(&request.tools).unwrap_or_default(),
        ),
        prompt_cache_key_hash: request
            .options
            .cache_affinity
            .prompt_cache_key
            .as_deref()
            .map(diagnostic_hash),
        provider_session_id_hash: request
            .options
            .cache_affinity
            .provider_session_id
            .as_deref()
            .map(diagnostic_hash),
    });
    emit_agent_event(agent, event_tx, event).await;
}

fn diagnostic_hash(value: &str) -> String {
    let digest = Sha256::digest(value.as_bytes());
    let mut output = String::with_capacity(16);
    for byte in &digest[..8] {
        let _ = write!(output, "{byte:02x}");
    }
    output
}

pub(super) async fn emit_context_snapshot(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    turn: u32,
    messages: &[Message],
    analysis: &ContextAnalysis,
    prompt: crate::context_analyzer::PromptTokenUsage,
    model: &str,
) {
    let (tool_result_chars, tool_results_by_tool) = tool_result_stats(messages);
    let event = SessionEvent::Context(ContextEvent::Snapshot(ContextSnapshot {
        turn,
        message_count: messages.len(),
        usage: prompt,
        system_prompt_tokens: analysis.system_prompt_tokens,
        tool_definitions_tokens: analysis.tool_definitions_tokens,
        conversation_history_tokens: analysis.conversation_history_tokens,
        tool_results_tokens: analysis.tool_results_tokens,
        attachments_tokens: analysis.attachments_tokens,
        context_window: agent.model_context_window(model),
        tool_result_chars,
        tool_results_by_tool,
    }));
    emit_agent_event(agent, event_tx, event).await;
}

pub(super) async fn emit_projected_context_snapshot(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    turn: u32,
) {
    let messages = agent.messages();
    let model = agent.model.model.as_deref().unwrap_or_default();
    let context_window = agent.window();
    let analysis = crate::context_analyzer::analyze_context(None, None, &messages, context_window);
    let prompt =
        crate::context_analyzer::reconcile_projected_prompt_tokens(&messages, context_window);
    emit_context_snapshot(agent, event_tx, turn, &messages, &analysis, prompt, model).await;
}

pub(super) fn request_context_analysis(
    request: &CompletionRequest,
    context_window: crate::context_analyzer::ContextWindow,
) -> ContextAnalysis {
    let tool_defs = serde_json::to_string(&request.tools).ok();
    let mut messages = request.messages.clone();
    if let Some(context) = request.request_local_instructions() {
        messages.push(Message::system(context));
    }
    crate::context_analyzer::analyze_context(
        request.instructions.stable.as_deref(),
        tool_defs.as_deref(),
        &messages,
        context_window,
    )
}

fn tool_result_stats(messages: &[Message]) -> (usize, Vec<ToolResultStats>) {
    let mut total = 0usize;
    let mut by_tool = BTreeMap::<String, ToolResultStats>::new();

    for message in messages {
        let Message::ToolResult(result) = message else {
            continue;
        };
        let chars = tool_result_chars(&result.content);
        total = total.saturating_add(chars);
        let stats = by_tool
            .entry(result.tool_name.clone())
            .or_insert_with(|| ToolResultStats {
                tool_name: result.tool_name.clone(),
                count: 0,
                chars: 0,
            });
        stats.count = stats.count.saturating_add(1);
        stats.chars = stats.chars.saturating_add(chars);
    }

    (total, by_tool.into_values().collect())
}

fn tool_result_chars(content: &ToolResultContent) -> usize {
    match content {
        ToolResultContent::Text(text) => text.len(),
        ToolResultContent::Blocks(blocks) => blocks
            .iter()
            .map(|block| match block {
                mimir_types::ContentBlock::Text { text, .. }
                | mimir_types::ContentBlock::DisplayText { text }
                | mimir_types::ContentBlock::ModelContext { text } => text.len(),
                mimir_types::ContentBlock::Image { .. }
                | mimir_types::ContentBlock::ToolCall { .. }
                | mimir_types::ContentBlock::Thinking { .. }
                | mimir_types::ContentBlock::RedactedThinking { .. } => 0,
            })
            .sum(),
    }
}

async fn emit_usage_update(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    turn_usage: &Usage,
) {
    let event = SessionEvent::Usage(UsageEvent::Cumulative {
        request: turn_usage.clone(),
        cumulative: agent.usage(),
    });

    emit_agent_event(agent, event_tx, event).await;
}

pub(super) async fn emit_turn_complete(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    turn: u32,
    stop_reason: &StopReason,
    usage: &Usage,
) -> Result<()> {
    let event = SessionEvent::Turn(TurnEvent::Completed {
        turn,
        stop_reason: stop_reason.clone(),
        usage: usage.clone(),
    });
    emit_required_agent_event(agent, event_tx, event).await
}

pub(super) async fn emit_status(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    status: &str,
) {
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Run(RunEvent::Status(status.to_string())),
    )
    .await;
}

pub(super) async fn emit_agent_event(
    _agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    event: SessionEvent,
) {
    event_tx.emit(event);
}

pub(crate) async fn record_auxiliary_usage_event(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    usage: &Usage,
) {
    agent.record_auxiliary_usage(usage);
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Usage(UsageEvent::Cumulative {
            request: usage.clone(),
            cumulative: agent.usage(),
        }),
    )
    .await;
}

pub(super) async fn emit_required_agent_event(
    _agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    event: SessionEvent,
) -> Result<()> {
    event_tx.emit(event);
    Ok(())
}

pub(super) async fn record_model_response(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    response: &CompletionResponse,
) -> Result<Usage> {
    let turn_usage = response.usage.clone();
    let mut message = response.message.clone();
    crate::conversation::normalize_cancelled_tool_call_artifacts(std::slice::from_mut(
        &mut message,
    ));
    let append_result = history::append_messages_with_outcome(agent, vec![message], event_tx).await;
    let appended_messages = match &append_result {
        Ok(appended_messages) => *appended_messages,
        Err(error) => error.appended_messages,
    };
    if appended_messages > 0 {
        agent
            .conversation
            .cumulative_usage
            .lock()
            .merge(&turn_usage);
    }
    append_result.map_err(|error| error.source)?;

    let cumulative = agent.conversation.cumulative_usage.lock().clone();
    emit_usage_update(agent, event_tx, &turn_usage).await;
    Ok(cumulative)
}

/// A tool-use response is committed before tool admission, which never rewrites this entry.
pub(super) async fn record_completed_model_turn(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    turn: u32,
    response: &CompletionResponse,
) -> Result<Usage> {
    let cumulative = record_model_response(agent, event_tx, response).await?;

    emit_projected_context_snapshot(agent, event_tx, turn).await;
    emit_turn_complete(
        agent,
        event_tx,
        turn,
        &response.stop_reason,
        &response.usage,
    )
    .await?;
    Ok(cumulative)
}

pub(super) async fn record_cancelled_model_turn(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    turn: u32,
    response: &CompletionResponse,
) -> Result<Usage> {
    let cumulative = record_model_response(agent, event_tx, response).await?;
    emit_turn_complete(
        agent,
        event_tx,
        turn,
        &response.stop_reason,
        &response.usage,
    )
    .await?;
    Ok(cumulative)
}

pub(super) async fn record_model_turn(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    turn: u32,
    response: &CompletionResponse,
) -> Result<Usage> {
    if response.stop_reason == StopReason::Cancelled {
        return record_cancelled_model_turn(agent, event_tx, turn, response).await;
    }

    record_completed_model_turn(agent, event_tx, turn, response).await
}

pub(super) fn current_message_count(agent: &Agent) -> usize {
    agent.conversation.messages.lock().len()
}
