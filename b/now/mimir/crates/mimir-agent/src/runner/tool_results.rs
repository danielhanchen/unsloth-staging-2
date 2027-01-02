// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::time::Duration;

use crate::{
    Agent, ExecutionController, FinishedTool,
    events::{SessionEvent, ToolEvent},
};
use mimir_tools::ToolResult;
use mimir_types::{ContentBlock, Message, Result, ToolResultContent};

use super::{
    context::{write_canonical_tool_metadata, write_context_visibility_for_result},
    context_events::{
        emit_agent_event, emit_projected_context_snapshot, record_auxiliary_usage_event,
    },
    execution_state, history,
    tool_invocation::ToolExecutionResult,
    tool_output,
    tool_result_guards::annotate_tool_error_counts,
    tool_state::ToolExecutionState,
};

pub(super) async fn record_tool_results(
    agent: &Agent,
    _execution: &ExecutionController,
    state: &mut ToolExecutionState,
    event_tx: &crate::SessionEventEmitter,
    tool_calls: &mut Vec<FinishedTool>,
    results: Vec<ToolExecutionResult>,
) -> Result<()> {
    if let Some(error) = results
        .iter()
        .find_map(|result| result.persistence_error.as_ref())
    {
        return Err(mimir_types::MimirError::Config(error.clone()));
    }
    let mut completion_events = Vec::new();
    let mut model_content_error = None;

    let mut result_blocks = Vec::new();
    let transcript_group_id = transcript_group_id(agent);
    for mut execution in results {
        if let Some(usage) = take_subagent_usage(&mut execution.result) {
            record_auxiliary_usage_event(agent, event_tx, &usage).await;
        }
        annotate_tool_error_counts(
            state,
            &execution.tool_name,
            &execution.tool_input,
            &mut execution.result,
        );
        let (mut finished, reductions) = finalize_tool_output(
            &agent.runtime.tools,
            &execution,
            Some(&transcript_group_id),
            true,
        )
        .await;
        for event in reductions {
            emit_completed_tool_event(agent, event_tx, event).await;
        }
        let model_content =
            match prepare_tool_result_content(agent, &mut execution.result, &finished.model_result)
            {
                Ok(content) => content,
                Err(error) => {
                    model_content_error.get_or_insert(error);
                    ToolResultContent::Text(finished.model_result.clone())
                }
            };
        // Image preparation can replace public pixels; model-only images stay absent from the display projection.
        finished
            .display_content
            .clone_from(&execution.result.display_content);
        completion_events.push(SessionEvent::Tool(ToolEvent::Finished(finished.clone())));

        result_blocks.push(Message::ToolResult(mimir_types::ToolResultMessage {
            tool_call_id: finished.id.clone(),
            tool_name: finished.name.clone(),
            invocation_id: Some(finished.invocation_id.clone()),
            presentation: Some(finished.presentation.clone()),
            display_content: finished.display_content.clone(),
            content: model_content,
            is_error: finished.is_error,
            details: finished.details.clone(),
            outcome: Some(finished.outcome.clone()),
        }));
        tool_calls.push(finished);
    }

    {
        // Commit results before their events; the fence keeps other invocations from publishing in between.
        let _commit = event_tx.projection_commit().await;
        let target =
            history::append_messages_and_pending_file_contexts(agent, result_blocks).await?;
        for event in completion_events {
            emit_completed_tool_event(agent, event_tx, event).await;
        }
        if let (Some(session_id), Some(target)) = (&agent.conversation.session_id, target) {
            event_tx.committed_projection(session_id, target);
        }
    }

    emit_projected_context_snapshot(agent, event_tx, 0).await;
    model_content_error.map_or(Ok(()), Err)
}

/// Call once per invocation; publish the finished event only after persistence succeeds.
pub(super) async fn finalize_tool_output(
    runtime: &crate::ToolExecutionRuntime,
    execution: &ToolExecutionResult,
    transcript_group: Option<&str>,
    attributable: bool,
) -> (FinishedTool, Vec<SessionEvent>) {
    let result = &execution.result;
    let projection = tool_output::project_tool_output_with_runtime(
        runtime,
        &execution.tool_name,
        &execution.tool_input,
        result,
        execution.duration,
    )
    .await;
    let reductions = projection
        .reductions
        .iter()
        .map(|reduction| {
            SessionEvent::Tool(ToolEvent::ResultCompacted(
                crate::events::ToolResultCompaction::from_reduction(
                    &execution.tool_id,
                    &execution.tool_name,
                    result.output_profile.diagnostic_kind(),
                    reduction,
                    projection.raw_artifact.as_ref(),
                ),
            ))
        })
        .collect();
    let mut details = result.details();
    projection.write_to_details(&mut details);
    if let Some(workspace_state) = record_runtime_observation_with(
        &runtime.tool_runtime,
        &execution.tool_name,
        &execution.tool_input,
        result,
        execution.duration,
        attributable,
    ) {
        workspace_state.write_to_details(&mut details);
    }
    if let Some(group) = transcript_group {
        write_context_visibility_for_result(&mut details, &projection.model_text);
        write_canonical_tool_metadata(
            &mut details,
            duration_millis(execution.duration),
            group,
            execution.outcome == mimir_types::ToolOutcome::Cancelled,
        );
    }
    (
        FinishedTool {
            invocation_id: execution.invocation_id.clone(),
            display_content: result.display_content.clone(),
            name: execution.tool_name.clone(),
            id: execution.tool_id.clone(),
            input: execution.tool_input.clone(),
            result: projection.display.text,
            model_result: projection.model_text,
            is_error: result.is_error,
            outcome: execution.outcome.clone(),
            details,
            output_profile: result.output_profile.clone(),
            presentation: execution.presentation.clone(),
            duration: execution.duration,
        },
        reductions,
    )
}

async fn emit_completed_tool_event(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    event: SessionEvent,
) {
    emit_agent_event(agent, event_tx, event).await;
}

fn prepare_tool_result_content(
    agent: &Agent,
    result: &mut ToolResult,
    finalized_text: &str,
) -> Result<ToolResultContent> {
    let Some(blocks) = result.model_content() else {
        return Ok(ToolResultContent::Text(finalized_text.to_string()));
    };

    let mut display_content = result.display_content.clone();
    let mut model_blocks = vec![ContentBlock::Text {
        text: finalized_text.to_string(),
        provider_metadata: mimir_types::ProviderMetadata::default(),
    }];
    for block in blocks {
        match block {
            ContentBlock::Image { source } => {
                let prepared = crate::images::prepare_image(agent, source)?.source;
                // Model-only content must never become display content implicitly.
                for display in &mut display_content {
                    if let mimir_types::DisplayContent::Image { source: public } = display
                        && public == source
                    {
                        *public = prepared.clone();
                    }
                }
                model_blocks.push(ContentBlock::Image { source: prepared });
            }
            ContentBlock::Text { .. }
            | ContentBlock::DisplayText { .. }
            | ContentBlock::ModelContext { .. } => {}
            other => model_blocks.push(other.clone()),
        }
    }
    result.display_content = mimir_types::bounded_display_content(display_content);
    Ok(ToolResultContent::Blocks(model_blocks))
}

fn transcript_group_id(agent: &Agent) -> String {
    let messages_len = agent.conversation.messages.lock().len();
    format!("tool-round-{messages_len}")
}

fn duration_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

fn is_terminal_validation_attempt(tool_name: &str, result: &ToolResult) -> bool {
    tool_name == mimir_tools::tool_names::SHELL
        && result.shell_execution.as_ref().is_some_and(|execution| {
            execution.status != Some(mimir_tools::RetainedTerminalStatus::Running)
                && execution_state::is_validation_command(&execution.command)
        })
}

pub(super) fn record_runtime_observation_with(
    tool_runtime: &mimir_tools::ToolRuntimeState,
    tool_name: &str,
    tool_input: &serde_json::Value,
    result: &ToolResult,
    duration: Duration,
    attributable: bool,
) -> Option<mimir_tools::WorkspaceRuntimeState> {
    let mut workspace_changed = false;
    if !result.is_error
        && let mimir_tools::ToolOutputProfile::FileChange(profile) = &result.output_profile
    {
        // A rewrite with identical content changes nothing, so validations stay current.
        let changed = profile
            .files
            .iter()
            .filter(|file| {
                file.status != mimir_tools::FileChangeStatus::Updated
                    || file.additions != Some(0)
                    || file.deletions != Some(0)
                    || file.binary
                    || file.partial
                    || file.truncated
                    || file.unavailable
            })
            .map(|file| file.path.clone())
            .collect::<Vec<_>>();
        if !changed.is_empty() {
            tool_runtime.record_workspace_mutation(tool_name, changed);
            workspace_changed = true;
        }
    }

    let command = result
        .shell_execution
        .as_ref()
        .map(|execution| execution.command.as_str())
        .or_else(|| {
            tool_input
                .get("command")
                .and_then(serde_json::Value::as_str)
        });
    if is_terminal_validation_attempt(tool_name, result) {
        tool_runtime.record_validation(
            command.unwrap_or_default(),
            result.shell_execution.as_ref().is_some_and(|execution| {
                execution.status == Some(mimir_tools::RetainedTerminalStatus::Completed)
                    && execution.exit_code == Some(0)
                    && !result.is_error
            }),
        );
        workspace_changed = true;
    }

    if attributable {
        tool_runtime.record_runtime_observation(execution_state::observation_from_tool_result(
            tool_name,
            command,
            result.shell_execution.as_ref(),
            &result.output_profile,
            result.is_error,
            Some(result.retry_policy.as_str()),
            Some(duration_millis(duration)),
        ));
    }
    workspace_changed.then(|| tool_runtime.workspace_runtime_state())
}

fn take_subagent_usage(result: &mut ToolResult) -> Option<mimir_types::Usage> {
    let (value, metadata_empty) = {
        let metadata = result.metadata.as_mut()?.as_object_mut()?;
        let value = metadata.remove(mimir_types::SUBAGENT_USAGE_METADATA_KEY)?;
        (value, metadata.is_empty())
    };
    if metadata_empty {
        result.metadata = None;
    }
    serde_json::from_value(value).ok()
}
