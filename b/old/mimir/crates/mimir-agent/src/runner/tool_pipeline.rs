// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::time::Duration;

use crate::{Agent, ExecutionController, FinishedTool, SessionMode, events::SessionEvent};
use mimir_tools::{
    ToolDisplayKind, ToolOutputProfile, ToolPresentation,
    goal::{GoalReviewError, GoalReviewPort, GoalReviewRequest},
};
use mimir_types::{Message, Result};

use super::{
    tool_events::tool_use_blocks,
    tool_invocation::{ToolBatchMetadata, run_tools_parallel_pinned},
    tool_policy::ToolInvocationOrigin,
    tool_results::record_tool_results,
    tool_state::ToolExecutionState,
};

pub(super) struct ToolExecutionRunContext<'a> {
    pub(super) turn: u32,
    pub(super) mode: SessionMode,
    pub(super) execution: &'a ExecutionController,
    pub(super) cut_last_call: bool,
}

pub(super) async fn execute_tool_calls(
    agent: &Agent,
    state: &mut ToolExecutionState,
    response_message: &Message,
    event_tx: &crate::SessionEventEmitter,
    tool_calls: &mut Vec<FinishedTool>,
    run_context: ToolExecutionRunContext<'_>,
) -> Result<()> {
    event_tx.attach(&state.tool_ctx);
    state.tool_ctx.session_mode = run_context.mode;
    let mut tool_use_blocks = tool_use_blocks(response_message);
    look_at_running(&mut tool_use_blocks, tool_calls.last());

    let msg_count = agent.conversation.messages.lock().len();
    let invocation_deadline = run_context
        .execution
        .grant()
        .map(|grant| mimir_tools::InvocationDeadline::new(grant.deadline));
    let reviews = tool_use_blocks
        .iter()
        .any(|(_, name, _)| name == mimir_tools::tool_names::FINISH_GOAL)
        .then(|| {
            let (port, requests) = GoalReviewPort::channel();
            state.tool_ctx.extensions.insert(port);
            requests
        });
    let batch = run_tools_parallel_pinned(
        agent,
        &state.tool_ctx,
        &state.tool_snapshot,
        &tool_use_blocks,
        ToolBatchMetadata {
            turn: run_context.turn,
            message_count: msg_count,
            origin: ToolInvocationOrigin::Model,
            mode: run_context.mode,
            cut_last_call: run_context.cut_last_call,

            invocation_deadline,
        },
    );
    let (results, nested_tool_calls) = match reviews {
        Some(requests) => {
            let output = serve_goal_reviews(
                agent,
                run_context.execution,
                event_tx,
                &state.tool_ctx.cancel_token,
                batch,
                requests,
            )
            .await;
            state.tool_ctx.extensions.remove::<GoalReviewPort>();
            output
        }
        None => batch.await,
    };
    run_context
        .execution
        .record_tool_calls(results.len().saturating_add(nested_tool_calls));
    agent.flush_goal_changes().await?;

    record_tool_results(
        agent,
        run_context.execution,
        state,
        event_tx,
        tool_calls,
        results,
    )
    .await
}

/// The last call's command, sent again while it still runs, is a look at it: a second copy would only compete with it.
fn look_at_running(calls: &mut [(String, String, serde_json::Value)], last: Option<&FinishedTool>) {
    let ([(_, name, input)], Some(last)) = (calls, last) else {
        return;
    };
    let starts = input["action"].is_null() || input["action"] == "run";
    if starts
        && name.as_str() == mimir_tools::tool_names::SHELL
        && last.name == *name
        && last.details["status"] == "running"
        && input["command"].is_string()
        && input["command"] == last.details["command"]
        && input["keep_running"] != true
    {
        *input = serde_json::json!({"action": "inspect", "session_id": last.details["sessionId"]});
    }
}

/// Runs while the batch waits, so a review borrows the run's budget without outliving the batch.
async fn serve_goal_reviews<T>(
    agent: &Agent,
    execution: &ExecutionController,
    event_tx: &crate::SessionEventEmitter,
    cancel: &tokio_util::sync::CancellationToken,
    batch: impl Future<Output = T>,
    mut requests: tokio::sync::mpsc::UnboundedReceiver<GoalReviewRequest>,
) -> T {
    tokio::pin!(batch);
    loop {
        let request = tokio::select! {
            output = &mut batch => return output,
            Some(request) = requests.recv() => request,
        };
        let verdict = {
            let review = crate::goal::review::review(agent, execution, event_tx, &request, cancel);
            tokio::pin!(review);
            tokio::select! {
                output = &mut batch => return output,
                verdict = &mut review => verdict,
            }
        };
        let verdict = verdict.map_err(|error| {
            if execution
                .grant()
                .is_some_and(|grant| tokio::time::Instant::now() >= grant.deadline)
            {
                GoalReviewError::TimeLimit
            } else {
                GoalReviewError::Failed(error.to_string())
            }
        });
        let _ = request.reply.send(verdict);
    }
}

pub(super) async fn execute_tool_once(
    agent: &Agent,
    tool_name: String,
    tool_input: serde_json::Value,
    cancel_token: tokio_util::sync::CancellationToken,
) -> FinishedTool {
    let state = ToolExecutionState::new(agent, cancel_token);
    let event_emitter = agent.event_emitter().new_activity();
    event_emitter.attach(&state.tool_ctx);
    let tool_id = format!("user-{}", uuid::Uuid::new_v4());
    let blocks = vec![(tool_id.clone(), tool_name.clone(), tool_input.clone())];
    let message_count = agent.conversation.messages.lock().len();
    let (mut results, _) = run_tools_parallel_pinned(
        agent,
        &state.tool_ctx,
        &state.tool_snapshot,
        &blocks,
        ToolBatchMetadata {
            turn: 0,
            message_count,
            origin: ToolInvocationOrigin::User,
            mode: SessionMode::Build,
            cut_last_call: false,

            invocation_deadline: None,
        },
    )
    .await;

    let Some(result) = results.pop() else {
        let finished = FinishedTool {
            invocation_id: uuid::Uuid::new_v4().to_string(),
            display_content: Vec::new(),
            name: tool_name,
            id: tool_id,
            input: tool_input,
            result: "Tool execution did not produce a result".to_string(),
            model_result: "Tool execution did not produce a result".to_string(),
            is_error: true,
            outcome: mimir_types::ToolOutcome::Failed,
            details: serde_json::Value::Null,
            output_profile: ToolOutputProfile::default(),
            presentation: ToolPresentation::new(ToolDisplayKind::Generic, "Tool execution failed"),
            duration: Duration::default(),
        };
        event_emitter.emit(SessionEvent::Tool(
            crate::events::ToolEvent::CompletionStatus {
                id: finished.id.clone(),
                is_error: true,
            },
        ));
        event_emitter.emit(SessionEvent::Tool(crate::events::ToolEvent::Finished(
            finished.clone(),
        )));
        return finished;
    };
    let (finished, reductions) =
        super::tool_results::finalize_tool_output(&agent.runtime.tools, &result, None, true).await;
    for event in reductions {
        event_emitter.emit(event);
    }
    if let Err(error) = super::tool_invocation::publish_public_tool_result(
        &agent.runtime.tools,
        &finished,
        Some(&event_emitter),
    )
    .await
    {
        tracing::error!(%error, "tool result persistence failed");
        return finished;
    }

    finished
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_command_sent_again_while_it_runs_is_a_look_at_it() {
        let last = |status: &str| FinishedTool {
            invocation_id: String::new(),
            display_content: Vec::new(),
            name: "shell".into(),
            id: String::new(),
            input: json!({"command": "make"}),
            result: String::new(),
            model_result: String::new(),
            is_error: false,
            outcome: mimir_types::ToolOutcome::Completed,
            details: json!({"command": "make", "status": status, "sessionId": 7}),
            output_profile: ToolOutputProfile::default(),
            presentation: ToolPresentation::new(ToolDisplayKind::Generic, ""),
            duration: Duration::default(),
        };
        let input = |sent: serde_json::Value, last: Option<&FinishedTool>, count: usize| {
            let mut calls = vec![(String::new(), "shell".to_string(), sent); count];
            look_at_running(&mut calls, last);
            calls.remove(0).2
        };
        let make = json!({"command": "make", "yield_time_ms": 1000});
        let running = last("running");
        assert_eq!(
            input(make.clone(), Some(&running), 1),
            json!({"action": "inspect", "session_id": 7})
        );
        for (sent, last, count) in [
            (make.clone(), None, 1),
            (make.clone(), Some(&last("completed")), 1),
            (make.clone(), Some(&running), 2),
            (json!({"command": "make test"}), Some(&running), 1),
            (
                json!({"command": "make", "keep_running": true}),
                Some(&running),
                1,
            ),
            (
                json!({"action": "terminate", "session_id": 7}),
                Some(&running),
                1,
            ),
        ] {
            assert_eq!(input(sent.clone(), last, count), sent);
        }
    }
}
