// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::{Message, Role, StopReason};

use crate::{Agent, AgentOutput, ExecutionSummary, FinishedTool};

pub(super) fn finalize_output(
    agent: &Agent,
    stop_reason: StopReason,
    turns: u32,
    tool_calls: Vec<FinishedTool>,
    execution: ExecutionSummary,
) -> AgentOutput {
    let message = agent
        .conversation
        .messages
        .lock()
        .iter()
        .rev()
        .find(|message| message.role() == Role::Assistant)
        .cloned()
        .unwrap_or_else(|| Message::assistant(""));
    let goal_completion = agent
        .runtime
        .tool_extensions
        .get::<mimir_types::GoalContext>()
        .and_then(|goal| goal.controller.snapshot())
        .and_then(|record| {
            (record.phase == mimir_types::GoalPhase::Complete)
                .then_some(record.completion)
                .flatten()
        });

    AgentOutput {
        message,
        usage: agent.conversation.cumulative_usage.lock().clone(),
        stop_reason,
        turns,
        tool_calls,
        execution,
        goal_completion,
    }
}
