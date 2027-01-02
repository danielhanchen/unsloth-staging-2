// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_tools::{Tool, ToolContext, ToolResult, ToolRetryPolicy};

use crate::{SessionMode, turn_mode::tool_policy as turn_tool_policy};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ToolInvocationOrigin {
    Model,
    User,

    Plugin,
}

pub(super) fn availability_denial(
    selection: SessionMode,
    tool: &dyn Tool,
    origin: ToolInvocationOrigin,
    ctx: &ToolContext,
) -> Option<ToolResult> {
    if !tool.is_available() {
        return Some(unavailable(tool, ""));
    }
    mode_denial(selection, tool, origin, ctx)
        .map(|reason| ToolResult::error(reason).with_retry_policy(ToolRetryPolicy::PolicyDenied))
}

fn unavailable(tool: &dyn Tool, prefix: &str) -> ToolResult {
    let name = tool.name();
    match tool.outage() {
        Some(outage) => {
            ToolResult::error(format!("{prefix}Tool '{name}' is unavailable: {outage}"))
                .with_retry_policy(ToolRetryPolicy::Unavailable)
        }
        None => ToolResult::error(format!("{prefix}Tool '{name}' is unavailable"))
            .with_retry_policy(ToolRetryPolicy::PolicyDenied),
    }
}

/// Rechecks a call immediately before execution, after approval.
pub(super) fn model_execution_denial(
    selection: SessionMode,
    tool: &dyn Tool,
    origin: ToolInvocationOrigin,
    ctx: &ToolContext,
) -> Option<ToolResult> {
    const DENIED: &str = "Permission denied: ";
    if !tool.is_available() {
        return Some(unavailable(tool, DENIED));
    }
    mode_denial(selection, tool, origin, ctx).map(|reason| {
        ToolResult::error(format!("{DENIED}{reason}"))
            .with_retry_policy(ToolRetryPolicy::PolicyDenied)
    })
}

fn mode_denial(
    selection: SessionMode,
    tool: &dyn Tool,
    origin: ToolInvocationOrigin,
    ctx: &ToolContext,
) -> Option<String> {
    if origin == ToolInvocationOrigin::User {
        return None;
    }
    let goal_running = ctx
        .extensions
        .get::<mimir_types::GoalContext>()
        .and_then(|goal| goal.controller.snapshot())
        .is_some_and(|record| record.phase == mimir_types::GoalPhase::Active);
    turn_tool_policy::model_denial(selection, goal_running, tool)
}
