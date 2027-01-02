// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Enforces mode at call time: all modes see the same tool definitions, so the cached prefix never changes.

use mimir_tools::{PermissionLevel, Tool, tool_names};
use mimir_types::SessionMode;

#[must_use]
pub(crate) fn model_denial(
    mode: SessionMode,
    goal_running: bool,
    tool: &dyn Tool,
) -> Option<String> {
    if mode == SessionMode::Plan {
        if tool.name() == tool_names::UPDATE_STATUS {
            return Some(
                "Plan mode tracks no work status; the accepted plan's stages become the task list."
                    .to_string(),
            );
        }
        if tool.permission_level() == PermissionLevel::Write {
            return Some(format!(
                "Plan mode is read-only: '{}' cannot change files until the user approves the plan.",
                tool.name()
            ));
        }
    }
    if goal_running && tool.name() == tool_names::ASK_USER {
        return Some(
            "The goal runs unattended: choose the most reasonable option, record it as an assumption for your final report, and continue."
                .to_string(),
        );
    }
    None
}
