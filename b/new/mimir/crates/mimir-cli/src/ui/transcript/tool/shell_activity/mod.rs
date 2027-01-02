// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Unsupported or ambiguous commands fall back to the full shell renderer, not generic tool metadata.

use mimir_tools::ToolDisplayKind;

use crate::state::ToolCall;

use super::activity::ToolActivity;

mod classifier;
use classifier::{activity_from_command, looks_non_posix_shell_command};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ShellActivity {
    activities: Vec<ToolActivity>,
}

impl ShellActivity {
    pub(super) fn activities(&self) -> &[ToolActivity] {
        &self.activities
    }
}

pub(super) fn shell_activity(tool: &ToolCall, kind: ToolDisplayKind) -> Option<ShellActivity> {
    if kind != ToolDisplayKind::Shell
        || !is_shell_tool_name(&tool.name)
        || tool.input.shell_action.as_deref().unwrap_or("run") != "run"
    {
        return None;
    }
    let command = tool.input.command.as_deref()?;
    if looks_non_posix_shell_command(command) {
        return None;
    }
    activity_from_command(command)
}

pub(super) fn is_shell_tool_name(name: &str) -> bool {
    name == mimir_tools::tool_names::SHELL
}
