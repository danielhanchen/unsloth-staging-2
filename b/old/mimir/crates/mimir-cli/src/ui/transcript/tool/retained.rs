// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_tools::ShellExecutionMetadata;

use crate::state::{ToolCall, TurnPart};

use super::shell;

fn facts(tool: &ToolCall) -> Option<&ShellExecutionMetadata> {
    if !shell::is_native(tool) || !tool.status.is_finished() {
        return None;
    }
    let execution = tool.shell_execution.as_ref()?;
    execution.launch_id?;
    execution.status?;
    execution.output_empty?;
    Some(execution)
}

pub(in crate::ui::transcript) fn group_at(
    parts: &[TurnPart],
    start: usize,
) -> Option<(Vec<&ToolCall>, usize)> {
    let TurnPart::Tool(first) = parts.get(start)? else {
        return None;
    };
    let launch = facts(first)?.launch_id;
    let mut tools = vec![first];
    for part in &parts[start + 1..] {
        let TurnPart::Tool(tool) = part else { break };
        if shell::action(tool) == "run"
            || facts(tool).is_none_or(|execution| execution.launch_id != launch)
        {
            break;
        }
        tools.push(tool);
    }
    let end = start + tools.len();
    (tools.len() > 1).then_some((tools, end))
}
