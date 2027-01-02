// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::{ContentBlock, Message};

use super::tool_invocation::ToolUseBlock;

pub(super) fn tool_use_blocks(message: &Message) -> Vec<ToolUseBlock> {
    message
        .content_blocks()
        .into_iter()
        .filter_map(|block| match block {
            ContentBlock::ToolCall {
                id,
                name,
                arguments,
                raw_arguments,
                ..
            } => Some((
                id,
                name,
                raw_arguments.map_or(arguments, serde_json::Value::String),
            )),
            ContentBlock::Text { .. }
            | ContentBlock::DisplayText { .. }
            | ContentBlock::Image { .. }
            | ContentBlock::ModelContext { .. }
            | ContentBlock::Thinking { .. }
            | ContentBlock::RedactedThinking { .. } => None,
        })
        .collect()
}

pub(super) fn started_tool_input(
    runtime: &mimir_tools::ToolRuntimeState,
    tool_name: &str,
    tool_input: &serde_json::Value,
) -> serde_json::Value {
    if tool_name != mimir_tools::tool_names::SHELL
        || !matches!(
            tool_input.get("action").and_then(serde_json::Value::as_str),
            Some("inspect" | "terminate")
        )
        || tool_input.get("command").is_some()
    {
        return tool_input.clone();
    }
    let Some(session_id) = tool_input
        .get("session_id")
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
    else {
        return tool_input.clone();
    };
    let command = runtime
        .retained_terminal_snapshots(100)
        .into_iter()
        .find(|terminal| terminal.session_id == session_id)
        .map(|terminal| terminal.command);
    let Some(command) = command else {
        return tool_input.clone();
    };
    let mut enriched = tool_input.clone();
    if let Some(object) = enriched.as_object_mut() {
        object.insert("command".to_string(), command.into());
    }
    enriched
}
