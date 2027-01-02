// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::path::Path;

use mimir_tools::{ToolResult, ToolRetryPolicy};

use super::tool_state::ToolExecutionState;

pub(super) fn annotate_tool_error_counts(
    state: &mut ToolExecutionState,
    tool_name: &str,
    tool_input: &serde_json::Value,
    result: &mut ToolResult,
) {
    // Edit errors already carry their own correction; a second generic nudge would obscure it.
    if tool_name == mimir_tools::tool_names::EDIT_FILE
        && result.retry_policy != ToolRetryPolicy::PolicyDenied
    {
        return;
    }
    let key = tool_error_count_key(tool_name, tool_input, &state.tool_ctx.working_dir);
    if !result.is_error {
        state.tool_error_counts.remove(&key);
        return;
    }

    let guidance = match result.retry_policy {
        ToolRetryPolicy::Retryable => {
            if state.tool_error_counts.len() >= 256 && !state.tool_error_counts.contains_key(&key) {
                state.tool_error_counts.clear();
            }
            let count = state.tool_error_counts.entry(key).or_insert(0);
            *count = count.saturating_add(1);
            if tool_name == mimir_tools::tool_names::READ_FILE && *count >= 2 {
                format!(
                    "Tool '{tool_name}' failed {count} time(s) with the same paths/range. Do not retry this exact paths/range again; correct the path set or line range before calling '{tool_name}' again."
                )
            } else {
                format!(
                    "Tool '{tool_name}' failed {count} time(s). Use the error to correct arguments, refresh evidence, or change approach. Retry unchanged only with a reason to expect a different result."
                )
            }
        }
        ToolRetryPolicy::ContractRejected => {
            state.tool_error_counts.remove(&key);
            format!(
                "Tool '{tool_name}' rejected the call contract. Use the tool's requested prerequisite or corrected arguments; do not retry the same call unchanged."
            )
        }
        ToolRetryPolicy::PolicyDenied => {
            state.tool_error_counts.remove(&key);
            format!(
                "Tool '{tool_name}' is unavailable in the current mode or policy. Use a visible allowed tool instead."
            )
        }
        ToolRetryPolicy::Unavailable => {
            state.tool_error_counts.remove(&key);
            format!(
                "Tool '{tool_name}' cannot run while its provider is down. Continue other work; do not call it again until it is back."
            )
        }
        // The result already says which call was refused and why; the tool stays available, so no guidance is added.
        ToolRetryPolicy::Refused => {
            state.tool_error_counts.remove(&key);
            return;
        }
    };
    result.model_guidance.get_or_insert(guidance);
}

fn tool_error_count_key(
    tool_name: &str,
    tool_input: &serde_json::Value,
    working_dir: &Path,
) -> String {
    if let Some(path) = tool_input
        .get("file_path")
        .or_else(|| tool_input.get("path"))
        .and_then(serde_json::Value::as_str)
    {
        return format!(
            "{tool_name}:path:{}",
            super::context::normalized_path(path, working_dir)
        );
    }

    // Keeps command bodies and payloads out of retained retry keys.
    let digest = mimir_tools::file_context::sha256_hex(tool_input.to_string().as_bytes());
    format!("{tool_name}:input:{digest}")
}
