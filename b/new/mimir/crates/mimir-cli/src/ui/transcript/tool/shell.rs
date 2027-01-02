// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::fmt::Write as _;

use mimir_tools::{RetainedTerminalStatus, ShellWaitOutcome, Tool, ToolDisplayKind};

use crate::state::{ToolCall, ToolStatus};

pub(super) fn is_native(tool: &ToolCall) -> bool {
    if tool.name != mimir_tools::tool_names::SHELL
        || tool.presentation.display_kind != ToolDisplayKind::Shell
    {
        return false;
    }
    let expected = mimir_tools::shell::ShellTool.presentation(&serde_json::json!({
        "action": tool.input.shell_action,
    }));
    tool.presentation == expected
}

pub(super) fn action(tool: &ToolCall) -> &str {
    tool.input.shell_action.as_deref().unwrap_or("run")
}

pub(super) fn command(tool: &ToolCall) -> Option<&str> {
    let command = if action(tool) == "run" {
        tool.input.command.as_deref().or_else(|| {
            tool.shell_execution
                .as_ref()
                .map(|shell| shell.command.as_str())
        })
    } else {
        tool.shell_execution
            .as_ref()
            .map(|shell| shell.command.as_str())
    };
    command.filter(|value| !value.trim().is_empty())
}

pub(super) fn process_status(tool: &ToolCall) -> Option<RetainedTerminalStatus> {
    tool.shell_execution.as_ref()?.status
}

pub(super) fn has_problem(tool: &ToolCall) -> bool {
    tool.status.is_error()
        || matches!(
            process_status(tool),
            Some(RetainedTerminalStatus::Failed | RetainedTerminalStatus::Terminated)
        )
        || tool.shell_execution.as_ref().is_some_and(|shell| {
            shell.timed_out
                || shell.wait_outcome == Some(ShellWaitOutcome::Cancelled)
                || shell.exit_code.is_some_and(|code| code != 0)
        })
}

pub(super) fn failure(tool: &ToolCall) -> Option<String> {
    if !has_problem(tool) {
        return None;
    }
    let shell = tool.shell_execution.as_ref();
    Some(
        match shell
            .and_then(|shell| shell.exit_code)
            .filter(|code| *code != 0)
        {
            Some(code) => format!("exit {code}"),
            None if shell.is_some_and(|shell| shell.timed_out) => "timed out".to_string(),
            None if tool.status == ToolStatus::Interrupted => "interrupted".to_string(),
            None => "failed".to_string(),
        },
    )
}

/// Decided from the command alone, never from its outcome.
pub(super) fn can_explore(tool: &ToolCall) -> bool {
    is_native(tool) && action(tool) == "run"
}

/// An inline split's frozen head has neither process facts nor a failure, so it reads as running.
pub(super) fn heading(tool: &ToolCall) -> (&str, ToolStatus) {
    let status = if has_problem(tool) {
        ToolStatus::Error
    } else {
        tool.status
    };
    if !is_native(tool) {
        let title = if tool.status == ToolStatus::Running {
            tool.presentation
                .running_title
                .as_deref()
                .unwrap_or(&tool.presentation.title)
        } else {
            &tool.presentation.title
        };
        return (title, status);
    }
    match (&tool.shell_execution, tool.status) {
        (None, ToolStatus::Interrupted) => ("Interrupted", ToolStatus::Interrupted),
        (None, ToolStatus::Running | ToolStatus::Done) => ("Running", ToolStatus::Running),
        (Some(shell), _)
            if action(tool) == "run" && shell.status == Some(RetainedTerminalStatus::Running) =>
        {
            ("Started", status)
        }
        _ => ("Ran", status),
    }
}

/// Remove only an exactly identified native envelope, never similarly worded output.
pub(super) fn output(tool: &ToolCall) -> String {
    let raw = tool.output().unwrap_or_default();
    if is_native(tool)
        && tool.status.is_finished()
        && let Some(shell) = &tool.shell_execution
        && let (Some(status), Some(empty)) = (shell.status, shell.output_empty)
    {
        let mut expected = format!("Process {}", status.as_str());
        if let Some(id) = shell.session_id {
            let _ = write!(expected, " with session ID {id}");
        }
        if let Some(code) = shell.exit_code {
            let _ = write!(expected, ", exit code {code}");
        }
        if let Some((header, body)) = raw.split_once('\n')
            && header == expected
        {
            return if empty {
                String::new()
            } else {
                body.to_string()
            };
        }
    }
    raw.into_owned()
}

pub(super) fn is_empty_poll(tool: &ToolCall) -> bool {
    is_native(tool)
        && action(tool) == "inspect"
        && tool.status == ToolStatus::Done
        && !has_problem(tool)
        && process_status(tool) == Some(RetainedTerminalStatus::Running)
        && tool
            .shell_execution
            .as_ref()
            .is_some_and(|shell| shell.output_empty == Some(true))
}

pub(super) fn exception(tool: &ToolCall) -> Option<String> {
    let Some(shell) = &tool.shell_execution else {
        return tool.status.is_error().then(|| {
            if tool.status == ToolStatus::Interrupted {
                "Interrupted".to_string()
            } else {
                "Tool failed".to_string()
            }
        });
    };
    if shell.wait_outcome == Some(ShellWaitOutcome::Cancelled) {
        let state = shell
            .status
            .map_or("process state unavailable", RetainedTerminalStatus::as_str);
        return Some(format!("Inspection cancelled; {state}"));
    }
    if shell.timed_out {
        return Some(shell.requested_timeout_seconds.map_or_else(
            || "Timed out".to_string(),
            |seconds| {
                format!(
                    "Timed out ({})",
                    crate::duration::format_duration(std::time::Duration::from_secs(seconds))
                )
            },
        ));
    }
    match shell.status {
        Some(RetainedTerminalStatus::Terminated) => Some("Terminated".to_string()),
        Some(RetainedTerminalStatus::Failed) => Some(shell.exit_code.map_or_else(
            || "Failed (exit unavailable)".to_string(),
            |code| format!("Failed (exit {code})"),
        )),
        _ if shell.exit_code.is_some_and(|code| code != 0) => Some(format!(
            "Failed (exit {})",
            shell.exit_code.unwrap_or_default()
        )),
        _ if tool.status == ToolStatus::Interrupted => Some("Interrupted".to_string()),
        _ if tool.status == ToolStatus::Error => Some("Tool failed".to_string()),
        _ => None,
    }
}
