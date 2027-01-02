// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::fmt::Write as _;
use std::path::Path;

use mimir_tools::status_update::{StatusItemStatus, StatusSnapshot};
use mimir_tools::{RuntimeObservation, RuntimeObservationKind, ToolOutputProfile};
use mimir_types::{Message, text::truncate_middle_with_marker};

use crate::{Agent, ExecutionController, contract::ContractBlock, execution::ExecutionSnapshot};

const RETAINED_TERMINAL_LIMIT: usize = 4;
const WORKSPACE_FACT_LIMIT: usize = 6;
const RUNTIME_TEXT_CHAR_LIMIT: usize = 320;
const TERMINAL_COMMAND_CHAR_LIMIT: usize = 120;
const RUNTIME_TRUNCATION_MARKER: &str = " ... [truncated] ... ";

/// Include only facts absent from tool results, coarse enough to change rarely.
pub(super) fn assemble(
    agent: &Agent,
    execution: &ExecutionController,
    request_messages: &[Message],
) -> Vec<ContractBlock> {
    let goal = agent
        .runtime
        .tool_extensions
        .get::<mimir_types::GoalContext>()
        .is_some();
    [
        ("time", time_fact(&execution.snapshot(), goal)),
        (
            "git",
            (!agent.runtime.tools.is_git_worktree)
                .then(|| "Git: working directory is not in a Git worktree".to_string()),
        ),
        ("status", status_fact(agent, request_messages)),
        ("context", context_fact(agent, request_messages)),
        ("shell", shell_fact(agent)),
        ("terminals", terminals_fact(agent)),
        ("validation", validation_fact(agent)),
    ]
    .into_iter()
    .filter_map(|(name, fact)| {
        fact.map(|text| ContractBlock::new(format!("execution_state/{name}"), text))
    })
    .collect()
}

fn time_fact(snapshot: &ExecutionSnapshot, goal: bool) -> Option<String> {
    let mut lines = Vec::new();
    if let Some(remaining_ms) = snapshot.remaining_ms {
        lines.push(format!("Time: {}", remaining_band(remaining_ms)));
    }
    if goal {
        lines.push(format!(
            "Goal budget: {:?}; finalization reserve {}",
            snapshot.budget_source,
            if snapshot.finalization_reserve_active {
                "active"
            } else {
                "inactive"
            }
        ));
    }
    (!lines.is_empty()).then(|| lines.join("\n"))
}

/// Coarse bands keep a deadline run from resending this fact on every request.
fn remaining_band(remaining_ms: u64) -> String {
    if remaining_ms == 0 {
        return "deadline reached".to_string();
    }
    let remaining = remaining_ms / 1_000;
    let step = match remaining {
        3_600.. => 600,
        600.. => 300,
        60.. => 60,
        _ => 30,
    };
    let lower = remaining / step * step;
    if lower == 0 {
        format!("under {} remaining", format_duration(step))
    } else {
        format!(
            "between {} and {} remaining",
            format_duration(lower),
            format_duration(lower + step)
        )
    }
}

fn format_duration(seconds: u64) -> String {
    let (hours, minutes, seconds) = (seconds / 3_600, seconds % 3_600 / 60, seconds % 60);
    let mut parts = Vec::new();
    if hours > 0 {
        parts.push(format!("{hours}h"));
    }
    if minutes > 0 {
        parts.push(format!("{minutes}m"));
    }
    if seconds > 0 || parts.is_empty() {
        parts.push(format!("{seconds}s"));
    }
    parts.join(" ")
}

/// Reported only when no `update_status` result in the request already shows this status.
fn status_fact(agent: &Agent, request_messages: &[Message]) -> Option<String> {
    let snapshot = agent.runtime.tools.tool_runtime.get_status_update()?;
    let reported = mimir_tools::status_update::latest_reported_status(request_messages);
    (reported.as_ref() != Some(&snapshot)).then(|| render_status(&snapshot))
}

fn render_status(snapshot: &StatusSnapshot) -> String {
    let mut text = String::new();
    let count = |status| {
        snapshot
            .items
            .iter()
            .filter(|item| item.status == status)
            .count()
    };
    let terminal = snapshot.items.iter().all(|item| item.status.is_terminal());
    let _ = write!(
        text,
        "Work status: {}; {} completed, {} in progress, {} pending, {} failed, {} cancelled",
        if terminal { "terminal" } else { "active" },
        count(StatusItemStatus::Completed),
        count(StatusItemStatus::InProgress),
        count(StatusItemStatus::Pending),
        count(StatusItemStatus::Failed),
        count(StatusItemStatus::Cancelled),
    );
    let active = snapshot
        .items
        .iter()
        .enumerate()
        .filter(|(_, item)| item.status == StatusItemStatus::InProgress)
        .map(|(index, item)| format!("#{} {}", index + 1, bounded_runtime_text(&item.active_form)))
        .collect::<Vec<_>>();
    if !active.is_empty() {
        let _ = write!(text, "; active: {}", active.join(" | "));
    }
    let blocked = snapshot
        .items
        .iter()
        .enumerate()
        .filter(|(_, item)| !item.blocked_by.is_empty())
        .map(|(index, item)| {
            let blockers = item
                .blocked_by
                .iter()
                .map(|blocker| format!("#{blocker}"))
                .collect::<Vec<_>>()
                .join(",");
            format!("#{}<-{blockers}", index + 1)
        })
        .collect::<Vec<_>>();
    if !blocked.is_empty() {
        let _ = write!(text, "; blocked: {}", blocked.join(" | "));
    }
    if let Some(next) = snapshot.next_step.as_deref() {
        let _ = write!(text, "; next: {}", bounded_runtime_text(next));
    }
    let pending = snapshot
        .items
        .iter()
        .enumerate()
        .filter(|(_, item)| item.status == StatusItemStatus::Pending)
        .map(|(index, item)| format!("#{} {}", index + 1, bounded_runtime_text(&item.step)))
        .collect::<Vec<_>>();
    if !pending.is_empty() {
        let _ = write!(
            text,
            "; pending: {}",
            bounded_runtime_text(&pending.join(" | "))
        );
    }
    text
}

pub(super) fn observation_from_tool_result(
    tool_name: &str,
    command: Option<&str>,
    shell_execution: Option<&mimir_tools::ShellExecutionMetadata>,
    output_profile: &ToolOutputProfile,
    is_error: bool,
    retry_policy: Option<&str>,
    duration_millis: Option<u64>,
) -> RuntimeObservation {
    let (kind, summary, paths) = match output_profile {
        ToolOutputProfile::FileRead(profile) => {
            let file_count = profile.files.len();
            let lines = profile
                .files
                .iter()
                .map(|file| file.lines_returned)
                .sum::<u64>();
            (
                RuntimeObservationKind::FileRead,
                format!("read {file_count} file(s), {lines} line(s) returned"),
                profile.files.iter().map(|file| file.path.clone()).collect(),
            )
        }
        ToolOutputProfile::FileChange(profile) => {
            let additions = profile
                .files
                .iter()
                .map(|file| file.additions)
                .sum::<Option<u64>>()
                .map_or_else(|| "unknown".to_string(), |n| n.to_string());
            let deletions = profile
                .files
                .iter()
                .map(|file| file.deletions)
                .sum::<Option<u64>>()
                .map_or_else(|| "unknown".to_string(), |n| n.to_string());
            (
                RuntimeObservationKind::FileChange,
                format!(
                    "changed {} file(s), +{additions}/-{deletions}",
                    profile.files.len()
                ),
                profile.files.iter().map(|file| file.path.clone()).collect(),
            )
        }
        ToolOutputProfile::Retrieval(profile) => {
            let counts = match (profile.shown, profile.total) {
                (Some(shown), Some(total)) => format!("shown {shown}/{total}"),
                (Some(shown), None) => format!("shown {shown}"),
                (None, Some(total)) => format!("total {total}"),
                (None, None) => "completed".to_string(),
            };
            let subject = profile.subject.trim();
            let summary = if subject.is_empty() {
                format!("retrieval completed; {counts}")
            } else {
                format!("retrieval for {subject}; {counts}")
            };
            (
                RuntimeObservationKind::Retrieval,
                summary,
                profile
                    .anchors
                    .iter()
                    .filter_map(|anchor| anchor.read_path.clone())
                    .collect(),
            )
        }
        ToolOutputProfile::Generic if tool_name == mimir_tools::tool_names::SHELL => (
            RuntimeObservationKind::Shell,
            shell_observation_summary(command, shell_execution, is_error),
            Vec::new(),
        ),
        ToolOutputProfile::Generic if is_error => (
            RuntimeObservationKind::ToolError,
            format!(
                "tool failed with retry_policy={}",
                retry_policy.unwrap_or("retryable")
            ),
            Vec::new(),
        ),
        ToolOutputProfile::Generic => (
            RuntimeObservationKind::Tool,
            "tool completed".to_string(),
            Vec::new(),
        ),
    };

    let mut observation = RuntimeObservation::new(kind, tool_name, summary).with_error(is_error);
    if let Some(duration_millis) = duration_millis {
        observation = observation.with_duration_millis(duration_millis);
    }
    if let Some(session_id) = shell_execution.and_then(|execution| execution.session_id) {
        observation = observation.with_shell_session_id(session_id);
    }
    observation.with_paths(paths)
}
pub(super) fn is_validation_command(command: &str) -> bool {
    if command.contains([';', '\n', '|']) {
        return false;
    }
    command
        .rsplit("&&")
        .next()
        .map(str::trim)
        .is_some_and(is_validation_invocation)
}

fn is_validation_invocation(command: &str) -> bool {
    let words = command.split_whitespace().collect::<Vec<_>>();
    let executable = words
        .iter()
        .position(|word| !word.contains('='))
        .map_or(&[][..], |start| &words[start..]);
    matches!(
        executable,
        ["cargo", "test" | "check" | "clippy" | "build", ..]
    ) || matches!(executable, ["cargo", "fmt", rest @ ..] if rest.contains(&"--check"))
        || matches!(
            executable,
            ["pytest", ..]
                | ["python" | "python3", "-m", "pytest" | "unittest", ..]
                | ["go", "test", ..]
                | ["dotnet", "test" | "build", ..]
                | [
                    "npm" | "pnpm" | "yarn" | "bun",
                    "test" | "lint" | "check" | "build",
                    ..
                ]
                | [
                    "npm" | "pnpm" | "yarn" | "bun",
                    "run",
                    "test" | "lint" | "check" | "build" | "typecheck",
                    ..
                ]
                | ["mvn" | "mvnw", "test" | "verify" | "package", ..]
                | ["gradle" | "gradlew", "test" | "check" | "build", ..]
                | ["make", "test" | "check" | "lint", ..]
        )
}

pub(super) fn display_path(path: &Path, working_dir: &Path) -> String {
    let display = path
        .strip_prefix(working_dir)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/");
    if display.is_empty() {
        ".".to_string()
    } else {
        display
    }
}

/// Tenth-of-window bands keep this fact from being resent on every request.
fn context_fact(agent: &Agent, messages: &[Message]) -> Option<String> {
    let window = agent.window();
    let context_window = window.tokens;
    let used = crate::context_analyzer::reconcile_projected_prompt_tokens(messages, window)
        .used_prompt_tokens;
    (used > 0 && context_window > 0).then(|| {
        let band = used.saturating_mul(10) / context_window * 10;
        format!("Context: about {band}% of the {context_window}-token window used")
    })
}

fn shell_fact(agent: &Agent) -> Option<String> {
    let shell = agent.runtime.tools.tool_runtime.shell_state_snapshot();
    let cwd = shell
        .cwd
        .as_deref()
        .map(|cwd| display_path(cwd, &agent.runtime.tools.working_dir));
    (cwd.is_some() || !shell.env_vars.is_empty() || !shell.removed_env_vars.is_empty()).then(|| {
        format!(
            "Shell: cwd {}; exported env {}; removed env {}",
            cwd.as_deref().unwrap_or("<workspace>"),
            shell.env_vars.len(),
            shell.removed_env_vars.len()
        )
    })
}

/// Unread output is omitted because it would flip with each read.
fn terminals_fact(agent: &Agent) -> Option<String> {
    let terminals = agent
        .runtime
        .tools
        .tool_runtime
        .retained_terminal_snapshots(RETAINED_TERMINAL_LIMIT);
    if terminals.is_empty() {
        return None;
    }
    let mut text = String::from("Background terminals:");
    for terminal in terminals {
        let status =
            if terminal.termination_reason == Some(mimir_tools::TerminationReason::StoppedByUser) {
                "terminated by the user"
            } else {
                terminal.status.as_str()
            };
        let _ = write!(text, "\n- session {} {status}", terminal.session_id);
        if let Some(exit_code) = terminal.exit_code {
            let _ = write!(text, " exit={exit_code}");
        }
        let command = terminal.command.lines().next().unwrap_or_default();
        let _ = write!(
            text,
            ": {}",
            truncate_middle_with_marker(
                command.trim(),
                TERMINAL_COMMAND_CHAR_LIMIT,
                RUNTIME_TRUNCATION_MARKER
            )
        );
    }
    Some(text)
}

/// A later edit makes an earlier pass stale, which no single tool result shows.
fn validation_fact(agent: &Agent) -> Option<String> {
    let state = agent.runtime.tools.tool_runtime.workspace_runtime_state();
    if state.validations.is_empty() {
        return None;
    }
    let current = state
        .validations
        .iter()
        .filter(|validation| validation.revision == state.revision)
        .count();
    let outdated = state.validations.len().saturating_sub(current);
    let mut text = format!("Validation: {current} current, {outdated} stale");
    for validation in state
        .validations
        .iter()
        .rev()
        .take(WORKSPACE_FACT_LIMIT)
        .rev()
    {
        let freshness = if validation.revision == state.revision {
            "current"
        } else {
            "stale"
        };
        let outcome = if validation.succeeded {
            "passed"
        } else {
            "failed"
        };
        let _ = write!(
            text,
            "\n- {freshness} {outcome}: {}",
            bounded_runtime_text(&validation.command)
        );
    }
    Some(text)
}

fn shell_observation_summary(
    command: Option<&str>,
    shell_execution: Option<&mimir_tools::ShellExecutionMetadata>,
    is_error: bool,
) -> String {
    let command = command
        .or_else(|| shell_execution.map(|execution| execution.command.as_str()))
        .unwrap_or("<unknown command>");
    let state = match shell_execution {
        Some(execution) if execution.timed_out => "timed out".to_string(),
        Some(execution)
            if execution.status == Some(mimir_tools::RetainedTerminalStatus::Running) =>
        {
            execution.session_id.map_or_else(
                || "running".to_string(),
                |id| format!("running as session {id}"),
            )
        }
        Some(execution) => execution.exit_code.map_or_else(
            || {
                execution
                    .status
                    .map_or_else(
                        || {
                            if is_error { "failed" } else { "completed" }
                        },
                        mimir_tools::RetainedTerminalStatus::as_str,
                    )
                    .to_string()
            },
            |exit_code| format!("exited {exit_code}"),
        ),
        None if is_error => "failed".to_string(),
        None => "completed".to_string(),
    };
    format!("shell {state}: {command}")
}

fn bounded_runtime_text(text: &str) -> String {
    truncate_middle_with_marker(text, RUNTIME_TEXT_CHAR_LIMIT, RUNTIME_TRUNCATION_MARKER)
}
