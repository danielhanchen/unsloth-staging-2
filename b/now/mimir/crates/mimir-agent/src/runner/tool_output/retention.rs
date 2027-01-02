// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::time::Duration;

use mimir_tools::{
    FileChangeStatus, RetrievalProfile, ShellExecutionMetadata, ToolOutputProfile, ToolResult,
};
use serde::{Deserialize, Serialize};

const MAX_CRITICAL_FAILURE_LINES: usize = 32;
const MAX_CRITICAL_FAILURE_CHARS: usize = 8_000;
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetainedShellFacts {
    pub command: String,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub timeout_seconds: Option<u64>,
    pub cwd: Option<String>,
    pub new_cwd: Option<String>,
    pub duration_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetainedSourceRead {
    pub path: String,
    pub start_line: Option<u64>,
    pub end_line: Option<u64>,
    pub total_lines: u64,
    pub content_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetainedFileChange {
    pub path: String,
    pub status: FileChangeStatus,
    pub additions: Option<u64>,
    pub deletions: Option<u64>,
    pub replacements: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolFailureFacts {
    pub is_error: bool,
    pub retry_policy: String,
    pub critical_lines: Vec<String>,
}

/// Typed facts that structural history compression must retain deterministically.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolRetentionFacts {
    pub shell: Option<RetainedShellFacts>,
    pub source_reads: Vec<RetainedSourceRead>,
    pub file_changes: Vec<RetainedFileChange>,
    pub retrieval: Option<RetrievalProfile>,
    pub failure: ToolFailureFacts,
}

pub(super) fn retention_facts(
    tool_name: &str,
    tool_input: &serde_json::Value,
    result: &ToolResult,
    duration: Duration,
) -> ToolRetentionFacts {
    let shell = retained_shell_facts(tool_name, tool_input, result, duration);
    let (source_reads, file_changes, retrieval) = retained_profile_facts(&result.output_profile);
    let shell_failed = shell.as_ref().is_some_and(|facts| {
        facts.timed_out || facts.exit_code.is_some_and(|exit_code| exit_code != 0)
    });
    let critical_lines = if result.is_error || shell_failed {
        critical_failure_lines(&result.content)
    } else {
        Vec::new()
    };

    ToolRetentionFacts {
        shell,
        source_reads,
        file_changes,
        retrieval,
        failure: ToolFailureFacts {
            is_error: result.is_error || shell_failed,
            retry_policy: result.retry_policy.as_str().to_string(),
            critical_lines,
        },
    }
}

fn retained_profile_facts(
    profile: &ToolOutputProfile,
) -> (
    Vec<RetainedSourceRead>,
    Vec<RetainedFileChange>,
    Option<RetrievalProfile>,
) {
    match profile {
        ToolOutputProfile::Generic => (Vec::new(), Vec::new(), None),
        ToolOutputProfile::FileRead(profile) => (
            profile.files.iter().map(retained_source_read).collect(),
            Vec::new(),
            None,
        ),
        ToolOutputProfile::FileChange(profile) => (
            Vec::new(),
            profile.files.iter().map(retained_file_change).collect(),
            None,
        ),
        ToolOutputProfile::Retrieval(profile) => (Vec::new(), Vec::new(), Some(profile.clone())),
    }
}

fn retained_source_read(file: &mimir_tools::FileReadEntry) -> RetainedSourceRead {
    RetainedSourceRead {
        path: file.path.clone(),
        start_line: file.start_line,
        end_line: file.end_line,
        total_lines: file.total_lines,
        content_fingerprint: file.content_fingerprint.clone(),
    }
}

fn retained_file_change(file: &mimir_tools::FileChangeFile) -> RetainedFileChange {
    RetainedFileChange {
        path: file.path.clone(),
        status: file.status,
        additions: file.additions,
        deletions: file.deletions,
        replacements: file.replacements,
    }
}

fn retained_shell_facts(
    tool_name: &str,
    tool_input: &serde_json::Value,
    result: &ToolResult,
    duration: Duration,
) -> Option<RetainedShellFacts> {
    if tool_name != mimir_tools::tool_names::SHELL {
        return None;
    }
    let typed = result
        .shell_execution
        .clone()
        .unwrap_or_else(|| ShellExecutionMetadata {
            command: tool_input
                .get("command")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_string(),
            exit_code: None,
            timed_out: false,
            requested_timeout_seconds: tool_input
                .get("timeout_seconds")
                .and_then(serde_json::Value::as_u64),
            cwd: None,
            new_cwd: None,
            duration_ms: None,
            session_id: tool_input
                .get("session_id")
                .and_then(serde_json::Value::as_u64)
                .and_then(|value| u32::try_from(value).ok()),
            launch_id: None,
            output_empty: None,
            status: None,

            wait_outcome: None,
            requested_yield_time_ms: None,
            effective_yield_time_ms: None,
        });
    Some(RetainedShellFacts {
        command: typed.command,
        exit_code: typed.exit_code,
        timed_out: typed.timed_out,
        timeout_seconds: typed.requested_timeout_seconds,
        cwd: typed.cwd,
        new_cwd: typed.new_cwd,
        duration_ms: typed
            .duration_ms
            .unwrap_or_else(|| duration_millis(duration)),
    })
}

fn critical_failure_lines(content: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let mut chars = 0usize;
    for (index, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || index > 0 && !is_critical_failure_line(trimmed) {
            continue;
        }
        if lines.iter().any(|existing| existing == trimmed) {
            continue;
        }
        let next_chars = chars.saturating_add(trimmed.len());
        if lines.len() >= MAX_CRITICAL_FAILURE_LINES || next_chars > MAX_CRITICAL_FAILURE_CHARS {
            break;
        }
        lines.push(trimmed.to_string());
        chars = next_chars;
    }
    lines
}

fn is_critical_failure_line(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    line.starts_with("---- ")
        || lower.starts_with("failures:")
        || lower.contains("... failed")
        || lower.contains("test result: failed")
        || lower.contains("error[")
        || lower.starts_with("error:")
        || lower.contains("panicked at")
        || lower.contains("assertion")
        || lower.contains("timed out")
        || lower.contains("exit code")
}

fn duration_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}
