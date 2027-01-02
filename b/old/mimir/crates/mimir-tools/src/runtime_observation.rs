// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use serde::{Deserialize, Serialize};

/// Per session; keeps prompt assembly predictable yet leaves enough recent activity after compaction.
pub const MAX_RUNTIME_OBSERVATIONS: usize = 16;

const MAX_SUMMARY_CHARS: usize = 240;
const MAX_PATHS: usize = 6;
const MAX_PATH_CHARS: usize = 160;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeObservationKind {
    Tool,
    ToolError,
    Shell,
    FileRead,
    FileChange,
    Retrieval,
}

impl RuntimeObservationKind {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Tool => "tool",
            Self::ToolError => "tool_error",
            Self::Shell => "shell",
            Self::FileRead => "file_read",
            Self::FileChange => "file_change",
            Self::Retrieval => "retrieval",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeObservation {
    pub sequence: u64,
    pub kind: RuntimeObservationKind,
    pub tool_name: String,
    pub summary: String,
    pub is_error: bool,
    pub duration_millis: Option<u64>,
    pub paths: Vec<String>,
    #[serde(default)]
    pub workspace_revision: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shell_session_id: Option<u32>,
}

impl RuntimeObservation {
    #[must_use]
    pub fn new(
        kind: RuntimeObservationKind,
        tool_name: impl Into<String>,
        summary: impl Into<String>,
    ) -> Self {
        Self {
            sequence: 0,
            kind,
            tool_name: tool_name.into(),
            summary: summary.into(),
            is_error: false,
            duration_millis: None,
            paths: Vec::new(),
            workspace_revision: 0,
            shell_session_id: None,
        }
    }

    #[must_use]
    pub const fn with_error(mut self, is_error: bool) -> Self {
        self.is_error = is_error;
        self
    }

    #[must_use]
    pub const fn with_duration_millis(mut self, duration_millis: u64) -> Self {
        self.duration_millis = Some(duration_millis);
        self
    }

    /// Associates lifecycle updates for one retained shell session.
    #[must_use]
    pub const fn with_shell_session_id(mut self, session_id: u32) -> Self {
        self.shell_session_id = Some(session_id);
        self
    }

    #[must_use]
    pub fn with_paths(mut self, paths: impl IntoIterator<Item = String>) -> Self {
        self.paths = paths.into_iter().collect();
        self
    }

    #[must_use]
    pub fn normalized(mut self) -> Self {
        self.normalize();
        self
    }

    pub(crate) fn normalize(&mut self) {
        self.tool_name = trimmed_chars(&self.tool_name, MAX_PATH_CHARS);
        self.summary = trimmed_chars(&self.summary, MAX_SUMMARY_CHARS);
        self.paths = self
            .paths
            .iter()
            .filter_map(|path| {
                let path = trimmed_chars(path, MAX_PATH_CHARS);
                (!path.is_empty()).then_some(path)
            })
            .take(MAX_PATHS)
            .collect();
    }
}

fn trimmed_chars(text: &str, max_chars: usize) -> String {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.chars().count() <= max_chars {
        return text;
    }

    let mut trimmed = text
        .chars()
        .take(max_chars.saturating_sub(1))
        .collect::<String>();
    trimmed.push('…');
    trimmed
}
