// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_tools::{FileChangeProfile, FileReadEntry, FileReadProfile, ToolOutputProfile};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub(super) const CONTEXT_VISIBILITY_DETAILS_KEY: &str = "context_visibility";
pub(super) const TRANSCRIPT_GROUP_ID_DETAILS_KEY: &str = "transcript_group_id";
pub(in crate::runner) const DURATION_MS_DETAILS_KEY: &str = "duration_ms";
const INTERRUPTED_DETAILS_KEY: &str = "interrupted";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(in crate::runner) enum ContextVisibilityState {
    Full,
    Hidden,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(in crate::runner) struct ContextVisibility {
    pub state: ContextVisibilityState,
    pub source_spans: Vec<VisibleSourceSpan>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_fingerprint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub visible_fingerprint: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(in crate::runner) struct VisibleSourceSpan {
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_line: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_line: Option<u64>,
    pub content_fingerprint: String,
}

pub(super) fn write_context_visibility(
    details: &mut serde_json::Value,
    visibility: ContextVisibility,
) {
    write_detail(details, CONTEXT_VISIBILITY_DETAILS_KEY, visibility);
}

pub(in crate::runner) fn write_canonical_tool_metadata(
    details: &mut serde_json::Value,
    duration_ms: u64,
    transcript_group_id: &str,
    interrupted: bool,
) {
    write_detail(details, DURATION_MS_DETAILS_KEY, duration_ms);
    write_detail(
        details,
        TRANSCRIPT_GROUP_ID_DETAILS_KEY,
        transcript_group_id.to_string(),
    );
    if interrupted {
        write_detail(details, INTERRUPTED_DETAILS_KEY, true);
    }
}

pub(in crate::runner) fn write_context_visibility_for_result(
    details: &mut serde_json::Value,
    visible_content: &str,
) {
    let visibility = match ToolOutputProfile::from_details(details) {
        Some(ToolOutputProfile::FileRead(profile)) => {
            if sha256_hex(visible_content.as_bytes()) == profile.content_fingerprint {
                full_source_visibility(&profile, visible_content)
            } else {
                hidden_context_visibility(visible_content)
            }
        }
        Some(ToolOutputProfile::FileChange(profile)) => {
            file_change_context_visibility(&profile, visible_content)
        }
        Some(ToolOutputProfile::Retrieval(_) | ToolOutputProfile::Generic) | None => {
            hidden_context_visibility(visible_content)
        }
    };
    write_context_visibility(details, visibility);
}

fn file_change_context_visibility(
    profile: &FileChangeProfile,
    visible_content: &str,
) -> ContextVisibility {
    let visible_fingerprint = sha256_hex(visible_content.as_bytes());
    let shows_rows = visible_content
        .lines()
        .any(|line| mimir_tools::source_rows::split_numbered_row(line).is_some());
    let source_spans = if shows_rows {
        profile
            .files
            .iter()
            .map(|file| VisibleSourceSpan {
                path: file.path.clone(),
                start_line: None,
                end_line: None,
                content_fingerprint: visible_fingerprint.clone(),
            })
            .collect()
    } else {
        Vec::new()
    };
    ContextVisibility {
        state: if source_spans.is_empty() {
            ContextVisibilityState::Hidden
        } else {
            ContextVisibilityState::Full
        },
        source_spans,
        content_fingerprint: Some(visible_fingerprint.clone()),
        visible_fingerprint: Some(visible_fingerprint),
    }
}

fn full_source_visibility(profile: &FileReadProfile, visible_text: &str) -> ContextVisibility {
    ContextVisibility {
        state: ContextVisibilityState::Full,
        source_spans: profile.files.iter().map(visible_span_from_entry).collect(),
        content_fingerprint: Some(profile.content_fingerprint.clone()),
        visible_fingerprint: Some(sha256_hex(visible_text.as_bytes())),
    }
}

fn visible_span_from_entry(file: &FileReadEntry) -> VisibleSourceSpan {
    VisibleSourceSpan {
        path: file.path.clone(),
        start_line: file.start_line,
        end_line: file.end_line,
        content_fingerprint: file.content_fingerprint.clone(),
    }
}

fn hidden_context_visibility(visible_content: &str) -> ContextVisibility {
    ContextVisibility {
        state: ContextVisibilityState::Hidden,
        source_spans: Vec::new(),
        content_fingerprint: None,
        visible_fingerprint: Some(sha256_hex(visible_content.as_bytes())),
    }
}

fn write_detail<T: Serialize>(details: &mut serde_json::Value, key: &str, value: T) {
    if !details.is_object() {
        *details = serde_json::json!({});
    }
    if let Some(map) = details.as_object_mut()
        && let Ok(value) = serde_json::to_value(value)
    {
        map.insert(key.to_string(), value);
    }
}

pub(super) fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut output = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(output, "{byte:02x}");
    }
    output
}
