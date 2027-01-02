// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_tools::{ToolDisplayKind, ToolOutputProfile};

use crate::state::ToolCall;

use super::ToolOutputMode;

// Full agent responses use the model-delivered bounds; other tool output keeps a terminal rendering guardrail.
pub(super) const PREVIEW_MAX_CHARS: usize = 600;
const PREVIEW_MAX_LINES: usize = 40;
const READ_PREVIEW_MAX_CHARS: usize = 2_000;
const READ_PREVIEW_MAX_LINES: usize = 12;
pub(super) const FULL_MAX_CHARS: usize = crate::state::SHOWN_MAX_CHARS;
pub(super) const FULL_MAX_LINES: usize = crate::state::SHOWN_MAX_LINES;

pub(super) struct DisplayText {
    pub(super) content: String,
    pub(super) truncated: bool,
    pub(super) clipped: bool,
}

pub(super) fn display_text(
    tool: &ToolCall,
    kind: ToolDisplayKind,
    output_mode: ToolOutputMode,
) -> DisplayText {
    let raw = source_text(tool, kind);
    match output_mode {
        ToolOutputMode::Preview
            if tool.status.is_error()
                || matches!(kind, ToolDisplayKind::Generic | ToolDisplayKind::Mcp) =>
        {
            bounded_text(&raw, FULL_MAX_CHARS, FULL_MAX_LINES, true)
        }
        ToolOutputMode::Preview => {
            let (max_chars, max_lines) = preview_bounds(kind);
            bounded_text(&raw, max_chars, max_lines, false)
        }
        ToolOutputMode::Full if kind == ToolDisplayKind::Agent => DisplayText {
            content: raw,
            truncated: false,
            clipped: false,
        },
        ToolOutputMode::Full => bounded_text(&raw, FULL_MAX_CHARS, FULL_MAX_LINES, true),
    }
}

fn preview_bounds(kind: ToolDisplayKind) -> (usize, usize) {
    if kind == ToolDisplayKind::FileRead {
        return (READ_PREVIEW_MAX_CHARS, READ_PREVIEW_MAX_LINES);
    }
    if kind == ToolDisplayKind::Answer {
        return (FULL_MAX_CHARS, FULL_MAX_LINES);
    }

    if kind == ToolDisplayKind::Agent {
        return (PREVIEW_MAX_CHARS, 3);
    }
    (PREVIEW_MAX_CHARS, PREVIEW_MAX_LINES)
}

fn source_text(tool: &ToolCall, kind: ToolDisplayKind) -> String {
    // Explicit public content is the owner's presentation; never append model-only data.
    if !tool.display_content.is_empty() {
        return tool
            .display_content
            .iter()
            .map(public_block_text)
            .collect::<Vec<_>>()
            .join("\n");
    }
    if kind == ToolDisplayKind::Agent
        && tool.status.is_finished()
        && let Some(projection) = &tool.output_projection
    {
        return projection.model_text.clone();
    }
    let output = tool.output().unwrap_or_default();
    if kind == ToolDisplayKind::FileChange
        && matches!(
            tool.output_profile.as_ref(),
            Some(ToolOutputProfile::FileChange(_))
        )
    {
        return output.to_string();
    }
    if kind == ToolDisplayKind::FileChange
        && let Some(patch) = tool.input.patch.as_deref()
    {
        if output.trim().is_empty() {
            return patch.to_string();
        }
        return format!("{patch}\n\n{output}");
    }
    output.to_string()
}
fn public_block_text(block: &mimir_types::DisplayContent) -> String {
    use mimir_types::DisplayContent;
    match block {
        DisplayContent::Text { text } => text.clone(),
        DisplayContent::ResourceText { uri, text, .. } => format!("{uri}\n{text}"),
        DisplayContent::ResourceLink {
            uri,
            name,
            title,
            description,
            ..
        } => {
            let mut text = format!("{}: {uri}", title.as_deref().unwrap_or(name));
            if let Some(description) = description {
                text.push('\n');
                text.push_str(description);
            }
            text
        }
        DisplayContent::ResourceBlob { uri, mime_type, .. } => format!(
            "{uri} [{}]",
            mime_type.as_deref().unwrap_or("binary resource")
        ),
        DisplayContent::Image { source } => source
            .url
            .as_ref()
            .map_or_else(|| "[Image]".to_string(), |url| format!("[Image] {url}")),
        DisplayContent::Audio { mime_type, .. } => format!("[Audio: {mime_type}]"),
    }
}

pub(super) fn bounded_text(
    value: &str,
    max_chars: usize,
    max_lines: usize,
    clipped: bool,
) -> DisplayText {
    let mut content = String::new();
    let mut chars = 0usize;
    let mut lines = 0usize;
    let mut truncated = false;

    for line in value.lines() {
        if lines >= max_lines {
            truncated = true;
            break;
        }
        if lines > 0 {
            content.push('\n');
        }
        for ch in line.chars() {
            if chars >= max_chars {
                truncated = true;
                break;
            }
            content.push(ch);
            chars = chars.saturating_add(1);
        }
        lines = lines.saturating_add(1);
        if truncated {
            break;
        }
    }

    // `.lines()` drops one terminator; keep a genuine final blank row.
    if !truncated && value.ends_with('\n') {
        content.push('\n');
    }

    DisplayText {
        content,
        truncated: truncated && !clipped,
        clipped: truncated && clipped,
    }
}
