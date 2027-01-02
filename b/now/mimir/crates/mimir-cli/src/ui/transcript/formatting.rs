// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use ratatui::text::{Line, Span};

use super::super::theme;

const TAB_REPLACEMENT: &str = "    ";

pub(super) const ASSISTANT_MARKER: &str = "◆︎ ";
pub(super) const ASSISTANT_CONTINUATION_MARKER: &str = "  ";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DiffLineKind {
    Header,
    Hunk,
    Insert,
    Delete,
    Context,
    Plain,
}

pub(super) fn normalize_tool_output_line(line: &str) -> String {
    line.replace('\t', TAB_REPLACEMENT)
}

pub(super) fn parse_numbered_line(line: &str) -> Option<(String, String)> {
    let bytes = line.as_bytes();
    let mut index = consume_ascii_spaces(bytes, 0);
    let digit_start = index;
    index = consume_ascii_digits(bytes, index);
    if index == digit_start {
        return None;
    }

    let separator_start = index;
    index = consume_ascii_spaces(bytes, index);
    if index.saturating_sub(separator_start) < 2 {
        return None;
    }

    Some((line[..index].to_string(), line[index..].to_string()))
}

fn consume_ascii_spaces(bytes: &[u8], mut index: usize) -> usize {
    while bytes.get(index).is_some_and(|byte| *byte == b' ') {
        index = index.saturating_add(1);
    }
    index
}

fn consume_ascii_digits(bytes: &[u8], mut index: usize) -> usize {
    while bytes.get(index).is_some_and(u8::is_ascii_digit) {
        index = index.saturating_add(1);
    }
    index
}

pub(super) fn tool_body_continuation_indent(line: &str) -> usize {
    numbered_line_gutter_width(line).unwrap_or_else(|| leading_ascii_space_width(line))
}

pub(super) fn diff_continuation_indent(line: &str) -> usize {
    match classify_diff_line(line) {
        DiffLineKind::Insert | DiffLineKind::Delete | DiffLineKind::Context => 1,
        DiffLineKind::Header | DiffLineKind::Hunk | DiffLineKind::Plain => {
            leading_ascii_space_width(line)
        }
    }
}

pub(super) fn numbered_line_gutter_width(line: &str) -> Option<usize> {
    parse_numbered_line(line).map(|(gutter, _)| gutter.chars().count())
}

pub(super) fn leading_ascii_space_width(line: &str) -> usize {
    line.bytes().take_while(|byte| *byte == b' ').count()
}

pub(super) fn first_diff_path(content: &str) -> Option<&str> {
    content.lines().find_map(|line| {
        line.strip_prefix("+++ ")
            .or_else(|| line.strip_prefix("--- "))
            .map(clean_diff_path)
            .filter(|path| !path.is_empty() && *path != "/dev/null")
    })
}

pub(super) fn clean_diff_path(path: &str) -> &str {
    let path = path.split('\t').next().unwrap_or(path);
    path.strip_prefix("b/")
        .or_else(|| path.strip_prefix("a/"))
        .unwrap_or(path)
}

pub(super) fn classify_diff_line(line: &str) -> DiffLineKind {
    let trimmed = line.trim_start();
    if trimmed.starts_with("@@") {
        return DiffLineKind::Hunk;
    }
    if trimmed.starts_with("diff ")
        || trimmed.starts_with("index ")
        || trimmed.starts_with("+++")
        || trimmed.starts_with("---")
    {
        return DiffLineKind::Header;
    }
    if trimmed.starts_with('+') {
        return DiffLineKind::Insert;
    }
    if trimmed.starts_with('-') {
        return DiffLineKind::Delete;
    }
    if line.starts_with(' ') {
        return DiffLineKind::Context;
    }
    DiffLineKind::Plain
}

pub(super) fn prefixed_line(prefix: Span<'static>, mut line: Line<'static>) -> Line<'static> {
    let mut spans = vec![prefix];
    spans.append(&mut line.spans);
    Line::from(spans).style(theme::body_style())
}
