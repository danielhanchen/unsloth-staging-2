// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Row number and mark are not file content; `edit_file` strips them when a model copies them into strings.

pub(crate) const MAX_PREVIEW_CHARS: usize = 16 * 1024;
pub(crate) const MAX_PREVIEW_LINES: usize = 240;
pub(crate) const PREVIEW_METADATA_RESERVE: usize = 256;
/// Applies to grep and edit-error rows; read pages hide only a row too long for the page.
pub(crate) const MAX_ROW_CHARS: usize = 2_000;
const HIDDEN_ROW_START_CHARS: usize = 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RowMark {
    Read,
    Match,
    Context,
}

impl RowMark {
    const fn as_char(self) -> char {
        match self {
            Self::Read => '\t',
            Self::Match => ':',
            Self::Context => '-',
        }
    }
}

pub(crate) fn row(number: usize, mark: RowMark, line: &str) -> String {
    if line.len() > MAX_ROW_CHARS && line.chars().count() > MAX_ROW_CHARS {
        hidden_row(number, mark, line)
    } else {
        format!("{number}{}{line}", mark.as_char())
    }
}

/// Quoting escapes the start, so the marker is never mistaken for the line.
fn hidden_row(number: usize, mark: RowMark, line: &str) -> String {
    let start = line
        .chars()
        .take(HIDDEN_ROW_START_CHARS)
        .collect::<String>();
    format!(
        "{number}{}[line of {} chars not shown; it starts {}]",
        mark.as_char(),
        line.chars().count(),
        serde_json::Value::String(start)
    )
}

#[must_use]
pub fn is_hidden_line(text: &str) -> bool {
    let Some(rest) = text.strip_prefix("[line of ") else {
        return false;
    };
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    digits > 0
        && rest[digits..]
            .strip_prefix(" chars not shown; it starts ")
            .and_then(|quoted| quoted.strip_suffix(']'))
            .is_some_and(|quoted| serde_json::from_str::<String>(quoted).is_ok())
}

pub(crate) fn split_row(line: &str) -> Option<(usize, RowMark, &str)> {
    let digits = line.bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 || digits > 9 {
        return None;
    }
    let mark = match line.as_bytes().get(digits)? {
        b'\t' => RowMark::Read,
        b':' => RowMark::Match,
        b'-' => RowMark::Context,
        _ => return None,
    };
    Some((line[..digits].parse().ok()?, mark, &line[digits + 1..]))
}

#[must_use]
pub fn split_numbered_row(line: &str) -> Option<(usize, &str)> {
    match split_row(line)? {
        (number, RowMark::Read, text) => Some((number, text)),
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub(crate) struct UpdatedRange {
    pub(crate) final_start: usize,
    pub(crate) final_end: Option<usize>,
}

#[derive(Debug)]
pub(crate) struct SourcePreview {
    pub(crate) text: String,
    pub(crate) lines_returned: usize,
    pub(crate) end_index: usize,
    pub(crate) truncated: bool,
}

impl SourcePreview {
    pub(crate) fn append_continuation(
        &self,
        output: &mut String,
        path: &str,
        requested_end: usize,
        page_lines: usize,
    ) {
        use std::fmt::Write as _;

        if self.end_index >= requested_end {
            return;
        }
        let next_start = self.end_index.saturating_add(1);
        let next_end = self.end_index.saturating_add(page_lines).min(requested_end);
        let paths = serde_json::json!([path]);
        let _ = writeln!(
            output,
            "\nMore lines are available. Next read: read_file({{\"paths\":{paths},\"start_line\":{next_start},\"end_line\":{next_end}}})"
        );
    }
}

/// A row that cannot fit becomes a marker; it is never clipped.
pub(crate) fn bounded_source_preview(
    lines: &[String],
    start_index: usize,
    end_index: usize,
    max_lines: usize,
    max_chars: usize,
) -> SourcePreview {
    let start_index = start_index.min(lines.len());
    let end_index = end_index.min(lines.len()).max(start_index);
    let requested_end_index = end_index;
    let mut rendered = Vec::new();
    let mut used_chars: usize = 0;
    let mut truncated = false;

    for (index, line) in lines.iter().enumerate().take(end_index).skip(start_index) {
        if rendered.len() >= max_lines {
            truncated = true;
            break;
        }
        let separator = usize::from(!rendered.is_empty());
        let full = format!("{}\t{line}", index + 1);
        let row_len = full.len() + separator;
        if used_chars.saturating_add(row_len) <= max_chars {
            used_chars = used_chars.saturating_add(row_len);
            rendered.push(full);
            continue;
        }
        if !rendered.is_empty() {
            // The next page has a fresh budget, so leave this row unconsumed.
            truncated = true;
            break;
        }
        let marker = hidden_row(index + 1, RowMark::Read, line);
        if marker.len() <= max_chars {
            rendered.push(marker);
        }
        // The next page has a fresh budget: do not consume a row nobody has seen.
        truncated = true;
        break;
    }

    let end_index = start_index.saturating_add(rendered.len()).min(end_index);
    SourcePreview {
        text: rendered.join("\n"),
        lines_returned: rendered.len(),
        end_index,
        truncated: truncated || end_index < requested_end_index,
    }
}

pub(crate) fn updated_windows(
    line_count: usize,
    ranges: &[UpdatedRange],
    context_lines: usize,
) -> Vec<(usize, usize)> {
    let last_line = line_count.saturating_sub(1);
    let mut ranges = ranges
        .iter()
        .map(|range| {
            let start = range.final_start.saturating_sub(context_lines);
            let focus_end = range.final_end.unwrap_or(range.final_start).min(last_line);
            let end = focus_end.saturating_add(context_lines).min(last_line);
            (start.min(end), end)
        })
        .collect::<Vec<_>>();
    ranges.sort_unstable();

    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (start, end) in ranges {
        if let Some(last) = merged.last_mut()
            && start <= last.1.saturating_add(1)
        {
            last.1 = last.1.max(end);
            continue;
        }
        merged.push((start, end));
    }
    merged
}

pub(crate) fn updated_context(lines: &[String], windows: &[(usize, usize)]) -> String {
    let mut remaining_lines = MAX_PREVIEW_LINES;
    let mut remaining_chars = MAX_PREVIEW_CHARS.saturating_sub(128);
    let mut chunks = Vec::new();
    let mut partial = false;
    for &(start, end) in windows {
        if remaining_lines == 0 || remaining_chars == 0 {
            partial = true;
            break;
        }
        let preview = bounded_source_preview(
            lines,
            start,
            end + 1,
            remaining_lines.saturating_sub(2).max(1),
            remaining_chars,
        );
        if preview.lines_returned == 0 {
            partial = true;
            break;
        }
        remaining_lines = remaining_lines.saturating_sub(preview.lines_returned);
        remaining_chars = remaining_chars.saturating_sub(preview.text.len() + 1);
        partial |= preview.truncated || preview.end_index < end + 1;
        chunks.push(preview.text);
        if preview.end_index < end + 1 {
            chunks.push(format!(
                "[Remaining edited range: read_file start_line={}, end_line={}]",
                preview.end_index + 1,
                end + 1
            ));
        }
    }

    let mut output = chunks.join("\n...\n");
    if partial {
        output.push_str(
            "\n...\n[Updated context is partial; read the remaining affected range if needed.]",
        );
    }
    output
}
