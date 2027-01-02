// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_tools::{RetrievalProfile, ToolDisplayKind, ToolOutputProfile};
use ratatui::{
    style::Style,
    text::{Line, Span},
};

use crate::state::ToolCall;

use super::super::super::super::theme;
use super::super::ToolOutputMode;
use super::super::metadata::format_count;
use super::layout::{
    mark_first_tool_body_line, styled_body_lines, styled_tool_lead_line, tool_lead_style,
};

const SEARCH_PREVIEW_MAX_ROWS: usize = 5;

pub(in crate::ui::transcript::tool) struct SearchResultOutput {
    pub(in crate::ui::transcript::tool) lines: Vec<Line<'static>>,
    pub(in crate::ui::transcript::tool) preview_hidden: bool,
}

pub(in crate::ui::transcript::tool) fn search_result_output_lines(
    tool: &ToolCall,
    kind: ToolDisplayKind,
    output_mode: ToolOutputMode,
    width: u16,
) -> Option<SearchResultOutput> {
    let profile = search_result_profile(tool, kind)?;
    if profile.anchors.is_empty() {
        return None;
    }

    let rows = search_result_rows(profile, kind);
    if rows.is_empty() {
        return None;
    }

    let visible_count = match output_mode {
        ToolOutputMode::Preview => rows.len().min(SEARCH_PREVIEW_MAX_ROWS),
        ToolOutputMode::Full => rows.len(),
    };
    let total_count = search_result_total(profile, kind, rows.len());
    let more_count = total_count.saturating_sub(visible_count as u64);
    let preview_hidden =
        matches!(output_mode, ToolOutputMode::Preview) && visible_count < rows.len();

    let row_style = match output_mode {
        ToolOutputMode::Preview => tool_lead_style(),
        ToolOutputMode::Full => theme::body_style(),
    };

    let mut lines = rows
        .iter()
        .take(visible_count)
        .flat_map(|row| {
            search_result_display_lines(&search_result_row_line(row, row_style), output_mode, width)
        })
        .collect::<Vec<_>>();

    if more_count > 0 {
        lines.extend(search_result_display_lines(
            &Line::from(Span::styled("...", row_style)),
            output_mode,
            width,
        ));
        lines.extend(search_result_display_lines(
            &Line::from(Span::styled(
                search_result_more_label(more_count),
                row_style,
            )),
            output_mode,
            width,
        ));
    }

    if output_mode == ToolOutputMode::Full {
        mark_first_tool_body_line(&mut lines);
    }

    Some(SearchResultOutput {
        lines,
        preview_hidden,
    })
}

fn search_result_display_lines(
    line: &Line<'_>,
    output_mode: ToolOutputMode,
    width: u16,
) -> Vec<Line<'static>> {
    match output_mode {
        ToolOutputMode::Preview => styled_tool_lead_line(line, width, Some(0)),
        ToolOutputMode::Full => styled_body_lines(line, width, Some(0)),
    }
}

fn search_result_profile(tool: &ToolCall, kind: ToolDisplayKind) -> Option<&RetrievalProfile> {
    if !matches!(
        kind,
        ToolDisplayKind::FileContentSearch | ToolDisplayKind::FilePathSearch
    ) {
        return None;
    }
    let ToolOutputProfile::Retrieval(profile) = tool.output_profile.as_ref()? else {
        return None;
    };
    Some(profile)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SearchResultRow {
    path: String,
    start_line: Option<u64>,
    end_line: Option<u64>,
}

fn search_result_rows(profile: &RetrievalProfile, kind: ToolDisplayKind) -> Vec<SearchResultRow> {
    match kind {
        ToolDisplayKind::FileContentSearch => grouped_content_search_rows(profile),
        ToolDisplayKind::FilePathSearch => file_path_search_rows(profile),
        _ => Vec::new(),
    }
}

fn grouped_content_search_rows(profile: &RetrievalProfile) -> Vec<SearchResultRow> {
    let mut rows: Vec<SearchResultRow> = Vec::new();
    for anchor in &profile.anchors {
        let Some(path) = search_anchor_path(anchor) else {
            continue;
        };
        if let Some(row) = rows.iter_mut().find(|row| row.path == path) {
            merge_search_row_range(row, anchor.start_line, anchor.end_line);
        } else {
            rows.push(SearchResultRow {
                path: path.to_string(),
                start_line: anchor.start_line,
                end_line: anchor.end_line.or(anchor.start_line),
            });
        }
    }
    rows
}

fn file_path_search_rows(profile: &RetrievalProfile) -> Vec<SearchResultRow> {
    profile
        .anchors
        .iter()
        .filter_map(|anchor| {
            Some(SearchResultRow {
                path: search_anchor_path(anchor)?.to_string(),
                start_line: None,
                end_line: None,
            })
        })
        .collect()
}

fn search_anchor_path(anchor: &mimir_tools::RetrievalAnchor) -> Option<&str> {
    anchor
        .read_path
        .as_deref()
        .or(anchor.label.as_deref())
        .filter(|path| !path.is_empty())
}

fn merge_search_row_range(row: &mut SearchResultRow, start: Option<u64>, end: Option<u64>) {
    if let Some(start) = start {
        row.start_line = Some(row.start_line.map_or(start, |current| current.min(start)));
    }
    if let Some(end) = end.or(start) {
        row.end_line = Some(row.end_line.map_or(end, |current| current.max(end)));
    }
}

fn search_result_total(profile: &RetrievalProfile, kind: ToolDisplayKind, row_count: usize) -> u64 {
    if kind == ToolDisplayKind::FilePathSearch {
        return profile
            .total
            .unwrap_or(row_count as u64)
            .max(row_count as u64);
    }
    row_count as u64
}

fn search_result_row_line(row: &SearchResultRow, style: Style) -> Line<'static> {
    let mut spans = vec![Span::styled(row.path.clone(), style)];
    if let Some(range) = search_result_line_range(row) {
        spans.push(Span::styled(format!(" [{range}]"), style));
    }
    Line::from(spans)
}

fn search_result_line_range(row: &SearchResultRow) -> Option<String> {
    match (row.start_line, row.end_line) {
        (Some(start), Some(end)) if start != end => Some(format!("{start}—{end}")),
        (Some(line), _) | (_, Some(line)) => Some(line.to_string()),
        (None, None) => None,
    }
}

fn search_result_more_label(count: u64) -> String {
    if count == 1 {
        "1 file more".to_string()
    } else {
        format!("{} files more", format_count(count))
    }
}
