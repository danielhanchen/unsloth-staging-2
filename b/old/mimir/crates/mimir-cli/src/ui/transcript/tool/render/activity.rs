// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use ratatui::text::{Line, Span};

use crate::{
    state::ToolStatus,
    ui::{
        text::{
            width::{truncate_to_width_with_ellipsis, usable_content_width},
            wrap::{self, WrapOptions},
        },
        theme,
    },
};

use super::super::super::formatting::{
    normalize_tool_output_line, prefixed_line, tool_body_continuation_indent,
};
use super::layout::{
    TOOL_BODY_PREFIX, TOOL_BODY_RESERVED_COLS, TOOL_BODY_START_PREFIX, activity_verb_style,
};

pub(in crate::ui::transcript::tool) struct ActivitySummary {
    pub(in crate::ui::transcript::tool) text: String,
    pub(in crate::ui::transcript::tool) status: ToolStatus,
    pub(in crate::ui::transcript::tool) outcome: Option<Span<'static>>,
}

pub(in crate::ui::transcript::tool) fn tool_activity_lines(
    summaries: impl IntoIterator<Item = ActivitySummary>,
    width: u16,
) -> Vec<Line<'static>> {
    let Some(content_width) = usable_content_width(width, TOOL_BODY_RESERVED_COLS) else {
        return Vec::new();
    };
    let mut lines = Vec::new();
    for summary in summaries {
        let normalized = normalize_tool_output_line(&summary.text);
        if normalized.is_empty() {
            continue;
        }
        let normalized = if normalized.starts_with("+ ") {
            truncate_to_width_with_ellipsis(&normalized, content_width)
        } else {
            normalized
        };
        let mut line = activity_summary_line(&normalized, summary.status);
        line.spans.extend(summary.outcome);
        let continuation_indent = tool_body_continuation_indent(&normalized);
        let wrapped = wrap::adaptive_wrap_line(
            &line,
            &WrapOptions::new(content_width).subsequent_indent(" ".repeat(continuation_indent)),
        );
        for wrapped_line in wrapped {
            let prefix = if lines.is_empty() {
                TOOL_BODY_START_PREFIX
            } else {
                TOOL_BODY_PREFIX
            };
            lines.push(prefixed_line(
                Span::styled(prefix, theme::block_border_style()),
                wrapped_line,
            ));
        }
    }
    lines
}

fn activity_summary_line(summary: &str, status: ToolStatus) -> Line<'static> {
    let verb_style = activity_verb_style(status);
    if let Some(query) = summary.strip_prefix("Search web ") {
        return Line::from(vec![
            Span::styled("Search web", verb_style),
            Span::styled(" ", theme::tool_activity_detail_style()),
            Span::styled(query.to_string(), theme::tool_activity_detail_style()),
        ]);
    }
    if let Some((verb, rest)) = summary.split_once(' ') {
        let mut spans = vec![
            Span::styled(verb.to_string(), verb_style),
            Span::styled(" ", theme::tool_activity_detail_style()),
        ];
        if verb == "Search"
            && !rest.starts_with("web ")
            && let Some((query, paths)) = rest.rsplit_once(" in ")
        {
            spans.extend([
                Span::styled(query.to_string(), theme::tool_activity_detail_style()),
                Span::styled(" in ", theme::muted_style()),
                Span::styled(paths.to_string(), theme::tool_activity_detail_style()),
            ]);
        } else {
            spans.push(Span::styled(
                rest.to_string(),
                theme::tool_activity_detail_style(),
            ));
        }
        return Line::from(spans);
    }
    Line::from(Span::styled(summary.to_string(), verb_style))
}
