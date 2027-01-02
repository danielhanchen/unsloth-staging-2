// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::ui::hyperlink::LinkedLine;
use std::path::Path;

use ratatui::{
    style::Style,
    text::{Line, Span},
};

use crate::state::ToolStatus;

use super::super::super::super::{
    text::{
        width::{truncate_to_width_with_ellipsis, usable_content_width},
        wrap::{self, WrapOptions},
    },
    theme,
};
use super::super::super::formatting::{
    ASSISTANT_CONTINUATION_MARKER, ASSISTANT_MARKER, normalize_tool_output_line, prefixed_line,
    tool_body_continuation_indent,
};
use super::super::presentation::{ToolHeading, ToolHeadingSummary};

pub(in crate::ui::transcript::tool) const TOOL_HEADER_PREFIX: &str = ASSISTANT_MARKER;
pub(super) const TOOL_LEAD_PREFIX: &str = "  ";
pub(super) const TOOL_BODY_START_PREFIX: &str = "  └ ";
pub(super) const TOOL_BODY_PREFIX: &str = "    ";
pub(super) const TOOL_FOOTER_PREFIX: &str = "  └ ";
pub(super) const TOOL_LEAD_RESERVED_COLS: u16 = 2;
pub(super) const TOOL_BODY_RESERVED_COLS: u16 = 4;

pub(in crate::ui::transcript::tool) fn plain_output_lines(
    content: &str,
    width: u16,
    style: Style,
) -> Vec<LinkedLine> {
    let Some(content_width) = usable_content_width(width, TOOL_BODY_RESERVED_COLS) else {
        return Vec::new();
    };
    content
        .lines()
        .flat_map(|line| {
            let normalized = normalize_tool_output_line(line);
            let indent = tool_body_continuation_indent(&normalized).min(content_width / 2);
            LinkedLine::annotate_urls(Line::from(Span::styled(normalized, style)))
                .wrap(
                    &WrapOptions::new(content_width)
                        .greedy()
                        .subsequent_indent(" ".repeat(indent)),
                )
                .into_iter()
                .map(|mut line| {
                    for span in &mut line.line.spans {
                        span.style = style;
                    }
                    line.truncate(content_width)
                        .prefix(Span::styled(TOOL_BODY_PREFIX, theme::block_border_style()))
                })
        })
        .collect()
}

pub(in crate::ui::transcript::tool) fn tool_header_lines_for_status(
    status: ToolStatus,
    heading: &ToolHeading,
    width: u16,
) -> Vec<Line<'static>> {
    tool_header_lines_with_prefix(status, heading, width, TOOL_HEADER_PREFIX)
}

pub(in crate::ui::transcript::tool) fn tool_header_lines_with_prefix(
    status: ToolStatus,
    heading: &ToolHeading,
    width: u16,
    prefix: &str,
) -> Vec<Line<'static>> {
    let mut spans = vec![Span::styled(prefix.to_string(), tool_status_style(status))];
    spans.push(Span::styled(
        heading.title.clone(),
        tool_title_style(status),
    ));

    if let Some(summary) = &heading.summary {
        append_heading_summary(&mut spans, summary, status);
    }

    wrap::adaptive_wrap_line(
        &Line::from(spans),
        &WrapOptions::new(usize::from(width.max(1)))
            .subsequent_indent(ASSISTANT_CONTINUATION_MARKER),
    )
}

pub(in crate::ui::transcript::tool) fn tool_lead_lines(
    content: &str,
    width: u16,
) -> Vec<Line<'static>> {
    if usable_content_width(width, TOOL_LEAD_RESERVED_COLS).is_none() {
        return Vec::new();
    }

    let mut lines = Vec::new();
    for source_line in content.lines() {
        let normalized = normalize_tool_output_line(source_line);
        if normalized.is_empty() {
            lines.push(Line::from(Span::styled(
                TOOL_LEAD_PREFIX,
                theme::block_border_style(),
            )));
            continue;
        }

        let continuation_indent = tool_body_continuation_indent(&normalized);
        let line = Line::from(Span::styled(normalized, tool_lead_style()));
        lines.extend(styled_tool_lead_line(
            &line,
            width,
            Some(continuation_indent),
        ));
    }
    lines
}

pub(in crate::ui::transcript::tool) fn styled_tool_lead_line(
    line: &Line<'_>,
    width: u16,
    continuation_indent: Option<usize>,
) -> Vec<Line<'static>> {
    let Some(content_width) = usable_content_width(width, TOOL_LEAD_RESERVED_COLS) else {
        return Vec::new();
    };
    let indent = continuation_indent.unwrap_or_else(|| {
        let text = line
            .spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect::<String>();
        tool_body_continuation_indent(&text)
    });
    let wrapped = wrap::adaptive_wrap_line(
        line,
        &WrapOptions::new(content_width).subsequent_indent(" ".repeat(indent)),
    );
    wrapped
        .into_iter()
        .map(|wrapped_line| {
            prefixed_line(
                Span::styled(TOOL_LEAD_PREFIX, theme::block_border_style()),
                wrapped_line,
            )
        })
        .collect()
}

fn append_heading_summary(
    spans: &mut Vec<Span<'static>>,
    summary: &ToolHeadingSummary,
    status: ToolStatus,
) {
    match summary {
        ToolHeadingSummary::Colon(summary) if status == ToolStatus::Error => {
            spans.push(Span::styled(": ", theme::error_style()));
            spans.push(Span::styled(summary.clone(), theme::error_style()));
        }
        ToolHeadingSummary::Colon(summary) => {
            spans.push(Span::styled(": ", theme::muted_style()));
            spans.push(Span::styled(
                summary.clone(),
                theme::tool_activity_detail_style(),
            ));
        }
        ToolHeadingSummary::Dot(note) => {
            spans.push(Span::styled(" · ", theme::muted_style()));
            spans.push(Span::styled(note.clone(), theme::muted_style()));
        }
    }
}

pub(super) fn activity_verb_style(status: ToolStatus) -> Style {
    if status.is_error() {
        theme::error_style()
    } else {
        theme::tool_name_style()
    }
}

pub(super) fn mark_first_tool_body_line(lines: &mut [Line<'static>]) {
    for line in lines {
        if replace_leading_prefix(line, TOOL_BODY_PREFIX, TOOL_BODY_START_PREFIX) {
            break;
        }
    }
}

fn replace_leading_prefix(line: &mut Line<'static>, from: &str, to: &str) -> bool {
    let Some(span) = line.spans.first_mut() else {
        return false;
    };
    if span.content.as_ref() != from {
        return false;
    }
    span.content = to.to_string().into();
    true
}

pub(super) fn styled_body_lines(
    line: &Line<'_>,
    width: u16,
    continuation_indent: Option<usize>,
) -> Vec<Line<'static>> {
    let Some(content_width) = usable_content_width(width, TOOL_BODY_RESERVED_COLS) else {
        return Vec::new();
    };

    if line.spans.is_empty() {
        return vec![Line::from(Span::styled(
            TOOL_BODY_PREFIX,
            theme::block_border_style(),
        ))];
    }

    let indent = continuation_indent.unwrap_or_else(|| {
        let text = line
            .spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect::<String>();
        tool_body_continuation_indent(&text)
    });
    let wrapped = wrap::adaptive_wrap_line(
        line,
        &WrapOptions::new(content_width).subsequent_indent(" ".repeat(indent)),
    );
    wrapped
        .into_iter()
        .map(|wrapped_line| {
            prefixed_line(
                Span::styled(TOOL_BODY_PREFIX, theme::block_border_style()),
                wrapped_line,
            )
        })
        .collect()
}

pub(in crate::ui::transcript::tool) fn preview_output_rows(
    lines: &mut Vec<LinkedLine>,
    width: u16,
    clipped: bool,
    style: Style,
) -> bool {
    let omitted = lines.len().saturating_sub(4);
    if omitted == 0 && !clipped {
        return false;
    }
    let at = if clipped {
        // A clipped prefix has no true tail; its last rows could pass for the outcome.
        lines.truncate(4);
        lines.len()
    } else if omitted > 0 {
        lines.drain(2..lines.len() - 2);
        2
    } else {
        lines.len()
    };
    let message = omission_text("output", omitted, clipped, true, width.saturating_sub(4));
    let prefix = if at == 0 {
        TOOL_BODY_START_PREFIX
    } else {
        TOOL_BODY_PREFIX
    };
    lines.insert(at, compact_line(&message, prefix, width, style).into());
    true
}

pub(super) fn omission_text(
    section: &str,
    omitted: usize,
    clipped: bool,
    expand: bool,
    width: u16,
) -> String {
    let detail = if clipped {
        format!("… {section} clipped")
    } else {
        format!("… +{omitted} {section} lines")
    };
    if !expand {
        return detail;
    }
    let full = format!("{detail} (Ctrl+T to expand)");
    if Span::raw(&full).width() <= usize::from(width) {
        return full;
    }
    let short = if clipped {
        "… clipped".to_string()
    } else {
        format!("… +{omitted}")
    };
    let hint = format!("{short} (Ctrl+T)");
    if Span::raw(&hint).width() <= usize::from(width) {
        hint
    } else if width >= 8 {
        "… Ctrl+T".to_string()
    } else {
        short
    }
}

pub(super) fn compact_line(text: &str, prefix: &str, width: u16, style: Style) -> Line<'static> {
    let prefix_width = Span::raw(prefix).width();
    if usize::from(width) < prefix_width {
        return Line::from(Span::styled(
            truncate_to_width_with_ellipsis(prefix, usize::from(width)),
            theme::block_border_style(),
        ));
    }
    Line::from(vec![
        Span::styled(prefix.to_string(), theme::block_border_style()),
        Span::styled(
            truncate_to_width_with_ellipsis(text, usize::from(width) - prefix_width),
            style,
        ),
    ])
}

pub(in crate::ui::transcript::tool) fn tool_truncation_line() -> Line<'static> {
    tool_footer_line("Ctrl+T to expand")
}

pub(in crate::ui::transcript::tool) fn tool_clipped_lines(
    artifact_path: Option<&Path>,
    width: u16,
) -> Vec<Line<'static>> {
    let text = artifact_path.map_or_else(
        || "output clipped for terminal".to_string(),
        |path| format!("output clipped; full raw output: {}", path.display()),
    );
    plain_output_lines(
        &crate::ui::terminal_text(&text),
        width,
        theme::muted_style(),
    )
    .into_iter()
    .map(|line| line.line)
    .collect()
}

pub(in crate::ui::transcript::tool) fn tool_footer_line(text: &str) -> Line<'static> {
    styled_tool_footer_line(text, theme::muted_style())
}

pub(in crate::ui::transcript::tool) fn styled_tool_footer_line(
    text: &str,
    style: Style,
) -> Line<'static> {
    Line::from(vec![
        Span::styled(TOOL_FOOTER_PREFIX, theme::block_border_style()),
        Span::styled(text.to_string(), style),
    ])
}

pub(super) fn tool_status_style(status: ToolStatus) -> Style {
    match status {
        ToolStatus::Running => theme::running_style(),
        ToolStatus::Done => theme::tool_name_style(),
        ToolStatus::Error => theme::error_style(),
        ToolStatus::Interrupted => theme::muted_style(),
    }
}

pub(super) fn tool_title_style(status: ToolStatus) -> Style {
    match status {
        ToolStatus::Running | ToolStatus::Done => theme::body_style(),
        ToolStatus::Error => theme::error_style(),
        ToolStatus::Interrupted => theme::muted_style(),
    }
}

pub(super) fn tool_lead_style() -> Style {
    theme::tool_lead_style()
}
