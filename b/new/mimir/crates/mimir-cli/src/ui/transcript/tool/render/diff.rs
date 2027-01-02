// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::path::Path;

use ratatui::{
    buffer::CellWidth,
    style::{Color, Modifier, Style},
    text::{Line, Span},
};

use crate::state::ToolCall;

use super::super::super::super::{highlight, text::width::usable_content_width, theme};
use super::super::super::formatting::{
    DiffLineKind, classify_diff_line, diff_continuation_indent, first_diff_path,
    normalize_tool_output_line,
};
use super::super::metadata::tool_path;
use super::layout::{TOOL_BODY_RESERVED_COLS, styled_body_lines};

const DIFF_GUTTER_MIN_WIDTH: u16 = 56;

pub(super) fn diff_output_lines(
    content: &str,
    lang: Option<&str>,
    width: u16,
) -> Vec<Line<'static>> {
    let lines = parse_diff_render_lines(content);
    render_diff_lines(&lines, lang, width)
}

pub(super) fn render_diff_lines(
    lines: &[DiffRenderLine],
    lang: Option<&str>,
    width: u16,
) -> Vec<Line<'static>> {
    let gutter_width = diff_line_number_width(lines);
    let show_gutter = gutter_width > 0 && width >= DIFF_GUTTER_MIN_WIDTH;
    let highlighted = highlighted_diff_lines(lines, lang);

    lines
        .iter()
        .enumerate()
        .flat_map(|(index, line)| {
            let highlighted_line = highlighted
                .as_ref()
                .and_then(|lines| lines.get(index))
                .and_then(Option::as_deref);
            let rendered = diff_line(line, highlighted_line, gutter_width, show_gutter);
            let continuation_indent =
                diff_render_continuation_indent(line, gutter_width, show_gutter);
            styled_diff_body_lines(&rendered, width, Some(continuation_indent), line.kind)
        })
        .collect()
}

#[derive(Debug, Clone)]
pub(super) struct DiffRenderLine {
    pub(super) text: String,
    pub(super) kind: DiffLineKind,
    pub(super) old_line: Option<usize>,
    pub(super) new_line: Option<usize>,
}

fn parse_diff_render_lines(content: &str) -> Vec<DiffRenderLine> {
    let mut old_next = None;
    let mut new_next = None;

    content
        .lines()
        .map(|line| {
            let text = normalize_tool_output_line(line);
            let kind = classify_diff_line(&text);
            let (old_line, new_line) = match kind {
                DiffLineKind::Hunk => {
                    if let Some((old_start, new_start)) = parse_hunk_start(&text) {
                        old_next = Some(old_start);
                        new_next = Some(new_start);
                    }
                    (None, None)
                }
                DiffLineKind::Delete => (take_line_number(&mut old_next), None),
                DiffLineKind::Insert => (None, take_line_number(&mut new_next)),
                DiffLineKind::Context => (
                    take_line_number(&mut old_next),
                    take_line_number(&mut new_next),
                ),
                DiffLineKind::Header | DiffLineKind::Plain => (None, None),
            };

            DiffRenderLine {
                text,
                kind,
                old_line,
                new_line,
            }
        })
        .collect()
}

fn parse_hunk_start(line: &str) -> Option<(usize, usize)> {
    let mut parts = line.split_whitespace();
    (parts.next()? == "@@").then_some(())?;
    let old_range = parts.next()?.strip_prefix('-')?;
    let new_range = parts.next()?.strip_prefix('+')?;
    Some((parse_range_start(old_range)?, parse_range_start(new_range)?))
}

fn parse_range_start(range: &str) -> Option<usize> {
    range.split(',').next()?.parse().ok()
}

fn take_line_number(next: &mut Option<usize>) -> Option<usize> {
    let current = *next;
    if let Some(value) = next.as_mut() {
        *value = value.saturating_add(1);
    }
    current
}

fn diff_line_number_width(lines: &[DiffRenderLine]) -> usize {
    lines
        .iter()
        .flat_map(|line| [line.old_line, line.new_line])
        .flatten()
        .map(decimal_width)
        .max()
        .unwrap_or(0)
}

fn decimal_width(mut value: usize) -> usize {
    let mut width = 1;
    while value >= 10 {
        value /= 10;
        width += 1;
    }
    width
}

fn diff_line(
    line: &DiffRenderLine,
    highlighted: Option<&[Span<'static>]>,
    gutter_width: usize,
    show_gutter: bool,
) -> Line<'static> {
    let mut spans = Vec::new();
    if show_gutter && (line.old_line.is_some() || line.new_line.is_some()) {
        spans.push(Span::styled(
            diff_gutter(line, gutter_width),
            diff_gutter_style(line.kind),
        ));
    }

    match line.kind {
        DiffLineKind::Insert | DiffLineKind::Delete if show_gutter => {
            let content = line.text.get(1..).unwrap_or_default();
            push_diff_content(&mut spans, content, line.kind, highlighted, false);
        }
        DiffLineKind::Context if show_gutter => {
            let content = line.text.strip_prefix(' ').unwrap_or(&line.text);
            push_diff_content(&mut spans, content, line.kind, highlighted, true);
        }
        DiffLineKind::Insert | DiffLineKind::Delete if line.text.len() > 1 => {
            let style = diff_line_style(line.kind);
            let (sign, content) = line.text.split_at(1);
            spans.push(Span::styled(
                sign.to_string(),
                style.add_modifier(Modifier::BOLD),
            ));
            spans.push(Span::styled(" ", style));
            push_diff_content(&mut spans, content, line.kind, highlighted, true);
        }
        DiffLineKind::Context if line.text.starts_with(' ') => {
            let content = line.text.strip_prefix(' ').unwrap_or(&line.text);
            spans.push(Span::styled(" ", diff_line_style(line.kind)));
            push_diff_content(&mut spans, content, line.kind, highlighted, true);
        }
        DiffLineKind::Plain => {
            push_diff_content(&mut spans, &line.text, line.kind, highlighted, true);
        }
        kind => spans.push(Span::styled(line.text.clone(), diff_line_style(kind))),
    }

    Line::from(spans)
}

fn push_diff_content(
    spans: &mut Vec<Span<'static>>,
    content: &str,
    kind: DiffLineKind,
    highlighted: Option<&[Span<'static>]>,
    keep_empty: bool,
) {
    if let Some(highlighted) = highlighted {
        spans.extend(
            highlighted
                .iter()
                .cloned()
                .map(|span| with_diff_background(span, kind)),
        );
    } else if keep_empty || !content.is_empty() {
        spans.push(Span::styled(content.to_string(), diff_line_style(kind)));
    }
}

fn styled_diff_body_lines(
    line: &Line<'_>,
    width: u16,
    continuation_indent: Option<usize>,
    kind: DiffLineKind,
) -> Vec<Line<'static>> {
    let Some(background) = diff_line_background(kind) else {
        return styled_body_lines(line, width, continuation_indent);
    };
    let Some(content_width) = usable_content_width(width, TOOL_BODY_RESERVED_COLS) else {
        return Vec::new();
    };

    styled_body_lines(line, width, continuation_indent)
        .into_iter()
        .map(|mut line| {
            for span in line.spans.iter_mut().skip(1) {
                span.style = span.style.bg(background);
            }
            let body_width = line
                .spans
                .iter()
                .skip(1)
                .map(|span| usize::from(span.content.as_ref().cell_width()))
                .sum::<usize>();
            if body_width < content_width {
                line.spans.push(Span::styled(
                    " ".repeat(content_width - body_width),
                    Style::default().bg(background),
                ));
            }
            line
        })
        .collect()
}

fn diff_render_continuation_indent(
    line: &DiffRenderLine,
    gutter_width: usize,
    show_gutter: bool,
) -> usize {
    if show_gutter && (line.old_line.is_some() || line.new_line.is_some()) {
        return diff_gutter_width(gutter_width);
    }

    diff_continuation_indent(&line.text)
}

fn diff_gutter(line: &DiffRenderLine, width: usize) -> String {
    let (sign, number) = match line.kind {
        DiffLineKind::Insert => ('+', line.new_line),
        DiffLineKind::Delete => ('-', line.old_line),
        DiffLineKind::Context => (' ', line.new_line.or(line.old_line)),
        DiffLineKind::Header | DiffLineKind::Hunk | DiffLineKind::Plain => {
            (' ', line.new_line.or(line.old_line))
        }
    };
    let number = number.map_or_else(String::new, |line| line.to_string());
    format!("{sign}{number:>width$}  ")
}

fn diff_gutter_width(line_number_width: usize) -> usize {
    line_number_width.saturating_add(3)
}

fn highlighted_diff_lines(
    lines: &[DiffRenderLine],
    lang: Option<&str>,
) -> Option<Vec<Option<Vec<Span<'static>>>>> {
    let lang = lang?;
    let contents = lines.iter().map(diff_code_content).collect::<Vec<_>>();
    if !contents.iter().any(Option::is_some) {
        return None;
    }
    let code = contents
        .iter()
        .map(|content| content.unwrap_or_default())
        .collect::<Vec<_>>()
        .join("\n");
    let highlighted = highlight::highlight_code_to_styled_spans(&code, lang)?;
    Some(
        contents
            .into_iter()
            .enumerate()
            .map(|(index, content)| content.and_then(|_| highlighted.get(index).cloned()))
            .collect(),
    )
}

fn diff_code_content(line: &DiffRenderLine) -> Option<&str> {
    match line.kind {
        DiffLineKind::Insert | DiffLineKind::Delete => Some(line.text.get(1..).unwrap_or_default()),
        DiffLineKind::Context => Some(line.text.strip_prefix(' ').unwrap_or(&line.text)),
        DiffLineKind::Plain => Some(&line.text),
        DiffLineKind::Header | DiffLineKind::Hunk => None,
    }
}

fn diff_line_style(kind: DiffLineKind) -> Style {
    match kind {
        DiffLineKind::Header => theme::muted_style(),
        DiffLineKind::Hunk => Style::default().fg(theme::info_color()),
        DiffLineKind::Insert => Style::default()
            .fg(theme::diff_addition_text())
            .bg(theme::diff_addition_bg()),
        DiffLineKind::Delete => Style::default()
            .fg(theme::diff_deletion_text())
            .bg(theme::diff_deletion_bg()),
        DiffLineKind::Context | DiffLineKind::Plain => theme::body_style(),
    }
}

fn diff_gutter_style(kind: DiffLineKind) -> Style {
    match diff_line_background(kind) {
        Some(background) => theme::muted_style().bg(background),
        None => theme::muted_style(),
    }
}

fn with_diff_background(mut span: Span<'static>, kind: DiffLineKind) -> Span<'static> {
    if let Some(background) = diff_line_background(kind) {
        span.style = span.style.bg(background);
    }
    span
}

fn diff_line_background(kind: DiffLineKind) -> Option<Color> {
    match kind {
        DiffLineKind::Insert => Some(theme::diff_addition_bg()),
        DiffLineKind::Delete => Some(theme::diff_deletion_bg()),
        DiffLineKind::Header | DiffLineKind::Hunk | DiffLineKind::Context | DiffLineKind::Plain => {
            None
        }
    }
}

pub(super) fn diff_language(tool: &ToolCall, content: &str) -> Option<String> {
    tool_path(tool)
        .or_else(|| first_diff_path(content))
        .and_then(lang_for_path)
        .map(ToOwned::to_owned)
}

pub(super) fn lang_for_path(path: &str) -> Option<&str> {
    Path::new(path).extension()?.to_str()
}
