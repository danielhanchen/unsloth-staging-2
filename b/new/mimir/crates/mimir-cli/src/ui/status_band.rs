// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{fmt::Write as _, time::Duration};

use mimir_tools::status_update::{StatusItem, StatusItemStatus};
use ratatui::{
    buffer::CellWidth,
    style::{Modifier, Style},
    text::{Line, Span},
};

use crate::state::{ActiveTaskMetrics, StatusState};

use super::{
    status::compact_tokens,
    text::{
        width::truncate_to_width,
        wrap::{WrapOptions, adaptive_wrap_line},
    },
    theme::{
        accent_color, app_bg, muted_color, shell_output_style, subtle_color, success_color,
        text_color, warning_color,
    },
};

pub(super) fn status_band_height(state: &StatusState) -> u16 {
    let active_rows = state
        .items()
        .iter()
        .filter(|item| item.status == StatusItemStatus::InProgress)
        .count();
    let active_height = u16::try_from(active_rows.saturating_add(1)).unwrap_or(u16::MAX);
    state.visible_height(MAX_STATUS_HEIGHT.max(active_height))
}

pub(super) const MAX_STATUS_HEIGHT: u16 = 6;
const SPINNER_FRAME_DURATION: Duration = Duration::from_millis(500);

pub(super) fn scene_lines(
    state: &StatusState,
    metrics: Option<&ActiveTaskMetrics>,
    width: u16,
    height: u16,
    compact: bool,
) -> Vec<Line<'static>> {
    if state.is_empty() || height == 0 {
        return Vec::new();
    }
    if state.is_left_open() {
        return vec![truncate_line(left_open_line(state), usize::from(width))];
    }
    if compact {
        return vec![compact_status_line(state, metrics, usize::from(width))];
    }
    let mut lines = vec![truncate_line(task_header_line(state), usize::from(width))];
    let row_capacity = usize::from(height.saturating_sub(1));
    lines.extend(
        visible_rows(state.items(), row_capacity)
            .iter()
            .map(|row| status_row_line(row, metrics, usize::from(width))),
    );
    lines
}

pub(super) fn workflow_lines(state: &StatusState, width: u16) -> Vec<Line<'static>> {
    if state.is_empty() || width == 0 {
        return Vec::new();
    }
    let options = WrapOptions::new(usize::from(width)).greedy();
    let title = Line::from(Span::styled(
        "Current workflow",
        Style::default()
            .fg(accent_color())
            .bg(app_bg())
            .add_modifier(Modifier::BOLD),
    ));
    let mut lines = adaptive_wrap_line(&title, &options);
    lines.extend(adaptive_wrap_line(&task_header_line(state), &options));
    let options = options.subsequent_indent(if width >= 12 { "  " } else { "" });
    for (index, item) in state.items().iter().enumerate() {
        let line = Line::from(task_spans(item, index + 1, None, false, false, true));
        lines.extend(adaptive_wrap_line(&line, &options));
    }
    lines
}

fn compact_status_line(
    state: &StatusState,
    metrics: Option<&ActiveTaskMetrics>,
    width: usize,
) -> Line<'static> {
    let header = task_header_line(state).spans;
    let Some((index, item)) = state
        .items()
        .iter()
        .enumerate()
        .find(|(_, item)| item.status == StatusItemStatus::InProgress)
        .map(|(index, item)| (index.saturating_add(1), item))
    else {
        return truncate_line(Line::from(header), width);
    };

    let separator = Span::styled(" · ", Style::default().fg(muted_color()).bg(app_bg()));
    let mut candidates = vec![task_spans(item, index, metrics, false, true, true)];
    if matching_metrics(item, index, metrics).is_some() {
        candidates.push(task_spans(item, index, metrics, false, false, true));
    }
    if !item.blocked_by.is_empty() {
        candidates.push(task_spans(item, index, metrics, false, false, false));
    }

    let header_width = spans_width(&header);
    let separator_width = usize::from(separator.content.as_ref().cell_width());
    for task in &candidates {
        if header_width
            .saturating_add(separator_width)
            .saturating_add(spans_width(task))
            <= width
        {
            let mut spans = header.clone();
            spans.push(separator.clone());
            spans.extend(task.clone());
            return Line::from(spans);
        }
    }

    if header_width.saturating_add(separator_width) >= width {
        return truncate_line(Line::from(header), width);
    }

    let mut spans = header;
    spans.push(separator);
    let task_width = width.saturating_sub(header_width.saturating_add(separator_width));
    let task = candidates.pop().unwrap_or_default();
    spans.extend(truncate_line(Line::from(task), task_width).spans);
    Line::from(spans)
}

/// The turn is over, so nothing is in progress any more.
fn left_open_line(state: &StatusState) -> Line<'static> {
    let (open, total) = (state.open_count(), state.total_count());
    let noun = if total == 1 { "task" } else { "tasks" };
    Line::from(Span::styled(
        format!("{open} of {total} {noun} left open"),
        Style::default().fg(subtle_color()).bg(app_bg()),
    ))
}

fn task_header_line(state: &StatusState) -> Line<'static> {
    let total = state.total_count();
    let count = |target| {
        state
            .items()
            .iter()
            .filter(|item| item.status == target)
            .count()
    };
    let done = count(StatusItemStatus::Completed);
    let in_progress = count(StatusItemStatus::InProgress);
    let open = count(StatusItemStatus::Pending);
    let failed = count(StatusItemStatus::Failed);
    let cancelled = count(StatusItemStatus::Cancelled);
    let noun = if total == 1 { "task" } else { "tasks" };
    let mut summary =
        format!("{total} {noun} ({done} done, {in_progress} in progress, {open} open");
    if failed > 0 {
        let _ = write!(summary, ", {failed} failed");
    }
    if cancelled > 0 {
        let _ = write!(summary, ", {cancelled} cancelled");
    }
    summary.push(')');
    Line::from(Span::styled(
        summary,
        Style::default().fg(accent_color()).bg(app_bg()),
    ))
}

fn status_row_line(
    row: &StatusRow<'_>,
    metrics: Option<&ActiveTaskMetrics>,
    width: usize,
) -> Line<'static> {
    match row {
        StatusRow::Item(index, status) => truncate_line(
            Line::from(task_spans(status, *index, metrics, false, true, true)),
            width,
        ),
        StatusRow::Earlier(hidden) => overflow_line(*hidden, "earlier", width),
        StatusRow::More(hidden) => overflow_line(*hidden, "more", width),
    }
}

fn overflow_line(hidden: usize, direction: &str, width: usize) -> Line<'static> {
    truncate_line(
        Line::from(Span::styled(
            format!("… {hidden} {direction}"),
            Style::default().fg(subtle_color()).bg(app_bg()),
        )),
        width,
    )
}

fn task_spans(
    item: &StatusItem,
    index: usize,
    metrics: Option<&ActiveTaskMetrics>,
    indent: bool,
    include_metrics: bool,
    include_blockers: bool,
) -> Vec<Span<'static>> {
    let active = matching_metrics(item, index, metrics);
    let (glyph, icon_style, label_style) = match item.status {
        StatusItemStatus::Completed => (
            "✓",
            Style::default().fg(success_color()).bg(app_bg()),
            Style::default()
                .fg(muted_color())
                .bg(app_bg())
                .add_modifier(Modifier::DIM | Modifier::CROSSED_OUT),
        ),
        StatusItemStatus::InProgress if active.is_some() => {
            let elapsed = active.map_or(Duration::ZERO, |metrics| metrics.elapsed);
            (
                "∗",
                Style::default().fg(spinner_color(elapsed)).bg(app_bg()),
                Style::default().fg(accent_color()).bg(app_bg()),
            )
        }
        StatusItemStatus::InProgress => (
            "▪",
            Style::default().fg(accent_color()).bg(app_bg()),
            Style::default().fg(text_color()).bg(app_bg()),
        ),
        StatusItemStatus::Pending => (
            "▫",
            Style::default().fg(subtle_color()).bg(app_bg()),
            Style::default().fg(text_color()).bg(app_bg()),
        ),
        StatusItemStatus::Failed => (
            "✖",
            Style::default().fg(warning_color()).bg(app_bg()),
            Style::default().fg(muted_color()).bg(app_bg()),
        ),
        StatusItemStatus::Cancelled => (
            "⊘",
            Style::default().fg(muted_color()).bg(app_bg()),
            Style::default()
                .fg(muted_color())
                .bg(app_bg())
                .add_modifier(Modifier::DIM),
        ),
    };
    let label = if item.status == StatusItemStatus::InProgress {
        item.active_form.as_str()
    } else {
        item.step.as_str()
    };
    let mut spans = Vec::new();
    if indent {
        spans.push(Span::styled("  ", Style::default().bg(app_bg())));
    }
    spans.push(Span::styled(glyph, icon_style));
    spans.push(Span::styled(" ", Style::default().bg(app_bg())));
    spans.push(Span::styled(format!("#{index} {label}"), label_style));

    if include_metrics && let Some(metrics) = active {
        let quiet = shell_output_style().bg(app_bg());
        spans.push(Span::styled(
            format!(" ({} · ", crate::duration::format_duration(metrics.elapsed)),
            quiet,
        ));
        spans.push(Span::styled("↑", quiet));
        spans.push(Span::styled(
            format!(" {} ", compact_tokens(metrics.input_tokens)),
            quiet,
        ));
        spans.push(Span::styled("↓", quiet));
        spans.push(Span::styled(
            format!(" {})", compact_tokens(metrics.output_tokens)),
            quiet,
        ));
    }
    if include_blockers && !item.blocked_by.is_empty() {
        let blockers = item
            .blocked_by
            .iter()
            .map(|blocked| format!("#{blocked}"))
            .collect::<Vec<_>>()
            .join(", ");
        spans.push(Span::styled(
            format!(" › blocked by {blockers}"),
            shell_output_style().bg(app_bg()),
        ));
    }
    spans
}

fn matching_metrics<'a>(
    item: &StatusItem,
    index: usize,
    metrics: Option<&'a ActiveTaskMetrics>,
) -> Option<&'a ActiveTaskMetrics> {
    metrics.filter(|metrics| metrics.task_index == index && metrics.step == item.step)
}

fn spinner_color(elapsed: Duration) -> ratatui::style::Color {
    if (elapsed.as_millis() / SPINNER_FRAME_DURATION.as_millis()).is_multiple_of(2) {
        accent_color()
    } else {
        subtle_color()
    }
}

fn truncate_line(line: Line<'static>, width: usize) -> Line<'static> {
    let full_width = spans_width(&line.spans);
    if full_width <= width {
        return line;
    }
    if width == 0 {
        return Line::default();
    }
    if width <= 3 {
        return Line::from(Span::styled(
            ".".repeat(width),
            Style::default().fg(subtle_color()).bg(app_bg()),
        ));
    }

    let content_width = width - 3;
    let mut remaining = content_width;
    let mut output = Vec::new();
    let mut ellipsis_style = Style::default().fg(subtle_color()).bg(app_bg());
    for span in line.spans {
        if remaining == 0 {
            break;
        }
        let span_width = usize::from(span.content.as_ref().cell_width());
        if span_width <= remaining {
            remaining -= span_width;
            ellipsis_style = span.style;
            output.push(span);
        } else {
            let content = truncate_to_width(span.content.as_ref(), remaining);
            ellipsis_style = span.style;
            if !content.is_empty() {
                output.push(Span::styled(content, span.style));
            }
            break;
        }
    }
    output.push(Span::styled("...", ellipsis_style));
    Line::from(output)
}

fn spans_width(spans: &[Span<'_>]) -> usize {
    spans
        .iter()
        .map(|span| usize::from(span.content.as_ref().cell_width()))
        .sum()
}

#[derive(Debug, Clone, Copy)]
enum StatusRow<'a> {
    Item(usize, &'a StatusItem),
    Earlier(usize),
    More(usize),
}

fn visible_rows(items: &[StatusItem], row_capacity: usize) -> Vec<StatusRow<'_>> {
    if row_capacity == 0 {
        return Vec::new();
    }
    if items.len() <= row_capacity {
        return items
            .iter()
            .enumerate()
            .map(|(index, item)| StatusRow::Item(index.saturating_add(1), item))
            .collect();
    }

    let mut active_indices = items
        .iter()
        .enumerate()
        .filter_map(|(index, item)| (item.status == StatusItemStatus::InProgress).then_some(index))
        .collect::<Vec<_>>();
    if active_indices.len() > 1 {
        let mut candidates = (0..items.len())
            .filter(|index| !active_indices.contains(index))
            .map(|index| {
                let distance = active_indices
                    .iter()
                    .map(|active| active.abs_diff(index))
                    .min()
                    .unwrap_or(usize::MAX);
                (distance, index)
            })
            .collect::<Vec<_>>();
        candidates.sort_unstable();
        active_indices.extend(
            candidates
                .into_iter()
                .map(|(_, index)| index)
                .take(row_capacity.saturating_sub(active_indices.len())),
        );
        active_indices.sort_unstable();
        active_indices.truncate(row_capacity);
        return active_indices
            .into_iter()
            .map(|index| StatusRow::Item(index.saturating_add(1), &items[index]))
            .collect();
    }

    let Some(active) = items
        .iter()
        .position(|item| item.status == StatusItemStatus::InProgress)
    else {
        if row_capacity == 1 {
            return vec![StatusRow::Item(1, &items[0])];
        }
        let visible = row_capacity.saturating_sub(1).min(items.len());
        let mut rows = items[..visible]
            .iter()
            .enumerate()
            .map(|(index, item)| StatusRow::Item(index.saturating_add(1), item))
            .collect::<Vec<_>>();
        rows.push(StatusRow::More(items.len().saturating_sub(visible)));
        return rows;
    };
    if row_capacity == 1 {
        return vec![StatusRow::Item(active.saturating_add(1), &items[active])];
    }
    if row_capacity == 2 {
        return if active == 0 {
            vec![
                StatusRow::Item(1, &items[active]),
                StatusRow::More(items.len().saturating_sub(1)),
            ]
        } else {
            vec![
                StatusRow::Earlier(active),
                StatusRow::Item(active.saturating_add(1), &items[active]),
            ]
        };
    }

    let (start, end) = active_window(items.len(), active, row_capacity);
    let mut rows = Vec::with_capacity(row_capacity);
    if start > 0 {
        rows.push(StatusRow::Earlier(start));
    }
    rows.extend(
        items[start..end]
            .iter()
            .enumerate()
            .map(|(offset, item)| StatusRow::Item(start + offset + 1, item)),
    );
    if end < items.len() {
        rows.push(StatusRow::More(items.len().saturating_sub(end)));
    }
    rows
}

fn active_window(len: usize, active: usize, row_capacity: usize) -> (usize, usize) {
    let initial_markers = usize::from(active > 0) + usize::from(active.saturating_add(1) < len);
    let initial_visible = row_capacity.saturating_sub(initial_markers).max(1).min(len);
    let (start, end) = centered_window(len, active, initial_visible);
    let actual_markers = usize::from(start > 0) + usize::from(end < len);
    if actual_markers == initial_markers {
        return (start, end);
    }

    let visible = row_capacity.saturating_sub(actual_markers).max(1).min(len);
    centered_window(len, active, visible)
}

fn centered_window(len: usize, active: usize, visible: usize) -> (usize, usize) {
    let start = active
        .saturating_sub(visible / 2)
        .min(len.saturating_sub(visible));
    (start, start.saturating_add(visible))
}
