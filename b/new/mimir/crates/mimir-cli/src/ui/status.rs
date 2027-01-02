// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::time::Duration;

use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Color, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::app::App;

use super::{
    path::format_cwd,
    text::width::truncate_to_width_with_ellipsis,
    theme::{
        accent_color, app_bg, error_color, info_color, info_highlight_color, muted_color,
        subtle_color, success_color, text_color, warning_color,
    },
};

const SNAKE_TRACK_WIDTH: usize = 8;
const SNAKE_LENGTH: usize = 5;
const SNAKE_SYMBOL: &str = "■";

const SNAKE_FPS: u128 = 8;
const SNAKE_FRAME_NANOS: u128 = 1_000_000_000 / SNAKE_FPS;
const GIT_BRANCH_ICON: &str = "";
const CONTEXT_GAUGE_WIDTH: usize = 8;
/// A request without an answer for this long says that it waits for the model.
const WAITING_AFTER: Duration = Duration::from_secs(3);
const SEGMENT_SEPARATOR: &str = " • ";

pub(super) fn render_header(app: &App, area: Rect, buf: &mut Buffer) {
    Paragraph::new(header_line(app, area.width))
        .style(Style::default().fg(text_color()).bg(app_bg()))
        .render(area, buf);
}

pub(super) fn render_composer_status(app: &App, area: Rect, buf: &mut Buffer) {
    if area.is_empty() {
        return;
    }
    buf.set_style(area, Style::default().fg(text_color()).bg(app_bg()));

    let mut lifecycle = lifecycle_spans(app);
    let running = app.running_terminal_count();
    if running > 0 {
        if !lifecycle.is_empty() {
            lifecycle.push(Span::styled(" · ", Style::default().fg(subtle_color())));
        }
        let plural = if running == 1 { "" } else { "s" };
        lifecycle.push(Span::styled(
            format!("{running} background terminal{plural} running · /ps to view"),
            Style::default().fg(subtle_color()),
        ));
    }
    let right_spans = responsive_right_spans(app, usize::from(area.width), spans_width(&lifecycle));
    let right_width = spans_width(&right_spans);
    let gap = usize::from(right_width > 0);
    let left_width = usize::from(area.width).saturating_sub(right_width.saturating_add(gap));

    Paragraph::new(Line::from(truncate_spans_to_width(lifecycle, left_width))).render(
        Rect::new(
            area.x,
            area.y,
            u16::try_from(left_width).unwrap_or(area.width),
            1,
        ),
        buf,
    );
    if right_width > 0 {
        let x = area
            .right()
            .saturating_sub(u16::try_from(right_width).unwrap_or(area.width));
        Paragraph::new(Line::from(right_spans))
            .render(Rect::new(x, area.y, area.right() - x, 1), buf);
    }
}

fn header_line(app: &App, width: u16) -> Line<'static> {
    let width = usize::from(width);
    if width == 0 {
        return Line::default();
    }

    let right = context_meter_spans(&active_context_meter(app), width);
    let right_width = spans_width(&right);
    if right_width >= width {
        return Line::from(truncate_spans_to_width(right, width));
    }

    let path_width = width.saturating_sub(right_width + 1);
    let cwd = format_cwd(app.startup_splash_info().cwd());
    let cwd = truncate_to_width_with_ellipsis(&cwd, path_width);
    let cwd_width = text_width(&cwd);
    let mut spans = vec![Span::styled(cwd, Style::default().fg(muted_color()))];
    spans.push(Span::raw(
        " ".repeat(width.saturating_sub(cwd_width + right_width)),
    ));
    spans.extend(right);
    Line::from(spans)
}

fn context_meter_spans(context: &ContextMeter, width: usize) -> Vec<Span<'static>> {
    let label_width = text_width(&context.label);
    let track_width = width
        .saturating_sub(label_width + 4)
        .min(CONTEXT_GAUGE_WIDTH);
    let mut spans = Vec::new();
    if track_width >= 2 {
        let filled = (usize::from(context.tenths) * track_width + 500) / 1_000;
        for cell in 0..track_width {
            spans.push(Span::styled(
                "━",
                Style::default()
                    .fg(if cell < filled {
                        context.color
                    } else {
                        subtle_color()
                    })
                    .bg(app_bg()),
            ));
        }
        spans.push(Span::raw(" "));
    }
    spans.push(Span::styled(
        context.label.clone(),
        Style::default().fg(context.color),
    ));
    truncate_spans_to_width(spans, width)
}

fn lifecycle_spans(app: &App) -> Vec<Span<'static>> {
    if let Some(label) = app.session_navigation_label() {
        return vec![Span::styled(
            format!("Opening {label} · Esc cancel"),
            Style::default().fg(subtle_color()),
        )];
    }
    if app.state.view.is_streaming || app.is_compressing_context() {
        return working_spans(app);
    }
    if app.has_active_goal() {
        let band = app.goal_record().map_or_else(
            || "Goal · Working".to_string(),
            |record| crate::goal::band(&record, None),
        );
        return vec![Span::styled(
            band,
            Style::default().fg(accent_color()).bg(app_bg()),
        )];
    }
    // Only typed active work gets a lifecycle label; routine acknowledgements do not.
    Vec::new()
}

fn working_spans(app: &App) -> Vec<Span<'static>> {
    let elapsed = app
        .compression_elapsed()
        .or_else(|| app.state.stream_elapsed())
        .unwrap_or_default();
    let message = if app.is_compressing_context() {
        format!(
            "Compressing {} · send disabled",
            crate::duration::format_live_duration(elapsed)
        )
    } else if let Some(checkpoint) = app.state.checkpoint.active() {
        match checkpoint.phase {
            mimir_agent::HistoryCheckpointPhase::Running => {
                format!(
                    "Compressing older messages to make room {}",
                    crate::duration::format_live_duration(elapsed)
                )
            }
            mimir_agent::HistoryCheckpointPhase::Applied
            | mimir_agent::HistoryCheckpointPhase::Skipped
            | mimir_agent::HistoryCheckpointPhase::Failed => {
                format!("Working {}", crate::duration::format_live_duration(elapsed))
            }
        }
    } else if app
        .state
        .view
        .model_retry
        .as_ref()
        .is_some_and(|retry| retry.loading)
    {
        format!(
            "The server is loading its model {}",
            crate::duration::format_live_duration(elapsed)
        )
    } else if let Some(retry) = &app.state.view.model_retry {
        let remaining = retry.remaining_delay(std::time::Instant::now());
        format!(
            "Retrying model request in {} ({}/{})",
            crate::duration::format_live_duration(remaining),
            retry.attempt,
            retry.max_attempts
        )
    } else if app.state.view.is_cancelling_stream() {
        "Cancelling…".to_string()
    } else if app.has_active_goal() {
        app.goal_record().map_or_else(
            || "Goal · Working".to_string(),
            |record| crate::goal::band(&record, app.goal_timing()),
        )
    } else {
        // Name a wait the transcript does not show, such as a quiet tool or background poll.
        // A local model may read a long prompt for minutes before its first word.
        let idle = if app.state.view.waits_for_model(WAITING_AFTER) {
            "Waiting for the model"
        } else {
            "Working"
        };
        let label = super::transcript::hidden_running_title(app).unwrap_or(idle);
        format!("{label} {}", crate::duration::format_live_duration(elapsed))
    };

    let mut spans = snake_spans(elapsed);
    spans.push(Span::styled("  ", Style::default().bg(app_bg())));
    spans.push(Span::styled(
        message,
        Style::default().fg(accent_color()).bg(app_bg()),
    ));
    spans
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SnakeDirection {
    Left,
    Right,
}

fn snake_spans(elapsed: Duration) -> Vec<Span<'static>> {
    let frame = usize::try_from(elapsed.as_nanos() / SNAKE_FRAME_NANOS).unwrap_or(usize::MAX);
    let (start, direction) = snake_segment_start(frame);
    let head = match direction {
        SnakeDirection::Right => start + SNAKE_LENGTH - 1,
        SnakeDirection::Left => start,
    };
    let foreground = accent_color();
    let background = app_bg();

    (0..SNAKE_TRACK_WIDTH)
        .map(|position| {
            if !(start..start + SNAKE_LENGTH).contains(&position) {
                return Span::styled(" ", Style::default().bg(background));
            }
            let distance = head.abs_diff(position);
            let strength = [100, 82, 64, 46, 30][distance.min(SNAKE_LENGTH - 1)];
            Span::styled(
                SNAKE_SYMBOL,
                Style::default()
                    .fg(blend_color(foreground, background, strength))
                    .bg(background),
            )
        })
        .collect()
}

fn snake_segment_start(frame: usize) -> (usize, SnakeDirection) {
    let travel = SNAKE_TRACK_WIDTH.saturating_sub(SNAKE_LENGTH);
    if travel == 0 {
        return (0, SnakeDirection::Right);
    }
    let period = travel * 2 + 2;
    let phase = frame % period;
    if phase <= travel {
        (phase, SnakeDirection::Right)
    } else {
        (period - phase - 1, SnakeDirection::Left)
    }
}

fn blend_color(foreground: Color, background: Color, strength: u16) -> Color {
    let (Color::Rgb(fr, fg, fb), Color::Rgb(br, bg, bb)) = (foreground, background) else {
        return foreground;
    };
    let blend = |front: u8, back: u8| {
        let value = u16::from(front) * strength + u16::from(back) * (100 - strength);
        u8::try_from(value / 100).unwrap_or(front)
    };
    Color::Rgb(blend(fr, br), blend(fg, bg), blend(fb, bb))
}

fn responsive_right_spans(app: &App, width: usize, desired_left: usize) -> Vec<Span<'static>> {
    let model = vec![Span::styled(
        app.footer_model_name()
            .and_then(|model| model.rsplit('/').next())
            .unwrap_or("no model")
            .to_string(),
        Style::default().fg(accent_color()),
    )];
    let effort = app.footer_thinking_effort_label();
    let effort = vec![Span::styled(
        effort.to_string(),
        Style::default().fg(thinking_effort_color(effort)),
    )];
    let branch = app
        .footer_git_branch()
        .filter(|branch| !branch.is_empty())
        .map(|branch| {
            vec![Span::styled(
                format!("{GIT_BRANCH_ICON} {branch}"),
                Style::default().fg(success_color()),
            )]
        });

    let max_right = width.saturating_sub(desired_left.saturating_add(1).min(width));
    let mut segments = vec![model, effort];
    if let Some(branch) = branch {
        segments.push(branch);
    }
    while !segments.is_empty() && segmented_width(&segments) > max_right {
        segments.pop();
    }
    join_segments(segments)
}

fn segmented_width(segments: &[Vec<Span<'static>>]) -> usize {
    segments
        .iter()
        .map(|segment| spans_width(segment))
        .sum::<usize>()
        + text_width(SEGMENT_SEPARATOR).saturating_mul(segments.len().saturating_sub(1))
}

fn join_segments(segments: Vec<Vec<Span<'static>>>) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    for segment in segments {
        if !spans.is_empty() {
            spans.push(Span::styled(
                SEGMENT_SEPARATOR,
                Style::default().fg(muted_color()),
            ));
        }
        spans.extend(segment);
    }
    spans
}

struct ContextMeter {
    tenths: u16,
    label: String,
    color: Color,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContextSeverity {
    Normal,
    Warning,
    Critical,
}

fn active_context_meter(app: &App) -> ContextMeter {
    let window = app.state.stats.context_window;
    let used = app.state.stats.context_usage.used_prompt_tokens;
    let estimate_marker = if used > 0 && !app.state.stats.context_usage.provider_confirmed {
        "~"
    } else {
        ""
    };
    if window == 0 {
        return ContextMeter {
            tenths: 0,
            label: "—%".to_string(),
            color: muted_color(),
        };
    }
    let tenths = ((u128::from(used) * 1_000) / u128::from(window)).min(1_000);
    let severity = context_severity(tenths);

    ContextMeter {
        tenths: u16::try_from(tenths).unwrap_or(1_000),
        label: format!("{estimate_marker}{}.{:01}%", tenths / 10, tenths % 10),
        color: context_gauge_color(severity),
    }
}

fn context_severity(tenths: u128) -> ContextSeverity {
    if tenths >= 900 {
        return ContextSeverity::Critical;
    }
    if tenths >= 700 {
        return ContextSeverity::Warning;
    }
    ContextSeverity::Normal
}

fn context_gauge_color(severity: ContextSeverity) -> ratatui::style::Color {
    match severity {
        ContextSeverity::Normal => accent_color(),
        ContextSeverity::Warning => warning_color(),
        ContextSeverity::Critical => error_color(),
    }
}

fn thinking_effort_color(effort: &str) -> ratatui::style::Color {
    match effort {
        "low" => accent_color(),
        "medium" => info_color(),
        "high" => info_highlight_color(),
        "xhigh" => error_color(),
        "max" => warning_color(),
        _ => subtle_color(),
    }
}

pub(super) fn compact_tokens(tokens: u64) -> String {
    if tokens >= 1_000_000 {
        return compact_decimal(tokens, 1_000_000, "M");
    }
    if tokens >= 1_000 {
        return compact_decimal(tokens, 1_000, "k");
    }
    tokens.to_string()
}

fn compact_decimal(tokens: u64, unit: u64, suffix: &str) -> String {
    let tenths = ((u128::from(tokens) * 10) + (u128::from(unit) / 2)) / u128::from(unit);
    let whole = tenths / 10;
    let tenth = tenths % 10;
    if tenth == 0 {
        format!("{whole}{suffix}")
    } else {
        format!("{whole}.{tenth}{suffix}")
    }
}

fn truncate_spans_to_width(spans: Vec<Span<'static>>, max_width: usize) -> Vec<Span<'static>> {
    let mut remaining = max_width;
    let mut truncated = Vec::new();
    for span in spans {
        if remaining == 0 {
            break;
        }
        let text = span.content.as_ref();
        let width = text_width(text);
        if width <= remaining {
            remaining -= width;
            truncated.push(span);
        } else {
            let content = super::text::width::truncate_to_width(text, remaining);
            truncated.push(Span::styled(content, span.style));
            break;
        }
    }
    truncated
}

fn text_width(text: &str) -> usize {
    usize::from(text.cell_width())
}

fn spans_width(spans: &[Span<'_>]) -> usize {
    spans
        .iter()
        .map(|span| text_width(span.content.as_ref()))
        .sum()
}
