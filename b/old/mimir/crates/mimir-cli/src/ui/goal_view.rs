// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use ratatui::{
    buffer::Buffer,
    layout::{Alignment, Constraint, Layout, Rect},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::{app::App, goal::GoalViewState};

use super::{
    layout::pad_to_width,
    overlays::key_hints,
    theme::{accent_color, app_bg, text_color},
};

pub(super) struct PreparedGoalView {
    area: Rect,
    header: Rect,
    body: Rect,
    footer: Rect,
    lines: Vec<Line<'static>>,
    scroll: usize,
}

pub(super) fn prepare(app: &mut App, area: Rect) -> PreparedGoalView {
    let [header, body, footer] = Layout::vertical([
        Constraint::Length(2.min(area.height)),
        Constraint::Min(1),
        Constraint::Length(1.min(area.height)),
    ])
    .areas(area);
    let lines = body_lines(
        app.goal_view().expect("goal view is open"),
        app.goal_timing(),
        usize::from(body.width),
    );
    app.goal_view_mut()
        .expect("goal view is open")
        .update_scroll_dimensions(lines.len(), body.height);
    let scroll = app.goal_view().expect("goal view is open").scroll_offset();
    PreparedGoalView {
        area,
        header,
        body,
        footer,
        lines,
        scroll,
    }
}

pub(super) fn render(app: &App, prepared: &PreparedGoalView, buf: &mut Buffer) {
    let view = app.goal_view().expect("goal view is open");
    buf.set_style(
        prepared.area,
        Style::default().fg(text_color()).bg(app_bg()),
    );
    Paragraph::new(Line::from(Span::styled(
        format!("Goal · {}", crate::goal::phase_label(view.record().phase)),
        Style::default()
            .fg(accent_color())
            .bg(app_bg())
            .add_modifier(Modifier::BOLD),
    )))
    .alignment(Alignment::Center)
    .render(
        Rect::new(
            prepared.header.x,
            prepared.header.y,
            prepared.header.width,
            1,
        ),
        buf,
    );

    let start = prepared.scroll.min(prepared.lines.len());
    let end = start
        .saturating_add(usize::from(prepared.body.height) + 2)
        .min(prepared.lines.len());
    Paragraph::new(prepared.lines[start..end].to_vec())
        .style(Style::default().fg(text_color()).bg(app_bg()))
        .render(prepared.body, buf);

    let actions = view
        .actions()
        .iter()
        .enumerate()
        .map(|(index, action)| {
            if index == view.selected_action() {
                format!("[{}]", action.label())
            } else {
                action.label().to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(" / ");
    let footer = if actions.is_empty() {
        "Esc close · ↑/↓ scroll".to_string()
    } else {
        format!("Esc close · ↑/↓ scroll/select · Enter {actions}")
    };
    Paragraph::new(key_hints(
        &pad_to_width(footer, prepared.footer.width),
        Style::default().bg(app_bg()),
    ))
    .render(prepared.footer, buf);
}

/// Wrapped to `width`, so scrolling counts what is drawn.
fn body_lines(
    view: &GoalViewState,
    timing: Option<crate::goal::GoalTiming>,
    width: usize,
) -> Vec<Line<'static>> {
    use crate::ui::terminal_text;
    let record = view.record();
    let mut lines = vec![
        Line::from(Span::styled(
            terminal_text(&record.objective),
            Style::default().add_modifier(Modifier::BOLD),
        )),
        Line::from(""),
        Line::from(format!("Phase: {}", crate::goal::phase_label(record.phase))),
        Line::from(format!("Cause: {}", crate::goal::cause_label(record.cause))),
        Line::from(format!("Work turns: {}", crate::goal::turns_label(record))),
    ];
    if let Some(timing) = timing {
        lines.push(Line::from(format!(
            "Timing: {}",
            crate::goal::timing_label(timing)
        )));
    }
    lines.extend(
        record
            .done_when
            .iter()
            .map(|criterion| Line::from(terminal_text(&crate::goal::criterion_line(criterion)))),
    );
    if let Some(reason) = &record.reason {
        lines.push(Line::from(format!("Reason: {}", terminal_text(reason))));
    }
    if let Some(gap) = &record.review_gap {
        lines.push(Line::from(format!("Review gap: {}", terminal_text(gap))));
    }
    if let Some(alternative) = &record.alternative {
        lines.push(Line::from(format!(
            "Alternative: {}",
            terminal_text(alternative)
        )));
    }
    if let Some(completion) = &record.completion {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "Completed",
            Style::default().fg(accent_color()),
        )));
        for entry in &completion.checklist {
            lines.push(Line::from(format!(
                "✓ {}",
                terminal_text(&entry.requirement)
            )));
            lines.push(Line::from(format!("  {}", terminal_text(&entry.evidence))));
        }
        if let Some(limitations) = &completion.limitations {
            lines.push(Line::from(format!(
                "Limitations: {}",
                terminal_text(limitations)
            )));
        }
    }
    lines
        .iter()
        .flat_map(|line| {
            let indent = crate::ui::text::wrap::leading_whitespace(line);
            crate::ui::text::wrap::adaptive_wrap_line(
                line,
                &crate::ui::text::wrap::WrapOptions::new(width.max(1)).subsequent_indent(indent),
            )
        })
        .collect()
}
