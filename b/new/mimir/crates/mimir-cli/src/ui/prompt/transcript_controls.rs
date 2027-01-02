// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::Style,
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::state::TranscriptExpansion;
use crate::ui::theme::{app_bg, subtle_color};

pub(super) fn render_transcript_controls(mode: TranscriptExpansion, area: Rect, buf: &mut Buffer) {
    let rule = "─".repeat(usize::from(area.width));
    let control_style = Style::default().fg(subtle_color()).bg(app_bg());
    Paragraph::new(Line::from(Span::styled(rule, control_style)))
        .render(Rect::new(area.x, area.y, area.width, 1), buf);

    render_centered_control("Esc to exit", area, 1, buf);
    let show_more = match mode {
        TranscriptExpansion::LatestAssistant => "Ctrl+N to show more",
        TranscriptExpansion::FullSession | TranscriptExpansion::None => "full transcript",
    };
    render_centered_control(show_more, area, 2, buf);
}

fn render_centered_control(text: &str, area: Rect, row: u16, buf: &mut Buffer) {
    if row >= area.height {
        return;
    }
    let text_width = u16::try_from(text.len()).unwrap_or(u16::MAX);
    let x = area
        .x
        .saturating_add(area.width.saturating_sub(text_width) / 2);
    Paragraph::new(Span::styled(
        text.to_string(),
        Style::default().fg(subtle_color()).bg(app_bg()),
    ))
    .render(
        Rect::new(
            x,
            area.y.saturating_add(row),
            area.width.saturating_sub(x - area.x),
            1,
        ),
        buf,
    );
}
