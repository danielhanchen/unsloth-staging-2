// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::state::SettingsOverlay;

use super::super::{
    layout::centered_rect,
    theme::{accent_color, modal_bg, text_color},
};
use super::shell::{
    justify_between, key_hints, render_dialog_header, render_modal_frame, render_selectable_list,
};

const SETTINGS_DIALOG_WIDTH: u16 = 52;
const SETTINGS_DIALOG_HEIGHT: u16 = 12;

pub(super) fn render_settings_overlay(settings: &SettingsOverlay, area: Rect, buf: &mut Buffer) {
    let modal = centered_rect(area, SETTINGS_DIALOG_WIDTH, SETTINGS_DIALOG_HEIGHT);
    let inner = render_modal_frame(modal, buf);
    let content_x = inner.x.saturating_add(2);
    let content_width = inner.width.saturating_sub(4);

    render_dialog_header(
        "Settings",
        Rect::new(content_x, inner.y, content_width, 1),
        buf,
    );

    Paragraph::new(Span::styled(
        "Runtime",
        Style::default()
            .fg(accent_color())
            .bg(modal_bg())
            .add_modifier(Modifier::BOLD),
    ))
    .render(
        Rect::new(content_x, inner.y.saturating_add(2), content_width, 1),
        buf,
    );

    let runtime_rows = vec![
        setting_row(
            "Web search",
            &format!("< {} >", settings.web_search_provider.as_str()),
            content_width,
        ),
        setting_row(
            "Theme",
            &format!("< {} >", settings.theme_name),
            content_width,
        ),
    ];
    render_selectable_list(
        runtime_rows,
        Some(settings.runtime_selection()),
        "",
        Rect::new(content_x, inner.y.saturating_add(3), content_width, 2),
        Style::default().fg(text_color()).bg(modal_bg()),
        buf,
    );

    Paragraph::new(key_hints(
        "←/→ adjust · esc back",
        Style::default().bg(modal_bg()),
    ))
    .render(
        Rect::new(
            content_x,
            inner.bottom().saturating_sub(1),
            content_width,
            1,
        ),
        buf,
    );
}

fn setting_row(label: &'static str, value: &str, width: u16) -> Line<'static> {
    Line::from(Span::styled(
        justify_between(label, value, width),
        Style::default().fg(text_color()).bg(modal_bg()),
    ))
}
