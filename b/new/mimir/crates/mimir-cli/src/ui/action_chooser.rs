// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::borrow::Cow;

use mimir_types::text::take_chars;
use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::Modifier,
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use super::{
    layout::pad_to_width,
    overlays::selected_line,
    theme::{accent_color, prompt_style, subtle_color},
};

const CHOOSER_DESCRIPTION_GAP: usize = 4;
const CHOOSER_MARKER_WIDTH: u16 = 2;

#[derive(Clone, Debug)]
pub(super) struct ActionChoice<'a> {
    pub(super) label: &'a str,
    pub(super) description: Cow<'a, str>,
    pub(super) selected: bool,
}

pub(super) fn action_chooser_height(choice_count: usize) -> u16 {
    u16::try_from(choice_count)
        .unwrap_or(u16::MAX)
        .saturating_add(4)
}

pub(super) fn render_action_chooser(
    title: &str,
    choices: &[ActionChoice<'_>],
    area: Rect,
    buf: &mut Buffer,
) {
    if area.is_empty() {
        return;
    }

    render_title(title, area, 1, buf);

    let label_width = choices
        .iter()
        .enumerate()
        .map(|(index, choice)| numbered_label(index, choice.label).chars().count())
        .max()
        .unwrap_or_default();

    for (index, choice) in choices.iter().enumerate() {
        let row = u16::try_from(index).unwrap_or(u16::MAX).saturating_add(3);
        if row >= area.height {
            break;
        }
        let y = area.y.saturating_add(row);
        choice_line(index, choice, label_width, area.width)
            .render(Rect::new(area.x, y, area.width, 1), buf);
    }
}

fn render_title(title: &str, area: Rect, row: u16, buf: &mut Buffer) {
    if row >= area.height {
        return;
    }

    let x_offset = CHOOSER_MARKER_WIDTH.min(area.width);
    let width = area.width.saturating_sub(x_offset);
    Paragraph::new(Span::styled(
        pad_to_width(title.to_string(), width),
        prompt_style()
            .fg(accent_color())
            .add_modifier(Modifier::BOLD),
    ))
    .render(
        Rect::new(
            area.x.saturating_add(x_offset),
            area.y.saturating_add(row),
            width,
            1,
        ),
        buf,
    );
}

fn choice_line(
    index: usize,
    choice: &ActionChoice<'_>,
    label_width: usize,
    width: u16,
) -> Line<'static> {
    let prefix = if choice.selected { "→ " } else { "  " };
    let label = numbered_label(index, choice.label);
    let prefix_width = prefix.chars().count();
    let label_text_width = label.chars().count();
    let description_column = prefix_width
        .saturating_add(label_width)
        .saturating_add(CHOOSER_DESCRIPTION_GAP);
    let mut spans = vec![
        Span::styled(prefix.to_string(), prompt_style()),
        Span::styled(label, prompt_style()),
    ];

    let width = usize::from(width);
    if width > description_column && !choice.description.is_empty() {
        let padding = description_column.saturating_sub(prefix_width + label_text_width);
        spans.push(Span::styled(" ".repeat(padding), prompt_style()));
        let remaining_width = width.saturating_sub(description_column);
        let description = take_chars(&choice.description, remaining_width);
        if !description.is_empty() {
            spans.push(Span::styled(description, prompt_style().fg(subtle_color())));
        }
    }

    let line = Line::from(spans);
    if choice.selected {
        selected_line(line)
    } else {
        line
    }
}

fn numbered_label(index: usize, label: &str) -> String {
    format!("{}. {label}", index.saturating_add(1))
}
