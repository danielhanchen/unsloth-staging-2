// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Color, Style},
    text::{Line, Span},
    widgets::{Clear, Widget},
};

use crate::commands::{CommandItem, CommandPalette};

use super::super::{
    layout::pad_to_width,
    theme::{app_bg, modal_bg, subtle_color, text_color},
};
use super::shell::{
    DIALOG_SELECTION_SYMBOL, FamilyFrame, RowFocus, family_layout, render_editor,
    render_family_frame, render_message, render_rows, render_selectable_list, row_line,
    selectable_row_width,
};

const COMMAND_DIALOG_WIDTH: u16 = 76;
const COMMAND_MAX_BODY_ROWS: u16 = 12;
const COMMAND_MENU_MAX_ROWS: u16 = 8;
const COMMAND_DESCRIPTION_GAP: usize = 4;
const COMMAND_HIGHLIGHT_SYMBOL: &str = DIALOG_SELECTION_SYMBOL;
const NARROW_COMMAND_WIDTH: u16 = 44;

fn is_narrow(area: Rect) -> bool {
    area.width.saturating_sub(8) < NARROW_COMMAND_WIDTH
}

fn command_frame(commands: &CommandPalette, area: Rect) -> FamilyFrame {
    let matches = commands.filtered_commands().len();
    FamilyFrame {
        title: "Commands".to_string(),
        badge: format!("{matches} command{}", if matches == 1 { "" } else { "s" }),
        width: COMMAND_DIALOG_WIDTH,
        body_rows: u16::try_from(commands.available_count())
            .unwrap_or(u16::MAX)
            .clamp(3, COMMAND_MAX_BODY_ROWS),
        band_rows: u16::from(is_narrow(area)),
        hints: vec![
            ("↑↓", "choose"),
            ("↵", "run"),
            ("Ctrl+L", "clear"),
            ("Esc", "close"),
        ],
    }
}

pub(super) fn page_rows(commands: &CommandPalette, area: Rect) -> usize {
    family_layout(&command_frame(commands, area), area)
        .map_or(0, |layout| usize::from(layout.body.height))
}

/// The dialog is sized from the unfiltered list.
pub(super) fn render_command_palette(
    commands: &CommandPalette,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    let filtered = commands.filtered_commands();
    let narrow = is_narrow(area);
    let Some(layout) = render_family_frame(&command_frame(commands, area), area, buf) else {
        return;
    };
    render_editor(
        &commands.filter,
        layout.search,
        true,
        cursor_visible,
        Some("Search commands"),
        buf,
    );
    if filtered.is_empty() {
        render_message(
            "No commands match. Ctrl+L clears search.",
            subtle_color(),
            layout.body,
            buf,
        );
        return;
    }
    let row_width = layout.body.width.saturating_sub(2);
    let name_width = inline_name_width(&filtered).min(usize::from(row_width / 2));
    let lines = filtered
        .iter()
        .map(|command| {
            let mut spans = vec![Span::styled(
                padded_name(&command.display_name(), name_width),
                Style::default().fg(text_color()).bg(modal_bg()),
            )];
            if !narrow {
                spans.push(Span::styled(
                    command.description.clone(),
                    Style::default().fg(subtle_color()).bg(modal_bg()),
                ));
            }
            row_line(spans, Vec::new(), row_width)
        })
        .collect();
    let selected = commands.highlighted_row(filtered.len());
    let start = commands.list_start(&filtered, usize::from(layout.body.height));
    render_rows(lines, selected, start, RowFocus::Focused, layout.body, buf);
    if narrow && let Some(command) = selected.and_then(|index| filtered.get(index)) {
        render_message(&command.description, subtle_color(), layout.band, buf);
    }
}

pub(in crate::ui) fn command_menu_height(commands: &CommandPalette, available_rows: u16) -> u16 {
    command_menu_rows(commands.filtered_commands().len(), available_rows)
}

pub(super) fn render_command_menu(
    commands: &CommandPalette,
    menu_area: Option<Rect>,
    buf: &mut Buffer,
) {
    let Some(menu_area) = menu_area.filter(|area| !area.is_empty()) else {
        return;
    };

    let filtered_commands = commands.filtered_commands();
    Clear.render(menu_area, buf);
    buf.set_style(menu_area, Style::default().fg(text_color()).bg(app_bg()));
    let list_area = menu_area;
    let command_lines = command_lines(
        &filtered_commands,
        commands.waits_for_idle(),
        selectable_row_width(list_area.width, COMMAND_HIGHLIGHT_SYMBOL),
        app_bg(),
    );
    render_selectable_list(
        command_lines,
        commands.highlighted_row(filtered_commands.len()),
        COMMAND_HIGHLIGHT_SYMBOL,
        list_area,
        Style::default().fg(text_color()).bg(app_bg()),
        buf,
    );
}

fn command_menu_rows(command_count: usize, available_rows: u16) -> u16 {
    let row_count = if command_count == 0 {
        1
    } else {
        u16::try_from(command_count).unwrap_or(u16::MAX)
    };
    row_count.min(COMMAND_MENU_MAX_ROWS).min(available_rows)
}

fn command_lines(
    commands: &[CommandItem],
    waits_for_idle: bool,
    row_width: u16,
    bg: Color,
) -> Vec<Line<'static>> {
    if commands.is_empty() {
        let message = if waits_for_idle {
            "Not while a turn is running; Esc interrupts it"
        } else {
            "No commands found; / alone lists them"
        };
        return vec![empty_command_line(message, row_width, bg)];
    }

    let name_width = inline_name_width(commands);

    commands
        .iter()
        .map(|command| {
            Line::from(Span::styled(
                command_row_text(command, row_width, name_width),
                Style::default().fg(text_color()).bg(bg),
            ))
        })
        .collect()
}

fn command_row_text(command: &CommandItem, row_width: u16, name_width: usize) -> String {
    pad_to_width(
        format!(
            "{}{}",
            padded_name(&command.display_name(), name_width),
            command.description,
        ),
        row_width,
    )
}

fn padded_name(name: &str, name_width: usize) -> String {
    let width = usize::from(name.cell_width());
    let padding = name_width.saturating_sub(width);
    format!("{name}{}", " ".repeat(padding))
}

fn inline_name_width(commands: &[CommandItem]) -> usize {
    commands
        .iter()
        .map(|command| usize::from(command.display_name().cell_width()))
        .max()
        .unwrap_or_default()
        .saturating_add(COMMAND_DESCRIPTION_GAP)
}

fn empty_command_line(message: &str, row_width: u16, bg: Color) -> Line<'static> {
    Line::from(Span::styled(
        pad_to_width(message.to_string(), row_width),
        Style::default().fg(subtle_color()).bg(bg),
    ))
}
