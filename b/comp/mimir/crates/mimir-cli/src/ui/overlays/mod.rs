// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod agents;
mod commands;
mod extensions;
mod login;
mod model;
mod sessions;

mod settings;
mod shell;
pub(crate) use model::model_details_available;
pub(crate) use shell::dialog_too_small;
pub(super) use shell::{key_hints, render_modal_frame, selected_line};
mod stats;
mod tree;

use ratatui::{buffer::Buffer, layout::Rect, style::Color};

// Ratatui has no alpha channel, so the backdrop is blended over rendered cells.
const DIALOG_BACKDROP_ALPHA: u16 = 150;
const OPAQUE_ALPHA: u16 = 255;

use crate::state::Overlay;

pub(super) use commands::command_menu_height;

pub(super) fn render_inline_command_menu(
    overlay: &Overlay,
    inline_menu: Option<Rect>,
    buf: &mut Buffer,
) {
    if let Overlay::CommandMenu(commands) = overlay {
        commands::render_command_menu(commands, inline_menu, buf);
    }
}

pub(super) fn render_dialog(
    overlay: &Overlay,
    area: Rect,
    inline_menu: Option<Rect>,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    match overlay {
        // Warnings draw in place of the composer.
        Overlay::None | Overlay::Warnings(_) => {}
        Overlay::CommandMenu(commands) => {
            commands::render_command_menu(commands, inline_menu, buf);
        }
        Overlay::Commands(commands) => {
            commands::render_command_palette(commands, area, cursor_visible, buf);
        }
        Overlay::Model(model) => model::render_model_overlay(model, area, cursor_visible, buf),
        Overlay::Settings(settings) => settings::render_settings_overlay(settings, area, buf),
        Overlay::Sessions(sessions) => {
            sessions::render_sessions_overlay(sessions, area, cursor_visible, buf);
        }
        Overlay::Stats(stats_overlay) => stats::render(stats_overlay, area, buf),
        Overlay::Extensions(extensions) => {
            extensions::render(extensions, area, cursor_visible, buf);
        }
        Overlay::Tree(tree) => tree::render_tree_overlay(tree, area, buf),
        Overlay::Agents(agent_overlay) => {
            agents::render(agent_overlay, area, cursor_visible, buf);
        }
    }
}

pub(crate) fn dialog_page_rows(overlay: &Overlay, area: Rect) -> usize {
    match overlay {
        Overlay::Commands(commands) => commands::page_rows(commands, area),
        Overlay::Model(model) => model::page_rows(model, area),
        Overlay::Sessions(sessions) => sessions::page_rows(sessions, area),
        _ => 0,
    }
}

pub(super) fn render_dialog_backdrop(area: Rect, buf: &mut Buffer) {
    for y in area.top()..area.bottom() {
        for x in area.left()..area.right() {
            let cell = &mut buf[(x, y)];
            cell.fg = composite_over_black(cell.fg);
            cell.bg = composite_over_black(cell.bg);
            cell.underline_color = composite_over_black(cell.underline_color);
        }
    }
}

fn composite_over_black(color: Color) -> Color {
    match color {
        Color::Rgb(red, green, blue) => Color::Rgb(
            composite_channel(red),
            composite_channel(green),
            composite_channel(blue),
        ),
        color => color,
    }
}

fn composite_channel(channel: u8) -> u8 {
    let retained_alpha = OPAQUE_ALPHA - DIALOG_BACKDROP_ALPHA;
    let composited = (u16::from(channel) * retained_alpha + OPAQUE_ALPHA / 2) / OPAQUE_ALPHA;
    u8::try_from(composited).expect("composited color channel stays in u8 range")
}
