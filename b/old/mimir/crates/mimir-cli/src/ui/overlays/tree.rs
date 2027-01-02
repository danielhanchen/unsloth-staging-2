// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::ops::Range;

use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::state::TreeOverlay;

use super::super::{
    layout::pad_to_width,
    text::width::truncate_to_width_with_ellipsis,
    theme::{
        accent_color, info_color, info_highlight_color, link_color, modal_bg, subtle_color,
        success_color, text_color, warning_color,
    },
};
use super::shell::{
    DialogLayout, dialog_layout, empty_list_line, key_hints, render_dialog_header,
    render_modal_frame, render_selectable_list,
};
const TREE_HEADER_LABEL: &str = "Session Tree";
pub(super) fn render_tree_overlay(tree: &TreeOverlay, area: Rect, buf: &mut Buffer) {
    let layout = tree_dialog_layout(tree, area);
    render_modal_frame(layout.modal, buf);

    render_dialog_header(TREE_HEADER_LABEL, layout.header, buf);
    render_tree_list(tree, layout.list, buf);
    render_tree_panel(tree, layout.input, buf);
    render_footer(tree, layout.footer, buf);
}

fn tree_dialog_layout(tree: &TreeOverlay, area: Rect) -> DialogLayout {
    let width = area
        .width
        .saturating_sub(8)
        .clamp(44, tree.mode.dialog_max_width())
        .min(area.width);
    let available_rows = area.height.saturating_sub(7).max(1);
    let content_rows = u16::try_from(tree.dialog_content_rows()).unwrap_or(u16::MAX);
    let visible_rows = content_rows.clamp(3, 18).min(available_rows);
    let height = visible_rows.saturating_add(7).min(area.height);
    dialog_layout(area, width, height, visible_rows)
}

fn render_tree_list(tree: &TreeOverlay, area: Rect, buf: &mut Buffer) {
    if tree.mode.shows_actions() {
        render_tree_actions(tree, area, buf);
        return;
    }

    let lines = if tree.is_loading() {
        vec![empty_list_line("Loading session tree...", area.width)]
    } else if tree.visible_len() == 0 {
        let message = if tree.search.is_empty() {
            "No entries in this session"
        } else {
            "No rows match this search"
        };
        vec![empty_list_line(message, area.width)]
    } else {
        let window = tree_visible_window(tree.selected, tree.visible_len(), area.height);
        window
            .clone()
            .filter_map(|index| {
                tree.visible_row(index)
                    .map(|row| tree_row_line(tree, index, row, area.width))
            })
            .collect::<Vec<_>>()
    };

    render_selectable_list(
        lines,
        selected_tree_row(tree, area.height),
        "",
        area,
        Style::default().fg(text_color()).bg(modal_bg()),
        buf,
    );
}

fn render_tree_actions(tree: &TreeOverlay, area: Rect, buf: &mut Buffer) {
    let lines = TreeOverlay::actions()
        .iter()
        .enumerate()
        .map(|(index, action)| {
            let marker = if index == tree.action_selected {
                "›"
            } else {
                " "
            };
            let line = format!("{marker} {}  {}", action.label(), action.description());
            Line::from(Span::styled(
                pad_to_width(
                    truncate_to_width_with_ellipsis(&line, usize::from(area.width)),
                    area.width,
                ),
                Style::default().fg(text_color()).bg(modal_bg()),
            ))
        })
        .collect::<Vec<_>>();
    render_selectable_list(
        lines,
        Some(tree.action_selected),
        "",
        area,
        Style::default().fg(text_color()).bg(modal_bg()),
        buf,
    );
}

fn selected_tree_row(tree: &TreeOverlay, visible_height: u16) -> Option<usize> {
    if tree.is_loading() || tree.visible_len() == 0 {
        return None;
    }
    let window = tree_visible_window(tree.selected, tree.visible_len(), visible_height);
    Some(tree.selected.saturating_sub(window.start))
}

fn tree_visible_window(selected: usize, len: usize, visible_height: u16) -> Range<usize> {
    if len == 0 || visible_height == 0 {
        return 0..0;
    }
    let visible_height = usize::from(visible_height).min(len);
    let half = visible_height / 2;
    let start = selected
        .saturating_sub(half)
        .min(len.saturating_sub(visible_height));
    start..start.saturating_add(visible_height)
}

fn render_tree_panel(tree: &TreeOverlay, area: Rect, buf: &mut Buffer) {
    buf.set_style(area, Style::default().fg(text_color()).bg(modal_bg()));
    let text = tree.panel_text();
    Paragraph::new(Span::styled(
        truncate_to_width_with_ellipsis(&text, usize::from(area.width)),
        Style::default().fg(subtle_color()).bg(modal_bg()),
    ))
    .render(area, buf);
}

fn render_footer(tree: &TreeOverlay, area: Rect, buf: &mut Buffer) {
    let help = if tree.is_loading() {
        "loading"
    } else {
        tree.mode.help()
    };
    Paragraph::new(key_hints(help, Style::default().bg(modal_bg())))
        .wrap(ratatui::widgets::Wrap { trim: false })
        .render(area, buf);
}

fn tree_row_line(
    tree: &TreeOverlay,
    visible_index: usize,
    row: &mimir_memory::SessionTreeRow,
    row_width: u16,
) -> Line<'static> {
    let mut spans = Vec::new();
    let mut used_width = 0usize;
    push_span(
        &mut spans,
        selected_marker(tree, visible_index),
        Style::default().fg(subtle_color()).bg(modal_bg()),
        &mut used_width,
    );
    push_span(
        &mut spans,
        " ",
        Style::default().fg(subtle_color()).bg(modal_bg()),
        &mut used_width,
    );

    push_span(
        &mut spans,
        tree.visible_prefix(visible_index),
        Style::default().fg(subtle_color()).bg(modal_bg()),
        &mut used_width,
    );
    push_span(
        &mut spans,
        row_label(tree, row),
        Style::default()
            .fg(kind_color(row.content.kind()))
            .bg(modal_bg())
            .add_modifier(Modifier::BOLD),
        &mut used_width,
    );
    push_span(
        &mut spans,
        " ",
        Style::default().fg(subtle_color()).bg(modal_bg()),
        &mut used_width,
    );

    let remaining = usize::from(row_width).saturating_sub(used_width);

    if tree.selected == visible_index && used_width >= usize::from(row_width) {
        let prefix = "… ";
        let label = row_label(tree, row);
        let reserved = prefix.len().saturating_add(label.len()).saturating_add(1);
        let body_width = usize::from(row_width).saturating_sub(reserved);
        let body = right_biased_text(&row_display_text(row), body_width);
        return Line::from(vec![
            Span::styled(prefix, Style::default().fg(subtle_color()).bg(modal_bg())),
            Span::styled(
                label,
                Style::default()
                    .fg(kind_color(row.content.kind()))
                    .bg(modal_bg())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(" ", Style::default().bg(modal_bg())),
            Span::styled(body, Style::default().fg(text_color()).bg(modal_bg())),
        ]);
    }
    let snippet = truncate_to_width_with_ellipsis(&row_display_text(row), remaining);
    push_span(
        &mut spans,
        snippet,
        Style::default().fg(text_color()).bg(modal_bg()),
        &mut used_width,
    );
    if used_width < usize::from(row_width) {
        push_span(
            &mut spans,
            " ".repeat(usize::from(row_width) - used_width),
            Style::default().fg(text_color()).bg(modal_bg()),
            &mut used_width,
        );
    }
    Line::from(spans)
}
fn right_biased_text(text: &str, max_width: usize) -> String {
    if usize::from(text.cell_width()) <= max_width {
        return text.to_string();
    }
    if max_width <= 3 {
        return ".".repeat(max_width);
    }
    let tail_width = max_width - 3;
    let mut tail = String::new();
    let mut width = 0usize;
    for character in text.chars().rev() {
        let character = character.to_string();
        let character_width = usize::from(character.as_str().cell_width());
        if width.saturating_add(character_width) > tail_width {
            break;
        }
        tail.insert_str(0, &character);
        width = width.saturating_add(character_width);
    }
    format!("...{tail}")
}

fn row_display_text(row: &mimir_memory::SessionTreeRow) -> String {
    let mimir_memory::SessionTreeRowContent::Tool { invocations, .. } = &row.content else {
        return row.content.display_text();
    };
    invocations
        .iter()
        .map(tool_invocation_display_text)
        .collect::<Vec<_>>()
        .join(" · ")
}

fn tool_invocation_display_text(invocation: &mimir_memory::SessionTreeToolInvocation) -> String {
    let Some(object) = invocation.arguments.as_object() else {
        return invocation.name.clone();
    };
    let preferred = ["command", "path", "file_path", "query", "pattern", "url"]
        .into_iter()
        .find_map(|key| object.get(key).and_then(serde_json::Value::as_str));
    if let Some(value) = preferred {
        return value.split_whitespace().collect::<Vec<_>>().join(" ");
    }
    let summary = object
        .iter()
        .take(2)
        .map(|(key, value)| {
            let value = value
                .as_str()
                .map_or_else(|| value.to_string(), str::to_string);
            format!("{key}={value}")
        })
        .collect::<Vec<_>>()
        .join(" · ");
    if summary.is_empty() {
        invocation.name.clone()
    } else {
        summary
    }
}

fn push_span(
    spans: &mut Vec<Span<'static>>,
    content: impl Into<String>,
    style: Style,
    used_width: &mut usize,
) {
    let content = content.into();
    *used_width += usize::from(content.as_str().cell_width());
    spans.push(Span::styled(content, style));
}

fn selected_marker(tree: &TreeOverlay, visible_index: usize) -> &'static str {
    if tree.selected == visible_index {
        "›"
    } else {
        " "
    }
}

fn row_label(_tree: &TreeOverlay, row: &mimir_memory::SessionTreeRow) -> String {
    match &row.content {
        mimir_memory::SessionTreeRowContent::User { .. } => "user:".to_string(),
        mimir_memory::SessionTreeRowContent::Assistant { is_error, .. } => {
            if *is_error { "[error]:" } else { "assistant:" }.to_string()
        }
        mimir_memory::SessionTreeRowContent::Tool {
            invocations,
            pending,
        } => {
            let name = if invocations.len() == 1 {
                invocations[0].name.clone()
            } else {
                format!("{} tools", invocations.len())
            };
            if *pending {
                format!("[{name}…]:")
            } else {
                format!("[{name}]:")
            }
        }
        mimir_memory::SessionTreeRowContent::System { .. } => "[system]:".to_string(),
        mimir_memory::SessionTreeRowContent::Compaction { .. } => "[compact]:".to_string(),
        mimir_memory::SessionTreeRowContent::BranchSummary { .. } => {
            "[branch summary]:".to_string()
        }
    }
}

fn kind_color(kind: mimir_memory::SessionTreeRowKind) -> Color {
    match kind {
        mimir_memory::SessionTreeRowKind::User => success_color(),
        mimir_memory::SessionTreeRowKind::Assistant => info_highlight_color(),
        mimir_memory::SessionTreeRowKind::Tool => link_color(),
        mimir_memory::SessionTreeRowKind::System => warning_color(),
        mimir_memory::SessionTreeRowKind::Compaction => info_color(),
        mimir_memory::SessionTreeRowKind::BranchSummary => accent_color(),
    }
}
