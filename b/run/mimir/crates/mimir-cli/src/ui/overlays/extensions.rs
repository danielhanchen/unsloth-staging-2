// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::shell::{
    DIALOG_SELECTION_SYMBOL, justify_between, key_hints, render_divider, render_modal_frame,
    render_selectable_list, selectable_row_width,
};
use crate::ui::{
    layout::centered_rect,
    path::format_path,
    text::{
        width::truncate_to_width_with_ellipsis,
        wrap::{WrapOptions, adaptive_wrap_line},
    },
    theme,
};
use crate::{
    extensions::{ExtensionDetail, ExtensionEntry, ExtensionTab},
    state::{ExtensionPage, ExtensionsOverlay},
};
use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::{Constraint, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget, Wrap},
};

pub(super) fn render(
    manager: &ExtensionsOverlay,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    let height = if matches!(manager.page, ExtensionPage::List) {
        u16::try_from(manager.entries().len().clamp(3, 10)).unwrap_or(10) + 8
    } else {
        26
    };
    let modal = centered_rect(area, 94, height);
    let inner = render_modal_frame(modal, buf);
    if inner.is_empty() {
        return;
    }
    let [tabs, divider, search, separator, body, message, footer] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Min(0),
        Constraint::Length(1),
        Constraint::Length(1),
    ])
    .areas(inner);
    render_tabs(manager, tabs, buf);
    for line in [divider, separator] {
        render_divider(line, buf);
    }
    let scope = format!("{} ▾ [s]", manager.scope.label());
    let scope_width = scope.cell_width().min(search.width / 2);
    let [filter, scope_area] =
        Layout::horizontal([Constraint::Min(0), Constraint::Length(scope_width)]).areas(search);
    if manager.searching {
        render_text_editor(&manager.search, filter, cursor_visible, buf);
    } else {
        let label = if manager.search.is_empty() {
            "/ to search".into()
        } else {
            format!("/ {}", manager.search.text())
        };
        Paragraph::new(label)
            .style(Style::default().fg(theme::subtle_color()))
            .render(filter, buf);
    }
    Paragraph::new(scope)
        .style(Style::default().fg(theme::subtle_color()))
        .render(scope_area, buf);
    render_page(manager, body, cursor_visible, buf);
    let notice = manager
        .error
        .as_deref()
        .or(manager.message.as_deref())
        .unwrap_or("");
    let notice = if manager.request_id.is_some() {
        "Working… · Esc backs out without cancelling accepted work"
    } else if notice.is_empty() && matches!(manager.page, ExtensionPage::Editor { .. }) {
        "Save persists; Apply changes the live session when idle"
    } else {
        notice
    };
    Paragraph::new(notice)
        .style(Style::default().fg(if manager.error.is_some() {
            theme::accent_color()
        } else {
            theme::subtle_color()
        }))
        .render(message, buf);
    let help = match manager.page {
        ExtensionPage::List if inner.width < 65 => {
            "Tab tabs · / search · s scope · ↵ details · Esc close"
        }
        // Skills are created as SKILL.md files, not from here.
        ExtensionPage::List if manager.tab == ExtensionTab::Skills => {
            "Tab tabs · / search · s scope · ↵ details · a Apply · r refresh · Esc close"
        }
        ExtensionPage::List => {
            "Tab tabs · / search · s scope · ↵ details · n add · a Apply · r refresh · Esc close"
        }
        ExtensionPage::Details if manager.tab == ExtensionTab::Mcp => {
            "e Edit · t Toggle · d Remove · n Add · c Reconnect · a Apply/reload · Esc back"
        }
        ExtensionPage::Details if manager.tab == ExtensionTab::Skills => {
            "e Edit · t Toggle · d Remove · a Apply · Esc back"
        }
        ExtensionPage::Details => "e Edit · t Toggle · d Remove · n Add · a Apply · Esc back",
        ExtensionPage::Editor { .. } => "Ctrl-S Save · Esc Cancel",
        ExtensionPage::Report => "↑↓ scroll · a Apply saved changes · Esc back",
        ExtensionPage::Remove { .. } => "y Remove · Esc Cancel",
    };
    Paragraph::new(key_hints(help, Style::default().bg(theme::modal_bg()))).render(footer, buf);
}

fn render_page(manager: &ExtensionsOverlay, body: Rect, cursor_visible: bool, buf: &mut Buffer) {
    match &manager.page {
        ExtensionPage::List => render_list(manager, body, buf),
        ExtensionPage::Details => render_details(manager, body, buf),
        ExtensionPage::Report => {
            Paragraph::new(
                manager
                    .error
                    .as_deref()
                    .or(manager.message.as_deref())
                    .unwrap_or("No result"),
            )
            .wrap(Wrap { trim: false })
            .scroll((manager.scroll, 0))
            .render(body, buf);
        }
        ExtensionPage::Editor {
            edit,
            text,
            discard,
            ..
        } => {
            if *discard {
                Paragraph::new("Discard unsaved changes?\n\n[y] Discard    [Esc] Keep editing")
                    .wrap(Wrap { trim: false })
                    .render(body, buf);
            } else {
                let [help, editor] =
                    Layout::vertical([Constraint::Length(2), Constraint::Min(0)]).areas(body);
                Paragraph::new(edit.help())
                    .style(Style::default().fg(theme::subtle_color()))
                    .wrap(Wrap { trim: false })
                    .render(help, buf);
                render_text_editor(text, editor, cursor_visible, buf);
            }
        }
        ExtensionPage::Remove { name, .. } => {
            Paragraph::new(format!("Remove {name}?\n\nThis deletes the selected source. An inherited definition may become effective again. Plugin private state and configuration are retained.\n\n[y] Confirm removal    [Esc] Cancel"))
                .wrap(Wrap { trim: false }).render(body, buf);
        }
    }
}

fn render_text_editor(
    editor: &crate::state::TextEditor,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    if area.is_empty() {
        return;
    }
    let mut textarea = editor.textarea().clone();
    textarea.set_style(
        Style::default()
            .fg(theme::text_color())
            .bg(theme::modal_bg()),
    );
    textarea.set_cursor_style(if cursor_visible {
        theme::cursor_style()
    } else {
        Style::default()
            .fg(theme::text_color())
            .bg(theme::modal_bg())
    });
    (&textarea).render(area, buf);
}

fn render_tabs(manager: &ExtensionsOverlay, area: Rect, buf: &mut Buffer) {
    let compact = area.width < 48;
    let labels = ExtensionTab::ALL.map(|tab| {
        if compact && tab == ExtensionTab::Mcp {
            "MCP"
        } else {
            tab.label()
        }
    });
    let selected = ExtensionTab::ALL
        .iter()
        .position(|tab| *tab == manager.tab)
        .unwrap_or(0);
    Paragraph::new(super::super::tabs::line(&super::super::tabs::strip(
        labels, selected, area.width,
    )))
    .render(area, buf);
}

fn render_list(manager: &ExtensionsOverlay, area: Rect, buf: &mut Buffer) {
    if manager.inventory.is_none() {
        Paragraph::new(if manager.error.is_some() {
            "Inventory unavailable · r Retry"
        } else {
            "Loading extensions…"
        })
        .render(area, buf);
        return;
    }
    let entries = manager.entries();
    if entries.is_empty() {
        Paragraph::new("No matching extensions · n Add / install · s Change scope")
            .wrap(Wrap { trim: false })
            .render(area, buf);
        return;
    }
    let selected = entries
        .iter()
        .position(|entry| Some(&entry.id) == manager.selected.as_ref());
    let row_width = selectable_row_width(area.width, DIALOG_SELECTION_SYMBOL);
    render_selectable_list(
        entries
            .iter()
            .map(|entry| entry_line(entry, row_width))
            .collect(),
        selected,
        DIALOG_SELECTION_SYMBOL,
        area,
        Style::default()
            .fg(theme::text_color())
            .bg(theme::modal_bg()),
        buf,
    );
}

fn entry_line(entry: &ExtensionEntry, row_width: u16) -> Line<'static> {
    entry_line_with(entry, &one_line(&entry.description), row_width)
}

fn skill_plugin(entry: &ExtensionEntry) -> Option<&str> {
    match &entry.target {
        crate::extensions::ExtensionTarget::Skill { name, .. } => {
            mimir_tools::prompt_context::skill_plugin_label(name)
        }
        _ => None,
    }
}

fn entry_line_with(entry: &ExtensionEntry, description: &str, row_width: u16) -> Line<'static> {
    let (badge, badge_color) = status_badge(entry);
    let width = usize::from(row_width);
    let left_width = width.saturating_sub(usize::from(badge.cell_width()) + 2);
    let source = skill_plugin(entry).map_or_else(String::new, |source| {
        truncate_to_width_with_ellipsis(&format!("  [{source}]"), left_width / 3)
    });
    let name_width = left_width.saturating_sub(usize::from(source.cell_width()));
    let name = truncate_to_width_with_ellipsis(&one_line(&entry.name), name_width);
    let mut used = usize::from(name.cell_width()) + usize::from(source.cell_width());
    let description = if description.is_empty() || used + 5 > left_width {
        String::new()
    } else {
        format!(
            "  {}",
            truncate_to_width_with_ellipsis(description, left_width - used - 2)
        )
    };
    used += usize::from(description.cell_width());
    let right = justify_between(
        "",
        &badge,
        u16::try_from(width.saturating_sub(used)).unwrap_or(u16::MAX),
    );
    Line::from(vec![
        Span::styled(name, Style::default().fg(theme::text_color())),
        Span::styled(source, Style::default().fg(theme::subtle_color())),
        Span::styled(description, Style::default().fg(theme::subtle_color())),
        Span::styled(right, Style::default().fg(badge_color)),
    ])
}

fn status_badge(entry: &ExtensionEntry) -> (String, Color) {
    let status = entry.status.as_str();
    let issues = entry.issue_count();
    if issues > 0 && status != "warning" {
        return (format!("⚠ {issues} · {status}"), theme::warning_color());
    }
    match status {
        "warning" | "invalid" | "failed" | "load failed" | "untrusted" | "inapplicable"
        | "limit exceeded" => (format!("⚠ {status}"), theme::warning_color()),
        "pending apply" | "pending removal" | "retiring" | "connecting" => {
            (format!("◌ {status}"), theme::info_color())
        }
        _ if entry.enabled => (format!("● {status}"), theme::success_color()),
        _ => (format!("○ {status}"), theme::muted_color()),
    }
}

fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn render_details(manager: &ExtensionsOverlay, area: Rect, buf: &mut Buffer) {
    let Some(entry) = manager.selected_entry() else {
        return;
    };
    Paragraph::new(detail_lines(entry, area.width))
        .scroll((manager.scroll, 0))
        .render(area, buf);
}

fn detail_lines(entry: &ExtensionEntry, width: u16) -> Vec<Line<'static>> {
    let mut heading = entry_line_with(entry, "", width);
    heading.spans[0].style = heading.spans[0].style.add_modifier(Modifier::BOLD);
    let mut lines = vec![heading];
    let wrap = |line: Line<'static>, indent: usize| {
        adaptive_wrap_line(
            &line,
            &WrapOptions::new(usize::from(width)).subsequent_indent(" ".repeat(indent)),
        )
    };
    let repeated = entry.details.iter().any(
        |detail| matches!(detail, ExtensionDetail::Field(_, value) if *value == entry.description),
    );
    if !entry.description.is_empty() && !repeated {
        lines.extend(wrap(
            Line::styled(
                entry.description.clone(),
                Style::default().fg(theme::subtle_color()),
            ),
            0,
        ));
    }
    lines.push(Line::default());

    let scope = if entry.editable {
        entry.scope.label().to_owned()
    } else {
        format!("{} · read-only", entry.scope.label())
    };
    let scope = ExtensionDetail::Field("Scope", scope);
    let details = std::iter::once(&scope).chain(&entry.details);
    let identity = match &entry.target {
        crate::extensions::ExtensionTarget::Skill { name, .. } if skill_plugin(entry).is_some() => {
            Some(ExtensionDetail::Field("Id", name.clone()))
        }
        _ => None,
    };
    let details = details.chain(identity.iter());
    let label_width = details
        .clone()
        .filter_map(|detail| match detail {
            ExtensionDetail::Field(label, _) | ExtensionDetail::Path(label, _) => {
                Some(usize::from(label.cell_width()))
            }
            ExtensionDetail::Issue(_) => None,
        })
        .max()
        .unwrap_or(0)
        + 2;
    let value_width = usize::from(width).saturating_sub(label_width);
    let mut issues = Vec::new();
    for detail in details {
        let (label, value) = match detail {
            ExtensionDetail::Field(label, value) => (label, value.clone()),
            ExtensionDetail::Path(label, path) => (label, format_path(path, value_width)),
            ExtensionDetail::Issue(message) => {
                issues.push(message);
                continue;
            }
        };
        let line = Line::from(vec![
            Span::styled(
                format!("{label:<label_width$}"),
                Style::default().fg(theme::subtle_color()),
            ),
            Span::styled(value, Style::default().fg(theme::text_color())),
        ]);
        lines.extend(wrap(line, label_width));
    }

    let issue_style = Style::default().fg(theme::error_color());
    if !issues.is_empty() {
        lines.push(Line::default());
    }
    for message in issues {
        lines.extend(wrap(
            Line::from(vec![
                Span::styled("⚠ ", issue_style),
                Span::styled(one_line(message), issue_style),
            ]),
            2,
        ));
    }
    lines
}
