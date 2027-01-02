// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use ratatui::{
    style::{Modifier, Style},
    text::{Line, Span},
};

use crate::ui::{hyperlink::LinkedLine, text::wrap::WrapOptions, theme};

// Deliberately short: composer and session bindings from app/ui_action.rs.
const BINDINGS: [(&str, &str); 12] = [
    ("Shift+Tab", "Chat and Plan"),
    ("Ctrl+K", "Commands"),
    ("@", "Add file"),
    ("!", "Shell mode"),
    ("Enter", "Send / steer"),
    ("Ctrl+J", "New line"),
    ("Ctrl+U", "Clear draft"),
    ("Ctrl+P", "View plan"),
    ("Ctrl+T", "Expand response"),
    ("Tab", "Queue next turn"),
    ("Shift+Left", "Edit queued"),
    ("Esc", "Interrupt/send"),
];
const MAX_WIDTH: usize = 64;
const COLUMN_GAP: usize = 3;
const MIN_COLUMN_WIDTH: usize = 26;

pub(super) fn lines(width: u16) -> Vec<LinkedLine> {
    let width = usize::from(width).min(MAX_WIDTH);
    let inner = width.saturating_sub(4).max(1);
    let columns = if inner >= MIN_COLUMN_WIDTH * 2 + COLUMN_GAP {
        2
    } else {
        1
    };
    let column_width = (inner - COLUMN_GAP * (columns - 1)) / columns;
    let rows = BINDINGS.len().div_ceil(columns);
    let mut content = vec![
        LinkedLine::from(Line::from(Span::styled(
            "⌨\u{fe0e} Keymaps",
            theme::body_style().add_modifier(Modifier::BOLD),
        )))
        .truncate(inner),
        LinkedLine::default(),
    ];
    for row in 0..rows {
        let mut spans = Vec::new();
        for column in 0..columns {
            let Some(&(key, description)) = BINDINGS.get(column * rows + row) else {
                continue;
            };
            let entry = Line::from(vec![
                Span::styled(key, Style::default().fg(theme::accent_color())),
                Span::raw(" ".repeat(9usize.saturating_sub(key.len()) + 2)),
                Span::styled(description, theme::muted_style()),
            ]);
            let used = entry.width();
            spans.extend(entry.spans);
            if column + 1 < columns {
                spans.push(Span::raw(
                    " ".repeat(column_width.saturating_sub(used) + COLUMN_GAP),
                ));
            }
        }
        content.extend(LinkedLine::from(Line::from(spans)).wrap(&WrapOptions::new(inner)));
    }
    if width < 5 {
        return content.into_iter().map(|row| row.truncate(width)).collect();
    }
    let border = Style::default().fg(theme::border_color());
    let rule = "─".repeat(width - 2);
    let mut framed = vec![Line::from(Span::styled(format!("╭{rule}╮"), border)).into()];
    for mut row in content {
        let padding = " ".repeat(inner.saturating_sub(row.line.width()));
        row = row.prefix(Span::styled("│ ", border));
        row.line
            .spans
            .push(Span::styled(format!("{padding} │"), border));
        framed.push(row);
    }
    framed.push(Line::from(Span::styled(format!("╰{rule}╯"), border)).into());
    framed
}
