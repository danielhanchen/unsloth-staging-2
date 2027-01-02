// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::app::App;
use crate::ui::theme::{app_bg, muted_color, subtle_color, text_color, warning_color};

const SEPARATOR: &str = " | ";

#[derive(Clone, Copy)]
struct HelpItem {
    key: &'static str,
    description: &'static str,
}

const SEND: HelpItem = HelpItem {
    key: "Enter",
    description: "send",
};
const STEER: HelpItem = HelpItem {
    key: "Enter",
    description: "steer",
};
const QUEUE: HelpItem = HelpItem {
    key: "Tab",
    description: "queue",
};
const MODE: HelpItem = HelpItem {
    key: "Shift+Tab",
    description: "mode",
};
const INTERRUPT: HelpItem = HelpItem {
    key: "Esc",
    description: "interrupt",
};
const DETAILS: HelpItem = HelpItem {
    key: "Ctrl+O",
    description: "details",
};
const WARNINGS_VIEW: [HelpItem; 3] = [
    HelpItem {
        key: "Esc",
        description: "back",
    },
    HelpItem {
        key: "←/→",
        description: "warning",
    },
    HelpItem {
        key: "↑/↓",
        description: "scroll",
    },
];

pub(in crate::ui) fn render_composer_help(app: &App, area: Rect, buf: &mut Buffer) {
    if area.is_empty() {
        return;
    }

    buf.set_style(area, Style::default().bg(app_bg()));
    let viewing_warnings = matches!(app.state.view.overlay, crate::state::Overlay::Warnings(_));
    let notice = (!viewing_warnings)
        .then(|| warnings_notice(app.state.view.warnings.len(), area))
        .flatten();
    let help_width = notice
        .as_ref()
        .map_or(area.width, |(notice, _)| notice.x - area.x - 1);
    let mut line = if app.state.view.quit_armed {
        quit_hint_line()
    } else if viewing_warnings {
        item_line(&WARNINGS_VIEW, help_width)
    } else if app.session_navigation_label().is_some() {
        item_line(
            &[HelpItem {
                key: "Esc",
                description: "cancel open",
            }],
            help_width,
        )
    } else {
        help_line(
            app.composer_steers_active_request(),
            app.is_compressing_context(),
            help_width,
        )
    };
    if app.state.view.overlay.is_open() {
        for span in &mut line.spans {
            span.style = span
                .style
                .fg(subtle_color())
                .remove_modifier(Modifier::BOLD);
        }
    }
    Paragraph::new(line).render(
        Rect {
            width: help_width,
            ..area
        },
        buf,
    );
    if let Some((notice, line)) = notice {
        Paragraph::new(line).render(notice, buf);
    }
}

pub(in crate::ui) fn warnings_notice_area(count: usize, area: Rect) -> Option<Rect> {
    warnings_notice(count, area).map(|(notice, _)| notice)
}

/// One cell always separates the notice from the help.
fn warnings_notice(count: usize, area: Rect) -> Option<(Rect, Line<'static>)> {
    if count == 0 || area.is_empty() {
        return None;
    }
    let count_style = Style::default().fg(warning_color()).bg(app_bg());
    let key_style = Style::default().fg(muted_color()).bg(app_bg());
    let noun = if count == 1 { "warning" } else { "warnings" };
    let line = [
        vec![
            Span::styled(format!("⚠ {count} {noun}"), count_style),
            Span::styled(" · F2", key_style),
        ],
        vec![
            Span::styled(format!("⚠ {count}"), count_style),
            Span::styled(" · F2", key_style),
        ],
        vec![Span::styled(format!("⚠ {count}"), count_style)],
    ]
    .into_iter()
    .map(Line::from)
    .find(|line| line.width() < usize::from(area.width))?;
    let width = u16::try_from(line.width()).ok()?;
    let notice = Rect::new(area.right() - width, area.y, width, 1);
    Some((notice, line))
}

/// Shown after a first Ctrl+C, until any other input disarms quit.
fn quit_hint_line() -> Line<'static> {
    Line::from(vec![
        Span::styled(
            "Ctrl+C",
            Style::default()
                .fg(text_color())
                .bg(app_bg())
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            " again to quit",
            Style::default().fg(subtle_color()).bg(app_bg()),
        ),
    ])
}

fn help_line(steers: bool, compressing: bool, width: u16) -> Line<'static> {
    let items: &[HelpItem] = if compressing {
        &[INTERRUPT]
    } else if steers {
        &[INTERRUPT, STEER, QUEUE, DETAILS]
    } else {
        &[SEND, MODE, DETAILS]
    };
    item_line(items, width)
}

fn item_line(items: &[HelpItem], width: u16) -> Line<'static> {
    let mut spans = Vec::new();
    let mut used = 0;
    let description_style = Style::default().fg(subtle_color()).bg(app_bg());
    for item in items {
        let separator_width = if spans.is_empty() {
            0
        } else {
            SEPARATOR.cell_width()
        };
        let item_width = item.key.cell_width() + 2 + item.description.cell_width();
        if used + separator_width + item_width > width {
            continue;
        }
        used += separator_width + item_width;
        if !spans.is_empty() {
            spans.push(Span::styled(SEPARATOR, description_style));
        }
        spans.push(Span::styled(
            item.key,
            Style::default()
                .fg(text_color())
                .bg(app_bg())
                .add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::styled(": ", description_style));
        spans.push(Span::styled(item.description, description_style));
    }
    Line::from(spans)
}
