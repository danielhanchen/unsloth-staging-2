// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget, Wrap},
};

use crate::{
    session::{SessionListItem, relative_time},
    state::SessionsOverlay,
};

use super::super::{
    path::format_path,
    text::width::truncate_to_width_with_ellipsis,
    theme::{error_color, info_color, modal_bg, subtle_color, text_color},
};
use super::shell::{
    FamilyFrame, RowFocus, family_layout, render_editor, render_family_frame, render_message,
    render_rows, row_line,
};

const SESSIONS_DIALOG_WIDTH: u16 = 88;
const SESSIONS_MIN_BODY_ROWS: u16 = 6;
const SESSIONS_MAX_BODY_ROWS: u16 = 12;

fn sessions_frame(sessions: &SessionsOverlay) -> FamilyFrame {
    FamilyFrame {
        title: if sessions.all_folders {
            "Sessions · all folders".to_string()
        } else {
            "Sessions".to_string()
        },
        badge: if sessions.loading {
            "Loading".to_string()
        } else if sessions.searching {
            "Searching".to_string()
        } else if sessions.search_query().is_empty() {
            format!("{} saved", sessions.sessions.len())
        } else {
            format!(
                "{} of {}",
                sessions.filtered_sessions().len(),
                sessions.sessions.len()
            )
        },
        width: SESSIONS_DIALOG_WIDTH,
        body_rows: u16::try_from(sessions.sessions.len())
            .unwrap_or(u16::MAX)
            .clamp(SESSIONS_MIN_BODY_ROWS, SESSIONS_MAX_BODY_ROWS),
        band_rows: 2,
        hints: if sessions.details.is_some() {
            vec![("↑↓", "scroll"), ("Esc", "back")]
        } else {
            vec![
                ("↵", "resume"),
                (
                    "Ctrl+A",
                    if sessions.all_folders {
                        "this folder"
                    } else {
                        "all folders"
                    },
                ),
                ("F5", "reload"),
                ("F3", "detail"),
                ("Ctrl+L", "clear"),
                ("Esc", "back"),
            ]
        },
    }
}

pub(super) fn page_rows(sessions: &SessionsOverlay, area: Rect) -> usize {
    family_layout(&sessions_frame(sessions), area)
        .map_or(0, |layout| usize::from(layout.body.height))
}

pub(super) fn render_sessions_overlay(
    sessions: &SessionsOverlay,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    let Some(layout) = render_family_frame(&sessions_frame(sessions), area, buf) else {
        return;
    };
    render_editor(
        &sessions.filter,
        layout.search,
        sessions.details.is_none(),
        cursor_visible,
        Some("Search titles and conversations"),
        buf,
    );

    let selected = sessions.selected_session();
    if let (Some(scroll), Some(session)) = (sessions.details, &selected) {
        render_details(
            session,
            sessions.is_current(session),
            scroll,
            layout.body,
            buf,
        );
    } else {
        render_body(sessions, layout.body, buf);
    }
    render_band(sessions, selected.as_ref(), layout.band, buf);
}

fn render_body(sessions: &SessionsOverlay, area: Rect, buf: &mut Buffer) {
    if sessions.loading {
        render_message("Loading sessions...", subtle_color(), area, buf);
        return;
    }
    if let Some(error) = &sessions.error {
        render_message(&format!("{error} F5 retries."), error_color(), area, buf);
        return;
    }
    if sessions.sessions.is_empty() {
        render_message("No saved sessions.", subtle_color(), area, buf);
        return;
    }
    let filtered = sessions.filtered_sessions();
    if filtered.is_empty() {
        let message = if sessions.searching {
            "Searching conversations..."
        } else {
            "No matches. Ctrl+L clears search."
        };
        render_message(message, subtle_color(), area, buf);
        return;
    }
    let now = chrono::Utc::now();
    let row_width = area.width.saturating_sub(2);
    let lines = filtered
        .iter()
        .map(|session| {
            session_line(
                session,
                sessions.is_current(session),
                sessions.all_folders,
                now,
                row_width,
            )
        })
        .collect();
    render_rows(
        lines,
        Some(sessions.selected),
        sessions.list_start(usize::from(area.height)),
        RowFocus::Focused,
        area,
        buf,
    );
}

fn session_line(
    session: &SessionListItem,
    current: bool,
    show_folder: bool,
    now: chrono::DateTime<chrono::Utc>,
    width: u16,
) -> Line<'static> {
    let mut right = Vec::new();
    if current {
        right.push(Span::styled(
            "current · ",
            Style::default().fg(info_color()).bg(modal_bg()),
        ));
    }
    // The band below names the full folder; the row only tells projects apart.
    if show_folder && let Some(folder) = session.cwd.as_deref().and_then(std::path::Path::file_name)
    {
        right.push(Span::styled(
            format!("{} · ", folder.to_string_lossy()),
            Style::default().fg(subtle_color()).bg(modal_bg()),
        ));
    }
    right.push(Span::styled(
        relative_time(now, session.updated_at),
        Style::default().fg(subtle_color()).bg(modal_bg()),
    ));
    row_line(
        vec![Span::styled(
            session.title.clone(),
            Style::default().fg(text_color()).bg(modal_bg()),
        )],
        right,
        width,
    )
}

/// Uses only the listing projection; history is never read here.
fn render_band(
    sessions: &SessionsOverlay,
    selected: Option<&SessionListItem>,
    area: Rect,
    buf: &mut Buffer,
) {
    if area.is_empty() {
        return;
    }
    let mut lines = Vec::new();
    if let Some(notice) = &sessions.notice {
        lines.push(Line::from(Span::styled(
            notice.clone(),
            Style::default().fg(info_color()).bg(modal_bg()),
        )));
    } else if let Some(session) = selected {
        lines.push(Line::from(Span::styled(
            session_summary(session, usize::from(area.width)),
            Style::default().fg(subtle_color()).bg(modal_bg()),
        )));
    }
    if let Some(session) = selected
        && lines.len() < usize::from(area.height)
    {
        let identity = sessions.excerpt(&session.id).map_or_else(
            || {
                vec![Span::styled(
                    format!("Session ID {}", session.id),
                    Style::default().fg(text_color()).bg(modal_bg()),
                )]
            },
            |excerpt| excerpt_spans(excerpt, &sessions.search_query()),
        );
        lines.push(row_line(
            identity,
            if sessions.details.is_none() {
                vec![Span::styled(
                    "F3 full detail",
                    Style::default().fg(subtle_color()).bg(modal_bg()),
                )]
            } else {
                Vec::new()
            },
            area.width,
        ));
    }
    Paragraph::new(lines).render(area, buf);
}

fn excerpt_spans(excerpt: &str, query: &str) -> Vec<Span<'static>> {
    let plain = Style::default().fg(info_color()).bg(modal_bg());
    if excerpt.is_empty() {
        return Vec::new();
    }
    let emphasis = plain.add_modifier(Modifier::BOLD | Modifier::UNDERLINED);
    // Folding keeps byte offsets, so ranges found in the folded copy slice the excerpt.
    let folded = mimir_memory::fold(excerpt);
    let mut marked = vec![false; excerpt.len()];
    for term in mimir_memory::search_terms(query) {
        for (start, _) in folded.match_indices(term.as_str()) {
            marked[start..start + term.len()].fill(true);
        }
    }
    let mut spans = Vec::new();
    let mut start = 0;
    for index in excerpt
        .char_indices()
        .map(|(index, _)| index)
        .skip(1)
        .chain([excerpt.len()])
    {
        if index == excerpt.len() || marked[index] != marked[start] {
            let style = if marked[start] { emphasis } else { plain };
            spans.push(Span::styled(excerpt[start..index].to_string(), style));
            start = index;
        }
    }
    spans
}

fn session_summary(session: &SessionListItem, width: usize) -> String {
    let messages = format!(
        "{} message{}",
        session.message_count,
        if session.message_count == 1 { "" } else { "s" }
    );
    let model = session.model.clone();
    let fixed = model
        .as_ref()
        .map_or(0, |model| model.as_str().cell_width() + 3)
        + messages.as_str().cell_width()
        + 3;
    let parts = session
        .cwd
        .as_ref()
        .map(|cwd| format_path(cwd, width.saturating_sub(usize::from(fixed)).max(8)))
        .into_iter()
        .chain(model)
        .chain(std::iter::once(messages))
        .collect::<Vec<_>>();
    truncate_to_width_with_ellipsis(&parts.join(" · "), width)
}

fn render_details(
    session: &SessionListItem,
    current: bool,
    scroll: u16,
    area: Rect,
    buf: &mut Buffer,
) {
    let mut fields = vec![
        (
            "Title",
            truncate_to_width_with_ellipsis(
                &session
                    .title
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" "),
                usize::from(area.width.saturating_sub(12)),
            ),
        ),
        ("Session ID", session.id.clone()),
    ];
    if let Some(cwd) = &session.cwd {
        fields.push(("Directory", cwd.display().to_string()));
    }
    if let Some(model) = &session.model {
        fields.push(("Model", model.clone()));
    }
    fields.push(("Messages", session.message_count.to_string()));
    if let Some(tokens) = session.last_request_tokens {
        fields.push((
            "Context",
            format!(
                "{} tokens at last request",
                crate::ui::status::compact_tokens(tokens)
            ),
        ));
    }
    fields.push(("Created", session.created_at.to_rfc3339()));
    fields.push(("Updated", session.updated_at.to_rfc3339()));
    if let Some(path) = &session.path {
        fields.push(("File", path.display().to_string()));
    }
    if current {
        fields.push(("State", "Open in this window".to_string()));
    }
    let lines = fields
        .into_iter()
        .map(|(label, value)| {
            Line::from(vec![
                Span::styled(
                    format!("{label:<12}"),
                    Style::default().fg(subtle_color()).bg(modal_bg()),
                ),
                Span::styled(value, Style::default().fg(text_color()).bg(modal_bg())),
            ])
        })
        .collect::<Vec<_>>();
    Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .scroll((scroll, 0))
        .render(area, buf);
}
