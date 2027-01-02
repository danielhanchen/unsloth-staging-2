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

use crate::state::{
    ModelChoice, ModelFocus, ModelNotice, ModelOverlay, ModelPhase, ProviderKey, ProviderRow,
    ProviderStatus,
};

use super::super::theme::{
    accent_color, error_color, info_color, modal_bg, modal_border_style, muted_color, subtle_color,
    success_color, text_color, warning_color,
};
use super::login;
use super::shell::{
    FamilyFrame, RowFocus, family_layout, render_editor, render_family_frame, render_message,
    render_rows, row_line,
};

const MODEL_DIALOG_WIDTH: u16 = 104;
const MODEL_MIN_BODY_ROWS: u16 = 6;
const MODEL_MAX_BODY_ROWS: u16 = 16;
const PROVIDER_PANE_MIN: u16 = 24;
const PROVIDER_PANE_MAX: u16 = 32;
const MODEL_PANE_MIN: u16 = 40;

/// Band width decides what F3 adds and must not depend on the footer hints.
fn base_frame(model: &ModelOverlay) -> FamilyFrame {
    let title = match &model.phase {
        ModelPhase::Setup(login) if login.editing.is_some() => {
            format!("Models › Edit {}", login.provider_name())
        }
        ModelPhase::Setup(login) => format!("Models › Connect {}", login.provider_name()),
        ModelPhase::Browse | ModelPhase::Pending { .. } => "Models".to_string(),
    };
    FamilyFrame {
        title,
        badge: if !matches!(model.phase, ModelPhase::Browse) || model.details.is_some() {
            String::new()
        } else if model.show_hidden {
            "F4 hidden shown".to_string()
        } else {
            "F4 hidden off".to_string()
        },
        width: MODEL_DIALOG_WIDTH,
        body_rows: inventory_rows(model),
        band_rows: 2,
        hints: Vec::new(),
    }
}

fn model_frame(model: &ModelOverlay, area: Rect) -> FamilyFrame {
    let mut frame = base_frame(model);
    frame.hints = match &model.phase {
        ModelPhase::Setup(login) => login::setup_hints(login),
        ModelPhase::Pending { .. } => vec![("Esc", "close")],
        ModelPhase::Browse if model.details.is_some() => vec![("↑↓", "scroll"), ("Esc", "back")],
        ModelPhase::Browse => browse_hints(model, model_details_available(model, area)),
    };
    frame
}

pub(crate) fn model_details_available(model: &ModelOverlay, area: Rect) -> bool {
    matches!(model.phase, ModelPhase::Browse)
        && family_layout(&base_frame(model), area).is_some_and(|layout| {
            details::details(model, model.selected_row().as_ref(), layout.band.width).extra
        })
}

pub(super) fn page_rows(model: &ModelOverlay, area: Rect) -> usize {
    let heading = u16::from(model.details.is_none());
    family_layout(&model_frame(model, area), area).map_or(0, |layout| {
        usize::from(layout.body.height.saturating_sub(heading))
    })
}

pub(super) fn render_model_overlay(
    model: &ModelOverlay,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    let Some(layout) = render_family_frame(&model_frame(model, area), area, buf) else {
        return;
    };

    let rows = model.provider_rows();
    let selected_provider = model.selected_provider_index(&rows);
    let selected_row = selected_provider.and_then(|index| rows.get(index));
    let two_panes = has_two_panes(layout.body.width);
    let searching = matches!(model.phase, ModelPhase::Browse) && model.details.is_none();
    let panes = two_panes && searching;
    render_search(
        model,
        selected_row,
        panes,
        searching,
        cursor_visible,
        layout.search,
        buf,
    );

    match &model.phase {
        ModelPhase::Setup(login) => login::render_setup(login, layout.body, cursor_visible, buf),
        _ if model.details.is_some() => details::render(
            details::details(model, selected_row, layout.band.width),
            model.details.unwrap_or(0),
            layout.body,
            buf,
        ),
        _ if two_panes => {
            render_two_panes(model, &rows, selected_provider, layout.body, buf);
            if let Some((below_search, above_band)) = layout.dividers {
                let x = layout.body.x + provider_pane_width(layout.body.width);
                buf[(x, below_search)].set_symbol("┼");
                buf[(x, above_band)].set_symbol("┴");
            }
        }
        _ => render_single_pane(model, &rows, selected_provider, layout.body, buf),
    }
    render_band(model, selected_row, panes, layout.band, buf);
}

/// Body height from the unfiltered inventory, so typing never resizes the dialog.
fn inventory_rows(model: &ModelOverlay) -> u16 {
    let inventory = model.inventory();
    let providers = inventory.providers.len() + 2;
    let models = inventory
        .providers
        .iter()
        .map(|provider| {
            inventory
                .models
                .iter()
                .filter(|choice| choice.provider_id == provider.id)
                .count()
        })
        .max()
        .unwrap_or(0)
        + 1;
    u16::try_from(providers.max(models))
        .unwrap_or(u16::MAX)
        .clamp(MODEL_MIN_BODY_ROWS, MODEL_MAX_BODY_ROWS)
}

fn has_two_panes(body_width: u16) -> bool {
    body_width >= provider_pane_width(body_width) + 2 + MODEL_PANE_MIN
}

fn provider_pane_width(body_width: u16) -> u16 {
    (body_width / 3).clamp(PROVIDER_PANE_MIN, PROVIDER_PANE_MAX)
}

fn browse_hints(model: &ModelOverlay, details: bool) -> Vec<(&'static str, &'static str)> {
    let mut hints = vec![("Tab", "panes")];
    match model.focus {
        ModelFocus::Models => {
            hints.push(("↵", "select"));
            let toggle = if model.inventory().project_controls_visibility {
                "toggle global"
            } else if model
                .selected_model()
                .is_some_and(|choice| model.is_hidden(&choice))
            {
                "unhide"
            } else {
                "hide"
            };
            hints.push(("Ctrl+T", toggle));
        }
        ModelFocus::Providers => {
            hints.push(("↵", "open"));
            if let Some(action) = model.reconfiguration() {
                hints.push(("F6", action.label()));
            }
        }
    }
    hints.extend([("F4", "hidden"), ("F5", "refresh")]);
    if details {
        hints.push(("F3", "detail"));
    }
    hints.extend([("Ctrl+L", "clear"), ("Esc", "back")]);
    hints
}

fn render_search(
    model: &ModelOverlay,
    row: Option<&ProviderRow<'_>>,
    two_panes: bool,
    active: bool,
    cursor_visible: bool,
    area: Rect,
    buf: &mut Buffer,
) {
    let body_width = area.width.saturating_sub(2);
    let editor_width = if two_panes {
        provider_pane_width(body_width) + 1
    } else {
        area.width
    };
    // Name the full count when an empty search leaves providers out of the list.
    let placeholder = if model.hides_providers() {
        format!("Search {} providers", model.inventory().providers.len())
    } else {
        "Provider or model".to_string()
    };
    render_editor(
        &model.query,
        Rect::new(area.x, area.y, editor_width, 1),
        active,
        cursor_visible,
        Some(&placeholder),
        buf,
    );
    if !two_panes {
        return;
    }
    let context = Rect::new(
        area.x + editor_width,
        area.y,
        area.width.saturating_sub(editor_width),
        1,
    );
    let mut spans = vec![Span::styled("│ ", modal_border_style())];
    if let Some(row) = row.filter(|row| row.key != ProviderKey::Custom) {
        spans.push(Span::styled(row.name.to_string(), text_style()));
        spans.push(Span::styled(
            format!(" · {} visible, {} hidden", row.visible, row.hidden),
            subtle_style(),
        ));
    }
    Paragraph::new(row_line(spans, Vec::new(), context.width)).render(context, buf);
}

fn render_two_panes(
    model: &ModelOverlay,
    rows: &[ProviderRow<'_>],
    selected: Option<usize>,
    body: Rect,
    buf: &mut Buffer,
) {
    let provider_width = provider_pane_width(body.width);
    // One blank column keeps right-aligned provider badges off the divider.
    let providers = Rect::new(body.x, body.y, provider_width - 1, body.height);
    let divider_x = body.x + provider_width;
    for y in body.top()..body.bottom() {
        buf[(divider_x, y)]
            .set_symbol("│")
            .set_style(modal_border_style());
    }
    let models = Rect::new(
        divider_x + 2,
        body.y,
        body.width.saturating_sub(provider_width + 2),
        body.height,
    );
    render_heading(
        "Providers",
        model.focus == ModelFocus::Providers,
        providers,
        buf,
    );
    render_heading("Models", model.focus == ModelFocus::Models, models, buf);
    if rows.is_empty() {
        render_message("No matches", subtle_color(), below_heading(providers), buf);
        render_message(
            &no_match_message(model),
            subtle_color(),
            below_heading(models),
            buf,
        );
        return;
    }
    render_provider_list(model, rows, selected, below_heading(providers), buf);
    render_model_list(
        model,
        selected.and_then(|index| rows.get(index)),
        below_heading(models),
        buf,
    );
}

fn render_single_pane(
    model: &ModelOverlay,
    rows: &[ProviderRow<'_>],
    selected: Option<usize>,
    body: Rect,
    buf: &mut Buffer,
) {
    let row = selected.and_then(|index| rows.get(index));
    match model.focus {
        ModelFocus::Providers => {
            render_heading("Providers", true, body, buf);
            render_provider_list(model, rows, selected, below_heading(body), buf);
        }
        ModelFocus::Models => {
            let heading = row.map_or_else(
                || "Models".to_string(),
                |row| format!("Providers › {}", row.name),
            );
            render_heading(&heading, true, body, buf);
            render_model_list(model, row, below_heading(body), buf);
        }
    }
}

fn below_heading(area: Rect) -> Rect {
    Rect::new(
        area.x,
        area.y.saturating_add(1),
        area.width,
        area.height.saturating_sub(1),
    )
}

fn render_heading(label: &str, focused: bool, area: Rect, buf: &mut Buffer) {
    let style = if focused {
        Style::default()
            .fg(accent_color())
            .bg(modal_bg())
            .add_modifier(Modifier::BOLD)
    } else {
        subtle_style()
    };
    Paragraph::new(row_line(
        vec![Span::styled(label.to_string(), style)],
        Vec::new(),
        area.width,
    ))
    .render(
        Rect::new(area.x, area.y, area.width, 1.min(area.height)),
        buf,
    );
}

fn render_provider_list(
    model: &ModelOverlay,
    rows: &[ProviderRow<'_>],
    selected: Option<usize>,
    area: Rect,
    buf: &mut Buffer,
) {
    if rows.is_empty() {
        render_message(&no_match_message(model), subtle_color(), area, buf);
        return;
    }
    let row_width = area.width.saturating_sub(2);
    let lines = rows
        .iter()
        .map(|row| {
            let right = row.status.map_or_else(Vec::new, |status| {
                let wide = status_badge(status, false);
                let needed = usize::from(row.name.cell_width())
                    + 1
                    + wide.iter().map(Span::width).sum::<usize>();
                if needed <= usize::from(row_width) {
                    wide
                } else {
                    status_badge(status, true)
                }
            });
            row_line(
                vec![Span::styled(row.name.to_string(), text_style())],
                right,
                row_width,
            )
        })
        .collect();
    let focus = if model.focus == ModelFocus::Providers {
        RowFocus::Focused
    } else {
        RowFocus::Marked
    };
    let start = selected.map_or(0, |index| {
        model.provider_start(rows, index, usize::from(area.height))
    });
    render_rows(lines, selected, start, focus, area, buf);
}

fn no_match_message(model: &ModelOverlay) -> String {
    match model.hidden_only_matches() {
        0 => "No providers or models match. Ctrl+L clears search.".to_string(),
        1 => "1 hidden match. F4 shows hidden models.".to_string(),
        hidden => format!("{hidden} hidden matches. F4 shows hidden models."),
    }
}

fn status_badge(status: ProviderStatus, compact: bool) -> Vec<Span<'static>> {
    let (glyph, color) = match status {
        ProviderStatus::Configured | ProviderStatus::Reachable | ProviderStatus::Plugin => {
            ("●", success_color())
        }
        ProviderStatus::Unconfigured => ("○", muted_color()),
        ProviderStatus::Checking | ProviderStatus::Staged => ("◌", info_color()),
        ProviderStatus::Unreachable => ("⚠", warning_color()),
    };
    vec![
        Span::styled(
            format!("{glyph} "),
            Style::default().fg(color).bg(modal_bg()),
        ),
        Span::styled(status.label(compact).to_string(), subtle_style()),
    ]
}

fn render_model_list(
    model: &ModelOverlay,
    row: Option<&ProviderRow<'_>>,
    area: Rect,
    buf: &mut Buffer,
) {
    let Some(row) = row else {
        return;
    };
    if row.models.is_empty() {
        render_message(&empty_model_message(model, row), subtle_color(), area, buf);
        return;
    }
    let row_width = area.width.saturating_sub(2);
    let lines = row
        .models
        .iter()
        .map(|choice| model_line(model, choice, row_width))
        .collect();
    let focus = if model.focus == ModelFocus::Models {
        RowFocus::Focused
    } else {
        RowFocus::Marked
    };
    let selected = model.selected_model_index(row);
    let start = selected.map_or(0, |index| {
        model.model_start(row, index, usize::from(area.height))
    });
    render_rows(lines, selected, start, focus, area, buf);
}

fn empty_model_message(model: &ModelOverlay, row: &ProviderRow<'_>) -> String {
    match (&row.key, row.status) {
        (ProviderKey::Custom, _) => {
            "llama-server, Unsloth Studio, vLLM or any OpenAI-compatible address. Enter starts setup."
                .to_string()
        }
        (_, Some(ProviderStatus::Unconfigured)) => {
            format!(
                "{} needs setup. Enter on the provider connects it.",
                row.name
            )
        }
        _ if model.refresh_request.is_some() => "Refreshing provider models...".to_string(),
        _ => row.empty_reason(),
    }
}

fn model_line(model: &ModelOverlay, choice: &ModelChoice, width: u16) -> Line<'static> {
    let hidden = model.is_hidden(choice);
    let (glyph, glyph_color) = if hidden {
        ("○ ", muted_color())
    } else {
        ("● ", success_color())
    };
    let name_style = if hidden { subtle_style() } else { text_style() };
    let mut badges = Vec::new();
    if hidden {
        badges.push("hidden");
    }
    if model.is_current(choice) {
        badges.push("current");
    }
    if model.is_default(choice) {
        badges.push("default");
    }
    let right = if badges.is_empty() {
        Vec::new()
    } else {
        vec![Span::styled(
            badges.join(" · "),
            Style::default().fg(info_color()).bg(modal_bg()),
        )]
    };
    row_line(
        vec![
            Span::styled(glyph, Style::default().fg(glyph_color).bg(modal_bg())),
            Span::styled(short_name(choice.display_name()).to_string(), name_style),
        ],
        right,
        width,
    )
}

/// A llama-server without an alias names its model by the path of the file. The
/// last row of the overlay shows it whole.
fn short_name(name: &str) -> &str {
    if name.to_ascii_lowercase().ends_with(".gguf") {
        name.rsplit(['/', '\\']).next().unwrap_or(name)
    } else {
        name
    }
}

/// A notice when there is one; otherwise the single-pane layout gets the provider context the
/// search strip cannot show. The last row is the exact highlighted identity.
fn render_band(
    model: &ModelOverlay,
    row: Option<&ProviderRow<'_>>,
    two_panes: bool,
    area: Rect,
    buf: &mut Buffer,
) {
    if area.is_empty() {
        return;
    }
    let notice = match &model.notice {
        Some(ModelNotice::Error(message)) => Some((message.clone(), error_color())),
        Some(ModelNotice::Info(message)) => Some((message.clone(), info_color())),
        None if model.inventory().project_controls_visibility => Some((
            "Project controls visibility. Ctrl+T saves globally.".to_string(),
            subtle_color(),
        )),
        None if model.inventory().models.is_empty() => {
            Some(("Choose a provider to connect.".to_string(), subtle_color()))
        }
        None => row
            .filter(|row| !two_panes && row.key != ProviderKey::Custom)
            .map(|row| {
                (
                    format!(
                        "{} · {} visible, {} hidden",
                        row.name, row.visible, row.hidden
                    ),
                    subtle_color(),
                )
            }),
    }
    .map(|(message, color)| {
        row_line(
            vec![Span::styled(
                message,
                Style::default().fg(color).bg(modal_bg()),
            )],
            Vec::new(),
            area.width,
        )
    });
    let details = matches!(model.phase, ModelPhase::Browse)
        && model.details.is_none()
        && details::details(model, row, area.width).extra;
    let identity = row_line(
        vec![Span::styled(identity_text(model, row), text_style())],
        if details {
            vec![Span::styled("F3 detail", subtle_style())]
        } else {
            Vec::new()
        },
        area.width,
    );
    let lines = match (notice, area.height) {
        (Some(notice), 1) => vec![notice],
        (Some(notice), _) => vec![notice, identity],
        (None, 1) => vec![identity],
        (None, _) => vec![Line::default(), identity],
    };
    Paragraph::new(lines).render(area, buf);
}

fn identity_text(model: &ModelOverlay, row: Option<&ProviderRow<'_>>) -> String {
    match (model.focus, model.selected_model(), row) {
        (ModelFocus::Models, Some(choice), _) => choice.qualified_id(),
        (_, _, Some(row)) if row.key == ProviderKey::Custom => {
            "Custom OpenAI-compatible provider".to_string()
        }
        (_, _, Some(row)) => match row.status {
            Some(status) => format!("{} · {}", row.id, status.label(false)),
            None => row.id.to_string(),
        },
        _ => String::new(),
    }
}

fn text_style() -> Style {
    Style::default().fg(text_color()).bg(modal_bg())
}

fn subtle_style() -> Style {
    Style::default().fg(subtle_color()).bg(modal_bg())
}

mod details;

#[cfg(test)]
mod tests {
    use super::short_name;

    #[test]
    fn a_model_file_is_shown_by_its_name() {
        assert_eq!(short_name("/models/a/b-Q4.gguf"), "b-Q4.gguf");
        assert_eq!(short_name(r"C:\models\b.gguf"), "b.gguf");
        assert_eq!(short_name("unsloth/b-GGUF"), "unsloth/b-GGUF");
    }
}
