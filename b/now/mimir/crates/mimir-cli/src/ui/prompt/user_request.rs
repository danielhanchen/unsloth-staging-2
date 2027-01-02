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

use crate::{
    app::App,
    state::{ActiveRequest, InputMode, PromptComposer},
};

use super::{
    PROMPT_HEIGHT, USER_REQUEST_MARKER_WIDTH, USER_REQUEST_ROW_OFFSET,
    editor::{PromptRenderCache, prompt_projection, render_prompt_projection},
    layout::prompt_composer_line_count_cached,
};
use crate::ui::text::wrap::{WrapOptions, adaptive_wrap_line};
use crate::ui::theme::{accent_color, cursor_style, prompt_style, subtle_color, text_color};

pub(super) fn user_request_area_height(
    app: &App,
    prompt_width: u16,
    cache: &mut PromptRenderCache,
) -> u16 {
    let Some(request) = app.state.transcript.active_user_request() else {
        return PROMPT_HEIGHT;
    };
    let answer_rows =
        user_request_answer_rows(&app.state.prompt, prompt_width, app.session_id(), cache);
    let extra_question_rows = u16::try_from(question_lines(request, prompt_width).len())
        .unwrap_or(u16::MAX)
        .saturating_sub(1);
    if request.current_display_option_count() == 0 {
        return answer_rows
            .saturating_add(6)
            .saturating_add(extra_question_rows);
    }
    let option_rows = u16::try_from(request.current_display_option_count()).unwrap_or(u16::MAX);
    if request.notes_visible() {
        option_rows.saturating_add(answer_rows).saturating_add(7)
    } else {
        option_rows.saturating_add(6)
    }
    .saturating_add(extra_question_rows)
}

fn question_lines(request: &ActiveRequest, width: u16) -> Vec<Line<'static>> {
    let width = width.saturating_sub(USER_REQUEST_ROW_OFFSET + USER_REQUEST_MARKER_WIDTH);
    let options = WrapOptions::new(usize::from(width.max(1)));
    request
        .current_question_prompt()
        .into_iter()
        .flat_map(str::lines)
        .flat_map(|line| adaptive_wrap_line(&Line::raw(line), &options))
        .take(3)
        .collect()
}

fn user_request_answer_rows(
    prompt: &PromptComposer,
    prompt_width: u16,
    session_id: &str,
    cache: &mut PromptRenderCache,
) -> u16 {
    let answer_width = prompt_width
        .saturating_sub(USER_REQUEST_ROW_OFFSET)
        .saturating_sub(USER_REQUEST_MARKER_WIDTH);
    u16::try_from(
        prompt_composer_line_count_cached(prompt, answer_width, session_id, InputMode::Chat, cache)
            .max(1),
    )
    .unwrap_or(u16::MAX)
}

fn bounded_user_request_answer_rows(
    prompt: &PromptComposer,
    area: Rect,
    session_id: &str,
    row: u16,
    cache: &mut PromptRenderCache,
) -> u16 {
    user_request_answer_rows(prompt, area.width, session_id, cache)
        .min(area.height.saturating_sub(row.saturating_add(1)))
}

pub(super) fn render_user_request_action_chooser(
    request: &ActiveRequest,
    prompt: &PromptComposer,
    session_id: &str,
    cursor_visible: bool,
    area: Rect,
    cache: &mut PromptRenderCache,
    buf: &mut Buffer,
) {
    let option_count = request.current_display_option_count();
    let answer_rows = user_request_answer_rows(prompt, area.width, session_id, cache);
    let body_rows = if option_count == 0 {
        answer_rows
    } else {
        u16::try_from(option_count)
            .unwrap_or(u16::MAX)
            .saturating_add(if request.notes_visible() {
                answer_rows.saturating_add(1)
            } else {
                0
            })
    };
    let question = question_lines(request, area.width);
    let question_rows = u16::try_from(question.len())
        .unwrap_or(u16::MAX)
        .min(area.height.saturating_sub(body_rows.saturating_add(5)))
        .max(u16::from(!question.is_empty() && area.height >= 5));
    let content_row = question_rows
        .saturating_add(3)
        .min(area.height.saturating_sub(2));
    if content_row >= 3 {
        render_user_request_text(
            &user_request_title(request),
            area,
            1,
            request_title_style(),
            buf,
        );
    }
    if question_rows > 0 {
        let mut question_area = user_request_text_rect(area, 2);
        question_area.height = question_rows;
        Paragraph::new(question)
            .style(prompt_style().fg(text_color()))
            .render(question_area.intersection(area), buf);
    }

    if option_count == 0 {
        let answer_rows =
            bounded_user_request_answer_rows(prompt, area, session_id, content_row, cache);
        render_user_request_answer_input(
            UserRequestAnswerInput {
                prompt,
                session_id,
                placeholder: "Type your answer (optional)",
                cursor_visible,
                area,
                row: content_row,
                height: answer_rows,
            },
            cache,
            buf,
        );
        render_user_request_footer(request, area, buf);
        return;
    }

    let available_rows = area.height.saturating_sub(content_row.saturating_add(1));
    let notes_rows = if request.notes_visible() && available_rows >= 3 {
        answer_rows
            .saturating_add(1)
            .min(available_rows.saturating_sub(1))
    } else {
        0
    };
    let option_rows = u16::try_from(option_count)
        .unwrap_or(u16::MAX)
        .min(available_rows.saturating_sub(notes_rows));
    render_user_request_options(request, area, content_row, option_rows, buf);
    if request.notes_visible() {
        let notes_row = content_row.saturating_add(option_rows).saturating_add(1);
        let answer_rows =
            bounded_user_request_answer_rows(prompt, area, session_id, notes_row, cache);
        render_user_request_answer_input(
            UserRequestAnswerInput {
                prompt,
                session_id,
                placeholder: "Add notes",
                cursor_visible,
                area,
                row: notes_row,
                height: answer_rows,
            },
            cache,
            buf,
        );
    }
    render_user_request_footer(request, area, buf);
}

fn render_user_request_options(
    request: &ActiveRequest,
    area: Rect,
    first_row: u16,
    visible_rows: u16,
    buf: &mut Buffer,
) {
    let choices = request.current_choices();
    let mut rows = choices
        .iter()
        .enumerate()
        .map(|(index, choice)| {
            (
                display_option_label(&choice.label, index),
                choice.description.clone(),
                index,
            )
        })
        .collect::<Vec<_>>();
    if !choices.is_empty() {
        rows.push((
            "None of the above".to_string(),
            "Optionally, add details in notes (tab).".to_string(),
            choices.len(),
        ));
    }
    let label_width = rows
        .iter()
        .enumerate()
        .map(|(display_index, (label, _, _))| numbered_label(display_index, label).chars().count())
        .max()
        .unwrap_or_default();
    let selected = request.selected_current_option_indices();
    let highlighted = request.highlighted_option_index();
    let first_option = highlighted
        .saturating_add(1)
        .saturating_sub(usize::from(visible_rows));
    for (offset, (display_index, (label, description, option_index))) in rows
        .iter()
        .enumerate()
        .skip(first_option)
        .take(usize::from(visible_rows))
        .enumerate()
    {
        let row = u16::try_from(offset)
            .unwrap_or(u16::MAX)
            .saturating_add(first_row);
        let is_highlighted = display_index == highlighted;
        let is_selected = selected.contains(option_index);
        render_user_request_option_row(
            UserRequestOptionRow {
                display_index,
                label,
                description,
                label_width,
                highlighted: is_highlighted,
                selected: is_selected,
            },
            area,
            row,
            buf,
        );
    }
}

#[derive(Clone, Copy)]
struct UserRequestOptionRow<'a> {
    display_index: usize,
    label: &'a str,
    description: &'a str,
    label_width: usize,
    highlighted: bool,
    selected: bool,
}

fn render_user_request_option_row(
    option: UserRequestOptionRow<'_>,
    area: Rect,
    row: u16,
    buf: &mut Buffer,
) {
    let marker = if option.highlighted {
        "→ "
    } else if option.selected {
        "✓ "
    } else {
        "  "
    };
    let marker_style = if option.highlighted || option.selected {
        request_title_style()
    } else {
        prompt_style().fg(text_color())
    };
    let label_style = if option.highlighted {
        request_title_style()
    } else {
        prompt_style().fg(text_color())
    };
    let description_style = if option.highlighted {
        prompt_style().fg(accent_color())
    } else {
        prompt_style().fg(subtle_color())
    };
    let numbered = numbered_label(option.display_index, option.label);
    let padding = option
        .label_width
        .saturating_sub(numbered.chars().count())
        .saturating_add(2);
    let line = Line::from(vec![
        Span::styled(marker.to_string(), marker_style),
        Span::styled(numbered, label_style),
        Span::styled(" ".repeat(padding), prompt_style()),
        Span::styled(option.description.to_string(), description_style),
    ]);
    render_user_request_line(line, area, row, buf);
}

#[derive(Clone, Copy)]
struct UserRequestAnswerInput<'a> {
    prompt: &'a PromptComposer,
    session_id: &'a str,
    placeholder: &'a str,
    cursor_visible: bool,
    area: Rect,
    row: u16,
    height: u16,
}

fn render_user_request_answer_input(
    input: UserRequestAnswerInput<'_>,
    cache: &mut PromptRenderCache,
    buf: &mut Buffer,
) {
    let UserRequestAnswerInput {
        prompt,
        session_id,
        placeholder,
        cursor_visible,
        area,
        row,
        height,
    } = input;
    if row >= area.height || height == 0 {
        return;
    }

    let marker_area = user_request_row_rect(area, row).intersection(area);
    Paragraph::new(Span::styled("> ", request_title_style())).render(marker_area, buf);
    let editor_area = Rect::new(
        marker_area.x.saturating_add(2),
        marker_area.y,
        marker_area.width.saturating_sub(2),
        height,
    );
    if prompt.is_empty() {
        if cursor_visible {
            Paragraph::new(Span::styled(" ", cursor_style()))
                .render(Rect::new(editor_area.x, editor_area.y, 1, 1), buf);
        }
        Paragraph::new(Span::styled(placeholder, prompt_style().fg(subtle_color()))).render(
            Rect::new(
                editor_area.x.saturating_add(1),
                editor_area.y,
                editor_area.width.saturating_sub(1),
                1,
            ),
            buf,
        );
    } else {
        let projection = prompt_projection(
            cache,
            prompt,
            session_id,
            editor_area.width,
            InputMode::Chat,
            false,
            cursor_visible,
        );
        render_prompt_projection(&projection, editor_area, buf);
    }
}

fn render_user_request_footer(request: &ActiveRequest, area: Rect, buf: &mut Buffer) {
    if area.height == 0 {
        return;
    }
    let footer = user_request_footer(request);
    Paragraph::new(user_request_footer_line(&footer)).render(
        user_request_text_rect(area, area.height.saturating_sub(1)),
        buf,
    );
}

fn user_request_title(request: &ActiveRequest) -> String {
    let answer_status = if request.all_answers_committed() {
        "all answered".to_string()
    } else {
        format!("{} unanswered", request.unanswered_count())
    };
    let question = format!(
        "Question {}/{} ({answer_status})",
        request.current_question_index().saturating_add(1),
        request.question_count()
    );
    match request.child() {
        Some(child) => format!("{child} · {question}"),
        None => question,
    }
}

fn user_request_footer(request: &ActiveRequest) -> String {
    let submit = if request.all_answers_committed()
        || (request.question_count() > 1 && request.is_on_last_question())
    {
        "enter to submit all"
    } else {
        "enter to submit answer"
    };
    if request.notes_visible() {
        return format!("tab or esc to clear notes | {submit}");
    }
    let nav = (request.question_count() > 1).then_some("←/→ to navigate questions");
    if request.current_display_option_count() > 0 {
        return [
            "tab to add notes",
            submit,
            nav.unwrap_or(""),
            "esc to interrupt",
        ]
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" | ");
    }
    [submit, nav.unwrap_or(""), "esc to interrupt"]
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" | ")
}

fn user_request_footer_line(footer: &str) -> Line<'static> {
    let mut spans = Vec::new();
    let mut plain_start = 0;
    let mut index = 0;
    while index < footer.len() {
        if let Some((key, style)) = footer_key_at(footer, index) {
            if plain_start < index {
                spans.push(Span::styled(
                    footer[plain_start..index].to_string(),
                    prompt_style().fg(subtle_color()),
                ));
            }
            spans.push(Span::styled(key.to_string(), style));
            index += key.len();
            plain_start = index;
            continue;
        }

        let Some(ch) = footer[index..].chars().next() else {
            break;
        };
        index += ch.len_utf8();
    }

    if plain_start < footer.len() {
        spans.push(Span::styled(
            footer[plain_start..].to_string(),
            prompt_style().fg(subtle_color()),
        ));
    }

    Line::from(spans)
}

fn footer_key_at(footer: &str, index: usize) -> Option<(&'static str, Style)> {
    for key in ["tab", "enter", "esc"] {
        let tail = &footer[index..];
        if tail.starts_with(key)
            && footer_key_boundary(footer[..index].chars().next_back())
            && footer_key_boundary(footer[index + key.len()..].chars().next())
        {
            return Some((key, footer_key_style()));
        }
    }
    None
}

fn footer_key_boundary(ch: Option<char>) -> bool {
    match ch {
        Some(ch) => !ch.is_ascii_alphanumeric(),
        None => true,
    }
}

fn footer_key_style() -> Style {
    prompt_style()
        .fg(accent_color())
        .add_modifier(Modifier::BOLD)
}

fn request_title_style() -> Style {
    prompt_style()
        .fg(accent_color())
        .add_modifier(Modifier::BOLD)
}

fn display_option_label(label: &str, index: usize) -> String {
    if index == 0 && !label.to_ascii_lowercase().contains("recommended") {
        format!("{label} (Recommended)")
    } else {
        label.to_string()
    }
}

fn numbered_label(index: usize, label: &str) -> String {
    format!("{}. {label}", index.saturating_add(1))
}

fn render_user_request_text(text: &str, area: Rect, row: u16, style: Style, buf: &mut Buffer) {
    Paragraph::new(Span::styled(text.to_string(), style))
        .render(user_request_text_rect(area, row), buf);
}

fn render_user_request_line(line: Line<'static>, area: Rect, row: u16, buf: &mut Buffer) {
    Paragraph::new(line).render(user_request_row_rect(area, row), buf);
}

fn user_request_row_rect(area: Rect, row: u16) -> Rect {
    let x_offset = USER_REQUEST_ROW_OFFSET.min(area.width);
    Rect::new(
        area.x.saturating_add(x_offset),
        area.y.saturating_add(row),
        area.width.saturating_sub(x_offset),
        1,
    )
}

fn user_request_text_rect(area: Rect, row: u16) -> Rect {
    let row_area = user_request_row_rect(area, row);
    let x_offset = USER_REQUEST_MARKER_WIDTH.min(row_area.width);
    Rect::new(
        row_area.x.saturating_add(x_offset),
        row_area.y,
        row_area.width.saturating_sub(x_offset),
        row_area.height,
    )
}

pub(super) fn user_request_action_chooser_is_visible(app: &App) -> bool {
    !app.state.transcript.transcript_expansion_is_open()
        && !app.state.view.overlay.is_open()
        && app.state.transcript.active_user_request().is_some()
}
