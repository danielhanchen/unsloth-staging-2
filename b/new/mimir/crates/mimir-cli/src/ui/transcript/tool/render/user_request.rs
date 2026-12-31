// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_tools::ask_user::{AskUserAnswer, AskUserResponse};
use ratatui::{
    style::{Modifier, Style},
    text::{Line, Span},
};

use crate::state::ToolCall;

use crate::ui::{
    text::wrap::{self, WrapOptions},
    theme,
};

const QUESTION_PREFIX: &str = "  • ";
const QUESTION_CONTINUATION: &str = "    ";
const VALUE_PREFIX: &str = "    ";

pub(in crate::ui::transcript::tool) fn answered_user_request_lines(
    tool: &ToolCall,
    response: &AskUserResponse,
    width: u16,
) -> Vec<Line<'static>> {
    let questions = &tool.input.ask_questions;
    if questions.is_empty() {
        return Vec::new();
    }

    let answered = questions
        .iter()
        .filter(|question| answer_for(response, &question.id).is_some())
        .count();
    let header = Line::from(vec![
        Span::styled("• ", theme::tool_name_style()),
        Span::styled(
            "Questions",
            theme::body_style().add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" {answered}/{} answered", questions.len()),
            theme::muted_style(),
        ),
    ]);
    let mut lines = wrap::adaptive_wrap_line(
        &header,
        &WrapOptions::new(usize::from(width.max(1))).subsequent_indent("  "),
    );

    for (index, question) in questions.iter().enumerate() {
        if index > 0 {
            lines.push(Line::default());
        }
        append_question(&mut lines, &question.prompt, width);

        let Some(answer) = answer_for(response, &question.id) else {
            continue;
        };
        let mut selected = answer.selected_options.clone();
        if answer.none_of_above {
            selected.push("None of the above".to_string());
        }
        if !selected.is_empty() {
            append_value(&mut lines, "answer", &selected.join(", "), width);
        }
        if let Some(freeform) = &answer.freeform_text {
            let label = if question.options.is_empty() {
                "answer"
            } else {
                "note"
            };
            append_value(&mut lines, label, freeform, width);
        }
    }

    lines
}

fn answer_for<'a>(response: &'a AskUserResponse, question_id: &str) -> Option<&'a AskUserAnswer> {
    response
        .answers
        .iter()
        .find(|answer| answer.question_id == question_id)
}

fn append_question(lines: &mut Vec<Line<'static>>, prompt: &str, width: u16) {
    for (index, source_line) in prompt.split('\n').enumerate() {
        let prefix = if index == 0 {
            QUESTION_PREFIX
        } else {
            QUESTION_CONTINUATION
        };
        let line = Line::from(vec![
            Span::styled(prefix, theme::muted_style()),
            Span::styled(source_line.to_string(), theme::body_style()),
        ]);
        lines.extend(wrap::adaptive_wrap_line(
            &line,
            &WrapOptions::new(usize::from(width.max(1)))
                .subsequent_indent(QUESTION_CONTINUATION)
                .preserve_break_spaces(),
        ));
    }
}

fn append_value(lines: &mut Vec<Line<'static>>, label: &str, value: &str, width: u16) {
    let label = format!("{label}: ");
    let continuation = " ".repeat(VALUE_PREFIX.len().saturating_add(label.len()));
    let value_style = Style::default().fg(theme::accent_color());

    for (index, source_line) in value.split('\n').enumerate() {
        let line = if index == 0 {
            Line::from(vec![
                Span::raw(VALUE_PREFIX),
                Span::styled(label.clone(), theme::muted_style()),
                Span::styled(source_line.to_string(), value_style),
            ])
        } else {
            Line::from(vec![
                Span::raw(continuation.clone()),
                Span::styled(source_line.to_string(), value_style),
            ])
        };
        lines.extend(wrap::adaptive_wrap_line(
            &line,
            &WrapOptions::new(usize::from(width.max(1)))
                .subsequent_indent(continuation.clone())
                .preserve_break_spaces(),
        ));
    }
}
