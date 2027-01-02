// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_tools::ask_user::{AskUserAnswer, AskUserOption, AskUserQuestion, AskUserResponse};

use crate::state::conversation::{ToolCall, ToolStartedUpdate};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveRequest {
    tool: ToolCall,
    pub(super) request_id: Option<String>,
    current_question_index: usize,
    highlighted_option_indices: Vec<usize>,
    selected_option_indices: Vec<Vec<usize>>,
    answer_committed: Vec<bool>,
    freeform_answers: Vec<String>,
    notes_visible: bool,
    pub(super) transient: bool,
    /// `None` for the main agent.
    pub(super) child: Option<String>,
}

impl ActiveRequest {
    pub(crate) fn from_tool_start(update: ToolStartedUpdate) -> Self {
        let tool = ToolCall::from_started(update);
        let question_count = tool.input.ask_questions.len();
        Self {
            tool,
            request_id: None,
            current_question_index: 0,
            highlighted_option_indices: vec![0; question_count],
            selected_option_indices: vec![Vec::new(); question_count],
            answer_committed: vec![false; question_count],
            freeform_answers: vec![String::new(); question_count],
            notes_visible: false,
            transient: false,
            child: None,
        }
    }

    pub fn child(&self) -> Option<&str> {
        self.child.as_deref()
    }

    pub(super) fn bind_tool(&mut self, request: Self) {
        self.tool = request.tool;
        self.transient = request.transient;
    }

    pub(super) fn is_restored_question(&self) -> bool {
        self.transient && self.tool.name == mimir_tools::tool_names::ASK_USER
    }

    pub(crate) fn request_id(&self) -> Option<&str> {
        self.request_id.as_deref()
    }

    pub fn id(&self) -> &str {
        &self.tool.id
    }

    pub fn title(&self) -> String {
        let questions = &self.tool.input.ask_questions;
        match questions.as_slice() {
            [] => self
                .tool
                .input
                .question
                .clone()
                .unwrap_or_else(|| "Reply to the model".to_string()),
            [question] => question.prompt.clone(),
            _ => format!("Answer {} questions", questions.len()),
        }
    }

    pub fn current_question_prompt(&self) -> Option<&str> {
        self.current_question()
            .map(|question| question.prompt.as_str())
    }

    pub fn current_question(&self) -> Option<&AskUserQuestion> {
        self.tool
            .input
            .ask_questions
            .get(self.current_question_index)
    }

    pub fn question_count(&self) -> usize {
        self.tool.input.ask_questions.len()
    }

    pub fn current_choices(&self) -> &[AskUserOption] {
        self.current_question()
            .map_or(&[], |question| question.options.as_slice())
    }

    pub fn current_option_count(&self) -> usize {
        self.current_question()
            .map_or(0, |question| question.options.len())
    }

    pub fn current_display_option_count(&self) -> usize {
        let option_count = self.current_option_count();
        if option_count == 0 {
            0
        } else {
            option_count.saturating_add(1)
        }
    }

    pub fn highlighted_option_index(&self) -> usize {
        self.highlighted_option_indices
            .get(self.current_question_index)
            .copied()
            .unwrap_or_default()
    }

    pub fn selected_current_option_indices(&self) -> &[usize] {
        self.selected_option_indices
            .get(self.current_question_index)
            .map_or(&[], Vec::as_slice)
    }

    pub fn highlight_current_option(&mut self, index: usize) -> bool {
        let choice_count = self.current_display_option_count();
        if choice_count == 0 {
            return false;
        }
        let index = index.min(choice_count.saturating_sub(1));
        if let Some(highlighted) = self
            .highlighted_option_indices
            .get_mut(self.current_question_index)
        {
            if *highlighted == index {
                return false;
            }
            *highlighted = index;
            return true;
        }
        false
    }

    pub fn select_current_option(&mut self, index: usize) -> bool {
        let choice_count = self.current_display_option_count();
        if choice_count == 0 {
            return false;
        }
        let index = index.min(choice_count.saturating_sub(1));
        let mut changed = self.highlight_current_option(index);

        let allow_multiple = self
            .current_question()
            .is_some_and(|question| question.allow_multiple);
        let option_count = self.current_option_count();
        if let Some(selected) = self
            .selected_option_indices
            .get_mut(self.current_question_index)
        {
            if index >= option_count {
                if !selected.is_empty() {
                    selected.clear();
                    changed = true;
                }
                return changed;
            }
            if allow_multiple {
                if let Some(existing) = selected.iter().position(|selected| *selected == index) {
                    selected.remove(existing);
                } else {
                    selected.push(index);
                    selected.sort_unstable();
                }
                changed = true;
            } else if selected.as_slice() != [index] {
                selected.clear();
                selected.push(index);
                changed = true;
            }
        }
        changed
    }

    pub fn select_highlighted_option(&mut self) -> bool {
        self.select_current_option(self.highlighted_option_index())
    }

    pub fn select_next_current_option(&mut self) -> bool {
        let choice_count = self.current_display_option_count();
        if choice_count == 0 {
            return false;
        }
        self.highlight_current_option((self.highlighted_option_index() + 1) % choice_count)
    }

    pub fn select_previous_current_option(&mut self) -> bool {
        let choice_count = self.current_display_option_count();
        if choice_count == 0 {
            return false;
        }
        let next = if self.highlighted_option_index() == 0 {
            choice_count.saturating_sub(1)
        } else {
            self.highlighted_option_index().saturating_sub(1)
        };
        self.highlight_current_option(next)
    }

    pub fn current_question_index(&self) -> usize {
        self.current_question_index
    }

    pub fn move_to_next_question(&mut self) -> bool {
        if self.current_question_index + 1 >= self.question_count() {
            return false;
        }
        self.current_question_index += 1;
        self.notes_visible = false;
        true
    }

    pub fn move_to_previous_question(&mut self) -> bool {
        if self.current_question_index == 0 {
            return false;
        }
        self.current_question_index -= 1;
        self.notes_visible = false;
        true
    }

    pub fn is_on_last_question(&self) -> bool {
        self.current_question_index + 1 >= self.question_count()
    }

    pub fn set_current_freeform_answer(&mut self, answer: String) {
        if let Some(stored) = self.freeform_answers.get_mut(self.current_question_index) {
            *stored = answer;
        }
    }

    pub fn current_freeform_answer(&self) -> &str {
        self.freeform_answers
            .get(self.current_question_index)
            .map_or("", String::as_str)
    }

    pub const fn notes_visible(&self) -> bool {
        self.notes_visible
    }

    pub fn freeform_input_is_active(&self) -> bool {
        self.notes_visible || self.current_choices().is_empty()
    }

    pub fn show_notes(&mut self) -> bool {
        if self.notes_visible {
            return false;
        }
        self.notes_visible = true;
        true
    }

    pub fn clear_notes_view(&mut self) -> bool {
        if !self.notes_visible {
            return false;
        }
        self.notes_visible = false;
        true
    }

    pub fn commit_current_answer(&mut self) -> bool {
        let Some(question) = self.current_question() else {
            return false;
        };
        if !question.options.is_empty()
            && self
                .selected_option_indices
                .get(self.current_question_index)
                .is_some_and(Vec::is_empty)
        {
            let highlighted = self.highlighted_option_index();
            if highlighted < question.options.len()
                && let Some(selected) = self
                    .selected_option_indices
                    .get_mut(self.current_question_index)
            {
                selected.push(highlighted);
            }
        }
        let was_committed = self
            .answer_committed
            .get(self.current_question_index)
            .copied()
            .unwrap_or_default();
        if let Some(committed) = self.answer_committed.get_mut(self.current_question_index) {
            *committed = true;
        }
        self.notes_visible = false;
        !was_committed
    }

    pub fn unanswered_count(&self) -> usize {
        self.answer_committed
            .iter()
            .filter(|committed| !**committed)
            .count()
    }

    pub fn all_answers_committed(&self) -> bool {
        self.unanswered_count() == 0
    }

    pub fn first_unanswered_question_index(&self) -> Option<usize> {
        self.answer_committed
            .iter()
            .position(|committed| !*committed)
    }

    pub fn move_to_question(&mut self, index: usize) -> bool {
        if index >= self.question_count() || self.current_question_index == index {
            return false;
        }
        self.current_question_index = index;
        self.notes_visible = false;
        true
    }

    pub fn selected_response(&self) -> Option<AskUserResponse> {
        if self.question_count() == 0 {
            return None;
        }

        let answers = self
            .tool
            .input
            .ask_questions
            .iter()
            .enumerate()
            .map(|(question_index, question)| {
                let selected_options = self
                    .selected_option_indices
                    .get(question_index)
                    .into_iter()
                    .flatten()
                    .filter_map(|option_index| question.options.get(*option_index))
                    .map(|option| option.label.clone())
                    .collect::<Vec<_>>();
                let freeform_text = self
                    .freeform_answers
                    .get(question_index)
                    .filter(|answer| !answer.trim().is_empty())
                    .cloned();
                let committed = self
                    .answer_committed
                    .get(question_index)
                    .copied()
                    .unwrap_or_default();

                AskUserAnswer {
                    question_id: question.id.clone(),
                    none_of_above: committed
                        && !question.options.is_empty()
                        && selected_options.is_empty(),
                    selected_options,
                    freeform_text,
                }
            })
            .collect();

        Some(AskUserResponse { answers })
    }

    pub(crate) fn into_completed_tool(mut self, response: AskUserResponse) -> ToolCall {
        self.tool.complete_user_request(response);
        self.tool
    }
}
