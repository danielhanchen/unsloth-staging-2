// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::state::TextEdit;

use super::super::App;
use super::super::events::AppEvent;
use super::super::ui_action::{UserRequestInputAction, nonzero_digit_index};

impl App {
    pub(super) fn handle_user_request_action(&mut self, action: UserRequestInputAction) {
        self.disarm_quit();
        let freeform_input_active = self
            .state
            .transcript
            .active_user_request()
            .is_some_and(crate::state::ActiveRequest::freeform_input_is_active);

        let notes_active = self
            .state
            .transcript
            .active_user_request()
            .is_some_and(crate::state::ActiveRequest::notes_visible);
        match action {
            UserRequestInputAction::AddNotes => self.show_user_request_notes(),
            UserRequestInputAction::Back => self.handle_user_request_back(),
            UserRequestInputAction::Digit(digit) if freeform_input_active => {
                self.edit_user_request_notes(TextEdit::plain_char(digit));
            }
            UserRequestInputAction::Digit(digit) => {
                self.state
                    .transcript
                    .select_user_request_option(nonzero_digit_index(digit));
                self.state.request_redraw();
            }
            UserRequestInputAction::EditText(edit) if !notes_active && edit.is_right() => {
                self.move_user_request_question(true);
            }
            UserRequestInputAction::EditText(edit) if !notes_active && edit.is_left() => {
                self.move_user_request_question(false);
            }
            UserRequestInputAction::EditText(edit) => {
                self.edit_user_request_notes(edit);
            }
            UserRequestInputAction::InsertNewline => {
                self.show_user_request_notes();
                self.state.insert_prompt_newline();
            }
            UserRequestInputAction::Interrupt if !self.state.input_is_empty() => {
                self.state.clear_input();
            }
            UserRequestInputAction::Interrupt => self.events.send(AppEvent::Cancel),
            UserRequestInputAction::Next => {
                self.state.transcript.select_next_user_request_option();

                self.state.request_redraw();
            }
            UserRequestInputAction::Previous => {
                self.state.transcript.select_previous_user_request_option();

                self.state.request_redraw();
            }
            UserRequestInputAction::Submit => self.submit_current_user_request_answer(),
            UserRequestInputAction::ToggleHighlighted if freeform_input_active => {
                self.edit_user_request_notes(TextEdit::plain_char(' '));
            }
            UserRequestInputAction::ToggleHighlighted => {
                self.state
                    .transcript
                    .select_highlighted_user_request_option();
                self.state.request_redraw();
            }
        }
    }

    fn edit_user_request_notes(&mut self, edit: TextEdit) {
        self.show_user_request_notes();
        self.state.apply_prompt_edit(edit);
    }

    fn show_user_request_notes(&mut self) {
        self.state.transcript.show_user_request_notes();
        self.state.request_redraw();
    }

    fn handle_user_request_back(&mut self) {
        if self
            .state
            .transcript
            .active_user_request()
            .is_some_and(crate::state::ActiveRequest::notes_visible)
        {
            self.save_current_user_request_draft();
            self.state.transcript.clear_user_request_notes_view();
            self.state.request_redraw();
            return;
        }

        self.events.send(AppEvent::Cancel);
    }

    fn move_user_request_question(&mut self, next: bool) {
        self.save_current_user_request_draft();
        let moved = if next {
            self.state.transcript.move_to_next_user_request_question()
        } else {
            self.state
                .transcript
                .move_to_previous_user_request_question()
        };
        if moved {
            self.restore_current_user_request_draft();
        }
        self.state.request_redraw();
    }

    fn submit_current_user_request_answer(&mut self) {
        self.save_current_user_request_draft();
        self.state.transcript.commit_current_user_request_answer();

        if !self.state.transcript.all_user_request_answers_committed() {
            if !self.state.transcript.move_to_next_user_request_question() {
                self.state
                    .transcript
                    .move_to_first_unanswered_user_request_question();
            }
            self.restore_current_user_request_draft();
            self.state.request_redraw();
            return;
        }

        let Some(response) = self.state.transcript.selected_user_request_response() else {
            self.state.request_redraw();
            return;
        };

        let Some(request_id) = self
            .state
            .transcript
            .active_user_request()
            .and_then(crate::state::ActiveRequest::request_id)
        else {
            if !self.controller().is_busy() {
                self.state.clear_active_user_requests();
            }
            self.state.request_redraw();
            return;
        };
        if self
            .controller()
            .answer_user_request(request_id, response.clone())
        {
            self.state
                .transcript
                .promote_answered_user_request(response);
            self.state.clear_input();
            self.state.scroll_to_bottom();
        } else {
            self.state.clear_active_user_requests();
        }
        self.state.request_redraw();
    }

    fn save_current_user_request_draft(&mut self) {
        let draft = self.state.prompt.expanded_text();
        self.state
            .transcript
            .set_current_user_request_freeform_answer(draft);
    }

    fn restore_current_user_request_draft(&mut self) {
        let draft = self
            .state
            .transcript
            .active_user_request()
            .map(|request| request.current_freeform_answer().to_string())
            .unwrap_or_default();
        self.state.prompt.replace_text(&draft);
        self.state.request_redraw();
    }
}
