// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::super::App;
use super::super::ui_action::{PlanReviewInputAction, PlanViewInputAction};
use crate::state::{PlanActionChooser, PlanControlFocus};

impl App {
    pub(in crate::app) fn toggle_plan_view(&mut self) {
        self.disarm_quit();
        let reloaded = self.reload_current_plan();
        if reloaded && self.state.plan.has_document() {
            self.state.plan.toggle_view();
            self.state.request_redraw();
        }
    }

    pub(super) fn handle_plan_review_action(&mut self, action: PlanReviewInputAction) {
        if !self.state.plan.review_is_pending() {
            return;
        }

        match action {
            PlanReviewInputAction::FocusActions => {
                self.focus_plan_control(PlanControlFocus::Actions);
            }
            PlanReviewInputAction::FocusPrompt => {
                self.focus_plan_control(PlanControlFocus::Prompt);
            }
            PlanReviewInputAction::Previous => {
                self.update_plan_review_choice(PlanActionChooser::select_previous);
            }
            PlanReviewInputAction::Next => {
                self.update_plan_review_choice(PlanActionChooser::select_next);
            }
            PlanReviewInputAction::NextOrFocusPrompt => {
                self.next_plan_review_choice_or_prompt();
            }
            PlanReviewInputAction::Select(index) => {
                self.update_plan_review_choice(|action| action.select_index(index));
            }
            PlanReviewInputAction::Activate => {
                let Some(selected) = self.state.plan.selected_review_action() else {
                    return;
                };
                self.handle_plan_action(selected);
            }
        }
    }

    pub(super) fn handle_plan_view_action(&mut self, action: PlanViewInputAction) {
        match action {
            PlanViewInputAction::FocusActions => {
                self.focus_plan_control(PlanControlFocus::Actions);
            }
            PlanViewInputAction::FocusPrompt => {
                self.focus_plan_control(PlanControlFocus::Prompt);
            }
            PlanViewInputAction::MoveRight => {
                self.state.plan.select_next_tab();
                self.state.request_redraw();
            }
            PlanViewInputAction::MoveLeft => {
                self.state.plan.select_previous_tab();
                self.state.request_redraw();
            }
            PlanViewInputAction::Previous => {
                self.state.plan.scroll_up(1);
                self.state.request_redraw();
            }
            PlanViewInputAction::Next => {
                self.state.plan.scroll_down(1);
                self.state.request_redraw();
            }
            PlanViewInputAction::PageUp => {
                self.state.plan.scroll_up(10);
                self.state.request_redraw();
            }
            PlanViewInputAction::PageDown => {
                self.state.plan.scroll_down(10);
                self.state.request_redraw();
            }
            PlanViewInputAction::Home => {
                self.state.plan.scroll_to_top();
                self.state.request_redraw();
            }
            PlanViewInputAction::End => {
                self.state.plan.scroll_to_bottom();
                self.state.request_redraw();
            }
        }
    }

    fn focus_plan_control(&mut self, focus: PlanControlFocus) {
        match focus {
            PlanControlFocus::Actions => self.state.plan.focus_control_actions(),
            PlanControlFocus::Prompt => self.state.plan.focus_control_prompt(),
        }
        self.state.request_redraw();
    }

    fn update_plan_review_choice(&mut self, update: impl FnOnce(&mut PlanActionChooser)) {
        if let Some(action) = self.state.plan.review_action_mut() {
            update(action);
            self.state.request_redraw();
        }
    }

    fn next_plan_review_choice_or_prompt(&mut self) {
        if self
            .state
            .plan
            .review_action()
            .is_some_and(PlanActionChooser::selected_is_last)
        {
            self.focus_plan_control(PlanControlFocus::Prompt);
        } else {
            self.update_plan_review_choice(PlanActionChooser::select_next);
        }
    }
}
