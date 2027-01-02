// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod session;
mod workflow;

use mimir_memory::{PlanLifecycleStatus, SessionPlanLifecycle};

use crate::plan::PlanDocument;

use self::session::PlanSessionState;
use self::workflow::PlanWorkflow;
pub use self::workflow::{PlanAction, PlanActionChooser};
use crate::plan::PlanArtifactSnapshot;

use super::scroll::TranscriptScroll;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PlanControlFocus {
    #[default]
    Actions,
    Prompt,
}

#[derive(Debug, Clone, Default)]
pub struct PlanState {
    session: PlanSessionState,
    view_open: bool,
    control_focus: PlanControlFocus,
    selected_tab: usize,
    scroll: TranscriptScroll,
    pub(crate) rendered_section: std::cell::RefCell<Option<crate::ui::PlanViewBody>>,
    lifecycle: Option<SessionPlanLifecycle>,

    workflow: PlanWorkflow,
}

impl PlanState {
    pub fn start_session(&mut self, session_id: &str) {
        if self.session.start_session(session_id) {
            self.rendered_section.get_mut().take();
            self.view_open = false;
            self.control_focus = PlanControlFocus::Actions;
            self.selected_tab = 0;
            self.scroll.scroll_to_top();
            self.lifecycle = None;

            self.workflow.finish_planning();
        }
    }

    pub fn begin_planning(&mut self) {
        if let Some(lifecycle) = self.lifecycle.as_ref().filter(|lifecycle| {
            matches!(
                lifecycle.status,
                PlanLifecycleStatus::ReviewPending | PlanLifecycleStatus::Accepted
            )
        }) {
            self.workflow.restore_lifecycle(lifecycle.status);
        } else {
            self.workflow.finish_planning();
        }
    }

    pub fn finish_planning(&mut self) {
        self.workflow.finish_planning();
    }

    pub fn mark_proposal_pending(&mut self) {
        self.workflow.mark_proposal_pending();
    }

    pub fn restore_review_after_revision(&mut self) -> bool {
        self.workflow.restore_review_after_revision()
    }

    pub fn finish_review_finalization(&mut self) -> bool {
        if !self
            .lifecycle
            .as_ref()
            .is_some_and(|lifecycle| lifecycle.status == PlanLifecycleStatus::ReviewPending)
        {
            return false;
        }
        self.control_focus = PlanControlFocus::Actions;
        self.workflow.finish_review_finalization();
        true
    }

    pub fn review_finalization_pending(&self) -> bool {
        self.lifecycle
            .as_ref()
            .is_some_and(|lifecycle| lifecycle.status == PlanLifecycleStatus::ReviewPending)
            && self.workflow.review_action().is_none()
    }

    pub fn lifecycle(&self) -> Option<&SessionPlanLifecycle> {
        self.lifecycle.as_ref()
    }

    pub fn set_lifecycle(&mut self, lifecycle: SessionPlanLifecycle) {
        self.control_focus = PlanControlFocus::Actions;
        self.workflow.restore_lifecycle(lifecycle.status);
        self.lifecycle = Some(lifecycle);
    }

    pub fn set_finalizing_lifecycle(&mut self, lifecycle: SessionPlanLifecycle) {
        self.lifecycle = Some(lifecycle);
    }

    pub fn restore_lifecycle(&mut self, lifecycle: SessionPlanLifecycle) {
        self.set_lifecycle(lifecycle);
    }

    pub fn is_implementing(&self) -> bool {
        self.lifecycle
            .as_ref()
            .is_some_and(|lifecycle| lifecycle.status == PlanLifecycleStatus::Implementing)
    }

    pub fn review_is_pending(&self) -> bool {
        self.lifecycle.as_ref().is_some_and(|lifecycle| {
            matches!(
                lifecycle.status,
                PlanLifecycleStatus::ReviewPending | PlanLifecycleStatus::Accepted
            )
        }) && self.workflow.review_action().is_some()
    }

    pub fn review_action(&self) -> Option<&PlanActionChooser> {
        self.workflow.review_action()
    }

    pub fn review_action_mut(&mut self) -> Option<&mut PlanActionChooser> {
        self.workflow.review_action_mut()
    }

    pub fn selected_review_action(&self) -> Option<PlanAction> {
        self.review_action().map(PlanActionChooser::selected_action)
    }

    pub const fn control_focus(&self) -> PlanControlFocus {
        self.control_focus
    }

    pub fn focus_control_actions(&mut self) {
        self.control_focus = PlanControlFocus::Actions;
    }

    pub fn focus_control_prompt(&mut self) {
        self.control_focus = PlanControlFocus::Prompt;
    }

    pub fn document(&self) -> Option<&PlanDocument> {
        self.session.document()
    }

    pub fn has_document(&self) -> bool {
        self.session.has_document()
    }

    pub const fn is_view_open(&self) -> bool {
        self.view_open
    }

    pub const fn selected_tab(&self) -> usize {
        self.selected_tab
    }

    pub(crate) fn tracked_artifact(&self) -> Option<&PlanArtifactSnapshot> {
        self.session.tracked_artifact()
    }

    pub(crate) fn track_artifact(&mut self, artifact: PlanArtifactSnapshot) {
        self.start_session(artifact.session_id());
        self.session.track_artifact(artifact);
    }

    pub(crate) fn mark_unavailable(&mut self, diagnostic: String) -> bool {
        self.rendered_section.get_mut().take();
        self.view_open = false;
        self.session.mark_unavailable(diagnostic)
    }

    pub fn set_document(&mut self, document: PlanDocument) -> bool {
        self.rendered_section.get_mut().take();
        if !self.session.set_document(document) {
            self.view_open = false;
            self.control_focus = PlanControlFocus::Actions;
            self.selected_tab = 0;
            self.scroll.scroll_to_top();
            self.lifecycle = None;

            self.workflow.finish_planning();
            return false;
        }
        self.selected_tab = self.selected_tab.min(self.max_tab_index());
        self.scroll.scroll_to_top();
        true
    }

    pub fn clear_document(&mut self) {
        self.rendered_section.get_mut().take();
        self.session.clear_document();

        self.lifecycle = None;
        self.view_open = false;
        self.control_focus = PlanControlFocus::Actions;
        self.selected_tab = 0;
        self.scroll.scroll_to_top();
        self.workflow.finish_planning();
    }

    #[cfg(test)]
    pub fn open_view(&mut self) {
        self.view_open = true;
        self.control_focus = PlanControlFocus::Actions;
    }

    pub fn close_view(&mut self) {
        self.rendered_section.get_mut().take();
        self.view_open = false;
        self.control_focus = PlanControlFocus::Actions;
    }

    pub fn toggle_view(&mut self) {
        self.rendered_section.get_mut().take();
        self.view_open = !self.view_open;
        if self.view_open {
            self.control_focus = PlanControlFocus::Actions;
        }
    }

    pub fn select_next_tab(&mut self) {
        let count = self.tab_count();
        if count == 0 {
            return;
        }
        self.select_tab((self.selected_tab + 1) % count);
    }

    pub fn select_previous_tab(&mut self) {
        let count = self.tab_count();
        if count == 0 {
            return;
        }
        let selected = if self.selected_tab == 0 {
            count - 1
        } else {
            self.selected_tab - 1
        };
        self.select_tab(selected);
    }

    pub fn select_tab(&mut self, index: usize) {
        let count = self.tab_count();
        if count == 0 {
            return;
        }
        if self.selected_tab != index.min(count - 1) {
            self.rendered_section.get_mut().take();
        }
        self.selected_tab = index.min(count - 1);
        self.scroll.scroll_to_top();
    }

    pub fn tab_count(&self) -> usize {
        self.session.section_count()
    }

    pub fn scroll_offset_for_dimensions(
        &self,
        content_height: usize,
        viewport_height: u16,
    ) -> usize {
        self.scroll
            .offset_for_dimensions(content_height, viewport_height)
    }

    pub fn update_scroll_dimensions(&mut self, content_height: usize, viewport_height: u16) {
        self.scroll
            .update_dimensions(content_height, viewport_height);
    }

    pub fn scroll_up(&mut self, rows: u16) {
        self.scroll.scroll_up(rows);
    }

    pub fn scroll_down(&mut self, rows: u16) {
        self.scroll.scroll_down(rows);
    }

    pub fn scroll_to_top(&mut self) {
        self.scroll.scroll_to_top();
    }

    pub fn scroll_to_bottom(&mut self) {
        self.scroll.scroll_to_bottom();
    }

    fn max_tab_index(&self) -> usize {
        self.tab_count().saturating_sub(1)
    }
}
