// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::time::{Duration, Instant};

use ratatui::layout::Rect;

use crate::commands::CommandPalette;

use super::overlay::Overlay;
use super::{PlanControlFocus, PlanState, TextSelection, TranscriptState};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputSurface {
    Overlay,
    CommandMenu,

    UserRequest,
    TreeOverlay,
    PlanReview {
        plan_view_open: bool,
        prompt_empty: bool,
        focus: PlanControlFocus,
    },
    PlanView {
        prompt_empty: bool,
        focus: PlanControlFocus,
        controls_visible: bool,
    },
    TranscriptExpansion,
    Prompt,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ModelRetryView {
    pub(crate) attempt: u32,
    pub(crate) max_attempts: u32,
    pub(crate) delay: Duration,
    pub(crate) scheduled_at: Instant,
    pub(crate) loading: bool,
}

impl ModelRetryView {
    pub(crate) fn remaining_delay(&self, now: Instant) -> Duration {
        self.delay
            .saturating_sub(now.saturating_duration_since(self.scheduled_at))
    }
}

#[derive(Debug, Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "TUI view state keeps independent render and lifecycle flags"
)]
pub struct ViewState {
    pub overlay: Overlay,
    pub(crate) command_palette_return: Option<Box<CommandPalette>>,
    pub is_streaming: bool,
    pub(crate) quit_armed: bool,
    pub should_quit: bool,
    pub dirty: bool,
    pub messages_area: Option<Rect>,
    /// Selectable composer text, excluding the normal editor's frame and gutter.
    pub(crate) input_area: Option<Rect>,
    pub(crate) root_area: Option<Rect>,
    pub(crate) warnings_notice_area: Option<Rect>,
    /// Links on screen in the last drawn frame, topmost last.
    pub(crate) links: Vec<crate::ui::LinkArea>,
    /// A link pressed without modifiers; it opens if released in place.
    pub(crate) pressed_link: Option<(u16, u16, crate::ui::LinkArea)>,
    pub(crate) pending_tool_animation_visible: bool,
    pub(crate) visible_subagent_ids: Vec<String>,
    pub(crate) text_selection: TextSelection,
    pub(crate) cancelling_stream: bool,
    pub(crate) stream_started_at: Option<Instant>,
    /// When the request went out that has no answer yet.
    pub(crate) unanswered_since: Option<Instant>,
    pub(crate) model_retry: Option<ModelRetryView>,
    /// Oldest first; `AppState::add_warning` is the only writer.
    pub(crate) warnings: Vec<String>,
}

impl Default for ViewState {
    fn default() -> Self {
        Self {
            overlay: Overlay::None,
            command_palette_return: None,
            is_streaming: false,
            quit_armed: false,
            should_quit: false,
            dirty: true,
            messages_area: None,
            input_area: None,
            root_area: None,
            warnings_notice_area: None,
            links: Vec::new(),
            pressed_link: None,
            pending_tool_animation_visible: false,
            visible_subagent_ids: Vec::new(),
            text_selection: TextSelection::default(),
            cancelling_stream: false,
            stream_started_at: None,
            unanswered_since: None,
            model_retry: None,
            warnings: Vec::new(),
        }
    }
}

impl ViewState {
    pub(crate) fn begin_stream(&mut self) {
        self.is_streaming = true;
        self.cancelling_stream = false;
        self.stream_started_at = Some(Instant::now());
        self.unanswered_since = self.stream_started_at;
        self.model_retry = None;
        self.dirty = true;
    }

    pub(crate) fn begin_tree_navigation(&mut self) {
        self.is_streaming = true;
        self.cancelling_stream = false;
        self.stream_started_at = Some(Instant::now());
        self.model_retry = None;
        self.dirty = true;
    }

    pub(crate) fn mark_cancelling_stream(&mut self) {
        self.cancelling_stream = true;
        self.model_retry = None;
        self.dirty = true;
    }

    pub(crate) const fn is_cancelling_stream(&self) -> bool {
        self.is_streaming && self.cancelling_stream
    }

    pub(crate) fn finish_stream(&mut self) {
        self.is_streaming = false;
        self.cancelling_stream = false;
        self.stream_started_at = None;
        self.unanswered_since = None;
        self.model_retry = None;
        self.dirty = true;
    }

    pub(crate) fn waits_for_model(&self, at_least: Duration) -> bool {
        self.unanswered_since
            .is_some_and(|since| since.elapsed() >= at_least)
    }

    pub(crate) fn set_model_retry(
        &mut self,
        attempt: u32,
        max_attempts: u32,
        delay: Duration,
        loading: bool,
    ) {
        self.model_retry = Some(ModelRetryView {
            loading,
            attempt,
            max_attempts,
            delay,
            scheduled_at: Instant::now(),
        });
        self.dirty = true;
    }

    pub(crate) fn clear_model_retry(&mut self) {
        if self.model_retry.is_some() {
            self.model_retry = None;
            self.dirty = true;
        }
    }

    pub(crate) fn host_input_state(
        &self,
        plan: &PlanState,
        transcript: &TranscriptState,
    ) -> mimir_plugin::HostInputState {
        mimir_plugin::HostInputState {
            overlay: self.overlay.is_open(),
            user_request: transcript.active_user_request().is_some(),
            plan_review: !self.is_streaming
                && !transcript.transcript_expansion_is_open()
                && plan.review_is_pending(),
            plan_view: plan.is_view_open(),
            transcript_expansion: transcript.transcript_expansion_is_open(),
            goal: false,
        }
    }

    pub(crate) fn native_input_surface(
        &self,
        target: mimir_plugin::HostFocus,
        plan: &PlanState,
        prompt_empty: bool,
    ) -> InputSurface {
        use mimir_plugin::HostFocus;
        match target {
            HostFocus::Overlay if matches!(self.overlay, Overlay::Tree(_)) => {
                InputSurface::TreeOverlay
            }
            HostFocus::Overlay if matches!(self.overlay, Overlay::CommandMenu(_)) => {
                InputSurface::CommandMenu
            }
            HostFocus::Overlay => InputSurface::Overlay,
            HostFocus::UserRequest => InputSurface::UserRequest,
            HostFocus::PlanReview => InputSurface::PlanReview {
                plan_view_open: plan.is_view_open(),
                prompt_empty,
                focus: plan.control_focus(),
            },
            HostFocus::PlanView => InputSurface::PlanView {
                prompt_empty,
                focus: plan.control_focus(),
                controls_visible: !self.is_streaming,
            },
            HostFocus::TranscriptExpansion => InputSurface::TranscriptExpansion,
            HostFocus::Composer | HostFocus::Goal => InputSurface::Prompt,
        }
    }

    #[cfg(test)]
    pub(crate) fn input_surface(
        &self,
        plan: &PlanState,
        transcript: &TranscriptState,
        prompt_empty: bool,
    ) -> InputSurface {
        let broker = mimir_plugin::TuiBrokerService::new();
        broker.set_host_input(self.host_input_state(plan, transcript));
        let Some(mimir_plugin::FocusTarget::Host(target)) = broker.focus_target() else {
            panic!("native scene must have host focus");
        };
        self.native_input_surface(target, plan, prompt_empty)
    }
}
