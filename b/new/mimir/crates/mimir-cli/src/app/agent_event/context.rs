// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_agent::{
    HistoryCheckpointEvent,
    events::{ContextSnapshot, HistoryCheckpointMeasurement, TreeNavigationOutcome},
};
use mimir_memory::SessionProjectionSnapshot;

use super::super::App;

impl App {
    pub(super) fn handle_context_snapshot(&mut self, snapshot: &ContextSnapshot) {
        self.state.stats.update_context_snapshot(snapshot);
        self.state.request_redraw();
    }

    pub(super) fn handle_history_checkpoint(&mut self, checkpoint: &HistoryCheckpointEvent) {
        self.state.apply_history_checkpoint(checkpoint);
    }

    pub(super) fn handle_history_checkpoint_measurement(
        &mut self,
        measurement: &HistoryCheckpointMeasurement,
    ) {
        self.state.apply_history_checkpoint_measurement(measurement);
    }

    pub(super) fn handle_context_projection(
        &mut self,
        projection: &SessionProjectionSnapshot,
        usage: &mimir_agent::context_analyzer::PromptTokenUsage,
        context_window: u64,
    ) {
        self.apply_live_session_projection(projection, usage, context_window);
    }

    pub(super) fn handle_tree_navigation_finished(&mut self, outcome: &TreeNavigationOutcome) {
        match outcome {
            TreeNavigationOutcome::Succeeded {
                projection,
                editor_text,
            } => {
                self.tui_broker().retire_inline_surfaces();

                self.apply_session_projection(projection);
                if self.state.input_is_empty()
                    && let Some(editor_text) = editor_text.as_deref()
                {
                    self.state.restore_prompt_text(editor_text);
                }
                if matches!(self.state.view.overlay, crate::state::Overlay::Tree(_)) {
                    self.state.view.overlay = crate::state::Overlay::None;
                }
                self.state.view.finish_stream();
            }
            TreeNavigationOutcome::Cancelled => {
                self.state.view.finish_stream();
                self.restore_tree_overlay_after_operation("Tree navigation cancelled");
            }
            TreeNavigationOutcome::Failed(message) => {
                self.fail_tree_navigation(message);
            }
        }
    }
}
