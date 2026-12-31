// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_agent::ExecutionSnapshot;

use super::super::App;
use crate::session::ActiveStreamKind;

impl App {
    pub(super) fn handle_execution_finished(&mut self, stream_kind: Option<ActiveStreamKind>) {
        if stream_kind.unwrap_or(ActiveStreamKind::AgentTurn) == ActiveStreamKind::AgentTurn {
            self.state.end_parent_agent_execution();
        }
    }

    pub(super) fn handle_execution_started(&mut self, _snapshot: &ExecutionSnapshot) {
        self.refresh_status_from_session();
    }

    pub(super) fn handle_run_error(
        &mut self,
        stream_kind: Option<ActiveStreamKind>,
        message: &str,
    ) {
        let stream_kind = stream_kind.unwrap_or(ActiveStreamKind::AgentTurn);
        if stream_kind == ActiveStreamKind::TreeNavigation {
            self.fail_tree_navigation(message);
            return;
        }

        self.state.end_parent_agent_execution();
        if self.state.view.is_cancelling_stream() && self.controller().is_busy() {
            return;
        }
        self.state.plan.restore_review_after_revision();
        self.subagent_wait_eligible = false;
        self.state.transcript.set_subagent_waiting(0);
        self.fail_turn(message);
    }

    /// Shows a failed turn with what to do about it.
    pub(in crate::app) fn fail_turn(&mut self, message: &str) {
        let base_url = self.session.connection.as_ref().and_then(|connection| {
            crate::llm::connection::registry_for_session(&self.session.config)
                .provider(connection.provider_id())
                .map(|provider| provider.base_url.clone())
        });
        let text = crate::llm::advice::next_step(message, base_url.as_deref())
            .map_or_else(|| message.to_string(), |step| format!("{message}\n{step}"));
        self.state.fail_stream(text);
    }

    pub(super) fn handle_run_complete(
        &mut self,
        stream_kind: Option<ActiveStreamKind>,
        output: &mimir_agent::AgentOutput,
    ) {
        match stream_kind.unwrap_or(ActiveStreamKind::AgentTurn) {
            ActiveStreamKind::AgentTurn => self.complete_agent_run(output),
            ActiveStreamKind::TreeNavigation => self.complete_tree_navigation_run(output),
        }
    }

    fn complete_agent_run(&mut self, output: &mimir_agent::AgentOutput) {
        self.subagent_wait_eligible = output.stop_reason == mimir_types::StopReason::EndTurn;
        // The controller may already be idle while the terminal is draining events.
        // Leave the interruption to request completion or cancellation cleanup.
        if self.state.view.is_cancelling_stream() {
            return;
        }
        self.finish_agent_turn();
    }

    fn complete_tree_navigation_run(&mut self, output: &mimir_agent::AgentOutput) {
        let overlay_error = match output.stop_reason {
            mimir_types::StopReason::Cancelled => Some("Tree navigation cancelled"),
            mimir_types::StopReason::Deadline => Some("Tree navigation reached its deadline"),
            _ => None,
        };
        self.state.view.finish_stream();
        if let Some(error) = overlay_error {
            self.restore_tree_overlay_after_operation(error);
        }
    }
}
