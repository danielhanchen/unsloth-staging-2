// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_agent::events::StreamEvent;
use mimir_tools::{ToolDisplayKind, ToolPresentation};
use mimir_types::ThinkingKind;

use super::super::App;
use crate::events::{CumulativeUsage as EventCumulativeUsage, ToolStarted};
use crate::session::ActiveStreamKind;
use crate::state::{CumulativeUsage, InputMode, ToolStartedUpdate};

impl App {
    pub(super) fn handle_agent_stream_closed(&mut self, stream_kind: Option<ActiveStreamKind>) {
        let stream_kind = stream_kind.unwrap_or(ActiveStreamKind::AgentTurn);

        if !self.state.view.is_streaming
            || (self.state.view.is_cancelling_stream() && self.controller().is_busy())
        {
            return;
        }
        match stream_kind {
            ActiveStreamKind::AgentTurn => {
                self.finish_agent_turn();
            }
            ActiveStreamKind::TreeNavigation => {
                self.state.view.finish_stream();
                self.restore_tree_overlay_after_operation("Tree navigation stopped");
            }
        }
    }

    pub(super) fn apply_content_block_start(
        &mut self,
        index: usize,
        block_type: &str,
        id: Option<&str>,
        name: Option<&str>,
        presentation: Option<&ToolPresentation>,
        provider_data: &serde_json::Value,
    ) {
        self.state.view.unanswered_since = None;
        self.state
            .apply_stream_event(&StreamEvent::ContentBlockStart {
                index,
                block_type: block_type.to_string(),
                id: id.map(ToString::to_string),
                name: name.map(ToString::to_string),
                presentation: presentation.cloned(),
                provider_data: provider_data.clone(),
            });
    }

    pub(super) fn apply_text_delta(&mut self, index: usize, text: &str) {
        self.state.apply_stream_event(&StreamEvent::TextDelta {
            index,
            text: text.to_string(),
        });
    }

    pub(super) fn apply_thinking_delta(
        &mut self,
        index: usize,
        thinking: &str,
        kind: ThinkingKind,
    ) {
        self.state.apply_stream_event(&StreamEvent::ThinkingDelta {
            index,
            thinking: thinking.to_string(),
            kind,
        });
    }

    pub(super) fn apply_input_json_delta(&mut self, index: usize, partial_json: &str) {
        self.state.apply_stream_event(&StreamEvent::InputJsonDelta {
            index,
            partial_json: partial_json.to_string(),
        });
    }

    pub(super) fn apply_content_block_stop(&mut self, index: usize) {
        self.state
            .apply_stream_event(&StreamEvent::ContentBlockStop { index });
    }

    pub(super) fn handle_tool_started(&mut self, tool: ToolStarted<'_>) {
        let mut update = ToolStartedUpdate::from_arguments(
            tool.id,
            tool.name,
            tool.input,
            tool.presentation.clone(),
        );
        update.invocation_id = Some(tool.invocation_id.to_string());
        self.state.start_tool(update);
    }

    pub(super) fn handle_tool_finished(&mut self, tool: &mimir_agent::FinishedTool) {
        let refresh_status = tool.presentation.display_kind == ToolDisplayKind::Status;
        let artifact_root = self.session.config.tool_output_artifact_dir().ok();
        self.state
            .finish_tool_with_artifact_root(tool, artifact_root.as_deref());
        if refresh_status {
            self.refresh_status_from_session();
        }
    }

    pub(in crate::app) fn sync_input_mode_to_session_mode(
        &mut self,
        session_mode: mimir_agent::SessionMode,
    ) {
        match session_mode {
            mimir_agent::SessionMode::Plan if !self.state.is_plan_mode() => {
                self.state.set_input_mode(InputMode::Plan);
                self.state.plan.begin_planning();
                self.state.request_redraw();
            }
            mimir_agent::SessionMode::Build if self.state.is_plan_mode() => {
                self.state.set_input_mode(InputMode::Chat);
                self.state.plan.finish_planning();
                self.state.request_redraw();
            }
            mimir_agent::SessionMode::Plan | mimir_agent::SessionMode::Build => {}
        }
    }

    pub(super) fn handle_turn_completed(&mut self, usage: &mimir_types::Usage) {
        self.state.stats.record_turn_usage(usage);

        self.refresh_open_stats();
        self.state.request_redraw();
    }

    pub(super) fn handle_cumulative_usage(&mut self, usage: EventCumulativeUsage) {
        self.state.stats.update_cumulative_usage(CumulativeUsage {
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
            reasoning_tokens: usage.reasoning_tokens,
            cache_read_tokens: usage.cache_read_tokens,
            cache_write_tokens: usage.cache_write_tokens,
            cache_prompt_tokens: usage.cache_prompt_tokens,
        });
        self.state.request_redraw();
    }

    pub(super) fn finish_agent_turn(&mut self) {
        self.state.end_parent_agent_execution();
        let work_duration = self.state.stream_elapsed();
        if self.state.commit_assistant() {
            self.state
                .transcript
                .append_work_duration_to_latest_assistant(work_duration);
        }
        self.handle_assistant_completion();
        // A turn streams, stores and folds on several threads, each with an arena of its own.
        crate::app::release_freed_heap();
    }
}
