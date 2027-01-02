// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#[cfg(test)]
use crate::state::InputSurface;
use std::time::Duration;

use mimir_agent::{
    FinishedTool,
    events::{HistoryCheckpointEvent, StreamEvent, ToolResultCompaction},
};
use mimir_memory::SessionProjectionSnapshot;
use mimir_types::ImageSource;

use crate::file_reference::MentionPicker;

use super::{
    ActiveTaskMetrics, HistoryCheckpointNotice, HistoryCheckpointState, InputMode, PlanState,
    PromptComposer, StatsState, SubmittedPrompt, TextEdit, TextPart, ToolStartedUpdate,
    TranscriptExpansion, TranscriptState, ViewState, input_mode::InputModeState,
    status::StatusState,
};

const MAX_WARNINGS: usize = 50;

#[derive(Debug, Default)]
pub struct AppState {
    pub transcript: TranscriptState,
    pub prompt: PromptComposer,
    pub(crate) mentions: MentionPicker,
    input: InputModeState,
    pub plan: PlanState,
    pub status: StatusState,

    pub checkpoint: HistoryCheckpointState,
    pub stats: StatsState,
    pub view: ViewState,
}

impl AppState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn for_session(session_id: &str) -> Self {
        let mut state = Self::new();
        state.plan.start_session(session_id);
        state
    }

    pub fn set_status_items(&mut self, status: Vec<mimir_tools::status_update::StatusItem>) {
        self.status.set_items(
            status,
            self.stats.cumulative_input_tokens,
            self.stats.cumulative_output_tokens,
        );
        self.view.dirty = true;
    }

    pub fn begin_parent_agent_execution(&mut self) {
        self.status.begin_parent_execution(
            self.stats.cumulative_input_tokens,
            self.stats.cumulative_output_tokens,
        );
        self.view.dirty = true;
    }

    pub fn end_parent_agent_execution(&mut self) {
        self.status.end_parent_execution();
        self.view.dirty = true;
    }

    pub(crate) fn active_task_metrics(&self) -> Option<ActiveTaskMetrics> {
        self.status.active_task_metrics(
            self.stats.cumulative_input_tokens,
            self.stats.cumulative_output_tokens,
        )
    }

    pub fn push_user(&mut self, content: impl Into<TextPart>) {
        self.transcript.push_user(content);
        self.view.dirty = true;
    }

    pub(crate) fn replace_last_user_text(
        &mut self,
        expected: &str,
        replacement: impl Into<TextPart>,
    ) -> bool {
        let changed = self
            .transcript
            .replace_last_user_text(expected, replacement.into());
        if changed {
            self.view.dirty = true;
        }
        changed
    }

    pub fn promote_pending_input(&mut self, command_id: &str) -> bool {
        let changed = self.transcript.promote_pending_input(command_id);
        if changed {
            self.view.dirty = true;
        }
        changed
    }

    pub fn discard_pending_input(&mut self, command_id: &str) -> bool {
        let changed = self.transcript.discard_pending_input(command_id);
        if changed {
            self.view.dirty = true;
        }
        changed
    }

    pub fn push_system(&mut self, content: impl Into<String>) {
        self.transcript.push_system(content);
        self.view.dirty = true;
    }

    pub(crate) fn push_subagent_completion(
        &mut self,
        completion: mimir_types::PromptCommandSubagentCompletion,
    ) {
        self.transcript.push_subagent_completion(completion);
        self.view.dirty = true;
    }

    pub(crate) fn update_live_subagent(
        &mut self,
        parent_tool_call_id: Option<&str>,
        output: &str,
        run: &mimir_types::SubagentRunPresentation,
        animation_owner: super::SubagentAnimationOwner,
    ) -> super::transcript_state::LiveSubagentUpdate {
        let update =
            self.transcript
                .update_live_subagent(parent_tool_call_id, output, run, animation_owner);
        if update.changed {
            self.view.dirty = true;
        }
        update
    }

    pub fn push_shell_transcript(
        &mut self,
        command: impl Into<String>,
        output: impl Into<String>,
        is_error: bool,
        duration_ms: Option<u64>,
    ) {
        self.transcript
            .push_shell(command, output, is_error, duration_ms);
        self.scroll_to_bottom();
        self.view.dirty = true;
    }

    pub fn begin_stream(&mut self) {
        self.view.begin_stream();
        self.scroll_to_bottom();
    }

    pub fn apply_stream_event(&mut self, event: &StreamEvent) {
        if !self.view.is_streaming {
            self.begin_stream();
        }
        if self.transcript.apply_stream_event(event) {
            self.view.dirty = true;
        }
    }

    pub(crate) fn start_tool(&mut self, update: ToolStartedUpdate) {
        // Plugins may run tools independently, so tool activity does not own the parent stream lifecycle.
        if !self.transcript.start_tool(update) {
            return;
        }
        self.stats.record_tool();
        self.view.dirty = true;
    }

    pub(crate) fn finish_tool_with_artifact_root(
        &mut self,
        tool: &FinishedTool,
        artifact_root: Option<&std::path::Path>,
    ) {
        if self
            .transcript
            .finish_tool_with_artifact_root(tool, artifact_root)
        {
            self.view.dirty = true;
        }
    }

    #[cfg(test)]
    pub(crate) fn finish_tool(&mut self, tool: &FinishedTool) {
        self.finish_tool_with_artifact_root(tool, None);
    }
    pub(crate) fn update_tool_completion_status(&mut self, id: &str, is_error: bool) {
        if self.transcript.update_tool_completion_status(id, is_error) {
            self.view.dirty = true;
        }
    }

    pub(crate) fn update_tool_progress(&mut self, id: &str, text: &str) {
        if self.transcript.update_tool_progress(id, text) {
            self.view.dirty = true;
        }
    }

    pub(crate) fn style_tool(&mut self, id: &str, style: &mimir_types::ToolRowStyle) {
        if self.transcript.style_tool(id, style) {
            self.view.dirty = true;
        }
    }

    pub(crate) fn append_tool_output(&mut self, id: &str, bytes: &[u8]) {
        if self.transcript.append_tool_output(id, bytes) {
            self.view.dirty = true;
        }
    }

    pub fn apply_tool_result_compaction(&mut self, compaction: ToolResultCompaction) {
        if self.transcript.apply_tool_result_compaction(compaction) {
            self.view.dirty = true;
        }
    }

    /// Warnings never enter the transcript.
    pub(crate) fn add_warning(&mut self, warning: impl Into<String>) {
        let warning = warning.into();
        let warnings = &mut self.view.warnings;
        if warnings.contains(&warning) {
            return;
        }
        if warnings.len() == MAX_WARNINGS {
            warnings.remove(0);
        }
        warnings.push(warning);
        self.view.dirty = true;
    }

    pub(crate) fn clear_active_user_requests(&mut self) -> bool {
        let cleared = self.transcript.clear_active_user_requests();
        if cleared {
            self.clear_input();
        }
        cleared
    }

    pub fn apply_history_checkpoint(&mut self, event: &HistoryCheckpointEvent) {
        if !self.checkpoint.apply(event) {
            return;
        }

        let notice = HistoryCheckpointNotice::from_event(event);
        self.transcript.upsert_history_checkpoint(notice.clone());
        self.scroll_to_bottom();
        self.view.dirty = true;
    }

    pub fn apply_history_checkpoint_measurement(
        &mut self,
        measurement: &mimir_agent::events::HistoryCheckpointMeasurement,
    ) {
        if !self.checkpoint.apply_measurement(measurement) {
            return;
        }
        if let Some(notice) = self.checkpoint.latest().cloned() {
            self.transcript.upsert_history_checkpoint(notice);
            self.view.dirty = true;
        }
    }

    pub fn commit_assistant(&mut self) -> bool {
        if !self.transcript.commit_assistant() {
            self.view.finish_stream();
            return false;
        }

        self.stats.record_assistant_turn();
        self.view.finish_stream();
        true
    }

    pub fn fail_stream(&mut self, message: impl Into<String>) {
        self.commit_assistant();
        // The run and the request that carried it report one failure each.
        let text = format!("Error: {}", message.into());
        if !self.transcript.ends_with_system(&text) {
            self.push_system(text);
        }
        self.view.finish_stream();
    }

    pub fn cancel_stream(&mut self) {
        self.clear_active_user_requests();
        if self.view.is_streaming {
            self.view.mark_cancelling_stream();
        } else {
            self.view.finish_stream();
        }
    }

    pub fn abort_stream(&mut self) {
        self.clear_active_user_requests();
        self.commit_assistant();
        self.push_system("Interrupted. The next message goes on from here.");
        self.view.finish_stream();
    }

    pub fn replace_history_projection_with_artifact_root(
        &mut self,
        projection: &SessionProjectionSnapshot,
        artifact_root: &std::path::Path,
        plan_root: &std::path::Path,
    ) {
        self.transcript
            .replace_history_display_items_with_artifact_root(
                &projection.session_id,
                &projection.display_items,
                artifact_root,
                plan_root,
            );
        self.finish_projection_restore(projection);
    }

    fn finish_projection_restore(&mut self, projection: &SessionProjectionSnapshot) {
        self.apply_projection_model_state(projection, true);
        self.view.finish_stream();
        self.scroll_to_bottom();
    }

    pub fn apply_live_history_projection(&mut self, projection: &SessionProjectionSnapshot) {
        self.apply_projection_model_state(projection, false);
        self.view.dirty = true;
    }

    fn apply_projection_model_state(
        &mut self,
        projection: &SessionProjectionSnapshot,
        history_replaced: bool,
    ) {
        let status_items =
            mimir_tools::status_update::latest_status_from_messages(&projection.model_messages)
                .map(|snapshot| snapshot.items);
        self.stats
            .update_cumulative_usage_from_usage(&projection.usage);
        if history_replaced {
            self.status = StatusState::from_items(status_items.unwrap_or_default());
            if !self.view.is_streaming {
                self.status.leave_open();
            }
        } else if let Some(status_items) = status_items {
            self.status.set_items(
                status_items,
                self.stats.cumulative_input_tokens,
                self.stats.cumulative_output_tokens,
            );
        }

        if history_replaced || !self.view.is_streaming {
            self.stats.reset_context_estimate();
        }
        self.stats.replace_transcript_counts(
            projection.transcript_counts.assistant_turns,
            projection.transcript_counts.tool_results,
        );
        self.checkpoint.restore(projection);
        if let Some(notice) = self.checkpoint.latest().cloned() {
            self.transcript.upsert_history_checkpoint(notice);
        }
    }

    pub fn begin_tree_navigation(&mut self) {
        self.view.begin_tree_navigation();
        self.scroll_to_bottom();
    }

    pub fn restore_prompt_submission(&mut self, submitted: &SubmittedPrompt) -> bool {
        if !self.prompt.restore_submission(submitted) {
            return false;
        }
        self.mentions.close();
        self.view.dirty = true;
        true
    }

    pub fn restore_prompt_text(&mut self, text: &str) {
        self.prompt.replace_text(text);
        self.mentions.close();
        self.view.dirty = true;
    }

    pub fn input_is_empty(&self) -> bool {
        self.prompt.is_empty()
    }

    pub const fn input_mode(&self) -> InputMode {
        self.input.mode()
    }

    #[cfg(test)]
    pub(crate) fn input_surface(&self) -> InputSurface {
        self.view
            .input_surface(&self.plan, &self.transcript, self.input_is_empty())
    }

    pub const fn is_shell_mode(&self) -> bool {
        self.input.is_shell()
    }

    pub const fn is_plan_mode(&self) -> bool {
        self.input.is_plan()
    }

    pub fn set_input_mode(&mut self, mode: InputMode) {
        self.input.set(mode);
        self.view.dirty = true;
    }

    pub fn toggle_plan_mode(&mut self) -> InputMode {
        let mode = self.input.toggle_plan();
        self.view.dirty = true;
        mode
    }

    pub fn enter_shell_mode(&mut self) {
        if self.input.enter_shell() {
            self.clear_input();
        }
    }

    pub fn exit_shell_mode(&mut self) {
        if self.input.exit_shell() {
            self.clear_input();
        }
    }

    pub const fn is_browsing_input_history(&self) -> bool {
        self.prompt.is_browsing_history()
    }

    pub const fn transcript_generation(&self) -> u64 {
        self.transcript.transcript_generation()
    }

    pub const fn progressing_generation(&self) -> u64 {
        self.transcript.progressing_generation()
    }

    pub fn active_thinking_animation_tick(&self) -> Option<u64> {
        self.transcript.active_thinking_animation_tick()
    }

    pub fn active_thinking_elapsed_secs(&self) -> Option<u64> {
        self.transcript.active_thinking_elapsed_secs()
    }

    pub fn toggle_details(&mut self) {
        self.transcript.toggle_details();
        self.view.dirty = true;
    }

    pub const fn transcript_expansion(&self) -> TranscriptExpansion {
        self.transcript.transcript_expansion()
    }

    pub fn stream_elapsed(&self) -> Option<Duration> {
        if !self.view.is_streaming {
            return None;
        }

        self.view
            .stream_started_at
            .map(|started_at| started_at.elapsed())
    }

    pub fn can_browse_input_history(&self) -> bool {
        self.prompt.can_browse_history()
    }

    pub(crate) fn apply_prompt_edit(&mut self, edit: TextEdit) {
        self.prompt.apply_edit(edit);
        self.view.dirty = true;
    }

    pub(crate) fn move_prompt_cursor_visual(&mut self, offset: usize, preferred_column: usize) {
        self.prompt.move_cursor_visual(offset, preferred_column);
        self.view.dirty = true;
    }

    pub fn insert_prompt_newline(&mut self) {
        self.prompt.insert_newline();
        self.view.dirty = true;
    }

    #[cfg(test)]
    pub fn insert_str(&mut self, text: &str) {
        self.prompt.insert_str(text);
        self.view.dirty = true;
    }

    pub fn insert_paste(&mut self, text: &str) {
        self.prompt.insert_paste(text);
        self.view.dirty = true;
    }
    pub fn insert_image(&mut self, source: ImageSource) -> String {
        let placeholder = self.prompt.insert_image(source);
        self.view.dirty = true;
        placeholder
    }

    pub fn clear_input(&mut self) {
        self.prompt.clear();
        self.mentions.close();
        self.view.dirty = true;
    }

    pub fn prepare_input_submission(&self) -> Option<SubmittedPrompt> {
        self.prompt.prepare_submission()
    }

    pub fn commit_input_submission(&mut self, submitted: &SubmittedPrompt) {
        self.prompt.commit_submission(submitted);
        self.mentions.close();
        self.view.dirty = true;
    }

    pub fn history_previous(&mut self) {
        self.prompt.history_previous();
        self.mentions.close();
        self.view.dirty = true;
    }

    pub fn history_next(&mut self) {
        self.prompt.history_next();
        self.mentions.close();
        self.view.dirty = true;
    }

    pub fn scroll_up(&mut self, rows: u16) {
        self.transcript.scroll_up(rows);
        self.view.dirty = true;
    }

    pub fn scroll_down(&mut self, rows: u16) {
        self.transcript.scroll_down(rows);
        self.view.dirty = true;
    }

    pub fn scroll_to_top(&mut self) {
        self.transcript.scroll_to_top();
        self.view.dirty = true;
    }

    pub fn scroll_to_bottom(&mut self) {
        self.transcript.scroll_to_bottom();
        self.view.dirty = true;
    }

    pub fn update_transcript_scroll_dimensions(
        &mut self,
        content_height: usize,
        viewport_height: u16,
    ) {
        self.transcript
            .update_scroll_dimensions(content_height, viewport_height);
    }

    pub fn transcript_scroll_offset(&self) -> usize {
        self.transcript.transcript_scroll_offset()
    }

    pub fn is_sticky_bottom(&self) -> bool {
        self.transcript.is_sticky_bottom()
    }

    pub const fn mark_clean(&mut self) {
        self.view.dirty = false;
    }

    pub const fn request_redraw(&mut self) {
        self.view.dirty = true;
    }

    pub const fn quit(&mut self) {
        self.view.should_quit = true;
        self.view.dirty = true;
    }

    pub fn open_latest_assistant_transcript(&mut self) {
        self.transcript.open_latest_assistant();
        self.view.dirty = true;
    }

    pub fn show_full_session_transcript(&mut self) {
        if self.transcript.show_full_session() {
            self.view.dirty = true;
        }
    }

    pub fn close_transcript_expansion(&mut self) {
        if self.transcript.close_expansion_if_open() {
            self.view.dirty = true;
        }
    }
}
