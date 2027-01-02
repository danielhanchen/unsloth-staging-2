// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#[cfg(test)]
use super::conversation::turns_from_messages;
#[cfg(test)]
use mimir_types::Message;
use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

use mimir_agent::{
    FinishedTool,
    events::{StreamEvent, ToolResultCompaction},
};
use mimir_tools::{ToolDisplayKind, ToolPresentation, ask_user::AskUserResponse};
use mimir_types::{SubagentRunPresentation, ThinkingKind};

use super::{
    ShellTranscript, ToolCall, ToolStatus, Turn, TurnPart, TurnRole,
    conversation::{
        SubagentAnimationOwner, SubagentToolInput, TextPart, ThinkingPart, ToolFinishRestoration,
        ToolInput, ToolStartedUpdate, decode_tool_finish_restoration, deliver_subagent_result,
        find_subagent_launch_mut, find_tool_by_id_mut, find_tool_mut, merge_subagent_completion,
        subagent_attempt_matches, subagent_result_is_completion,
        turns_from_display_items_with_artifact_root,
    },
    scroll::TranscriptScroll,
};
use active_requests::ActiveRequests;
use tool_ids::ToolIdTracker;

mod active_request;
mod active_requests;
mod tool_ids;

pub use active_request::ActiveRequest;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LiveSubagentUpdate {
    pub(crate) matched: bool,
    pub(crate) changed: bool,
}

fn update_live_subagent_tool(
    tool: &mut ToolCall,
    output: &str,
    run: &SubagentRunPresentation,
    animation_owner: SubagentAnimationOwner,
) -> bool {
    if tool.presentation.display_kind != ToolDisplayKind::Agent
        || tool.presentation.subagent.as_ref().is_some_and(|current| {
            current.attempt == run.attempt
                && current.status.is_terminal()
                && !run.status.is_terminal()
        })
    {
        return false;
    }
    let presentation_changed = tool
        .presentation
        .subagent
        .as_ref()
        .is_none_or(|current| !current.same_semantic_progress(run));
    if presentation_changed {
        tool.presentation.subagent = Some(run.clone());
    }
    let output_changed = tool.set_live_output(output);
    let animation_owner_changed = tool.set_subagent_animation_owner(animation_owner);
    presentation_changed || output_changed || animation_owner_changed
}

fn subagent_guidance_target(tool: &ToolCall) -> Option<SubagentRunPresentation> {
    (matches!(tool.input.subagent, Some(SubagentToolInput::Message { .. }))
        && tool.status == ToolStatus::Done)
        .then(|| tool.presentation.subagent.clone())
        .flatten()
}

const WORK_DURATION_LABEL_THRESHOLD_SECS: u64 = 60;

#[derive(Debug, Clone)]
pub struct TranscriptState {
    pub turns: Vec<Turn>,
    progressing: ProgressingTranscript,

    model_attempt_checkpoint: Option<ModelAttemptCheckpoint>,
    pending_inputs: Vec<PendingInput>,
    active_requests: ActiveRequests,
    pub(crate) transcript_scroll: TranscriptScroll,
    latest_transcript_scroll: TranscriptScroll,
    full_transcript_scroll: TranscriptScroll,
    transcript_expansion: TranscriptExpansion,
    transcript_generation: u64,
    progressing_generation: u64,
    details: bool,

    turn_render_versions: Vec<u64>,
    next_turn_render_version: u64,
}

#[derive(Debug, Clone)]
pub struct PendingInput {
    command_id: String,
    text: TextPart,
    intent: mimir_types::PromptIntent,
}

impl PendingInput {
    pub fn text(&self) -> &str {
        self.text.content()
    }

    pub const fn intent(&self) -> mimir_types::PromptIntent {
        self.intent
    }
}

#[derive(Debug, Clone, Default)]
struct ProgressingTranscript {
    parts: Vec<TurnPart>,
    ids: ToolIdTracker,
    stream_blocks: HashMap<usize, ProgressingBlock>,
    /// Start of the next thinking block's time; summaries arrive in a burst, so their first delta measures ~0 s.
    clock_origin: Option<Instant>,
}

#[derive(Debug, Clone)]
struct ModelAttemptCheckpoint {
    part_count: usize,
    stream_blocks: HashMap<usize, ProgressingBlock>,
}

#[derive(Debug, Clone)]
struct ProgressingBlock {
    part_index: usize,
    kind: ProgressingBlockKind,
}

#[derive(Debug, Clone)]
enum ProgressingBlockKind {
    Text,
    Thinking,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TranscriptExpansion {
    #[default]
    None,
    LatestAssistant,
    FullSession,
}

impl TranscriptState {
    pub const fn transcript_generation(&self) -> u64 {
        self.transcript_generation
    }

    pub const fn progressing_generation(&self) -> u64 {
        self.progressing_generation
    }

    pub const fn transcript_expansion(&self) -> TranscriptExpansion {
        self.transcript_expansion
    }

    pub const fn transcript_expansion_is_open(&self) -> bool {
        !matches!(self.transcript_expansion, TranscriptExpansion::None)
    }

    pub fn has_progressing_parts(&self) -> bool {
        !self.progressing.is_empty()
    }

    pub fn has_live_parts(&self) -> bool {
        self.has_progressing_parts() || !self.active_requests.is_empty()
    }

    pub fn progressing_parts(&self) -> &[TurnPart] {
        self.progressing.parts()
    }

    /// Existing content stays before the boundary; later deltas target fresh parts after it.
    pub(crate) fn split_progressing_at_inline_boundary(&mut self, part: usize) -> bool {
        if self.progressing.parts.len() != part {
            return false;
        }
        let changed = self.progressing.split_active_stream_blocks();
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub fn active_thinking_animation_tick(&self) -> Option<u64> {
        self.progressing.active_thinking_animation_tick()
    }

    pub fn active_thinking_elapsed_secs(&self) -> Option<u64> {
        self.progressing.active_thinking_elapsed_secs()
    }

    pub const fn details(&self) -> bool {
        self.details
    }

    pub(crate) fn toggle_details(&mut self) {
        self.details = !self.details;
        self.mark_transcript_changed();
        self.mark_progressing_changed();
    }

    pub fn pending_inputs(&self) -> &[PendingInput] {
        &self.pending_inputs
    }

    pub fn active_requests(&self) -> &[ActiveRequest] {
        self.active_requests.requests()
    }

    pub fn active_user_request(&self) -> Option<&ActiveRequest> {
        self.active_requests.current()
    }

    pub(crate) fn clear_active_user_requests(&mut self) -> bool {
        let changed = self.active_requests.dismiss();
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn select_next_user_request_option(&mut self) -> bool {
        let changed = self.active_requests.select_next_option();
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn select_previous_user_request_option(&mut self) -> bool {
        let changed = self.active_requests.select_previous_option();
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn select_user_request_option(&mut self, index: usize) -> bool {
        let changed = self.active_requests.select_option(index);
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn select_highlighted_user_request_option(&mut self) -> bool {
        let changed = self.active_requests.select_highlighted_option();
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn selected_user_request_response(&self) -> Option<AskUserResponse> {
        self.active_requests.selected_response()
    }

    pub(crate) fn promote_answered_user_request(&mut self, response: AskUserResponse) -> bool {
        if let Some(request) = self
            .active_requests
            .current()
            .filter(|request| request.transient)
        {
            let id = request.id().to_string();
            if request.is_restored_question() {
                self.active_requests.keep_answer(id.clone(), response);
            }
            return self.settle_tool_approval(&id);
        }
        let Some(tool) = self.active_requests.complete_current(response) else {
            return false;
        };
        self.progressing.push_answered_user_request(tool);
        self.mark_progressing_changed();
        true
    }

    pub(crate) fn commit_current_user_request_answer(&mut self) -> bool {
        let changed = self.active_requests.commit_current_answer();
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn move_to_next_user_request_question(&mut self) -> bool {
        let changed = self.active_requests.move_to_next_question();
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn move_to_previous_user_request_question(&mut self) -> bool {
        let changed = self.active_requests.move_to_previous_question();
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn move_to_first_unanswered_user_request_question(&mut self) -> bool {
        let changed = self.active_requests.move_to_first_unanswered_question();
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn set_current_user_request_freeform_answer(&mut self, answer: String) -> bool {
        let changed = self.active_requests.set_current_freeform_answer(answer);
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn show_user_request_notes(&mut self) -> bool {
        let changed = self.active_requests.show_notes();
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn clear_user_request_notes_view(&mut self) -> bool {
        let changed = self.active_requests.clear_notes_view();
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn all_user_request_answers_committed(&self) -> bool {
        self.active_requests
            .current()
            .is_some_and(ActiveRequest::all_answers_committed)
    }

    pub fn transcript_scroll_offset(&self) -> usize {
        self.active_scroll().offset()
    }

    pub(crate) fn transcript_top_requested(&self) -> bool {
        self.active_scroll().top_requested()
    }

    pub fn is_sticky_bottom(&self) -> bool {
        self.active_scroll().is_sticky_bottom()
    }

    pub(crate) fn scroll_up(&mut self, rows: u16) {
        self.active_scroll_mut().scroll_up(rows);
    }

    pub(crate) fn scroll_down(&mut self, rows: u16) {
        self.active_scroll_mut().scroll_down(rows);
    }

    pub(crate) fn scroll_to_top(&mut self) {
        self.active_scroll_mut().scroll_to_top();
    }

    pub(crate) fn scroll_to_bottom(&mut self) {
        self.active_scroll_mut().scroll_to_bottom();
    }

    pub(crate) fn update_scroll_dimensions(&mut self, content_height: usize, viewport_height: u16) {
        self.active_scroll_mut()
            .update_dimensions(content_height, viewport_height);
    }

    pub(crate) fn push_user(&mut self, content: impl Into<TextPart>) {
        let cleared_requests = self.active_requests.dismiss();
        self.push_turn(TurnRole::User, vec![TurnPart::Text(content.into())]);
        if cleared_requests {
            self.mark_progressing_changed();
        }
    }

    pub(crate) fn replace_last_user_text(&mut self, expected: &str, replacement: TextPart) -> bool {
        let Some(index) = self.turns.len().checked_sub(1) else {
            return false;
        };
        let turn = &self.turns[index];
        if turn.role != TurnRole::User || turn.text_content() != expected {
            return false;
        }

        self.turns[index].parts = vec![TurnPart::Text(replacement)];
        self.mark_turn_render_changed(index);
        self.mark_transcript_changed();
        true
    }

    pub(crate) fn replace_pending_inputs(
        &mut self,
        inputs: Vec<(String, TextPart, mimir_types::PromptIntent)>,
    ) {
        self.pending_inputs.clear();
        for (command_id, text, intent) in inputs {
            if self.pending_input_index(&command_id).is_none() {
                self.pending_inputs.push(PendingInput {
                    command_id,
                    text,
                    intent,
                });
            }
        }
    }

    pub(crate) fn promote_pending_input(&mut self, command_id: &str) -> bool {
        let Some(index) = self.pending_input_index(command_id) else {
            return false;
        };
        let pending = self.pending_inputs.remove(index);
        self.push_turn(TurnRole::User, vec![TurnPart::Text(pending.text)]);
        true
    }

    pub(crate) fn discard_pending_input(&mut self, command_id: &str) -> bool {
        let Some(index) = self.pending_input_index(command_id) else {
            return false;
        };
        self.pending_inputs.remove(index);
        true
    }

    pub(crate) fn push_system(&mut self, content: impl Into<String>) {
        self.push_turn(
            TurnRole::System,
            vec![TurnPart::Text(TextPart::from(content.into()))],
        );
    }

    pub(crate) fn has_user_turn(&self) -> bool {
        self.turns.iter().any(|turn| turn.role == TurnRole::User)
    }

    pub(crate) fn ends_with_system(&self, content: &str) -> bool {
        self.turns.last().is_some_and(|turn| {
            turn.role == TurnRole::System
                && matches!(turn.parts.as_slice(), [TurnPart::Text(text)] if text.content() == content)
        })
    }

    pub(crate) fn push_keymaps(&mut self) {
        if !self
            .turns
            .last()
            .is_some_and(|turn| turn.parts == [TurnPart::Keymaps])
        {
            self.push_turn(TurnRole::System, vec![TurnPart::Keymaps]);
        }
    }

    pub(crate) fn push_plugin_notices(
        &mut self,
        notices: Vec<super::conversation::PluginNoticeRow>,
    ) {
        if !notices.is_empty() {
            self.push_turn(TurnRole::System, vec![TurnPart::PluginNotices(notices)]);
        }
    }

    pub(crate) fn push_subagent_completion(
        &mut self,
        completion: mimir_types::PromptCommandSubagentCompletion,
    ) {
        self.record_subagent_completion(completion, true);
    }

    pub(crate) fn record_subagent_completion(
        &mut self,
        completion: mimir_types::PromptCommandSubagentCompletion,
        delivered: bool,
    ) {
        use super::conversation::SubagentNotice;
        let run = &completion.run;
        let tool_call_id = self.update_subagent_launch(run);
        if merge_subagent_completion(
            &mut self.progressing.parts,
            &completion,
            delivered,
            tool_call_id.as_deref(),
        ) {
            self.mark_progressing_changed();
            return;
        }
        for index in (0..self.turns.len()).rev() {
            if merge_subagent_completion(
                &mut self.turns[index].parts,
                &completion,
                delivered,
                tool_call_id.as_deref(),
            ) {
                self.mark_turn_render_changed(index);
                self.mark_transcript_changed();
                return;
            }
        }
        // Foreground launches and an already retrieved result own their completion row.
        if self.turns.iter().flat_map(|turn| &turn.parts).chain(&self.progressing.parts).any(|part| {
            matches!(part, TurnPart::Tool(tool) if subagent_attempt_matches(tool, run)
                && (matches!(tool.input.subagent, Some(SubagentToolInput::Launch { background: false, .. }))
                    || subagent_result_is_completion(tool) && !tool.subagent_folded))
        }) {
            return;
        }
        self.push_subagent_notice(SubagentNotice::Completion {
            completion: Box::new(completion),
            delivered,
            tool_call_id,
        });
    }

    fn update_subagent_launch(&mut self, run: &SubagentRunPresentation) -> Option<String> {
        let mut tool_call_id = None;
        if let Some(tool) = find_subagent_launch_mut(&mut self.progressing.parts, run) {
            tool_call_id = Some(tool.id.clone());
            tool.presentation.subagent = Some(run.clone());
            tool.set_subagent_animation_owner(SubagentAnimationOwner::None);
            self.mark_progressing_changed();
        } else {
            for index in (0..self.turns.len()).rev() {
                if let Some(tool) = find_subagent_launch_mut(&mut self.turns[index].parts, run) {
                    tool_call_id = Some(tool.id.clone());
                    tool.presentation.subagent = Some(run.clone());
                    tool.set_subagent_animation_owner(SubagentAnimationOwner::None);
                    self.mark_turn_render_changed(index);
                    self.mark_transcript_changed();
                    break;
                }
            }
        }
        tool_call_id
    }

    pub(crate) fn push_subagent_notice(&mut self, notice: super::conversation::SubagentNotice) {
        if self.progressing.parts.is_empty() {
            if matches!(
                notice,
                super::conversation::SubagentNotice::Completion { .. }
            ) && let Some(turn) = self.turns.last_mut()
                && turn.parts.iter().all(|part| {
                    matches!(
                        part,
                        TurnPart::SubagentNotice(
                            super::conversation::SubagentNotice::Completion { .. }
                        )
                    )
                })
            {
                turn.parts.push(TurnPart::SubagentNotice(notice));
                self.mark_turn_render_changed(self.turns.len() - 1);
                self.mark_transcript_changed();
            } else {
                self.push_turn(TurnRole::Assistant, vec![TurnPart::SubagentNotice(notice)]);
            }
        } else {
            let waiting = self.progressing.parts.iter().find_map(|part| match part {
                TurnPart::SubagentNotice(super::conversation::SubagentNotice::Waiting(count)) => {
                    Some(*count)
                }
                _ => None,
            });
            self.set_subagent_waiting(0);
            self.progressing
                .parts
                .push(TurnPart::SubagentNotice(notice));
            if let Some(count) = waiting {
                self.set_subagent_waiting(count);
            }
            self.mark_progressing_changed();
        }
    }

    pub(crate) fn set_subagent_waiting(&mut self, remaining: usize) {
        use super::conversation::SubagentNotice;
        let previous = self
            .progressing
            .parts
            .iter()
            .find_map(|part| match part {
                TurnPart::SubagentNotice(SubagentNotice::Waiting(count)) => Some(*count),
                _ => None,
            })
            .unwrap_or(0);
        if previous != remaining {
            self.progressing.parts.retain(|part| {
                !matches!(part, TurnPart::SubagentNotice(SubagentNotice::Waiting(_)))
            });
            if remaining > 0 {
                self.progressing
                    .parts
                    .push(TurnPart::SubagentNotice(SubagentNotice::Waiting(remaining)));
            }
            self.mark_progressing_changed();
        }
    }

    pub(crate) fn push_shell(
        &mut self,
        command: impl Into<String>,
        output: impl Into<String>,
        is_error: bool,
        duration_ms: Option<u64>,
    ) {
        self.push_turn(
            TurnRole::User,
            vec![TurnPart::Shell(ShellTranscript::completed(
                command,
                output,
                is_error,
                duration_ms,
            ))],
        );
    }

    pub(crate) fn begin_live_shell(&mut self, command: &str) {
        self.push_turn(
            TurnRole::User,
            vec![TurnPart::Shell(ShellTranscript::live(command))],
        );
    }

    pub(crate) fn append_live_shell_output(&mut self, delta: &[u8]) -> bool {
        let Some((index, shell)) =
            self.turns
                .iter_mut()
                .enumerate()
                .rev()
                .find_map(|(index, turn)| {
                    turn.parts.iter_mut().rev().find_map(|part| match part {
                        TurnPart::Shell(shell) => Some((index, shell)),
                        _ => None,
                    })
                })
        else {
            return false;
        };
        if !shell.append_output(delta) {
            return false;
        }
        self.mark_turn_render_changed(index);
        self.mark_transcript_changed();
        true
    }

    pub(crate) fn finish_live_shell(
        &mut self,
        command: &str,
        output: impl Into<String>,
        is_error: bool,
        duration_ms: Option<u64>,
    ) {
        let output = output.into();
        let Some((index, shell)) =
            self.turns
                .iter_mut()
                .enumerate()
                .rev()
                .find_map(|(index, turn)| {
                    turn.parts.iter_mut().rev().find_map(|part| match part {
                        TurnPart::Shell(shell) if shell.command == command => Some((index, shell)),
                        _ => None,
                    })
                })
        else {
            self.push_shell(command, output, is_error, duration_ms);
            return;
        };
        shell.finish(output, is_error, duration_ms);
        self.mark_turn_render_changed(index);
        self.mark_transcript_changed();
    }

    pub(crate) fn begin_model_request(&mut self) {
        self.progressing.clock_origin = Some(Instant::now());
    }

    pub(crate) fn begin_model_attempt(&mut self) {
        self.model_attempt_checkpoint = Some(ModelAttemptCheckpoint {
            part_count: self.progressing.parts.len(),
            stream_blocks: self.progressing.stream_blocks.clone(),
        });
    }

    pub(crate) fn reset_model_attempt(&mut self) {
        let Some(checkpoint) = self.model_attempt_checkpoint.clone() else {
            return;
        };
        // Tool activity and notices can arrive independently of a failed attempt, so they are kept.
        let independent = self
            .progressing
            .parts
            .drain(checkpoint.part_count..)
            .filter(|part| !matches!(part, TurnPart::Text(_) | TurnPart::Thinking(_)))
            .collect::<Vec<_>>();
        self.progressing.parts.extend(independent);
        self.progressing.stream_blocks = checkpoint.stream_blocks;
        self.progressing.clock_origin = Some(Instant::now());
        self.mark_progressing_changed();
    }

    pub(crate) fn apply_stream_event(&mut self, event: &StreamEvent) -> bool {
        let changed = self.progressing.apply_stream_event(event);
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn sync_user_requests(
        &mut self,
        pending: impl IntoIterator<Item = (mimir_tools::ask_user::UserRequest, Option<String>)>,
    ) -> bool {
        let changed = self
            .active_requests
            .sync(pending.into_iter().map(|(request, child)| {
                let name = request
                    .approval
                    .as_ref()
                    .map_or(mimir_tools::tool_names::ASK_USER, |approval| {
                        approval.tool.as_str()
                    });
                (
                    user_request_update(&request.id, name, &request.questions),
                    child,
                )
            }));
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn settle_restored_question(&mut self) {
        if self.active_requests.settle_restored_question() {
            self.mark_progressing_changed();
        }
    }

    pub(crate) fn user_request_ready(&mut self, tool_call_id: &str, request_id: &str) {
        if let Some(tool) = self
            .active_requests
            .complete_answered(tool_call_id, request_id)
        {
            self.progressing.push_answered_user_request(tool);
            self.mark_progressing_changed();
            return;
        }
        if self.active_requests.ready(tool_call_id, request_id) {
            self.mark_progressing_changed();
        }
    }

    pub(crate) fn start_tool_approval(
        &mut self,
        id: &str,
        name: &str,
        questions: &[mimir_tools::ask_user::AskUserQuestion],
    ) {
        if self
            .active_requests
            .start_approval(user_request_update(id, name, questions))
        {
            self.mark_progressing_changed();
        }
    }

    pub(crate) fn settle_tool_approval(&mut self, id: &str) -> bool {
        let changed = self.active_requests.finish_tool(id);
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    /// Unfinished invocations the controller still owns are running, not interrupted.
    pub(crate) fn restore_live_invocations(&mut self, invocations: &[String]) {
        for index in 0..self.turns.len() {
            let mut changed = false;
            for part in &mut self.turns[index].parts {
                if let TurnPart::Tool(tool) = part
                    && tool
                        .invocation_id
                        .as_ref()
                        .is_some_and(|id| invocations.contains(id))
                {
                    tool.resume_live();
                    changed = true;
                }
            }
            if changed {
                self.mark_turn_render_changed(index);
                self.mark_transcript_changed();
            }
        }
    }

    fn update_running_tool(
        &mut self,
        id: &str,
        update: impl FnOnce(&mut ToolCall) -> bool,
    ) -> bool {
        if let Some(tool) = find_tool_by_id_mut(&mut self.progressing.parts, id)
            .filter(|tool| tool.status == ToolStatus::Running)
        {
            let changed = update(tool);
            if changed {
                self.mark_progressing_changed();
            }
            return changed;
        }
        for index in (0..self.turns.len()).rev() {
            if let Some(tool) = find_tool_by_id_mut(&mut self.turns[index].parts, id)
                .filter(|tool| tool.status == ToolStatus::Running)
            {
                let changed = update(tool);
                if changed {
                    self.mark_turn_render_changed(index);
                    self.mark_transcript_changed();
                }
                return changed;
            }
        }
        false
    }

    pub(crate) fn start_tool(&mut self, update: ToolStartedUpdate) -> bool {
        if update.display_kind() == ToolDisplayKind::UserRequest {
            let changed = self.active_requests.start_tool(update);
            if changed {
                self.mark_progressing_changed();
            }
            return changed;
        }

        if let Some(invocation) = &update.invocation_id
            && self.turns.iter().flat_map(|turn| &turn.parts).any(|part| {
                matches!(part,
                TurnPart::Tool(tool) if tool.invocation_id.as_ref() == Some(invocation))
            })
        {
            return false;
        }
        let changed = self.progressing.start_tool(update);
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn finish_tool_with_artifact_root(
        &mut self,
        tool: &FinishedTool,
        artifact_root: Option<&std::path::Path>,
    ) -> bool {
        if self.active_requests.has_seen_tool_id(&tool.id)
            && self.active_requests.finish_tool(&tool.id)
        {
            self.mark_progressing_changed();
            return true;
        }

        let Ok(mut restoration) = decode_tool_finish_restoration(tool, artifact_root) else {
            return self.progressing.finish_invalid_tool(tool);
        };
        // Live events already carry exact display output; only persisted transcripts need artifacts.
        restoration.use_live_output(&tool.result);
        for index in (0..self.turns.len()).rev() {
            if let Some(existing) = self.turns[index]
                .parts
                .iter_mut()
                .find_map(|part| match part {
                    TurnPart::Tool(existing)
                        if existing.invocation_id.as_deref()
                            == Some(tool.invocation_id.as_str()) =>
                    {
                        Some(existing)
                    }
                    _ => None,
                })
            {
                if matches!(existing.status, ToolStatus::Done | ToolStatus::Error)
                    && !existing.is_provisionally_completed()
                {
                    return false;
                }
                existing.finish_with_restoration(tool, restoration);
                self.mark_turn_render_changed(index);
                self.mark_transcript_changed();
                return true;
            }
        }
        self.finish_progressing_tool(tool, restoration)
    }

    fn finish_progressing_tool(
        &mut self,
        tool: &FinishedTool,
        restoration: ToolFinishRestoration,
    ) -> bool {
        let changed = self.progressing.finish_tool(tool, restoration);
        if !changed {
            return false;
        }

        if let Some(truncated) = find_tool_by_id_mut(&mut self.progressing.parts, &tool.id)
            .filter(|tool| subagent_result_is_completion(tool))
            .and_then(|tool| tool.output_projection.as_ref())
            .map(|projection| !projection.reductions.is_empty())
            && let Some(run) = &tool.presentation.subagent
        {
            self.update_subagent_launch(run);
            let mut folded = deliver_subagent_result(
                &mut self.progressing.parts,
                run,
                &tool.model_result,
                truncated,
            );
            for index in 0..self.turns.len() {
                if deliver_subagent_result(
                    &mut self.turns[index].parts,
                    run,
                    &tool.model_result,
                    truncated,
                ) {
                    folded = true;
                    self.mark_turn_render_changed(index);
                    self.mark_transcript_changed();
                }
            }
            folded |= self.turns.iter().flat_map(|turn| &turn.parts).chain(&self.progressing.parts).any(|part| matches!(part,
                TurnPart::Tool(prior) if subagent_attempt_matches(prior, run)
                    && (matches!(prior.input.subagent, Some(SubagentToolInput::Launch { background: false, .. }))
                        || prior.id != tool.id && subagent_result_is_completion(prior) && !prior.subagent_folded)
            ));
            if folded
                && let Some(result) = find_tool_by_id_mut(&mut self.progressing.parts, &tool.id)
            {
                result.subagent_folded = true;
            }
        }

        let control = find_tool_by_id_mut(&mut self.progressing.parts, &tool.id)
            .and_then(|tool| subagent_guidance_target(tool));
        let mut matched_turn = None;
        let mut control_matched = false;
        if let Some(run) = control {
            if let Some(task) = find_subagent_launch_mut(&mut self.progressing.parts, &run) {
                task.subagent_steered = true;
                control_matched = true;
            } else {
                for index in (0..self.turns.len()).rev() {
                    if let Some(task) = find_subagent_launch_mut(&mut self.turns[index].parts, &run)
                    {
                        task.subagent_steered = true;
                        matched_turn = Some(index);
                        control_matched = true;
                        break;
                    }
                }
            }
            if control_matched
                && let Some(control_tool) =
                    find_tool_by_id_mut(&mut self.progressing.parts, &tool.id)
            {
                control_tool.subagent_folded = true;
            }
        }
        if let Some(index) = matched_turn {
            self.mark_turn_render_changed(index);
            self.mark_transcript_changed();
        }
        self.mark_progressing_changed();
        true
    }

    #[cfg(test)]
    pub(crate) fn finish_tool(&mut self, tool: &FinishedTool) -> bool {
        self.finish_tool_with_artifact_root(tool, None)
    }
    pub(crate) fn update_tool_completion_status(&mut self, id: &str, is_error: bool) -> bool {
        if id.is_empty() {
            return false;
        }
        self.update_running_tool(id, |tool| {
            // A shell stays running until its authoritative process outcome.
            if tool.name == mimir_tools::tool_names::SHELL {
                return false;
            }
            tool.set_provisional_completion(is_error);
            true
        })
    }

    pub(crate) fn update_tool_progress(&mut self, id: &str, text: &str) -> bool {
        self.update_running_tool(id, |tool| tool.set_live_output(text))
    }

    pub(crate) fn style_tool(&mut self, id: &str, style: &mimir_types::ToolRowStyle) -> bool {
        self.update_running_tool(id, |tool| {
            let mut presentation = tool.presentation.clone();
            style.apply(&mut presentation);
            if presentation == tool.presentation {
                return false;
            }
            tool.presentation = presentation;
            true
        })
    }

    pub(crate) fn append_tool_output(&mut self, id: &str, bytes: &[u8]) -> bool {
        self.update_running_tool(id, |tool| tool.append_live_output(bytes))
    }

    pub(crate) fn update_live_subagent(
        &mut self,
        parent_tool_call_id: Option<&str>,
        output: &str,
        run: &SubagentRunPresentation,
        animation_owner: SubagentAnimationOwner,
    ) -> LiveSubagentUpdate {
        fn find<'a>(
            parts: &'a mut [TurnPart],
            parent_tool_call_id: Option<&str>,
            run: &SubagentRunPresentation,
        ) -> Option<&'a mut ToolCall> {
            if let Some(invocation_id) = parent_tool_call_id {
                return parts.iter_mut().find_map(|part| match part {
                    TurnPart::Tool(tool)
                        if tool.invocation_id.as_deref() == Some(invocation_id) =>
                    {
                        Some(tool)
                    }
                    _ => None,
                });
            }
            find_subagent_launch_mut(parts, run)
        }
        if let Some(tool) = find(&mut self.progressing.parts, parent_tool_call_id, run) {
            let changed = update_live_subagent_tool(tool, output, run, animation_owner);
            if changed {
                self.mark_progressing_changed();
            }
            return LiveSubagentUpdate {
                matched: true,
                changed,
            };
        }

        for index in (0..self.turns.len()).rev() {
            if let Some(tool) = find(&mut self.turns[index].parts, parent_tool_call_id, run) {
                let changed = update_live_subagent_tool(tool, output, run, animation_owner);
                if changed {
                    self.mark_turn_render_changed(index);
                    self.mark_transcript_changed();
                }
                return LiveSubagentUpdate {
                    matched: true,
                    changed,
                };
            }
        }
        LiveSubagentUpdate {
            matched: false,
            changed: false,
        }
    }

    pub(crate) fn track_plan_progress(&mut self, items: &[mimir_tools::status_update::StatusItem]) {
        let Some((index, card)) =
            self.turns
                .iter_mut()
                .enumerate()
                .rev()
                .find_map(|(index, turn)| {
                    turn.parts.iter_mut().rev().find_map(|part| match part {
                        TurnPart::Plan(card) if card.complete => Some((index, card)),
                        _ => None,
                    })
                })
        else {
            return;
        };
        if card.track(items) {
            self.mark_turn_render_changed(index);
            self.mark_transcript_changed();
        }
    }

    pub(crate) fn apply_tool_result_compaction(
        &mut self,
        compaction: ToolResultCompaction,
    ) -> bool {
        let Some(tool_call_id) = compaction
            .tool_call_id
            .clone()
            .filter(|tool_call_id| !tool_call_id.is_empty())
        else {
            return false;
        };

        if self
            .progressing
            .apply_tool_result_compaction(&tool_call_id, compaction.clone())
        {
            self.mark_progressing_changed();
            return true;
        }

        for index in (0..self.turns.len()).rev() {
            if let Some(tool) = find_tool_by_id_mut(&mut self.turns[index].parts, &tool_call_id) {
                tool.add_model_compaction(compaction);
                self.mark_turn_render_changed(index);
                self.mark_transcript_changed();
                return true;
            }
        }

        false
    }

    pub(crate) fn upsert_history_checkpoint(&mut self, notice: super::HistoryCheckpointNotice) {
        if let Some((turn_index, existing)) =
            self.turns
                .iter_mut()
                .enumerate()
                .rev()
                .find_map(|(index, turn)| {
                    turn.parts.iter_mut().find_map(|part| match part {
                        TurnPart::Checkpoint(existing) if existing.same_checkpoint(&notice) => {
                            Some((index, existing))
                        }
                        _ => None,
                    })
                })
        {
            if *existing != notice {
                existing.merge_from(notice);
                self.mark_turn_render_changed(turn_index);
                self.mark_transcript_changed();
            }
            return;
        }
        self.push_turn(TurnRole::System, vec![TurnPart::Checkpoint(notice)]);
    }

    pub(crate) fn commit_assistant(&mut self) -> bool {
        self.set_subagent_waiting(0);
        self.model_attempt_checkpoint = None;
        if self.progressing.is_empty() {
            return false;
        }

        let parts = super::conversation::split_plan_blocks(self.progressing.take_parts());
        self.mark_progressing_changed();
        if parts.is_empty() {
            return false;
        }

        self.turns.push(Turn {
            role: TurnRole::Assistant,
            parts,
        });

        self.push_turn_render_version();
        self.supersede_earlier_plan_cards();
        self.mark_transcript_changed();
        true
    }

    fn supersede_earlier_plan_cards(&mut self) {
        let mut latest_seen = false;
        let mut changed = Vec::new();
        for (index, turn) in self.turns.iter_mut().enumerate().rev() {
            for part in turn.parts.iter_mut().rev() {
                let TurnPart::Plan(card) = part else {
                    continue;
                };
                if !card.complete {
                    continue;
                }
                if latest_seen && !card.superseded {
                    card.superseded = true;
                    changed.push(index);
                }
                latest_seen = true;
            }
        }
        for index in changed {
            self.mark_turn_render_changed(index);
        }
    }

    pub(crate) fn append_work_duration_to_latest_assistant(
        &mut self,
        duration: Option<Duration>,
    ) -> bool {
        let Some(duration) =
            duration.filter(|duration| duration.as_secs() > WORK_DURATION_LABEL_THRESHOLD_SECS)
        else {
            return false;
        };
        let Some(turn) = self
            .turns
            .last_mut()
            .filter(|turn| turn.role == TurnRole::Assistant)
        else {
            return false;
        };
        if !assistant_turn_has_visible_part(turn) {
            return false;
        }
        if turn
            .parts
            .last()
            .is_some_and(|part| matches!(part, TurnPart::WorkDuration(_)))
        {
            return false;
        }

        turn.parts.push(TurnPart::WorkDuration(duration));
        let turn_index = self.turns.len().saturating_sub(1);
        self.mark_turn_render_changed(turn_index);
        self.mark_transcript_changed();
        true
    }

    #[cfg(test)]
    pub(crate) fn replace_history(&mut self, messages: &[Message]) {
        self.replace_history_turns(turns_from_messages(messages));
    }

    pub(crate) fn replace_history_display_items_with_artifact_root(
        &mut self,
        session_id: &str,
        items: &[mimir_memory::SessionDisplayEntry],
        artifact_root: &std::path::Path,
        plan_root: &std::path::Path,
    ) {
        self.replace_history_turns(turns_from_display_items_with_artifact_root(
            session_id,
            items,
            Some(artifact_root),
            Some(plan_root),
        ));
    }

    fn replace_history_turns(&mut self, turns: Vec<Turn>) {
        self.turns = turns;
        self.supersede_earlier_plan_cards();
        self.details = false;
        self.progressing.clear();
        self.model_attempt_checkpoint = None;
        self.pending_inputs.clear();
        self.active_requests.clear();
        self.reset_turn_render_versions();

        self.mark_transcript_changed();
        self.mark_progressing_changed();
        self.close_expansion();
        self.reset_scrolls_to_bottom();
    }

    pub(crate) fn turn_render_version(&self, index: usize) -> u64 {
        self.turn_render_versions
            .get(index)
            .copied()
            .unwrap_or(self.transcript_generation)
    }

    pub(crate) const fn mark_transcript_changed(&mut self) {
        self.transcript_generation = self.transcript_generation.saturating_add(1);
    }

    pub(crate) const fn mark_progressing_changed(&mut self) {
        self.progressing_generation = self.progressing_generation.saturating_add(1);
    }

    pub(crate) fn reset_scrolls_to_bottom(&mut self) {
        self.transcript_scroll.scroll_to_bottom();
        self.latest_transcript_scroll.scroll_to_bottom();
        self.full_transcript_scroll.scroll_to_bottom();
    }

    pub(crate) const fn close_expansion(&mut self) {
        self.transcript_expansion = TranscriptExpansion::None;
    }

    pub(crate) fn open_latest_assistant(&mut self) {
        self.transcript_expansion = TranscriptExpansion::LatestAssistant;
        self.latest_transcript_scroll.scroll_to_bottom();
    }

    pub(crate) fn show_full_session(&mut self) -> bool {
        if !self.transcript_expansion_is_open() {
            return false;
        }

        self.transcript_expansion = TranscriptExpansion::FullSession;
        self.full_transcript_scroll.scroll_to_bottom();
        true
    }

    pub(crate) fn close_expansion_if_open(&mut self) -> bool {
        if !self.transcript_expansion_is_open() {
            return false;
        }

        self.transcript_expansion = TranscriptExpansion::None;
        true
    }

    const fn active_scroll(&self) -> TranscriptScroll {
        match self.transcript_expansion {
            TranscriptExpansion::None => self.transcript_scroll,
            TranscriptExpansion::LatestAssistant => self.latest_transcript_scroll,
            TranscriptExpansion::FullSession => self.full_transcript_scroll,
        }
    }

    fn active_scroll_mut(&mut self) -> &mut TranscriptScroll {
        match self.transcript_expansion {
            TranscriptExpansion::None => &mut self.transcript_scroll,
            TranscriptExpansion::LatestAssistant => &mut self.latest_transcript_scroll,
            TranscriptExpansion::FullSession => &mut self.full_transcript_scroll,
        }
    }

    fn push_turn(&mut self, role: TurnRole, parts: Vec<TurnPart>) {
        self.turns.push(Turn { role, parts });

        self.push_turn_render_version();
        self.mark_transcript_changed();
    }

    fn push_turn_render_version(&mut self) {
        let version = self.allocate_turn_render_version();
        self.turn_render_versions.push(version);
    }

    fn mark_turn_render_changed(&mut self, index: usize) {
        let version = self.allocate_turn_render_version();
        if let Some(slot) = self.turn_render_versions.get_mut(index) {
            *slot = version;
        } else {
            self.reset_turn_render_versions();
        }
    }

    fn reset_turn_render_versions(&mut self) {
        self.turn_render_versions.clear();
        for _ in 0..self.turns.len() {
            let version = self.allocate_turn_render_version();
            self.turn_render_versions.push(version);
        }
    }

    fn allocate_turn_render_version(&mut self) -> u64 {
        let version = self.next_turn_render_version;
        self.next_turn_render_version = self.next_turn_render_version.saturating_add(1).max(1);
        version
    }

    fn pending_input_index(&self, command_id: &str) -> Option<usize> {
        self.pending_inputs
            .iter()
            .position(|turn| turn.command_id == command_id)
    }
}

fn user_request_update(
    id: &str,
    name: &str,
    questions: &[mimir_tools::ask_user::AskUserQuestion],
) -> ToolStartedUpdate {
    ToolStartedUpdate::from_arguments(
        id,
        name,
        &serde_json::json!({"questions": questions}),
        ToolPresentation::new(ToolDisplayKind::UserRequest, "Ask user"),
    )
}

fn assistant_turn_has_visible_part(turn: &Turn) -> bool {
    turn.parts.iter().any(|part| match part {
        TurnPart::Text(text) => !text.trim().is_empty(),
        TurnPart::Tool(tool) => !tool.presentation.quiet || tool.status == ToolStatus::Error,
        TurnPart::Plan(_) => true,
        TurnPart::Thinking(_)
        | TurnPart::WorkDuration(_)
        | TurnPart::Shell(_)
        | TurnPart::Checkpoint(_)
        | TurnPart::SubagentNotice(_)
        | TurnPart::PluginSnapshot(_)
        | TurnPart::PluginNotices(_)
        | TurnPart::Keymaps
        | TurnPart::BranchSummary(_) => false,
    })
}

impl Default for TranscriptState {
    fn default() -> Self {
        Self {
            turns: Vec::new(),
            progressing: ProgressingTranscript::default(),

            model_attempt_checkpoint: None,
            pending_inputs: Vec::new(),
            active_requests: ActiveRequests::default(),
            transcript_scroll: TranscriptScroll::new(),
            latest_transcript_scroll: TranscriptScroll::new(),
            full_transcript_scroll: TranscriptScroll::new(),
            transcript_expansion: TranscriptExpansion::None,
            transcript_generation: 0,
            progressing_generation: 0,
            details: false,

            turn_render_versions: Vec::new(),
            next_turn_render_version: 1,
        }
    }
}

impl ProgressingTranscript {
    fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    fn parts(&self) -> &[TurnPart] {
        &self.parts
    }

    fn active_thinking_animation_tick(&self) -> Option<u64> {
        self.active_thinking().map(ThinkingPart::animation_tick)
    }

    fn active_thinking_elapsed_secs(&self) -> Option<u64> {
        self.active_thinking()
            .map(ThinkingPart::display_elapsed_secs)
    }

    fn active_thinking(&self) -> Option<&ThinkingPart> {
        self.stream_blocks.values().find_map(|block| {
            matches!(block.kind, ProgressingBlockKind::Thinking)
                .then_some(block.part_index)
                .and_then(|part_index| self.parts.get(part_index))
                .and_then(|part| match part {
                    TurnPart::Thinking(thinking) => Some(thinking),
                    _ => None,
                })
        })
    }

    fn push_answered_user_request(&mut self, tool: ToolCall) {
        self.ids.track(&tool.id);
        self.parts.push(TurnPart::Tool(tool));
    }

    fn apply_stream_event(&mut self, event: &StreamEvent) -> bool {
        match event {
            StreamEvent::ContentBlockStart {
                index, block_type, ..
            } => self.start_content_block(*index, block_type),
            StreamEvent::TextDelta { index, text } => self.push_indexed_text(*index, text),
            StreamEvent::ThinkingDelta {
                index,
                thinking,
                kind,
            } => self.push_indexed_thinking(*index, thinking, *kind),
            StreamEvent::InputJsonDelta { .. } => false,
            StreamEvent::ContentBlockStop { index } => self.finish_content_block(*index),
        }
    }
    fn split_active_stream_blocks(&mut self) -> bool {
        let mut active = self
            .stream_blocks
            .iter()
            .map(|(index, block)| (*index, block.part_index, block.kind.clone()))
            .collect::<Vec<_>>();
        active.sort_by_key(|(_, part_index, _)| *part_index);
        let tool_continuations = self
            .parts
            .iter_mut()
            .filter_map(|part| match part {
                TurnPart::Tool(tool) => tool.take_inline_continuation().map(TurnPart::Tool),
                _ => None,
            })
            .collect::<Vec<_>>();
        if active.is_empty() && tool_continuations.is_empty() {
            return false;
        }
        for (index, _, kind) in active {
            let part_index = self.parts.len();
            let part = match kind {
                ProgressingBlockKind::Text => TurnPart::Text(String::new().into()),
                ProgressingBlockKind::Thinking => {
                    let thinking_kind = self
                        .stream_blocks
                        .get(&index)
                        .and_then(|block| self.parts.get(block.part_index))
                        .and_then(|part| match part {
                            TurnPart::Thinking(thinking) => Some(thinking.kind),
                            _ => None,
                        })
                        .unwrap_or(ThinkingKind::Hidden);
                    TurnPart::Thinking(ThinkingPart::streaming(
                        String::new(),
                        thinking_kind,
                        Instant::now(),
                    ))
                }
            };
            self.parts.push(part);
            if let Some(block) = self.stream_blocks.get_mut(&index) {
                block.part_index = part_index;
            }
        }
        self.parts.extend(tool_continuations);

        true
    }

    fn finish_content_block(&mut self, index: usize) -> bool {
        let Some(block) = self.stream_blocks.remove(&index) else {
            return false;
        };
        self.clock_origin = Some(Instant::now());
        let Some(TurnPart::Thinking(thinking)) = self.parts.get_mut(block.part_index) else {
            return false;
        };
        thinking.finish();
        true
    }

    fn start_content_block(&mut self, index: usize, block_type: &str) -> bool {
        match block_type {
            "text" => {
                self.ensure_text_part(index);
                false
            }
            "thinking" => {
                self.ensure_thinking_part(index, ThinkingKind::Hidden);
                true
            }
            _ => false,
        }
    }

    fn push_indexed_text(&mut self, index: usize, text: &str) -> bool {
        if text.is_empty() {
            return false;
        }

        let part_index = self.ensure_text_part(index);
        let Some(TurnPart::Text(existing)) = self.parts.get_mut(part_index) else {
            return false;
        };
        existing.push_str(text);
        true
    }

    fn ensure_text_part(&mut self, index: usize) -> usize {
        if let Some(block) = self.stream_blocks.get(&index)
            && matches!(block.kind, ProgressingBlockKind::Text)
        {
            return block.part_index;
        }

        let part_index = self.parts.len();
        self.parts.push(TurnPart::Text(String::new().into()));
        self.stream_blocks.insert(
            index,
            ProgressingBlock {
                part_index,
                kind: ProgressingBlockKind::Text,
            },
        );
        part_index
    }

    fn push_indexed_thinking(&mut self, index: usize, thinking: &str, kind: ThinkingKind) -> bool {
        if thinking.is_empty() {
            return false;
        }

        let part_index = self.ensure_thinking_part(index, kind);
        let Some(TurnPart::Thinking(existing)) = self.parts.get_mut(part_index) else {
            return false;
        };
        match (existing.kind, kind) {
            (previous, ThinkingKind::Hidden) if previous.is_visible() => false,
            (ThinkingKind::Hidden, ThinkingKind::Full) => {
                // Streamed whole: the wait before it was not thinking.
                *existing = ThinkingPart::streaming(thinking, kind, Instant::now());
                true
            }
            (ThinkingKind::Hidden, visible) if visible.is_visible() => {
                existing.content = thinking.to_string();
                existing.kind = kind;
                true
            }
            _ => {
                existing.content.push_str(thinking);
                existing.kind = kind;
                true
            }
        }
    }

    fn ensure_thinking_part(&mut self, index: usize, kind: ThinkingKind) -> usize {
        if let Some(block) = self.stream_blocks.get(&index)
            && matches!(block.kind, ProgressingBlockKind::Thinking)
        {
            return block.part_index;
        }

        let part_index = self.parts.len();
        self.parts.push(TurnPart::Thinking(ThinkingPart::streaming(
            String::new(),
            kind,
            self.clock_origin.unwrap_or_else(Instant::now),
        )));
        self.stream_blocks.insert(
            index,
            ProgressingBlock {
                part_index,
                kind: ProgressingBlockKind::Thinking,
            },
        );
        part_index
    }

    fn start_tool(&mut self, update: ToolStartedUpdate) -> bool {
        if self.ids.has_seen(&update.id) {
            return false;
        }
        self.ids.track(&update.id);
        self.parts
            .push(TurnPart::Tool(ToolCall::from_started(update)));
        true
    }

    fn finish_tool(&mut self, finished: &FinishedTool, restoration: ToolFinishRestoration) -> bool {
        if self.ids.is_completed(&finished.id) {
            return false;
        }

        if let Some(tool) = find_tool_mut(&mut self.parts, &finished.id, &finished.name) {
            tool.finish_with_restoration(finished, restoration);
            self.ids.complete(&finished.id);
            true
        } else if finished.id.is_empty() {
            false
        } else {
            self.ids.track(&finished.id);
            let mut tool = ToolCall::from_started(ToolStartedUpdate {
                id: finished.id.clone(),
                invocation_id: Some(finished.invocation_id.clone()),
                name: finished.name.clone(),
                input: ToolInput::default(),
                presentation: finished.presentation.clone(),
            });
            tool.finish_with_restoration(finished, restoration);
            tool.status = ToolStatus::Error;
            tool.set_complete_output(
                "Tool lifecycle error: received completion without a matching start",
            );
            self.parts.push(TurnPart::Tool(tool));
            self.ids.complete(&finished.id);
            true
        }
    }

    fn finish_invalid_tool(&mut self, finished: &FinishedTool) -> bool {
        let Some(tool) = find_tool_mut(&mut self.parts, &finished.id, &finished.name) else {
            return false;
        };
        tool.finish_invalid(finished);
        self.ids.complete(&finished.id);
        true
    }

    fn apply_tool_result_compaction(
        &mut self,
        tool_call_id: &str,
        compaction: ToolResultCompaction,
    ) -> bool {
        let Some(tool) = find_tool_by_id_mut(&mut self.parts, tool_call_id) else {
            return false;
        };
        tool.add_model_compaction(compaction);
        true
    }

    fn settle_thinking(&mut self) {
        for part in &mut self.parts {
            if let TurnPart::Thinking(thinking) = part {
                thinking.settle();
            }
        }
    }

    fn take_parts(&mut self) -> Vec<TurnPart> {
        self.settle_thinking();
        self.ids.clear();
        self.stream_blocks.clear();
        self.clock_origin = None;
        let mut parts = std::mem::take(&mut self.parts)
            .into_iter()
            .filter(|part| match part {
                TurnPart::Text(text) => !text.is_empty(),
                TurnPart::Thinking(thinking) => {
                    (!thinking.content.is_empty() || thinking.is_stopped())
                        && !thinking.is_negligible()
                }
                TurnPart::Tool(_)
                | TurnPart::Plan(_)
                | TurnPart::WorkDuration(_)
                | TurnPart::Shell(_)
                | TurnPart::Checkpoint(_)
                | TurnPart::SubagentNotice(_)
                | TurnPart::PluginSnapshot(_)
                | TurnPart::PluginNotices(_)
                | TurnPart::Keymaps
                | TurnPart::BranchSummary(_) => true,
            })
            .collect::<Vec<_>>();
        for part in &mut parts {
            let TurnPart::Tool(tool) = part else {
                continue;
            };
            if tool.status == ToolStatus::Running || tool.is_provisionally_completed() {
                tool.interrupt_before_completion();
            }
        }
        parts
    }

    fn clear(&mut self) {
        self.parts.clear();
        self.ids.clear();
        self.stream_blocks.clear();
        self.clock_origin = None;
    }
}
