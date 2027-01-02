// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use std::{borrow::Cow, collections::HashMap, ops::Range};

use mimir_agent::events::ToolResultCompaction;
use mimir_agent::{FinishedTool, RestoredToolDisplaySource, ToolOutputProjection};
use mimir_memory::{PlanLifecycleStatus, SessionDisplayItem, SessionPlanLifecycle};
use mimir_tools::ask_user::{AskUserQuestion, AskUserResponse};
use mimir_tools::status_update::StatusItem;
use mimir_tools::{ShellExecutionMetadata, ToolDisplayKind, ToolOutputProfile, ToolPresentation};
use mimir_types::{
    ContentBlock, Message, PromptCommandTextRange, Role, ThinkingKind,
    USER_SELECTED_MENTION_RANGES_KEY,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::plan::{PlanArtifactSnapshot, PlanStore};

use super::HistoryCheckpointNotice;

mod live_output;
mod plan_card;
pub use plan_card::PlanCard;
pub(crate) use plan_card::split_plan_blocks;
mod tool_input;

use live_output::{OutputState, shown_part};
pub(crate) use live_output::{SHOWN_MAX_CHARS, SHOWN_MAX_LINES};

#[derive(Debug, Clone, PartialEq)]
pub struct Turn {
    pub role: TurnRole,
    pub parts: Vec<TurnPart>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextPart {
    content: String,
    selected_mention_ranges: Vec<Range<usize>>,
}

impl TextPart {
    pub fn new(
        content: impl Into<String>,
        selected_mention_ranges: impl IntoIterator<Item = Range<usize>>,
    ) -> Self {
        let content = content.into();
        let mut selected_mention_ranges = selected_mention_ranges
            .into_iter()
            .filter(|range| valid_selected_mention_range(&content, range))
            .collect::<Vec<_>>();
        selected_mention_ranges.sort_unstable_by_key(|range| (range.start, range.end));
        selected_mention_ranges.dedup();
        let mut previous_end = 0;
        selected_mention_ranges.retain(|range| {
            if range.start < previous_end {
                return false;
            }
            previous_end = range.end;
            true
        });
        Self {
            content,
            selected_mention_ranges,
        }
    }

    pub fn content(&self) -> &str {
        &self.content
    }

    pub fn selected_mention_ranges(&self) -> &[Range<usize>] {
        &self.selected_mention_ranges
    }

    pub(crate) fn push_str(&mut self, text: &str) {
        self.content.push_str(text);
    }
}

impl From<String> for TextPart {
    fn from(content: String) -> Self {
        Self::new(content, [])
    }
}

impl From<&str> for TextPart {
    fn from(content: &str) -> Self {
        Self::from(content.to_string())
    }
}

impl std::ops::Deref for TextPart {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        self.content()
    }
}

fn valid_selected_mention_range(content: &str, range: &Range<usize>) -> bool {
    range.start < range.end
        && content.is_char_boundary(range.start)
        && content.is_char_boundary(range.end)
        && content
            .get(range.clone())
            .is_some_and(|mention| mention.starts_with('@') && mention.len() > 1)
}

#[derive(Debug, Clone, PartialEq)]
#[expect(
    clippy::large_enum_variant,
    reason = "transcript state keeps tool calls inline for straightforward mutation and matching"
)]
pub enum TurnPart {
    /// Native help, display-only: never persisted or sent to the model.
    Keymaps,
    Text(TextPart),
    Thinking(ThinkingPart),
    Tool(ToolCall),
    Plan(PlanCard),
    WorkDuration(Duration),
    Shell(ShellTranscript),
    Checkpoint(HistoryCheckpointNotice),
    BranchSummary(String),
    PluginSnapshot(Box<mimir_memory::PluginDisplaySnapshot>),
    PluginNotices(Vec<PluginNoticeRow>),

    SubagentNotice(SubagentNotice),
}

/// The notice body stays model-only.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize)]
pub struct PluginNoticeRow {
    pub plugin: String,
    /// The plugin's display name; empty in records that predate it.
    #[serde(default)]
    pub name: String,
    pub title: String,
    /// Notices that did not wake the session are quiet.
    #[serde(default)]
    pub wake: bool,
}

impl PluginNoticeRow {
    pub(crate) fn from_details(details: &Value) -> Vec<Self> {
        details
            .get(mimir_types::USER_PLUGIN_NOTICES_KEY)
            .cloned()
            .and_then(|rows| serde_json::from_value(rows).ok())
            .unwrap_or_default()
    }
}

impl From<&mimir_types::PluginNotice> for PluginNoticeRow {
    fn from(notice: &mimir_types::PluginNotice) -> Self {
        Self {
            plugin: notice.plugin.clone(),
            name: notice.name.clone(),
            title: notice.title.clone(),
            wake: notice.wake,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum SubagentNotice {
    Waiting(usize),
    Completion {
        completion: Box<mimir_types::PromptCommandSubagentCompletion>,
        delivered: bool,
        tool_call_id: Option<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThinkingPart {
    pub content: String,
    pub kind: ThinkingKind,
    duration_ms: u64,
    observed_at: Option<Instant>,
    stopped: bool,
}

impl ThinkingPart {
    /// Keeps reasoning time from before this part was visible, but starts the live timer at first observation.
    pub fn streaming(
        content: impl Into<String>,
        kind: ThinkingKind,
        reasoning_started_at: Instant,
    ) -> Self {
        let observed_at = Instant::now();
        Self {
            content: content.into(),
            kind,
            duration_ms: u64::try_from(
                observed_at
                    .saturating_duration_since(reasoning_started_at)
                    .as_millis(),
            )
            .unwrap_or(u64::MAX),
            observed_at: Some(observed_at),
            stopped: false,
        }
    }

    pub fn completed(content: impl Into<String>, kind: ThinkingKind, duration_ms: u64) -> Self {
        Self {
            content: content.into(),
            kind,
            duration_ms,
            observed_at: None,
            stopped: true,
        }
    }

    pub fn duration_ms(&self) -> u64 {
        self.duration_ms.saturating_add(self.live_duration_ms())
    }

    /// Live headers count from observation; completed ones show the whole reasoning duration.
    pub fn display_elapsed_secs(&self) -> u64 {
        if self.is_active() {
            self.live_duration_ms() / 1_000
        } else {
            self.duration_ms / 1_000
        }
    }

    pub fn animation_tick(&self) -> u64 {
        self.live_duration_ms().saturating_mul(60) / 1_000
    }

    fn live_duration_ms(&self) -> u64 {
        self.observed_at.map_or(0, |observed_at| {
            u64::try_from(observed_at.elapsed().as_millis()).unwrap_or(u64::MAX)
        })
    }

    pub const fn is_active(&self) -> bool {
        self.observed_at.is_some()
    }

    pub const fn is_stopped(&self) -> bool {
        self.stopped
    }

    pub(crate) fn is_negligible(&self) -> bool {
        self.stopped && self.content.trim().is_empty() && self.duration_ms() < 1_000
    }

    pub(crate) fn finish(&mut self) {
        self.settle();
        self.stopped = true;
    }

    pub(crate) fn settle(&mut self) {
        self.duration_ms = self.duration_ms();
        self.observed_at = None;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnRole {
    User,
    Assistant,
    System,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellTranscript {
    pub command: String,
    output: OutputState,
    pub is_error: bool,
    pub duration_ms: Option<u64>,
}

impl ShellTranscript {
    pub(crate) fn completed(
        command: impl Into<String>,
        output: impl Into<String>,
        is_error: bool,
        duration_ms: Option<u64>,
    ) -> Self {
        Self {
            command: command.into(),
            output: OutputState::complete(output),
            is_error,
            duration_ms,
        }
    }

    pub(crate) fn live(command: impl Into<String>) -> Self {
        Self {
            command: command.into(),
            output: OutputState::live(),
            is_error: false,
            duration_ms: None,
        }
    }

    pub(crate) fn append_output(&mut self, delta: &[u8]) -> bool {
        self.output.append_live(delta)
    }

    pub(crate) fn finish(
        &mut self,
        output: impl Into<String>,
        is_error: bool,
        duration_ms: Option<u64>,
    ) {
        self.output.finish(output);
        self.is_error = is_error;
        self.duration_ms = duration_ms;
    }

    pub fn output(&self) -> Cow<'_, str> {
        self.output.text().unwrap_or_default()
    }
}

const DIRECT_SHELL_DETAILS_KEY: &str = "direct_shell";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DirectShellMessageDetails {
    command: String,
    is_error: bool,
    duration_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bounded_output: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    invocation_id: Option<String>,
}

impl DirectShellMessageDetails {
    pub(crate) fn new(
        command: impl Into<String>,
        is_error: bool,
        duration_ms: Option<u64>,
        bounded_output: impl Into<String>,
        invocation_id: Option<&str>,
    ) -> Self {
        Self {
            command: command.into(),
            is_error,
            duration_ms,
            bounded_output: Some(bounded_output.into()),
            invocation_id: invocation_id.map(str::to_owned),
        }
    }

    pub(crate) fn write_to_details(&self, details: &mut Value) {
        if !details.is_object() {
            *details = serde_json::json!({});
        }
        if let Some(map) = details.as_object_mut()
            && let Ok(value) = serde_json::to_value(self)
        {
            map.insert(DIRECT_SHELL_DETAILS_KEY.to_string(), value);
        }
    }

    fn from_details(details: &Value) -> Option<Self> {
        let persisted: Self =
            serde_json::from_value(details.get(DIRECT_SHELL_DETAILS_KEY)?.clone()).ok()?;
        (!persisted.command.trim().is_empty()).then_some(persisted)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum SubagentAnimationOwner {
    #[default]
    None,
    Inline,

    Widget,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag records an independent fact about one call"
)]
pub struct ToolCall {
    pub id: String,
    pub invocation_id: Option<String>,
    pub display_content: Vec<mimir_types::DisplayContent>,
    pub name: String,
    pub input: ToolInput,
    pub status: ToolStatus,
    provisional_completion: bool,
    output: OutputState,

    subagent_animation_owner: SubagentAnimationOwner,

    pub(crate) subagent_steered: bool,
    pub(crate) subagent_folded: bool,
    pub(crate) failure_summary: bool,

    pub shell_execution: Option<ShellExecutionMetadata>,

    pub output_profile: Option<ToolOutputProfile>,
    pub presentation: ToolPresentation,
    pub ask_user_response: Option<AskUserResponse>,
    pub completed_goal: Option<Box<mimir_types::GoalRecord>>,
    pub model_compactions: Vec<ToolResultCompaction>,
    pub duration_ms: Option<u64>,
    pub transcript_group_id: Option<String>,
    pub context_visibility: Option<ToolContextVisibility>,

    pub output_projection: Option<ToolOutputProjection>,
    pub restored_display_source: Option<RestoredToolDisplaySource>,
    pub restored_artifact_path: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolContextVisibility {
    pub state: ToolContextVisibilityState,
    pub source_spans: Vec<ToolContextSourceSpan>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolContextVisibilityState {
    Full,
    Hidden,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolContextSourceSpan {
    pub path: String,
    pub start_line: Option<u64>,
    pub end_line: Option<u64>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolInput {
    pub summary: String,
    pub command: Option<String>,
    pub shell_action: Option<String>,

    pub session_id: Option<u32>,
    pub question: Option<String>,
    pub ask_questions: Vec<AskUserQuestion>,
    pub path: Option<String>,
    pub file_paths: Vec<String>,
    pub search_path: Option<String>,
    pub glob: Option<String>,
    pub pattern: Option<String>,
    pub query: Option<String>,
    pub url: Option<String>,
    pub patch: Option<String>,
    pub patch_paths: Vec<String>,
    pub status_items: Option<Vec<StatusItem>>,
    pub subagent: Option<SubagentToolInput>,
    pub offset: Option<usize>,
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubagentToolInput {
    Launch {
        agent: Option<String>,
        description: Option<String>,
        handle: Option<String>,
        background: bool,
    },
    Result {
        agent_id: Option<String>,
    },
    Message {
        agent_id: Option<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ToolStartedUpdate {
    pub(crate) id: String,
    pub(crate) invocation_id: Option<String>,
    pub(crate) name: String,
    pub(crate) input: ToolInput,
    pub(crate) presentation: ToolPresentation,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ToolFinishRestoration {
    output: String,
    ask_user_response: Option<AskUserResponse>,
    completed_goal: Option<Box<mimir_types::GoalRecord>>,
    transcript_group_id: String,
    context_visibility: Option<ToolContextVisibility>,
    output_projection: ToolOutputProjection,
    restored_display_source: RestoredToolDisplaySource,
    restored_artifact_path: Option<PathBuf>,
    model_compactions: Vec<ToolResultCompaction>,
    interrupted: bool,
}
impl ToolFinishRestoration {
    pub(crate) fn use_live_output(&mut self, output: &str) {
        self.output.clear();
        self.output.push_str(output);
        self.restored_display_source = RestoredToolDisplaySource::RawArtifact;
    }
}

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum ToolStatus {
    Running,
    Done,
    Error,
    Interrupted,
}

impl ToolStatus {
    pub(crate) const fn is_error(self) -> bool {
        matches!(self, Self::Error | Self::Interrupted)
    }

    pub(crate) const fn is_finished(self) -> bool {
        matches!(self, Self::Done | Self::Error | Self::Interrupted)
    }
}

impl Turn {
    pub fn text_content(&self) -> String {
        let mut content = String::new();
        for part in &self.parts {
            match part {
                TurnPart::Text(text) => content.push_str(text.content()),
                TurnPart::Thinking(_)
                | TurnPart::Tool(_)
                | TurnPart::Plan(_)
                | TurnPart::WorkDuration(_)
                | TurnPart::Shell(_)
                | TurnPart::Checkpoint(_)
                | TurnPart::SubagentNotice(_)
                | TurnPart::PluginSnapshot(_)
                | TurnPart::PluginNotices(_)
                | TurnPart::Keymaps
                | TurnPart::BranchSummary(_) => {}
            }
        }
        content
    }

    pub(crate) fn text(role: TurnRole, content: impl Into<TextPart>) -> Self {
        Self {
            role,
            parts: vec![TurnPart::Text(content.into())],
        }
    }
}

impl ToolCall {
    pub(crate) fn resume_live(&mut self) {
        self.status = ToolStatus::Running;
        self.provisional_completion = false;
        self.output = OutputState::live();
        self.duration_ms = None;
    }

    pub(crate) fn running(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: &Value,
        presentation: ToolPresentation,
    ) -> Self {
        Self::from_started(ToolStartedUpdate::from_arguments(
            id,
            name,
            arguments,
            presentation,
        ))
    }

    pub(crate) fn from_started(update: ToolStartedUpdate) -> Self {
        Self {
            id: update.id,
            invocation_id: update.invocation_id,
            display_content: Vec::new(),
            name: update.name,
            input: update.input,
            status: ToolStatus::Running,
            provisional_completion: false,
            output: OutputState::default(),
            subagent_animation_owner: SubagentAnimationOwner::None,
            subagent_steered: false,
            subagent_folded: false,
            failure_summary: false,

            shell_execution: None,

            output_profile: None,
            presentation: update.presentation,
            ask_user_response: None,
            completed_goal: None,
            model_compactions: Vec::new(),
            duration_ms: None,
            transcript_group_id: None,
            context_visibility: None,

            output_projection: None,
            restored_display_source: None,
            restored_artifact_path: None,
        }
    }

    pub(crate) fn set_subagent_animation_owner(&mut self, owner: SubagentAnimationOwner) -> bool {
        if self.subagent_animation_owner == owner {
            return false;
        }
        self.subagent_animation_owner = owner;
        true
    }

    pub(crate) const fn subagent_animation_owner(&self) -> SubagentAnimationOwner {
        self.subagent_animation_owner
    }

    pub(crate) fn set_provisional_completion(&mut self, is_error: bool) {
        self.status = if is_error {
            ToolStatus::Error
        } else {
            ToolStatus::Done
        };
        self.provisional_completion = true;
    }

    pub(crate) const fn is_provisionally_completed(&self) -> bool {
        self.provisional_completion
    }

    pub(crate) fn interrupt_before_completion(&mut self) {
        self.status = ToolStatus::Interrupted;
        self.provisional_completion = false;
        self.output
            .finish("Tool interrupted before completion.".to_string());
    }

    pub(crate) fn finish_with_restoration(
        &mut self,
        tool: &FinishedTool,
        restoration: ToolFinishRestoration,
    ) {
        self.id.clone_from(&tool.id);
        self.invocation_id = Some(tool.invocation_id.clone());
        self.display_content.clone_from(&tool.display_content);
        self.name.clone_from(&tool.name);
        self.status = if !tool.is_error {
            ToolStatus::Done
        } else if restoration.interrupted {
            ToolStatus::Interrupted
        } else {
            ToolStatus::Error
        };
        self.provisional_completion = false;
        // The other kinds count or show all of it.
        let saved = restoration.restored_display_source == RestoredToolDisplaySource::RawArtifact
            && !matches!(
                tool.presentation.display_kind,
                ToolDisplayKind::Agent | ToolDisplayKind::FileChange | ToolDisplayKind::Web
            );
        self.output.finish(if saved {
            shown_part(restoration.output)
        } else {
            restoration.output
        });

        self.shell_execution = ShellExecutionMetadata::from_details(&tool.details);
        if let Some(shell) = &self.shell_execution
            && (self.input.command.is_none()
                || matches!(
                    self.input.shell_action.as_deref(),
                    Some("inspect" | "terminate")
                ))
        {
            self.input.command = Some(shell.command.clone());
        }

        self.output_profile = Some(tool.output_profile.clone());
        self.failure_summary = self.status == ToolStatus::Error
            && tool.presentation.summary != self.presentation.summary
            && tool
                .presentation
                .summary
                .as_ref()
                .is_some_and(|summary| !summary.trim().is_empty());
        self.presentation.clone_from(&tool.presentation);
        if let Some(response) = restoration.ask_user_response {
            self.ask_user_response = Some(response);
        }
        self.completed_goal = restoration.completed_goal;
        self.duration_ms = Some(tool.duration_ms());
        self.transcript_group_id = Some(restoration.transcript_group_id);
        self.context_visibility = restoration.context_visibility;
        self.output_projection = Some(restoration.output_projection);
        self.restored_display_source = Some(restoration.restored_display_source);
        self.restored_artifact_path = restoration.restored_artifact_path;
        for compaction in restoration.model_compactions {
            self.add_model_compaction(compaction);
        }
    }

    pub(crate) fn finish_invalid(&mut self, tool: &FinishedTool) {
        self.status = ToolStatus::Error;
        self.provisional_completion = false;
        self.output.finish(tool.result.clone());
    }

    #[cfg(test)]
    pub(crate) fn finish(&mut self, tool: &FinishedTool) {
        if let Ok(restoration) = decode_tool_finish_restoration(tool, None) {
            self.finish_with_restoration(tool, restoration);
        }
    }

    pub(crate) fn add_model_compaction(&mut self, compaction: ToolResultCompaction) {
        if !self.model_compactions.contains(&compaction) {
            self.model_compactions.push(compaction);
        }
    }

    pub(crate) fn complete_user_request(&mut self, response: AskUserResponse) {
        self.status = ToolStatus::Done;
        self.ask_user_response = Some(response);
    }

    /// Freezes the visible output; the returned copy takes deltas that arrive after an inline boundary.
    pub(crate) fn take_inline_continuation(&mut self) -> Option<Self> {
        if self.status != ToolStatus::Running || self.output().is_none() {
            return None;
        }
        let mut continuation = self.clone();
        continuation.output = OutputState::live();
        continuation.provisional_completion = false;
        self.status = ToolStatus::Done;
        self.provisional_completion = false;
        Some(continuation)
    }

    pub(crate) fn set_live_output(&mut self, output: impl AsRef<str>) -> bool {
        self.output.replace_live(output.as_ref())
    }

    pub(crate) fn append_live_output(&mut self, delta: &[u8]) -> bool {
        self.output.append_live(delta)
    }

    pub(crate) fn set_complete_output(&mut self, output: impl Into<String>) {
        self.output.finish(output);
    }

    pub(crate) fn output_clipped(&self) -> bool {
        self.output.is_clipped()
    }

    pub fn output(&self) -> Option<Cow<'_, str>> {
        self.output.text()
    }
}

impl ToolStartedUpdate {
    pub(crate) fn from_arguments(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: &Value,
        presentation: ToolPresentation,
    ) -> Self {
        let name = name.into();
        Self {
            id: id.into(),
            invocation_id: None,
            input: ToolInput::from_arguments(&name, arguments),
            name,
            presentation,
        }
    }

    pub(crate) const fn display_kind(&self) -> ToolDisplayKind {
        self.presentation.display_kind
    }
}

pub(crate) fn decode_tool_finish_restoration(
    tool: &FinishedTool,
    artifact_root: Option<&Path>,
) -> Result<ToolFinishRestoration, &'static str> {
    let details = &tool.details;
    let output_profile = ToolOutputProfile::from_details(details).ok_or("invalid tool record")?;
    let transcript_group_id =
        transcript_group_id_from_details(details).ok_or("invalid tool record")?;
    let duration_ms = duration_ms_from_details(details).ok_or("invalid tool record")?;
    let projection = ToolOutputProjection::from_details(details, &tool.model_result)
        .ok_or("invalid tool record")?;
    if output_profile != tool.output_profile || duration_ms != tool.duration_ms() {
        return Err("invalid tool record");
    }
    let restored = projection.restored_display_text(artifact_root);
    let model_compactions = projection
        .reductions
        .iter()
        .map(|reduction| {
            ToolResultCompaction::from_reduction(
                &tool.id,
                &tool.name,
                tool.output_profile.diagnostic_kind(),
                reduction,
                projection.raw_artifact.as_ref(),
            )
        })
        .collect();
    Ok(ToolFinishRestoration {
        output: restored.text,
        ask_user_response: AskUserResponse::from_details(details),
        completed_goal: completed_goal_from_details(tool, details),
        transcript_group_id,
        context_visibility: context_visibility_from_details(details),
        output_projection: projection,
        restored_display_source: restored.source,
        restored_artifact_path: restored.artifact_path,
        model_compactions,
        interrupted: details.get("interrupted").and_then(Value::as_bool) == Some(true),
    })
}

fn completed_goal_from_details(
    tool: &FinishedTool,
    details: &Value,
) -> Option<Box<mimir_types::GoalRecord>> {
    if tool.name != mimir_tools::tool_names::FINISH_GOAL || tool.is_error {
        return None;
    }
    let goal = details.get(mimir_tools::goal::GOAL_DETAILS_KEY)?;
    serde_json::from_value::<mimir_types::GoalRecord>(goal.clone())
        .ok()
        .filter(|goal| goal.phase == mimir_types::GoalPhase::Complete && goal.completion.is_some())
        .map(Box::new)
}

#[cfg(test)]
pub(crate) fn turns_from_messages(messages: &[Message]) -> Vec<Turn> {
    turns_from_messages_with_artifact_root(messages, None)
}

fn turns_from_messages_with_artifact_root(
    messages: &[Message],
    artifact_root: Option<&Path>,
) -> Vec<Turn> {
    let mut turns = Vec::new();
    let mut tool_locations = HashMap::new();
    // The manual-shell row shows this tool invocation, so its synthetic assistant call is not rendered.
    let manual_shell_invocations = messages
        .iter()
        .filter_map(|message| {
            let Message::User(user) = message else {
                return None;
            };
            DirectShellMessageDetails::from_details(&user.details)?.invocation_id
        })
        .collect::<std::collections::HashSet<_>>();

    for message in messages {
        match message.role() {
            Role::User => push_user_message_turn(&mut turns, message, artifact_root),
            Role::System => push_text_message_turn(&mut turns, TurnRole::System, message),
            Role::Assistant => {
                let mut parts = assistant_parts_from_message(message);
                parts.retain(|part| {
                    !matches!(part,
                    TurnPart::Tool(tool) if tool.invocation_id.as_ref()
                        .is_some_and(|id| manual_shell_invocations.contains(id)))
                });
                if parts.is_empty() {
                    continue;
                }

                // A lone tool call or the continuation of an open plan block joins the previous assistant turn.
                let joins_previous = turns.last().is_some_and(|turn| {
                    turn.role == TurnRole::Assistant
                        && (parts.iter().all(|part| matches!(part, TurnPart::Tool(_)))
                            || matches!(
                                turn.parts.last(),
                                Some(TurnPart::Text(text)) if plan_card::ends_inside_plan(text.content())
                            ))
                });
                if !joins_previous {
                    turns.push(Turn {
                        role: TurnRole::Assistant,
                        parts: Vec::new(),
                    });
                }
                let turn_index = turns.len() - 1;
                let turn = &mut turns[turn_index];
                for part in parts {
                    if let TurnPart::Tool(tool) = &part
                        && let Some(id) = &tool.invocation_id
                    {
                        tool_locations.insert(id.clone(), (turn_index, turn.parts.len()));
                    }
                    turn.parts.push(part);
                }
            }
            Role::ToolResult => {
                apply_tool_result_message(message, &mut turns, &tool_locations, artifact_root);
            }
        }
    }

    for turn in &mut turns {
        if turn.role == TurnRole::Assistant {
            turn.parts = split_plan_blocks(std::mem::take(&mut turn.parts));
        }
    }
    mark_interrupted_tools(&mut turns);
    turns
}

pub(crate) fn turns_from_display_items_with_artifact_root(
    session_id: &str,
    items: &[mimir_memory::SessionDisplayEntry],
    artifact_root: Option<&Path>,
    plan_root: Option<&Path>,
) -> Vec<Turn> {
    let mut snapshots = items
        .iter()
        .filter_map(|entry| match &entry.item {
            SessionDisplayItem::PluginSnapshot(snapshot) => Some(snapshot.clone()),
            _ => None,
        })
        .collect::<Vec<_>>();
    let items = items
        .iter()
        .filter(|entry| !matches!(entry.item, SessionDisplayItem::PluginSnapshot(_)))
        .filter_map(|entry| transcript_item_from_display_item(session_id, &entry.item, plan_root))
        .collect::<Vec<_>>();
    let mut turns = turns_from_transcript_items(&items, artifact_root);
    snapshots.sort_by_key(|snapshot| {
        (
            snapshot.anchor.turn,
            snapshot.anchor.part,
            snapshot.anchor.sequence,
        )
    });
    let mut inserted_per_turn = std::collections::BTreeMap::<usize, usize>::new();
    for snapshot in snapshots {
        if snapshot.anchor.turn < turns.len() {
            let inserted = inserted_per_turn.entry(snapshot.anchor.turn).or_default();
            let part = snapshot
                .anchor
                .part
                .saturating_add(*inserted)
                .min(turns[snapshot.anchor.turn].parts.len());
            turns[snapshot.anchor.turn]
                .parts
                .insert(part, TurnPart::PluginSnapshot(Box::new(snapshot)));
            *inserted = inserted.saturating_add(1);
        } else {
            turns.push(Turn {
                role: TurnRole::System,
                parts: vec![TurnPart::PluginSnapshot(Box::new(snapshot))],
            });
        }
    }
    turns
}

#[derive(Debug, Clone)]
#[expect(
    clippy::large_enum_variant,
    reason = "the owned response variant stays inline to avoid an allocation for each message or completion; the larger enum size is intentional"
)]
enum TranscriptItem {
    Message(Message),
    SubagentCompletions(Vec<mimir_types::PromptCommandSubagentCompletion>),

    PlanArtifactError(String),
    Checkpoint(HistoryCheckpointNotice),
    BranchSummary(String),
}

fn transcript_item_from_display_item(
    session_id: &str,
    item: &SessionDisplayItem,
    plan_root: Option<&Path>,
) -> Option<TranscriptItem> {
    match item {
        SessionDisplayItem::Message(message) => Some(TranscriptItem::Message(message.clone())),
        SessionDisplayItem::SubagentCompletions(completions) => {
            Some(TranscriptItem::SubagentCompletions(completions.clone()))
        }
        SessionDisplayItem::PlanLifecycle(lifecycle) => {
            unavailable_plan_item(session_id, lifecycle, plan_root)
        }
        SessionDisplayItem::Compaction(compaction) => Some(TranscriptItem::Checkpoint(
            HistoryCheckpointNotice::from_compaction(compaction),
        )),
        SessionDisplayItem::BranchSummary(summary) => {
            Some(TranscriptItem::BranchSummary(summary.clone()))
        }
        SessionDisplayItem::PluginSnapshot(_) | SessionDisplayItem::Goal(_) => None,
    }
}

/// The plan renders from its answer's block; only a missing or unreadable artifact needs a notice.
fn unavailable_plan_item(
    session_id: &str,
    lifecycle: &SessionPlanLifecycle,
    plan_root: Option<&Path>,
) -> Option<TranscriptItem> {
    if lifecycle.status != PlanLifecycleStatus::ReviewPending {
        return None;
    }
    let Some(plan_root) = plan_root else {
        return Some(TranscriptItem::PlanArtifactError(format!(
            "Plan unavailable · {} · session working directory is unavailable",
            lifecycle.artifact.display_name
        )));
    };
    let snapshot = PlanArtifactSnapshot::from_identity(session_id, plan_root, &lifecycle.artifact);
    let item = match PlanStore::load_artifact(&snapshot) {
        Ok(Some(_)) => return None,
        Ok(None) => TranscriptItem::PlanArtifactError(format!(
            "Plan unavailable · {} · {} · file is missing",
            lifecycle.artifact.display_name,
            snapshot.path().display()
        )),
        Err(error) => TranscriptItem::PlanArtifactError(format!(
            "Plan unavailable · {} · {error}",
            lifecycle.artifact.display_name
        )),
    };
    Some(item)
}

fn turns_from_transcript_items(
    items: &[TranscriptItem],
    artifact_root: Option<&Path>,
) -> Vec<Turn> {
    let mut turns = Vec::new();
    let mut messages = Vec::new();

    for item in items {
        match item {
            TranscriptItem::Message(message) => messages.push(message.clone()),
            TranscriptItem::SubagentCompletions(completions) => {
                turns.extend(turns_from_messages_with_artifact_root(
                    &messages,
                    artifact_root,
                ));
                messages.clear();
                for completion in completions {
                    let tool_call_id = update_restored_subagent(&mut turns, &completion.run);
                    if turns.iter_mut().any(|turn| merge_subagent_completion(&mut turn.parts, completion, true, tool_call_id.as_deref()))
                        || turns.iter().flat_map(|turn| &turn.parts).any(|part| matches!(part,
                            TurnPart::Tool(tool) if subagent_attempt_matches(tool, &completion.run)
                                && (subagent_result_is_completion(tool)
                                    || matches!(tool.input.subagent, Some(SubagentToolInput::Launch { background: false, .. })))
                        ))
                    {
                        continue;
                    }
                    let notice = TurnPart::SubagentNotice(SubagentNotice::Completion {
                        completion: Box::new(completion.clone()),
                        delivered: true,
                        tool_call_id,
                    });
                    if let Some(turn) = turns.last_mut()
                        && turn.parts.iter().all(|part| {
                            matches!(
                                part,
                                TurnPart::SubagentNotice(SubagentNotice::Completion { .. })
                            )
                        })
                    {
                        turn.parts.push(notice);
                    } else {
                        turns.push(Turn {
                            role: TurnRole::Assistant,
                            parts: vec![notice],
                        });
                    }
                }
            }
            TranscriptItem::PlanArtifactError(message) => {
                turns.extend(turns_from_messages_with_artifact_root(
                    &messages,
                    artifact_root,
                ));
                messages.clear();
                turns.push(Turn::text(TurnRole::System, message.clone()));
            }
            TranscriptItem::Checkpoint(notice) => {
                turns.extend(turns_from_messages_with_artifact_root(
                    &messages,
                    artifact_root,
                ));
                messages.clear();
                turns.push(Turn {
                    role: TurnRole::System,
                    parts: vec![TurnPart::Checkpoint(notice.clone())],
                });
            }
            TranscriptItem::BranchSummary(summary) => {
                turns.extend(turns_from_messages_with_artifact_root(
                    &messages,
                    artifact_root,
                ));
                messages.clear();
                turns.push(Turn {
                    role: TurnRole::System,
                    parts: vec![TurnPart::BranchSummary(summary.clone())],
                });
            }
        }
    }

    turns.extend(turns_from_messages_with_artifact_root(
        &messages,
        artifact_root,
    ));
    restore_subagent_results(&mut turns);
    turns
}

fn restore_subagent_results(turns: &mut [Turn]) {
    let results = turns
        .iter()
        .flat_map(|turn| &turn.parts)
        .filter_map(|part| {
            let TurnPart::Tool(tool) = part else {
                return None;
            };
            let projection = tool.output_projection.as_ref()?;
            subagent_result_is_completion(tool).then(|| {
                (
                    tool.id.clone(),
                    tool.presentation
                        .subagent
                        .as_ref()
                        .expect("completion presentation")
                        .clone(),
                    projection.model_text.clone(),
                    !projection.reductions.is_empty(),
                )
            })
        })
        .collect::<Vec<_>>();
    let mut shown_results = std::collections::HashSet::new();
    for (id, run, model_result, truncated) in results {
        update_restored_subagent(turns, &run);
        let delivered = turns
            .iter_mut()
            .any(|turn| deliver_subagent_result(&mut turn.parts, &run, &model_result, truncated));
        let folded = !shown_results.insert((run.agent_id.clone(), run.attempt)) || delivered
            || turns.iter().flat_map(|turn| &turn.parts).any(|part| matches!(part,
                TurnPart::Tool(tool) if subagent_attempt_matches(tool, &run)
                    && matches!(tool.input.subagent, Some(SubagentToolInput::Launch { background: false, .. }))
            ));
        if folded {
            for turn in turns.iter_mut() {
                if let Some(tool) = find_tool_by_id_mut(&mut turn.parts, &id) {
                    tool.subagent_folded = true;
                    break;
                }
            }
        }
    }
}

pub(crate) fn push_text_part(parts: &mut Vec<TurnPart>, text: &str) {
    if text.is_empty() {
        return;
    }

    match parts.last_mut() {
        Some(TurnPart::Text(existing)) => existing.push_str(text),
        Some(
            TurnPart::Thinking(_)
            | TurnPart::Tool(_)
            | TurnPart::Plan(_)
            | TurnPart::WorkDuration(_)
            | TurnPart::Shell(_)
            | TurnPart::Checkpoint(_)
            | TurnPart::SubagentNotice(_)
            | TurnPart::PluginSnapshot(_)
            | TurnPart::PluginNotices(_)
            | TurnPart::Keymaps
            | TurnPart::BranchSummary(_),
        )
        | None => {
            parts.push(TurnPart::Text(text.into()));
        }
    }
}

pub(crate) fn push_thinking_part(
    parts: &mut Vec<TurnPart>,
    text: &str,
    kind: ThinkingKind,
    duration_ms: u64,
) {
    if text.is_empty() {
        return;
    }
    parts.push(TurnPart::Thinking(ThinkingPart::completed(
        text,
        kind,
        duration_ms,
    )));
}

pub(crate) fn find_tool_mut<'a>(
    parts: &'a mut [TurnPart],
    id: &str,
    name: &str,
) -> Option<&'a mut ToolCall> {
    if id.is_empty() {
        return find_tool_matching_first_mut(parts, |tool| {
            tool.name == name && tool.status == ToolStatus::Running
        });
    }
    find_tool_matching_mut(parts, |tool| tool.id == id)
}

pub(crate) fn find_tool_by_id_mut<'a>(
    parts: &'a mut [TurnPart],
    id: &str,
) -> Option<&'a mut ToolCall> {
    find_tool_matching_mut(parts, |tool| tool.id == id)
}
pub(crate) fn find_subagent_launch_mut<'a>(
    parts: &'a mut [TurnPart],
    run: &mimir_types::SubagentRunPresentation,
) -> Option<&'a mut ToolCall> {
    find_tool_matching_mut(parts, |tool| {
        matches!(tool.input.subagent, Some(SubagentToolInput::Launch { .. }))
            && subagent_attempt_matches(tool, run)
    })
}

pub(crate) fn subagent_attempt_matches(
    tool: &ToolCall,
    run: &mimir_types::SubagentRunPresentation,
) -> bool {
    tool.presentation
        .subagent
        .as_ref()
        .is_some_and(|current| current.agent_id == run.agent_id && current.attempt == run.attempt)
}

pub(crate) fn subagent_result_is_completion(tool: &ToolCall) -> bool {
    matches!(tool.input.subagent, Some(SubagentToolInput::Result { .. }))
        && tool.status.is_finished()
        && tool.presentation.subagent.as_ref().is_some_and(|run| {
            run.status.is_terminal()
                && !(tool.status.is_error()
                    && run.status == mimir_types::SubagentRunStatus::Completed)
        })
}

pub(crate) fn deliver_subagent_result(
    parts: &mut [TurnPart],
    run: &mimir_types::SubagentRunPresentation,
    model_result: &str,
    truncated: bool,
) -> bool {
    for part in parts {
        if let TurnPart::SubagentNotice(SubagentNotice::Completion {
            completion,
            delivered,
            ..
        }) = part
            && completion.run.agent_id == run.agent_id
            && completion.run.attempt == run.attempt
        {
            *delivered = true;
            completion.result_preview = model_result.to_string();
            completion.result_truncated = truncated;
            return true;
        }
    }
    false
}

pub(crate) fn merge_subagent_completion(
    parts: &mut [TurnPart],
    completion: &mimir_types::PromptCommandSubagentCompletion,
    delivered: bool,
    tool_call_id: Option<&str>,
) -> bool {
    for part in parts {
        let TurnPart::SubagentNotice(SubagentNotice::Completion {
            completion: prior,
            delivered: prior_delivered,
            tool_call_id: prior_id,
        }) = part
        else {
            continue;
        };
        if prior.run.agent_id == completion.run.agent_id
            && prior.run.attempt == completion.run.attempt
            && (completion.run.attempt.is_some() || prior_id.as_deref() == tool_call_id)
        {
            if delivered || !*prior_delivered {
                **prior = completion.clone();
            }
            *prior_delivered |= delivered;
            if prior_id.is_none() {
                *prior_id = tool_call_id.map(ToString::to_string);
            }
            return true;
        }
    }
    false
}

fn update_restored_subagent(
    turns: &mut [Turn],
    run: &mimir_types::SubagentRunPresentation,
) -> Option<String> {
    for turn in turns.iter_mut().rev() {
        if let Some(tool) = find_subagent_launch_mut(&mut turn.parts, run) {
            tool.presentation.subagent = Some(run.clone());
            tool.subagent_animation_owner = SubagentAnimationOwner::None;
            return Some(tool.id.clone());
        }
    }
    None
}

fn find_tool_matching_mut(
    parts: &mut [TurnPart],
    matches_tool: impl Fn(&ToolCall) -> bool,
) -> Option<&mut ToolCall> {
    let index = find_tool_index_rev(parts, matches_tool)?;
    tool_at_mut(parts, index)
}

fn find_tool_matching_first_mut(
    parts: &mut [TurnPart],
    matches_tool: impl Fn(&ToolCall) -> bool,
) -> Option<&mut ToolCall> {
    let index = find_tool_index(parts, matches_tool)?;
    tool_at_mut(parts, index)
}

fn find_tool_index(parts: &[TurnPart], matches_tool: impl Fn(&ToolCall) -> bool) -> Option<usize> {
    parts.iter().position(|part| match part {
        TurnPart::Tool(tool) => matches_tool(tool),
        TurnPart::Text(_)
        | TurnPart::Thinking(_)
        | TurnPart::Plan(_)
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

fn find_tool_index_rev(
    parts: &[TurnPart],
    matches_tool: impl Fn(&ToolCall) -> bool,
) -> Option<usize> {
    parts.iter().rposition(|part| match part {
        TurnPart::Tool(tool) => matches_tool(tool),
        TurnPart::Text(_)
        | TurnPart::Thinking(_)
        | TurnPart::Plan(_)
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

fn tool_at_mut(parts: &mut [TurnPart], index: usize) -> Option<&mut ToolCall> {
    match parts.get_mut(index) {
        Some(TurnPart::Tool(tool)) => Some(tool),
        Some(
            TurnPart::Text(_)
            | TurnPart::Thinking(_)
            | TurnPart::Plan(_)
            | TurnPart::WorkDuration(_)
            | TurnPart::Shell(_)
            | TurnPart::Checkpoint(_)
            | TurnPart::SubagentNotice(_)
            | TurnPart::PluginSnapshot(_)
            | TurnPart::PluginNotices(_)
            | TurnPart::Keymaps
            | TurnPart::BranchSummary(_),
        )
        | None => None,
    }
}

fn push_user_message_turn(turns: &mut Vec<Turn>, message: &Message, artifact_root: Option<&Path>) {
    let Message::User(user) = message else {
        return;
    };
    let Some(details) = DirectShellMessageDetails::from_details(&user.details) else {
        let notices = PluginNoticeRow::from_details(&user.details);
        if !notices.is_empty() {
            turns.push(Turn {
                role: TurnRole::System,
                parts: vec![TurnPart::PluginNotices(notices)],
            });
        }
        let content = message.display_text();
        if content.is_empty() {
            return;
        }
        let selected_mention_ranges = user
            .details
            .get(USER_SELECTED_MENTION_RANGES_KEY)
            .cloned()
            .and_then(|ranges| serde_json::from_value::<Vec<PromptCommandTextRange>>(ranges).ok())
            .unwrap_or_default()
            .into_iter()
            .map(|range| range.start..range.end);
        turns.push(Turn {
            role: TurnRole::User,
            parts: vec![TurnPart::Text(TextPart::new(
                content,
                selected_mention_ranges,
            ))],
        });
        return;
    };

    // The canonical user message is model context, not a public-output fallback.
    let fallback = details
        .bounded_output
        .as_deref()
        .unwrap_or("Shell output unavailable");
    let output = ToolOutputProjection::from_details(&user.details, fallback).map_or_else(
        || fallback.to_string(),
        |projection| projection.restored_display_text(artifact_root).text,
    );
    turns.push(Turn {
        role: TurnRole::User,
        parts: vec![TurnPart::Shell(ShellTranscript::completed(
            details.command,
            output,
            details.is_error,
            details.duration_ms,
        ))],
    });
}

fn push_text_message_turn(turns: &mut Vec<Turn>, role: TurnRole, message: &Message) {
    let content = message.display_text();
    if !content.is_empty() {
        turns.push(Turn::text(role, content));
    }
}

fn assistant_parts_from_message(message: &Message) -> Vec<TurnPart> {
    let mut parts = Vec::new();
    for block in message.content_blocks() {
        match block {
            ContentBlock::Text { text, .. } => push_text_part(&mut parts, &text),
            ContentBlock::Thinking {
                thinking,
                signature,
                kind,
                duration_ms,
                ..
            } => {
                if thinking.is_empty() && !signature.is_empty() {
                    let part = ThinkingPart::completed(String::new(), kind, duration_ms);
                    if !part.is_negligible() {
                        parts.push(TurnPart::Thinking(part));
                    }
                } else {
                    push_thinking_part(&mut parts, &thinking, kind, duration_ms);
                }
            }
            ContentBlock::ToolCall {
                id,
                name,
                arguments,
                invocation,
                ..
            } => {
                if let Some(invocation) = invocation {
                    let mut tool = ToolCall::running(id, &name, &arguments, invocation.start);
                    tool.invocation_id = Some(invocation.id);
                    parts.push(TurnPart::Tool(tool));
                }
            }
            ContentBlock::Image { .. }
            | ContentBlock::DisplayText { .. }
            | ContentBlock::ModelContext { .. }
            | ContentBlock::RedactedThinking { .. } => {}
        }
    }
    parts
}

fn apply_tool_result_message(
    message: &Message,
    turns: &mut [Turn],
    tool_locations: &HashMap<String, (usize, usize)>,

    artifact_root: Option<&Path>,
) {
    let Some(tool_result) = message.as_tool_result() else {
        return;
    };
    let Some((turn_index, part_index)) = tool_result
        .invocation_id
        .as_ref()
        .and_then(|id| tool_locations.get(id))
    else {
        return;
    };
    let Some(part) = turns
        .get_mut(*turn_index)
        .and_then(|turn| turn.parts.get_mut(*part_index))
    else {
        return;
    };

    let TurnPart::Tool(tool) = part else {
        return;
    };

    let Some(presentation) = tool_result.presentation.clone() else {
        tool.status = ToolStatus::Error;
        tool.set_complete_output(message.display_text());
        return;
    };
    let Some(output_profile) = ToolOutputProfile::from_details(&tool_result.details) else {
        tool.status = ToolStatus::Error;
        tool.set_complete_output(message.display_text());
        return;
    };
    let model_result = tool_result.display_content_text().clone();
    let Some(duration_ms) = duration_ms_from_details(&tool_result.details) else {
        tool.status = ToolStatus::Error;
        tool.set_complete_output(message.display_text());
        return;
    };
    let finished = FinishedTool {
        invocation_id: tool_result
            .invocation_id
            .clone()
            .expect("admitted tool result identity"),
        display_content: tool_result.display_content.clone(),
        name: tool.name.clone(),
        id: tool_result.tool_call_id.clone(),
        input: Value::Null,
        result: message.display_text(),
        model_result,
        is_error: tool_result.is_error,
        outcome: tool_result
            .outcome
            .clone()
            .unwrap_or(if tool_result.is_error {
                mimir_types::ToolOutcome::Failed
            } else {
                mimir_types::ToolOutcome::Completed
            }),
        details: tool_result.details.clone(),
        output_profile,
        presentation,
        duration: Duration::from_millis(duration_ms),
    };
    if let Ok(restoration) = decode_tool_finish_restoration(&finished, artifact_root) {
        tool.finish_with_restoration(&finished, restoration);
    } else {
        tool.status = ToolStatus::Error;
        tool.set_complete_output(message.display_text());
    }
}

fn mark_interrupted_tools(turns: &mut [Turn]) {
    for tool in turns
        .iter_mut()
        .flat_map(|turn| turn.parts.iter_mut())
        .filter_map(|part| match part {
            TurnPart::Tool(tool) => Some(tool),
            _ => None,
        })
        .filter(|tool| tool.status == ToolStatus::Running)
    {
        tool.status = ToolStatus::Interrupted;
        tool.set_complete_output("Tool interrupted before completion.");
    }
}

fn duration_ms_from_details(details: &Value) -> Option<u64> {
    details.get("duration_ms").and_then(Value::as_u64)
}

fn transcript_group_id_from_details(details: &Value) -> Option<String> {
    details
        .get("transcript_group_id")
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .map(ToString::to_string)
}

fn context_visibility_from_details(details: &Value) -> Option<ToolContextVisibility> {
    let visibility = details.get("context_visibility")?;
    let state = match visibility.get("state")?.as_str()? {
        "full" => ToolContextVisibilityState::Full,
        "hidden" => ToolContextVisibilityState::Hidden,
        _ => return None,
    };
    let source_spans = visibility
        .get("source_spans")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(context_source_span_from_value)
        .collect();
    Some(ToolContextVisibility {
        state,
        source_spans,
    })
}

fn context_source_span_from_value(value: &Value) -> Option<ToolContextSourceSpan> {
    Some(ToolContextSourceSpan {
        path: value.get("path")?.as_str()?.to_string(),
        start_line: value.get("start_line").and_then(Value::as_u64),
        end_line: value.get("end_line").and_then(Value::as_u64),
    })
}
