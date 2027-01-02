// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::sync::Arc;

use mimir_types::{
    Message, PromptCommandSubagentCompletion, Result, SessionMode, Usage, WorkspaceRuntimeState,
};

use super::{
    ProjectedSessionEntry, SessionCompactionTrigger, SessionEntry, SessionFileContextRecord,
    SessionLeafTarget, SessionPlanLifecycle, SessionPromptCommand, SessionRevision,
    SessionRevisionLeaf, SessionRunLifecycle, SessionTranscript, SessionTreeRow,
    projection::project_entries,
    reducers::{
        active_branch_state_from_path, active_file_context_records_from_path,
        active_mode_from_path, active_plan_lifecycle_from_path, current_run_lifecycle_from_path,
        latest_plan_lifecycle_from_path, latest_plan_version, pending_prompt_commands_from_path,
        prompt_commands_from_path, run_lifecycles_from_path,
    },
    tree_rows::tree_rows_from_entries,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionTreeSnapshot {
    pub session_id: String,
    pub active_leaf: SessionLeafTarget,
    pub rows: Vec<SessionTreeRow>,
    pub selected_entry_id: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct SessionProjectionSnapshot {
    pub session_id: String,
    pub generation: u64,
    pub active_leaf: SessionLeafTarget,
    pub projected_entries: Vec<ProjectedSessionEntry>,
    pub latest_compaction: Option<super::ProjectedCompaction>,
    pub model_messages: Vec<Message>,
    pub display_items: Vec<SessionDisplayEntry>,
    pub mode: Option<SessionMode>,
    pub branch_state: Option<mimir_types::SessionBranchState>,
    pub plan_lifecycle: Option<SessionPlanLifecycle>,
    pub latest_plan_lifecycle: Option<SessionPlanLifecycle>,
    pub pending_prompt_commands: Vec<SessionPromptCommand>,

    pub goal: Option<mimir_types::GoalRecord>,

    pub prompt_commands: Vec<SessionPromptCommand>,
    pub run_lifecycles: Vec<SessionRunLifecycle>,
    pub latest_terminal_run: Option<TerminalRun>,
    pub run_lifecycle: Option<SessionRunLifecycle>,
    pub file_context_records: Vec<SessionFileContextRecord>,
    pub workspace_runtime_state: WorkspaceRuntimeState,
    pub transcript_counts: SessionTranscriptCounts,
    pub usage: Usage,
    pub updated_at: Option<chrono::DateTime<chrono::Utc>>,
}

/// Saved control state without prompt bodies, attachments, or transcript payloads.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionControlSnapshot {
    pub prompt_commands: Vec<SessionRequestState>,
    pub latest_plan_lifecycle: Option<SessionPlanLifecycle>,
    /// Latest plan's version: 1, plus one per later proposal that changed it under review; 0 without a plan.
    pub latest_plan_version: u32,
    pub goal: Option<mimir_types::GoalRecord>,
    pub updated_at: Option<chrono::DateTime<chrono::Utc>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionRequestState {
    pub command_id: String,
    pub status: super::PromptCommandStatus,
    pub submission_key: Option<String>,
}

impl SessionControlSnapshot {
    pub(crate) fn from_active_path(path: &[&SessionEntry]) -> Self {
        mimir_types::metrics::JSONL_CONTROL_ENTRIES.add(path.len());
        Self {
            prompt_commands: request_states(path.iter().filter_map(|entry| entry.prompt_command())),
            latest_plan_lifecycle: latest_plan_lifecycle_from_path(path),
            latest_plan_version: latest_plan_version(
                path.iter().filter_map(|entry| entry.plan_lifecycle()),
            ),
            goal: path
                .iter()
                .rev()
                .find_map(|entry| entry.goal_change())
                .map(|change| change.goal.clone()),
            updated_at: path.iter().filter_map(|entry| entry_time(entry)).max(),
        }
    }

    pub(crate) fn saw(&mut self, entry: &SessionEntry) {
        self.updated_at = self.updated_at.max(entry_time(entry));
    }
}

fn entry_time(entry: &SessionEntry) -> Option<chrono::DateTime<chrono::Utc>> {
    chrono::DateTime::parse_from_rfc3339(entry.timestamp())
        .ok()
        .map(|time| time.with_timezone(&chrono::Utc))
}

fn request_states<'a>(
    commands: impl Iterator<Item = &'a SessionPromptCommand>,
) -> Vec<SessionRequestState> {
    let mut positions = std::collections::HashMap::new();
    let mut states = Vec::new();
    for command in commands {
        let state = SessionRequestState {
            command_id: command.command_id.clone(),
            status: command.status,
            submission_key: command.submission_key.clone(),
        };
        if let Some(&index) = positions.get(command.command_id.as_str()) {
            states[index] = state;
        } else {
            positions.insert(command.command_id.as_str(), states.len());
            states.push(state);
        }
    }
    states
}

impl SessionProjectionSnapshot {
    #[must_use]
    pub fn control_state(&self) -> SessionControlSnapshot {
        SessionControlSnapshot {
            prompt_commands: request_states(self.prompt_commands.iter()),
            latest_plan_lifecycle: self.latest_plan_lifecycle.clone(),
            latest_plan_version: latest_plan_version(self.display_items.iter().filter_map(
                |entry| match &entry.item {
                    SessionDisplayItem::PlanLifecycle(plan) => Some(plan),
                    _ => None,
                },
            )),
            goal: self.goal.clone(),
            updated_at: self.updated_at,
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct TerminalRun {
    /// Interrupted and failed runs are boundaries too.
    pub status: super::RunLifecycleStatus,
    pub source_boundary: String,
    pub observation_messages: Vec<Message>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct SessionDisplayEntry {
    pub entry_id: String,
    pub at: String,
    pub item: SessionDisplayItem,
}

#[derive(Debug)]
pub struct SessionDisplayCut<'a> {
    /// Normalized cut; `Root` for an empty journal.
    pub leaf: SessionLeafTarget,
    /// Journal entry IDs from the root to the cut, in order.
    pub path: Vec<&'a str>,
    /// Payloads are materialized only after selection.
    pub entries: Vec<SessionDisplayEntryRef<'a>>,
}

#[derive(Debug)]
pub struct SessionDisplayEntryRef<'a> {
    pub entry_id: &'a str,
    entry: &'a SessionEntry,
    measurement: Option<&'a super::SessionCompactionMeasurement>,
}

impl SessionDisplayEntryRef<'_> {
    /// Never panics for references this crate hands out: they always have a public display item.
    #[must_use]
    pub fn materialize(&self) -> SessionDisplayEntry {
        let item = if let Some(compaction) = self.entry.compaction() {
            SessionDisplayItem::Compaction(SessionCompactionDisplay {
                trigger: compaction.trigger,
                checkpoint_id: self.entry_id.to_string(),
                messages: compaction.messages.to_vec(),
                measurement: self.measurement.cloned(),
            })
        } else {
            display_item_from_entry(self.entry).expect("a display descriptor has a public item")
        };
        mimir_types::metrics::JSONL_DISPLAY_ENTRIES.increment();
        SessionDisplayEntry {
            entry_id: self.entry_id.to_string(),
            at: self.entry.timestamp().to_string(),
            item,
        }
    }
}

#[expect(
    clippy::large_enum_variant,
    reason = "session display items are persisted projection values; boxing only messages would add pervasive API churn for a size-only lint"
)]
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub enum SessionDisplayItem {
    Message(Message),
    SubagentCompletions(Vec<PromptCommandSubagentCompletion>),
    PlanLifecycle(SessionPlanLifecycle),
    Compaction(SessionCompactionDisplay),
    BranchSummary(String),

    PluginSnapshot(super::PluginDisplaySnapshot),
    Goal(SessionGoalEvent),
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct SessionGoalEvent {
    pub event: mimir_types::GoalEvent,
    pub change: mimir_types::GoalChange,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct SessionCompactionDisplay {
    pub trigger: SessionCompactionTrigger,
    pub checkpoint_id: String,
    pub messages: Vec<Message>,

    pub measurement: Option<super::SessionCompactionMeasurement>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSelection {
    pub selected_entry_id: String,
    /// Effective continuation leaf (the parent for editable user prompts).
    pub target_leaf: SessionLeafTarget,
    pub editor_text: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct SessionTranscriptCounts {
    pub assistant_turns: usize,
    pub tool_results: usize,
}

#[derive(Debug, Clone)]
pub struct SessionMoveOutcome {
    pub changed: bool,
    pub projection: Arc<SessionProjectionSnapshot>,
}

impl SessionTreeSnapshot {
    pub fn from_transcript(
        session_id: impl Into<String>,
        transcript: &SessionTranscript,
        active_leaf: &SessionLeafTarget,
    ) -> Result<Self> {
        let active_leaf = transcript.normalize_target(active_leaf)?;
        let active_path = transcript.active_path_entries(&active_leaf)?;
        Ok(Self::from_active_path(
            session_id,
            &transcript.entries,
            active_leaf,
            &active_path,
        ))
    }

    #[must_use]
    pub(crate) fn from_active_path(
        session_id: impl Into<String>,
        entries: &[SessionEntry],
        active_leaf: SessionLeafTarget,
        active_path: &[&SessionEntry],
    ) -> Self {
        let rows = tree_rows_from_entries(entries, active_path);
        let selected_entry_id = rows
            .iter()
            .rev()
            .find(|row| row.on_active_path)
            .map(|row| row.entry_id.clone());
        Self {
            session_id: session_id.into(),
            active_leaf,
            rows,
            selected_entry_id,
        }
    }
}

impl SessionProjectionSnapshot {
    pub fn from_transcript(
        session_id: impl Into<String>,
        generation: u64,
        transcript: &SessionTranscript,
        active_leaf: &SessionLeafTarget,
    ) -> Result<Self> {
        let active_leaf = transcript.normalize_target(active_leaf)?;
        let active_path = transcript.active_path_entries(&active_leaf)?;
        Ok(Self::from_active_path(
            session_id,
            generation,
            active_leaf,
            &active_path,
            SessionTotals::from_entries(&transcript.entries),
        ))
    }

    #[must_use]
    pub(crate) fn from_active_path(
        session_id: impl Into<String>,
        generation: u64,
        active_leaf: SessionLeafTarget,
        active_path: &[&SessionEntry],
        totals: SessionTotals,
    ) -> Self {
        let SessionTotals { usage } = totals;
        let projected_entries = project_entries(active_path);
        let model_messages = projected_entries
            .iter()
            .map(ProjectedSessionEntry::message)
            .collect::<Vec<_>>();
        let transcript_counts = SessionTranscriptCounts::from_messages(
            active_path.iter().filter_map(|entry| entry.message()),
        );
        let display_items = display_items_from_path(active_path);
        let mode = active_mode_from_path(active_path);
        let branch_state = active_branch_state_from_path(active_path);
        let plan_lifecycle = active_plan_lifecycle_from_path(active_path);
        let latest_plan_lifecycle = latest_plan_lifecycle_from_path(active_path);
        let pending_prompt_commands = pending_prompt_commands_from_path(active_path);

        let goal = active_path
            .iter()
            .rev()
            .find_map(|entry| entry.goal_change())
            .map(|change| change.goal.clone());

        let prompt_commands = prompt_commands_from_path(active_path);
        let run_lifecycles = run_lifecycles_from_path(active_path);
        let latest_terminal_run = terminal_run(active_path);
        let run_lifecycle = current_run_lifecycle_from_path(active_path);
        let file_context_records = active_file_context_records_from_path(active_path);
        let workspace_runtime_state = workspace_runtime_state_from_path(active_path);
        Self {
            session_id: session_id.into(),
            generation,
            active_leaf,
            projected_entries,
            latest_compaction: super::projection::latest_compaction(active_path),
            model_messages,
            display_items,
            mode,
            branch_state,
            plan_lifecycle,
            latest_plan_lifecycle,
            pending_prompt_commands,

            goal,

            prompt_commands,
            run_lifecycles,
            latest_terminal_run,
            run_lifecycle,
            file_context_records,
            workspace_runtime_state,
            transcript_counts,
            usage,
            updated_at: active_path
                .iter()
                .filter_map(|entry| entry_time(entry))
                .max(),
        }
    }
}

fn workspace_runtime_state_from_path(active_path: &[&SessionEntry]) -> WorkspaceRuntimeState {
    let mut state = WorkspaceRuntimeState::default();
    for entry in active_path {
        if let Some(message) = entry.message()
            && let Some(persisted) = workspace_state_from_message(message)
        {
            state = persisted;
        }
        if let Some(context) = entry.file_context()
            && context.source == super::SessionFileContextSource::UserEdited
        {
            state.revision = state.revision.saturating_add(1);
            state.mutations.push(mimir_types::WorkspaceMutation {
                revision: state.revision,
                tool_name: "external_change".to_string(),
                paths: vec![context.path.clone()],
            });
            let overflow = state
                .mutations
                .len()
                .saturating_sub(mimir_types::MAX_WORKSPACE_FACTS);
            if overflow > 0 {
                state.mutations.drain(..overflow);
            }
        }
    }
    state
}

fn workspace_state_from_message(message: &Message) -> Option<WorkspaceRuntimeState> {
    let details = match message {
        Message::User(user) => &user.details,
        Message::ToolResult(result) => &result.details,
        Message::Assistant(_) | Message::System(_) => return None,
    };
    WorkspaceRuntimeState::from_details(details)
}

fn terminal_run(active_path: &[&SessionEntry]) -> Option<TerminalRun> {
    let (terminal_index, terminal) = active_path
        .iter()
        .enumerate()
        .rev()
        .find_map(|(index, entry)| entry.run_lifecycle().map(|run| (index, run)))?;
    if terminal.status == super::RunLifecycleStatus::Started {
        return None;
    }
    let source_boundary = active_path[..terminal_index]
        .iter()
        .rev()
        .find(|entry| entry.can_start_compaction_boundary())?
        .id()
        .to_string();
    let started_index = active_path[..terminal_index]
        .iter()
        .enumerate()
        .rev()
        .find(|(_, entry)| {
            entry.run_lifecycle().is_some_and(|run| {
                run.run_id == terminal.run_id && run.status == super::RunLifecycleStatus::Started
            })
        })
        .map_or_else(
            || {
                active_path[..terminal_index]
                    .iter()
                    .rposition(|entry| entry.run_lifecycle().is_some())
            },
            |(index, _)| Some(index),
        );
    let run_entries =
        &active_path[started_index.map_or(0, |index| index.saturating_add(1))..terminal_index];
    Some(TerminalRun {
        status: terminal.status,
        source_boundary,
        observation_messages: observation_messages(run_entries),
    })
}

#[derive(Debug)]
struct ObservationUnit {
    messages: Vec<Message>,
    valid: bool,
}

pub(super) fn observation_messages(entries: &[&SessionEntry]) -> Vec<Message> {
    const MAX_UNITS: usize = 2;

    let messages = entries
        .iter()
        .filter_map(|entry| entry.message())
        .collect::<Vec<_>>();
    let mut units = Vec::new();
    let mut index = 0;
    while index < messages.len() {
        let message = messages[index];
        let Message::Assistant(_) = message else {
            index = index.saturating_add(1);
            continue;
        };
        let calls = message
            .get_tool_call_blocks()
            .into_iter()
            .filter_map(|block| match block {
                mimir_types::ContentBlock::ToolCall { id, name, .. } => {
                    Some((id.as_str(), name.as_str()))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        let mut unit_messages = vec![message.clone()];
        index = index.saturating_add(1);
        while let Some(Message::ToolResult(_)) = messages.get(index).copied() {
            unit_messages.push(messages[index].clone());
            index = index.saturating_add(1);
        }
        let results = unit_messages[1..]
            .iter()
            .filter_map(|message| match message {
                Message::ToolResult(result) => {
                    Some((result.tool_call_id.as_str(), result.tool_name.as_str()))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        let valid = if calls.is_empty() {
            results.is_empty()
        } else {
            calls.len() == results.len()
                && calls
                    .iter()
                    .all(|call| results.iter().filter(|result| **result == *call).count() == 1)
        };
        units.push(ObservationUnit {
            messages: unit_messages,
            valid,
        });
    }

    units[units.len().saturating_sub(MAX_UNITS)..]
        .iter()
        .filter(|unit| unit.valid)
        .flat_map(|unit| unit.messages.clone())
        .collect()
}

impl SessionProjectionSnapshot {
    #[must_use]
    pub fn revision(&self) -> SessionRevision {
        SessionRevision::new(
            self.generation,
            SessionRevisionLeaf::from_normalized_target(self.active_leaf.clone()),
        )
    }
}

/// Transcript-wide aggregates that do not depend on the selected branch.
#[derive(Debug, Clone, Default)]
pub(crate) struct SessionTotals {
    pub(crate) usage: Usage,
}

impl SessionTotals {
    pub(crate) fn from_entries(entries: &[SessionEntry]) -> Self {
        let mut totals = Self::default();
        for entry in entries {
            totals.push(entry);
        }
        totals
    }

    pub(crate) fn push(&mut self, entry: &SessionEntry) {
        if let Some(Message::Assistant(assistant)) = entry.message()
            && let Some(message_usage) = &assistant.usage
        {
            self.usage.merge(message_usage);
        }
        if let Some(lifecycle) = entry.run_lifecycle() {
            self.usage.merge(&lifecycle.auxiliary_usage);
        }
        if let Some(summary) = entry.branch_summary() {
            self.usage.merge(summary.usage);
        }
        if let Some(compaction) = entry.compaction() {
            self.usage.merge(compaction.usage);
        }
    }
}

impl SessionTranscriptCounts {
    fn from_messages<'a>(messages: impl Iterator<Item = &'a Message>) -> Self {
        let mut counts = Self::default();
        for message in messages {
            match message.role() {
                mimir_types::Role::Assistant => counts.assistant_turns += 1,
                mimir_types::Role::ToolResult => counts.tool_results += 1,
                mimir_types::Role::User | mimir_types::Role::System => {}
            }
        }
        counts
    }
}

pub(crate) fn display_items_from_path(path: &[&SessionEntry]) -> Vec<SessionDisplayEntry> {
    display_entries_from_path(path)
        .iter()
        .map(SessionDisplayEntryRef::materialize)
        .collect()
}

pub(crate) fn display_entries_from_path<'a>(
    path: &[&'a SessionEntry],
) -> Vec<SessionDisplayEntryRef<'a>> {
    let measurements = path
        .iter()
        .filter_map(|entry| entry.compaction_measurement())
        .map(|measurement| (measurement.checkpoint_id.as_str(), measurement))
        .collect::<std::collections::HashMap<_, _>>();
    path.iter()
        .filter(|entry| has_display_item(entry))
        .map(|entry| SessionDisplayEntryRef {
            entry_id: entry.id(),
            entry,
            measurement: measurements.get(entry.id()).copied(),
        })
        .collect()
}

fn has_display_item(entry: &SessionEntry) -> bool {
    if let Some(message) = entry.message() {
        return match message {
            Message::Assistant(assistant) => match &assistant.content {
                mimir_types::MessageContent::Blocks(blocks) => blocks.iter().any(|block| {
                    !matches!(
                        block,
                        mimir_types::ContentBlock::ToolCall {
                            invocation: None,
                            ..
                        }
                    )
                }),
                mimir_types::MessageContent::Text(_) => true,
            },
            _ => true,
        };
    }
    entry.tool_started().is_some()
        || entry.tool_finished().is_some()
        || entry.plugin_snapshot().is_some()
        || entry.compaction().is_some()
        || entry.branch_summary().is_some()
        || entry.plan_lifecycle().is_some()
        || entry
            .goal_change()
            .is_some_and(|change| change.event().is_some())
        || entry.prompt_command().is_some_and(|command| {
            command.status == super::PromptCommandStatus::Started
                && !command.subagent_completions.is_empty()
        })
}

fn display_item_from_entry(entry: &SessionEntry) -> Option<SessionDisplayItem> {
    if let Some(start) = entry.tool_started() {
        return Some(SessionDisplayItem::Message(start.message()));
    }
    if let Some(result) = entry.tool_finished() {
        return Some(SessionDisplayItem::Message(Message::ToolResult(
            result.clone(),
        )));
    }
    if let Some(snapshot) = entry.plugin_snapshot() {
        return Some(SessionDisplayItem::PluginSnapshot(snapshot.clone()));
    }
    if let Some(message) = entry.message() {
        if let Message::User(user) = message
            && message.display_text().is_empty()
            && let Some(completions) = user.details.get(mimir_types::USER_SUBAGENT_COMPLETIONS_KEY)
            && let Ok(completions) =
                serde_json::from_value::<Vec<PromptCommandSubagentCompletion>>(completions.clone())
            && !completions.is_empty()
        {
            return Some(SessionDisplayItem::SubagentCompletions(completions));
        }
        let mut message = message.clone();
        if let Message::Assistant(assistant) = &mut message
            && let mimir_types::MessageContent::Blocks(blocks) = &mut assistant.content
        {
            // Model-requested calls become public only after their admission record captures effective input.
            blocks.retain(|block| {
                !matches!(
                    block,
                    mimir_types::ContentBlock::ToolCall {
                        invocation: None,
                        ..
                    }
                )
            });
            // A call-only model message has no public row; its admission supplies the single authored start.
            if blocks.is_empty() {
                return None;
            }
        }
        return Some(SessionDisplayItem::Message(message));
    }
    if let Some(summary) = entry.branch_summary() {
        return Some(SessionDisplayItem::BranchSummary(
            summary.summary.to_string(),
        ));
    }
    if let Some(lifecycle) = entry.plan_lifecycle() {
        return Some(SessionDisplayItem::PlanLifecycle(lifecycle.clone()));
    }
    if let Some(change) = entry.goal_change() {
        return change.event().map(|event| {
            SessionDisplayItem::Goal(SessionGoalEvent {
                event,
                change: change.clone(),
            })
        });
    }
    entry.prompt_command().and_then(|command| {
        (command.status == super::PromptCommandStatus::Started
            && !command.subagent_completions.is_empty())
        .then(|| SessionDisplayItem::SubagentCompletions(command.subagent_completions.clone()))
    })
}
