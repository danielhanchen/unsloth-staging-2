// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::SessionBranchState;

use crate::session_tree::{
    SessionBranchSummary, SessionBranchSummaryRef, SessionCompaction, SessionCompactionMeasurement,
    SessionEntry, SessionFileContextRecord, SessionLeafTarget, SessionPlanLifecycle,
    SessionPromptCommand, SessionRevision, SessionRunLifecycle, SessionTranscript,
    validate_branch_state, validate_branch_summary, validate_compaction, validate_file_context,
    validate_plan_lifecycle, validate_prompt_command, validate_run_lifecycle,
};
use mimir_types::{GoalChange, Message, MimirError, Result, SessionMode};
use std::{
    collections::HashSet,
    fmt::{Display, Formatter},
};

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum SessionAppendParent {
    #[default]
    Active,
    Target(SessionLeafTarget),
}

#[derive(Debug, Clone, PartialEq)]
pub enum SessionAppendItem {
    Message(Message),
    /// Public admission semantics; not a second model tool call.
    ToolStarted(mimir_types::ToolInvocationStart),
    /// A public result for a plugin/user invocation outside model history.
    ToolFinished(mimir_types::ToolResultMessage),
    Compaction(SessionCompaction),

    CompactionMeasurement(SessionCompactionMeasurement),
    FileContext(SessionFileContextRecord),
    BranchSummary(SessionBranchSummary),
    BranchState(SessionBranchState),
    Mode(SessionMode),
    PromptCommand(SessionPromptCommand),
    RunLifecycle(SessionRunLifecycle),
    PlanLifecycle(SessionPlanLifecycle),
    GoalChange(GoalChange),

    /// Append an explicit inert plugin display snapshot outside model history.
    PluginSnapshot(crate::PluginDisplaySnapshot),
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionAppendOutcome {
    pub entry_ids: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionRevisionAppendOutcome {
    Appended(SessionAppendOutcome),
    /// The session changed before the batch could be appended.
    Stale {
        /// Current concrete revision observed inside the critical section.
        current: SessionRevision,
    },
}

/// Error returned when a session append batch partially fails.
#[derive(Debug)]
pub struct SessionAppendError {
    pub appended_entries: usize,
    pub entry_ids: Vec<String>,
    pub source: MimirError,
}

pub type SessionAppendResult = std::result::Result<SessionAppendOutcome, SessionAppendError>;

impl Display for SessionAppendError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "session append failed after appending {} entries: {}",
            self.appended_entries, self.source
        )
    }
}

impl std::error::Error for SessionAppendError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

impl From<SessionAppendError> for MimirError {
    fn from(error: SessionAppendError) -> Self {
        error.source
    }
}

pub(crate) fn append_error(
    appended_entries: usize,
    entry_ids: Vec<String>,
    source: MimirError,
) -> SessionAppendError {
    SessionAppendError {
        appended_entries,
        entry_ids,
        source,
    }
}

pub(crate) fn build_append_entries<S>(
    session: &S,
    active_leaf: SessionLeafTarget,
    parent: SessionAppendParent,
    items: &[SessionAppendItem],
    mut next_id: impl FnMut() -> String,
    mut timestamp: impl FnMut() -> String,
) -> Result<Vec<SessionEntry>>
where
    S: SessionAppendContext + ?Sized,
{
    let mut parent_id = match parent {
        SessionAppendParent::Active => active_leaf.entry_id_or_else(|| session.default_leaf_id()),
        SessionAppendParent::Target(target) => session.resolved_entry_id(&target),
    };
    let active_target = SessionLeafTarget::from_owned(parent_id.clone());
    let mut compaction_boundaries = session.compaction_boundary_ids(&active_target)?;

    let mut compaction_ids = session.compaction_ids(&active_target)?;
    let mut appended_branch_ids = HashSet::with_capacity(items.len());
    let mut entries = Vec::with_capacity(items.len());

    for item in items {
        let id = next_id();
        let entry = append_item_entry(id.clone(), parent_id.clone(), timestamp(), item);
        validate_append_entry(
            session,
            &appended_branch_ids,
            &compaction_boundaries,
            &compaction_ids,
            &entry,
        )?;
        if entry.can_start_compaction_boundary() {
            compaction_boundaries.insert(id.clone());
        }
        if entry.compaction().is_some() {
            compaction_ids.insert(id.clone());
        }
        appended_branch_ids.insert(id.clone());
        parent_id = Some(id);
        entries.push(entry);
    }

    Ok(entries)
}

pub(crate) trait SessionAppendContext {
    fn default_leaf_id(&self) -> Option<String>;

    fn resolved_entry_id(&self, target: &SessionLeafTarget) -> Option<String>;

    fn compaction_boundary_ids(&self, target: &SessionLeafTarget) -> Result<HashSet<String>>;

    fn compaction_ids(&self, target: &SessionLeafTarget) -> Result<HashSet<String>>;

    fn validate_leaf_target(&self, target: &SessionLeafTarget) -> Result<()>;
}

impl SessionAppendContext for SessionTranscript {
    fn default_leaf_id(&self) -> Option<String> {
        Self::default_leaf_id(self)
    }

    fn resolved_entry_id(&self, target: &SessionLeafTarget) -> Option<String> {
        Self::resolved_entry_id(self, target)
    }

    fn compaction_boundary_ids(&self, target: &SessionLeafTarget) -> Result<HashSet<String>> {
        Ok(Self::active_path_entries(self, target)?
            .into_iter()
            .filter(|entry| entry.can_start_compaction_boundary())
            .map(|entry| entry.id().to_string())
            .collect())
    }

    fn compaction_ids(&self, target: &SessionLeafTarget) -> Result<HashSet<String>> {
        Ok(Self::active_path_entries(self, target)?
            .into_iter()
            .filter(|entry| entry.compaction().is_some())
            .map(|entry| entry.id().to_string())
            .collect())
    }

    fn validate_leaf_target(&self, target: &SessionLeafTarget) -> Result<()> {
        Self::active_path_entries(self, target).map(|_| ())
    }
}

fn append_item_entry(
    id: String,
    parent_id: Option<String>,
    timestamp: String,
    item: &SessionAppendItem,
) -> SessionEntry {
    match item {
        SessionAppendItem::Message(message) => {
            SessionEntry::new_message(id, parent_id, timestamp, message.clone())
        }
        SessionAppendItem::Compaction(compaction) => {
            SessionEntry::new_compaction(id, parent_id, timestamp, compaction.clone())
        }

        SessionAppendItem::CompactionMeasurement(measurement) => {
            SessionEntry::new_compaction_measurement(id, parent_id, timestamp, measurement.clone())
        }
        SessionAppendItem::FileContext(context) => {
            SessionEntry::new_file_context(id, parent_id, timestamp, context.clone())
        }
        SessionAppendItem::BranchSummary(summary) => {
            SessionEntry::new_branch_summary(id, parent_id, timestamp, summary.clone())
        }
        SessionAppendItem::BranchState(state) => {
            SessionEntry::new_branch_state(id, parent_id, timestamp, state.clone())
        }
        SessionAppendItem::Mode(mode) => SessionEntry::new_mode(id, parent_id, timestamp, *mode),
        SessionAppendItem::PromptCommand(command) => {
            SessionEntry::new_prompt_command(id, parent_id, timestamp, command.clone())
        }
        SessionAppendItem::RunLifecycle(lifecycle) => {
            SessionEntry::new_run_lifecycle(id, parent_id, timestamp, lifecycle.clone())
        }
        SessionAppendItem::PlanLifecycle(lifecycle) => {
            SessionEntry::new_plan_lifecycle(id, parent_id, timestamp, lifecycle.clone())
        }
        SessionAppendItem::ToolStarted(start) => {
            SessionEntry::new_tool_started(id, parent_id, timestamp, start.clone())
        }
        SessionAppendItem::ToolFinished(result) => {
            SessionEntry::new_tool_finished(id, parent_id, timestamp, result.clone())
        }
        SessionAppendItem::GoalChange(change) => {
            SessionEntry::new_goal_change(id, parent_id, timestamp, change.clone())
        }

        SessionAppendItem::PluginSnapshot(snapshot) => {
            SessionEntry::new_plugin_snapshot(id, parent_id, timestamp, snapshot.clone())
        }
    }
}

fn validate_append_entry<S>(
    session: &S,
    appended_branch_ids: &HashSet<String>,
    compaction_boundaries: &HashSet<String>,

    compaction_ids: &HashSet<String>,
    entry: &SessionEntry,
) -> Result<()>
where
    S: SessionAppendContext + ?Sized,
{
    if let Some(compaction) = entry.compaction() {
        validate_append_compaction(entry.id(), compaction_boundaries, compaction)?;
    }

    if let Some(measurement) = entry.compaction_measurement() {
        let checkpoint_id = measurement.checkpoint_id.as_str();
        if checkpoint_id.is_empty()
            || checkpoint_id.trim() != checkpoint_id
            || !compaction_ids.contains(checkpoint_id)
        {
            return Err(MimirError::Config(format!(
                "Checkpoint measurement '{}' does not reference a canonical compaction ID on the active path",
                measurement.checkpoint_id
            )));
        }
    }
    if let Some(context) = entry.file_context() {
        validate_file_context(entry.id(), context)?;
    }
    if let Some(summary) = entry.branch_summary() {
        validate_append_branch_summary(session, appended_branch_ids, entry.id(), summary)?;
    }
    if let Some(state) = entry.branch_state() {
        validate_branch_state(entry.id(), state)?;
    }
    if let Some(command) = entry.prompt_command() {
        validate_prompt_command(entry.id(), command)?;
    }
    if let Some(lifecycle) = entry.run_lifecycle() {
        validate_run_lifecycle(entry.id(), lifecycle)?;
    }
    if let Some(lifecycle) = entry.plan_lifecycle() {
        validate_plan_lifecycle(entry.id(), lifecycle)?;
    }
    if let Some(snapshot) = entry.plugin_snapshot() {
        validate_plugin_snapshot(entry.id(), snapshot)?;
    }

    Ok(())
}

fn validate_append_compaction(
    id: &str,
    compaction_boundaries: &HashSet<String>,
    compaction: crate::SessionCompactionRef<'_>,
) -> Result<()> {
    validate_compaction(id, compaction)?;
    if !compaction_boundaries.contains(compaction.source_boundary) {
        return Err(MimirError::Config(format!(
            "Compaction sourceBoundary '{}' is not on the active path",
            compaction.source_boundary
        )));
    }
    Ok(())
}

fn validate_append_branch_summary<S>(
    session: &S,
    appended_branch_ids: &HashSet<String>,
    id: &str,
    summary: SessionBranchSummaryRef<'_>,
) -> Result<()>
where
    S: SessionAppendContext + ?Sized,
{
    validate_branch_summary(id, summary)?;
    validate_append_leaf_target(
        session,
        appended_branch_ids,
        &SessionLeafTarget::entry(summary.source_leaf_id),
    )?;
    validate_append_leaf_target(
        session,
        appended_branch_ids,
        &SessionLeafTarget::from_owned(summary.target_leaf_id.map(ToString::to_string)),
    )
}

fn validate_append_leaf_target<S>(
    session: &S,
    appended_branch_ids: &HashSet<String>,
    target: &SessionLeafTarget,
) -> Result<()>
where
    S: SessionAppendContext + ?Sized,
{
    let SessionLeafTarget::Entry(id) = target else {
        return Ok(());
    };
    if appended_branch_ids.contains(id.trim()) {
        return Ok(());
    }
    session.validate_leaf_target(target)
}

fn validate_plugin_snapshot(id: &str, snapshot: &crate::PluginDisplaySnapshot) -> Result<()> {
    if snapshot.plugin_id.trim().is_empty()
        || snapshot.title.trim().is_empty()
        || snapshot.revision == 0
        || snapshot.lines.len() > crate::MAX_PLUGIN_SNAPSHOT_LINES
        || snapshot.fallback.len() > crate::MAX_PLUGIN_SNAPSHOT_TEXT_BYTES
    {
        return Err(MimirError::Config(format!(
            "Plugin snapshot '{id}' has invalid identity or bounds"
        )));
    }
    let spans = snapshot
        .lines
        .iter()
        .flat_map(|line| line.spans.iter())
        .collect::<Vec<_>>();
    let text_bytes = spans.iter().map(|span| span.text.len()).sum::<usize>();
    if spans.len() > crate::MAX_PLUGIN_SNAPSHOT_SPANS
        || text_bytes > crate::MAX_PLUGIN_SNAPSHOT_TEXT_BYTES
        || snapshot.fallback.contains('\0')
        || spans.iter().any(|span| span.text.contains('\0'))
    {
        return Err(MimirError::Config(format!(
            "Plugin snapshot '{id}' exceeds semantic content bounds"
        )));
    }
    Ok(())
}
