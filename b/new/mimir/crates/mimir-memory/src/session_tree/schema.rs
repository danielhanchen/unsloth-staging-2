// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::{
    ExecutionBudgetSource, ExecutionTerminalCause, GoalChange, Message, PlanArtifactIdentity,
    PromptCommandReference, PromptCommandSkill, PromptCommandSubagentCompletion,
    PromptCommandSubagentMention, PromptIntent, Role, SessionBranchState, SessionMode, TaskIntent,
};
use serde::{Deserialize, Serialize};

use serde::ser::SerializeStruct;

use super::leaf::{SessionLeafTarget, SessionRevision};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SessionHeader {
    #[serde(rename = "type")]
    pub(crate) entry_type: String,
    pub version: u8,
    pub id: String,
    pub timestamp: String,
    pub cwd: String,
    pub origin: Option<SessionForkOrigin>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct SessionForkOrigin {
    pub session_id: String,
    pub entry_id: String,
}

pub const MAX_PLUGIN_SNAPSHOT_TEXT_BYTES: usize = 32 * 1024;
pub const MAX_PLUGIN_SNAPSHOT_LINES: usize = 256;
pub const MAX_PLUGIN_SNAPSHOT_SPANS: usize = 1_024;

/// Immutable, callback-free plugin display saved explicitly by the user.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct PluginDisplaySnapshot {
    pub plugin_id: String,
    pub title: String,
    pub revision: u64,

    pub anchor: PluginSnapshotAnchor,
    pub lines: Vec<PluginSnapshotLine>,
    pub fallback: String,
}

/// Immutable transcript coordinate captured when an inline surface first appeared.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct PluginSnapshotAnchor {
    pub turn: usize,
    pub part: usize,
    pub sequence: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PluginSnapshotLine {
    pub spans: Vec<PluginSnapshotSpan>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PluginSnapshotSpan {
    pub text: String,
    pub tone: PluginSnapshotTone,
    pub emphasis: PluginSnapshotEmphasis,
    /// Frozen host-rendered Markdown style, when semantic styling is insufficient.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub style: Option<ratatui_core::style::Style>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub italic: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub underline: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PluginSnapshotTone {
    Normal,
    Muted,
    Accent,
    Success,
    Warning,
    Error,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PluginSnapshotEmphasis {
    Plain,
    Bold,
    Dim,
}

#[derive(Debug, Clone)]
pub struct SessionEntry {
    id: String,
    parent_id: Option<String>,
    timestamp: String,
    payload: SessionEntryPayload,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", content = "payload", rename_all = "snake_case")]
pub(crate) enum SessionEntryPayload {
    Message(Message),
    ToolStarted(mimir_types::ToolInvocationStart),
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
    PluginSnapshot(PluginDisplaySnapshot),
    ActiveLeaf(Option<String>),
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum SessionEntryKind {
    Message,
    ToolStarted,
    ToolFinished,
    Compaction,
    CompactionMeasurement,
    FileContext,
    BranchSummary,
    BranchState,
    Mode,
    PromptCommand,
    RunLifecycle,
    PlanLifecycle,
    GoalChange,
    PluginSnapshot,
    ActiveLeaf,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SessionEntryWire {
    id: String,
    parent_id: Option<String>,
    timestamp: String,
    #[serde(rename = "type")]
    kind: SessionEntryKind,
    // Raw so each payload is parsed once, straight into its typed record.
    payload: Box<serde_json::value::RawValue>,
}

impl Serialize for SessionEntry {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let tagged = serde_json::to_value(&self.payload).map_err(serde::ser::Error::custom)?;
        let tagged = tagged
            .as_object()
            .ok_or_else(|| serde::ser::Error::custom("session entry payload is not an object"))?;
        let mut wire = serializer.serialize_struct("SessionEntry", 5)?;
        wire.serialize_field("id", &self.id)?;
        wire.serialize_field("parentId", &self.parent_id)?;
        wire.serialize_field("timestamp", &self.timestamp)?;
        wire.serialize_field("type", &tagged["type"])?;
        wire.serialize_field("payload", &tagged["payload"])?;
        wire.end()
    }
}

impl<'de> Deserialize<'de> for SessionEntry {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let wire = SessionEntryWire::deserialize(deserializer)?;
        let payload = match wire.kind {
            SessionEntryKind::Message => SessionEntryPayload::Message(
                serde_json::from_str(wire.payload.get()).map_err(serde::de::Error::custom)?,
            ),
            SessionEntryKind::ToolStarted => SessionEntryPayload::ToolStarted(
                serde_json::from_str(wire.payload.get()).map_err(serde::de::Error::custom)?,
            ),
            SessionEntryKind::ToolFinished => SessionEntryPayload::ToolFinished(
                serde_json::from_str(wire.payload.get()).map_err(serde::de::Error::custom)?,
            ),
            SessionEntryKind::Compaction => SessionEntryPayload::Compaction(
                serde_json::from_str(wire.payload.get()).map_err(serde::de::Error::custom)?,
            ),
            SessionEntryKind::CompactionMeasurement => SessionEntryPayload::CompactionMeasurement(
                serde_json::from_str(wire.payload.get()).map_err(serde::de::Error::custom)?,
            ),
            SessionEntryKind::FileContext => SessionEntryPayload::FileContext(
                serde_json::from_str(wire.payload.get()).map_err(serde::de::Error::custom)?,
            ),
            SessionEntryKind::BranchSummary => SessionEntryPayload::BranchSummary(
                serde_json::from_str(wire.payload.get()).map_err(serde::de::Error::custom)?,
            ),
            SessionEntryKind::BranchState => SessionEntryPayload::BranchState(
                serde_json::from_str(wire.payload.get()).map_err(serde::de::Error::custom)?,
            ),
            SessionEntryKind::Mode => SessionEntryPayload::Mode(
                serde_json::from_str(wire.payload.get()).map_err(serde::de::Error::custom)?,
            ),
            SessionEntryKind::PromptCommand => SessionEntryPayload::PromptCommand(
                serde_json::from_str(wire.payload.get()).map_err(serde::de::Error::custom)?,
            ),
            SessionEntryKind::RunLifecycle => SessionEntryPayload::RunLifecycle(
                serde_json::from_str(wire.payload.get()).map_err(serde::de::Error::custom)?,
            ),
            SessionEntryKind::PlanLifecycle => SessionEntryPayload::PlanLifecycle(
                serde_json::from_str(wire.payload.get()).map_err(serde::de::Error::custom)?,
            ),
            SessionEntryKind::GoalChange => SessionEntryPayload::GoalChange(
                serde_json::from_str(wire.payload.get()).map_err(serde::de::Error::custom)?,
            ),
            SessionEntryKind::PluginSnapshot => SessionEntryPayload::PluginSnapshot(
                serde_json::from_str(wire.payload.get()).map_err(serde::de::Error::custom)?,
            ),
            SessionEntryKind::ActiveLeaf => SessionEntryPayload::ActiveLeaf(
                serde_json::from_str(wire.payload.get()).map_err(serde::de::Error::custom)?,
            ),
        };
        Ok(Self {
            id: wire.id,
            parent_id: wire.parent_id,
            timestamp: wire.timestamp,
            payload,
        })
    }
}

impl SessionEntry {
    #[must_use]
    pub fn new_tool_started(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        start: mimir_types::ToolInvocationStart,
    ) -> Self {
        Self {
            id,
            parent_id,
            timestamp,
            payload: SessionEntryPayload::ToolStarted(start),
        }
    }

    #[must_use]
    pub fn new_tool_finished(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        result: mimir_types::ToolResultMessage,
    ) -> Self {
        Self {
            id,
            parent_id,
            timestamp,
            payload: SessionEntryPayload::ToolFinished(result),
        }
    }

    #[must_use]
    pub fn tool_started(&self) -> Option<&mimir_types::ToolInvocationStart> {
        match &self.payload {
            SessionEntryPayload::ToolStarted(start) => Some(start),
            _ => None,
        }
    }

    #[must_use]
    pub fn tool_finished(&self) -> Option<&mimir_types::ToolResultMessage> {
        match &self.payload {
            SessionEntryPayload::ToolFinished(result) => Some(result),
            _ => None,
        }
    }

    #[must_use]
    pub fn new_message(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        message: Message,
    ) -> Self {
        Self {
            id,
            parent_id,
            timestamp,
            payload: SessionEntryPayload::Message(message),
        }
    }

    #[must_use]
    pub fn new_compaction(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        compaction: SessionCompaction,
    ) -> Self {
        Self {
            id,
            parent_id,
            timestamp,
            payload: SessionEntryPayload::Compaction(compaction),
        }
    }

    #[must_use]
    pub fn new_compaction_measurement(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        measurement: SessionCompactionMeasurement,
    ) -> Self {
        Self {
            id,
            parent_id,
            timestamp,
            payload: SessionEntryPayload::CompactionMeasurement(measurement),
        }
    }
    #[must_use]
    pub fn new_file_context(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        context: SessionFileContextRecord,
    ) -> Self {
        Self {
            id,
            parent_id,
            timestamp,
            payload: SessionEntryPayload::FileContext(context),
        }
    }

    #[must_use]
    pub fn new_branch_summary(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        summary: SessionBranchSummary,
    ) -> Self {
        Self {
            id,
            parent_id,
            timestamp,
            payload: SessionEntryPayload::BranchSummary(summary),
        }
    }

    #[must_use]
    pub fn new_mode(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        mode: SessionMode,
    ) -> Self {
        Self {
            id,
            parent_id,
            timestamp,
            payload: SessionEntryPayload::Mode(mode),
        }
    }
    #[must_use]
    pub fn new_branch_state(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        state: SessionBranchState,
    ) -> Self {
        Self {
            id,
            parent_id,
            timestamp,
            payload: SessionEntryPayload::BranchState(state),
        }
    }

    #[must_use]
    pub fn new_active_leaf(id: String, timestamp: String, target_leaf_id: Option<String>) -> Self {
        Self {
            id,
            parent_id: None,
            timestamp,
            payload: SessionEntryPayload::ActiveLeaf(target_leaf_id),
        }
    }

    #[must_use]
    pub fn new_prompt_command(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        command: SessionPromptCommand,
    ) -> Self {
        Self {
            id,
            parent_id,
            timestamp,
            payload: SessionEntryPayload::PromptCommand(command),
        }
    }

    #[must_use]
    pub fn new_run_lifecycle(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        lifecycle: SessionRunLifecycle,
    ) -> Self {
        Self {
            id,
            parent_id,
            timestamp,
            payload: SessionEntryPayload::RunLifecycle(lifecycle),
        }
    }

    #[must_use]
    pub fn new_plan_lifecycle(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        lifecycle: SessionPlanLifecycle,
    ) -> Self {
        Self {
            id,
            parent_id,
            timestamp,
            payload: SessionEntryPayload::PlanLifecycle(lifecycle),
        }
    }

    #[must_use]
    pub fn new_goal_change(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        change: GoalChange,
    ) -> Self {
        Self {
            id,
            parent_id,
            timestamp,
            payload: SessionEntryPayload::GoalChange(change),
        }
    }

    #[must_use]
    pub fn new_plugin_snapshot(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        snapshot: PluginDisplaySnapshot,
    ) -> Self {
        Self {
            id,
            parent_id,
            timestamp,
            payload: SessionEntryPayload::PluginSnapshot(snapshot),
        }
    }

    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    #[must_use]
    pub fn parent_id(&self) -> Option<&str> {
        self.parent_id.as_deref()
    }

    #[must_use]
    pub fn timestamp(&self) -> &str {
        &self.timestamp
    }

    #[must_use]
    pub fn message(&self) -> Option<&Message> {
        match &self.payload {
            SessionEntryPayload::Message(message) => Some(message),
            _ => None,
        }
    }

    #[must_use]
    pub fn compaction(&self) -> Option<SessionCompactionRef<'_>> {
        match &self.payload {
            SessionEntryPayload::Compaction(compaction) => Some(SessionCompactionRef {
                trigger: compaction.trigger,
                source_revision: &compaction.source_revision,
                source_boundary: &compaction.source_boundary,
                usage: &compaction.usage,
                messages: &compaction.messages,
            }),
            _ => None,
        }
    }

    #[must_use]
    pub fn compaction_measurement(&self) -> Option<&SessionCompactionMeasurement> {
        match &self.payload {
            SessionEntryPayload::CompactionMeasurement(measurement) => Some(measurement),
            _ => None,
        }
    }

    #[must_use]
    pub fn file_context(&self) -> Option<&SessionFileContextRecord> {
        match &self.payload {
            SessionEntryPayload::FileContext(context) => Some(context),
            _ => None,
        }
    }

    #[must_use]
    pub fn branch_summary(&self) -> Option<SessionBranchSummaryRef<'_>> {
        match &self.payload {
            SessionEntryPayload::BranchSummary(summary) => Some(SessionBranchSummaryRef {
                summary: &summary.summary,
                source_leaf_id: &summary.source_leaf_id,
                target_leaf_id: summary.target_leaf_id.as_deref(),
                message_count: summary.message_count,
                custom_prompt: summary.custom_prompt.as_deref(),
                usage: &summary.usage,
            }),
            _ => None,
        }
    }

    #[must_use]
    pub fn branch_state(&self) -> Option<&SessionBranchState> {
        match &self.payload {
            SessionEntryPayload::BranchState(state) => Some(state),
            _ => None,
        }
    }

    #[must_use]
    pub fn mode(&self) -> Option<&SessionMode> {
        match &self.payload {
            SessionEntryPayload::Mode(mode) => Some(mode),
            _ => None,
        }
    }

    #[must_use]
    pub fn prompt_command(&self) -> Option<&SessionPromptCommand> {
        match &self.payload {
            SessionEntryPayload::PromptCommand(command) => Some(command),
            _ => None,
        }
    }

    #[must_use]
    pub fn run_lifecycle(&self) -> Option<&SessionRunLifecycle> {
        match &self.payload {
            SessionEntryPayload::RunLifecycle(lifecycle) => Some(lifecycle),
            _ => None,
        }
    }

    #[must_use]
    pub fn plan_lifecycle(&self) -> Option<&SessionPlanLifecycle> {
        match &self.payload {
            SessionEntryPayload::PlanLifecycle(lifecycle) => Some(lifecycle),
            _ => None,
        }
    }

    #[must_use]
    pub fn goal_change(&self) -> Option<&GoalChange> {
        match &self.payload {
            SessionEntryPayload::GoalChange(change) => Some(change),
            _ => None,
        }
    }

    #[must_use]
    pub fn plugin_snapshot(&self) -> Option<&PluginDisplaySnapshot> {
        match &self.payload {
            SessionEntryPayload::PluginSnapshot(snapshot) => Some(snapshot),
            _ => None,
        }
    }

    #[must_use]
    pub fn active_leaf_target(&self) -> Option<SessionLeafTarget> {
        match &self.payload {
            SessionEntryPayload::ActiveLeaf(target_leaf_id) => {
                Some(SessionLeafTarget::from_owned(target_leaf_id.clone()))
            }
            _ => None,
        }
    }

    #[must_use]
    pub(crate) fn is_tree_selectable(&self) -> bool {
        matches!(
            self.payload,
            SessionEntryPayload::Message(_)
                | SessionEntryPayload::Compaction(_)
                | SessionEntryPayload::BranchSummary(_)
        )
    }

    pub(crate) fn is_branch_entry(&self) -> bool {
        !matches!(self.payload, SessionEntryPayload::ActiveLeaf(_))
    }
    #[must_use]
    pub fn user_prompt_text(&self) -> Option<String> {
        match &self.payload {
            SessionEntryPayload::Message(message) if message.role() == Role::User => {
                Some(message.display_text())
            }
            _ => None,
        }
    }

    pub(crate) fn can_start_compaction_boundary(&self) -> bool {
        matches!(
            self.payload,
            SessionEntryPayload::Message(_) | SessionEntryPayload::BranchSummary(_)
        )
    }

    pub(crate) fn payload(&self) -> &SessionEntryPayload {
        &self.payload
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct SessionCompaction {
    pub trigger: SessionCompactionTrigger,
    pub source_revision: SessionRevision,
    pub source_boundary: String,
    pub usage: mimir_types::Usage,
    pub messages: Vec<Message>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SessionCompactionMeasurementBasis {
    /// Full assembled provider request, including prompt and tool definitions.
    AssembledRequest,
    /// Projected model-message estimate used by idle manual compression.
    ProjectedMessages,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct SessionCompactionMeasurement {
    pub checkpoint_id: String,
    pub basis: SessionCompactionMeasurementBasis,
    pub before_tokens: u64,
    pub after_tokens: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct SessionFileContextRecord {
    pub path: String,
    pub content_fingerprint: String,
    pub source: SessionFileContextSource,
    pub observed_at: String,
    pub requires_reread: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SessionFileContextSource {
    ReadTool,
    MimirEdited,
    UserEdited,
    FileMentioned,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct SessionBranchSummary {
    pub summary: String,
    pub source_leaf_id: String,
    pub target_leaf_id: Option<String>,
    pub message_count: usize,
    pub custom_prompt: Option<String>,
    pub usage: mimir_types::Usage,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PromptCommandStatus {
    Queued,
    Started,
    Cancelled,
    Completed,
    Errored,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct SessionPromptCommand {
    pub command_id: String,
    pub status: PromptCommandStatus,
    pub text: String,
    pub references: Vec<PromptCommandReference>,
    pub skills: Vec<PromptCommandSkill>,
    pub subagents: Vec<PromptCommandSubagentMention>,
    pub subagent_completions: Vec<PromptCommandSubagentCompletion>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub plugin_notices: Vec<mimir_types::PluginNotice>,
    pub images: Vec<PromptCommandImage>,
    pub prompt_intent: PromptIntent,
    pub task_intent: TaskIntent,
    /// The submitter's opaque idempotency key; a repeated key names this request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub submission_key: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct PromptCommandImage {
    pub placeholder: String,
    pub source: mimir_types::ImageSource,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RunLifecycleStatus {
    Started,
    Interrupted,
    Cancelled,
    Deadline,
    Completed,
    Errored,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct SessionRunLifecycle {
    pub run_id: String,
    pub status: RunLifecycleStatus,
    pub prompt_command_id: String,
    pub budget_source: ExecutionBudgetSource,
    #[serde(deserialize_with = "deserialize_required_option")]
    pub budget_limit_ms: Option<u64>,
    pub started_at: String,
    #[serde(deserialize_with = "deserialize_required_option")]
    pub deadline_at: Option<String>,
    #[serde(deserialize_with = "deserialize_required_option")]
    pub finished_at: Option<String>,
    #[serde(deserialize_with = "deserialize_required_option")]
    pub terminal_cause: Option<ExecutionTerminalCause>,

    pub consumed_ms: u64,
    pub model_calls: u32,
    pub tool_calls: u32,
    pub auxiliary_usage: mimir_types::Usage,
}

fn deserialize_required_option<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PlanLifecycleStatus {
    ReviewPending,
    SavedStopped,
    Accepted,
    Implementing,
    Completed,
    Abandoned,
}

impl PlanLifecycleStatus {
    #[must_use]
    pub const fn is_active(self) -> bool {
        !matches!(self, Self::Completed | Self::Abandoned)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct SessionPlanLifecycle {
    pub artifact: PlanArtifactIdentity,
    pub status: PlanLifecycleStatus,
    /// SHA-256 of the artifact as this entry recorded it; a file that differs was edited afterwards.
    pub fingerprint: String,
    /// None means the saved lifecycle has no body; never substitute today's file.
    pub markdown: Option<String>,
}

#[derive(Debug, Clone, Copy)]
pub struct SessionBranchSummaryRef<'a> {
    pub summary: &'a str,
    pub source_leaf_id: &'a str,
    pub target_leaf_id: Option<&'a str>,
    pub message_count: usize,
    pub custom_prompt: Option<&'a str>,
    pub usage: &'a mimir_types::Usage,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SessionCompactionTrigger {
    Automatic,
    Manual,
    /// The user chose to implement an accepted plan in a fresh context.
    PlanHandoff,
}

#[derive(Debug, Clone, Copy)]
pub struct SessionCompactionRef<'a> {
    pub trigger: SessionCompactionTrigger,
    pub source_revision: &'a SessionRevision,
    pub source_boundary: &'a str,
    pub usage: &'a mimir_types::Usage,
    pub messages: &'a [Message],
}
