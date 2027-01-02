// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::mode::SessionMode;
use serde::{Deserialize, Serialize};

use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct PlanArtifactIdentity {
    pub plan_id: String,
    pub slug: String,
    pub display_name: String,
}

impl PlanArtifactIdentity {
    #[must_use]
    pub fn new(
        plan_id: impl Into<String>,
        slug: impl Into<String>,
        display_name: impl Into<String>,
    ) -> Self {
        Self {
            plan_id: plan_id.into(),
            slug: slug.into(),
            display_name: display_name.into(),
        }
    }

    #[must_use]
    pub fn path_in(&self, cwd: impl AsRef<std::path::Path>) -> PathBuf {
        cwd.as_ref()
            .join(".mimir")
            .join("plans")
            .join(format!("{}.md", self.slug))
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AcceptedPlanContext {
    CurrentSession,
    /// The caller must have reset the conversation context first.
    FreshSession,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PromptIntent {
    Fresh,
    Ask,
    Continue,
    RealtimeFollowUp,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct PromptCommandReference {
    pub visible_text: String,
    pub path: PathBuf,
    pub kind: PromptCommandReferenceKind,
    pub line_range: Option<PromptCommandLineRange>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum PromptCommandReferenceKind {
    File,
    Directory,
}

/// One-based inclusive line range.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct PromptCommandLineRange {
    pub start: usize,
    pub end: usize,
}

/// Zero-based byte range into the prompt text.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct PromptCommandTextRange {
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct PromptCommandSkill {
    pub visible_text: String,
    pub name: String,
    pub path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_range: Option<PromptCommandTextRange>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct PromptCommandSubagentMention {
    pub visible_text: String,
    pub name: String,
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_range: Option<PromptCommandTextRange>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SubagentRunStatus {
    Queued,
    Running,
    Completed,
    Failed,
    /// The child exhausted its execution allocation.
    Deadline,
    Stopped,
    /// The saved attempt was active when its runtime stopped.
    Interrupted,
}

impl SubagentRunStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Deadline => "deadline",
            Self::Stopped => "stopped",
            Self::Interrupted => "interrupted",
        }
    }

    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Failed | Self::Deadline | Self::Stopped | Self::Interrupted
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct SubagentRunPresentation {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempt: Option<u32>,
    pub agent_id: String,
    pub agent: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub description: String,
    pub status: SubagentRunStatus,
    #[serde(default, skip_serializing_if = "is_false")]
    pub continued: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub background: bool,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub turns: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub phase: String,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub tool_uses: u32,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_percent: Option<u8>,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub compactions: u32,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub elapsed_ms: u64,
}

impl SubagentRunPresentation {
    #[must_use]
    pub fn new(
        agent_id: impl Into<String>,
        agent: impl Into<String>,
        description: impl Into<String>,
        status: SubagentRunStatus,
    ) -> Self {
        Self {
            attempt: None,
            agent_id: agent_id.into(),
            agent: agent.into(),
            model: None,
            description: description.into(),
            status,
            continued: false,
            background: false,
            turns: 0,
            timeout_ms: None,
            remaining_ms: None,
            phase: String::new(),
            tool_uses: 0,
            tokens: 0,
            context_percent: None,
            compactions: 0,
            elapsed_ms: 0,
        }
    }

    #[must_use]
    pub fn same_semantic_progress(&self, other: &Self) -> bool {
        self.attempt == other.attempt
            && self.agent_id == other.agent_id
            && self.agent == other.agent
            && self.model == other.model
            && self.description == other.description
            && self.status == other.status
            && self.continued == other.continued
            && self.background == other.background
            && self.turns == other.turns
            && self.timeout_ms == other.timeout_ms
            && self.phase == other.phase
            && self.tool_uses == other.tool_uses
            && self.tokens == other.tokens
            && self.context_percent == other.context_percent
            && self.compactions == other.compactions
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct PluginNotice {
    pub plugin: String,
    /// Display name; empty in records that predate this field.
    #[serde(default)]
    pub name: String,
    /// Plugin-chosen coalescing key.
    pub key: String,
    pub title: String,
    pub body: String,
    /// Whether the notice woke the session rather than waiting for a boundary.
    #[serde(default)]
    pub wake: bool,
}

/// A person's direct action on one attempt, reported to the parent agent at its next model boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserSubagentAction {
    pub agent_id: String,
    pub attempt: u32,
    pub kind: UserSubagentActionKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UserSubagentActionKind {
    Messaged(String),
    Stopped,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct PromptCommandSubagentCompletion {
    #[serde(flatten)]
    pub run: SubagentRunPresentation,
    pub changed_files: Vec<String>,
    pub omitted_changed_files: usize,
    pub result_preview: String,
    pub result_truncated: bool,
    pub usage: crate::Usage,
}

impl PromptCommandSubagentCompletion {
    #[must_use]
    pub fn new(
        agent_id: impl Into<String>,
        agent: impl Into<String>,
        description: impl Into<String>,
        status: SubagentRunStatus,
        result_preview: impl Into<String>,
    ) -> Self {
        Self::from_run(
            SubagentRunPresentation::new(agent_id, agent, description, status),
            result_preview,
        )
    }

    /// `run` must already have a terminal status.
    #[must_use]
    pub fn from_run(run: SubagentRunPresentation, result_preview: impl Into<String>) -> Self {
        debug_assert!(run.status.is_terminal());
        Self {
            run,
            changed_files: Vec::new(),
            omitted_changed_files: 0,
            result_preview: result_preview.into(),
            result_truncated: false,
            usage: crate::Usage::default(),
        }
    }

    #[must_use]
    pub fn with_usage(mut self, usage: crate::Usage) -> Self {
        self.usage = usage;
        self
    }

    #[must_use]
    pub fn with_changed_files(
        mut self,
        changed_files: impl IntoIterator<Item = String>,
        omitted_changed_files: usize,
    ) -> Self {
        self.changed_files.extend(changed_files);
        self.omitted_changed_files = omitted_changed_files;
        self
    }

    #[must_use]
    pub const fn with_result_truncated(mut self, result_truncated: bool) -> Self {
        self.result_truncated = result_truncated;
        self
    }

    #[must_use]
    pub fn agent_id(&self) -> &str {
        &self.run.agent_id
    }

    #[must_use]
    pub fn agent(&self) -> &str {
        &self.run.agent
    }

    #[must_use]
    pub fn description(&self) -> &str {
        &self.run.description
    }

    #[must_use]
    pub const fn status(&self) -> SubagentRunStatus {
        self.run.status
    }

    #[must_use]
    pub fn changed_files(&self) -> &[String] {
        &self.changed_files
    }

    #[must_use]
    pub const fn omitted_changed_files(&self) -> usize {
        self.omitted_changed_files
    }

    #[must_use]
    pub fn result_preview(&self) -> &str {
        &self.result_preview
    }

    #[must_use]
    pub const fn result_truncated(&self) -> bool {
        self.result_truncated
    }
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if predicates receive field references"
)]
const fn is_zero_u32(value: &u32) -> bool {
    *value == 0
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if predicates receive field references"
)]
const fn is_zero_u64(value: &u64) -> bool {
    *value == 0
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if predicates receive field references"
)]
const fn is_false(value: &bool) -> bool {
    !*value
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TaskIntent {
    /// Perform an ordinary task in the selected session mode.
    #[default]
    Task,

    /// Coordinate an autonomous goal in Build execution.
    Goal { goal: crate::GoalContext },
    /// Request an explicit session mode.
    Mode { mode: SessionMode },
    /// Draft a plan in Plan Mode.
    PlanDraft,
    /// Implement the accepted saved plan artifact.
    PlanImplement {
        artifact: PlanArtifactIdentity,
        context: AcceptedPlanContext,
    },
}

/// Parsed from a `<proposed_plan>` block.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PlanProposal {
    pub name: String,
    pub tabs: Vec<PlanTab>,
    pub delivery_steps: Vec<PlanDeliveryStage>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PlanTab {
    pub title: String,
    pub body: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PlanDeliveryStage {
    pub title: String,
    pub body: String,
}

impl PlanProposal {
    #[must_use]
    pub fn normalized(mut self) -> Self {
        self.name = self.name.trim().to_string();
        for tab in &mut self.tabs {
            tab.title = normalize_plan_entry_title(&tab.title);
            tab.body = tab.body.trim().to_string();
        }
        for stage in &mut self.delivery_steps {
            stage.title = normalize_plan_entry_title(&stage.title);
            stage.body = stage.body.trim().to_string();
        }
        self
    }

    #[must_use]
    pub fn is_reviewable(&self) -> bool {
        has_alphanumeric_content(&self.name)
            && (!self.tabs.is_empty() || !self.delivery_steps.is_empty())
            && self.tabs.iter().all(|tab| {
                has_alphanumeric_content(&tab.title) && has_alphanumeric_content(&tab.body)
            })
            && self
                .delivery_steps
                .iter()
                .all(|stage| has_alphanumeric_content(&stage.title))
    }
}

fn normalize_plan_entry_title(title: &str) -> String {
    let mut title = title.trim();
    while let Some(stripped) = strip_plan_entry_prefix(title) {
        title = stripped;
    }
    title.trim().to_string()
}

fn strip_plan_entry_prefix(input: &str) -> Option<&str> {
    let input = input.trim_start();
    strip_marker_prefix(input)
        .or_else(|| strip_checkbox_prefix(input))
        .or_else(|| strip_parenthesized_label_prefix(input))
        .or_else(|| strip_ordered_label_prefix(input))
}

fn strip_marker_prefix(input: &str) -> Option<&str> {
    let marker = input.chars().next()?;
    if !matches!(marker, '-' | '*' | '+') {
        return None;
    }

    let rest = &input[marker.len_utf8()..];
    rest.chars()
        .next()
        .filter(char::is_ascii_whitespace)
        .map(|_| rest.trim_start())
}

fn strip_checkbox_prefix(input: &str) -> Option<&str> {
    let bytes = input.as_bytes();
    if bytes.len() < 3
        || bytes[0] != b'['
        || bytes[2] != b']'
        || !matches!(bytes[1], b' ' | b'x' | b'X')
    {
        return None;
    }
    Some(input[3..].trim_start())
}

fn strip_parenthesized_label_prefix(input: &str) -> Option<&str> {
    let rest = input.strip_prefix('(')?;
    let close = rest.find(')')?;
    let label = &rest[..close];
    if !is_entry_label(label) {
        return None;
    }

    let after_label = &rest[close + 1..];
    after_label
        .chars()
        .next()
        .filter(char::is_ascii_whitespace)
        .map(|_| after_label.trim_start())
}

fn strip_ordered_label_prefix(input: &str) -> Option<&str> {
    for (index, ch) in input.char_indices() {
        if ch == '.' || ch == ')' {
            let label = &input[..index];
            let after_label = &input[index + ch.len_utf8()..];
            return (is_entry_label(label)
                && after_label
                    .chars()
                    .next()
                    .is_some_and(|next| next.is_ascii_whitespace()))
            .then(|| after_label.trim_start());
        }
        if !ch.is_ascii_alphanumeric() {
            return None;
        }
    }
    None
}

fn is_entry_label(label: &str) -> bool {
    !label.is_empty()
        && (label.chars().all(|ch| ch.is_ascii_digit())
            || (label.len() == 1 && label.chars().all(|ch| ch.is_ascii_alphabetic())))
}

fn has_alphanumeric_content(value: &str) -> bool {
    value.chars().any(char::is_alphanumeric)
}
