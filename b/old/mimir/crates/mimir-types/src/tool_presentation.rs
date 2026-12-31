// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! These values are public display data, never model input.

use serde::{Deserialize, Serialize};

use crate::SubagentRunPresentation;

/// Host identity of the invocation; the provider's call ID remains on the enclosing tool-call block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolInvocation {
    pub id: String,
    pub start: ToolPresentation,
}

/// Durable admission record, written after interception and before execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolInvocationStart {
    pub tool_call_id: String,
    pub tool_name: String,
    pub input: serde_json::Value,
    pub invocation: ToolInvocation,
}

impl ToolInvocationStart {
    #[must_use]
    pub fn message(&self) -> crate::Message {
        crate::Message::assistant_blocks(vec![crate::ContentBlock::ToolCall {
            raw_arguments: None,
            id: self.tool_call_id.clone(),
            name: self.tool_name.clone(),
            arguments: self.input.clone(),
            invocation: Some(self.invocation.clone()),
            provider_data: serde_json::Value::Null,
            provider_metadata: crate::ProviderMetadata::default(),
        }])
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolPresentation {
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub running_title: Option<String>,
    pub display_kind: ToolDisplayKind,
    pub summary: Option<String>,
    pub locations: Vec<ToolLocation>,
    pub result_state: ToolResultState,
    pub preview: ToolPreviewPolicy,
    pub subagent: Option<SubagentRunPresentation>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub semantic_content: Option<ToolSemanticContent>,
    /// A quiet call shows only with transcript details expanded, unless it fails.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub quiet: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<ToolRowGroup>,
}

impl ToolPresentation {
    #[must_use]
    pub fn new(display_kind: ToolDisplayKind, title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            running_title: None,
            display_kind,
            summary: None,
            locations: Vec::new(),
            result_state: ToolResultState::Normal,
            preview: ToolPreviewPolicy::Full,
            subagent: None,

            semantic_content: None,
            quiet: false,
            group: None,
        }
    }

    #[must_use]
    pub fn with_running_title(mut self, title: impl Into<String>) -> Self {
        self.running_title = Some(title.into());
        self
    }

    #[must_use]
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = title.into();
        self
    }

    #[must_use]
    pub fn with_summary(mut self, summary: impl Into<String>) -> Self {
        self.summary = Some(summary.into());
        self
    }

    #[must_use]
    pub fn with_locations(mut self, locations: Vec<ToolLocation>) -> Self {
        self.locations = locations;
        self
    }

    #[must_use]
    pub fn with_subagent(mut self, subagent: SubagentRunPresentation) -> Self {
        self.subagent = Some(subagent);
        self
    }

    #[must_use]
    pub const fn with_semantic_content(mut self, semantic: ToolSemanticContent) -> Self {
        self.semantic_content = Some(semantic);
        self
    }
    #[must_use]
    pub const fn with_preview(mut self, preview: ToolPreviewPolicy) -> Self {
        self.preview = preview;
        self
    }

    #[must_use]
    pub const fn quiet(mut self) -> Self {
        self.quiet = true;
        self
    }
}

/// Adjacent calls from one model turn that share `key` render as one row: "<label> · <item>, <item>".
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolRowGroup {
    pub key: String,
    pub label: String,
    pub item: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolRowStyle {
    pub title: Option<String>,
    pub quiet: bool,
    pub group: Option<ToolRowGroup>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subagent: Option<Box<SubagentRunPresentation>>,
}

impl ToolRowStyle {
    pub fn apply(&self, presentation: &mut ToolPresentation) {
        presentation.running_title.clone_from(&self.title);
        presentation.quiet = self.quiet;
        presentation.group.clone_from(&self.group);
        if let Some(run) = &self.subagent {
            presentation.subagent = Some(run.as_ref().clone());
        }
    }
}

/// Only absent fields inherit start semantics; `Generic` and `Full` are real overrides.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolPresentationOverride {
    pub title: Option<String>,
    pub display_kind: Option<ToolDisplayKind>,
    pub summary: Option<String>,
    pub locations: Option<Vec<ToolLocation>>,
    pub result_state: Option<ToolResultState>,
    pub preview: Option<ToolPreviewPolicy>,
    pub subagent: Option<SubagentRunPresentation>,
}

impl ToolPresentationOverride {
    #[must_use]
    pub fn resolve(&self, mut start: ToolPresentation) -> ToolPresentation {
        if let Some(value) = &self.title {
            start.title.clone_from(value);
        }
        if let Some(value) = self.display_kind {
            start.display_kind = value;
        }
        if let Some(value) = &self.summary {
            start.summary = Some(value.clone());
        }
        if let Some(value) = &self.locations {
            start.locations.clone_from(value);
        }
        if let Some(value) = self.result_state {
            start.result_state = value;
        }
        if let Some(value) = self.preview {
            start.preview = value;
        }
        if let Some(value) = &self.subagent {
            start.subagent = Some(value.clone());
        }
        start
    }

    #[must_use]
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    #[must_use]
    pub fn with_summary(mut self, summary: impl Into<String>) -> Self {
        self.summary = Some(summary.into());
        self
    }

    #[must_use]
    pub fn with_subagent(mut self, subagent: SubagentRunPresentation) -> Self {
        self.subagent = Some(subagent);
        self
    }
}

impl From<ToolPresentation> for ToolPresentationOverride {
    fn from(value: ToolPresentation) -> Self {
        Self {
            title: Some(value.title),
            display_kind: Some(value.display_kind),
            summary: value.summary,
            locations: Some(value.locations),
            result_state: Some(value.result_state),
            preview: Some(value.preview),
            subagent: value.subagent,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolSemanticContent {
    AnswerMarkdown,
    ReportMarkdown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolLocation {
    pub path: String,
    /// One-based.
    pub line: Option<u32>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolDisplayKind {
    #[default]
    Generic,
    Shell,
    FileRead,
    ImageView,
    FileChange,
    FileContentSearch,
    FilePathSearch,
    Status,
    Plan,
    Answer,
    UserRequest,
    Web,
    Agent,
    Mcp,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolResultState {
    #[default]
    Normal,
    Empty,
    NoMatches,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolPreviewPolicy {
    #[default]
    Full,
    Compact,
}
