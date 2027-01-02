// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::time::Duration;

use mimir_tools::{ToolOutputProfile, ToolPresentation};
use mimir_types::{Message, StopReason, Usage};

#[derive(Debug, Clone, serde::Serialize)]
pub struct AgentOutput {
    pub message: Message,
    pub usage: Usage,
    pub stop_reason: StopReason,
    pub turns: u32,
    pub tool_calls: Vec<FinishedTool>,
    pub execution: crate::ExecutionSummary,

    pub goal_completion: Option<mimir_types::GoalCompletion>,
}

impl AgentOutput {
    #[must_use]
    pub fn text(&self) -> &str {
        self.message.get_text().unwrap_or("")
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct FinishedTool {
    pub name: String,
    pub id: String,
    pub invocation_id: String,
    pub display_content: Vec<mimir_types::DisplayContent>,
    pub input: serde_json::Value,
    pub result: String,
    /// Bounded result text for model history.
    pub model_result: String,
    pub is_error: bool,
    pub outcome: mimir_types::ToolOutcome,
    pub details: serde_json::Value,
    pub output_profile: ToolOutputProfile,
    pub presentation: ToolPresentation,
    pub duration: Duration,
}

impl FinishedTool {
    #[must_use]
    pub fn duration_ms(&self) -> u64 {
        u64::try_from(self.duration.as_millis()).unwrap_or(u64::MAX)
    }

    #[must_use]
    pub fn result_bytes(&self) -> usize {
        self.result.len()
    }
}
