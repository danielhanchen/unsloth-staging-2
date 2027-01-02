// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use serde::{Deserialize, Serialize};

use crate::{SubagentBrief, SubagentRunStatus, Usage};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DelegationOperationKind {
    Launch,
    Continue,
    Replace,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct DelegationStep {
    pub index: usize,
    pub title: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct DelegationAttemptRef {
    pub worker_id: String,
    pub attempt: u32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SubagentStopSource {
    User,
    Parent,
    Conversation,
    Goal,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct DelegationAttemptRecord {
    pub assignment_id: String,
    pub attempt: u32,
    pub worker_id: String,
    pub agent: String,
    pub description: String,
    pub brief: SubagentBrief,
    pub operation: DelegationOperationKind,
    pub predecessor: Option<DelegationAttemptRef>,
    pub step: Option<DelegationStep>,
    pub reviews: Option<DelegationAttemptRef>,
    pub depends_on: Vec<DelegationAttemptRef>,
    pub status: SubagentRunStatus,
    pub result: Option<String>,
    pub changed_files: Vec<String>,
    pub usage: Usage,
    pub error: Option<String>,
    /// The first stop requested; the attempt may have ended otherwise before it took effect.
    #[serde(default)]
    pub stop_requested_by: Option<SubagentStopSource>,
}

impl DelegationAttemptRecord {
    #[must_use]
    pub fn interrupt_after_restart(mut self) -> Self {
        if !self.status.is_terminal() {
            self.status = SubagentRunStatus::Interrupted;
            self.error = Some("Mimir stopped while this subagent attempt was active".to_string());
        }
        self
    }
}
