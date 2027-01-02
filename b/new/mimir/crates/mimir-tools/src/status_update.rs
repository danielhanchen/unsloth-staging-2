// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolPresentation, ToolResult,
    ToolRuntimeState,
};
use async_trait::async_trait;
use mimir_types::Message;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Details key for the status snapshot retained at a structural checkpoint.
pub const STATUS_SNAPSHOT_DETAILS_KEY: &str = "status_snapshot";

const STATUS_BOUNDARY_DETAILS_KEY: &str = "status_boundary";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatusItem {
    pub step: String,
    pub active_form: String,
    pub status: StatusItemStatus,
    #[serde(default)]
    pub blocked_by: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StatusItemStatus {
    Pending,
    InProgress,
    Completed,
    Cancelled,

    Failed,
}

impl StatusItemStatus {
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Cancelled | Self::Failed)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatusSnapshot {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub analysis: Option<String>,
    pub items: Vec<StatusItem>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_step: Option<String>,
}

#[must_use]
pub fn get_status(state: &ToolRuntimeState) -> Option<StatusSnapshot> {
    state.get_status_update()
}

pub fn clear_status(state: &ToolRuntimeState) {
    state.clear_status_update();
}

/// Mark an existing user message as the start of work after a terminal snapshot.
pub fn mark_status_boundary(message: &mut Message) {
    let Message::User(user) = message else {
        return;
    };
    if !user.details.is_object() {
        user.details = serde_json::json!({});
    }
    user.details[STATUS_BOUNDARY_DETAILS_KEY] = Value::Bool(true);
}

/// Attach a host-seeded snapshot to the user message that starts the work.
pub fn attach_status_snapshot(message: &mut Message, snapshot: &StatusSnapshot) {
    let Message::User(user) = message else {
        return;
    };
    if !user.details.is_object() {
        user.details = serde_json::json!({});
    }
    user.details[STATUS_SNAPSHOT_DETAILS_KEY] = serde_json::json!(snapshot);
}

#[must_use]
pub fn latest_status_from_messages(messages: &[Message]) -> Option<StatusSnapshot> {
    let mut latest = None;

    for message in messages {
        if let Message::User(user) = message
            && let Some(snapshot) = user.details.get(STATUS_SNAPSHOT_DETAILS_KEY)
        {
            latest = serde_json::from_value::<Option<StatusSnapshot>>(snapshot.clone())
                .ok()
                .flatten();
        }
        if matches!(message, Message::User(user) if user.details[STATUS_BOUNDARY_DETAILS_KEY].as_bool() == Some(true))
        {
            latest = None;
            continue;
        }
        let Some(tool_result) = message.as_tool_result() else {
            continue;
        };
        if tool_result.tool_name != crate::tool_names::UPDATE_STATUS {
            continue;
        }

        if let Some(snapshot) = status_from_details(&tool_result.details) {
            latest = Some(snapshot);
        }
    }

    latest
}

/// Unlike [`latest_status_from_messages`], ignores host seeds and resets: only what the model can read.
#[must_use]
pub fn latest_reported_status(messages: &[Message]) -> Option<StatusSnapshot> {
    messages
        .iter()
        .rev()
        .filter_map(Message::as_tool_result)
        .find(|result| result.tool_name == crate::tool_names::UPDATE_STATUS && !result.is_error)
        .and_then(|result| status_from_details(&result.details))
}

pub struct StatusUpdateTool;

#[async_trait]
impl Tool for StatusUpdateTool {
    fn name(&self) -> &str {
        crate::tool_names::UPDATE_STATUS
    }

    fn presentation(&self, _input: &Value) -> ToolPresentation {
        ToolPresentation::new(crate::ToolDisplayKind::Status, "Update status")
            .with_running_title("Updating status")
            .quiet()
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::None
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "analysis": {
                    "type": "string",
                    "description": "Key findings, decisions or blockers, briefly."
                },
                "items": {
                    "type": "array",
                    "description": "The complete list, in stable order. Normally one item is in_progress.",
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "step": {
                                "type": "string",
                                "minLength": 1,
                                "description": "The step."
                            },
                            "active_form": {
                                "type": "string",
                                "minLength": 1,
                                "description": "Present-tense text shown while the step is active."
                            },
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "completed", "failed", "cancelled"],
                                "description": "Current state for this step. Use failed for unsuccessful terminal work and cancelled for intentionally abandoned work; use blocked_by for task dependencies."
                            },
                            "blocked_by": {
                                "type": "array",
                                "description": "Optional; omitted means no blockers. Unique 1-based status-item indexes that currently block this pending task; these are not subagent handles. Reference only unresolved nonterminal items and never this item itself.",
                                "items": { "type": "integer", "minimum": 1 },
                                "uniqueItems": true
                            }
                        },
                        "required": ["step", "active_form", "status"]
                    }
                },
                "next_step": {
                    "type": "string",
                    "description": "The next action in one short sentence, if useful."
                }
            },
            "required": ["items"]
        })
    }

    fn contract(&self) -> ToolContract {
        crate::compact_contract(
            self,
            "Publish the complete status snapshot of a multi-step task: its steps, in stable order, with one in progress. Update it when a step finishes or the plan changes, not after every tool call.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let snapshot = match validated_snapshot(input) {
            Ok(snapshot) => snapshot,
            Err(error) => {
                let current = ctx.tool_runtime.get_status_update();
                return ToolResult::error(error.clone())
                    .with_metadata(status_details(current.as_ref(), Some(&error)));
            }
        };

        ctx.tool_runtime.set_status_update(snapshot.clone());

        ToolResult::success(status_summary(&snapshot))
            .with_metadata(status_details(Some(&snapshot), None))
    }
}

/// Frontends must validate here too, so an invalid update is never presented as accepted.
pub fn validated_snapshot(input: Value) -> std::result::Result<StatusSnapshot, String> {
    let mut snapshot = serde_json::from_value::<StatusSnapshot>(input)
        .map_err(|error| format!("Invalid input: {error}"))?;
    normalize_status(&mut snapshot);
    validate_status(&snapshot)?;
    Ok(snapshot)
}

fn normalize_status(snapshot: &mut StatusSnapshot) {
    snapshot.analysis = snapshot
        .analysis
        .as_deref()
        .map(str::trim)
        .filter(|analysis| !analysis.is_empty())
        .map(ToOwned::to_owned);
    snapshot.next_step = snapshot
        .next_step
        .as_deref()
        .map(str::trim)
        .filter(|next_step| !next_step.is_empty())
        .map(ToOwned::to_owned);
    for item in &mut snapshot.items {
        item.step = item.step.trim().to_string();
        item.active_form = item.active_form.trim().to_string();
    }
}

fn validate_status(snapshot: &StatusSnapshot) -> std::result::Result<(), String> {
    for (index, item) in snapshot.items.iter().enumerate() {
        let item_number = index + 1;
        if item.step.is_empty() {
            return Err("update_status items require non-empty step".to_string());
        }
        if item.active_form.is_empty() {
            return Err("update_status items require non-empty active_form".to_string());
        }

        let mut seen = std::collections::HashSet::new();
        for &blocker in &item.blocked_by {
            if !(1..=snapshot.items.len()).contains(&blocker) {
                return Err(format!(
                    "update_status item {item_number} blocked_by index {blocker} is outside 1..={}",
                    snapshot.items.len()
                ));
            }
            if blocker == item_number {
                return Err(format!(
                    "update_status item {item_number} cannot be blocked by itself"
                ));
            }
            if !seen.insert(blocker) {
                return Err(format!(
                    "update_status item {item_number} has duplicate blocked_by index {blocker}"
                ));
            }
        }
        if !item.blocked_by.is_empty() && item.status != StatusItemStatus::Pending {
            return Err(format!(
                "update_status item {item_number} may use blocked_by only while pending"
            ));
        }
        for &blocker in &item.blocked_by {
            if snapshot.items[blocker - 1].status.is_terminal() {
                return Err(format!(
                    "update_status item {item_number} blocker {blocker} is already terminal"
                ));
            }
        }
    }

    let mut remaining_blockers = snapshot
        .items
        .iter()
        .map(|item| item.blocked_by.len())
        .collect::<Vec<_>>();
    let mut dependents = vec![Vec::new(); snapshot.items.len()];
    for (item_index, item) in snapshot.items.iter().enumerate() {
        for &blocker in &item.blocked_by {
            dependents[blocker - 1].push(item_index);
        }
    }
    let mut ready = remaining_blockers
        .iter()
        .enumerate()
        .filter_map(|(index, &count)| (count == 0).then_some(index))
        .collect::<Vec<_>>();
    let mut visited = 0usize;
    while let Some(index) = ready.pop() {
        visited += 1;
        for &dependent in &dependents[index] {
            remaining_blockers[dependent] -= 1;
            if remaining_blockers[dependent] == 0 {
                ready.push(dependent);
            }
        }
    }
    if visited != snapshot.items.len() {
        return Err("update_status blocked_by contains a dependency cycle".to_string());
    }

    Ok(())
}

fn status_summary(snapshot: &StatusSnapshot) -> String {
    let summary = snapshot
        .items
        .iter()
        .enumerate()
        .map(|(index, item)| {
            let marker = match item.status {
                StatusItemStatus::Completed => "[x]",
                StatusItemStatus::InProgress => "[>]",
                StatusItemStatus::Pending => "[ ]",
                StatusItemStatus::Cancelled => "[-]",
                StatusItemStatus::Failed => "[!]",
            };
            let label = if item.status == StatusItemStatus::InProgress {
                &item.active_form
            } else {
                &item.step
            };
            let blockers = if item.blocked_by.is_empty() {
                String::new()
            } else {
                format!(
                    " (blocked by {})",
                    item.blocked_by
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            };
            format!("{}. {marker} {label}{blockers}", index + 1)
        })
        .collect::<Vec<_>>();
    let mut text = format!(
        "Status updated ({} items):\n{}",
        snapshot.items.len(),
        summary.join("\n")
    );
    if let Some(next_step) = &snapshot.next_step {
        text.push_str("\nNext step: ");
        text.push_str(next_step);
    }
    text
}

fn status_details(snapshot: Option<&StatusSnapshot>, error: Option<&str>) -> Value {
    let empty = StatusSnapshot::default();
    let snapshot = snapshot.unwrap_or(&empty);
    let completed = snapshot
        .items
        .iter()
        .filter(|item| item.status == StatusItemStatus::Completed)
        .count();
    let cancelled = snapshot
        .items
        .iter()
        .filter(|item| item.status == StatusItemStatus::Cancelled)
        .count();
    let failed = snapshot
        .items
        .iter()
        .filter(|item| item.status == StatusItemStatus::Failed)
        .count();

    let mut details = serde_json::json!({
        "tool": crate::tool_names::UPDATE_STATUS,
        "analysis": snapshot.analysis.clone(),
        "items": snapshot.items.clone(),
        "next_step": snapshot.next_step.clone(),
        "completed": completed,
        "cancelled": cancelled,

        "failed": failed,
        "total": snapshot.items.len(),
    });
    if let Some(error) = error {
        details["error"] = Value::String(error.to_string());
    }
    details
}

fn status_from_details(details: &Value) -> Option<StatusSnapshot> {
    Some(StatusSnapshot {
        analysis: details
            .get("analysis")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        items: serde_json::from_value(details.get("items")?.clone()).ok()?,
        next_step: details
            .get("next_step")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
    })
}
