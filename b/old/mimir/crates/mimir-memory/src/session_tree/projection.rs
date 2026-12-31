// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::{Message, metrics};

use super::schema::{SessionCompaction, SessionEntry};

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ProjectedMessage {
    pub entry_id: String,
    pub message: Message,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub enum ProjectedSessionEntry {
    Message(ProjectedMessage),
    BranchSummary(ProjectedMessage),
    Compaction(ProjectedMessage),
}

impl ProjectedSessionEntry {
    #[must_use]
    pub fn entry_id(&self) -> &str {
        match self {
            Self::Message(message) | Self::BranchSummary(message) => &message.entry_id,
            Self::Compaction(compaction) => &compaction.entry_id,
        }
    }

    #[must_use]
    pub fn message(&self) -> Message {
        match self {
            Self::Message(message) | Self::BranchSummary(message) => message.message.clone(),
            Self::Compaction(compaction) => compaction.message.clone(),
        }
    }
}

/// The latest applied checkpoint, retained once per projection rather than per message.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ProjectedCompaction {
    pub entry_id: String,
    pub compaction: SessionCompaction,
}

pub(crate) fn latest_compaction(path: &[&SessionEntry]) -> Option<ProjectedCompaction> {
    let entry = path
        .iter()
        .rev()
        .find(|entry| entry.compaction().is_some())?;
    let persisted = entry.compaction()?;
    Some(ProjectedCompaction {
        entry_id: entry.id().to_string(),
        compaction: SessionCompaction {
            trigger: persisted.trigger,
            source_revision: persisted.source_revision.clone(),
            source_boundary: persisted.source_boundary.to_string(),
            usage: persisted.usage.clone(),
            messages: persisted.messages.to_vec(),
        },
    })
}

pub(crate) fn project_entries(path: &[&SessionEntry]) -> Vec<ProjectedSessionEntry> {
    let projected = project_path(path);
    metrics::JSONL_PROJECTIONS.increment();
    metrics::JSONL_PROJECTED_MESSAGES.add(projected.len());
    projected
}

fn project_path(path: &[&SessionEntry]) -> Vec<ProjectedSessionEntry> {
    let mut projected = Vec::new();
    let Some((compaction_index, compaction_entry)) = path
        .iter()
        .enumerate()
        .rev()
        .find(|(_, entry)| entry.compaction().is_some())
    else {
        for entry in path {
            push_projected_message(&mut projected, entry);
        }
        return projected;
    };

    let persisted = compaction_entry
        .compaction()
        .expect("latest compaction search only returns compaction entries");
    for message in persisted.messages {
        projected.push(ProjectedSessionEntry::Compaction(ProjectedMessage {
            entry_id: compaction_entry.id().to_string(),
            message: message.clone(),
        }));
    }
    for entry in &path[compaction_index + 1..] {
        push_projected_message(&mut projected, entry);
    }
    projected
}

pub(crate) fn branch_messages_after_common_ancestor(
    from_path: &[&SessionEntry],
    to_path: &[&SessionEntry],
) -> Vec<Message> {
    let common_len = from_path
        .iter()
        .zip(to_path.iter())
        .take_while(|(left, right)| left.id() == right.id())
        .count();
    from_path[common_len..]
        .iter()
        .flat_map(|entry| branch_messages(entry))
        .collect()
}

fn branch_messages(entry: &SessionEntry) -> Vec<Message> {
    if let Some(message) = entry.message() {
        return vec![message.clone()];
    }
    if let Some(summary) = entry.branch_summary() {
        return vec![Message::user(summary.summary.to_string())];
    }
    entry
        .compaction()
        .map_or_else(Vec::new, |compaction| compaction.messages.to_vec())
}

fn push_projected_message(projected: &mut Vec<ProjectedSessionEntry>, entry: &SessionEntry) {
    if let Some(start) = entry.tool_started() {
        for projected in projected.iter_mut().rev() {
            let ProjectedSessionEntry::Message(message) = projected else {
                continue;
            };
            let Some(mimir_types::MessageContent::Blocks(blocks)) = message.message.content_mut()
            else {
                continue;
            };
            for block in blocks {
                if let mimir_types::ContentBlock::ToolCall { id, invocation, .. } = block
                    && id == &start.tool_call_id
                    && invocation.is_none()
                {
                    *invocation = Some(start.invocation.clone());
                    return;
                }
            }
        }
        return;
    }
    if let Some(message) = entry.message() {
        projected.push(ProjectedSessionEntry::Message(ProjectedMessage {
            entry_id: entry.id().to_string(),
            message: message.clone(),
        }));
    } else if let Some(summary) = entry.branch_summary() {
        projected.push(ProjectedSessionEntry::BranchSummary(ProjectedMessage {
            entry_id: entry.id().to_string(),
            message: Message::user(summary.summary.to_string()),
        }));
    }
}
