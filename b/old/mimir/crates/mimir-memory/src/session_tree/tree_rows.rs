// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::collections::{HashMap, HashSet};

use mimir_types::{ContentBlock, Message, Result, StopReason};

use super::{
    SessionCompactionTrigger, leaf::SessionLeafTarget, schema::SessionEntry,
    transcript::SessionTranscript,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionTreeRow {
    pub entry_id: String,
    pub parent_id: Option<String>,
    pub on_active_path: bool,
    pub content: SessionTreeRowContent,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionTreeRowContent {
    User {
        text: String,
    },
    Assistant {
        text: String,
        is_error: bool,
    },
    Tool {
        invocations: Vec<SessionTreeToolInvocation>,
        pending: bool,
    },
    System {
        text: String,
    },
    Compaction {
        trigger: SessionCompactionTrigger,
        message_count: usize,
    },
    BranchSummary {
        text: String,
    },
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionTreeToolInvocation {
    pub name: String,
    pub arguments: serde_json::Value,
}

impl SessionTreeRowContent {
    #[must_use]
    pub const fn kind(&self) -> SessionTreeRowKind {
        match self {
            Self::User { .. } => SessionTreeRowKind::User,
            Self::Assistant { .. } => SessionTreeRowKind::Assistant,
            Self::Tool { .. } => SessionTreeRowKind::Tool,
            Self::System { .. } => SessionTreeRowKind::System,
            Self::Compaction { .. } => SessionTreeRowKind::Compaction,
            Self::BranchSummary { .. } => SessionTreeRowKind::BranchSummary,
        }
    }

    #[must_use]
    pub fn display_text(&self) -> String {
        match self {
            Self::User { text }
            | Self::Assistant { text, .. }
            | Self::System { text }
            | Self::BranchSummary { text } => text.clone(),
            Self::Tool { invocations, .. } => invocations
                .iter()
                .map(|invocation| {
                    let arguments = invocation.arguments.to_string();
                    if arguments == "null" || arguments == "{}" {
                        invocation.name.clone()
                    } else {
                        format!("{} {arguments}", invocation.name)
                    }
                })
                .collect::<Vec<_>>()
                .join(" · "),
            Self::Compaction {
                trigger,
                message_count,
            } => format!("{trigger:?} compaction ({message_count} messages)"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionTreeRowKind {
    User,
    Assistant,
    Tool,
    System,
    Compaction,
    BranchSummary,
}

impl SessionTranscript {
    /// Rows keep the persisted source order.
    pub fn tree_rows(&self, target: &SessionLeafTarget) -> Result<Vec<SessionTreeRow>> {
        let active_path = self.active_path_entries(target)?;
        Ok(tree_rows_from_entries(&self.entries, &active_path))
    }
}

pub(crate) fn tree_rows_from_entries(
    entries: &[SessionEntry],
    active_path: &[&SessionEntry],
) -> Vec<SessionTreeRow> {
    let active_ids = active_path
        .iter()
        .map(|entry| entry.id())
        .collect::<HashSet<_>>();
    let active_semantic_id = active_path
        .iter()
        .rev()
        .find(|entry| entry.is_tree_selectable())
        .map(|entry| entry.id());
    let entries_by_id = entries
        .iter()
        .map(|entry| (entry.id(), entry))
        .collect::<HashMap<_, _>>();

    let mut content_by_id = HashMap::<&str, SessionTreeRowContent>::new();
    for entry in entries.iter().filter(|entry| entry.is_branch_entry()) {
        if let Some(content) = semantic_content(entry, active_semantic_id, &entries_by_id) {
            content_by_id.insert(entry.id(), content);
        }
    }

    let semantic_ids = content_by_id.keys().copied().collect::<HashSet<_>>();

    entries
        .iter()
        .filter_map(|entry| {
            let content = content_by_id.remove(entry.id())?;
            Some(SessionTreeRow {
                entry_id: entry.id().to_string(),
                parent_id: nearest_semantic_parent(entry, &entries_by_id, &semantic_ids),
                on_active_path: active_ids.contains(entry.id()),
                content,
            })
        })
        .collect()
}

fn semantic_content(
    entry: &SessionEntry,
    active_semantic_id: Option<&str>,
    entries_by_id: &HashMap<&str, &SessionEntry>,
) -> Option<SessionTreeRowContent> {
    if let Some(message) = entry.message() {
        return match message {
            Message::User(_) => Some(SessionTreeRowContent::User {
                text: normalized_text(&message.display_text()),
            }),
            Message::System(_) => {
                let text = normalized_text(&message.display_text());
                (!text.is_empty()).then_some(SessionTreeRowContent::System { text })
            }
            Message::Assistant(assistant) => {
                let text = normalized_text(&message.display_text());
                let is_error = assistant.stop_reason.as_ref().is_some_and(|reason| {
                    !matches!(reason, StopReason::EndTurn | StopReason::ToolUse)
                });
                if !text.is_empty() || is_error {
                    Some(SessionTreeRowContent::Assistant { text, is_error })
                } else if active_semantic_id == Some(entry.id()) {
                    pending_tool_content(message)
                } else {
                    None
                }
            }
            Message::ToolResult(result) => {
                let invocation = ancestor_invocation(entry, &result.tool_call_id, entries_by_id);
                Some(SessionTreeRowContent::Tool {
                    invocations: vec![SessionTreeToolInvocation {
                        name: normalized_tool_name(
                            invocation
                                .as_ref()
                                .map_or(result.tool_name.as_str(), |(_, name, _)| name.as_str()),
                        ),
                        arguments: invocation
                            .map_or(serde_json::Value::Null, |(_, _, arguments)| arguments),
                    }],
                    pending: false,
                })
            }
        };
    }
    if let Some(compaction) = entry.compaction() {
        return Some(SessionTreeRowContent::Compaction {
            trigger: compaction.trigger,
            message_count: compaction.messages.len(),
        });
    }
    entry
        .branch_summary()
        .map(|summary| SessionTreeRowContent::BranchSummary {
            text: normalized_text(summary.summary),
        })
}

fn pending_tool_content(message: &Message) -> Option<SessionTreeRowContent> {
    let invocations = message
        .get_tool_call_blocks()
        .iter()
        .filter_map(|block| {
            let ContentBlock::ToolCall {
                name, arguments, ..
            } = block
            else {
                return None;
            };
            Some(SessionTreeToolInvocation {
                name: normalized_tool_name(name),
                arguments: arguments.clone(),
            })
        })
        .collect::<Vec<_>>();
    (!invocations.is_empty()).then_some(SessionTreeRowContent::Tool {
        invocations,
        pending: true,
    })
}

fn ancestor_invocation(
    result_entry: &SessionEntry,
    call_id: &str,
    entries_by_id: &HashMap<&str, &SessionEntry>,
) -> Option<(String, String, serde_json::Value)> {
    let mut parent_id = result_entry.parent_id();
    let mut remaining = entries_by_id.len();
    while let Some(id) = parent_id {
        let entry = entries_by_id.get(id)?;
        if let Some(message) = entry.message() {
            for block in message.get_tool_call_blocks() {
                if let ContentBlock::ToolCall {
                    id,
                    name,
                    arguments,
                    ..
                } = block
                    && id == call_id
                {
                    return Some((id.clone(), name.clone(), arguments.clone()));
                }
            }
        }
        if remaining == 0 {
            return None;
        }
        remaining -= 1;
        parent_id = entry.parent_id();
    }
    None
}

fn nearest_semantic_parent(
    entry: &SessionEntry,
    entries_by_id: &HashMap<&str, &SessionEntry>,
    semantic_ids: &HashSet<&str>,
) -> Option<String> {
    let mut parent_id = entry.parent_id();
    let mut remaining = entries_by_id.len();
    while let Some(id) = parent_id {
        if semantic_ids.contains(id) {
            return Some(id.to_string());
        }
        let parent = entries_by_id.get(id)?;
        if remaining == 0 {
            return None;
        }
        remaining -= 1;
        parent_id = parent.parent_id();
    }
    None
}

fn normalized_tool_name(name: &str) -> String {
    let name = name.trim();
    if name.is_empty() {
        "tool".to_string()
    } else {
        name.to_string()
    }
}

fn normalized_text(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}
