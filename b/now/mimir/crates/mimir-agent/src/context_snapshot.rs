// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Selects from the already projected (compacted) active branch; never changes the main agent's history.

use std::{collections::HashSet, io, ops::Range};

use mimir_types::{ContentBlock, Message, MessageContent};

pub const MAX_CONTEXT_MESSAGES: u32 = 4096;
pub const MAX_CONTEXT_BYTES: u32 = 4 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextSelection {
    pub max_messages: u32,
    /// Sum of individually JSON-encoded message sizes, not tokens or WIT bytes.
    pub max_bytes: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SelectedContext {
    pub messages: Vec<Message>,
    pub omitted_messages: u64,
    pub incomplete_messages: u64,
    pub bytes: u64,
}

/// Tool calls and their results are indivisible; selection stops at the first group that does not fit.
pub fn select_context_messages(
    messages: &[Message],
    selection: ContextSelection,
) -> Result<SelectedContext, String> {
    if selection.max_messages > MAX_CONTEXT_MESSAGES || selection.max_bytes > MAX_CONTEXT_BYTES {
        return Err(format!(
            "context selection exceeds host limits ({MAX_CONTEXT_MESSAGES} messages, {MAX_CONTEXT_BYTES} bytes)"
        ));
    }
    let (groups, incomplete_messages) = complete_groups(messages);
    let mut selected = Vec::new();
    let mut count = 0_usize;
    let mut bytes = 0_usize;
    for group in groups.into_iter().rev() {
        if group.len() > selection.max_messages as usize - count {
            break;
        }
        let remaining = selection.max_bytes as usize - bytes;
        let mut group_bytes = 0;
        let mut fits = true;
        for message in &messages[group.clone()] {
            let Some(size) = encoded_size(message, remaining - group_bytes)? else {
                fits = false;
                break;
            };
            group_bytes += size;
        }
        if !fits {
            break;
        }
        count += group.len();
        bytes += group_bytes;
        selected.push(group);
    }
    let omitted_messages = messages.len() - incomplete_messages - count;
    Ok(SelectedContext {
        messages: selected
            .into_iter()
            .rev()
            .flat_map(|group| messages[group].iter().cloned())
            .collect(),
        omitted_messages: omitted_messages as u64,
        incomplete_messages: incomplete_messages as u64,
        bytes: bytes as u64,
    })
}

fn complete_groups(messages: &[Message]) -> (Vec<Range<usize>>, usize) {
    let mut groups = Vec::new();
    let mut incomplete = 0;
    let mut cursor = 0;
    while cursor < messages.len() {
        let start = cursor;
        cursor += 1;
        if matches!(messages[start], Message::ToolResult(_)) {
            incomplete += 1;
            continue;
        }
        let mut pending = HashSet::new();
        let mut valid = true;
        if let Message::Assistant(assistant) = &messages[start]
            && let MessageContent::Blocks(blocks) = &assistant.content
        {
            for block in blocks {
                if let ContentBlock::ToolCall { id, .. } = block {
                    valid &= pending.insert(id.as_str());
                }
            }
        }
        if pending.is_empty() {
            groups.push(start..cursor);
            continue;
        }
        while let Some(Message::ToolResult(result)) = messages.get(cursor) {
            cursor += 1;
            valid &= pending.remove(result.tool_call_id.as_str());
        }
        if valid && pending.is_empty() {
            groups.push(start..cursor);
        } else {
            incomplete += cursor - start;
        }
    }
    (groups, incomplete)
}

/// Stops at the budget, so a large image or tool result never allocates an unbounded copy.
fn encoded_size(message: &Message, limit: usize) -> Result<Option<usize>, String> {
    struct Counter {
        bytes: usize,
        limit: usize,
        exceeded: bool,
    }
    impl io::Write for Counter {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            if buffer.len() > self.limit - self.bytes {
                self.exceeded = true;
                return Err(io::Error::other("context byte budget exceeded"));
            }
            self.bytes += buffer.len();
            Ok(buffer.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut counter = Counter {
        bytes: 0,
        limit,
        exceeded: false,
    };
    match serde_json::to_writer(&mut counter, message) {
        Ok(()) => Ok(Some(counter.bytes)),
        Err(_) if counter.exceeded => Ok(None),
        Err(error) => Err(format!("cannot encode context message: {error}")),
    }
}
