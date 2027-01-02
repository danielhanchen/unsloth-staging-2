// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::{ContentBlock, Message, MessageContent, MimirError, Result};

use super::{SessionHeader, TREE_SESSION_VERSION};

/// Listing titles are bounded, never copies of an entire user turn.
pub(crate) fn session_title(message: &Message) -> Option<String> {
    const LIMIT: usize = 160;
    let (text, blocks): (Option<&str>, &[ContentBlock]) = match message.content()? {
        MessageContent::Text(text) => (Some(text), &[]),
        MessageContent::Blocks(blocks) => (None, blocks),
    };
    let visible = text
        .into_iter()
        .chain(blocks.iter().filter_map(|block| match block {
            ContentBlock::Text { text, .. } | ContentBlock::DisplayText { text } => {
                Some(text.as_str())
            }
            _ => None,
        }));
    let mut title = String::new();
    let mut length = 0;
    let mut space = false;
    for ch in visible.flat_map(str::chars) {
        if ch.is_whitespace() {
            space = !title.is_empty();
            continue;
        }
        if length + usize::from(space) >= LIMIT {
            title.push('…');
            break;
        }
        if space {
            title.push(' ');
            length += 1;
            space = false;
        }
        title.push(ch);
        length += 1;
    }
    (!title.is_empty()).then_some(title)
}

pub(crate) fn parse_header_line(line: &str, line_number: usize) -> Result<SessionHeader> {
    let header = serde_json::from_str::<SessionHeader>(line)
        .map_err(|source| header_parse_error(line, line_number, &source))?;
    validate_header(&header, line_number)?;
    Ok(header)
}

pub(crate) fn validate_header(header: &SessionHeader, line_number: usize) -> Result<()> {
    if header.entry_type != "session" {
        return Err(MimirError::Config(format!(
            "Session transcript line {line_number} has unsupported header type '{}'",
            header.entry_type
        )));
    }
    if header.version != TREE_SESSION_VERSION {
        return Err(MimirError::Config(format!(
            "Session transcript version {} is not supported; expected Mimir version {TREE_SESSION_VERSION}",
            header.version
        )));
    }
    if header.id.trim().is_empty() {
        return Err(MimirError::Config(
            "Session transcript header id is empty".to_string(),
        ));
    }
    if header.timestamp.trim().is_empty() {
        return Err(MimirError::Config(
            "Session transcript header timestamp is empty".to_string(),
        ));
    }

    if header.cwd.trim().is_empty() {
        return Err(MimirError::Config(
            "Session transcript header cwd is empty".to_string(),
        ));
    }
    if let Some(origin) = &header.origin
        && (origin.session_id.trim().is_empty() || origin.entry_id.trim().is_empty())
    {
        return Err(MimirError::Config(
            "Session transcript fork origin contains an empty sessionId or entryId".to_string(),
        ));
    }
    Ok(())
}

fn header_parse_error(line: &str, line_number: usize, source: &serde_json::Error) -> MimirError {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(line) else {
        return MimirError::Config(format!(
            "Session transcript line {line_number} is not valid JSON: {source}"
        ));
    };
    match value.get("type").and_then(serde_json::Value::as_str) {
        Some("session") => MimirError::Config(format!(
            "Session transcript line {line_number} has an invalid Mimir session header: {source}"
        )),
        Some(_) => MimirError::Config(format!(
            "Session transcript line {line_number} has an entry before the session header"
        )),
        None => MimirError::Config(format!(
            "Session transcript line {line_number} is missing a typed entry kind"
        )),
    }
}
