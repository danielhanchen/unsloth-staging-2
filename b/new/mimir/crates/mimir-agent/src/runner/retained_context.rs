// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Runtime context lives in canonical history; rebuild it from the request projection, never a separate cache.

use std::{collections::BTreeMap, fmt::Write as _};

use mimir_types::{ContentBlock, Message, MessageContent, MimirError, Result, SystemMessage};

use crate::contract::ContractBlock;

// Only host/system messages can carry the envelope; user text is not parsed.
const OPEN_RESET: &str = "<runtime_context reset=\"true\">";
const OPEN_DELTA: &str = "<runtime_context reset=\"false\">";
const CLOSE: &str = "</runtime_context>";
const SECTION_CLOSE: &str = "</section>";

#[derive(Debug)]
struct Update {
    reset: bool,
    sections: BTreeMap<String, Option<String>>,
}

impl Update {
    fn render(&self) -> String {
        let mut text = String::from(if self.reset { OPEN_RESET } else { OPEN_DELTA });
        for (name, content) in &self.sections {
            let name = escape_name(name);
            match content {
                Some(content) => {
                    let _ = write!(
                        text,
                        "\n<section name=\"{name}\">\n{}\n{SECTION_CLOSE}",
                        escape_body(content)
                    );
                }
                None => {
                    let _ = write!(text, "\n<section name=\"{name}\" removed=\"true\"/>");
                }
            }
        }
        text.push('\n');
        text.push_str(CLOSE);
        text
    }

    fn parse(text: &str) -> Option<Self> {
        let (reset, envelope) = if let Some(body) = text.strip_prefix(OPEN_RESET) {
            (true, body)
        } else {
            (false, text.strip_prefix(OPEN_DELTA)?)
        };
        let mut remaining = envelope.strip_suffix(CLOSE)?;
        let mut sections = BTreeMap::new();
        while let Some(tail) = remaining.strip_prefix("\n<section name=\"") {
            let (name, tail) = tail.split_once('"')?;
            let name = unescape_name(name)?;
            if let Some(tail) = tail.strip_prefix(" removed=\"true\"/>") {
                sections.insert(name, None);
                remaining = tail;
            } else {
                let tail = tail.strip_prefix(">\n")?;
                let end = tail.find(&format!("\n{SECTION_CLOSE}"))?;
                sections.insert(name, Some(unescape_body(&tail[..end])));
                remaining = &tail[end + 1 + SECTION_CLOSE.len()..];
            }
        }
        (remaining == "\n").then_some(Self { reset, sections })
    }

    fn message(&self) -> Message {
        Message::System(SystemMessage {
            content: MessageContent::Blocks(vec![ContentBlock::ModelContext {
                text: self.render(),
            }]),
        })
    }
}

// Each escape adds one backslash, so it is reversible.
fn escape_body(content: &str) -> String {
    rewrite_close_tags(content, true)
}

fn unescape_body(content: &str) -> String {
    rewrite_close_tags(content, false)
}

fn rewrite_close_tags(content: &str, escaping: bool) -> String {
    let mut out = String::with_capacity(content.len());
    let mut rest = content;
    while let Some(index) = rest.find('<') {
        out.push_str(&rest[..=index]);
        rest = &rest[index + 1..];
        let slashes = rest.bytes().take_while(|byte| *byte == b'\\').count();
        let after = &rest[slashes..];
        if after.starts_with("/section") && (escaping || slashes > 0) {
            let slashes = if escaping { slashes + 1 } else { slashes - 1 };
            out.push_str(&"\\".repeat(slashes));
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

fn escape_name(name: &str) -> String {
    name.replace('&', "&amp;").replace('"', "&quot;")
}

fn unescape_name(name: &str) -> Option<String> {
    (!name.contains('\n')).then(|| name.replace("&quot;", "\"").replace("&amp;", "&"))
}

fn update(message: &Message) -> Option<Update> {
    let Message::System(message) = message else {
        return None;
    };
    let MessageContent::Blocks(blocks) = &message.content else {
        return None;
    };
    let [ContentBlock::ModelContext { text }] = blocks.as_slice() else {
        return None;
    };
    Update::parse(text)
}

fn baseline(history: &[Message]) -> Option<BTreeMap<String, String>> {
    let mut baseline = None;
    for message in history {
        let Some(update) = update(message) else {
            continue;
        };
        if update.reset {
            baseline = Some(BTreeMap::new());
        }
        // A suffix of updates without its baseline needs a full reset.
        if let Some(baseline) = &mut baseline {
            for (name, content) in update.sections {
                match content {
                    Some(content) => {
                        baseline.insert(name, content);
                    }
                    None => {
                        baseline.remove(&name);
                    }
                }
            }
        }
    }
    baseline
}

pub(super) fn pending_update(history: &[Message], sections: Vec<ContractBlock>) -> Option<Message> {
    let baseline = baseline(history);
    let reset = baseline.is_none();
    let baseline = baseline.unwrap_or_default();
    let current: BTreeMap<_, _> = sections
        .into_iter()
        .map(|section| (section.name, section.content))
        .collect();
    // A cut answer is a prefix to go on from; a bare thought is not, so unchanged guidance is repeated after it.
    let after_thought = history.last().is_some_and(|last| {
        matches!(last, Message::Assistant(_)) && last.model_text().trim().is_empty()
    });
    let mut changed = BTreeMap::new();
    for (name, content) in &current {
        if baseline.get(name) != Some(content)
            || (after_thought && name == crate::contract::REQUEST_LOCAL_GUIDANCE)
        {
            changed.insert(name.clone(), Some(content.clone()));
        }
    }
    for name in baseline.keys() {
        if !current.contains_key(name) {
            changed.insert(name.clone(), None);
        }
    }
    (reset || !changed.is_empty()).then(|| {
        Update {
            reset,
            sections: changed,
        }
        .message()
    })
}

/// Persist the effective value, never the pre-interception candidate.
pub(super) fn effective_update(
    previous: &[Message],
    pending: bool,
    effective: &[Message],
) -> Result<Option<Message>> {
    let history_len = previous.len().saturating_sub(usize::from(pending));
    let retained_positions = |messages: &[Message]| {
        messages
            .iter()
            .enumerate()
            .filter(|(_, message)| update(message).is_some())
            .map(|(index, message)| (index, message.clone()))
            .collect::<Vec<_>>()
    };
    let new_update = if pending {
        // A replacement stays at the append boundary and leaves no unpersisted text in the request.
        if effective.len() == history_len {
            None
        } else if effective.len() == previous.len()
            && effective
                .last()
                .is_some_and(|message| update(message).is_some())
        {
            effective.last().cloned()
        } else {
            return Err(MimirError::Provider(
                "Interception moved or invalidated the pending runtime context update".into(),
            ));
        }
    } else {
        None
    };
    let effective_history_len = effective.len() - usize::from(new_update.is_some());
    if retained_positions(&previous[..history_len])
        != retained_positions(&effective[..effective_history_len])
    {
        return Err(MimirError::Provider(
            "Interception rewrote or reordered retained runtime context history".into(),
        ));
    }
    Ok(new_update)
}

#[cfg(test)]
pub(super) fn text(request: &mimir_provider::CompletionRequest) -> String {
    baseline(&request.messages)
        .unwrap_or_default()
        .into_values()
        .collect::<Vec<_>>()
        .join("\n\n")
}
