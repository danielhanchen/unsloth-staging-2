// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::HashMap,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::SystemTime,
};

use mimir_types::{
    ContentBlock, Message, MessageContent, MimirError, Result, ToolResultContent, ToolResultMessage,
};
use tokio_util::sync::CancellationToken;

use crate::session_tree::SessionEntry;

/// Covers the journal's ~20k-character tool excerpt.
const TOOL_RESULT_LIMIT: usize = 64 * 1024;
/// Longer arguments are file contents or patches, not search targets.
const TOOL_ARGUMENT_LIMIT: usize = 2 * 1024;
const EXCERPT_BEFORE: usize = 40;
const EXCERPT_AFTER: usize = 80;
const FOCUS_CANDIDATES: usize = 256;
/// More threads than this compete with the TUI.
const MAX_INDEX_THREADS: usize = 8;

#[must_use]
pub fn search_terms(query: &str) -> Vec<String> {
    query.split_whitespace().map(fold).collect()
}

/// Keeps each char's UTF-8 length, so byte offsets survive.
#[must_use]
pub fn fold(text: &str) -> String {
    let mut folded = String::with_capacity(text.len());
    for character in text.chars() {
        if character.is_ascii() {
            folded.push(character.to_ascii_lowercase());
            continue;
        }
        let mut lower = character.to_lowercase();
        match (lower.next(), lower.next()) {
            (Some(single), None) if single.len_utf8() == character.len_utf8() => {
                folded.push(single);
            }
            _ => folded.push(character),
        }
    }
    folded
}

#[must_use]
pub fn fields_match(fields: &[&str], terms: &[String]) -> bool {
    let fields = fields.iter().map(|field| fold(field)).collect::<Vec<_>>();
    terms
        .iter()
        .all(|term| fields.iter().any(|field| field.contains(term.as_str())))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSearchCandidate {
    pub id: String,
    pub path: PathBuf,
    pub fields: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSearchMatch {
    pub id: String,
    pub excerpt: String,
}

#[derive(Debug, Default)]
pub struct SessionSearch {
    cache: Mutex<HashMap<PathBuf, Indexed>>,
}

#[derive(Debug)]
struct Indexed {
    len: u64,
    modified: Option<SystemTime>,
    text: Arc<SearchableText>,
}

#[derive(Debug, Default)]
struct SearchableText {
    original: String,
    folded: String,
}

impl SessionSearch {
    /// Candidates whose fields already match are left to the caller.
    pub async fn search(
        self: &Arc<Self>,
        candidates: Vec<SessionSearchCandidate>,
        terms: Vec<String>,
        cancellation: &CancellationToken,
    ) -> Result<Vec<SessionSearchMatch>> {
        let search = Arc::clone(self);
        let cancellation = cancellation.clone();
        tokio::task::spawn_blocking(move || {
            let pending = candidates
                .into_iter()
                .filter_map(|candidate| {
                    let fields = candidate
                        .fields
                        .iter()
                        .map(|field| fold(field))
                        .collect::<Vec<_>>();
                    let missing = terms
                        .iter()
                        .filter(|term| !fields.iter().any(|field| field.contains(term.as_str())))
                        .cloned()
                        .collect::<Vec<_>>();
                    (!missing.is_empty()).then_some((candidate.id, candidate.path, missing))
                })
                .collect::<Vec<_>>();
            let paths = pending
                .iter()
                .map(|(_, path, _)| path.as_path())
                .collect::<Vec<_>>();
            let texts = search.texts(&paths, &cancellation)?;
            Ok(pending
                .into_iter()
                .zip(texts)
                .filter_map(|((id, _, missing), text)| {
                    let excerpt = text?.excerpt(&missing)?;
                    Some(SessionSearchMatch { id, excerpt })
                })
                .collect())
        })
        .await
        .map_err(|error| MimirError::Config(format!("Session search task failed: {error}")))?
    }

    fn texts(
        &self,
        paths: &[&Path],
        cancellation: &CancellationToken,
    ) -> Result<Vec<Option<Arc<SearchableText>>>> {
        let workers = std::thread::available_parallelism()
            .map_or(1, NonZeroUsize::get)
            .min(MAX_INDEX_THREADS)
            .min(paths.len())
            .max(1);
        let next = AtomicUsize::new(0);
        let mut texts = vec![None; paths.len()];
        std::thread::scope(|scope| {
            let workers = (0..workers)
                .map(|_| {
                    scope.spawn(|| {
                        let mut read = Vec::new();
                        while !cancellation.is_cancelled() {
                            let index = next.fetch_add(1, Ordering::Relaxed);
                            let Some(path) = paths.get(index) else {
                                break;
                            };
                            read.push((index, self.text(path)));
                        }
                        read
                    })
                })
                .collect::<Vec<_>>();
            for worker in workers {
                for (index, text) in worker.join().expect("session search worker panicked") {
                    texts[index] = text;
                }
            }
        });
        if cancellation.is_cancelled() {
            return Err(MimirError::Cancelled);
        }
        Ok(texts)
    }

    fn text(&self, path: &Path) -> Option<Arc<SearchableText>> {
        let metadata = std::fs::metadata(path).ok()?;
        let (len, modified) = (metadata.len(), metadata.modified().ok());
        let cached = self
            .cache
            .lock()
            .expect("session search cache poisoned")
            .get(path)
            .and_then(|indexed| {
                (indexed.len == len && indexed.modified == modified)
                    .then(|| Arc::clone(&indexed.text))
            });
        if cached.is_some() {
            return cached;
        }
        let text = Arc::new(SearchableText::read(path).ok()?);
        self.cache
            .lock()
            .expect("session search cache poisoned")
            .insert(
                path.to_path_buf(),
                Indexed {
                    len,
                    modified,
                    text: Arc::clone(&text),
                },
            );
        Some(text)
    }
}

impl SearchableText {
    fn read(path: &Path) -> std::io::Result<Self> {
        let journal = std::fs::read_to_string(path)?;
        let mut original = String::new();
        for line in journal.lines() {
            let Ok(entry) = serde_json::from_str::<SessionEntry>(line) else {
                continue;
            };
            if let Some(message) = entry.message() {
                push_message(&mut original, message);
            }
            // Plugin-invoked and nested tools are recorded only as tool entries.
            if let Some(start) = entry.tool_started() {
                push_arguments(&mut original, &start.input);
            }
            if let Some(result) = entry.tool_finished() {
                push_tool_result(&mut original, result);
            }
        }
        let folded = fold(&original);
        Ok(Self { original, folded })
    }

    fn excerpt(&self, terms: &[String]) -> Option<String> {
        if terms.is_empty() || !terms.iter().all(|term| self.folded.contains(term.as_str())) {
            return None;
        }
        let (start, end) = self.focus(terms);
        let from = floor_boundary(&self.original, start.saturating_sub(EXCERPT_BEFORE));
        let to = ceil_boundary(&self.original, end.saturating_add(EXCERPT_AFTER));
        let body = self.original[from..to]
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let lead = if from > 0 { "…" } else { "" };
        let tail = if to < self.original.len() { "…" } else { "" };
        Some(format!("{lead}{body}{tail}"))
    }

    fn focus(&self, terms: &[String]) -> (usize, usize) {
        let phrase = terms.join(" ");
        if terms.len() > 1
            && let Some(start) = self.folded.find(&phrase)
        {
            return (start, start + phrase.len());
        }
        let first = terms[0].as_str();
        let mut occurrences = self.folded.match_indices(first).map(|(start, _)| start);
        let fallback = occurrences.next().unwrap_or_default();
        let together = std::iter::once(fallback)
            .chain(occurrences)
            .take(FOCUS_CANDIDATES)
            .find(|&start| {
                let from = floor_boundary(&self.folded, start.saturating_sub(EXCERPT_BEFORE));
                let to = ceil_boundary(&self.folded, start + first.len() + EXCERPT_AFTER);
                terms[1..]
                    .iter()
                    .all(|term| self.folded[from..to].contains(term.as_str()))
            });
        let start = together.unwrap_or(fallback);
        (start, start + first.len())
    }
}

fn push_message(text: &mut String, message: &Message) {
    match message {
        Message::User(user) => push_content(text, &user.content),
        Message::Assistant(assistant) => push_content(text, &assistant.content),
        Message::ToolResult(result) => push_tool_result(text, result),
        Message::System(_) => {}
    }
}

fn push_tool_result(text: &mut String, result: &ToolResultMessage) {
    match &result.content {
        ToolResultContent::Text(output) => push_capped(text, output, TOOL_RESULT_LIMIT),
        ToolResultContent::Blocks(blocks) => {
            for block in blocks {
                if let ContentBlock::Text { text: output, .. } = block {
                    push_capped(text, output, TOOL_RESULT_LIMIT);
                }
            }
        }
    }
}

fn push_content(text: &mut String, content: &MessageContent) {
    match content {
        MessageContent::Text(value) => push(text, value),
        MessageContent::Blocks(blocks) => {
            for block in blocks {
                match block {
                    ContentBlock::Text { text: value, .. }
                    | ContentBlock::DisplayText { text: value } => push(text, value),
                    ContentBlock::ToolCall { arguments, .. } => push_arguments(text, arguments),
                    // Model context repeats the display text; reasoning is not what the user saw.
                    ContentBlock::ModelContext { .. }
                    | ContentBlock::Image { .. }
                    | ContentBlock::Thinking { .. }
                    | ContentBlock::RedactedThinking { .. } => {}
                }
            }
        }
    }
}

fn push_arguments(text: &mut String, arguments: &serde_json::Value) {
    match arguments {
        serde_json::Value::String(value) if value.len() <= TOOL_ARGUMENT_LIMIT => push(text, value),
        serde_json::Value::Array(values) => {
            for value in values {
                push_arguments(text, value);
            }
        }
        serde_json::Value::Object(fields) => {
            for value in fields.values() {
                push_arguments(text, value);
            }
        }
        _ => {}
    }
}

fn push_capped(text: &mut String, value: &str, limit: usize) {
    push(
        text,
        &value[..floor_boundary(value, limit.min(value.len()))],
    );
}

fn push(text: &mut String, value: &str) {
    if !value.trim().is_empty() {
        text.push_str(value);
        text.push('\n');
    }
}

fn floor_boundary(text: &str, mut index: usize) -> usize {
    while !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn ceil_boundary(text: &str, index: usize) -> usize {
    let mut index = index.min(text.len());
    while !text.is_char_boundary(index) {
        index += 1;
    }
    index
}
