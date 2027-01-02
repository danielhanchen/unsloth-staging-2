// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::path::PathBuf;

use mimir_agent::{LineRange, RunReference, RunReferenceKind};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferenceToken {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) raw_query: String,
    pub(crate) search_query: String,
    quoted: bool,
}

impl ReferenceToken {
    pub(crate) fn mention(path: &std::path::Path, kind: RunReferenceKind) -> String {
        reference_text_for_path(&visible_path_for_reference(path, kind), false, "")
    }

    pub(crate) fn new(start: usize, end: usize, raw_query: String) -> Self {
        Self::with_quote_style(start, end, raw_query, false)
    }

    fn quoted(start: usize, end: usize, raw_query: String) -> Self {
        Self::with_quote_style(start, end, raw_query, true)
    }

    fn with_quote_style(start: usize, end: usize, raw_query: String, quoted: bool) -> Self {
        let (search_query, _) = raw_query_path_and_range(&raw_query);
        let search_query = search_query.to_string();
        Self {
            start,
            end,
            raw_query,
            search_query,
            quoted,
        }
    }

    pub(crate) fn line_range_suffix(&self) -> &str {
        self.raw_query
            .split_once('#')
            .map_or("", |(_, suffix)| suffix)
    }

    pub(super) const fn is_quoted(&self) -> bool {
        self.quoted
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PromptReference {
    pub(super) visible_path: String,
    pub(super) path: PathBuf,
    pub(super) kind: RunReferenceKind,
    pub(super) line_range: Option<LineRange>,
}

impl PromptReference {
    /// Inputs without a parseable token get a canonical mention so their reference is not lost.
    pub(super) fn from_run_reference(reference: &RunReference) -> (String, Self) {
        let (visible_text, visible_path) =
            if let Some((path, _)) = parse_visible_reference(reference.visible_text()) {
                (reference.visible_text().to_string(), path)
            } else {
                let path = visible_path_for_reference(reference.path(), reference.kind());
                let suffix = reference.line_range().map_or_else(String::new, |range| {
                    format!("{}-{}", range.start(), range.end())
                });
                (reference_text_for_path(&path, false, &suffix), path)
            };
        (
            visible_text,
            Self {
                visible_path,
                path: reference.path().to_path_buf(),
                kind: reference.kind(),
                line_range: reference.line_range(),
            },
        )
    }

    pub(super) fn to_run_reference(
        &self,
        text: &str,
        range: std::ops::Range<usize>,
    ) -> Option<RunReference> {
        let visible_text = text.get(range)?.to_string();
        let mut reference = RunReference::new(visible_text, self.path.clone(), self.kind);
        if let Some(line_range) = self.line_range {
            reference = reference.with_line_range(line_range);
        }
        Some(reference)
    }

    pub(super) fn sync_from_text(&mut self, text: &str, range: std::ops::Range<usize>) -> bool {
        let Some(visible_text) = text.get(range) else {
            return false;
        };
        let Some((visible_path, line_range)) = parse_visible_reference(visible_text) else {
            return false;
        };
        if visible_path != self.visible_path {
            return false;
        }
        self.line_range = line_range;
        true
    }
}

pub(super) fn active_reference_token(text: &str, cursor: usize) -> Option<ReferenceToken> {
    if cursor > text.len() || !text.is_char_boundary(cursor) {
        return None;
    }
    let mut active = None;
    for (index, character) in text.char_indices() {
        if index > cursor {
            break;
        }
        if character == '@'
            && is_reference_token_start(text, index)
            && let Some(token) = reference_token_at(text, index, cursor)
            && token.start < cursor
            && cursor <= token.end
        {
            active = Some(token);
        }
    }
    active
}

fn is_reference_token_start(text: &str, index: usize) -> bool {
    index == 0
        || text[..index]
            .chars()
            .next_back()
            .is_some_and(char::is_whitespace)
}

fn reference_token_at(text: &str, start: usize, cursor: usize) -> Option<ReferenceToken> {
    let after_at = start + '@'.len_utf8();
    if text[after_at..].starts_with('"') {
        return quoted_reference_token_at(text, start, cursor);
    }

    let token_end = text[after_at..]
        .char_indices()
        .find_map(|(index, character)| character.is_whitespace().then_some(after_at + index))
        .unwrap_or(text.len());
    if cursor > token_end {
        return None;
    }
    Some(ReferenceToken::new(
        start,
        token_end,
        text[after_at..token_end].to_string(),
    ))
}

fn quoted_reference_token_at(text: &str, start: usize, cursor: usize) -> Option<ReferenceToken> {
    let path_start = start + "@\"".len();
    let closing_quote = text[path_start..]
        .char_indices()
        .find_map(|(index, character)| (character == '"').then_some(path_start + index));
    let Some(closing_quote) = closing_quote else {
        if cursor < path_start {
            return None;
        }
        return Some(ReferenceToken::quoted(
            start,
            cursor,
            text[path_start..cursor].to_string(),
        ));
    };

    let suffix_end = reference_suffix_end(text, closing_quote + '"'.len_utf8());
    if cursor > suffix_end {
        return None;
    }

    let mut raw_query = text[path_start..closing_quote].to_string();
    raw_query.push_str(&text[closing_quote + '"'.len_utf8()..suffix_end]);
    Some(ReferenceToken::quoted(start, suffix_end, raw_query))
}

fn reference_suffix_end(text: &str, offset: usize) -> usize {
    if !text[offset..].starts_with('#') {
        return offset;
    }
    text[offset..]
        .char_indices()
        .skip(1)
        .find_map(|(index, character)| character.is_whitespace().then_some(offset + index))
        .unwrap_or(text.len())
}

fn parse_visible_reference(token: &str) -> Option<(String, Option<LineRange>)> {
    let raw = token.strip_prefix('@')?;
    if let Some(quoted) = raw.strip_prefix('"') {
        let quote = quoted.find('"')?;
        let path = quoted[..quote].to_string();
        let suffix = &quoted[quote + '"'.len_utf8()..];
        if suffix.is_empty() {
            return Some((path, None));
        }
        let suffix = suffix.strip_prefix('#')?;
        return Some((path, suffix.parse().ok()));
    }

    let (path, line_range) = raw_query_path_and_range(raw);
    Some((path.to_string(), line_range))
}

fn raw_query_path_and_range(raw_query: &str) -> (&str, Option<LineRange>) {
    let Some((path, suffix)) = raw_query.split_once('#') else {
        return (raw_query, None);
    };
    (path, suffix.parse().ok())
}

pub(super) fn visible_path_for_reference(path: &std::path::Path, kind: RunReferenceKind) -> String {
    let mut visible_path = path.to_string_lossy().into_owned();
    if matches!(kind, RunReferenceKind::Directory) && !visible_path.ends_with('/') {
        visible_path.push('/');
    }
    visible_path
}

pub(super) fn reference_text_for_path(visible_path: &str, quoted: bool, suffix: &str) -> String {
    let suffix = if suffix.is_empty() {
        String::new()
    } else {
        format!("#{suffix}")
    };
    if (quoted || visible_path.chars().any(char::is_whitespace)) && !visible_path.contains('"') {
        format!("@\"{visible_path}\"{suffix}")
    } else {
        format!("@{visible_path}{suffix}")
    }
}
