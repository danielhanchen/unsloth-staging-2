// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::{MimirError, Result};

use super::schema::{SessionEntry, SessionHeader};
use super::summary::parse_header_line;
use super::transcript::SessionTranscript;
use super::validate::validate_canonical_transcript;

pub(crate) fn parse_tree(content: &str) -> Result<SessionTranscript> {
    let torn_tail = (!content.ends_with('\n'))
        .then(|| content.lines().next_back())
        .flatten();
    let mut header: Option<SessionHeader> = None;
    let mut entries = Vec::new();
    let mut non_empty_line_count = 0usize;

    for (line_number, line) in content
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
    {
        non_empty_line_count += 1;
        if non_empty_line_count == 1 {
            header = Some(parse_header_line(line, line_number.saturating_add(1))?);
        } else {
            if header.is_none() {
                return Err(MimirError::Config(format!(
                    "Session transcript line {} has an entry before the session header",
                    line_number.saturating_add(1)
                )));
            }
            match parse_entry_line(line, line_number.saturating_add(1)) {
                Ok(entry) => entries.push(entry),
                Err(error)
                    if torn_tail.is_some_and(|tail| std::ptr::eq(tail, line)) && is_torn(line) =>
                {
                    tracing::warn!(%error, "dropping a torn last session transcript line");
                }
                Err(error) => return Err(error),
            }
        }
    }

    if non_empty_line_count == 0 {
        return Err(MimirError::Config(
            "Session transcript is empty".to_string(),
        ));
    }

    header.as_ref().ok_or_else(|| {
        MimirError::Config("Session transcript entries require a session header".to_string())
    })?;

    let transcript = SessionTranscript {
        header,
        entries,
        path: None,
    };
    validate_canonical_transcript(&transcript)?;
    Ok(transcript)
}

/// Only meaningful for a last line without its newline: a crash mid-append cuts it short.
pub(crate) fn is_torn(line: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(line).is_err()
}

pub(crate) fn parse_entry_line(line: &str, line_number: usize) -> Result<SessionEntry> {
    match serde_json::from_str::<SessionEntry>(line) {
        Ok(entry) => Ok(entry),
        Err(source) => Err(entry_parse_error(line, line_number, &source)),
    }
}

fn entry_parse_error(line: &str, line_number: usize, source: &serde_json::Error) -> MimirError {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(line) else {
        return MimirError::Config(format!(
            "Session transcript line {line_number} is not valid JSON: {source}"
        ));
    };
    match value.get("type").and_then(serde_json::Value::as_str) {
        Some("session") => MimirError::Config(format!(
            "Session transcript line {line_number} has a duplicate session header"
        )),
        Some(entry_type) => MimirError::Config(format!(
            "Session transcript line {line_number} has unsupported or invalid entry type \
             '{entry_type}': {source}"
        )),
        None => MimirError::Config(format!(
            "Session transcript line {line_number} is missing a typed entry kind"
        )),
    }
}
