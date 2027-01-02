// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{borrow::Cow, collections::VecDeque};

const MAX_BYTES: usize = 64 * 1024;
const HEAD_BYTES: usize = MAX_BYTES / 2;
const TAIL_BYTES: usize = MAX_BYTES - HEAD_BYTES;

/// The most of one output that the expanded view shows.
pub(crate) const SHOWN_MAX_CHARS: usize = 200_000;
pub(crate) const SHOWN_MAX_LINES: usize = 2_000;
/// The status line above the output, which the view takes off.
const HEADER_LINES: usize = 2;
const HEADER_CHARS: usize = 1_000;

/// The part of a saved output that can be shown, or all of it with terminal sequences: those go before it is measured.
pub(super) fn shown_part(text: String) -> String {
    let mut chars = 0_usize;
    let mut lines = 0_usize;
    for (index, character) in text.char_indices() {
        match character {
            '\n' => lines += 1,
            '\r' => {}
            '\t' => chars += 1,
            _ if character.is_control() => return text,
            _ => chars += 1,
        }
        // One more than fits, so that the view still says it is clipped.
        if lines > SHOWN_MAX_LINES + HEADER_LINES || chars > SHOWN_MAX_CHARS + HEADER_CHARS {
            let end = index + character.len_utf8();
            return if text[end..].contains(['\u{1b}', '\u{9b}']) {
                text
            } else {
                text[..end].to_string()
            };
        }
    }
    text
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) enum OutputState {
    #[default]
    Empty,
    Live(LiveOutput),
    Complete(String),
}

impl OutputState {
    pub(super) fn live() -> Self {
        Self::Live(LiveOutput::default())
    }

    pub(super) fn complete(output: impl Into<String>) -> Self {
        Self::Complete(output.into())
    }

    pub(super) fn text(&self) -> Option<Cow<'_, str>> {
        match self {
            Self::Empty => None,
            Self::Live(output) => Some(output.text()),
            Self::Complete(output) => Some(Cow::Borrowed(output)),
        }
    }

    pub(super) fn is_clipped(&self) -> bool {
        matches!(self, Self::Live(output) if output.omitted_bytes > 0)
    }

    pub(super) fn replace_live(&mut self, output: &str) -> bool {
        let mut next = LiveOutput::default();
        next.push_str(output);
        if matches!(self, Self::Live(current) if current == &next) {
            return false;
        }
        *self = Self::Live(next);
        true
    }

    pub(super) fn append_live(&mut self, delta: &[u8]) -> bool {
        if delta.is_empty() {
            return false;
        }
        match self {
            Self::Empty => {
                let mut output = LiveOutput::default();
                output.push_bytes(delta);
                *self = Self::Live(output);
            }
            Self::Live(output) => output.push_bytes(delta),
            Self::Complete(_) => return false,
        }
        true
    }

    pub(super) fn finish(&mut self, output: impl Into<String>) {
        *self = Self::Complete(output.into());
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct LiveOutput {
    head: String,
    tail: VecDeque<u8>,
    omitted_bytes: usize,
    pending_utf8: Vec<u8>,
}

impl LiveOutput {
    fn push_bytes(&mut self, chunk: &[u8]) {
        if chunk.is_empty() {
            return;
        }
        if self.pending_utf8.is_empty() {
            self.push_decoded(chunk);
            return;
        }

        let mut joined = std::mem::take(&mut self.pending_utf8);
        joined.extend_from_slice(chunk);
        self.push_decoded(&joined);
    }

    fn push_decoded(&mut self, mut bytes: &[u8]) {
        while !bytes.is_empty() {
            match std::str::from_utf8(bytes) {
                Ok(text) => {
                    self.push_str(text);
                    return;
                }
                Err(error) => {
                    let valid_up_to = error.valid_up_to();
                    if valid_up_to > 0 {
                        let valid = std::str::from_utf8(&bytes[..valid_up_to])
                            .expect("UTF-8 error valid prefix is valid");
                        self.push_str(valid);
                        bytes = &bytes[valid_up_to..];
                    }
                    let Some(invalid_len) = error.error_len() else {
                        self.pending_utf8.extend_from_slice(bytes);
                        return;
                    };
                    self.push_str("�");
                    bytes = &bytes[invalid_len..];
                }
            }
        }
    }

    fn push_str(&mut self, chunk: &str) {
        if chunk.is_empty() {
            return;
        }

        let head_end = if self.tail.is_empty() {
            let remaining_head = HEAD_BYTES.saturating_sub(self.head.len());
            floor_char_boundary(chunk, remaining_head.min(chunk.len()))
        } else {
            0
        };
        self.head.push_str(&chunk[..head_end]);
        self.push_tail(&chunk[head_end..]);
    }

    fn push_tail(&mut self, chunk: &str) {
        if chunk.is_empty() {
            return;
        }
        if chunk.len() >= TAIL_BYTES {
            let tail_start = ceil_char_boundary(chunk, chunk.len().saturating_sub(TAIL_BYTES));
            self.omitted_bytes = self
                .omitted_bytes
                .saturating_add(self.tail.len())
                .saturating_add(tail_start);
            self.tail.clear();
            self.tail.extend(chunk[tail_start..].bytes());
            return;
        }

        self.tail.extend(chunk.bytes());
        let mut remove = self.tail.len().saturating_sub(TAIL_BYTES);
        while remove < self.tail.len()
            && self
                .tail
                .get(remove)
                .is_some_and(|byte| is_utf8_continuation(*byte))
        {
            remove = remove.saturating_add(1);
        }
        if remove > 0 {
            self.tail.drain(..remove);
            self.omitted_bytes = self.omitted_bytes.saturating_add(remove);
        }
    }

    fn text(&self) -> Cow<'_, str> {
        if self.tail.is_empty() {
            return Cow::Borrowed(&self.head);
        }

        let marker = (self.omitted_bytes > 0)
            .then(|| format!("\n... {} bytes omitted ...\n", self.omitted_bytes));
        let mut bytes = Vec::with_capacity(
            self.retained_bytes()
                .saturating_add(marker.as_ref().map_or(0, String::len)),
        );
        bytes.extend_from_slice(self.head.as_bytes());
        if let Some(marker) = marker {
            bytes.extend_from_slice(marker.as_bytes());
        }
        bytes.extend(self.tail.iter().copied());
        Cow::Owned(String::from_utf8(bytes).expect("live output retains valid UTF-8 boundaries"))
    }

    fn retained_bytes(&self) -> usize {
        self.head.len().saturating_add(self.tail.len())
    }
}

fn floor_char_boundary(text: &str, mut index: usize) -> usize {
    while !text.is_char_boundary(index) {
        index = index.saturating_sub(1);
    }
    index
}

fn ceil_char_boundary(text: &str, mut index: usize) -> usize {
    while !text.is_char_boundary(index) {
        index = index.saturating_add(1);
    }
    index
}

const fn is_utf8_continuation(byte: u8) -> bool {
    byte & 0b1100_0000 == 0b1000_0000
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_what_can_be_shown_of_a_saved_output_stays_in_memory() {
        let lines = "Process completed, exit code 0\n".to_string() + &"a fox\n".repeat(30_000);
        let kept = shown_part(lines.clone());
        assert!(lines.starts_with(&kept));
        // The status line, all that is shown, and one more.
        assert!(kept.lines().count() > SHOWN_MAX_LINES + 1);
        assert!(kept.len() < lines.len() / 10);

        let long_line = "é".repeat(SHOWN_MAX_CHARS * 3);
        let kept = shown_part(long_line);
        assert!((SHOWN_MAX_CHARS + 1..SHOWN_MAX_CHARS * 2).contains(&kept.chars().count()));

        for whole in ["short\n".to_string(), lines + "\u{1b}[0m"] {
            assert_eq!(shown_part(whole.clone()), whole);
        }
    }
}
