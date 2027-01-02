// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use similar::{ChangeTag as SimilarTag, TextDiff};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChangeTag {
    Added,
    Removed,
    Unchanged,
}

#[derive(Debug, Clone)]
pub struct DiffLine {
    pub tag: ChangeTag,
    pub line_number_old: Option<usize>,
    pub line_number_new: Option<usize>,
    pub content: String,
}

impl DiffLine {
    #[must_use]
    pub fn old_line_u64(&self) -> Option<u64> {
        self.line_number_old
            .map(|line| u64::try_from(line).unwrap_or(u64::MAX))
    }

    #[must_use]
    pub fn new_line_u64(&self) -> Option<u64> {
        self.line_number_new
            .map(|line| u64::try_from(line).unwrap_or(u64::MAX))
    }
}

#[must_use]
pub fn hunked_line_diff(old: &str, new: &str, context_lines: usize) -> Vec<Vec<DiffLine>> {
    let diff = TextDiff::from_lines(old, new);
    diff.grouped_ops(context_lines)
        .iter()
        .map(|group| {
            group
                .iter()
                .flat_map(|op| diff.iter_changes(op))
                .map(diff_line_from_change)
                .collect()
        })
        .collect()
}

fn diff_line_from_change(change: similar::Change<&str>) -> DiffLine {
    let tag = match change.tag() {
        SimilarTag::Equal => ChangeTag::Unchanged,
        SimilarTag::Insert => ChangeTag::Added,
        SimilarTag::Delete => ChangeTag::Removed,
    };

    DiffLine {
        tag,
        line_number_old: change.old_index().map(|line| line.saturating_add(1)),
        line_number_new: change.new_index().map(|line| line.saturating_add(1)),
        content: change.to_string_lossy().to_string(),
    }
}
