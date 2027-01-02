// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    fs,
    path::{Path, PathBuf},
};

use mimir_agent::RunReferenceKind;

use super::{FileReferenceMatch, FileReferenceSnapshot, is_hidden_directory_path, path_kind};

pub(super) fn directory_snapshot(root: &Path, query: &str) -> Option<FileReferenceSnapshot> {
    if !is_directory_query(query) {
        return None;
    }
    let directory = query.trim_end_matches('/');
    let directory_path = root.join(directory);
    let Ok(canonical_directory) = fs::canonicalize(&directory_path) else {
        return Some(empty_directory_snapshot(query));
    };
    if !canonical_directory.starts_with(root) || !canonical_directory.is_dir() {
        return Some(empty_directory_snapshot(query));
    }

    let mut matches = fs::read_dir(&canonical_directory)
        .ok()?
        .filter_map(std::result::Result::ok)
        .filter_map(|entry| {
            let entry_path = entry.path();
            if is_hidden_directory_path(&entry_path, root) {
                return None;
            }
            let file_name = entry.file_name().to_string_lossy().into_owned();
            let path = if directory.is_empty() {
                PathBuf::from(file_name)
            } else {
                Path::new(directory).join(file_name)
            };
            Some(FileReferenceMatch {
                score: 0,
                kind: path_kind(&entry_path),
                root: root.to_path_buf(),
                indices: Vec::new(),
                path,
            })
        })
        .collect::<Vec<_>>();

    matches.sort_by(|left, right| {
        matches!(right.kind, RunReferenceKind::Directory)
            .cmp(&matches!(left.kind, RunReferenceKind::Directory))
            .then_with(|| left.path.cmp(&right.path))
    });
    let count = matches.len();

    Some(FileReferenceSnapshot {
        query: query.to_string(),
        matches,
        total_match_count: count,
        scanned_file_count: count,
        walk_complete: true,
        directory: true,
    })
}

/// Other queries containing `/` fuzzy-match recursively.
pub(super) fn is_directory_query(query: &str) -> bool {
    query.is_empty() || query.ends_with('/')
}

fn empty_directory_snapshot(query: &str) -> FileReferenceSnapshot {
    FileReferenceSnapshot {
        query: query.to_string(),
        matches: Vec::new(),
        total_match_count: 0,
        scanned_file_count: 0,
        walk_complete: true,
        directory: true,
    }
}
