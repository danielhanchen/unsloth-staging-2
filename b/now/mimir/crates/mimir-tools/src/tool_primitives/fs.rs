// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::path::{Component, Path, PathBuf};

#[must_use]
pub fn resolve_path(path: impl AsRef<Path>, working_dir: impl AsRef<Path>) -> PathBuf {
    let path = path.as_ref();
    let mut resolved = if path.is_absolute() {
        PathBuf::new()
    } else {
        working_dir.as_ref().to_path_buf()
    };

    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                resolved.pop();
            }
            Component::RootDir | Component::Prefix(_) => resolved.push(component.as_os_str()),
            Component::Normal(part) => resolved.push(part),
        }
    }
    resolved
}

/// Where `path` really is once links are followed, relative to `root`. None if that is outside.
#[must_use]
pub fn real_path_inside(path: &Path, root: &Path) -> Option<PathBuf> {
    let root = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let mut existing = path;
    let mut missing = Vec::new();
    while std::fs::symlink_metadata(existing).is_err() {
        let (Some(parent), Some(name)) = (existing.parent(), existing.file_name()) else {
            return path.strip_prefix(&root).ok().map(Path::to_path_buf);
        };
        missing.push(name);
        existing = parent;
    }
    // A dangling link fails here, so no write can follow it.
    let mut resolved = std::fs::canonicalize(existing).ok()?;
    resolved.extend(missing.iter().rev());
    resolved.strip_prefix(&root).ok().map(Path::to_path_buf)
}

/// Follows links first, so a symlink or junction under `root` cannot lead a file tool outside it.
#[must_use]
pub fn is_contained(path: &Path, root: &Path) -> bool {
    real_path_inside(path, root).is_some()
}
