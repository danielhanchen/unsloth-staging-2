// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::path::{Component, Path, PathBuf};

use mimir_agent::{RunReference, RunReferenceKind};
use mimir_plugin::session_control as api;
use nucleo::{
    Config, Matcher, Utf32Str,
    pattern::{CaseMatching, Normalization, Pattern},
};
use tokio_util::sync::CancellationToken;

const MAX_SCANNED: usize = 32_768;

pub(super) fn walker(root: &Path) -> ignore::WalkBuilder {
    let mut builder = ignore::WalkBuilder::new(root);
    builder.hidden(false).follow_links(false).require_git(true);
    builder
}

fn private_path(path: &Path) -> bool {
    path.components().any(|part| {
        let name = part.as_os_str().to_string_lossy().to_ascii_lowercase();
        name.starts_with('.')
            || matches!(
                name.as_str(),
                "node_modules" | "target" | "__pycache__" | "credentials.json" | "secrets.json"
            )
            || Path::new(&name)
                .extension()
                .is_some_and(|extension| extension == "pem" || extension == "key")
            || name.contains(['"', '#'])
            || name.chars().any(char::is_control)
    })
}

fn allowed(root: &Path, relative: &Path) -> bool {
    if private_path(relative) {
        return false;
    }
    let full = root.join(relative);
    let target = full.clone();
    walker(root)
        .max_depth(Some(relative.components().count()))
        .filter_entry(move |entry| target.starts_with(entry.path()))
        .build()
        .any(|entry| entry.is_ok_and(|entry| entry.path() == full))
}

fn identity(
    root: &Path,
    path: &str,
    kind: api::ReferenceKind,
) -> Result<(PathBuf, RunReferenceKind), String> {
    let relative = Path::new(path);
    if path.is_empty()
        || path.len() > 4096
        || relative.is_absolute()
        || relative
            .components()
            .any(|part| !matches!(part, Component::Normal(_)))
    {
        return Err("file reference must be a canonical project-relative path".into());
    }
    let canonical = root
        .join(relative)
        .canonicalize()
        .map_err(|_| "file reference is unavailable")?;
    let actual = canonical
        .strip_prefix(root)
        .map_err(|_| "file reference is outside the project")?;
    if actual.to_str() != Some(path) || !allowed(root, relative) {
        return Err("file reference is excluded by native project policy".into());
    }
    let native_kind = match kind {
        api::ReferenceKind::File if canonical.is_file() => RunReferenceKind::File,
        api::ReferenceKind::Directory if canonical.is_dir() => RunReferenceKind::Directory,
        _ => return Err("file reference kind does not match the project entry".into()),
    };
    Ok((canonical, native_kind))
}

pub(crate) fn selection(
    root: &Path,
    text: &str,
    value: &api::FileSelection,
) -> Result<(RunReference, std::ops::Range<usize>), String> {
    let root = root
        .canonicalize()
        .map_err(|_| "project directory is unavailable")?;
    let (path, kind) = identity(&root, &value.path, value.kind)?;
    let visible = crate::state::ReferenceToken::mention(Path::new(&value.path), kind);
    let start = usize::try_from(value.text_range.start)
        .map_err(|_| "file selection range is outside the input")?;
    let end = usize::try_from(value.text_range.end)
        .map_err(|_| "file selection range is outside the input")?;
    if start >= end || text.get(start..end) != Some(visible.as_str()) {
        return Err("file selection range does not match the native mention".into());
    }
    Ok((RunReference::new(visible, path, kind), start..end))
}

pub(crate) fn search(
    root: &Path,
    query: &str,
    max_results: u32,
    cancel: &CancellationToken,
) -> Result<api::FilePage, String> {
    if query.len() > 1024 || query.chars().any(char::is_control) || !(1..=40).contains(&max_results)
    {
        return Err("invalid project file search bounds".into());
    }
    let root = root
        .canonicalize()
        .map_err(|_| "project directory is unavailable")?;
    let mut matcher = Matcher::new(Config::DEFAULT.match_paths());
    let pattern = Pattern::parse(query, CaseMatching::Smart, Normalization::Smart);
    let mut buffer = Vec::new();
    let mut found = Vec::new();
    let mut truncated = false;
    let mut walk = walker(&root);
    let policy_root = root.clone();
    walk.filter_entry(move |entry| {
        entry
            .path()
            .strip_prefix(&policy_root)
            .is_ok_and(|relative| !private_path(relative))
    });
    for (index, entry) in walk.build().enumerate() {
        if cancel.is_cancelled() {
            return Err("project file search was cancelled".into());
        }
        if index >= MAX_SCANNED {
            truncated = true;
            break;
        }
        let Ok(entry) = entry else { continue };
        let Ok(relative) = entry.path().strip_prefix(&root) else {
            continue;
        };
        if relative.as_os_str().is_empty() || entry.path_is_symlink() {
            continue;
        }
        let Some(path) = relative.to_str() else {
            continue;
        };
        let directory = entry.file_type().is_some_and(|kind| kind.is_dir());
        if !entry
            .file_type()
            .is_some_and(|kind| kind.is_file() || kind.is_dir())
        {
            continue;
        }
        let Some(score) = pattern.score(Utf32Str::new(path, &mut buffer), &mut matcher) else {
            continue;
        };
        let kind = if directory {
            api::ReferenceKind::Directory
        } else {
            api::ReferenceKind::File
        };
        found.push((
            score,
            api::ProjectFile {
                path: path.into(),
                kind,
                mention: crate::state::ReferenceToken::mention(
                    relative,
                    if directory {
                        RunReferenceKind::Directory
                    } else {
                        RunReferenceKind::File
                    },
                ),
            },
        ));
        found.sort_by(|(a_score, a), (b_score, b)| {
            b_score.cmp(a_score).then_with(|| a.path.cmp(&b.path))
        });
        if found.len() > max_results as usize {
            found.pop();
            truncated = true;
        }
    }
    Ok(api::FilePage {
        files: found.into_iter().map(|(_, file)| file).collect(),
        truncated,
    })
}
