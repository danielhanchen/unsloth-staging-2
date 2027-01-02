// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

pub use mimir_types::{
    ToolDisplayKind, ToolLocation, ToolPresentation, ToolPresentationOverride, ToolPreviewPolicy,
    ToolResultState, ToolRowGroup, ToolRowStyle,
};
use serde_json::Value;

#[must_use]
/// The input's `path` relative to `working_dir`; `None` outside it.
pub(crate) fn workspace_file(input: &Value, working_dir: &std::path::Path) -> Option<String> {
    let path = input.get("path")?.as_str()?;
    let resolved = crate::tool_primitives::fs::resolve_path(path, working_dir);
    let relative = resolved.strip_prefix(working_dir).ok()?;
    (!relative.as_os_str().is_empty()).then(|| relative.to_string_lossy().into_owned())
}

pub(crate) fn files(
    kind: ToolDisplayKind,
    title: &str,
    input: &Value,
    field: &str,
) -> ToolPresentation {
    let line = input
        .get("start_line")
        .and_then(Value::as_u64)
        .and_then(|line| u32::try_from(line).ok());
    let paths: Vec<&str> = match input.get(field) {
        Some(Value::Array(values)) => values.iter().filter_map(Value::as_str).collect(),
        Some(Value::String(path)) => vec![path],
        _ => Vec::new(),
    };
    let summary = match paths.as_slice() {
        [path] => Some((*path).to_string()),
        paths if !paths.is_empty() => Some(format!("{} files", paths.len())),
        _ => None,
    };
    let contextual_title = match paths.as_slice() {
        [path] => format!("{title}: {path}"),
        paths if !paths.is_empty() => format!("{title}: {} files", paths.len()),
        _ => title.to_string(),
    };
    let mut presentation = ToolPresentation::new(kind, contextual_title);
    presentation.summary = summary;
    presentation.locations = paths
        .into_iter()
        .map(|path| ToolLocation {
            path: path.to_string(),
            line,
        })
        .collect();
    presentation
}

#[must_use]
pub(crate) fn subject(
    kind: ToolDisplayKind,
    title: &str,
    input: &Value,
    field: &str,
) -> ToolPresentation {
    let mut presentation = ToolPresentation::new(kind, title);
    presentation.summary = input.get(field).and_then(Value::as_str).map(str::to_string);
    if let Some(subject) = presentation
        .summary
        .as_deref()
        .filter(|subject| !subject.trim().is_empty())
    {
        presentation.title = format!("{title}: {subject}");
    }
    presentation
}
