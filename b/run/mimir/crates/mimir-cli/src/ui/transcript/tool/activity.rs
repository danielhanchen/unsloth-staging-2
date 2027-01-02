// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_tools::{FileReadEntry, RetrievalProfile, ToolDisplayKind, ToolOutputProfile};

use crate::state::ToolCall;

use super::metadata::file_read_path;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ToolActivity {
    Read { files: Vec<ReadTarget> },
    ReadSubject { title: String },
    ViewImage { path: String },
    Search { query: String, paths: Vec<String> },
    List { paths: Vec<String> },
    Edit,
    Run,
    Status,
    WebFetch { url: String },

    WebSearch { query: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ReadTarget {
    pub(super) path: String,
    pub(super) start_line: Option<u64>,
    pub(super) end_line: Option<u64>,
}

impl ReadTarget {
    pub(super) fn from_entry(entry: &FileReadEntry) -> Self {
        Self {
            path: entry.path.clone(),
            start_line: entry.start_line,
            end_line: entry.end_line,
        }
    }

    pub(super) fn path(path: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            start_line: None,
            end_line: None,
        }
    }
}

impl ToolActivity {
    pub(super) fn summaries(&self) -> Vec<String> {
        match self {
            Self::Read { files } => vec![format!("Read {}", read_targets_summary(files))],
            Self::ReadSubject { title } => vec![title.clone()],
            Self::ViewImage { path } => vec![format!("View {}", display_path(path))],

            Self::Search { query, paths } => vec![search_summary(query, paths)],
            Self::List { paths } => vec![list_summary(paths)],
            Self::WebFetch { url } => vec![format!("Fetch {url}")],

            Self::WebSearch { query } => vec![format!("Search web {query}")],
            Self::Edit | Self::Run | Self::Status => Vec::new(),
        }
    }

    pub(super) fn is_exploration(&self) -> bool {
        match self {
            Self::Read { files, .. } => !files.is_empty(),
            Self::ReadSubject { title } => !title.is_empty(),
            Self::ViewImage { path } => !path.is_empty(),
            Self::Search { query, .. } | Self::WebSearch { query } => !query.is_empty(),
            Self::List { paths } => !paths.is_empty(),
            Self::WebFetch { url } => !url.is_empty(),
            Self::Edit | Self::Run | Self::Status => false,
        }
    }
}

pub(super) fn activity_from_tool(tool: &ToolCall, kind: ToolDisplayKind) -> ToolActivity {
    match kind {
        ToolDisplayKind::FileRead => read_activity(tool),
        ToolDisplayKind::ImageView => tool
            .input
            .path
            .clone()
            .map_or(ToolActivity::Run, |path| ToolActivity::ViewImage { path }),
        ToolDisplayKind::FileContentSearch | ToolDisplayKind::FilePathSearch => {
            search_activity(tool).unwrap_or(ToolActivity::Run)
        }
        ToolDisplayKind::FileChange => ToolActivity::Edit,
        ToolDisplayKind::Status
        | ToolDisplayKind::Plan
        | ToolDisplayKind::Answer
        | ToolDisplayKind::UserRequest => ToolActivity::Status,
        ToolDisplayKind::Web => tool.input.query.clone().map_or_else(
            || {
                tool.input
                    .url
                    .clone()
                    .map_or(ToolActivity::Run, |url| ToolActivity::WebFetch { url })
            },
            |query| ToolActivity::WebSearch { query },
        ),
        ToolDisplayKind::Shell
        | ToolDisplayKind::Generic
        | ToolDisplayKind::Agent
        | ToolDisplayKind::Mcp => ToolActivity::Run,
    }
}

fn read_activity(tool: &ToolCall) -> ToolActivity {
    if let Some(ToolOutputProfile::FileRead(profile)) = tool.output_profile.as_ref()
        && !profile.files.is_empty()
    {
        return ToolActivity::Read {
            files: profile.files.iter().map(ReadTarget::from_entry).collect(),
        };
    }

    // Non-filesystem reads keep the owner's title, not a source file path.
    if tool.input.file_paths.is_empty() && tool.presentation.locations.is_empty() {
        return ToolActivity::ReadSubject {
            title: tool
                .presentation
                .title
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" "),
        };
    }
    let files = if tool.input.file_paths.is_empty() {
        file_read_path(tool)
            .map(ReadTarget::path)
            .into_iter()
            .collect::<Vec<_>>()
    } else {
        tool.input
            .file_paths
            .iter()
            .map(|path| ReadTarget::path(path.clone()))
            .collect::<Vec<_>>()
    };
    ToolActivity::Read { files }
}

fn search_activity(tool: &ToolCall) -> Option<ToolActivity> {
    let query = tool
        .input
        .pattern
        .as_deref()
        .or(tool.input.query.as_deref())
        .or_else(|| retrieval_subject_query(tool))
        .or_else(|| (!tool.input.summary.is_empty()).then_some(tool.input.summary.as_str()))?
        .to_string();

    let mut paths = Vec::new();
    if let Some(path) = tool.input.search_path.as_deref() {
        paths.push(path.to_string());
    }
    if let Some(glob) = tool.input.glob.as_deref() {
        paths.push(glob.to_string());
    }
    if paths.is_empty() {
        paths = retrieval_paths(tool);
    }

    Some(ToolActivity::Search { query, paths })
}

fn retrieval_subject_query(tool: &ToolCall) -> Option<&str> {
    let ToolOutputProfile::Retrieval(profile) = tool.output_profile.as_ref()? else {
        return None;
    };
    profile
        .subject
        .split(';')
        .find_map(|part| part.trim().strip_prefix("pattern=\""))
        .and_then(|part| part.strip_suffix('"'))
}

fn retrieval_paths(tool: &ToolCall) -> Vec<String> {
    let Some(ToolOutputProfile::Retrieval(profile)) = tool.output_profile.as_ref() else {
        return Vec::new();
    };
    profile_paths(profile)
}

fn profile_paths(profile: &RetrievalProfile) -> Vec<String> {
    let mut paths = Vec::new();
    for anchor in &profile.anchors {
        let Some(path) = anchor.read_path.as_deref().or(anchor.label.as_deref()) else {
            continue;
        };
        if !path.is_empty() && !paths.iter().any(|existing| existing == path) {
            paths.push(path.to_string());
        }
        if paths.len() >= 3 {
            break;
        }
    }
    paths
}

fn read_targets_summary(files: &[ReadTarget]) -> String {
    match files {
        [] => "files".to_string(),
        [file] => read_target_summary(file),
        files => files
            .iter()
            .map(read_target_summary)
            .collect::<Vec<_>>()
            .join(", "),
    }
}

fn read_target_summary(file: &ReadTarget) -> String {
    let path = display_path(&file.path);
    match (file.start_line, file.end_line) {
        (Some(start), Some(end)) if start != end => format!("{path}:{start}-{end}"),
        (Some(line), _) | (_, Some(line)) => format!("{path}:{line}"),
        (None, None) => path.to_string(),
    }
}

fn search_summary(query: &str, paths: &[String]) -> String {
    if paths.is_empty() || paths.len() == 1 && paths[0] == "." {
        return format!("Search {query}");
    }
    format!("Search {query} in {}", display_paths(paths))
}

fn list_summary(paths: &[String]) -> String {
    if paths.is_empty() || paths.len() == 1 && paths[0] == "." {
        return "List files".to_string();
    }
    format!("List {}", display_paths(paths))
}

pub(super) fn display_paths(paths: &[String]) -> String {
    paths
        .iter()
        .map(|path| display_path(path))
        .collect::<Vec<_>>()
        .join(", ")
}

pub(super) fn display_path(path: &str) -> &str {
    if !path.starts_with('/') {
        return path;
    }
    path.trim_end_matches('/')
        .rsplit('/')
        .next()
        .filter(|name| !name.is_empty())
        .unwrap_or(path)
}
