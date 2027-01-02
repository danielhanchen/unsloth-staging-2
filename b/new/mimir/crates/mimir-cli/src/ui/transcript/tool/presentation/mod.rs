// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::state::{ToolCall, ToolStatus};
use mimir_tools::ToolDisplayKind;
use ratatui::text::Span;

use super::ToolOutputMode;

mod policy;

use super::activity::{ToolActivity, activity_from_tool};
use super::metadata::{
    FileReadView, file_change_profile, file_read_path, file_read_summary, file_read_view, tool_path,
};
use super::shell_activity::shell_activity;
use policy::detail_policy;

const READ_LEAD_MAX_FILES: usize = 5;

pub(super) struct ToolHeading {
    pub(super) title: String,
    pub(super) summary: Option<ToolHeadingSummary>,
}

impl ToolHeading {
    pub(super) fn plain(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            summary: None,
        }
    }

    fn with_colon_summary(mut self, summary: Option<String>) -> Self {
        self.summary = summary.map(ToolHeadingSummary::Colon);
        self
    }
}

pub(super) enum ToolHeadingSummary {
    /// `title: summary`
    Colon(String),
    /// `title · note`
    Dot(String),
}

pub(super) fn row_group_heading(label: &str, items: &[&str], width: u16) -> ToolHeading {
    let label = single_line(label);
    let items = items
        .iter()
        .map(|item| single_line(item))
        .collect::<Vec<_>>();
    let available = usize::from(width)
        .saturating_sub(Span::raw(super::render::TOOL_HEADER_PREFIX).width())
        .saturating_sub(Span::raw(&label).width())
        .saturating_sub(Span::raw(" · ").width());
    let listed = (1..=items.len())
        .rev()
        .map(|shown| {
            let hidden = items.len() - shown;
            let listed = items[..shown].join(", ");
            if hidden == 0 {
                listed
            } else {
                format!("{listed}, {hidden} more")
            }
        })
        .find(|listed| Span::raw(listed).width() <= available)
        .unwrap_or_else(|| format!("{}, {} more", items[0], items.len() - 1));
    ToolHeading {
        title: label,
        summary: Some(ToolHeadingSummary::Dot(listed)),
    }
}

pub(super) struct ToolTranscriptView {
    pub(super) heading: ToolHeading,
    pub(super) detail_policy: ToolDetailPolicy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ToolDetailPolicy {
    Hidden,
    DefaultOutput,
    SearchResults,
    WebSearchSummary,
}

pub(super) fn tool_transcript_view(
    tool: &ToolCall,
    kind: ToolDisplayKind,
    output_mode: ToolOutputMode,
) -> ToolTranscriptView {
    let detail_policy = detail_policy(tool, kind, output_mode);

    let title = match tool.status {
        ToolStatus::Running => single_line(
            tool.presentation
                .running_title
                .as_deref()
                .unwrap_or(&tool.presentation.title),
        ),
        _ => single_line(&tool.presentation.title),
    };
    let heading = if tool.status == ToolStatus::Interrupted {
        ToolHeading {
            title,
            summary: Some(ToolHeadingSummary::Dot("interrupted".into())),
        }
    } else {
        let summary = non_empty_summary(tool)
            .map(|summary| single_line(&summary))
            .filter(|summary| !title.contains(summary));
        ToolHeading::plain(title).with_colon_summary(summary)
    };

    ToolTranscriptView {
        heading,
        detail_policy,
    }
}

fn single_line(value: &str) -> String {
    value.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub(super) fn tool_activities(tool: &ToolCall, kind: ToolDisplayKind) -> Vec<ToolActivity> {
    if let Some(activity) = shell_activity(tool, kind) {
        return activity.activities().to_vec();
    }
    vec![activity_from_tool(tool, kind)]
}

pub(super) fn exploration_title(status: ToolStatus) -> &'static str {
    if status == ToolStatus::Running {
        "Exploring"
    } else {
        "Explored"
    }
}

pub(super) fn standalone_lead(tool: &ToolCall, kind: ToolDisplayKind) -> StandaloneLead {
    match kind {
        ToolDisplayKind::FileRead => read_lead(tool)
            .filter(|lead| !tool.presentation.title.contains(lead.as_str()))
            .map_or(StandaloneLead::None, StandaloneLead::Text),
        ToolDisplayKind::FileChange if file_change_profile(tool).is_some() => {
            StandaloneLead::FileChangeProfile
        }
        ToolDisplayKind::FileChange => {
            file_change_lead(tool).map_or(StandaloneLead::None, StandaloneLead::Text)
        }
        ToolDisplayKind::UserRequest => tool
            .input
            .question
            .clone()
            .map_or(StandaloneLead::None, StandaloneLead::Text),
        ToolDisplayKind::ImageView
        | ToolDisplayKind::Generic
        | ToolDisplayKind::Mcp
        | ToolDisplayKind::Agent
        | ToolDisplayKind::Shell
        | ToolDisplayKind::FileContentSearch
        | ToolDisplayKind::FilePathSearch
        | ToolDisplayKind::Status
        | ToolDisplayKind::Plan
        | ToolDisplayKind::Answer
        | ToolDisplayKind::Web => StandaloneLead::None,
    }
}

pub(super) enum StandaloneLead {
    None,
    Text(String),
    FileChangeProfile,
}

pub(super) fn non_empty_summary(tool: &ToolCall) -> Option<String> {
    tool.presentation
        .summary
        .as_ref()
        .filter(|summary| !summary.trim().is_empty())
        .cloned()
}

fn read_lead(tool: &ToolCall) -> Option<String> {
    if let Some(view) = file_read_view(tool)
        && let Some(lead) = read_profile_lead(view)
    {
        return Some(lead);
    }

    file_read_path(tool).map(ToOwned::to_owned)
}

fn read_profile_lead(view: FileReadView<'_>) -> Option<String> {
    let mut lines = view
        .files
        .iter()
        .take(READ_LEAD_MAX_FILES)
        .map(file_read_summary)
        .collect::<Vec<_>>();
    if lines.is_empty() {
        return None;
    }
    let hidden = view.files.len().saturating_sub(READ_LEAD_MAX_FILES);
    if hidden > 0 {
        lines.push(format!("+{hidden} files"));
    }
    Some(lines.join("\n"))
}

fn file_change_lead(tool: &ToolCall) -> Option<String> {
    if tool.input.patch.is_some() {
        return match tool.input.patch_paths.len() {
            0 => non_empty_summary(tool),
            1 => tool.input.patch_paths.first().cloned(),
            len => Some(format!("{len} files")),
        };
    }

    tool_path(tool).map(ToOwned::to_owned)
}
