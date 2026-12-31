// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_tools::{ToolDisplayKind, ToolOutputProfile, ToolPreviewPolicy};

use crate::state::{SubagentToolInput, ToolCall, ToolStatus};

use super::super::metadata::file_change_profile;
use super::{ToolDetailPolicy, ToolOutputMode};

fn has_retrieval_rows(tool: &ToolCall) -> bool {
    matches!(
        tool.output_profile.as_ref(),
        Some(ToolOutputProfile::Retrieval(profile)) if !profile.anchors.is_empty()
    )
}

pub(super) fn detail_policy(
    tool: &ToolCall,
    kind: ToolDisplayKind,
    output_mode: ToolOutputMode,
) -> ToolDetailPolicy {
    if tool.status.is_error() {
        // The row already says why.
        return if output_mode == ToolOutputMode::Preview
            && (tool.status == ToolStatus::Interrupted || tool.failure_summary)
        {
            ToolDetailPolicy::Hidden
        } else {
            ToolDetailPolicy::DefaultOutput
        };
    }
    if kind == ToolDisplayKind::Agent
        && let Some(policy) = agent_detail_policy(tool, output_mode)
    {
        return policy;
    }
    if let Some(policy) = structured_detail_policy(tool, kind, output_mode) {
        return policy;
    }
    if let Some(policy) = semantic_detail_policy(tool, kind, output_mode) {
        return policy;
    }
    preview_or_default(tool, output_mode)
}

fn structured_detail_policy(
    tool: &ToolCall,
    kind: ToolDisplayKind,
    output_mode: ToolOutputMode,
) -> Option<ToolDetailPolicy> {
    if kind == ToolDisplayKind::FileRead && output_mode == ToolOutputMode::Preview {
        return Some(ToolDetailPolicy::Hidden);
    }
    if kind == ToolDisplayKind::FileChange && file_change_profile(tool).is_some() {
        return Some(ToolDetailPolicy::DefaultOutput);
    }
    if matches!(
        kind,
        ToolDisplayKind::FileContentSearch | ToolDisplayKind::FilePathSearch
    ) && has_retrieval_rows(tool)
    {
        return Some(ToolDetailPolicy::SearchResults);
    }
    None
}

fn semantic_detail_policy(
    tool: &ToolCall,
    kind: ToolDisplayKind,
    output_mode: ToolOutputMode,
) -> Option<ToolDetailPolicy> {
    match kind {
        ToolDisplayKind::Web => Some(web_detail_policy(tool, output_mode)),
        ToolDisplayKind::ImageView | ToolDisplayKind::Plan if tool.status != ToolStatus::Error => {
            Some(ToolDetailPolicy::Hidden)
        }
        ToolDisplayKind::UserRequest => Some(ToolDetailPolicy::Hidden),
        _ => None,
    }
}

fn agent_detail_policy(tool: &ToolCall, output_mode: ToolOutputMode) -> Option<ToolDetailPolicy> {
    if tool.status == ToolStatus::Done
        && matches!(
            tool.input.subagent,
            Some(SubagentToolInput::Launch {
                background: true,
                ..
            })
        )
    {
        return Some(ToolDetailPolicy::Hidden);
    }
    if matches!(tool.input.subagent, Some(SubagentToolInput::Result { .. })) {
        return Some(
            if (output_mode == ToolOutputMode::Full || tool.status == ToolStatus::Error)
                && tool.status.is_finished()
            {
                ToolDetailPolicy::DefaultOutput
            } else {
                ToolDetailPolicy::Hidden
            },
        );
    }
    if !tool.status.is_finished() {
        return None;
    }
    matches!(
        tool.input.subagent,
        Some(SubagentToolInput::Launch {
            background: false,
            ..
        })
    )
    .then_some(ToolDetailPolicy::DefaultOutput)
}

fn web_detail_policy(tool: &ToolCall, output_mode: ToolOutputMode) -> ToolDetailPolicy {
    if output_mode == ToolOutputMode::Preview && tool.name == mimir_tools::tool_names::WEB_FETCH {
        ToolDetailPolicy::Hidden
    } else if output_mode == ToolOutputMode::Preview
        && tool.input.query.is_some()
        && tool.status == ToolStatus::Done
    {
        ToolDetailPolicy::WebSearchSummary
    } else {
        preview_or_default(tool, output_mode)
    }
}

fn preview_or_default(tool: &ToolCall, output_mode: ToolOutputMode) -> ToolDetailPolicy {
    if output_mode == ToolOutputMode::Preview
        && !tool.status.is_error()
        && tool.presentation.preview == ToolPreviewPolicy::Compact
    {
        ToolDetailPolicy::Hidden
    } else {
        ToolDetailPolicy::DefaultOutput
    }
}
