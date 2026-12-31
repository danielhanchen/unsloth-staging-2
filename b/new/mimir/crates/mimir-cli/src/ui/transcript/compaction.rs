// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use ratatui::text::{Line, Span};

use crate::state::HistoryCheckpointNotice;
use crate::ui::theme;

use super::tool::ToolOutputMode;

use super::formatting::ASSISTANT_MARKER;

pub(super) fn compaction_lines(
    notice: &HistoryCheckpointNotice,
    output_mode: ToolOutputMode,
    details: bool,
) -> Vec<Line<'static>> {
    let mut lines = vec![summary_line(notice, details)];
    if output_mode == ToolOutputMode::Preview && !details {
        return lines;
    }
    if let Some(reason) = notice.reason.as_deref() {
        lines.push(Line::from(Span::styled(
            format!("  reason: {reason}"),
            theme::body_style(),
        )));
    }
    for message in &notice.messages {
        let role = match message.role() {
            mimir_types::Role::User => "user",
            mimir_types::Role::Assistant => "assistant",
            mimir_types::Role::System => "system",
            mimir_types::Role::ToolResult => "tool",
        };
        for (index, line) in message.display_text().lines().enumerate() {
            let prefix = if index == 0 {
                format!("  {role}: ")
            } else {
                "    ".to_string()
            };
            lines.push(Line::from(Span::styled(
                format!("{prefix}{line}"),
                theme::body_style(),
            )));
        }
    }
    lines
}

fn summary_line(notice: &HistoryCheckpointNotice, details: bool) -> Line<'static> {
    if notice.trigger == mimir_memory::SessionCompactionTrigger::PlanHandoff
        && notice.phase == mimir_agent::HistoryCheckpointPhase::Applied
    {
        return Line::from(vec![
            Span::styled(ASSISTANT_MARKER, theme::tool_name_style()),
            Span::styled(
                "Context cleared for implementation",
                theme::tool_activity_detail_style(),
            ),
        ]);
    }
    let message = match notice.phase {
        mimir_agent::HistoryCheckpointPhase::Applied => {
            match (notice.before_request_tokens, notice.after_request_tokens) {
                (Some(before), Some(after)) => {
                    format!("context compressed from {before} to {after} tokens to make room")
                }
                _ => "context has been compressed".to_string(),
            }
        }
        phase => format!("context compression {}", phase_label(phase)),
    };
    let hint = if details {
        ""
    } else if notice.phase != mimir_agent::HistoryCheckpointPhase::Applied
        && notice.reason.is_some()
    {
        " (ctrl+o for the reason)"
    } else if !notice.messages.is_empty() {
        " (ctrl+o to expand)"
    } else {
        ""
    };
    Line::from(vec![
        Span::styled(ASSISTANT_MARKER, theme::tool_name_style()),
        Span::styled(
            format!("{} {message}{hint}", notice.trigger_label()),
            theme::tool_activity_detail_style(),
        ),
    ])
}

const fn phase_label(phase: mimir_agent::HistoryCheckpointPhase) -> &'static str {
    match phase {
        mimir_agent::HistoryCheckpointPhase::Running => "running",
        mimir_agent::HistoryCheckpointPhase::Applied => "applied",
        mimir_agent::HistoryCheckpointPhase::Skipped => "skipped",
        mimir_agent::HistoryCheckpointPhase::Failed => "failed",
    }
}
