// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::tool::ToolOutputMode;
use crate::state::SubagentNotice;
use crate::ui::hyperlink::LinkedLine;
use ratatui::text::Line;

pub(super) fn notice_lines(
    notice: &SubagentNotice,
    width: u16,
    mode: ToolOutputMode,
) -> super::RenderedSegment {
    match notice {
        SubagentNotice::Waiting(count) => {
            let noun = if *count == 1 {
                "assignment"
            } else {
                "assignments"
            };
            let lines = vec![ratatui::text::Line::from(vec![
                ratatui::text::Span::styled(
                    crate::ui::text::width::truncate_to_width("◆︎ ", usize::from(width)),
                    crate::ui::theme::running_style(),
                ),
                ratatui::text::Span::styled(
                    crate::ui::text::width::truncate_to_width(
                        &format!("Waiting · {count} {noun}"),
                        usize::from(width.saturating_sub(2)),
                    ),
                    crate::ui::theme::tool_name_style(),
                ),
            ])];
            super::RenderedSegment::from(lines).with_pending_header(true)
        }
        SubagentNotice::Completion { .. } => completion_lines(&[notice], width, mode),
    }
}

pub(super) fn completion_lines(
    notices: &[&SubagentNotice],
    width: u16,
    mode: ToolOutputMode,
) -> super::RenderedSegment {
    use crate::ui::{text::width::truncate_to_width, theme};
    use mimir_types::SubagentRunStatus;
    use ratatui::text::Span;
    let mut lines = Vec::new();
    if notices.len() > 1 {
        lines.push(Line::from(vec![
            Span::styled(truncate_to_width(if notices.iter().all(|notice| matches!(notice, SubagentNotice::Completion { completion, .. } if completion.run.status == SubagentRunStatus::Completed)) { "✓ " } else { "◆︎ " }, usize::from(width)), theme::tool_name_style()),
            Span::styled(
                truncate_to_width(&format!("{} assignments", notices.len()), usize::from(width.saturating_sub(2))),
                theme::tool_name_style(),
            ),
        ]).into());
    }
    for (index, notice) in notices.iter().enumerate() {
        let SubagentNotice::Completion { completion, .. } = notice else {
            continue;
        };
        let (marker, suffix, style) = match completion.run.status {
            SubagentRunStatus::Completed => ("✓", "finished", theme::tool_name_style()),
            SubagentRunStatus::Deadline => ("◷", "timed out", theme::error_style()),
            SubagentRunStatus::Stopped => ("■", "stopped", theme::error_style()),
            SubagentRunStatus::Interrupted => ("■", "interrupted", theme::error_style()),
            SubagentRunStatus::Failed => ("✗", "failed", theme::error_style()),
            SubagentRunStatus::Queued | SubagentRunStatus::Running => {
                unreachable!("completion is terminal")
            }
        };
        let prefix = if notices.len() > 1 {
            let branch = if index + 1 == notices.len() {
                '└'
            } else {
                '├'
            };
            format!("  {branch} {marker} ")
        } else {
            format!("{marker} ")
        };
        let available = usize::from(width).saturating_sub(prefix.chars().count());
        let label = truncate_to_width(&format!("Subagent {suffix}: "), available);
        let description_width = available.saturating_sub(label.chars().count());
        lines.push(
            Line::from(vec![
                Span::styled(truncate_to_width(&prefix, usize::from(width)), style),
                Span::styled(label, style),
                Span::styled(
                    truncate_to_width(
                        &crate::ui::subagents::single_line(&completion.run.description),
                        description_width,
                    ),
                    theme::tool_activity_detail_style(),
                ),
            ])
            .into(),
        );
        if mode != ToolOutputMode::Full {
            continue;
        }
        lines.extend(completion_details(completion, width));
    }
    lines.into()
}

fn completion_details(
    completion: &mimir_types::PromptCommandSubagentCompletion,
    width: u16,
) -> Vec<LinkedLine> {
    let mut lines = Vec::new();
    if let Some(model) = completion
        .run
        .model
        .as_ref()
        .filter(|model| !model.trim().is_empty())
    {
        lines.push(detail_line(
            &format!("Model: {}", crate::ui::subagents::single_line(model)),
            width,
        ));
    }
    let summary = &completion.result_preview;
    if let Some(first) = summary.lines().find(|line| !line.trim().is_empty()) {
        lines.push(detail_line(
            &format!("Result: {}", crate::ui::subagents::single_line(first)),
            width,
        ));
    }
    lines
}

fn detail_line(content: &str, width: u16) -> LinkedLine {
    Line::from(ratatui::text::Span::styled(
        crate::ui::text::width::truncate_to_width(&format!("  {content}"), usize::from(width)),
        crate::ui::theme::tool_activity_detail_style(),
    ))
    .into()
}
