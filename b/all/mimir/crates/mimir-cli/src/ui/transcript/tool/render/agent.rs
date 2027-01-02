// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::{SubagentRunPresentation, SubagentRunStatus};
use ratatui::{
    buffer::CellWidth,
    style::Style,
    text::{Line, Span},
};

use crate::{
    state::{SubagentAnimationOwner, SubagentToolInput, ToolCall},
    ui::{
        subagents::single_line, text::width::truncate_to_width, theme, transcript::RenderedSegment,
    },
};

use super::super::ToolOutputMode;

#[derive(Clone, Copy)]
struct AgentRun<'a> {
    tool: &'a ToolCall,
    run: &'a SubagentRunPresentation,
}

pub(in crate::ui::transcript) fn grouped_subagent_lines(
    tools: &[&ToolCall],
    width: u16,
    output_mode: ToolOutputMode,
) -> RenderedSegment {
    let runs = tools
        .iter()
        .filter_map(|tool| {
            tool.presentation
                .subagent
                .as_ref()
                .map(|run| AgentRun { tool, run })
        })
        .collect::<Vec<_>>();
    let Some(first) = runs.first().copied() else {
        return RenderedSegment::default();
    };
    let pending = runs.iter().any(|entry| inline_running(*entry));
    let (marker, title, style) = if runs.len() == 1 {
        single_header(first)
    } else {
        group_header(&runs)
    };
    let marker = if runs.iter().any(|entry| inline_running(*entry)) {
        '⠋'
    } else {
        marker
    };
    let mut lines = vec![header_line(&format!("{marker} "), &title, width, style)];
    let mut pending_headers = if pending { vec![0] } else { Vec::new() };
    for (index, entry) in runs.iter().copied().enumerate() {
        let last = index + 1 == runs.len();
        if runs.len() > 1 {
            let branch = if last { '└' } else { '├' };
            let (marker, title, style) = single_header(entry);
            if inline_running(entry) {
                pending_headers.push(lines.len());
            }
            let mut line = header_line(&format!("  {branch} {marker} "), &title, width, style);
            style_tree_prefix(&mut line, &format!("  {branch} "), style);
            lines.push(line);
        }
        let sections = detail_sections(entry, output_mode);
        let prefix = if runs.len() == 1 {
            "  "
        } else if last {
            "     "
        } else {
            "  │  "
        };
        let detail_start = lines.len();
        append_sections(&mut lines, &sections, prefix, width);
        if runs.len() > 1 && !last {
            let (_, _, style) = single_header(entry);
            for line in &mut lines[detail_start..] {
                style_tree_prefix(line, "  │", style);
            }
        }
    }
    let mut segment = RenderedSegment::from(lines);
    segment.pending_headers = pending_headers;
    segment
}

/// A plugin's worker runs inside its own call, so its row animates while the call runs.
fn inline_running(entry: AgentRun<'_>) -> bool {
    entry.run.status == SubagentRunStatus::Running
        && match entry.tool.input.subagent {
            Some(_) => entry.tool.subagent_animation_owner() == SubagentAnimationOwner::Inline,
            None => entry.tool.status == crate::state::ToolStatus::Running,
        }
}

fn worker_label(tool: &ToolCall) -> &str {
    if tool.input.subagent.is_some() {
        "Subagent"
    } else {
        tool.presentation.title.trim()
    }
}

fn historical_delegation(entry: AgentRun<'_>) -> bool {
    entry.run.background
        && matches!(
            entry.tool.input.subagent,
            Some(SubagentToolInput::Launch { .. })
        )
        && (entry.run.status.is_terminal()
            || entry.tool.subagent_animation_owner() == SubagentAnimationOwner::Widget
            || entry.tool.status.is_finished()
                && entry.tool.subagent_animation_owner() == SubagentAnimationOwner::None)
}

fn single_header(entry: AgentRun<'_>) -> (char, String, Style) {
    let description = description(entry.run);
    let worker = worker_label(entry.tool);
    if historical_delegation(entry) {
        return (
            '↓',
            format!("{worker} delegated: {description}"),
            theme::muted_style(),
        );
    }
    let status = entry.run.status;
    let label = if status == SubagentRunStatus::Completed {
        "finished"
    } else {
        lifecycle_word(status)
    };
    let title = format!("{worker} {label}: {description}");
    (status_marker(status), title, status_style(status))
}

fn group_header(runs: &[AgentRun<'_>]) -> (char, String, Style) {
    let count = runs.len();
    if runs.iter().all(|entry| historical_delegation(*entry)) {
        return (
            '↓',
            format!("Delegated · {count} assignments"),
            theme::muted_style(),
        );
    }
    if runs.iter().any(|entry| !entry.run.status.is_terminal()) {
        let active = runs
            .iter()
            .filter(|entry| !entry.run.status.is_terminal())
            .count();
        let marker = if runs
            .iter()
            .any(|entry| entry.run.status == SubagentRunStatus::Running)
        {
            '◆'
        } else {
            '○'
        };
        let label = if runs.iter().any(|entry| !entry.run.background) {
            "Waiting"
        } else {
            "Running"
        };
        return (
            marker,
            format!("{label} · {active} assignments"),
            theme::running_style(),
        );
    }
    let status = runs
        .iter()
        .map(|entry| entry.run.status)
        .find(|status| *status != SubagentRunStatus::Completed)
        .unwrap_or(SubagentRunStatus::Completed);
    (
        status_marker(status),
        format!("{count} assignments"),
        status_style(status),
    )
}

fn detail_sections(entry: AgentRun<'_>, mode: ToolOutputMode) -> Vec<String> {
    let run = entry.run;
    let mut sections = Vec::new();
    if mode == ToolOutputMode::Full {
        if let Some(model) = run.model.as_ref().filter(|model| !model.trim().is_empty()) {
            sections.push(format!("Model: {}", single_line(model)));
        }
        if run.status == SubagentRunStatus::Queued && entry.tool.subagent_steered {
            sections.push("Activity: Guidance queued before start".into());
        } else if !historical_delegation(entry) {
            if run.status.is_terminal() {
                if let Some(preview) = result_preview(entry.tool) {
                    sections.push(format!("Result: {preview}"));
                }
            } else if let Some(activity) = activity(entry.tool) {
                sections.push(format!("Activity: {activity}"));
            } else if entry.tool.subagent_steered {
                sections.push(if run.status == SubagentRunStatus::Queued {
                    "Activity: Guidance queued before start".into()
                } else {
                    "Activity: Guidance delivered".into()
                });
            }
        }
    } else if run.status.is_terminal()
        && run.status != SubagentRunStatus::Completed
        && !historical_delegation(entry)
        && let Some(preview) = result_preview(entry.tool)
    {
        sections.push(preview);
    }
    sections
}

fn status_marker(status: SubagentRunStatus) -> char {
    match status {
        SubagentRunStatus::Queued => '○',
        SubagentRunStatus::Running => '◆',
        SubagentRunStatus::Completed => '✓',
        SubagentRunStatus::Failed => '✗',
        SubagentRunStatus::Deadline => '◷',
        SubagentRunStatus::Stopped | SubagentRunStatus::Interrupted => '■',
    }
}

fn lifecycle_word(status: SubagentRunStatus) -> &'static str {
    match status {
        SubagentRunStatus::Deadline => "timed out",
        _ => status.as_str(),
    }
}

fn status_style(status: SubagentRunStatus) -> Style {
    match status {
        SubagentRunStatus::Queued | SubagentRunStatus::Running => theme::running_style(),
        SubagentRunStatus::Completed => theme::tool_name_style(),
        _ => theme::error_style(),
    }
}

fn description(run: &SubagentRunPresentation) -> String {
    let description = single_line(&run.description);
    if description.is_empty() {
        "Assignment".into()
    } else {
        description
    }
}

fn activity(tool: &ToolCall) -> Option<String> {
    tool.output()
        .as_deref()
        .and_then(|output| {
            output
                .lines()
                .rev()
                .map(single_line)
                .find(|line| !line.is_empty())
        })
        .or_else(|| {
            tool.presentation
                .subagent
                .as_ref()
                .map(|run| single_line(&run.phase))
                .filter(|phase| !phase.is_empty())
        })
}

fn result_preview(tool: &ToolCall) -> Option<String> {
    let output = tool.output()?;
    let mut lines = output.lines().filter(|line| !line.trim().is_empty());
    let first = single_line(lines.next()?);
    if first.is_empty() {
        return None;
    }
    Some(if lines.next().is_some() {
        format!("{}…", first.trim_end_matches(['.', '…']))
    } else {
        first
    })
}

fn append_sections(
    lines: &mut Vec<Line<'static>>,
    sections: &[String],
    branch_prefix: &str,
    width: u16,
) {
    for (index, text) in sections.iter().enumerate() {
        let branch = if index + 1 == sections.len() {
            '└'
        } else {
            '├'
        };
        lines.push(one_line(
            &format!("{branch_prefix}{branch} "),
            text,
            width,
            theme::tool_lead_style(),
        ));
    }
}

fn style_tree_prefix(line: &mut Line<'static>, prefix: &str, style: Style) {
    let Some(first) = line.spans.first_mut() else {
        return;
    };
    if let Some(rest) = first.content.strip_prefix(prefix) {
        let rest = Span::styled(rest.to_string(), first.style);
        *first = Span::styled(prefix.to_string(), style);
        line.spans.insert(1, rest);
    } else if prefix.starts_with(first.content.as_ref()) {
        // A narrow viewport can clip the tree before the marker.
        first.style = style;
    }
}

fn header_line(prefix: &str, title: &str, width: u16, style: Style) -> Line<'static> {
    // The first span must remain the marker alone for animation seed detection.
    let mut line = one_line(prefix, title, width, style);
    let Some(content) = line.spans.get_mut(1) else {
        return line;
    };
    let text = content.content.to_string();
    if let Some((label, description)) = text.split_once(": ") {
        *content = Span::styled(format!("{label}: "), style);
        line.spans.push(Span::styled(
            description.to_string(),
            theme::tool_activity_detail_style(),
        ));
    } else {
        content.style = style;
    }
    line
}

fn one_line(prefix: &str, content: &str, width: u16, style: Style) -> Line<'static> {
    let width = usize::from(width);
    let prefix_width = usize::from(prefix.cell_width());
    if prefix_width >= width {
        return Line::from(Span::styled(
            truncate_to_width(prefix, width),
            theme::block_border_style(),
        ));
    }
    let content = fit_with_ellipsis(content, width - prefix_width);
    Line::from(vec![
        Span::styled(prefix.to_string(), style),
        Span::styled(content, theme::tool_activity_detail_style()),
    ])
}

fn fit_with_ellipsis(value: &str, width: usize) -> String {
    if usize::from(value.cell_width()) <= width {
        return value.to_string();
    }
    if width == 0 {
        return String::new();
    }
    if width == 1 {
        return "…".to_string();
    }
    let mut value = truncate_to_width(value, width - 1);
    value.push('…');
    value
}
