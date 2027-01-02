// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::time::Duration;

use mimir_tools::RetainedTerminalStatus;
use ratatui::{
    style::{Modifier, Style},
    text::{Line, Span},
};

use crate::{
    state::{ToolCall, ToolStatus},
    ui::{
        highlight,
        hyperlink::LinkedLine,
        terminal_text,
        text::{width::truncate_to_width_with_ellipsis, wrap::WrapOptions},
        theme,
    },
};

use super::super::{
    RenderedSegment, ToolOutputMode,
    output::{FULL_MAX_CHARS, FULL_MAX_LINES, bounded_text},
    shell,
    visibility::model_visibility_notes,
};
use super::layout::{
    TOOL_BODY_PREFIX, TOOL_HEADER_PREFIX, compact_line, mark_first_tool_body_line, omission_text,
    plain_output_lines, preview_output_rows, tool_clipped_lines, tool_status_style,
    tool_title_style,
};

const COMMAND_CONTINUATION: &str = "  │ ";
const COMMAND_PREVIEW_ROWS: usize = 3;

pub(in crate::ui::transcript) fn shell_lines(
    tools: &[&ToolCall],
    width: u16,
    mode: ToolOutputMode,
) -> RenderedSegment {
    let (Some(first), Some(last)) = (tools.first(), tools.last()) else {
        return RenderedSegment::default();
    };
    if width == 0
        || (mode == ToolOutputMode::Preview && tools.iter().all(|tool| shell::is_empty_poll(tool)))
    {
        return RenderedSegment::default();
    }
    // A merged row keeps its command's title; the last call reports the outcome.
    let (title, _) = shell::heading(first);
    let (_, status) = shell::heading(last);
    if width <= 4 {
        return vec![compact_line(
            TOOL_HEADER_PREFIX.trim_end(),
            "",
            width,
            marker_style(status),
        )]
        .into();
    }
    let command = shell::command(first).or_else(|| shell::command(last));
    let separator = if shell::is_native(last) { " " } else { ": " };
    let (mut lines, command_omission) =
        command_lines(title, command, separator, status, width, mode);

    let (mut body, clipped) = output_lines(tools, width);
    let body_abbreviated = mode == ToolOutputMode::Preview
        && preview_output_rows(&mut body, width, clipped, theme::shell_output_style());
    if let Some((omitted, clipped)) = command_omission {
        let omission = omission_text(
            "command",
            omitted,
            clipped,
            mode == ToolOutputMode::Preview && !body_abbreviated,
            width.saturating_sub(4),
        );
        lines.push(
            compact_line(
                &omission,
                COMMAND_CONTINUATION,
                width,
                theme::shell_output_style(),
            )
            .into(),
        );
    }
    if let Some(summary) = &last.presentation.summary {
        lines.push(
            compact_line(
                &terminal_text(summary),
                TOOL_BODY_PREFIX,
                width,
                theme::muted_style(),
            )
            .into(),
        );
    }
    lines.extend(body);

    if mode == ToolOutputMode::Preview {
        let exit = last
            .shell_execution
            .as_ref()
            .filter(|shell| !shell.timed_out)
            .and_then(|shell| shell.exit_code)
            .filter(|code| *code != 0);
        let note = exit
            .map(|code| format!("exit {code}"))
            .or_else(|| shell::exception(last).filter(|exception| exception != title));
        if let Some(note) = note {
            lines.push(
                compact_line(
                    &note,
                    TOOL_BODY_PREFIX,
                    width,
                    Style::default().fg(theme::error_color()),
                )
                .into(),
            );
        }
    } else {
        if clipped {
            lines.extend(
                tool_clipped_lines(last.restored_artifact_path.as_deref(), width)
                    .into_iter()
                    .map(LinkedLine::from),
            );
        }
        lines.extend(outcome_line(last, title, width));
        for tool in tools {
            for note in model_visibility_notes(tool, mimir_tools::ToolDisplayKind::Shell) {
                lines.extend(plain_output_lines(&note, width, theme::muted_style()));
            }
        }
    }
    RenderedSegment::from(lines).with_pending_header(last.status == ToolStatus::Running)
}

fn command_lines(
    title: &str,
    command: Option<&str>,
    separator: &str,
    status: ToolStatus,
    width: u16,
    mode: ToolOutputMode,
) -> (Vec<LinkedLine>, Option<(usize, bool)>) {
    let mut heading = vec![
        Span::styled(TOOL_HEADER_PREFIX, marker_style(status)),
        Span::styled(terminal_text(title), tool_title_style(status)),
    ];
    let Some(command) = command else {
        let available = usize::from(width).saturating_sub(Span::raw(TOOL_HEADER_PREFIX).width());
        heading[1].content =
            truncate_to_width_with_ellipsis(&terminal_text(title), available).into();
        return (vec![Line::from(heading).into()], None);
    };
    let bounded = bounded_text(
        &terminal_text(command),
        FULL_MAX_CHARS,
        FULL_MAX_LINES,
        true,
    );
    let command = bounded.content;
    let source = highlight::highlight_code_to_styled_spans(&command, "bash").unwrap_or_else(|| {
        command
            .lines()
            .map(|line| vec![Span::styled(line.to_string(), theme::inline_code_style())])
            .collect()
    });
    heading.push(Span::styled(separator.to_string(), theme::muted_style()));
    let heading = Line::from(heading);
    if heading.width() >= usize::from(width) {
        return (
            vec![compact_line(title, TOOL_HEADER_PREFIX, width, tool_title_style(status)).into()],
            None,
        );
    }
    let mut rows = Vec::new();
    for (index, spans) in source.into_iter().enumerate() {
        let prefix = if index == 0 {
            heading.clone()
        } else {
            Line::from(Span::styled(
                COMMAND_CONTINUATION,
                theme::block_border_style(),
            ))
        };
        let linked = LinkedLine::annotate_urls(Line::from(spans));
        let mut wrapped = linked.wrap(
            &WrapOptions::new(usize::from(width))
                .greedy()
                .initial_indent(prefix.to_string())
                .subsequent_indent(COMMAND_CONTINUATION),
        );
        for (row, line) in wrapped.iter_mut().enumerate() {
            if row == 0 {
                let end = usize::from(!line.line.spans.is_empty());
                line.line.spans.splice(..end, prefix.spans.clone());
            } else if let Some(prefix) = line.line.spans.first_mut() {
                prefix.style = theme::block_border_style();
            }
        }
        rows.extend(
            wrapped
                .into_iter()
                .map(|line| line.truncate(usize::from(width))),
        );
    }
    let omitted = if mode == ToolOutputMode::Preview {
        rows.len().saturating_sub(COMMAND_PREVIEW_ROWS)
    } else {
        0
    };
    if omitted > 0 {
        rows.truncate(COMMAND_PREVIEW_ROWS);
    }
    let omission = (bounded.clipped || omitted > 0).then_some((omitted, bounded.clipped));
    (rows, omission)
}

fn output_lines(tools: &[&ToolCall], width: u16) -> (Vec<LinkedLine>, bool) {
    let raw = tools
        .iter()
        .map(|tool| shell::output(tool))
        .collect::<String>();
    let normalized = terminal_text(&raw);
    let display = bounded_text(&normalized, FULL_MAX_CHARS, FULL_MAX_LINES, true);
    let clipped = display.clipped || tools.iter().any(|tool| tool.output_clipped());
    let mut body = plain_output_lines(&display.content, width, theme::shell_output_style());
    if body.is_empty()
        && matches!(
            tools.last().and_then(|tool| shell::process_status(tool)),
            Some(
                RetainedTerminalStatus::Completed
                    | RetainedTerminalStatus::Failed
                    | RetainedTerminalStatus::Terminated
            )
        )
    {
        let known_empty = tools.iter().all(|tool| {
            tool.shell_execution
                .as_ref()
                .is_some_and(|shell| shell.output_empty == Some(true))
        });
        let available = tools.iter().any(|tool| tool.output().is_some());
        body.push(
            compact_line(
                if known_empty || available {
                    "(no output)"
                } else {
                    "(output unavailable)"
                },
                TOOL_BODY_PREFIX,
                width,
                theme::shell_output_style(),
            )
            .into(),
        );
    }
    if let Some(first) = body.first_mut() {
        // Equal terminal widths do not imply equal UTF-8 lengths for hyperlink ranges.
        let before = first
            .line
            .spans
            .first()
            .map_or(0, |span| span.content.len());
        mark_first_tool_body_line(std::slice::from_mut(&mut first.line));
        let after = first
            .line
            .spans
            .first()
            .map_or(0, |span| span.content.len());
        for link in &mut first.annotations {
            link.range.start = link.range.start - before + after;
            link.range.end = link.range.end - before + after;
        }
    }
    (body, clipped)
}

fn marker_style(status: ToolStatus) -> Style {
    if status == ToolStatus::Done {
        tool_status_style(status).fg(theme::success_color())
    } else {
        tool_status_style(status)
    }
}

fn outcome_line(tool: &ToolCall, title: &str, width: u16) -> Option<LinkedLine> {
    let shell = tool.shell_execution.as_ref();
    let mut spans = vec![Span::styled(TOOL_BODY_PREFIX, theme::block_border_style())];
    if shell::has_problem(tool) {
        spans.push(Span::styled(
            "✗",
            theme::error_style().add_modifier(Modifier::BOLD),
        ));
        let detail = match shell
            .and_then(|shell| shell.exit_code)
            .filter(|code| *code != 0)
        {
            Some(code) => format!(" ({code})"),
            None => shell::exception(tool)
                .filter(|exception| exception != title)
                .map_or_else(String::new, |text| format!(" {text}")),
        };
        spans.push(Span::styled(detail, theme::body_style()));
    } else if matches!(
        shell::process_status(tool),
        Some(RetainedTerminalStatus::Completed)
    ) {
        spans.push(Span::styled(
            "✓",
            Style::default()
                .fg(theme::success_color())
                .add_modifier(Modifier::BOLD),
        ));
    } else {
        return None;
    }
    if let Some(ms) = shell
        .and_then(|shell| shell.duration_ms)
        .or(tool.duration_ms)
    {
        spans.push(Span::styled(
            format!(
                " • {}",
                crate::duration::format_tool_duration(Duration::from_millis(ms))
            ),
            theme::muted_style(),
        ));
    }
    Some(LinkedLine::from(Line::from(spans)).truncate(usize::from(width)))
}
