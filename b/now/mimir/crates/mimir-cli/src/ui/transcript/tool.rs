// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::ui::hyperlink::LineLinks;
use ratatui::text::{Line, Span};

use super::RenderedSegment;

use crate::state::{ToolCall, ToolStatus};

mod activity;
mod metadata;
mod output;
mod presentation;
mod render;
pub(super) mod retained;
mod shell;
mod shell_activity;
mod visibility;

use activity::ToolActivity;
use metadata::{file_change_profile, tool_display_kind};
use output::display_text;
use presentation::{
    StandaloneLead, ToolDetailPolicy, ToolHeading, ToolHeadingSummary, exploration_title,
    row_group_heading, standalone_lead, tool_activities, tool_transcript_view,
};
use render::{
    ActivitySummary, file_change_lead_lines, preview_output_rows, search_result_output_lines,
    tool_activity_lines, tool_clipped_lines, tool_footer_line, tool_header_lines_for_status,
    tool_lead_lines, tool_output_lines, tool_truncation_line,
};
pub(super) use render::{grouped_subagent_lines, shell_lines};
use visibility::model_visibility_notes;

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub(super) enum ToolOutputMode {
    Preview,
    Full,
}

const FILE_CHANGE_PROFILE_PREVIEW_MAX_LINES: usize = 80;

const FETCH_PREVIEW_MAX_ROWS: usize = 3;

struct CategorizedActivitySummary {
    summary: ActivitySummary,
    fetch: bool,
}

pub(super) fn tool_lines(
    tool: &ToolCall,
    width: u16,
    output_mode: ToolOutputMode,
) -> RenderedSegment {
    let kind = tool_display_kind(tool);
    if kind == mimir_tools::ToolDisplayKind::Shell {
        return if output_mode == ToolOutputMode::Preview && tool_is_groupable_exploration(tool) {
            grouped_exploration_lines(&[tool], width, output_mode)
        } else {
            shell_lines(&[tool], width, output_mode)
        };
    }

    if kind == mimir_tools::ToolDisplayKind::Agent
        && (tool.status != ToolStatus::Error || tool.subagent_folded)
        && matches!(
            tool.input.subagent.as_ref(),
            Some(crate::state::SubagentToolInput::Message { .. })
        )
    {
        return RenderedSegment::default();
    }

    if kind == mimir_tools::ToolDisplayKind::Agent
        && let Some(result) = subagent_result_lines(tool, width, output_mode)
    {
        return result;
    }

    if kind == mimir_tools::ToolDisplayKind::UserRequest
        && tool.status == ToolStatus::Done
        && let Some(response) = &tool.ask_user_response
    {
        return render::answered_user_request_lines(tool, response, width).into();
    }
    if tool.status == ToolStatus::Done
        && let Some(goal) = &tool.completed_goal
    {
        return super::goal_card::goal_card_lines(goal, width).into();
    }
    if tool_is_groupable_subagent(tool) {
        return grouped_subagent_lines(&[tool], width, output_mode);
    }
    let view = tool_transcript_view(tool, kind, output_mode);
    let header_status = agent_visual_status(tool, kind);

    let mut lines = tool_header_lines_for_status(header_status, &view.heading, width);
    append_standalone_lead(&mut lines, tool, standalone_lead(tool, kind), width);

    let body = append_tool_body(
        &mut lines,
        tool,
        kind,
        output_mode,
        view.detail_policy,
        width,
    );

    if body.truncated {
        lines.push(tool_truncation_line());
    } else if body.clipped {
        lines.extend(tool_clipped_lines(
            tool.restored_artifact_path.as_deref(),
            width,
        ));
    }

    if body.visibility_notes {
        append_full_visibility_notes(&mut lines, tool, kind, output_mode);
    }
    let mut segment =
        RenderedSegment::from(lines).with_pending_header(header_status == ToolStatus::Running);
    segment.annotations = body.annotations.into();
    segment
}

/// A running background poll has no row: the status line names it.
pub(super) fn tool_is_hidden(tool: &ToolCall, output_mode: ToolOutputMode, details: bool) -> bool {
    (tool.status == ToolStatus::Running && shell::is_native(tool) && shell::action(tool) != "run")
        || (tool.presentation.quiet
            && tool.status != ToolStatus::Error
            && output_mode == ToolOutputMode::Preview
            && !details)
}

pub(super) fn grouped_row_lines(tools: &[&ToolCall], width: u16) -> Vec<RenderedSegment> {
    let (failed, members): (Vec<&ToolCall>, Vec<&ToolCall>) =
        tools.iter().partition(|tool| tool.status.is_error());
    let mut rows = match members.as_slice() {
        [] => Vec::new(),
        [tool] => vec![tool_lines(tool, width, ToolOutputMode::Preview)],
        members => {
            let groups = members
                .iter()
                .filter_map(|tool| tool.presentation.group.as_ref())
                .collect::<Vec<_>>();
            let label = groups.first().map_or("", |group| group.label.as_str());
            let items = groups
                .iter()
                .map(|group| group.item.as_str())
                .collect::<Vec<_>>();
            let status = exploration_group_status(members);
            let heading = row_group_heading(label, &items, width);
            vec![
                RenderedSegment::from(tool_header_lines_for_status(status, &heading, width))
                    .with_pending_header(status == ToolStatus::Running),
            ]
        }
    };
    rows.extend(
        failed
            .into_iter()
            .map(|tool| tool_lines(tool, width, ToolOutputMode::Preview)),
    );
    rows
}

fn subagent_result_lines(
    tool: &ToolCall,
    width: u16,
    output_mode: ToolOutputMode,
) -> Option<RenderedSegment> {
    if !matches!(
        tool.input.subagent,
        Some(crate::state::SubagentToolInput::Result { .. })
    ) || !tool.status.is_finished()
    {
        return None;
    }
    let run = tool.presentation.subagent.as_ref()?;
    if output_mode == ToolOutputMode::Preview
        && (tool.subagent_folded || (tool.status == ToolStatus::Done && !run.status.is_terminal()))
    {
        return Some(RenderedSegment::default());
    }
    (run.status.is_terminal()
        && !(tool.status == ToolStatus::Error
            && run.status == mimir_types::SubagentRunStatus::Completed))
        .then(|| grouped_subagent_lines(&[tool], width, output_mode))
}

pub(super) fn tool_is_groupable_exploration(tool: &ToolCall) -> bool {
    let kind = tool_display_kind(tool);
    if kind == mimir_tools::ToolDisplayKind::Shell {
        if !shell::can_explore(tool) {
            return false;
        }
    } else if tool.status.is_error() || kind == mimir_tools::ToolDisplayKind::ImageView {
        return false;
    }
    let activities = tool_activities(tool, kind);
    !activities.is_empty() && activities.iter().all(ToolActivity::is_exploration)
}

pub(super) fn grouped_exploration_lines(
    tools: &[&ToolCall],
    width: u16,
    output_mode: ToolOutputMode,
) -> RenderedSegment {
    let status = exploration_group_status(tools);
    let mut failed = 0;
    let mut alarming = false;
    let summaries = tools
        .iter()
        .flat_map(|tool| {
            let kind = tool_display_kind(tool);
            let activities = tool_activities(tool, kind);
            let no_matches = shell_search_has_no_matches(tool, &activities);
            let failure = shell::failure(tool).filter(|_| !no_matches);
            let status = if no_matches || failure.is_some() {
                ToolStatus::Done
            } else {
                tool.status
            };
            let mut summaries = activity_summaries(&activities, status);
            let outcome = if let Some(failure) = failure {
                failed += 1;
                alarming = true;
                Some((failure, crate::ui::theme::error_style()))
            } else {
                exploration_outcome(tool, no_matches)
                    .map(|outcome| (outcome, crate::ui::theme::muted_style()))
            };
            if let Some((outcome, style)) = outcome
                && let Some(last) = summaries.last_mut()
            {
                last.summary.outcome = Some(Span::styled(format!(" ({outcome})"), style));
            }
            summaries
        })
        .collect::<Vec<_>>();
    let mut heading = ToolHeading::plain(exploration_title(status));
    if failed > 0 {
        heading.summary = Some(ToolHeadingSummary::Dot(format!("{failed} failed")));
    }
    let mut lines = tool_header_lines_for_status(status, &heading, width);
    if alarming && let Some(note) = lines.first_mut().and_then(|line| line.spans.last_mut()) {
        note.style = crate::ui::theme::error_style();
    }

    append_activity_summaries(&mut lines, summaries, width, output_mode);

    let mut annotations = Vec::new();
    if output_mode == ToolOutputMode::Full {
        for tool in tools {
            annotations.extend(append_tool_detail_lines(
                &mut lines,
                tool,
                width,
                output_mode,
            ));
        }
    }

    let mut segment =
        RenderedSegment::from(lines).with_pending_header(status == ToolStatus::Running);
    segment.annotations = annotations.into();
    segment
}

/// Includes any tool presented as an agent run, such as a plugin's external coding agent.
pub(super) fn tool_is_groupable_subagent(tool: &ToolCall) -> bool {
    tool_display_kind(tool) == mimir_tools::ToolDisplayKind::Agent
        && tool.presentation.subagent.is_some()
        && !matches!(
            tool.input.subagent,
            Some(
                crate::state::SubagentToolInput::Result { .. }
                    | crate::state::SubagentToolInput::Message { .. }
            )
        )
}

fn append_tool_detail_lines(
    lines: &mut Vec<Line<'static>>,
    tool: &ToolCall,
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<LineLinks> {
    let kind = tool_display_kind(tool);
    if kind == mimir_tools::ToolDisplayKind::Shell {
        let segment = shell_lines(&[tool], width, output_mode);
        let offset = lines.len();
        lines.extend(segment.lines.iter().cloned());
        return segment
            .annotations
            .iter()
            .cloned()
            .map(|mut annotation| {
                annotation.row += offset;
                annotation
            })
            .collect();
    }
    let view = tool_transcript_view(tool, kind, output_mode);
    let body = append_tool_body(lines, tool, kind, output_mode, view.detail_policy, width);

    if body.truncated {
        lines.push(tool_truncation_line());
    } else if body.clipped {
        lines.extend(tool_clipped_lines(
            tool.restored_artifact_path.as_deref(),
            width,
        ));
    }

    if body.visibility_notes {
        append_full_visibility_notes(lines, tool, kind, output_mode);
    }
    body.annotations
}

fn append_standalone_lead(
    lines: &mut Vec<Line<'static>>,
    tool: &ToolCall,
    lead: StandaloneLead,
    width: u16,
) {
    match lead {
        StandaloneLead::None => {}
        StandaloneLead::Text(lead) => lines.extend(tool_lead_lines(&lead, width)),
        StandaloneLead::FileChangeProfile => {
            if let Some(profile) = file_change_profile(tool)
                && let Some(lead_lines) = file_change_lead_lines(profile, width)
            {
                lines.extend(lead_lines);
            }
        }
    }
}

#[derive(Default)]
struct ToolBodyResult {
    annotations: Vec<LineLinks>,
    truncated: bool,
    clipped: bool,
    visibility_notes: bool,
}

fn append_tool_body(
    lines: &mut Vec<Line<'static>>,
    tool: &ToolCall,
    kind: mimir_tools::ToolDisplayKind,
    output_mode: ToolOutputMode,
    policy: ToolDetailPolicy,
    width: u16,
) -> ToolBodyResult {
    match policy {
        ToolDetailPolicy::Hidden => ToolBodyResult {
            truncated: false,
            clipped: false,
            visibility_notes: false,
            ..ToolBodyResult::default()
        },
        ToolDetailPolicy::DefaultOutput => {
            append_default_output(lines, tool, kind, output_mode, width)
        }
        ToolDetailPolicy::SearchResults => {
            if let Some(search_output) = search_result_output_lines(tool, kind, output_mode, width)
            {
                lines.extend(search_output.lines);
                ToolBodyResult {
                    truncated: search_output.preview_hidden,
                    clipped: false,
                    visibility_notes: true,
                    ..ToolBodyResult::default()
                }
            } else {
                ToolBodyResult {
                    truncated: false,
                    clipped: false,
                    visibility_notes: false,
                    ..ToolBodyResult::default()
                }
            }
        }
        ToolDetailPolicy::WebSearchSummary => {
            if let Some(web_preview) = web_search_preview_lines(tool, kind, output_mode, width) {
                lines.extend(web_preview);
                ToolBodyResult {
                    truncated: false,
                    clipped: false,
                    visibility_notes: false,
                    ..ToolBodyResult::default()
                }
            } else {
                ToolBodyResult {
                    truncated: false,
                    clipped: false,
                    visibility_notes: false,
                    ..ToolBodyResult::default()
                }
            }
        }
    }
}

fn append_default_output(
    lines: &mut Vec<Line<'static>>,
    tool: &ToolCall,
    kind: mimir_tools::ToolDisplayKind,
    output_mode: ToolOutputMode,
    width: u16,
) -> ToolBodyResult {
    let display = display_text(tool, kind, output_mode);
    let content = if display.content.is_empty() && tool.status.is_error() {
        if tool.status == ToolStatus::Interrupted {
            "Tool interrupted"
        } else {
            "Tool failed"
        }
    } else {
        &display.content
    };
    let file_change_profile_body =
        kind == mimir_tools::ToolDisplayKind::FileChange && file_change_profile(tool).is_some();
    let row_preview = output_mode == ToolOutputMode::Preview
        && !file_change_profile_body
        && (tool.status.is_error()
            || matches!(
                kind,
                mimir_tools::ToolDisplayKind::Generic | mimir_tools::ToolDisplayKind::Mcp
            ));
    let mut profile_truncated = false;
    let mut annotations = Vec::new();
    if !content.is_empty() || file_change_profile_body {
        let mut body_lines = tool_output_lines(tool, kind, content, width);
        if output_mode == ToolOutputMode::Preview
            && file_change_profile_body
            && body_lines.len() > FILE_CHANGE_PROFILE_PREVIEW_MAX_LINES
        {
            body_lines.truncate(FILE_CHANGE_PROFILE_PREVIEW_MAX_LINES);
            profile_truncated = true;
        }
        if row_preview {
            preview_output_rows(
                &mut body_lines,
                width,
                display.clipped,
                crate::ui::theme::muted_style(),
            );
        }
        if file_change_profile_body && tool.status.is_error() {
            let mut diagnostic = render::plain_output_lines(
                &crate::ui::terminal_text(content),
                width,
                crate::ui::theme::error_style(),
            );
            if output_mode == ToolOutputMode::Preview
                && preview_output_rows(
                    &mut diagnostic,
                    width,
                    display.clipped,
                    crate::ui::theme::error_style(),
                )
            {
                profile_truncated = false; // The diagnostic already carries the expansion hint.
            }
            body_lines.extend(diagnostic);
        }

        for linked in body_lines {
            if !linked.annotations.is_empty() {
                annotations.push(LineLinks {
                    row: lines.len(),
                    annotations: linked.annotations,
                });
            }
            lines.push(linked.line);
        }
    }
    ToolBodyResult {
        annotations,
        truncated: (!row_preview && display.truncated) || profile_truncated,
        clipped: !row_preview && display.clipped,
        visibility_notes: true,
    }
}

fn append_full_visibility_notes(
    lines: &mut Vec<Line<'static>>,
    tool: &ToolCall,
    kind: mimir_tools::ToolDisplayKind,
    output_mode: ToolOutputMode,
) {
    if output_mode == ToolOutputMode::Full {
        lines.extend(
            model_visibility_notes(tool, kind)
                .into_iter()
                .map(|note| tool_footer_line(&note)),
        );
    }
}

fn append_activity_summaries(
    lines: &mut Vec<Line<'static>>,
    summaries: impl IntoIterator<Item = CategorizedActivitySummary>,
    width: u16,
    output_mode: ToolOutputMode,
) {
    let summaries = summaries.into_iter().collect::<Vec<_>>();
    let visible = if output_mode == ToolOutputMode::Full {
        summaries.into_iter().map(|entry| entry.summary).collect()
    } else {
        preview_activity_summaries(summaries)
    };
    lines.extend(tool_activity_lines(visible, width));
}

// Exit 1 means no matches only for a sole search with no diagnostics.
fn shell_search_has_no_matches(tool: &ToolCall, activities: &[ToolActivity]) -> bool {
    matches!(activities, [ToolActivity::Search { .. }])
        && tool.status != ToolStatus::Interrupted
        && tool.shell_execution.as_ref().is_some_and(|shell| {
            shell.exit_code == Some(1)
                && shell.output_empty == Some(true)
                && !shell.timed_out
                && shell.status == Some(mimir_tools::RetainedTerminalStatus::Failed)
                && shell.wait_outcome != Some(mimir_tools::ShellWaitOutcome::Cancelled)
        })
}

fn exploration_outcome(tool: &ToolCall, shell_no_matches: bool) -> Option<String> {
    if shell_no_matches {
        return Some("no matches".into());
    }
    if tool.presentation.result_state == mimir_types::ToolResultState::NoMatches {
        return Some(
            tool.presentation
                .summary
                .as_deref()
                .filter(|summary| Some(*summary) != tool.input.pattern.as_deref())
                .filter(|summary| !summary.trim().is_empty())
                .unwrap_or("no matches")
                .to_string(),
        );
    }
    match tool.output_profile.as_ref()? {
        mimir_tools::ToolOutputProfile::FileRead(profile) => {
            let partial = profile.files.iter().any(|file| {
                file.lines_returned > 0
                    && file.end_line.unwrap_or(0)
                        < file
                            .requested_end_line
                            .unwrap_or(file.total_lines)
                            .min(file.total_lines)
            });
            let not_read = tool
                .input
                .file_paths
                .len()
                .saturating_sub(profile.files.len());
            let mut notes = Vec::new();
            if partial {
                notes.push("partial read".to_string());
            }
            if not_read > 0 {
                let noun = if not_read == 1 { "file" } else { "files" };
                notes.push(format!("{not_read} {noun} not read"));
            }
            (!notes.is_empty()).then(|| notes.join("; "))
        }
        mimir_tools::ToolOutputProfile::Retrieval(profile) => {
            let (shown, total) = (profile.shown?, profile.total?);
            // Only a bounded result needs a qualifier, so the preview does not imply completeness.
            (shown < total).then(|| format!("{shown}/{total} shown"))
        }
        mimir_tools::ToolOutputProfile::Generic | mimir_tools::ToolOutputProfile::FileChange(_) => {
            None
        }
    }
}

fn activity_summaries(
    activities: &[ToolActivity],
    status: ToolStatus,
) -> Vec<CategorizedActivitySummary> {
    activities
        .iter()
        .flat_map(|activity| {
            let fetch = matches!(activity, ToolActivity::WebFetch { .. });
            activity
                .summaries()
                .into_iter()
                .map(move |text| CategorizedActivitySummary {
                    summary: ActivitySummary {
                        text,
                        status,
                        outcome: None,
                    },
                    fetch,
                })
        })
        .collect()
}

fn preview_activity_summaries(summaries: Vec<CategorizedActivitySummary>) -> Vec<ActivitySummary> {
    let mut visible = Vec::with_capacity(summaries.len());
    let mut visible_done_fetches = 0usize;
    let mut hidden_done_fetches = 0usize;
    let mut overflow_index = None;

    for entry in summaries {
        let collapsible_fetch = entry.fetch && entry.summary.status == ToolStatus::Done;
        if collapsible_fetch && visible_done_fetches >= FETCH_PREVIEW_MAX_ROWS {
            overflow_index.get_or_insert(visible.len());
            hidden_done_fetches += 1;
            continue;
        }
        if collapsible_fetch {
            visible_done_fetches += 1;
        }
        visible.push(entry.summary);
    }

    if let Some(index) = overflow_index {
        visible.insert(
            index,
            ActivitySummary {
                text: format!(
                    "+ {hidden_done_fetches} more {}",
                    if hidden_done_fetches == 1 {
                        "fetch"
                    } else {
                        "fetches"
                    }
                ),
                status: ToolStatus::Done,
                outcome: None,
            },
        );
    }
    visible
}

fn web_search_preview_lines(
    tool: &ToolCall,
    kind: mimir_tools::ToolDisplayKind,
    output_mode: ToolOutputMode,
    width: u16,
) -> Option<Vec<Line<'static>>> {
    if output_mode != ToolOutputMode::Preview
        || kind != mimir_tools::ToolDisplayKind::Web
        || tool.name == mimir_tools::tool_names::WEB_FETCH
        || tool.input.query.is_none()
        || tool.status != ToolStatus::Done
    {
        return None;
    }

    let output = tool.output()?;
    let count = web_search_result_count(&output);
    if count == 0 {
        return output
            .contains("No results found")
            .then(|| tool_lead_lines("No results found", width));
    }

    let suffix = if count == 1 { "result" } else { "results" };
    Some(tool_lead_lines(&format!("Found {count} {suffix}"), width))
}

fn web_search_result_count(output: &str) -> usize {
    output
        .lines()
        .filter(|line| is_web_search_result_heading(line))
        .count()
}

fn is_web_search_result_heading(line: &str) -> bool {
    let line = line.trim_end();
    let Some((number, rest)) = line.split_once(". ") else {
        return false;
    };

    !number.is_empty()
        && number.chars().all(|character| character.is_ascii_digit())
        && rest.starts_with("**")
}

fn agent_visual_status(tool: &ToolCall, kind: mimir_tools::ToolDisplayKind) -> ToolStatus {
    if kind != mimir_tools::ToolDisplayKind::Agent || tool.status != ToolStatus::Running {
        return tool.status;
    }
    match tool.presentation.subagent.as_ref().map(|run| run.status) {
        Some(mimir_types::SubagentRunStatus::Completed) => ToolStatus::Done,
        Some(mimir_types::SubagentRunStatus::Failed | mimir_types::SubagentRunStatus::Deadline) => {
            ToolStatus::Error
        }
        Some(
            mimir_types::SubagentRunStatus::Stopped | mimir_types::SubagentRunStatus::Interrupted,
        ) => ToolStatus::Interrupted,
        Some(mimir_types::SubagentRunStatus::Queued | mimir_types::SubagentRunStatus::Running)
        | None => tool.status,
    }
}

fn exploration_group_status(tools: &[&ToolCall]) -> ToolStatus {
    if tools.iter().any(|tool| tool.status == ToolStatus::Running) {
        ToolStatus::Running
    } else {
        ToolStatus::Done
    }
}
