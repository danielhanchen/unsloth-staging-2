// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::SubagentRunPresentation;
use ratatui::{
    buffer::CellWidth,
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
};

use crate::{
    app::App,
    config::AgentWidgetMode,
    subagents::runs::{SubagentRunStatus, SubagentSnapshot},
};

use super::{
    text::width::{truncate_to_width, truncate_to_width_with_ellipsis},
    theme::{accent_color, muted_color, text_color},
};

const MAX_WIDGET_HEIGHT: u16 = 8;
const MIN_TERMINAL_HEIGHT: u16 = 12;
const RESERVED_NON_WIDGET_HEIGHT: u16 = 9;
const MIN_AGENT_LABEL_WIDTH: usize = 6;
const COMFORTABLE_AGENT_LABEL_WIDTH: usize = 32;
const MIN_TRUNCATED_METRICS_WIDTH: usize = 12;

#[derive(Debug, Clone)]
pub(super) struct PreparedAgentsWidget {
    snapshots: Vec<SubagentSnapshot>,
    height: u16,
}

impl PreparedAgentsWidget {
    pub(super) const fn height(&self) -> u16 {
        self.height
    }

    pub(super) fn scene_lines(&self, width: u16) -> Vec<Line<'static>> {
        snapshot_lines(&self.snapshots, width, self.height)
    }

    pub(super) fn pending_markers(&self) -> Vec<(String, u16, u16)> {
        let snapshots = self.snapshots.iter().collect::<Vec<_>>();
        visible_snapshots(&snapshots, self.height)
            .iter()
            .enumerate()
            .filter(|(_, snapshot)| snapshot.status == SubagentRunStatus::Running)
            .map(|(index, snapshot)| {
                (
                    snapshot.id.clone(),
                    u16::try_from(index).expect("bounded widget row") + 1,
                    3,
                )
            })
            .collect()
    }
}

pub(super) fn prepare(app: &App, terminal: Rect) -> Option<PreparedAgentsWidget> {
    if !widget_surface_available(app, terminal) {
        return None;
    }
    let snapshots = visible_widget_snapshots(app);
    let references = snapshots.iter().collect::<Vec<_>>();
    let height = widget_height(&references, terminal.height)?;
    Some(PreparedAgentsWidget { snapshots, height })
}

fn snapshot_lines(snapshots: &[SubagentSnapshot], width: u16, height: u16) -> Vec<Line<'static>> {
    let snapshots = snapshots.iter().collect::<Vec<_>>();
    let visible = visible_snapshots(&snapshots, height);
    let queued = snapshots
        .iter()
        .filter(|snapshot| snapshot.status == SubagentRunStatus::Queued)
        .count();
    let visible_running = visible
        .iter()
        .filter(|snapshot| snapshot.status == SubagentRunStatus::Running)
        .count();
    let hidden_running = snapshots
        .iter()
        .filter(|snapshot| snapshot.status == SubagentRunStatus::Running)
        .count()
        .saturating_sub(visible_running);
    let has_tail = queued > 0 || hidden_running > 0;

    let width = usize::from(width);
    let mut lines = vec![Line::from(Span::styled(
        truncate_to_width("● Agents", width),
        Style::default()
            .fg(accent_color())
            .add_modifier(Modifier::BOLD),
    ))];
    let visible_len = visible.len();
    for (index, snapshot) in visible.into_iter().enumerate() {
        let has_following_item = index + 1 < visible_len || has_tail;
        let connector = if has_following_item {
            "├─"
        } else {
            "└─"
        };
        lines.push(run_summary_line(snapshot, connector, width));
    }
    if has_tail && lines.len() < usize::from(height) {
        let summary = tail_summary(hidden_running, queued);
        let connector = "└─ ";
        let connector_width = usize::from(connector.cell_width());
        if connector_width >= width {
            lines.push(Line::from(Span::styled(
                truncate_to_width(connector, width),
                Style::default().fg(accent_color()),
            )));
        } else {
            lines.push(Line::from(vec![
                Span::styled(connector, Style::default().fg(accent_color())),
                Span::styled(
                    truncate_to_width_with_ellipsis(
                        &summary,
                        width.saturating_sub(connector_width),
                    ),
                    Style::default().fg(muted_color()),
                ),
            ]));
        }
    }
    lines
}

fn widget_height(snapshots: &[&SubagentSnapshot], terminal_height: u16) -> Option<u16> {
    let running = snapshots
        .iter()
        .filter(|snapshot| snapshot.status == SubagentRunStatus::Running)
        .count();
    let queued = snapshots
        .iter()
        .filter(|snapshot| snapshot.status == SubagentRunStatus::Queued)
        .count();
    if running == 0 && queued == 0 {
        return None;
    }
    let desired_rows = 1usize
        .saturating_add(running)
        .saturating_add(usize::from(queued > 0));
    let available_height = terminal_height
        .saturating_sub(RESERVED_NON_WIDGET_HEIGHT)
        .min(MAX_WIDGET_HEIGHT);
    Some(
        u16::try_from(desired_rows)
            .unwrap_or(MAX_WIDGET_HEIGHT)
            .min(available_height),
    )
}

fn visible_snapshots<'a>(
    snapshots: &[&'a SubagentSnapshot],
    height: u16,
) -> Vec<&'a SubagentSnapshot> {
    let queued = snapshots
        .iter()
        .filter(|snapshot| snapshot.status == SubagentRunStatus::Queued)
        .count();
    let displayable = snapshots
        .iter()
        .copied()
        .filter(|snapshot| snapshot.status == SubagentRunStatus::Running)
        .collect::<Vec<_>>();
    let available_content_rows = usize::from(height.saturating_sub(1));
    let required_rows = displayable.len();
    let needs_tail = queued > 0 || required_rows > available_content_rows;
    let content_capacity = available_content_rows.saturating_sub(usize::from(needs_tail));
    let mut used_rows = 0usize;
    displayable
        .into_iter()
        .filter(|_| {
            let rows = 1;
            if used_rows.saturating_add(rows) > content_capacity {
                return false;
            }
            used_rows = used_rows.saturating_add(rows);
            true
        })
        .collect()
}

fn visible_widget_snapshots(app: &App) -> Vec<SubagentSnapshot> {
    let Some(scope) = widget_scope(app.subagent_widget_mode()) else {
        return Vec::new();
    };
    app.subagents()
        .live_snapshots(scope, std::time::Duration::ZERO)
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct WidgetVisibility {
    visible_ids: Vec<String>,
    pub(crate) animation_active: bool,
}

impl WidgetVisibility {
    pub(crate) fn shows(&self, run_id: &str) -> bool {
        self.visible_ids.iter().any(|visible| visible == run_id)
    }
}

pub(crate) fn tick_snapshots(
    app: &App,
    terminal: Option<Rect>,
) -> (Vec<SubagentSnapshot>, WidgetVisibility) {
    use crate::subagents::runs::SubagentRunScope;

    let widget_terminal = terminal.filter(|terminal| widget_surface_available(app, *terminal));
    // Inline tools need a snapshot even when the widget is hidden, or parallel siblings keep a stale running row.
    let snapshot_retention = std::time::Duration::from_secs(2);
    let result = app
        .subagents()
        .live_snapshots(SubagentRunScope::All, snapshot_retention);
    let visible_ids = widget_terminal
        .map(|_| app.state.view.visible_subagent_ids.clone())
        .unwrap_or_default();
    (
        result,
        WidgetVisibility {
            animation_active: !visible_ids.is_empty(),
            visible_ids,
        },
    )
}

fn widget_scope(mode: AgentWidgetMode) -> Option<crate::subagents::runs::SubagentRunScope> {
    use crate::subagents::runs::SubagentRunScope;

    match mode {
        AgentWidgetMode::Background => Some(SubagentRunScope::Background),
        AgentWidgetMode::Off => None,
    }
}

pub(crate) fn widget_surface_available(app: &App, terminal: Rect) -> bool {
    terminal.height >= MIN_TERMINAL_HEIGHT
        && terminal.width > 2
        && app.subagent_widget_mode() != AgentWidgetMode::Off
        && app
            .tui_broker()
            .native_region_visible(mimir_plugin::HostRegion::Subagents)
        && !app.state.mentions.is_active()
        && !app.state.view.overlay.is_open()
}

pub(crate) fn spinner_frame(elapsed: std::time::Duration) -> char {
    const FRAMES: [char; 8] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧'];
    let frame =
        (elapsed.as_nanos() / crate::app::VISUAL_FRAME_INTERVAL.as_nanos()) % FRAMES.len() as u128;
    FRAMES[frame as usize]
}

fn run_summary_line(snapshot: &SubagentSnapshot, connector: &str, width: usize) -> Line<'static> {
    let prefix = format!("{connector} ⠋ ");
    let prefix_width = usize::from(prefix.as_str().cell_width());
    if prefix_width >= width {
        return Line::from(Span::styled(
            truncate_to_width(&prefix, width),
            Style::default().fg(accent_color()),
        ));
    }

    let separator = " · ";
    let separator_width = usize::from(separator.cell_width());
    let metrics = metrics_for_width(snapshot, width, prefix_width, separator_width);
    let metrics_width = metrics
        .as_ref()
        .map_or(0, |value| usize::from(value.as_str().cell_width()));
    let label_width = width
        .saturating_sub(prefix_width)
        .saturating_sub(metrics_width)
        .saturating_sub(if metrics.is_some() {
            separator_width
        } else {
            0
        });

    let mut spans = vec![Span::styled(prefix, Style::default().fg(accent_color()))];
    spans.extend(agent_label_spans(snapshot, label_width));
    if let Some(metrics) = metrics {
        spans.push(Span::styled(separator, Style::default().fg(muted_color())));
        spans.push(Span::styled(metrics, Style::default().fg(muted_color())));
    }
    Line::from(spans)
}

fn metrics_for_width(
    snapshot: &SubagentSnapshot,
    total_width: usize,
    prefix_width: usize,
    separator_width: usize,
) -> Option<String> {
    let label_width = if total_width >= 64 {
        COMFORTABLE_AGENT_LABEL_WIDTH
    } else {
        MIN_AGENT_LABEL_WIDTH
    };
    let candidates = metric_candidates(snapshot);
    if let Some(candidate) = candidates.into_iter().find(|candidate| {
        prefix_width
            .saturating_add(label_width)
            .saturating_add(separator_width)
            .saturating_add(usize::from(candidate.as_str().cell_width()))
            <= total_width
    }) {
        return Some(candidate);
    }

    let available = total_width
        .saturating_sub(prefix_width)
        .saturating_sub(label_width)
        .saturating_sub(separator_width);
    if available < MIN_TRUNCATED_METRICS_WIDTH {
        return None;
    }
    Some(truncate_to_width_with_ellipsis(
        &minimal_metrics(snapshot),
        available,
    ))
}

fn metric_candidates(snapshot: &SubagentSnapshot) -> [String; 3] {
    presentation_metric_candidates(&snapshot.presentation())
}

fn minimal_metrics(snapshot: &SubagentSnapshot) -> String {
    presentation_metric_candidates(&snapshot.presentation())[2].clone()
}

pub(crate) fn presentation_metric_candidates(run: &SubagentRunPresentation) -> [String; 3] {
    let remaining = remaining_label(run);
    let compactions = if run.compactions == 0 {
        String::new()
    } else {
        format!(" · ⇊{}", run.compactions)
    };
    let context = run
        .context_percent
        .map_or_else(|| "ctx —".to_string(), |percent| format!("ctx {percent}%"));
    let full = format!(
        "{remaining} · {} tools · {} token ({context}{compactions})",
        run.tool_uses,
        compact_count(run.tokens)
    );
    let compact = format!(
        "{remaining} · {} tools · {} · {context}",
        run.tool_uses,
        compact_count(run.tokens)
    );
    let minimal = format!("{remaining} · {}", compact_count(run.tokens));
    [full, compact, minimal]
}

pub(crate) fn time_progress_label(run: &SubagentRunPresentation) -> String {
    let remaining = remaining_label(run);
    if run.phase.is_empty() {
        remaining
    } else {
        format!("{} · {remaining}", run.phase)
    }
}

fn remaining_label(run: &SubagentRunPresentation) -> String {
    if let Some(remaining_ms) = run.remaining_ms {
        let remaining =
            crate::duration::format_live_duration(std::time::Duration::from_millis(remaining_ms));
        format!("{remaining} left")
    } else {
        let elapsed =
            crate::duration::format_live_duration(std::time::Duration::from_millis(run.elapsed_ms));
        format!("{elapsed} elapsed")
    }
}

fn agent_label_spans(snapshot: &SubagentSnapshot, width: usize) -> Vec<Span<'static>> {
    if width == 0 {
        return Vec::new();
    }
    let description = single_line(&snapshot.description);
    let label = if description.is_empty() {
        "Assignment"
    } else {
        &description
    };
    vec![Span::styled(
        truncate_to_width_with_ellipsis(label, width),
        Style::default().fg(text_color()),
    )]
}

fn tail_summary(hidden_running: usize, queued: usize) -> String {
    let mut parts = Vec::new();
    if hidden_running > 0 {
        parts.push(format!("{hidden_running} more running"));
    }
    if queued > 0 {
        parts.push(format!("{queued} queued"));
    }
    parts.join(" · ")
}

pub(crate) fn inline_progress(
    snapshot: &SubagentSnapshot,
    terminal_output: Option<&str>,
) -> String {
    if let Some(output) = terminal_output.filter(|output| !output.trim().is_empty()) {
        return output.to_string();
    }
    let activity = single_line(&snapshot.activity);
    if activity.is_empty() {
        return String::new();
    }
    let activity = activity.trim_end_matches(['.', '…']);
    format!("{activity}…")
}

pub(crate) fn single_line(value: &str) -> String {
    value.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub(crate) fn display_agent_name(name: &str) -> String {
    let normalized = single_line(name);
    let mut characters = normalized.chars();
    characters.next().map_or_else(
        || "Agent".to_string(),
        |first| first.to_uppercase().chain(characters).collect(),
    )
}

pub(crate) fn compact_count(value: u64) -> String {
    if value >= 1_000_000 {
        compact_decimal(value, 1_000_000, "m")
    } else if value >= 1_000 {
        compact_decimal(value, 1_000, "k")
    } else {
        value.to_string()
    }
}

fn compact_decimal(value: u64, unit: u64, suffix: &str) -> String {
    let tenths = ((u128::from(value) * 10) + (u128::from(unit) / 2)) / u128::from(unit);
    format!(
        "{}.{tenths_digit}{suffix}",
        tenths / 10,
        tenths_digit = tenths % 10
    )
}
