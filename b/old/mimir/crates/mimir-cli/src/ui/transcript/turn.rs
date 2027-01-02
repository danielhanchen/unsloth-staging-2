// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::ui::hyperlink::LinkedLine;
use mimir_types::proposed_plan;
use std::{collections::HashMap, sync::Arc, time::Duration};

use crate::state::{ToolStatus, Turn, TurnPart, TurnRole};
use ratatui::text::{Line, Span};

use super::{
    super::theme,
    RenderedSegment,
    cell::{
        StreamingAssistantMessageCache, ThinkingState, TranscriptCell,
        active_thinking_header_lines, user_message_lines,
    },
    compaction::compaction_lines,
    tool::{
        ToolOutputMode, grouped_exploration_lines, grouped_row_lines, grouped_subagent_lines,
        tool_is_groupable_exploration, tool_is_groupable_subagent, tool_is_hidden, tool_lines,
    },
};

fn parts_output_mode(parts: &[TurnPart], mode: ToolOutputMode) -> Option<ToolOutputMode> {
    parts
        .iter()
        .any(|part| {
            matches!(
                part,
                TurnPart::Tool(_)
                    | TurnPart::Checkpoint(_)
                    | TurnPart::SubagentNotice(_)
                    | TurnPart::PluginNotices(_)
            )
        })
        .then_some(mode)
}

#[derive(Debug, Default, Clone)]
pub(super) struct PartsRenderCache {
    assistant_markdown: StreamingAssistantMessageCache,
    plan_stages: super::plan_card::StageRows,
    configuration: Option<(u16, ToolOutputMode, bool, u64)>,
    // Text blocks key on `None` and serve both modes; tool-like blocks key on their mode.
    blocks: HashMap<(usize, Option<ToolOutputMode>), CachedBlock>,
}

#[derive(Debug, Clone)]
struct CachedBlock {
    source: Vec<TurnPart>,
    segments: Vec<RenderedSegment>,
}

impl PartsRenderCache {
    pub(super) fn prepare(
        &mut self,
        width: u16,
        mode: ToolOutputMode,
        details: bool,
        count: usize,
    ) {
        let configuration = (width, mode, details, theme::theme_revision());
        if self
            .configuration
            .is_some_and(|(old_width, _, old_details, old_theme)| {
                (old_width, old_details, old_theme) != (width, details, configuration.3)
            })
        {
            self.blocks.clear();
            self.plan_stages = super::plan_card::StageRows::default();
        }
        self.configuration = Some(configuration);
        self.blocks.retain(|(index, _), _| *index < count);
    }

    pub(super) fn release(&mut self, mode: ToolOutputMode) {
        self.blocks.retain(|(_, cached), _| *cached != Some(mode));
    }

    fn key(&self, index: usize, source: &[TurnPart]) -> (usize, Option<ToolOutputMode>) {
        let mode = self
            .configuration
            .map_or(ToolOutputMode::Preview, |(_, mode, _, _)| mode);
        (index, parts_output_mode(source, mode))
    }

    fn get(&self, index: usize, source: &[TurnPart]) -> Option<Vec<RenderedSegment>> {
        self.blocks
            .get(&self.key(index, source))
            .filter(|block| block.source == source)
            .map(|block| block.segments.clone())
    }

    fn insert(&mut self, index: usize, source: &[TurnPart], segments: &[RenderedSegment]) {
        let key = self.key(index, source);
        self.blocks.insert(
            key,
            CachedBlock {
                source: source.to_vec(),
                segments: segments.to_vec(),
            },
        );
    }
}

#[cfg(test)]
pub(super) fn turn_lines(turn: &Turn, width: u16) -> Vec<Line<'static>> {
    turn_lines_with_mode(turn, width, ToolOutputMode::Preview)
}

#[cfg(test)]
pub(super) fn turn_lines_with_mode(
    turn: &Turn,
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    render_turn(turn, width, output_mode, false).lines.to_vec()
}

#[cfg(test)]
fn render_turn(
    turn: &Turn,
    width: u16,
    output_mode: ToolOutputMode,
    details: bool,
) -> RenderedSegment {
    combine_segments(render_turn_segments(
        turn,
        width,
        output_mode,
        details,
        None,
    ))
}

pub(super) fn render_turn_segments(
    turn: &Turn,
    width: u16,
    output_mode: ToolOutputMode,
    details: bool,
    mut cache: Option<&mut PartsRenderCache>,
) -> Vec<RenderedSegment> {
    match turn.role {
        TurnRole::User => {
            if let Some(cache) = cache.as_deref_mut() {
                cache.prepare(width, output_mode, details, turn.parts.len());
                if let Some(segments) = cache.get(0, &turn.parts) {
                    return segments;
                }
            }
            let segments = vec![user_turn_lines(turn, width).into()];
            if let Some(cache) = cache {
                cache.insert(0, &turn.parts, &segments);
            }
            segments
        }
        TurnRole::Assistant => {
            render_part_segments(
                &turn.parts,
                width,
                output_mode,
                details,
                ThinkingState::Complete,
                cache,
            )
            .0
        }
        TurnRole::System => system_turn_segments(turn, width, output_mode, details, cache),
    }
}

fn combine_segments(segments: Vec<RenderedSegment>) -> RenderedSegment {
    let mut lines = Vec::new();
    let mut pending_headers = Vec::new();
    let mut annotations = Vec::new();
    for segment in segments {
        pending_headers.extend(segment.pending_headers.iter().map(|row| lines.len() + row));
        annotations.extend(segment.annotations.iter().cloned().map(|mut link| {
            link.row += lines.len();
            link
        }));
        lines.extend(segment.lines.iter().cloned());
    }
    RenderedSegment {
        lines: lines.into(),
        pending_headers,
        annotations: annotations.into(),
    }
}

fn user_turn_lines(turn: &Turn, width: u16) -> Vec<LinkedLine> {
    let mut lines = Vec::new();
    for (index, part) in turn.parts.iter().enumerate() {
        match part {
            TurnPart::Text(content) => {
                lines.extend(user_message_lines(content, width));
            }
            TurnPart::Shell(transcript) => {
                lines.extend(TranscriptCell::Shell { transcript }.display_lines(width));
            }
            TurnPart::Thinking(_)
            | TurnPart::Tool(_)
            | TurnPart::Plan(_)
            | TurnPart::WorkDuration(_)
            | TurnPart::SubagentNotice(_)
            | TurnPart::PluginSnapshot(_)
            | TurnPart::PluginNotices(_)
            | TurnPart::BranchSummary(_)
            | TurnPart::Keymaps
            | TurnPart::Checkpoint(_) => {}
        }
        if index + 1 < turn.parts.len() {
            lines.push(LinkedLine::default());
        }
    }
    lines
}

fn system_turn_segments(
    turn: &Turn,
    width: u16,
    output_mode: ToolOutputMode,
    details: bool,
    mut cache: Option<&mut PartsRenderCache>,
) -> Vec<RenderedSegment> {
    if let Some(cache) = cache.as_deref_mut() {
        cache.prepare(width, output_mode, details, turn.parts.len());
    }
    let mut segments = Vec::new();
    let mut rendered_part = false;
    let mut index = 0;
    while let Some(part) = turn.parts.get(index) {
        let group = completion_group_at(&turn.parts, index);
        let next = group.as_ref().map_or(index + 1, |(_, next)| *next);
        let source = &turn.parts[index..next];
        if let Some(cached) = cache.as_deref().and_then(|cache| cache.get(index, source)) {
            push_part_segments(&mut segments, &mut rendered_part, cached);
            index = next;
            continue;
        }
        let segment = if let Some((notices, _)) = group {
            super::subagent_notice::completion_lines(&notices, width, output_mode)
        } else {
            match part {
                TurnPart::Keymaps => super::keymaps::lines(width).into(),
                TurnPart::Text(content) => TranscriptCell::System {
                    content: content.content(),
                }
                .display_lines(width)
                .into(),
                TurnPart::Checkpoint(notice) => {
                    compaction_lines(notice, output_mode, details).into()
                }
                TurnPart::SubagentNotice(notice) => {
                    super::subagent_notice::notice_lines(notice, width, output_mode)
                }
                TurnPart::BranchSummary(content) => TranscriptCell::BranchSummary { content }
                    .display_lines(width)
                    .into(),
                TurnPart::PluginNotices(notices) => plugin_notice_lines(
                    notices,
                    width,
                    output_mode == ToolOutputMode::Full || details,
                ),
                _ => {
                    index = next;
                    continue;
                }
            }
        };
        if let Some(cache) = cache.as_deref_mut() {
            cache.insert(index, source, std::slice::from_ref(&segment));
        }
        push_rendered_part(&mut segments, &mut rendered_part, segment);
        index = next;
    }
    segments
}

#[cfg(test)]
pub(super) fn render_parts(
    parts: &[TurnPart],
    width: u16,
    output_mode: ToolOutputMode,
    thinking_state: ThinkingState,
) -> Vec<Line<'static>> {
    render_parts_with_details(parts, width, output_mode, false, thinking_state)
}

#[cfg(test)]
pub(super) fn render_parts_with_details(
    parts: &[TurnPart],
    width: u16,
    output_mode: ToolOutputMode,
    details: bool,
    thinking_state: ThinkingState,
) -> Vec<Line<'static>> {
    combine_segments(
        render_part_segments(parts, width, output_mode, details, thinking_state, None).0,
    )
    .lines
    .to_vec()
}

pub(super) fn render_live_parts_segments_with_cache(
    parts: &[TurnPart],
    width: u16,
    output_mode: ToolOutputMode,
    details: bool,
    thinking_state: ThinkingState,
    live_cache: &mut PartsRenderCache,
) -> (Vec<RenderedSegment>, Option<usize>) {
    render_part_segments(
        parts,
        width,
        output_mode,
        details,
        thinking_state,
        Some(live_cache),
    )
}

fn foreground_part_index(parts: &[TurnPart]) -> Option<usize> {
    parts
        .iter()
        .rposition(|part| !matches!(part, TurnPart::SubagentNotice(_)))
}

pub(super) fn render_active_thinking_segment(
    parts: &[TurnPart],
    width: u16,
) -> Option<Arc<[Line<'static>]>> {
    let TurnPart::Thinking(thinking) = &parts[foreground_part_index(parts)?] else {
        return None;
    };
    thinking.is_active().then(|| {
        Arc::from(active_thinking_header_lines(
            width,
            thinking.display_elapsed_secs(),
            thinking.animation_tick(),
        ))
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "the exhaustive part dispatch keeps cache reuse and layout ordering together"
)]
fn render_part_segments(
    parts: &[TurnPart],
    width: u16,
    output_mode: ToolOutputMode,
    details: bool,
    thinking_state: ThinkingState,
    mut live_cache: Option<&mut PartsRenderCache>,
) -> (Vec<RenderedSegment>, Option<usize>) {
    let mut segments = Vec::new();
    if let Some(cache) = live_cache.as_deref_mut() {
        cache.prepare(width, output_mode, details, parts.len());
    }

    let foreground_index = foreground_part_index(parts);
    let mut active_thinking_segment = None;
    let mut rendered_part = false;
    let mut folded_thought_ms = None;
    let mut index = 0usize;
    while let Some(part) = parts.get(index) {
        match part {
            TurnPart::Tool(tool) if tool_is_hidden(tool, output_mode, details) => {
                index += 1;
                continue;
            }
            TurnPart::Thinking(thinking)
                if !details && !thinking.is_active() && !thinking.is_negligible() =>
            {
                match thought_placement(parts, index, output_mode, details) {
                    ThoughtPlacement::Folded => {
                        *folded_thought_ms.get_or_insert(0) += thinking.duration_ms();
                        index += 1;
                        continue;
                    }
                    ThoughtPlacement::Hidden => {
                        index += 1;
                        continue;
                    }
                    ThoughtPlacement::Row => {}
                }
            }
            _ => {}
        }
        let is_tool = matches!(part, TurnPart::Tool(_));
        if !is_tool && let Some(duration_ms) = folded_thought_ms.take() {
            // The tool rows it preceded rendered nothing; keep the thought visible.
            push_rendered_part(
                &mut segments,
                &mut rendered_part,
                thought_row(duration_ms, width),
            );
        }
        if let Some((rendered, next)) = render_group_at(
            parts,
            index,
            width,
            output_mode,
            details,
            live_cache.as_deref_mut(),
        ) {
            let mut rendered = [rendered];
            fold_thought(&mut rendered, &mut folded_thought_ms, width);
            let [rendered] = rendered;
            push_rendered_part(&mut segments, &mut rendered_part, rendered);
            index = next;
            continue;
        }

        let is_foreground_part = Some(index) == foreground_index;
        let render_active_text = matches!(thinking_state, ThinkingState::Streaming)
            && matches!(part, TurnPart::Text(_))
            && is_foreground_part;
        let render_active_thinking = matches!(thinking_state, ThinkingState::Streaming)
            && matches!(part, TurnPart::Thinking(thinking) if thinking.is_active())
            && is_foreground_part;
        // Active markdown and thinking have their own incremental/time-dependent rendering.
        let cacheable = !render_active_text
            && !matches!(part, TurnPart::Thinking(thinking) if thinking.is_active());
        let source = std::slice::from_ref(part);
        let cached = cacheable
            .then(|| {
                live_cache
                    .as_deref()
                    .and_then(|cache| cache.get(index, source))
            })
            .flatten();
        let mut part_segments = if let Some(cached) = cached {
            cached
        } else {
            let part_segments = match part {
                TurnPart::Text(content) if render_active_text => {
                    let content = proposed_plan::without_partial_tag(content.content());
                    if has_plan_block(content) {
                        let stages = live_cache
                            .as_deref_mut()
                            .map(|cache| &mut cache.plan_stages);
                        plan_text_segments(content, width, stages)
                    } else {
                        let cell = TranscriptCell::Assistant { content };
                        match live_cache.as_deref_mut() {
                            Some(cache) => cell.display_line_segments_streaming(
                                width,
                                &mut cache.assistant_markdown,
                            ),
                            None => vec![RenderedSegment::from(cell.display_lines(width))],
                        }
                    }
                }
                TurnPart::Text(content) if has_plan_block(content.content()) => {
                    plan_text_segments(content.content(), width, None)
                }
                TurnPart::Text(content) => vec![RenderedSegment::from(
                    TranscriptCell::Assistant {
                        content: content.content(),
                    }
                    .display_lines(width),
                )],
                // Live parts are dropped at commit; do not flash them meanwhile.
                TurnPart::Thinking(thinking) if thinking.is_negligible() => Vec::new(),
                TurnPart::Thinking(thinking) if render_active_thinking => active_thinking_segments(
                    &thinking.content,
                    details,
                    thinking.display_elapsed_secs(),
                    thinking.animation_tick(),
                    width,
                ),
                TurnPart::Thinking(thinking) => {
                    vec![RenderedSegment::from(thinking_lines(
                        &thinking.content,
                        thinking.is_active(),
                        details,
                        thinking.display_elapsed_secs(),
                        thinking.animation_tick(),
                        width,
                    ))]
                }
                TurnPart::SubagentNotice(notice) => vec![super::subagent_notice::notice_lines(
                    notice,
                    width,
                    output_mode,
                )],
                TurnPart::PluginSnapshot(snapshot) => vec![RenderedSegment::from(
                    TranscriptCell::PluginSnapshot { snapshot }.display_lines(width),
                )],
                TurnPart::Tool(tool) => vec![tool_lines(tool, width, output_mode)],
                TurnPart::Plan(card) => {
                    vec![RenderedSegment::from(super::plan_card::plan_card_lines(
                        card,
                        width,
                        &mut super::plan_card::StageRows::default(),
                    ))]
                }
                TurnPart::WorkDuration(duration) => {
                    vec![RenderedSegment::from(work_duration_lines(*duration, width))]
                }
                TurnPart::Shell(_)
                | TurnPart::Checkpoint(_)
                | TurnPart::BranchSummary(_)
                | TurnPart::Keymaps
                | TurnPart::PluginNotices(_) => Vec::new(),
            };
            if cacheable && let Some(cache) = live_cache.as_deref_mut() {
                cache.insert(index, source, &part_segments);
            }
            part_segments
        };
        if is_tool {
            fold_thought(&mut part_segments, &mut folded_thought_ms, width);
        }
        if part_segments_have_lines(&part_segments) {
            let part_start = push_part_segments(&mut segments, &mut rendered_part, part_segments);
            if render_active_thinking {
                active_thinking_segment = part_start;
            }
        }
        index = index.saturating_add(1);
    }
    if let Some(duration_ms) = folded_thought_ms {
        push_rendered_part(
            &mut segments,
            &mut rendered_part,
            thought_row(duration_ms, width),
        );
    }
    (segments, active_thinking_segment)
}

enum ThoughtPlacement {
    Row,
    Folded,
    Hidden,
}

/// Collapsed finished thinking joins the next visible tool row or hides with quiet calls; else keeps a row.
fn thought_placement(
    parts: &[TurnPart],
    index: usize,
    output_mode: ToolOutputMode,
    details: bool,
) -> ThoughtPlacement {
    let mut precedes_hidden = false;
    for part in &parts[index + 1..] {
        match part {
            TurnPart::Tool(tool) if tool_is_hidden(tool, output_mode, details) => {
                precedes_hidden = true;
            }
            TurnPart::Tool(_) => return ThoughtPlacement::Folded,
            TurnPart::Thinking(thinking) if !thinking.is_active() => {}
            _ => break,
        }
    }
    if precedes_hidden {
        ThoughtPlacement::Hidden
    } else {
        ThoughtPlacement::Row
    }
}

fn thought_row(duration_ms: u64, width: u16) -> RenderedSegment {
    thinking_lines("", false, false, duration_ms / 1_000, 0, width).into()
}

fn fold_thought(segments: &mut [RenderedSegment], folded_ms: &mut Option<u64>, width: u16) {
    let Some(segment) = segments
        .iter_mut()
        .find(|segment| !segment.lines.is_empty())
    else {
        return;
    };
    let Some(duration_ms) = folded_ms.take() else {
        return;
    };
    let label = format!(
        "∴︎ {}",
        crate::duration::format_duration(Duration::from_secs(duration_ms / 1_000))
    );
    let mut lines = segment.lines.to_vec();
    let first = &mut lines[0];
    let gap = usize::from(width).saturating_sub(first.width() + Span::raw(&label).width());
    if gap == 0 {
        return;
    }
    first.spans.push(Span::raw(" ".repeat(gap)));
    first.spans.push(Span::styled(label, theme::muted_style()));
    segment.lines = lines.into();
}

fn active_thinking_segments(
    content: &str,
    expanded: bool,
    elapsed_secs: u64,
    animation_tick: u64,
    width: u16,
) -> Vec<RenderedSegment> {
    let header = active_thinking_header_lines(width, elapsed_secs, animation_tick);
    let mut lines = thinking_lines(content, true, expanded, elapsed_secs, animation_tick, width);
    let body = lines.split_off(header.len().min(lines.len()));
    let mut segments = vec![RenderedSegment::from(header)];
    if !body.is_empty() {
        segments.push(RenderedSegment::from(body));
    }
    segments
}

fn thinking_lines(
    content: &str,
    is_active: bool,
    expanded: bool,
    elapsed_secs: u64,
    animation_tick: u64,
    width: u16,
) -> Vec<LinkedLine> {
    TranscriptCell::Thinking {
        content,
        state: if is_active {
            ThinkingState::Streaming
        } else {
            ThinkingState::Complete
        },
        expanded,
        elapsed_secs,
        animation_tick,
    }
    .display_lines(width)
}

/// Bodies stay model-only; notices that did not wake the session are quiet.
fn plugin_notice_lines(
    notices: &[crate::state::PluginNoticeRow],
    width: u16,
    show_quiet: bool,
) -> RenderedSegment {
    use crate::ui::{subagents::single_line, text::width::truncate_to_width};
    let mut rows = Vec::<(&crate::state::PluginNoticeRow, Vec<String>)>::new();
    for notice in notices.iter().filter(|notice| notice.wake || show_quiet) {
        let title = single_line(&notice.title);
        match rows
            .iter_mut()
            .find(|(first, _)| first.plugin == notice.plugin)
        {
            Some((_, titles)) => titles.push(title),
            None => rows.push((notice, vec![title])),
        }
    }
    rows.into_iter()
        .map(|(notice, titles)| {
            let name = if notice.name.trim().is_empty() {
                &notice.plugin
            } else {
                &notice.name
            };
            LinkedLine::from(Line::from(vec![
                Span::styled(
                    truncate_to_width("◇ ", usize::from(width)),
                    theme::system_marker_style(),
                ),
                Span::styled(
                    truncate_to_width(
                        &format!("{} · {}", single_line(name), titles.join(" · ")),
                        usize::from(width.saturating_sub(2)),
                    ),
                    theme::muted_style(),
                ),
            ]))
        })
        .collect::<Vec<_>>()
        .into()
}

fn has_plan_block(content: &str) -> bool {
    content.contains(proposed_plan::OPEN_TAG)
}

/// `stages` keeps rows of finished stages, so each frame renders only the one still streaming.
fn plan_text_segments(
    content: &str,
    width: u16,
    stages: Option<&mut super::plan_card::StageRows>,
) -> Vec<RenderedSegment> {
    let parts = crate::state::split_plan_blocks(vec![TurnPart::Text(content.to_string().into())]);
    let mut fresh = super::plan_card::StageRows::default();
    let stages = stages.unwrap_or(&mut fresh);
    let mut segments = Vec::new();
    for part in &parts {
        let lines = match part {
            TurnPart::Text(text) => TranscriptCell::Assistant {
                content: text.content(),
            }
            .display_lines(width),
            TurnPart::Plan(card) => super::plan_card::plan_card_lines(card, width, stages),
            _ => Vec::new(),
        };
        if lines.is_empty() {
            continue;
        }
        push_segment_gap_if_needed(&mut segments);
        segments.push(RenderedSegment::from(lines));
    }
    segments
}

fn push_rendered_part(
    segments: &mut Vec<RenderedSegment>,
    rendered_part: &mut bool,
    segment: RenderedSegment,
) {
    if !segment.lines.is_empty() {
        push_part_segments(segments, rendered_part, vec![segment]);
    }
}

fn push_part_segments(
    segments: &mut Vec<RenderedSegment>,
    rendered_part: &mut bool,
    part_segments: Vec<RenderedSegment>,
) -> Option<usize> {
    if *rendered_part {
        push_segment_gap_if_needed(segments);
    }
    let start = segments.len();
    segments.extend(
        part_segments
            .into_iter()
            .filter(|segment| !segment.lines.is_empty()),
    );
    if segments.len() == start {
        return None;
    }
    *rendered_part = true;
    Some(start)
}

fn push_segment_gap_if_needed(segments: &mut Vec<RenderedSegment>) {
    if segments
        .last()
        .and_then(|segment| segment.lines.last())
        .is_some_and(|line| !line.spans.is_empty())
    {
        segments.push(RenderedSegment::from(vec![Line::default()]));
    }
}

fn part_segments_have_lines(segments: &[RenderedSegment]) -> bool {
    segments.iter().any(|segment| !segment.lines.is_empty())
}

fn render_group_at(
    parts: &[TurnPart],
    index: usize,
    width: u16,
    output_mode: ToolOutputMode,
    details: bool,
    cache: Option<&mut PartsRenderCache>,
) -> Option<(RenderedSegment, usize)> {
    if let Some((tools, next)) = super::tool::retained::group_at(parts, index) {
        return Some((
            cached_group(cache, index, &parts[index..next], || {
                super::tool::shell_lines(&tools, width, output_mode)
            }),
            next,
        ));
    }

    if let Some((notices, next)) = completion_group_at(parts, index) {
        return Some((
            cached_group(cache, index, &parts[index..next], || {
                super::subagent_notice::completion_lines(&notices, width, output_mode)
            }),
            next,
        ));
    }
    if output_mode == ToolOutputMode::Preview
        && let Some((tools, next)) = row_group_at(parts, index, details)
    {
        return Some((
            cached_group(cache, index, &parts[index..next], || {
                separated(grouped_row_lines(&tools, width))
            }),
            next,
        ));
    }
    if let Some((tools, next)) = subagent_group_at(parts, index) {
        return Some((
            cached_group(cache, index, &parts[index..next], || {
                grouped_subagent_lines(&tools, width, output_mode)
            }),
            next,
        ));
    }
    exploration_group_at(parts, index).map(|(tools, next)| {
        (
            cached_group(cache, index, &parts[index..next], || {
                grouped_exploration_lines(&tools, width, output_mode)
            }),
            next,
        )
    })
}

fn cached_group(
    cache: Option<&mut PartsRenderCache>,
    index: usize,
    source: &[TurnPart],
    render: impl FnOnce() -> RenderedSegment,
) -> RenderedSegment {
    if let Some(cached) = cache.as_deref().and_then(|cache| cache.get(index, source)) {
        return cached.into_iter().next().expect("one group segment");
    }
    let rendered = render();
    if let Some(cache) = cache {
        cache.insert(index, source, std::slice::from_ref(&rendered));
    }
    rendered
}

fn completion_group_at(
    parts: &[TurnPart],
    start: usize,
) -> Option<(Vec<&crate::state::SubagentNotice>, usize)> {
    let notices = parts[start..]
        .iter()
        .map_while(|part| match part {
            TurnPart::SubagentNotice(notice @ crate::state::SubagentNotice::Completion { .. }) => {
                Some(notice)
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    let next = start + notices.len();
    (!notices.is_empty()).then_some((notices, next))
}

fn separated(rows: Vec<RenderedSegment>) -> RenderedSegment {
    let mut segments = Vec::new();
    for row in rows.into_iter().filter(|row| !row.lines.is_empty()) {
        if !segments.is_empty() {
            segments.push(RenderedSegment::from(vec![Line::default()]));
        }
        segments.push(row);
    }
    combine_segments(segments)
}

fn row_group_at(
    parts: &[TurnPart],
    start: usize,
    details: bool,
) -> Option<(Vec<&crate::state::ToolCall>, usize)> {
    let Some(TurnPart::Tool(first)) = parts.get(start) else {
        return None;
    };
    let key = &first.presentation.group.as_ref()?.key;
    let mut tools = vec![first];
    let mut index = start + 1;
    while let Some(TurnPart::Tool(tool)) = parts.get(index) {
        if !tool_is_hidden(tool, ToolOutputMode::Preview, details) {
            // A running call learns its round when it finishes.
            let same_round = match (&first.transcript_group_id, &tool.transcript_group_id) {
                (Some(first), Some(round)) => first == round,
                _ => true,
            };
            if !same_round
                || tool
                    .presentation
                    .group
                    .as_ref()
                    .is_none_or(|group| &group.key != key)
            {
                break;
            }
            tools.push(tool);
        }
        index += 1;
    }
    (tools.len() > 1).then_some((tools, index))
}

fn exploration_group_at(
    parts: &[TurnPart],
    start: usize,
) -> Option<(Vec<&crate::state::ToolCall>, usize)> {
    let (tools, index) = contiguous_tool_group(parts, start, tool_is_groupable_exploration, true);
    (!tools.is_empty()).then_some((tools, index))
}

fn subagent_group_at(
    parts: &[TurnPart],
    start: usize,
) -> Option<(Vec<&crate::state::ToolCall>, usize)> {
    let (tools, index) = contiguous_tool_group(parts, start, tool_is_groupable_subagent, false);
    (!tools.is_empty()).then_some((tools, index))
}

fn contiguous_tool_group(
    parts: &[TurnPart],
    start: usize,
    predicate: fn(&crate::state::ToolCall) -> bool,
    bridge_active_without_group_id: bool,
) -> (Vec<&crate::state::ToolCall>, usize) {
    let mut tools = Vec::new();
    let mut index = start;
    let group_id = match parts.get(start) {
        Some(TurnPart::Tool(tool)) => tool.transcript_group_id.as_deref(),
        _ => None,
    };
    while let Some(TurnPart::Tool(tool)) = parts.get(index) {
        if !predicate(tool) || super::tool::retained::group_at(parts, index).is_some() {
            break;
        }
        match group_id {
            Some(group_id)
                if tool.transcript_group_id.as_deref() != Some(group_id)
                    && !(bridge_active_without_group_id
                        && tool.transcript_group_id.is_none()
                        && (tool.status == ToolStatus::Running
                            || tool.is_provisionally_completed())) =>
            {
                break;
            }
            None if tool.transcript_group_id.is_some() => break,
            Some(_) | None => {}
        }
        tools.push(tool);
        index = index.saturating_add(1);
    }
    (tools, index)
}

fn work_duration_lines(duration: Duration, width: u16) -> Vec<Line<'static>> {
    let width = usize::from(width);
    if width == 0 {
        return Vec::new();
    }

    let prefix = "└─";
    if width <= prefix.chars().count() {
        return vec![Line::from(Span::styled(
            take_chars(prefix, width),
            theme::block_border_style(),
        ))];
    }

    let label = format!(
        " Worked for {} ",
        crate::duration::format_duration(duration)
    );
    let prefix_width = prefix.chars().count();
    let available = width.saturating_sub(prefix_width);
    let mut spans = vec![Span::styled(prefix, theme::block_border_style())];
    let label_width = label.chars().count();
    if label_width >= available {
        spans.push(Span::styled(
            take_chars(&label, available),
            theme::body_style(),
        ));
    } else {
        spans.push(Span::styled(label, theme::body_style()));
        spans.push(Span::styled(
            "─".repeat(available - label_width),
            theme::block_border_style(),
        ));
    }

    vec![Line::from(spans)]
}

fn take_chars(text: &str, width: usize) -> String {
    text.chars().take(width).collect()
}
