// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    borrow::Cow,
    collections::hash_map::DefaultHasher,
    hash::{Hash, Hasher},
    ops::Range,
    sync::Arc,
};

use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, BorderType, Borders, Paragraph, Widget},
};
use ratatui_textarea::DataCursor;

use crate::{
    app::App,
    state::{ActiveRequest, InputMode, PromptAtomStyle, PromptComposer, TextEditor},
};

use super::{
    PLAN_PLACEHOLDER, PROMPT_BORDER_WIDTH, PROMPT_LEFT_PADDING, PROMPT_PLACEHOLDER,
    SHELL_PLACEHOLDER, USER_REQUEST_PLACEHOLDER,
};
use crate::ui::{
    text::wrap::{WrapOptions, WrappedLine, adaptive_wrap_line_with_ranges},
    theme::{
        accent_color, app_bg, cursor_style, info_color, input_border_style, prompt_marker_style,
        prompt_style, shell_prompt_marker_style, subtle_color, text_color, theme_revision,
    },
};

pub(super) fn render_full_prompt_border(
    area: Rect,
    input_mode: InputMode,
    active_goal: bool,
    dialog_open: bool,
    buf: &mut Buffer,
) {
    if area.is_empty() {
        return;
    }

    let border_style = if dialog_open {
        Style::default().fg(subtle_color())
    } else {
        prompt_border_style_for(input_mode)
    }
    .bg(app_bg());
    Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(border_style)
        .style(Style::default().fg(text_color()).bg(app_bg()))
        .render(area, buf);

    let label = if active_goal && input_mode == InputMode::Chat {
        "Goal"
    } else {
        input_mode_label(input_mode)
    };
    let badge = format!(" {label} ");
    let badge_width = badge.cell_width();
    if area.height > 1 && badge_width.saturating_add(2) <= area.width {
        Paragraph::new(Span::styled(badge, border_style)).render(
            Rect::new(
                area.right().saturating_sub(1).saturating_sub(badge_width),
                area.bottom().saturating_sub(1),
                badge_width,
                1,
            ),
            buf,
        );
    }
}

const fn input_mode_label(mode: InputMode) -> &'static str {
    match mode {
        InputMode::Chat => "Chat",
        InputMode::Plan => "Plan",
        InputMode::Shell => "Shell",
    }
}

pub(super) fn normalize_prompt_editor_background(area: Rect, buf: &mut Buffer) {
    let interior = Rect::new(
        area.x.saturating_add(1),
        area.y.saturating_add(1),
        area.width.saturating_sub(2),
        area.height.saturating_sub(2),
    )
    .intersection(buf.area);
    for y in interior.top()..interior.bottom() {
        for x in interior.left()..interior.right() {
            if buf[(x, y)].bg != accent_color() {
                buf[(x, y)].set_bg(app_bg());
            }
        }
    }
}

pub(super) fn render_prompt_marker(
    area: Rect,
    marker_y: u16,
    marker: &'static str,
    style: Style,
    buf: &mut Buffer,
) {
    let x = area
        .x
        .saturating_add(PROMPT_BORDER_WIDTH)
        .saturating_add(PROMPT_LEFT_PADDING);
    Paragraph::new(Span::styled(marker, style)).render(
        Rect::new(
            x,
            marker_y,
            area.width
                .saturating_sub(PROMPT_BORDER_WIDTH.saturating_add(PROMPT_LEFT_PADDING))
                .min(marker_width(marker)),
            1,
        ),
        buf,
    );
}

pub(super) fn prompt_marker_style_for(mode: InputMode) -> Style {
    match mode {
        InputMode::Shell => shell_prompt_marker_style(),
        InputMode::Chat | InputMode::Plan => prompt_marker_style(),
    }
}

fn prompt_border_style_for(mode: InputMode) -> Style {
    match mode {
        InputMode::Shell => shell_prompt_marker_style(),
        InputMode::Plan => prompt_marker_style(),
        InputMode::Chat => input_border_style(),
    }
}

pub(super) fn render_text_editor(
    editor: &TextEditor,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    render_textarea(editor.textarea(), area, cursor_visible, buf);
}

fn render_textarea(
    editor: &ratatui_textarea::TextArea<'static>,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    let mut prompt = editor.clone();
    prompt.set_style(prompt_style().fg(text_color()));
    if cursor_visible {
        prompt.set_cursor_style(cursor_style());
    } else {
        prompt.set_cursor_style(Style::default());
    }
    (&prompt).render(area, buf);
}

pub(super) fn render_prompt_projection(
    projection: &PromptProjection,
    area: Rect,
    buf: &mut Buffer,
) {
    if area.is_empty() {
        return;
    }

    let first_visible =
        first_visible_prompt_line(projection.line_count(), projection.cursor_line, area.height);
    Paragraph::new(
        projection
            .lines
            .iter()
            .skip(first_visible)
            .take(usize::from(area.height))
            .cloned()
            .collect::<Vec<_>>(),
    )
    .render(area, buf);
}

#[derive(Debug, Default)]
pub(crate) struct PromptRenderCache {
    projection: Option<CachedPromptProjection>,
    #[cfg(test)]
    rebuild_count: usize,
}

#[derive(Debug, Clone)]
struct CachedPromptProjection {
    key: PromptProjectionKey,
    projection: PromptProjection,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PromptProjectionKey {
    theme_revision: u64,
    session_scope: u64,

    revision: u64,
    cursor_row: usize,
    cursor_col: usize,
    content_width: u16,
    input_mode: InputMode,
    include_marker: bool,
    cursor_visible: bool,
}

#[derive(Debug, Clone)]
pub(super) struct PromptProjection {
    lines: Arc<[Line<'static>]>,
    visual_rows: Arc<[PromptVisualRow]>,
    cursor_line: Option<usize>,
}

#[derive(Debug, Clone)]
struct PromptVisualRow {
    source_range: Range<usize>,
}

impl PromptProjection {
    pub(super) fn line_count(&self) -> usize {
        self.lines.len().max(1)
    }
}

impl PromptRenderCache {
    fn projection(
        &mut self,
        composer: &PromptComposer,
        session_id: &str,

        content_width: u16,
        input_mode: InputMode,
        include_marker: bool,
        cursor_visible: bool,
    ) -> PromptProjection {
        let DataCursor(cursor_row, cursor_col) = composer.textarea().cursor();
        let key = PromptProjectionKey {
            session_scope: prompt_session_scope(session_id),

            theme_revision: theme_revision(),

            revision: composer.revision(),
            cursor_row,
            cursor_col,
            content_width,
            input_mode,
            include_marker,
            cursor_visible,
        };
        if let Some(cached) = &self.projection
            && cached.key == key
        {
            return cached.projection.clone();
        }

        let projection = build_prompt_projection(
            composer,
            content_width,
            input_mode,
            include_marker,
            cursor_visible,
        );
        self.projection = Some(CachedPromptProjection {
            key,
            projection: projection.clone(),
        });
        #[cfg(test)]
        {
            self.rebuild_count = self.rebuild_count.saturating_add(1);
        }
        projection
    }
}

pub(super) fn prompt_projection(
    cache: &mut PromptRenderCache,
    composer: &PromptComposer,
    session_id: &str,
    content_width: u16,
    input_mode: InputMode,
    include_marker: bool,
    cursor_visible: bool,
) -> PromptProjection {
    cache.projection(
        composer,
        session_id,
        content_width,
        input_mode,
        include_marker,
        cursor_visible,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PromptVerticalDirection {
    Up,
    Down,
}

pub(crate) fn prompt_vertical_target(
    composer: &PromptComposer,
    direction: PromptVerticalDirection,
) -> Option<(usize, usize)> {
    let projection = build_prompt_projection(
        composer,
        composer.visual_width(),
        InputMode::Chat,
        false,
        true,
    );
    let current_row = projection.cursor_line?;
    let target_row = match direction {
        PromptVerticalDirection::Up => current_row.checked_sub(1)?,
        PromptVerticalDirection::Down => current_row.checked_add(1)?,
    };
    let target = projection.visual_rows.get(target_row)?;
    let text = composer.text();
    let cursor = composer.cursor_byte_offset()?;
    let current = projection.visual_rows.get(current_row)?;
    let preferred = composer
        .preferred_visual_column()
        .unwrap_or_else(|| cell_width_between(&text, current.source_range.start, cursor));
    let mut offset = byte_offset_at_cell(&text, &target.source_range, preferred);
    if let Some(next) = projection.visual_rows.get(target_row.saturating_add(1))
        && offset >= next.source_range.start
        && next.source_range.start > target.source_range.start
    {
        offset = text[..next.source_range.start.min(text.len())]
            .char_indices()
            .next_back()
            .map_or(target.source_range.start, |(index, _)| index);
    }
    if offset == cursor {
        return None;
    }

    Some((offset, preferred))
}

fn cell_width_between(text: &str, start: usize, end: usize) -> usize {
    text.get(start.min(text.len())..end.min(text.len()))
        .map_or(0, |slice| usize::from(slice.cell_width()))
}

fn byte_offset_at_cell(text: &str, range: &Range<usize>, column: usize) -> usize {
    let start = range.start.min(text.len());
    let end = range.end.min(text.len());
    let Some(slice) = text.get(start..end) else {
        return start;
    };
    let mut width = 0usize;
    let mut offset = start;
    for character in slice.chars() {
        let next_width = width.saturating_add(usize::from(character.to_string().cell_width()));
        if next_width > column {
            break;
        }
        width = next_width;
        offset = offset.saturating_add(character.len_utf8());
    }
    if offset == end && end < text.len() && text.as_bytes().get(end) != Some(&b'\n') {
        offset = text[..offset]
            .char_indices()
            .next_back()
            .map_or(start, |(index, _)| index.max(start));
    }
    offset
}

fn prompt_session_scope(session_id: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    session_id.hash(&mut hasher);
    hasher.finish()
}

fn build_prompt_projection(
    composer: &PromptComposer,
    content_width: u16,
    input_mode: InputMode,
    include_marker: bool,
    cursor_visible: bool,
) -> PromptProjection {
    let DataCursor(cursor_row, cursor_col) = composer.textarea().cursor();
    let options = WrapOptions::new(usize::from(content_width.max(1)))
        .preserve_break_spaces()
        .greedy();
    let mut line_start = 0usize;
    let mut lines = Vec::new();
    let mut visual_rows = Vec::new();
    let mut cursor_line = None;

    for (row, text) in composer.textarea().lines().iter().enumerate() {
        let include_marker = include_marker && row == 0;
        let render_cursor = cursor_visible && row == cursor_row;
        let cursor_range = render_cursor
            .then(|| cursor_render_range(text, include_marker, input_mode, cursor_col));
        let style_ranges = prompt_style_ranges_for_line(composer, line_start, text.len());
        let line = prompt_source_line(text, include_marker, input_mode, &style_ranges);
        let mut wrapped = adaptive_wrap_line_with_ranges(&line, &options);

        let final_content_row_is_full = wrapped.last().is_some_and(|row| {
            row.line
                .spans
                .iter()
                .map(|span| usize::from(span.content.as_ref().cell_width()))
                .sum::<usize>()
                >= usize::from(content_width.max(1))
        });
        let cursor_index = cursor_range.as_ref().and_then(|cursor_range| {
            wrapped
                .iter()
                .position(|line| range_contains_cursor(&line.source_range, cursor_range))
                .or_else(|| {
                    restore_cursor_on_skipped_wrap_space(
                        &mut wrapped,
                        cursor_range,
                        usize::from(content_width.max(1)),
                    )
                })
        });
        if let Some(index) = cursor_index {
            cursor_line = Some(lines.len().saturating_add(index));
        }
        let marker_offset = if include_marker {
            prompt_marker(input_mode).len()
        } else {
            0
        };
        visual_rows.extend(wrapped.iter().map(|line| {
            PromptVisualRow {
                source_range: line_start.saturating_add(
                    line.source_range
                        .start
                        .saturating_sub(marker_offset)
                        .min(text.len()),
                )
                    ..line_start.saturating_add(
                        line.source_range
                            .end
                            .saturating_sub(marker_offset)
                            .min(text.len()),
                    ),
            }
        }));

        let prompt_end = line_start.saturating_add(text.len());
        let has_trailing_insertion_row = visual_rows.last().is_some_and(|row| {
            row.source_range.start == prompt_end && row.source_range.end == prompt_end
        });
        if row + 1 == composer.textarea().lines().len()
            && final_content_row_is_full
            && !has_trailing_insertion_row
        {
            visual_rows.push(PromptVisualRow {
                source_range: prompt_end..prompt_end,
            });
        }

        lines.extend(wrapped.into_iter().enumerate().map(|(index, wrapped)| {
            if cursor_index == Some(index)
                && let Some(cursor_range) = cursor_range.as_ref()
            {
                return line_with_cursor_style(wrapped.line, &wrapped.source_range, cursor_range);
            }
            wrapped.line
        }));
        line_start = line_start.saturating_add(text.len()).saturating_add(1);
    }

    PromptProjection {
        lines: Arc::from(lines.into_boxed_slice()),
        visual_rows: Arc::from(visual_rows.into_boxed_slice()),
        cursor_line,
    }
}

fn restore_cursor_on_skipped_wrap_space(
    wrapped: &mut Vec<WrappedLine>,
    cursor_range: &Range<usize>,
    width: usize,
) -> Option<usize> {
    let previous = wrapped
        .iter()
        .rposition(|line| line.source_range.end <= cursor_range.start)?;
    let previous_width = wrapped[previous]
        .line
        .spans
        .iter()
        .map(|span| usize::from(span.content.as_ref().cell_width()))
        .sum::<usize>();

    if previous_width < width {
        wrapped[previous]
            .line
            .spans
            .push(Span::styled(" ", cursor_style()));
        wrapped[previous].source_range.end = cursor_range.end;
        return Some(previous);
    }

    let index = previous.saturating_add(1);
    wrapped.insert(
        index,
        WrappedLine {
            line: Line::from(Span::styled(" ", cursor_style())),
            source_range: cursor_range.clone(),
        },
    );
    Some(index)
}

fn cursor_render_range(
    text: &str,
    include_marker: bool,
    input_mode: InputMode,
    cursor_col: usize,
) -> Range<usize> {
    let marker_offset = if include_marker {
        prompt_marker(input_mode).len()
    } else {
        0
    };
    let cursor_start = byte_index_for_char(text, cursor_col);
    let cursor_end = if cursor_start >= text.len() {
        cursor_start.saturating_add(1)
    } else {
        byte_index_for_char(text, cursor_col.saturating_add(1))
    };
    marker_offset.saturating_add(cursor_start)..marker_offset.saturating_add(cursor_end)
}

fn line_with_cursor_style(
    line: Line<'static>,
    source_range: &Range<usize>,
    cursor_range: &Range<usize>,
) -> Line<'static> {
    let mut spans = Vec::new();
    let mut offset = source_range.start;
    for span in line.spans {
        let text = span.content;
        let span_start = offset;
        let span_end = span_start.saturating_add(text.len());
        offset = span_end;

        let cursor_start = cursor_range.start.max(span_start).min(span_end);
        let cursor_end = cursor_range.end.max(span_start).min(span_end);
        if cursor_start >= cursor_end {
            spans.push(Span::styled(text.to_string(), span.style));
            continue;
        }

        push_styled_slice(
            &mut spans,
            &text,
            span_start,
            span_start..cursor_start,
            span.style,
        );
        push_styled_slice(
            &mut spans,
            &text,
            span_start,
            cursor_start..cursor_end,
            cursor_style(),
        );
        push_styled_slice(
            &mut spans,
            &text,
            span_start,
            cursor_end..span_end,
            span.style,
        );
    }
    Line::from(spans)
}

fn push_styled_slice(
    spans: &mut Vec<Span<'static>>,
    text: &str,
    span_start: usize,
    range: Range<usize>,
    style: Style,
) {
    if range.is_empty() {
        return;
    }
    let start = range.start.saturating_sub(span_start);
    let end = range.end.saturating_sub(span_start);
    if text.is_char_boundary(start)
        && text.is_char_boundary(end)
        && let Some(slice) = text.get(start..end)
    {
        spans.push(Span::styled(slice.to_string(), style));
    }
}

fn range_contains_cursor(line_range: &Range<usize>, cursor_range: &Range<usize>) -> bool {
    line_range.start < cursor_range.end && cursor_range.start < line_range.end
}

fn first_visible_prompt_line(
    line_count: usize,
    cursor_line: Option<usize>,
    visible_height: u16,
) -> usize {
    let visible_height = usize::from(visible_height.max(1));
    let last_first = line_count.saturating_sub(visible_height);
    cursor_line.map_or_else(
        || line_count.saturating_sub(visible_height),
        |line| {
            line.saturating_add(1)
                .saturating_sub(visible_height)
                .min(last_first)
        },
    )
}

fn prompt_style_ranges_for_line(
    composer: &PromptComposer,
    line_start: usize,
    line_len: usize,
) -> Vec<StyledTextRange> {
    let line_end = line_start.saturating_add(line_len);
    composer
        .style_ranges()
        .filter_map(|(range, kind)| {
            let start = range.start.max(line_start);
            let end = range.end.min(line_end);
            (start < end).then(|| StyledTextRange {
                range: start.saturating_sub(line_start)..end.saturating_sub(line_start),
                style: match kind {
                    PromptAtomStyle::Payload => paste_placeholder_style(),
                    PromptAtomStyle::Mention => skill_mention_style(),
                },
            })
        })
        .collect()
}

fn prompt_source_line(
    text: &str,
    include_marker: bool,
    input_mode: InputMode,
    style_ranges: &[StyledTextRange],
) -> Line<'static> {
    let mut spans = Vec::new();
    if include_marker {
        spans.push(Span::styled(
            prompt_marker(input_mode).to_string(),
            prompt_marker_style_for(input_mode),
        ));
    }
    spans.extend(prompt_text_spans(text, style_ranges));
    Line::from(spans)
}

#[derive(Debug, Clone)]
struct StyledTextRange {
    range: Range<usize>,
    style: Style,
}

fn prompt_text_spans(text: &str, style_ranges: &[StyledTextRange]) -> Vec<Span<'static>> {
    let style = prompt_style().fg(text_color());

    if style_ranges.is_empty() {
        return vec![Span::styled(text.to_string(), style)];
    }

    let mut boundaries = vec![0, text.len()];
    for range in style_ranges {
        let start = range.range.start.min(text.len());
        let end = range.range.end.min(text.len());
        if start < end {
            boundaries.push(start);
            boundaries.push(end);
        }
    }
    boundaries.sort_unstable();
    boundaries.dedup();

    let mut spans = Vec::new();
    for range in boundaries.windows(2) {
        let start = range[0];
        let end = range[1];
        if start == end {
            continue;
        }
        spans.push(Span::styled(
            text[start..end].to_string(),
            prompt_segment_style(start, end, style_ranges, style),
        ));
    }
    spans
}

fn prompt_segment_style(
    start: usize,
    end: usize,
    style_ranges: &[StyledTextRange],
    base_style: Style,
) -> Style {
    style_ranges
        .iter()
        .find(|range| range.range.start <= start && end <= range.range.end)
        .map_or(base_style, |range| range.style)
}

fn skill_mention_style() -> Style {
    prompt_style()
        .fg(accent_color())
        .add_modifier(Modifier::BOLD)
}

fn paste_placeholder_style() -> Style {
    prompt_style()
        .fg(info_color())
        .add_modifier(Modifier::ITALIC)
}

fn byte_index_for_char(text: &str, col: usize) -> usize {
    text.char_indices()
        .nth(col)
        .map_or(text.len(), |(index, _)| index)
}

pub(super) fn render_empty_prompt(
    area: Rect,
    cursor_visible: bool,
    placeholder: &str,
    buf: &mut Buffer,
) {
    if cursor_visible {
        Paragraph::new(Span::styled(" ", cursor_style()))
            .render(Rect::new(area.x, area.y, 1, 1), buf);
    }
    Paragraph::new(Span::styled(placeholder, prompt_style().fg(subtle_color()))).render(
        Rect::new(
            area.x.saturating_add(1),
            area.y,
            area.width.saturating_sub(1),
            1,
        ),
        buf,
    );
}

pub(super) const fn prompt_marker(_mode: InputMode) -> &'static str {
    "> "
}

pub(super) fn prompt_placeholder(
    app: &App,
    mode: InputMode,
    answering_user_request: bool,
) -> Cow<'static, str> {
    if answering_user_request {
        let title = app
            .state
            .transcript
            .active_user_request()
            .map(ActiveRequest::title)
            .filter(|title| !title.trim().is_empty())
            .unwrap_or_else(|| USER_REQUEST_PLACEHOLDER.to_string());
        return Cow::Owned(title);
    }
    match mode {
        InputMode::Chat => Cow::Borrowed(PROMPT_PLACEHOLDER),
        InputMode::Plan => Cow::Borrowed(PLAN_PLACEHOLDER),
        InputMode::Shell => Cow::Borrowed(SHELL_PLACEHOLDER),
    }
}

pub(super) fn marker_width(marker: &str) -> u16 {
    u16::try_from(marker.chars().count()).unwrap_or(u16::MAX)
}
