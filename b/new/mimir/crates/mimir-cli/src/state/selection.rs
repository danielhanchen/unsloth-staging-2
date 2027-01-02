// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::sync::Arc;

use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::{Position, Rect},
    style::{Modifier, Style},
    text::Line,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SelectionPoint {
    pub(crate) column: u16,
    pub(crate) row: u16,
}

impl SelectionPoint {
    pub(crate) const fn new(column: u16, row: u16) -> Self {
        Self { column, row }
    }
}

impl From<SelectionPoint> for Position {
    fn from(point: SelectionPoint) -> Self {
        Self {
            x: point.column,
            y: point.row,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TranscriptPoint {
    pub(crate) column: u16,
    pub(crate) line: usize,
}

impl TranscriptPoint {
    pub(crate) const fn new(column: u16, line: usize) -> Self {
        Self { column, line }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct TranscriptSelectionSegment {
    start: usize,
    lines: Arc<[Line<'static>]>,
}

impl TranscriptSelectionSegment {
    pub(crate) const fn new(start: usize, lines: Arc<[Line<'static>]>) -> Self {
        Self { start, lines }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct TranscriptSelectionSection {
    start: usize,
    segments: Arc<[TranscriptSelectionSegment]>,
}

impl TranscriptSelectionSection {
    pub(crate) const fn new(start: usize, segments: Arc<[TranscriptSelectionSegment]>) -> Self {
        Self { start, segments }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum SelectionSnapshot {
    Buffer(BufferSelectionSnapshot),
    Transcript(TranscriptSelectionSnapshot),
}

impl SelectionSnapshot {
    pub(crate) fn from_buffer(buffer: &Buffer, area: Rect) -> Self {
        Self::Buffer(BufferSelectionSnapshot::from_buffer(buffer, area))
    }

    pub(crate) fn from_transcript_sections(
        area: Rect,
        first_line: usize,
        total_height: usize,
        sections: Arc<[TranscriptSelectionSection]>,
    ) -> Self {
        Self::Transcript(TranscriptSelectionSnapshot {
            area,
            first_line,
            total_height,
            sections,
        })
    }

    pub(crate) fn selected_text(
        &self,
        anchor: SelectionPoint,
        focus: SelectionPoint,
    ) -> Option<String> {
        match self {
            Self::Buffer(snapshot) => snapshot.selected_text(anchor, focus),
            Self::Transcript(_) => None,
        }
    }

    fn selected_transcript_text(
        &self,
        anchor: TranscriptPoint,
        focus: TranscriptPoint,
    ) -> Option<String> {
        match self {
            Self::Buffer(_) => None,
            Self::Transcript(snapshot) => snapshot.selected_text(anchor, focus),
        }
    }

    pub(crate) fn highlight(
        &self,
        buffer: &mut Buffer,
        anchor: SelectionPoint,
        focus: SelectionPoint,
        style: Style,
    ) {
        if let Self::Buffer(snapshot) = self {
            snapshot.highlight(buffer, anchor, focus, style);
        }
    }

    fn highlight_transcript(
        &self,
        buffer: &mut Buffer,
        anchor: TranscriptPoint,
        focus: TranscriptPoint,
        style: Style,
    ) {
        if let Self::Transcript(snapshot) = self {
            snapshot.highlight(buffer, anchor, focus, style);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BufferSelectionSnapshot {
    area: Rect,
    rows: Vec<Vec<String>>,
}

impl BufferSelectionSnapshot {
    fn from_buffer(buffer: &Buffer, area: Rect) -> Self {
        let rows = (area.top()..area.bottom())
            .map(|row| {
                let mut trailing_columns = 0;
                (area.left()..area.right())
                    .map(|column| {
                        if trailing_columns > 0 {
                            trailing_columns -= 1;
                            return String::new();
                        }
                        let cell = &buffer[(column, row)];
                        trailing_columns = cell.cell_width().saturating_sub(1);
                        visible_cell_text(cell.symbol()).to_string()
                    })
                    .collect()
            })
            .collect();
        Self { area, rows }
    }

    fn selected_text(&self, anchor: SelectionPoint, focus: SelectionPoint) -> Option<String> {
        let (start, end) = self.normalized_points(anchor, focus)?;
        let mut lines = Vec::new();
        for row in start.row..=end.row {
            let start_column = if row == start.row {
                start.column
            } else {
                self.area.left()
            };
            let end_column = if row == end.row {
                end.column
            } else {
                self.area.right().saturating_sub(1)
            };
            let line = self.row_slice(row, start_column, end_column);
            lines.push(line.trim_end().to_string());
        }

        selected_lines_to_text(lines)
    }

    fn highlight(
        &self,
        buffer: &mut Buffer,
        anchor: SelectionPoint,
        focus: SelectionPoint,
        style: Style,
    ) {
        let Some((start, end)) = self.normalized_points(anchor, focus) else {
            return;
        };
        for row in start.row..=end.row {
            let start_column = if row == start.row {
                start.column
            } else {
                self.area.left()
            };
            let end_column = if row == end.row {
                end.column
            } else {
                self.area.right().saturating_sub(1)
            };
            style_selected_cells(buffer, row, start_column, end_column, style);
        }
    }

    fn normalized_points(
        &self,
        anchor: SelectionPoint,
        focus: SelectionPoint,
    ) -> Option<(SelectionPoint, SelectionPoint)> {
        if self.area.is_empty() {
            return None;
        }

        let anchor = self.clamp_point(anchor);
        let focus = self.clamp_point(focus);
        if (anchor.row, anchor.column) <= (focus.row, focus.column) {
            Some((anchor, focus))
        } else {
            Some((focus, anchor))
        }
    }

    fn clamp_point(&self, point: SelectionPoint) -> SelectionPoint {
        let column = point.column.clamp(
            self.area.left(),
            self.area.right().saturating_sub(1).max(self.area.left()),
        );
        let row = point.row.clamp(
            self.area.top(),
            self.area.bottom().saturating_sub(1).max(self.area.top()),
        );
        SelectionPoint { column, row }
    }

    fn row_slice(&self, row: u16, start_column: u16, end_column: u16) -> String {
        let row_index = usize::from(row.saturating_sub(self.area.top()));
        let Some(cells) = self.rows.get(row_index) else {
            return String::new();
        };
        let start = usize::from(start_column.saturating_sub(self.area.left()));
        let end = usize::from(end_column.saturating_sub(self.area.left()));
        cells
            .iter()
            .skip(start)
            .take(end.saturating_sub(start).saturating_add(1))
            .map(String::as_str)
            .collect()
    }
}

#[derive(Debug, Clone)]
pub(crate) struct TranscriptSelectionSnapshot {
    area: Rect,
    first_line: usize,
    total_height: usize,
    sections: Arc<[TranscriptSelectionSection]>,
}

impl TranscriptSelectionSnapshot {
    fn selected_text(&self, anchor: TranscriptPoint, focus: TranscriptPoint) -> Option<String> {
        let (start, end) = self.normalized_points(anchor, focus)?;
        let mut lines = Vec::new();
        for line_index in start.line..=end.line {
            let start_column = if line_index == start.line {
                start.column
            } else {
                self.area.left()
            };
            let end_column = if line_index == end.line {
                end.column
            } else {
                self.area.right().saturating_sub(1)
            };
            lines.push(
                self.line_slice(line_index, start_column, end_column)
                    .trim_end()
                    .to_string(),
            );
        }

        selected_lines_to_text(lines)
    }

    fn highlight(
        &self,
        buffer: &mut Buffer,
        anchor: TranscriptPoint,
        focus: TranscriptPoint,
        style: Style,
    ) {
        let Some((start, end)) = self.normalized_points(anchor, focus) else {
            return;
        };
        if self.area.is_empty() {
            return;
        }

        let visible_start = self.first_line;
        let visible_end = self
            .first_line
            .saturating_add(usize::from(self.area.height));
        let highlight_start = start.line.max(visible_start);
        let highlight_end = end.line.min(visible_end.saturating_sub(1));
        if highlight_start > highlight_end {
            return;
        }

        for line_index in highlight_start..=highlight_end {
            let row_offset = line_index.saturating_sub(self.first_line);
            let Ok(row_offset) = u16::try_from(row_offset) else {
                continue;
            };
            let row = self.area.top().saturating_add(row_offset);
            let start_column = if line_index == start.line {
                start.column
            } else {
                self.area.left()
            };
            let end_column = if line_index == end.line {
                end.column
            } else {
                self.area.right().saturating_sub(1)
            };
            style_selected_cells(buffer, row, start_column, end_column, style);
        }
    }

    fn normalized_points(
        &self,
        anchor: TranscriptPoint,
        focus: TranscriptPoint,
    ) -> Option<(TranscriptPoint, TranscriptPoint)> {
        if self.area.is_empty() || self.total_height == 0 {
            return None;
        }

        let anchor = self.clamp_point(anchor);
        let focus = self.clamp_point(focus);
        if (anchor.line, anchor.column) <= (focus.line, focus.column) {
            Some((anchor, focus))
        } else {
            Some((focus, anchor))
        }
    }

    fn clamp_point(&self, point: TranscriptPoint) -> TranscriptPoint {
        let column = point.column.clamp(
            self.area.left(),
            self.area.right().saturating_sub(1).max(self.area.left()),
        );
        let line = point.line.min(self.total_height.saturating_sub(1));
        TranscriptPoint { column, line }
    }

    fn line_slice(&self, line_index: usize, start_column: u16, end_column: u16) -> String {
        let Some(line) = self.line_at(line_index) else {
            return String::new();
        };
        let text = line_text(line);
        slice_columns(&text, self.area, start_column, end_column)
    }

    fn line_at(&self, line_index: usize) -> Option<&Line<'static>> {
        let section_index = self
            .sections
            .partition_point(|section| section.start <= line_index);
        let section = self.sections.get(section_index.checked_sub(1)?)?;
        let local_line = line_index.checked_sub(section.start)?;
        let segment_index = section.segments.partition_point(|segment| {
            segment.start.saturating_add(segment.lines.len()) <= local_line
        });
        let segment = section.segments.get(segment_index)?;
        segment.lines.get(local_line.checked_sub(segment.start)?)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SelectionAnchor {
    Screen(SelectionPoint),
    Transcript(TranscriptPoint),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SelectionScrollDirection {
    Up,
    Down,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct TextSelection {
    anchor: Option<SelectionAnchor>,
    focus: Option<SelectionAnchor>,
    snapshot: Option<SelectionSnapshot>,
    dragged: bool,
    autoscroll: Option<SelectionScrollDirection>,
}

impl TextSelection {
    pub(crate) fn set_snapshot(&mut self, snapshot: SelectionSnapshot) {
        self.snapshot = Some(snapshot);
    }

    pub(crate) fn clear_snapshot(&mut self) {
        self.snapshot = None;
    }

    pub(crate) fn insert_transcript_rows(&mut self, at: usize, rows: usize) {
        for anchor in [&mut self.anchor, &mut self.focus] {
            if let Some(SelectionAnchor::Transcript(point)) = anchor
                && point.line >= at
            {
                point.line = point.line.saturating_add(rows);
            }
        }
        self.clear_snapshot();
    }

    pub(crate) fn transcript_lines(&self) -> impl Iterator<Item = usize> {
        [self.anchor, self.focus]
            .into_iter()
            .filter_map(|anchor| match anchor {
                Some(SelectionAnchor::Transcript(point)) => Some(point.line),
                _ => None,
            })
    }

    pub(crate) fn begin(&mut self, point: SelectionPoint) {
        self.begin_anchor(SelectionAnchor::Screen(point));
    }

    pub(crate) fn begin_transcript(&mut self, point: TranscriptPoint) {
        self.begin_anchor(SelectionAnchor::Transcript(point));
    }

    fn begin_anchor(&mut self, anchor: SelectionAnchor) {
        self.anchor = Some(anchor);
        self.focus = Some(anchor);
        self.dragged = false;
        self.autoscroll = None;
    }

    pub(crate) fn drag_to(&mut self, point: SelectionPoint) {
        self.drag_anchor(SelectionAnchor::Screen(point));
    }

    pub(crate) fn drag_transcript_to(&mut self, point: TranscriptPoint) {
        self.drag_anchor(SelectionAnchor::Transcript(point));
    }

    fn drag_anchor(&mut self, point: SelectionAnchor) {
        if self.anchor.is_none() {
            self.begin_anchor(point);
            return;
        }
        self.focus = Some(point);
        self.dragged = true;
    }

    pub(crate) fn finish_at(&mut self, point: SelectionPoint) -> Option<String> {
        self.finish_anchor(SelectionAnchor::Screen(point))
    }

    pub(crate) fn finish_transcript_at(&mut self, point: TranscriptPoint) -> Option<String> {
        self.finish_anchor(SelectionAnchor::Transcript(point))
    }

    fn finish_anchor(&mut self, point: SelectionAnchor) -> Option<String> {
        self.focus = Some(point);
        let text = self.dragged.then(|| self.selected_text()).flatten();
        self.clear();
        text
    }

    pub(crate) fn clear(&mut self) -> bool {
        let had_selection = self.anchor.is_some() || self.focus.is_some();
        self.anchor = None;
        self.focus = None;
        self.dragged = false;
        self.autoscroll = None;
        had_selection
    }

    pub(crate) const fn is_active(&self) -> bool {
        self.anchor.is_some()
    }

    pub(crate) fn is_screen_selection_in(&self, area: Rect) -> bool {
        matches!(self.anchor, Some(SelectionAnchor::Screen(point)) if area.contains(point.into()))
    }

    pub(crate) fn selected_text(&self) -> Option<String> {
        let snapshot = self.snapshot.as_ref()?;
        match (self.anchor?, self.focus?) {
            (SelectionAnchor::Screen(anchor), SelectionAnchor::Screen(focus)) => {
                snapshot.selected_text(anchor, focus)
            }
            (SelectionAnchor::Transcript(anchor), SelectionAnchor::Transcript(focus)) => {
                snapshot.selected_transcript_text(anchor, focus)
            }
            _ => None,
        }
    }

    pub(crate) fn highlight(&self, buffer: &mut Buffer, style: Style) {
        let Some(snapshot) = self.snapshot.as_ref() else {
            return;
        };
        let (Some(anchor), Some(focus)) = (self.anchor, self.focus) else {
            return;
        };
        if !self.dragged {
            return;
        }
        match (anchor, focus) {
            (SelectionAnchor::Screen(anchor), SelectionAnchor::Screen(focus)) => {
                snapshot.highlight(buffer, anchor, focus, style);
            }
            (SelectionAnchor::Transcript(anchor), SelectionAnchor::Transcript(focus)) => {
                snapshot.highlight_transcript(buffer, anchor, focus, style);
            }
            _ => {}
        }
    }

    pub(crate) fn set_autoscroll(&mut self, direction: Option<SelectionScrollDirection>) {
        self.autoscroll = direction;
    }

    pub(crate) const fn autoscroll_direction(&self) -> Option<SelectionScrollDirection> {
        self.autoscroll
    }
}

// Copy the visible grapheme of a linked cell, not the OSC 8 escape pair around it.
fn visible_cell_text(symbol: &str) -> &str {
    symbol
        .strip_prefix("\x1b]8;;")
        .and_then(|link| link.split_once("\x1b\\"))
        .and_then(|(_, text)| text.strip_suffix("\x1b]8;;\x1b\\"))
        .unwrap_or(symbol)
}

fn style_selected_cells(
    buffer: &mut Buffer,
    row: u16,
    start_column: u16,
    end_column: u16,
    style: Style,
) {
    if start_column > end_column {
        return;
    }
    for column in start_column..=end_column {
        let cell = &mut buffer[(column, row)];
        cell.set_style(selected_cell_style(cell.style(), style));
    }
}

fn selected_cell_style(original: Style, selection: Style) -> Style {
    let mut style = selection;
    if original.add_modifier.contains(Modifier::BOLD) {
        style = style.add_modifier(Modifier::BOLD);
    }
    style
}

fn selected_lines_to_text(mut lines: Vec<String>) -> Option<String> {
    while lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }

    let text = lines.join("\n");
    (!text.is_empty()).then_some(text)
}

fn line_text(line: &Line<'_>) -> String {
    line.spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect()
}

fn slice_columns(text: &str, area: Rect, start_column: u16, end_column: u16) -> String {
    let start = usize::from(start_column.saturating_sub(area.left()));
    let end = usize::from(end_column.saturating_sub(area.left()));
    text.chars()
        .skip(start)
        .take(end.saturating_sub(start).saturating_add(1))
        .collect()
}
