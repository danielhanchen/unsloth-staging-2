// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{borrow::Cow, ops::Range};

use ratatui::{
    buffer::CellWidth,
    style::{Color, Modifier, Style},
};
use ratatui_textarea::{CursorMove, DataCursor, Input, Key, TextArea, WrapMode};
use textwrap::Options;

// Fallbacks for ratatui-textarea before render-time theming; text state cannot depend on the UI theme.
const CURSOR_ACCENT: Color = Color::Rgb(0x27, 0xE8, 0xA7);
const CURSOR_TEXT: Color = Color::Rgb(0x24, 0x29, 0x38);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TextEdit {
    key: TextEditKey,
    modifiers: TextEditModifiers,
}

impl TextEdit {
    pub(crate) const fn new(key: TextEditKey, modifiers: TextEditModifiers) -> Self {
        Self { key, modifiers }
    }

    pub(crate) const fn plain_char(character: char) -> Self {
        Self::new(
            TextEditKey::Char(character),
            TextEditModifiers::new(false, false, false),
        )
    }

    #[cfg(test)]
    pub(crate) const fn ctrl_char(character: char) -> Self {
        Self::new(
            TextEditKey::Char(character),
            TextEditModifiers::new(true, false, false),
        )
    }

    #[cfg(test)]
    pub(crate) const fn backspace() -> Self {
        Self::new(
            TextEditKey::Backspace,
            TextEditModifiers::new(false, false, false),
        )
    }

    #[cfg(test)]
    pub(crate) const fn delete() -> Self {
        Self::new(
            TextEditKey::Delete,
            TextEditModifiers::new(false, false, false),
        )
    }

    pub(crate) const fn mutation_kind(self) -> Option<TextMutationKind> {
        match (self.key, self.modifiers.ctrl, self.modifiers.alt) {
            (TextEditKey::Enter, _, _)
            | (TextEditKey::Tab | TextEditKey::Char(_), false, false)
            | (TextEditKey::Char('m' | 'y'), true, false) => Some(TextMutationKind::Insert),
            (TextEditKey::Backspace | TextEditKey::Delete, false, _)
            | (
                TextEditKey::Backspace | TextEditKey::Char('h' | 'j' | 'k' | 'w' | 'x'),
                true,
                false,
            )
            | (TextEditKey::Char('d' | 'h'), false, true) => Some(TextMutationKind::Delete),
            (TextEditKey::Char('r' | 'u'), true, false) => Some(TextMutationKind::History),
            _ => None,
        }
    }

    pub(crate) const fn is_backspace(self) -> bool {
        matches!(self.key, TextEditKey::Backspace)
    }

    pub(crate) const fn plain_character(self) -> Option<char> {
        match (self.key, self.modifiers.ctrl, self.modifiers.alt) {
            (TextEditKey::Char(character), false, false) => Some(character),
            _ => None,
        }
    }

    pub(crate) const fn ctrl_character(self) -> Option<char> {
        match (self.key, self.modifiers.ctrl, self.modifiers.alt) {
            (TextEditKey::Char(character), true, false) => Some(character.to_ascii_lowercase()),
            _ => None,
        }
    }

    pub(crate) const fn function_key(self) -> Option<u8> {
        match self.key {
            TextEditKey::F(number) => Some(number),
            _ => None,
        }
    }

    pub(crate) const fn is_tab(self) -> bool {
        matches!(self.key, TextEditKey::Tab)
    }

    pub(crate) const fn is_left(self) -> bool {
        matches!(self.key, TextEditKey::Left)
    }

    pub(crate) const fn is_right(self) -> bool {
        matches!(self.key, TextEditKey::Right)
    }

    pub(crate) const fn is_plain_left(self) -> bool {
        matches!(self.key, TextEditKey::Left) && !self.modifiers.ctrl && !self.modifiers.alt
    }

    pub(crate) const fn is_plain_right(self) -> bool {
        matches!(self.key, TextEditKey::Right) && !self.modifiers.ctrl && !self.modifiers.alt
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TextMutationKind {
    Insert,
    Delete,
    History,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TextEditKey {
    Backspace,
    Char(char),
    Delete,
    Down,
    End,
    Enter,
    F(u8),
    Home,
    Left,
    Null,
    PageDown,
    PageUp,
    Right,
    Tab,
    Up,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TextEditModifiers {
    ctrl: bool,
    alt: bool,
    shift: bool,
}

impl TextEditModifiers {
    pub(crate) const fn new(ctrl: bool, alt: bool, shift: bool) -> Self {
        Self { ctrl, alt, shift }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ByteSelection {
    pub(crate) range: Range<usize>,
    pub(crate) cursor_at_start: bool,
}

#[derive(Debug, Clone)]
pub struct TextEditor {
    textarea: TextArea<'static>,
}

impl TextEditor {
    pub fn new() -> Self {
        Self::with_lines(vec![String::new()], None)
    }

    fn with_lines(lines: Vec<String>, mask: Option<char>) -> Self {
        Self {
            textarea: configured_textarea(lines, mask),
        }
    }

    pub const fn textarea(&self) -> &TextArea<'static> {
        &self.textarea
    }

    pub fn is_empty(&self) -> bool {
        self.text().is_empty()
    }

    pub fn text(&self) -> String {
        self.textarea.lines().join("\n")
    }

    pub fn visual_line_count(&self, width: u16) -> usize {
        let width = usize::from(width.max(1));
        let DataCursor(cursor_row, cursor_col) = self.textarea.cursor();
        self.textarea
            .lines()
            .iter()
            .enumerate()
            .map(|(row, line)| {
                let cursor_col = (row == cursor_row).then_some(cursor_col);
                visual_line_count(line, width, cursor_col)
            })
            .sum()
    }

    pub fn clear(&mut self) {
        let mask = self.textarea.mask_char();
        self.textarea = configured_textarea(vec![String::new()], mask);
    }

    pub fn replace_text(&mut self, text: &str) {
        self.set_text(text);
    }

    pub fn insert_str(&mut self, text: &str) {
        self.textarea.insert_str(text);
    }

    pub(crate) fn apply_edit(&mut self, edit: TextEdit) -> bool {
        self.textarea.input(input_from_text_edit(edit))
    }

    pub(crate) fn reset_undo_history(&mut self) {
        let text = self.text();
        let cursor = self.cursor_byte_offset();
        let selection = self.selection_bytes();
        let mask = self.textarea.mask_char();
        self.textarea = configured_textarea(lines_from_text(&text), mask);

        if let Some(selection) = selection {
            self.select_byte_range(selection.range, selection.cursor_at_start);
        } else if let Some(cursor) = cursor {
            self.move_cursor_to_byte_offset(cursor);
        }
    }

    pub(crate) fn cursor_byte_offset(&self) -> Option<usize> {
        let DataCursor(row, col) = self.textarea.cursor();
        byte_offset_for_cursor(self.textarea.lines(), row, col)
    }

    pub(crate) fn selection_bytes(&self) -> Option<ByteSelection> {
        let ((start_row, start_col), (end_row, end_col)) = self.textarea.selection_range()?;
        let start = byte_offset_for_cursor(self.textarea.lines(), start_row, start_col)?;
        let end = byte_offset_for_cursor(self.textarea.lines(), end_row, end_col)?;
        let DataCursor(cursor_row, cursor_col) = self.textarea.cursor();
        let cursor = byte_offset_for_cursor(self.textarea.lines(), cursor_row, cursor_col)?;
        Some(ByteSelection {
            range: start..end,
            cursor_at_start: cursor == start,
        })
    }

    pub(crate) fn select_byte_range(&mut self, range: Range<usize>, cursor_at_start: bool) -> bool {
        let Some(start) = cursor_for_byte_offset(self.textarea.lines(), range.start) else {
            return false;
        };
        let Some(end) = cursor_for_byte_offset(self.textarea.lines(), range.end) else {
            return false;
        };
        let (anchor, cursor) = if cursor_at_start {
            (end, start)
        } else {
            (start, end)
        };
        self.textarea.cancel_selection();
        self.move_cursor_to_data_cursor(anchor);
        self.textarea.start_selection();
        self.move_cursor_to_data_cursor(cursor);
        true
    }

    pub(crate) fn replace_range(&mut self, start: usize, end: usize, replacement: &str) -> bool {
        let old_text = self.text();
        let Some(replaced_text) = old_text.get(start..end) else {
            return false;
        };
        let Some((row, col)) = cursor_for_byte_offset(self.textarea.lines(), start) else {
            return false;
        };
        self.textarea.cancel_selection();

        self.textarea.move_cursor(CursorMove::Jump(
            u16::try_from(row).unwrap_or(u16::MAX),
            u16::try_from(col).unwrap_or(u16::MAX),
        ));
        let delete_chars = replaced_text.chars().count();
        self.textarea.delete_str(delete_chars);
        self.textarea.insert_str(replacement);
        true
    }

    pub(crate) fn move_cursor_to_byte_offset(&mut self, offset: usize) {
        if let Some(cursor) = cursor_for_byte_offset(self.textarea.lines(), offset) {
            self.textarea.cancel_selection();
            self.move_cursor_to_data_cursor(cursor);
        }
    }

    fn move_cursor_to_data_cursor(&mut self, (row, col): (usize, usize)) {
        self.textarea.move_cursor(CursorMove::Jump(
            u16::try_from(row).unwrap_or(u16::MAX),
            u16::try_from(col).unwrap_or(u16::MAX),
        ));
    }

    fn set_text(&mut self, text: &str) {
        let mask = self.textarea.mask_char();
        self.textarea = configured_textarea(lines_from_text(text), mask);
    }
}

impl Default for TextEditor {
    fn default() -> Self {
        Self::new()
    }
}

fn configured_textarea(lines: Vec<String>, mask: Option<char>) -> TextArea<'static> {
    let mut textarea = TextArea::new(lines);
    textarea.set_wrap_mode(WrapMode::WordOrGlyph);
    if let Some(mask) = mask {
        textarea.set_mask_char(mask);
    }
    textarea.set_cursor_line_style(Style::default());
    textarea.set_cursor_style(
        Style::default()
            .fg(CURSOR_TEXT)
            .bg(CURSOR_ACCENT)
            .add_modifier(Modifier::BOLD),
    );
    textarea
}

fn visual_line_count(line: &str, width: usize, cursor_col: Option<usize>) -> usize {
    let cursor_at_end = cursor_col.is_some_and(|col| col >= line.chars().count());
    if line.is_empty() {
        return 1;
    }

    let base = line.trim_end_matches(char::is_whitespace);
    let trailing = &line[base.len()..];
    let trailing_width = usize::from(trailing.cell_width()) + usize::from(cursor_at_end);
    if base.is_empty() {
        return trailing_width.div_ceil(width).max(1);
    }

    let wrapped = textwrap::wrap(base, Options::new(width));
    let line_count = wrapped.len().max(1);
    let last_width = wrapped
        .last()
        .map_or(0, |line| usize::from(line.as_ref().cell_width()));
    let available = width.saturating_sub(last_width);
    line_count + trailing_width.saturating_sub(available).div_ceil(width)
}

fn lines_from_text(text: &str) -> Vec<String> {
    if text.is_empty() {
        vec![String::new()]
    } else {
        text.split('\n').map(ToString::to_string).collect()
    }
}

pub(crate) fn normalize_paste_newlines(text: &str) -> Cow<'_, str> {
    if text.contains('\r') {
        Cow::Owned(text.replace("\r\n", "\n").replace('\r', "\n"))
    } else {
        Cow::Borrowed(text)
    }
}

fn byte_offset_for_cursor(lines: &[String], row: usize, col: usize) -> Option<usize> {
    let mut offset = 0usize;
    for (line_index, line) in lines.iter().enumerate() {
        if line_index == row {
            return line_byte_for_char(line, col).map(|line_offset| offset + line_offset);
        }
        offset = offset.saturating_add(line.len()).saturating_add(1);
    }
    None
}

fn cursor_for_byte_offset(lines: &[String], offset: usize) -> Option<(usize, usize)> {
    let mut remaining = offset;
    for (row, line) in lines.iter().enumerate() {
        if remaining <= line.len() {
            return Some((row, line[..remaining].chars().count()));
        }
        remaining = remaining.checked_sub(line.len().saturating_add(1))?;
    }
    None
}

fn line_byte_for_char(line: &str, col: usize) -> Option<usize> {
    if col == line.chars().count() {
        return Some(line.len());
    }
    line.char_indices().nth(col).map(|(index, _)| index)
}

const fn input_from_text_edit(edit: TextEdit) -> Input {
    if matches!(edit.key, TextEditKey::Backspace) && edit.modifiers.ctrl && !edit.modifiers.alt {
        return Input {
            key: Key::Char('w'),
            ctrl: true,
            alt: false,
            shift: edit.modifiers.shift,
        };
    }
    if edit.modifiers.alt && !edit.modifiers.ctrl {
        match edit.key {
            TextEditKey::Left => {
                return Input {
                    key: Key::Char('b'),
                    ctrl: false,
                    alt: true,
                    shift: edit.modifiers.shift,
                };
            }
            TextEditKey::Right => {
                return Input {
                    key: Key::Char('f'),
                    ctrl: false,
                    alt: true,
                    shift: edit.modifiers.shift,
                };
            }
            _ => {}
        }
    }
    Input {
        key: key_from_text_edit_key(edit.key),
        ctrl: edit.modifiers.ctrl,
        alt: edit.modifiers.alt,
        shift: edit.modifiers.shift,
    }
}

const fn key_from_text_edit_key(key: TextEditKey) -> Key {
    match key {
        TextEditKey::Char(character) => Key::Char(character),
        TextEditKey::Backspace => Key::Backspace,
        TextEditKey::Enter => Key::Enter,
        TextEditKey::Left => Key::Left,
        TextEditKey::Right => Key::Right,
        TextEditKey::Up => Key::Up,
        TextEditKey::Down => Key::Down,
        TextEditKey::Tab => Key::Tab,
        TextEditKey::Delete => Key::Delete,
        TextEditKey::Home => Key::Home,
        TextEditKey::End => Key::End,
        TextEditKey::PageUp => Key::PageUp,
        TextEditKey::PageDown => Key::PageDown,
        TextEditKey::F(number) => Key::F(number),
        TextEditKey::Null => Key::Null,
    }
}
