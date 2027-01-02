// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{
        Block, BorderType, Borders, Clear, HighlightSpacing, List, ListItem, ListState, Paragraph,
        StatefulWidget, Widget, Wrap,
    },
};

use crate::state::TextEditor;

use super::super::{
    layout::{centered_rect, pad_to_width},
    text::width::truncate_to_width_with_ellipsis,
    theme::{
        self, accent_color, app_bg, cursor_style, modal_bg, muted_color, subtle_color, text_color,
    },
};

const DIALOG_HEADER_ORNAMENT: &str = "╱";
pub(super) const DIALOG_SELECTION_SYMBOL: &str = "→ ";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DialogLayout {
    pub modal: Rect,
    pub header: Rect,
    pub input: Rect,
    pub list: Rect,
    pub footer: Rect,
}

pub(super) fn dialog_layout(
    area: Rect,
    width: u16,
    height: u16,
    visible_rows: u16,
) -> DialogLayout {
    let modal = centered_rect(area, width, height);
    let inner = modal_block().inner(modal);
    let content_x = inner.x.saturating_add(1);
    let content_width = inner.width.saturating_sub(2);

    DialogLayout {
        modal,
        header: Rect::new(content_x, inner.y, content_width, 1),
        input: Rect::new(content_x, inner.y.saturating_add(2), content_width, 1),
        list: Rect::new(
            content_x,
            inner.y.saturating_add(4),
            content_width,
            visible_rows,
        ),
        footer: Rect::new(
            content_x,
            inner.bottom().saturating_sub(1),
            content_width,
            1,
        ),
    }
}

pub(super) fn render_dialog_header(label: &str, area: Rect, buf: &mut Buffer) {
    let mut spans = vec![Span::styled(label, theme::dialog_title_style())];

    let label_width = usize::from(label.cell_width());
    let remaining_width = usize::from(area.width).saturating_sub(label_width);
    if remaining_width > 1 {
        spans.push(Span::styled(" ", Style::default().bg(modal_bg())));
        spans.extend(header_ornament_spans(remaining_width.saturating_sub(1)));
    }

    Paragraph::new(Line::from(spans))
        .style(Style::default().bg(modal_bg()))
        .render(area, buf);
}

pub(super) fn render_field_label(label: &'static str, active: bool, area: Rect, buf: &mut Buffer) {
    let style = if active {
        Style::default()
            .fg(accent_color())
            .bg(modal_bg())
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(muted_color()).bg(modal_bg())
    };
    Paragraph::new(Span::styled(label, style)).render(area, buf);
}

pub(super) fn render_editor(
    editor: &TextEditor,
    area: Rect,
    active: bool,
    cursor_visible: bool,
    placeholder: Option<&str>,
    buf: &mut Buffer,
) {
    buf.set_style(area, Style::default().fg(text_color()).bg(modal_bg()));
    Paragraph::new(Span::styled(
        ">",
        Style::default().fg(accent_color()).bg(modal_bg()),
    ))
    .render(Rect::new(area.x.saturating_add(1), area.y, 2, 1), buf);
    let input_area = Rect::new(
        area.x.saturating_add(3),
        area.y,
        area.width.saturating_sub(4),
        1,
    );
    if editor.is_empty() {
        render_empty_editor(input_area, active && cursor_visible, placeholder, buf);
        return;
    }

    let mut textarea = editor.textarea().clone();
    textarea.set_style(Style::default().fg(text_color()).bg(modal_bg()));
    if !active || !cursor_visible {
        textarea.set_cursor_style(Style::default().fg(text_color()).bg(modal_bg()));
    }
    (&textarea).render(input_area, buf);
}

pub(in crate::ui) fn render_modal_frame(modal: Rect, buf: &mut Buffer) -> Rect {
    Clear.render(modal, buf);
    buf.set_style(modal, Style::default().fg(text_color()).bg(modal_bg()));
    let block = modal_block();
    let inner = block.inner(modal);
    block.render(modal, buf);
    buf.set_style(inner, Style::default().fg(text_color()).bg(modal_bg()));
    inner
}

pub(super) fn render_selectable_list(
    lines: Vec<Line<'static>>,
    selected: Option<usize>,
    highlight_symbol: &'static str,
    area: Rect,
    base_style: Style,
    buf: &mut Buffer,
) {
    buf.set_style(area, base_style);
    let selected = selected.filter(|index| *index < lines.len());
    let items = lines
        .into_iter()
        .enumerate()
        .map(|(index, line)| {
            ListItem::new(if Some(index) == selected {
                selected_line(line)
            } else {
                line
            })
        })
        .collect::<Vec<_>>();
    let list = List::new(items)
        .style(base_style)
        .highlight_style(selection_fill())
        .highlight_symbol(highlight_symbol)
        .highlight_spacing(HighlightSpacing::Always);
    let mut state = ListState::default().with_selected(selected);
    StatefulWidget::render(list, area, buf, &mut state);
}

pub(super) fn modal_block() -> Block<'static> {
    Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(theme::modal_border_style())
        .style(Style::default().fg(text_color()).bg(modal_bg()))
}

pub(super) fn empty_list_line(message: &str, row_width: u16) -> Line<'static> {
    Line::from(Span::styled(
        pad_to_width(message.to_string(), row_width),
        Style::default().fg(subtle_color()).bg(modal_bg()),
    ))
}

fn selection_fill() -> Style {
    Style::default().fg(app_bg()).bg(accent_color())
}

pub(in crate::ui) fn selected_line(mut line: Line<'static>) -> Line<'static> {
    line.style = selection_fill();
    for span in &mut line.spans {
        let secondary = span.style.add_modifier.contains(Modifier::DIM)
            || span.style.fg.is_some_and(|fg| fg != text_color());
        let weight = if secondary {
            Modifier::empty()
        } else {
            Modifier::BOLD
        };
        span.style = span
            .style
            .patch(selection_fill())
            .add_modifier(weight)
            .remove_modifier(Modifier::DIM);
    }
    line
}

pub(super) fn justify_between(left: &str, right: &str, row_width: u16) -> String {
    let width = usize::from(row_width);
    let left_width = usize::from(left.cell_width());
    let right_width = usize::from(right.cell_width());

    if left_width + right_width >= width {
        return pad_to_width(format!("{left} {right}"), row_width);
    }

    let gap = width.saturating_sub(left_width + right_width);
    format!("{left}{}{right}", " ".repeat(gap))
}

pub(in crate::ui) fn key_hints(text: &str, base: Style) -> Line<'static> {
    let dim = base.fg(subtle_color());
    let key = base.fg(accent_color());
    let mut spans = Vec::new();
    for (index, item) in text.split(" · ").enumerate() {
        if index > 0 {
            spans.push(Span::styled(" · ", dim));
        }
        match item.split_once(' ') {
            Some((hint, label)) => {
                spans.push(Span::styled(hint.to_string(), key));
                spans.push(Span::styled(format!(" {label}"), dim));
            }
            None => spans.push(Span::styled(item.to_string(), dim)),
        }
    }
    Line::from(spans)
}

pub(super) fn selectable_row_width(row_width: u16, highlight_symbol: &str) -> u16 {
    row_width.saturating_sub(highlight_symbol.cell_width())
}

fn header_ornament_spans(width: usize) -> Vec<Span<'static>> {
    (0..width)
        .map(|_| {
            Span::styled(
                DIALOG_HEADER_ORNAMENT,
                Style::default().fg(accent_color()).bg(modal_bg()),
            )
        })
        .collect()
}

fn render_empty_editor(
    area: Rect,
    cursor_visible: bool,
    placeholder: Option<&str>,
    buf: &mut Buffer,
) {
    if cursor_visible {
        Paragraph::new(Span::styled(" ", cursor_style()))
            .render(Rect::new(area.x, area.y, 1, 1), buf);
    }
    if let Some(placeholder) = placeholder {
        Paragraph::new(Span::styled(
            placeholder.to_string(),
            Style::default().fg(subtle_color()).bg(modal_bg()),
        ))
        .render(
            Rect::new(
                area.x.saturating_add(1),
                area.y,
                area.width.saturating_sub(1),
                1,
            ),
            buf,
        );
    }
}

const MIN_DIALOG_WIDTH: u16 = 32;
const MIN_DIALOG_HEIGHT: u16 = 9;
const HINT_GAP: &str = "   ";

pub(crate) const fn dialog_too_small(area: Rect) -> bool {
    area.width < MIN_DIALOG_WIDTH || area.height < MIN_DIALOG_HEIGHT
}

pub(super) struct FamilyFrame {
    pub title: String,
    pub badge: String,
    pub width: u16,
    pub body_rows: u16,
    pub band_rows: u16,
    pub hints: Vec<(&'static str, &'static str)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FamilyLayout {
    pub modal: Rect,
    /// The full inner width; the search editor draws its own prompt inset.
    pub search: Rect,
    pub body: Rect,
    pub band: Rect,
    pub footer: Rect,
    /// Rows below the search strip and above the band.
    pub dividers: Option<(u16, u16)>,
}

/// Input paging and rendering share this geometry; `None` when the terminal is too small.
pub(super) fn family_layout(frame: &FamilyFrame, area: Rect) -> Option<FamilyLayout> {
    if dialog_too_small(area) {
        return None;
    }
    let margin_x = if area.width > 60 { 4 } else { 0 };
    let width = frame
        .width
        .min(area.width.saturating_sub(margin_x))
        .max(MIN_DIALOG_WIDTH);
    let content_width = width.saturating_sub(4);
    let footer_rows = u16::try_from(hint_lines(&frame.hints, content_width, 2).len()).unwrap_or(2);
    let available = area
        .height
        .saturating_sub(if area.height > 16 { 2 } else { 0 });
    let mut band_rows = frame.band_rows;
    // Border, title, search and three dividers.
    let divided_chrome = 7 + band_rows + footer_rows;
    let dividers = available.saturating_sub(divided_chrome) >= 3;
    let chrome = if dividers {
        divided_chrome
    } else {
        4 + band_rows + footer_rows
    };
    if available.saturating_sub(chrome) < 3 {
        band_rows = band_rows.min(1);
    }
    let chrome = chrome - (frame.band_rows - band_rows);
    let height = (chrome + frame.body_rows.max(3)).min(available);
    let modal = Rect::new(
        area.x + (area.width - width) / 2,
        area.y + (area.height - height) / 2,
        width,
        height,
    );
    let inner = modal_block().inner(modal);
    let padded = |y: u16, rows: u16| Rect::new(inner.x + 1, y, inner.width.saturating_sub(2), rows);
    let search_y = inner.y + if dividers { 2 } else { 1 };
    let body_y = search_y + if dividers { 2 } else { 1 };
    let footer = padded(inner.bottom().saturating_sub(footer_rows), footer_rows);
    let band = padded(footer.y.saturating_sub(band_rows), band_rows);
    let band_divider = band.y.saturating_sub(1);
    let body_bottom = if dividers { band_divider } else { band.y };
    Some(FamilyLayout {
        modal,
        search: Rect::new(inner.x, search_y, inner.width, 1),
        body: padded(body_y, body_bottom.saturating_sub(body_y)),
        band,
        footer,
        dividers: dividers.then_some((search_y + 1, band_divider)),
    })
}

pub(super) fn render_family_frame(
    frame: &FamilyFrame,
    area: Rect,
    buf: &mut Buffer,
) -> Option<FamilyLayout> {
    let Some(layout) = family_layout(frame, area) else {
        render_too_small(area, buf);
        return None;
    };
    let inner = render_modal_frame(layout.modal, buf);
    let title = Rect::new(inner.x + 1, inner.y, inner.width.saturating_sub(2), 1);
    if let Some((below_search, above_band)) = layout.dividers {
        for y in [inner.y + 1, below_search, above_band] {
            render_divider(Rect::new(inner.x, y, inner.width, 1), buf);
            buf[(layout.modal.x, y)].set_symbol("├");
            buf[(layout.modal.right() - 1, y)].set_symbol("┤");
        }
    }
    render_title(&frame.title, &frame.badge, title, buf);
    Paragraph::new(hint_lines(&frame.hints, layout.footer.width, 2)).render(layout.footer, buf);
    Some(layout)
}

fn render_too_small(area: Rect, buf: &mut Buffer) {
    let inner = render_modal_frame(area, buf);
    Paragraph::new("Terminal too small. Resize or Esc.")
        .style(Style::default().fg(text_color()).bg(modal_bg()))
        .wrap(Wrap { trim: true })
        .render(inner, buf);
}

pub(super) fn render_divider(area: Rect, buf: &mut Buffer) {
    Paragraph::new("─".repeat(usize::from(area.width)))
        .style(theme::modal_border_style())
        .render(area, buf);
}

fn render_title(title: &str, badge: &str, area: Rect, buf: &mut Buffer) {
    let line = row_line(
        vec![Span::styled(
            title.to_string(),
            theme::dialog_title_style().bg(modal_bg()),
        )],
        vec![Span::styled(
            badge.to_string(),
            Style::default().fg(subtle_color()).bg(modal_bg()),
        )],
        area.width,
    );
    Paragraph::new(line).render(area, buf);
}

/// Hints that do not fit are dropped, so put important ones first; the last (Escape) always stays.
pub(super) fn hint_lines(
    hints: &[(&str, &str)],
    width: u16,
    max_rows: usize,
) -> Vec<Line<'static>> {
    let width = usize::from(width);
    let gap = HINT_GAP.len();
    let item_width = |(key, label): &(&str, &str)| {
        usize::from(key.cell_width()) + 1 + usize::from(label.cell_width())
    };
    let line_width = |line: &[&(&str, &str)]| {
        line.iter().map(|hint| item_width(hint)).sum::<usize>() + gap * line.len().saturating_sub(1)
    };
    let Some((last, rest)) = hints.split_last() else {
        return Vec::new();
    };
    let mut lines: Vec<Vec<&(&str, &str)>> = Vec::new();
    for hint in rest {
        let fits_last = lines
            .last()
            .is_some_and(|line| line_width(line) + gap + item_width(hint) <= width);
        if fits_last {
            lines.last_mut().expect("checked above").push(hint);
        } else if lines.len() < max_rows && item_width(hint) <= width {
            lines.push(vec![hint]);
        }
    }
    let fits = |line: &[&(&str, &str)]| line_width(line) + gap + item_width(last) <= width;
    let rows = lines.len();
    match lines.last_mut() {
        Some(line) if fits(line) => line.push(last),
        _ if rows < max_rows => lines.push(vec![last]),
        Some(line) => {
            while !line.is_empty() && !fits(line) {
                line.pop();
            }
            line.push(last);
        }
        None => {}
    }
    let base = Style::default().bg(modal_bg());
    lines
        .into_iter()
        .map(|line| {
            let mut spans = Vec::new();
            for (index, (key, label)) in line.into_iter().enumerate() {
                if index > 0 {
                    spans.push(Span::styled(HINT_GAP, base));
                }
                spans.push(Span::styled((*key).to_string(), base.fg(accent_color())));
                spans.push(Span::styled(format!(" {label}"), base.fg(subtle_color())));
            }
            Line::from(spans)
        })
        .collect()
}

/// The badge keeps its space; left text is truncated.
pub(super) fn row_line(
    left: Vec<Span<'static>>,
    right: Vec<Span<'static>>,
    width: u16,
) -> Line<'static> {
    let width = usize::from(width);
    let right_width: usize = right
        .iter()
        .map(|span| usize::from(span.content.cell_width()))
        .sum();
    let right_width = if right_width + 1 > width {
        0
    } else {
        right_width
    };
    let budget = width.saturating_sub(if right_width == 0 { 0 } else { right_width + 1 });
    let mut spans = Vec::new();
    let mut used = 0;
    for span in left {
        let span_width = usize::from(span.content.cell_width());
        if used + span_width <= budget {
            used += span_width;
            spans.push(span);
        } else {
            let text = truncate_to_width_with_ellipsis(&span.content, budget - used);
            used += usize::from(text.as_str().cell_width());
            spans.push(Span::styled(text, span.style));
            break;
        }
    }
    let gap = width.saturating_sub(used + right_width);
    spans.push(Span::styled(
        " ".repeat(gap),
        Style::default().bg(modal_bg()),
    ));
    if right_width > 0 {
        spans.extend(right);
    }
    Line::from(spans)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RowFocus {
    Focused,
    Marked,
}

/// The caller keeps the highlighted row in the window; lines must be two cells narrower than `area`.
pub(super) fn render_rows(
    lines: Vec<Line<'static>>,
    selected: Option<usize>,
    start: usize,
    focus: RowFocus,
    area: Rect,
    buf: &mut Buffer,
) {
    if area.is_empty() {
        return;
    }
    buf.set_style(area, Style::default().fg(text_color()).bg(modal_bg()));
    for (row, (index, line)) in lines
        .into_iter()
        .enumerate()
        .skip(start)
        .take(usize::from(area.height))
        .enumerate()
    {
        let highlighted = Some(index) == selected;
        let (marker, line) = match (highlighted, focus) {
            (true, RowFocus::Focused) => (DIALOG_SELECTION_SYMBOL, selected_line(line)),
            (true, RowFocus::Marked) => ("› ", line),
            (false, _) => ("  ", line),
        };
        let marker_style = if highlighted && focus == RowFocus::Focused {
            selection_fill()
        } else {
            Style::default().fg(accent_color()).bg(modal_bg())
        };
        let mut spans = vec![Span::styled(marker, marker_style)];
        spans.extend(line.spans);
        let row_area = Rect::new(
            area.x,
            area.y + u16::try_from(row).unwrap_or(0),
            area.width,
            1,
        );
        let mut line = Line::from(spans);
        if highlighted && focus == RowFocus::Focused {
            line.style = selection_fill();
        }
        Paragraph::new(line).render(row_area, buf);
    }
}

pub(super) fn render_message(
    message: &str,
    color: ratatui::style::Color,
    area: Rect,
    buf: &mut Buffer,
) {
    Paragraph::new(message.to_string())
        .style(Style::default().fg(color).bg(modal_bg()))
        .wrap(Wrap { trim: true })
        .render(area, buf);
}
