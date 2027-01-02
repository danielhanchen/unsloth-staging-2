// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Clear, Paragraph, Widget},
};

use crate::file_reference::{
    MentionKind, MentionMatch, MentionPicker, MentionSearchMode, MentionSelection,
};
use crate::ui::text::width::truncate_to_width_with_ellipsis;

use super::{
    layout::pad_to_width,
    overlays::key_hints,
    overlays::selected_line,
    theme::{accent_color, app_bg, link_color, subtle_color, text_color},
};

const MENTION_MENU_MAX_ROWS: u16 = 8;
const MENTION_HIGHLIGHT_SYMBOL: &str = "→ ";
const MENTION_SCROLL_GUTTER_WIDTH: u16 = 2;
const MENTION_TAG_GAP: &str = "  ";
const MENTION_TRUNCATION_MARK: &str = "…";
const MENTION_FOOTER_HINT: &str = "enter insert · esc close · ←/→ switch search modes";
const MENTION_FOOTER_HINT_COMPACT: &str = "enter insert · esc close · ←/→ modes";

pub(super) fn mention_picker_height(picker: &MentionPicker, available_rows: u16) -> u16 {
    if picker.is_active() {
        mention_menu_layout(picker, available_rows).row_count
    } else {
        0
    }
}

pub(super) fn render_mention_picker(
    picker: &MentionPicker,
    menu_area: Option<Rect>,
    buf: &mut Buffer,
) {
    let Some(menu_area) = menu_area.filter(|area| !area.is_empty()) else {
        return;
    };

    Clear.render(menu_area, buf);
    buf.set_style(menu_area, Style::default().fg(text_color()).bg(app_bg()));
    let menu_layout = mention_menu_layout(picker, menu_area.height);
    let list_area = menu_area;
    let content_width = list_area.width.saturating_sub(MENTION_SCROLL_GUTTER_WIDTH);

    let lines = mention_lines(
        picker,
        content_width.saturating_sub(MENTION_HIGHLIGHT_SYMBOL.cell_width()),
        menu_layout.match_rows,
    );
    for (index, line) in lines.into_iter().enumerate() {
        let y = list_area
            .y
            .saturating_add(u16::try_from(index).unwrap_or(u16::MAX));
        let content_bottom = if menu_layout.has_footer {
            list_area
                .bottom()
                .saturating_sub(1)
                .saturating_sub(menu_layout.footer_gap_rows)
        } else {
            list_area.bottom()
        };
        if y >= content_bottom {
            break;
        }
        line.render(Rect::new(list_area.x, y, content_width, 1), buf);
    }
    if menu_layout.has_footer {
        let footer_y = list_area.bottom().saturating_sub(1);
        Paragraph::new(footer_line(picker.mode(), content_width))
            .render(Rect::new(list_area.x, footer_y, content_width, 1), buf);
    }
    render_scroll_indicators(
        picker,
        Rect::new(
            list_area.x,
            list_area.y,
            list_area.width,
            menu_layout.match_rows,
        ),
        buf,
    );
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MentionMenuLayout {
    row_count: u16,
    match_rows: u16,
    has_footer: bool,
    footer_gap_rows: u16,
}

fn mention_menu_layout(picker: &MentionPicker, available_rows: u16) -> MentionMenuLayout {
    let capped_rows = available_rows.min(MENTION_MENU_MAX_ROWS);
    let has_footer = capped_rows >= 2;
    let footer_gap_rows = u16::from(capped_rows >= 3);
    let available_match_rows = capped_rows
        .saturating_sub(u16::from(has_footer))
        .saturating_sub(footer_gap_rows);
    let matches = picker.mention_rows().len();
    let match_rows = u16::try_from(matches.max(1))
        .unwrap_or(u16::MAX)
        .min(available_match_rows);
    MentionMenuLayout {
        row_count: match_rows
            .saturating_add(footer_gap_rows)
            .saturating_add(u16::from(has_footer)),
        match_rows,
        has_footer,
        footer_gap_rows,
    }
}

fn mention_lines(
    picker: &MentionPicker,
    row_width: u16,
    max_match_rows: u16,
) -> Vec<Line<'static>> {
    let matches = picker.mention_rows();
    if matches.is_empty() {
        let label = if picker.snapshot().walk_complete || !picker.mode().accepts_filesystem() {
            "no matches"
        } else {
            "loading..."
        };
        return vec![Line::from(Span::styled(
            pad_to_width(label.to_string(), row_width),
            Style::default().fg(subtle_color()),
        ))];
    }

    let mut lines = Vec::new();
    let max_match_rows = usize::from(max_match_rows);
    let first_visible = picker
        .selected_index()
        .saturating_add(1)
        .saturating_sub(max_match_rows);
    for (index, mention_match) in matches
        .iter()
        .enumerate()
        .skip(first_visible)
        .take(max_match_rows)
    {
        lines.push(mention_line(
            mention_match,
            index == picker.selected_index(),
            row_width,
            picker.mode(),
        ));
    }

    lines
}

fn mention_line(
    mention_match: &MentionMatch,
    selected: bool,
    row_width: u16,
    mode: MentionSearchMode,
) -> Line<'static> {
    let marker = if selected {
        MENTION_HIGHLIGHT_SYMBOL
    } else {
        "  "
    };
    let mut spans = vec![Span::raw(marker)];

    let mut display = renderable_mention_text(&mention_match.display_name);
    if mention_match.kind == MentionKind::Directory {
        display.push('/');
    }

    let primary_style = Style::default().fg(text_color());
    let detail_style = Style::default().fg(subtle_color());
    let tag = (mode != MentionSearchMode::Filesystem).then(|| {
        let kind = mention_kind_label(mention_match.kind);
        if let MentionSelection::Skill(skill) = &mention_match.selection
            && let Some(source) = mimir_tools::prompt_context::skill_plugin_label(&skill.meta.name)
        {
            let source_width =
                usize::from(row_width).saturating_sub(usize::from(kind.cell_width()) + 10);
            let source = truncate_to_width_with_ellipsis(source, source_width);
            if !source.is_empty() {
                return format!("{source} · {kind}");
            }
        }
        kind.to_owned()
    });
    let tag_width = tag
        .as_ref()
        .map_or(0usize, |tag| usize::from(tag.cell_width()));
    let tag_gap_width = tag
        .as_ref()
        .map_or(0usize, |_| usize::from(MENTION_TAG_GAP.cell_width()));
    let content_width = usize::from(row_width).saturating_sub(tag_width + tag_gap_width);
    let description = if mode == MentionSearchMode::Filesystem {
        None
    } else {
        mention_match
            .description
            .as_ref()
            .map(|value| format!(" - {}", renderable_mention_text(value)))
    };
    let used_width = push_mention_content_spans(
        &mut spans,
        &display,
        description.as_deref(),
        content_width,
        primary_style,
        detail_style,
    );

    let padding = usize::from(row_width).saturating_sub(used_width.saturating_add(tag_width));
    spans.push(Span::raw(" ".repeat(padding)));
    if let Some(tag) = tag {
        spans.push(Span::styled(tag, kind_style(mention_match.kind)));
    }
    let line = Line::from(spans);
    if selected { selected_line(line) } else { line }
}

fn renderable_mention_text(value: &str) -> String {
    value
        .chars()
        .map(|character| {
            if character.is_control() {
                ' '
            } else {
                character
            }
        })
        .collect()
}

fn push_mention_content_spans(
    spans: &mut Vec<Span<'static>>,
    display: &str,
    description: Option<&str>,
    max_width: usize,
    primary_style: Style,
    detail_style: Style,
) -> usize {
    let display_width = usize::from(display.cell_width());
    if display_width <= max_width && max_width - display_width <= 3 {
        spans.push(Span::styled(display.to_owned(), primary_style));
        return display_width;
    }
    let mut full_text = display.to_string();
    if let Some(description) = description {
        full_text.push_str(description);
    }

    let visible_text = truncate_mention_content(&full_text, max_width);
    let width = usize::from(visible_text.as_str().cell_width());
    if visible_text.is_empty() {
        return 0;
    }

    if let Some(prefix) = visible_text.strip_suffix(MENTION_TRUNCATION_MARK) {
        if prefix.len() < display.len() {
            spans.push(Span::styled(visible_text, primary_style));
            return width;
        }

        spans.push(Span::styled(display.to_string(), primary_style));
        let mut visible_description = prefix[display.len()..].to_string();
        visible_description.push_str(MENTION_TRUNCATION_MARK);
        if !visible_description.is_empty() {
            spans.push(Span::styled(visible_description, detail_style));
        }
        return width;
    }

    if visible_text.len() <= display.len() {
        spans.push(Span::styled(visible_text, primary_style));
    } else {
        spans.push(Span::styled(display.to_string(), primary_style));
        spans.push(Span::styled(
            visible_text[display.len()..].to_string(),
            detail_style,
        ));
    }
    width
}

fn truncate_mention_content(text: &str, max_width: usize) -> String {
    if max_width == 0 {
        return String::new();
    }
    if usize::from(text.cell_width()) <= max_width {
        return text.to_string();
    }

    let ellipsis_width = usize::from(MENTION_TRUNCATION_MARK.cell_width());
    if max_width <= ellipsis_width {
        return MENTION_TRUNCATION_MARK.to_string();
    }

    let mut output = String::new();
    let mut width = 0usize;
    let content_width = max_width - ellipsis_width;
    for character in text.chars() {
        let character_width = usize::from(character.to_string().cell_width());
        if width.saturating_add(character_width) > content_width {
            break;
        }
        output.push(character);
        width = width.saturating_add(character_width);
    }
    output.push_str(MENTION_TRUNCATION_MARK);
    output
}

fn mention_kind_label(kind: MentionKind) -> &'static str {
    match kind {
        MentionKind::Skill => "Skill",
        MentionKind::Subagent => "Agent",
        MentionKind::File => "File",
        MentionKind::Directory => "Dir",
        MentionKind::Completion => "Plugin",
    }
}

fn kind_style(kind: MentionKind) -> Style {
    match kind {
        MentionKind::Skill => Style::default().fg(subtle_color()),
        MentionKind::Subagent | MentionKind::Completion => Style::default().fg(accent_color()),
        MentionKind::File => Style::default().fg(link_color()),
        MentionKind::Directory => Style::default().fg(text_color()),
    }
}

fn footer_line(active: MentionSearchMode, row_width: u16) -> Line<'static> {
    let row_width = usize::from(row_width);
    let modes = [
        MentionSearchMode::All,
        MentionSearchMode::Filesystem,
        MentionSearchMode::Skills,
        MentionSearchMode::Subagents,
    ];
    let full_modes_fit = footer_modes_width(active, &modes, false) <= row_width;
    let compact = !full_modes_fit;
    let show_all_modes = full_modes_fit || footer_modes_width(active, &modes, true) <= row_width;
    let mut mode_spans = Vec::new();
    let visible_modes = if show_all_modes {
        modes.as_slice()
    } else {
        std::slice::from_ref(&active)
    };
    for (index, mode) in visible_modes.iter().copied().enumerate() {
        if index > 0 {
            mode_spans.push(Span::raw("  "));
        }
        let label = footer_mode_label(mode, compact);
        let label = if mode == active {
            format!("[{label}]")
        } else {
            label.to_string()
        };
        let label = if show_all_modes {
            label
        } else {
            truncate_mention_content(&label, row_width)
        };
        let style = if mode == active {
            Style::default()
                .fg(accent_color())
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(subtle_color())
        };
        mode_spans.push(Span::styled(label, style));
    }

    let mode_width = spans_width(&mode_spans);
    let available_hint_width = row_width.saturating_sub(mode_width.saturating_add(1));
    let hint = footer_hint_for_width(available_hint_width);
    let hint_width = usize::from(hint.as_str().cell_width());

    let mut spans = Vec::new();
    spans.extend(key_hints(&hint, Style::default()).spans);
    let padding = row_width.saturating_sub(hint_width.saturating_add(mode_width));
    spans.push(Span::raw(" ".repeat(padding)));
    spans.extend(mode_spans);
    Line::from(spans)
}

fn footer_modes_width(
    active: MentionSearchMode,
    modes: &[MentionSearchMode],
    compact: bool,
) -> usize {
    modes
        .iter()
        .enumerate()
        .map(|(index, mode)| {
            let gap = usize::from(index > 0) * usize::from("  ".cell_width());
            let brackets = usize::from(*mode == active) * 2;
            gap + usize::from(footer_mode_label(*mode, compact).cell_width()) + brackets
        })
        .sum()
}

const fn footer_mode_label(mode: MentionSearchMode, compact: bool) -> &'static str {
    match (mode, compact) {
        (MentionSearchMode::All, false) => "All Results",
        (MentionSearchMode::Filesystem, false) => "Filesystem Only",
        (MentionSearchMode::Skills, false | true) => "Skills",
        (MentionSearchMode::Subagents, false) => "Subagents",
        (MentionSearchMode::All, true) => "All",
        (MentionSearchMode::Filesystem, true) => "Files",
        (MentionSearchMode::Subagents, true) => "Agents",
    }
}

fn footer_hint_for_width(width: usize) -> String {
    if width == 0 {
        return String::new();
    }
    if usize::from(MENTION_FOOTER_HINT.cell_width()) <= width {
        return MENTION_FOOTER_HINT.to_string();
    }
    if usize::from(MENTION_FOOTER_HINT_COMPACT.cell_width()) <= width {
        return MENTION_FOOTER_HINT_COMPACT.to_string();
    }
    truncate_mention_content(MENTION_FOOTER_HINT_COMPACT, width)
}

fn spans_width(spans: &[Span<'_>]) -> usize {
    spans.iter().fold(0usize, |width, span| {
        width.saturating_add(usize::from(span.content.cell_width()))
    })
}

fn render_scroll_indicators(picker: &MentionPicker, area: Rect, buf: &mut Buffer) {
    if area.width == 0 || area.height == 0 {
        return;
    }

    let matches = picker.mention_rows().len();
    let up_active = picker.selected_index() > 0;
    let down_active = picker.selected_index().saturating_add(1) < matches;
    let x = area.right().saturating_sub(1);
    let up_y = area.y;
    let down_y = area.y.saturating_add(1);

    buf[(x, up_y)]
        .set_symbol("↑")
        .set_style(scroll_indicator_style(up_active));
    if down_y < area.bottom() {
        buf[(x, down_y)]
            .set_symbol("↓")
            .set_style(scroll_indicator_style(down_active));
    }
}

fn scroll_indicator_style(active: bool) -> Style {
    if active {
        Style::default()
            .fg(accent_color())
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(subtle_color())
    }
}
