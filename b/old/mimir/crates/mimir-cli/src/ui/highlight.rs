// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Adapted from `OpenAI`'s Rust TUI highlighter under Apache-2.0.

use std::sync::OnceLock;

use super::theme;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use syntect::easy::HighlightLines;
use syntect::highlighting::{FontStyle, Style as SyntectStyle};
use syntect::parsing::{SyntaxReference, SyntaxSet};
use syntect::util::LinesWithEndings;

static SYNTAX_SET: OnceLock<SyntaxSet> = OnceLock::new();

// Larger blocks render as plain code to stay responsive.
const MAX_HIGHLIGHT_BYTES: usize = 128 * 1024;
const MAX_HIGHLIGHT_LINES: usize = 2_000;
const CODE_BODY_INDENT: &str = "  ";

fn syntax_set() -> &'static SyntaxSet {
    SYNTAX_SET.get_or_init(two_face::syntax::extra_newlines)
}

pub fn highlight_code_to_lines(code: &str, lang: &str) -> Vec<Line<'static>> {
    highlight_code_to_styled_spans(code, lang).map_or_else(
        || plain_code_lines(code),
        |lines| lines.into_iter().map(indented_code_line).collect(),
    )
}
pub fn highlight_code_to_styled_spans(code: &str, lang: &str) -> Option<Vec<Vec<Span<'static>>>> {
    if code.is_empty() {
        return None;
    }
    if code.len() > MAX_HIGHLIGHT_BYTES || code.lines().count() > MAX_HIGHLIGHT_LINES {
        return None;
    }

    let syntax = find_syntax(lang)?;

    let selected_theme = theme::syntect_theme();
    let mut highlighter = HighlightLines::new(syntax, &selected_theme);
    let mut highlighted_lines = Vec::new();

    for line in LinesWithEndings::from(code) {
        let ranges = highlighter.highlight_line(line, syntax_set()).ok()?;
        let mut spans = Vec::new();
        for (style, text) in ranges {
            let text = text.trim_end_matches(['\n', '\r']);
            if text.is_empty() {
                continue;
            }
            spans.push(Span::styled(
                text.to_string(),
                syntect_style_to_ratatui(style),
            ));
        }
        if spans.is_empty() {
            spans.push(Span::raw(String::new()));
        }
        highlighted_lines.push(spans);
    }

    Some(highlighted_lines)
}
fn normalized_language(lang: &str) -> &str {
    match lang.trim() {
        "js" | "mjs" | "cjs" | "jsx" => "javascript",
        "ts" | "mts" | "cts" | "tsx" => "typescript",
        "rs" => "rust",
        "py" => "python",
        "sh" | "zsh" | "shell" => "bash",
        "yml" => "yaml",
        other => other,
    }
}

fn find_syntax(lang: &str) -> Option<&'static SyntaxReference> {
    let normalized = normalized_language(lang);
    if normalized.is_empty() {
        return None;
    }

    syntax_set()
        .find_syntax_by_token(normalized)
        .or_else(|| syntax_set().find_syntax_by_name(normalized))
        .or_else(|| syntax_set().find_syntax_by_extension(normalized))
}

fn syntect_style_to_ratatui(style: SyntectStyle) -> Style {
    let mut ratatui_style = Style::default().fg(Color::Rgb(
        style.foreground.r,
        style.foreground.g,
        style.foreground.b,
    ));

    if style.font_style.contains(FontStyle::BOLD) {
        ratatui_style = ratatui_style.add_modifier(Modifier::BOLD);
    }
    if style.font_style.contains(FontStyle::ITALIC) {
        ratatui_style = ratatui_style.add_modifier(Modifier::ITALIC);
    }
    if style.font_style.contains(FontStyle::UNDERLINE) {
        ratatui_style = ratatui_style.add_modifier(Modifier::UNDERLINED);
    }

    ratatui_style
}

fn plain_code_lines(code: &str) -> Vec<Line<'static>> {
    let mut lines = code
        .lines()
        .map(|line| indented_code_line(vec![Span::raw(line.to_string())]))
        .collect::<Vec<_>>();
    if lines.is_empty() {
        lines.push(indented_code_line(Vec::new()));
    }
    lines
}

fn indented_code_line(mut spans: Vec<Span<'static>>) -> Line<'static> {
    spans.insert(0, Span::raw(CODE_BODY_INDENT));
    Line::from(spans)
}
