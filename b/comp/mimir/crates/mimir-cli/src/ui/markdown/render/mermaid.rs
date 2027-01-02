// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::borrow::Cow;

use ratatui::buffer::CellWidth;
use ratatui::style::Style;
use ratatui::text::{Line, Span};

use super::{MarkdownLine, MarkdownLineKind};
use mermaid_text::layout::LayoutBackend;

// Overriding gaps bypasses `mermaid-text` width compaction, so override only while it fits the width.
pub(super) const COMPACT_FLOWCHART_GAPS: (usize, usize) = (2, 1);

// Caps diagram width on wide terminals; narrower ones clip rows, since wrapping would break the box art.
pub(super) const MAX_MERMAID_RENDER_WIDTH: usize = 150;

// Wide LR/RL diagrams need a smaller target before `mermaid-text` wraps labels; 85 keeps labels readable.
pub(super) const TIGHT_MERMAID_RENDER_WIDTH: usize = 85;

// The native backend can spend seconds compacting large flowcharts, so skip it when far too wide.
pub(super) const NATIVE_FALLBACK_MAX_OVERFLOW_PERCENT: usize = 150;

// Tall diagrams crowd out plan text; beyond this height try a horizontal flowchart, then fall back to source.
pub(super) const MAX_MERMAID_RENDER_HEIGHT: usize = 32;

#[derive(Debug)]
pub(super) enum RenderError {
    Mermaid(mermaid_text::Error),
    TooTall { max_height: usize },
    TooWide { max_width: usize },
}

impl From<mermaid_text::Error> for RenderError {
    fn from(error: mermaid_text::Error) -> Self {
        Self::Mermaid(error)
    }
}

impl std::fmt::Display for RenderError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Mermaid(error) => write!(formatter, "{error}"),
            Self::TooTall { max_height } => write!(
                formatter,
                "rendered diagram exceeds available height ({max_height} rows)"
            ),
            Self::TooWide { max_width } => write!(
                formatter,
                "rendered diagram exceeds available width ({max_width} columns)"
            ),
        }
    }
}

#[must_use]
pub(super) fn is_mermaid_language(language: &str) -> bool {
    language.eq_ignore_ascii_case("mermaid")
}

pub(super) fn render_body(
    source: &str,
    width: u16,
    style: Style,
) -> Result<Vec<MarkdownLine>, RenderError> {
    let max_width = render_width_for_terminal(width);
    let rendered = render_best_fit(source, max_width)?;

    Ok(rendered
        .lines()
        .map(|line| {
            MarkdownLine::new(
                Line::from(Span::styled(line.to_owned(), style)),
                MarkdownLineKind::Preformatted,
                None,
            )
        })
        .collect())
}

#[must_use]
pub(super) fn render_width_for_terminal(width: u16) -> usize {
    usize::from(width.max(1)).min(MAX_MERMAID_RENDER_WIDTH)
}

#[must_use]
pub(super) fn tight_render_width(max_width: usize) -> usize {
    max_width.min(TIGHT_MERMAID_RENDER_WIDTH)
}

fn render_best_fit(source: &str, max_width: usize) -> Result<String, RenderError> {
    let mut active_source = Cow::Borrowed(source);
    let mut rendered = render_compact(source, max_width)?;

    if rendered_exceeds_height(&rendered)
        && let Some(left_to_right_source) = left_to_right_source(source)
        && let Ok(candidate) = render_compact(&left_to_right_source, max_width)
        && rendered_height(&candidate) < rendered_height(&rendered)
    {
        active_source = Cow::Owned(left_to_right_source);
        rendered = candidate;
    }

    if rendered_fits(&rendered, max_width) {
        return Ok(rendered);
    }
    if rendered_fits_width(&rendered, max_width) {
        return Err(RenderError::TooTall {
            max_height: MAX_MERMAID_RENDER_HEIGHT,
        });
    }

    keep_narrower(
        &mut rendered,
        render_width_compacted(&active_source, max_width, LayoutBackend::default())?,
    );

    if rendered_fits(&rendered, max_width) {
        return Ok(rendered);
    }
    if rendered_fits_width(&rendered, max_width) {
        return Err(RenderError::TooTall {
            max_height: MAX_MERMAID_RENDER_HEIGHT,
        });
    }

    if should_try_native_fallback(&rendered, max_width) {
        keep_narrower(
            &mut rendered,
            render_width_compacted(
                &active_source,
                tight_render_width(max_width),
                LayoutBackend::Native,
            )?,
        );
    }

    if rendered_fits(&rendered, max_width) {
        Ok(rendered)
    } else if rendered_fits_width(&rendered, max_width) {
        Err(RenderError::TooTall {
            max_height: MAX_MERMAID_RENDER_HEIGHT,
        })
    } else {
        Err(RenderError::TooWide { max_width })
    }
}

fn render_compact(source: &str, max_width: usize) -> Result<String, mermaid_text::Error> {
    mermaid_text::render_with_options(
        source,
        &mermaid_text::RenderOptions {
            max_width: Some(max_width),
            gaps_override: Some(COMPACT_FLOWCHART_GAPS),
            ..mermaid_text::RenderOptions::default()
        },
    )
}

fn render_width_compacted(
    source: &str,
    max_width: usize,
    backend: LayoutBackend,
) -> Result<String, mermaid_text::Error> {
    mermaid_text::render_with_options(
        source,
        &mermaid_text::RenderOptions {
            max_width: Some(max_width),
            backend,
            ..mermaid_text::RenderOptions::default()
        },
    )
}

fn keep_narrower(rendered: &mut String, candidate: String) {
    if rendered_width(&candidate) < rendered_width(rendered) {
        *rendered = candidate;
    }
}

fn rendered_fits_width(rendered: &str, max_width: usize) -> bool {
    rendered
        .lines()
        .all(|line| rendered_line_width(line) <= max_width)
}

fn rendered_fits(rendered: &str, max_width: usize) -> bool {
    rendered_fits_width(rendered, max_width) && !rendered_exceeds_height(rendered)
}

fn rendered_exceeds_height(rendered: &str) -> bool {
    rendered_height(rendered) > MAX_MERMAID_RENDER_HEIGHT
}

fn rendered_height(rendered: &str) -> usize {
    rendered.lines().count()
}

fn rendered_width(rendered: &str) -> usize {
    rendered.lines().map(rendered_line_width).max().unwrap_or(0)
}

#[must_use]
pub(super) fn should_try_native_fallback(rendered: &str, max_width: usize) -> bool {
    rendered_width(rendered) <= max_width.saturating_mul(NATIVE_FALLBACK_MAX_OVERFLOW_PERCENT) / 100
}

fn rendered_line_width(line: &str) -> usize {
    line.chars().map(char_width).sum()
}

#[must_use]
pub(super) fn left_to_right_source(source: &str) -> Option<String> {
    let mut rewritten = Vec::new();
    let mut replaced = false;

    for line in source.lines() {
        if !replaced && !line.trim().is_empty() {
            let rewritten_line = left_to_right_line(line)?;
            rewritten.push(rewritten_line);
            replaced = true;
        } else {
            rewritten.push(line.to_string());
        }
    }

    replaced.then(|| rewritten.join("\n"))
}

fn left_to_right_line(line: &str) -> Option<String> {
    let leading_len = line.len().saturating_sub(line.trim_start().len());
    let trimmed = &line[leading_len..];
    let (keyword, rest) = trimmed
        .strip_prefix("flowchart")
        .map(|rest| ("flowchart", rest))
        .or_else(|| trimmed.strip_prefix("graph").map(|rest| ("graph", rest)))?;
    let direction_start = rest.find(|ch: char| !ch.is_whitespace())?;
    let after_spacing = &rest[direction_start..];
    let direction_len = after_spacing
        .find(|ch: char| ch.is_whitespace() || ch == ';')
        .unwrap_or(after_spacing.len());
    let direction = &after_spacing[..direction_len];
    if direction.eq_ignore_ascii_case("LR") || direction.eq_ignore_ascii_case("RL") {
        return None;
    }
    if !matches!(direction.to_ascii_uppercase().as_str(), "TD" | "TB" | "BT") {
        return None;
    }

    let suffix = &after_spacing[direction_len..];
    let leading = &line[..leading_len];
    let spacing = &rest[..direction_start];
    Some(format!("{leading}{keyword}{spacing}LR{suffix}"))
}

fn char_width(ch: char) -> usize {
    let mut buffer = [0; 4];
    usize::from(ch.encode_utf8(&mut buffer).cell_width())
}
