// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use ratatui::style::{Color, Style};
use ratatui::text::{Line, Span};

use crate::ui::hyperlink::LinkedLine;
use crate::ui::theme;

pub(super) const RAIL: &str = "▌";
/// Rail plus padding before the content.
const LEFT_COLUMNS: usize = 3;
const RIGHT_COLUMNS: usize = 2;
const MIN_BAND_WIDTH: usize = 24;

pub(super) const fn inner_width(width: usize) -> usize {
    if width >= MIN_BAND_WIDTH {
        width - LEFT_COLUMNS - RIGHT_COLUMNS
    } else if width == 0 {
        1
    } else {
        width
    }
}

pub(super) fn band_bg() -> Color {
    theme::blend_color(theme::app_bg(), theme::accent_color(), 22)
}

/// The status drops first when the row is too narrow.
pub(super) fn header(
    label: Span<'static>,
    title: Line<'static>,
    status: &str,
    inner: usize,
) -> LinkedLine {
    const MIN_TITLE: usize = 8;
    let lead = label.width() + 2;
    let status_width = Line::from(status).width();
    let status = (lead + MIN_TITLE + 2 + status_width <= inner).then_some(status);
    let reserved = lead + status.map_or(0, |_| status_width + 2);
    let title = fit(title, inner.saturating_sub(reserved));
    let title_width = title.width();
    let mut spans = vec![label, Span::raw("  ")];
    spans.extend(title.spans);
    if let Some(status) = status {
        let gap = inner.saturating_sub(lead + title_width + status_width);
        spans.push(Span::raw(" ".repeat(gap)));
        spans.push(Span::styled(status.to_string(), theme::muted_style()));
    }
    LinkedLine::from(Line::from(spans)).truncate(inner)
}

fn fit(line: Line<'static>, width: usize) -> Line<'static> {
    if line.width() <= width {
        return line;
    }
    let style = line.spans.last().map(|span| span.style).unwrap_or_default();
    let mut cut = LinkedLine::from(line)
        .truncate(width.saturating_sub(1))
        .line;
    cut.spans.push(Span::styled("…", style));
    cut
}

pub(super) fn muted(text: &str) -> LinkedLine {
    LinkedLine::from(Line::from(Span::styled(
        text.to_string(),
        theme::muted_style(),
    )))
}

pub(super) fn paint(content: Vec<LinkedLine>, width: usize) -> Vec<LinkedLine> {
    let rows = std::iter::once(LinkedLine::default())
        .chain(content)
        .chain(std::iter::once(LinkedLine::default()));
    if width < MIN_BAND_WIDTH {
        return rows.map(|row| row.truncate(width)).collect();
    }
    let band = band_bg();
    rows.map(|row| band_row(row, width, band)).collect()
}

fn band_row(mut row: LinkedLine, width: usize, band: Color) -> LinkedLine {
    let base = Style::default().bg(band);
    let used = LEFT_COLUMNS + row.line.width();
    for span in &mut row.line.spans {
        span.style = base.patch(span.style);
    }
    let mut row = row
        .prefix(Span::styled(" ".repeat(LEFT_COLUMNS - 1), base))
        .prefix(Span::styled(
            RAIL,
            Style::default().fg(theme::accent_color()).bg(band),
        ));
    if used < width {
        row.line
            .spans
            .push(Span::styled(" ".repeat(width - used), base));
    }
    row.line = row.line.style(base);
    row
}
