// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::collections::BTreeMap;

use chrono::{Datelike, Duration, NaiveDate};
use ratatui::{
    style::{Modifier, Style},
    text::{Line, Span},
};

use crate::ui::theme::{accent_color, muted_color};

fn text(value: impl Into<String>) -> Span<'static> {
    Span::styled(value.into(), Style::default().fg(muted_color()))
}

fn cell(level: u8) -> Span<'static> {
    let glyph = match level {
        0 => "· ",
        1 => "░ ",
        2 => "▒ ",
        3 => "▓ ",
        _ => "█ ",
    };
    let style = Style::default().fg(if level == 0 {
        muted_color()
    } else {
        accent_color()
    });
    Span::styled(
        glyph,
        if level <= 1 {
            style.add_modifier(Modifier::DIM)
        } else {
            style
        },
    )
}

/// Missing days inside the range are zero; dates outside it are blank.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "calendar input is capped at 366 days and rendered output at 53 weeks, so every conversion is bounded"
)]
pub(super) fn activity_calendar(days: &[(NaiveDate, u64)], width: u16) -> Vec<Line<'static>> {
    let values: BTreeMap<_, _> = days.iter().take(366).copied().collect();
    let Some((&first, &last)) = values
        .first_key_value()
        .zip(values.last_key_value())
        .map(|((a, _), (b, _))| (a, b))
    else {
        return vec![];
    };
    let available = usize::from(width.saturating_sub(3) / 2);
    if available < 4 {
        return vec![];
    }
    let Some(end) = last.checked_add_signed(Duration::days(i64::from(
        6 - last.weekday().num_days_from_monday(),
    ))) else {
        return vec![];
    };
    let total = ((end - first).num_days() as usize + 7) / 7;
    let weeks = available.min(total).min(53);
    let Some(start) = end.checked_sub_signed(Duration::days((weeks * 7 - 1) as i64)) else {
        return vec![];
    };
    let peak = values.values().copied().max().unwrap_or(0);
    let mut header = vec![' '; 3 + weeks * 2];
    let mut next = 3;
    for offset in 0..weeks * 7 {
        let date = start + Duration::days(offset as i64);
        if date.day() != 1 {
            continue;
        }
        let col = 3 + offset / 7 * 2;
        if col < next || col + 3 > header.len() {
            continue;
        }
        for (i, c) in date.format("%b").to_string().chars().enumerate() {
            header[col + i] = c;
        }
        next = col + 4;
    }
    let mut rows = vec![Line::from(text(header.into_iter().collect::<String>()))];
    for (weekday, label) in ["Mo ", "   ", "We ", "   ", "Fr ", "   ", "Su "]
        .iter()
        .enumerate()
    {
        let mut row = vec![text(*label)];
        for week in 0..weeks {
            let date = start + Duration::days((week * 7 + weekday) as i64);
            if date < first || date > last {
                row.push(text("  "));
                continue;
            }
            let value = values.get(&date).copied().unwrap_or(0);
            let level = if value == 0 || peak == 0 {
                0
            } else {
                (((u128::from(value) * 4 - 1) / u128::from(peak)) + 1) as u8
            };
            row.push(cell(level));
        }
        rows.push(Line::from(row));
    }
    if width >= 19 {
        let mut legend = vec![text("Less ")];
        legend.extend((0..=4).map(cell));
        legend.push(text("More"));
        rows.push(Line::from(legend));
    }
    rows
}
