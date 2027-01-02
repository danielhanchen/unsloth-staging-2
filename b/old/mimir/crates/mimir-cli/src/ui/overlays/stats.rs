// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod calendar;

use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::{Constraint, Layout, Rect},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::state::{StatsOverlay, StatsPeriod, StatsTab};

use super::super::{
    layout::centered_rect,
    tabs,
    text::{cache_hit_percent, width::truncate_to_width_with_ellipsis},
    theme::{accent_color, modal_bg, muted_color, subtle_color, text_color},
};
use super::shell::{key_hints, render_dialog_header, render_divider, render_modal_frame};

fn cache_hit_label(cache: mimir_memory::CacheTotals) -> String {
    if cache.requests == 0 {
        return "—".to_string();
    }
    if cache.cache_read_reported_requests == 0 {
        return "Unknown".to_string();
    }
    let percent = cache_hit_percent(cache.cache_read_tokens, cache.cache_reported_input_tokens)
        .unwrap_or_else(|| "—".to_string());
    if cache.cache_read_reported_requests < cache.requests {
        format!("{percent}*")
    } else {
        percent
    }
}

/// Averaged over the turns that reported cache telemetry.
fn uncached_per_turn_label(cache: mimir_memory::CacheTotals) -> String {
    if cache.requests > 0 && cache.cache_read_reported_requests == 0 {
        return "Unknown".to_string();
    }
    cache
        .cache_reported_input_tokens
        .checked_sub(cache.cache_read_tokens)
        .and_then(|uncached| uncached.checked_div(cache.cache_read_reported_requests))
        .map_or_else(|| "—".to_string(), format_tokens)
}

fn uncached_input_label(totals: &mimir_memory::UsageTotals) -> String {
    if totals.cache_read_reported_requests < totals.requests {
        return "Unknown".to_string();
    }
    totals
        .input_tokens
        .checked_sub(totals.cache_read_tokens)
        .and_then(|remaining| remaining.checked_sub(totals.cache_write_tokens))
        .map_or_else(|| "—".to_string(), format_tokens)
}

fn cache_read_label(totals: &mimir_memory::UsageTotals) -> String {
    if totals.requests > 0 && totals.cache_read_reported_requests == 0 {
        return "Unknown".to_string();
    }
    let tokens = format_tokens(totals.cache_read_tokens);
    if totals.cache_read_reported_requests < totals.requests {
        format!("{tokens}*")
    } else {
        tokens
    }
}

fn cache_coverage_note(totals: &mimir_memory::UsageTotals, width: u16) -> Line<'static> {
    let note = if totals.requests == 0 {
        String::new()
    } else if totals.cache_read_reported_requests == 0 {
        "Cache telemetry unavailable from these requests.".to_string()
    } else if totals.cache_read_reported_requests < totals.requests {
        if width < 56 {
            format!(
                "* {}/{} requests; reported-input %",
                totals.cache_read_reported_requests, totals.requests
            )
        } else {
            format!(
                "* Cache: {}/{} requests reported; % uses reported input.",
                totals.cache_read_reported_requests, totals.requests
            )
        }
    } else if width < 88 {
        "Cache hit = cached / input of conversation turns.".to_string()
    } else {
        "Cache hit = cached / input of conversation turns; aux = compaction, summaries, routing."
            .to_string()
    };
    Line::from(Span::styled(
        truncate_to_width_with_ellipsis(&note, usize::from(width)),
        Style::default().fg(subtle_color()),
    ))
}

const DIALOG_WIDTH: u16 = 96;
const DIALOG_HEIGHT: u16 = 26;

pub(super) fn render(stats: &StatsOverlay, area: Rect, buf: &mut Buffer) {
    let modal = centered_rect(area, DIALOG_WIDTH, DIALOG_HEIGHT);
    let inner = render_modal_frame(modal, buf);
    let content = Rect::new(
        inner.x.saturating_add(1),
        inner.y,
        inner.width.saturating_sub(2),
        inner.height,
    );
    let [header, navigation, divider, body, footer] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Min(1),
        Constraint::Length(1),
    ])
    .areas(content);

    render_dialog_header("Usage statistics · all sessions", header, buf);
    Paragraph::new(navigation_line(stats, navigation.width))
        .style(Style::default().bg(modal_bg()))
        .render(navigation, buf);
    render_divider(divider, buf);

    if let Some(error) = &stats.error {
        Paragraph::new(Line::from(vec![
            Span::styled(
                "Could not load usage: ",
                Style::default().fg(accent_color()),
            ),
            Span::styled(error.clone(), Style::default().fg(text_color())),
        ]))
        .style(Style::default().bg(modal_bg()))
        .render(body, buf);
    } else if let Some(snapshot) = &stats.snapshot {
        match stats.tab {
            StatsTab::Overview => render_overview(snapshot, stats.period, body, buf),
            StatsTab::Models => render_models(stats, body, buf),
        }
    } else {
        Paragraph::new(Span::styled(
            "Loading usage…",
            Style::default().fg(subtle_color()).bg(modal_bg()),
        ))
        .render(body, buf);
    }

    Paragraph::new(footer_line(footer.width)).render(footer, buf);
}

fn navigation_line(stats: &StatsOverlay, width: u16) -> Line<'static> {
    const PAGES: [&str; 2] = ["Overview", "Models"];
    const PERIODS: [[&str; 4]; 3] = [
        ["All time", "Session", "This week", "This month"],
        ["All", "Session", "Week", "Month"],
        ["A", "D", "W", "M"],
    ];
    let natural = |labels: &[&str]| {
        labels
            .iter()
            .map(|label| usize::from(label.cell_width()) + 3)
            .sum::<usize>()
            .saturating_sub(1)
    };
    let available = usize::from(width);
    let periods = PERIODS
        .iter()
        .find(|periods| natural(&PAGES) + 1 + natural(periods.as_slice()) <= available)
        .unwrap_or(&PERIODS[2]);
    // When space is short the page tabs scroll, so every period stays visible.
    let periods_width = u16::try_from(natural(periods))
        .unwrap_or(u16::MAX)
        .min(width);
    let pages_width = u16::try_from(natural(&PAGES))
        .unwrap_or(u16::MAX)
        .min(width.saturating_sub(periods_width + 1));
    let page = usize::from(stats.tab == StatsTab::Models);
    let period = StatsPeriod::ALL
        .iter()
        .position(|period| *period == stats.period)
        .unwrap_or(0);
    let mut spans = tabs::line(&tabs::strip(PAGES, page, pages_width)).spans;
    spans.push(Span::raw(" ".repeat(usize::from(
        width.saturating_sub(pages_width + periods_width),
    ))));
    spans.extend(tabs::line(&tabs::strip(*periods, period, periods_width)).spans);
    Line::from(spans)
}

fn footer_line(width: u16) -> Line<'static> {
    const GROUPS: [(&str, &str); 4] = [
        ("tab / ← →", "  pages"),
        ("r / 1–4", "  range"),
        ("↑ / ↓", "  models"),
        ("esc", " close"),
    ];
    let base = Style::default().bg(modal_bg());
    let content_width = GROUPS
        .iter()
        .map(|(key, label)| key.chars().count() + label.chars().count())
        .sum::<usize>();
    let available = usize::from(width);
    if available < content_width + GROUPS.len() {
        const COMPACT: &str = "tab pages · r range · ↑/↓ models · esc close";
        if usize::from(COMPACT.cell_width()) <= available {
            return key_hints(COMPACT, base);
        }
        return key_hints(
            &truncate_to_width_with_ellipsis("tab · r · ↑↓ · esc", available),
            base,
        );
    }

    let whitespace = available - content_width;
    let gaps = GROUPS.len() - 1;
    let gap_width = whitespace / gaps;
    let extra = whitespace % gaps;
    let mut spans = Vec::with_capacity(GROUPS.len() * 3);
    for (index, (key, label)) in GROUPS.into_iter().enumerate() {
        spans.push(Span::styled(key, base.fg(accent_color())));
        spans.push(Span::styled(label, base.fg(subtle_color())));
        if index < gaps {
            spans.push(Span::styled(
                " ".repeat(gap_width + usize::from(index < extra)),
                base,
            ));
        }
    }
    Line::from(spans)
}

fn render_overview(
    snapshot: &mimir_memory::UsageSnapshot,
    selected: StatsPeriod,
    area: Rect,
    buf: &mut Buffer,
) {
    let activity = if selected == StatsPeriod::Session {
        &snapshot.session_activity
    } else {
        &snapshot.activity
    };
    if area.width < 24 || area.height < 19 || activity.is_empty() {
        render_compact_overview(snapshot, selected, area, buf);
        return;
    }

    let [label, heatmap, favorite, stats, coverage] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(9),
        Constraint::Length(2),
        Constraint::Length(6),
        Constraint::Length(1),
    ])
    .areas(area);
    Paragraph::new(Span::styled(
        if selected == StatsPeriod::Session {
            "Recent activity · daily tokens · current session"
        } else {
            "Recent activity · daily tokens · all sessions"
        },
        Style::default().fg(muted_color()).bg(modal_bg()),
    ))
    .render(label, buf);
    Paragraph::new(activity_heatmap_lines(activity, heatmap.width))
        .style(Style::default().bg(modal_bg()))
        .render(heatmap, buf);

    let favorite_name = favorite_model(snapshot, selected).unwrap_or_else(|| "n/a".to_string());
    Paragraph::new(Line::from(vec![
        Span::styled(
            "Favorite model: ",
            Style::default().fg(muted_color()).bg(modal_bg()),
        ),
        Span::styled(
            favorite_name,
            Style::default()
                .fg(accent_color())
                .bg(modal_bg())
                .add_modifier(Modifier::BOLD),
        ),
    ]))
    .render(favorite, buf);

    let totals = selected.totals(&snapshot.overview);
    Paragraph::new(cache_coverage_note(totals, coverage.width)).render(coverage, buf);
    let total_tokens = total_tokens(totals);
    let [left, _, right] = Layout::horizontal([
        Constraint::Fill(1),
        Constraint::Length(4),
        Constraint::Fill(1),
    ])
    .areas(stats);
    let left_lines = vec![
        metric_row("Total tokens", total_tokens, left.width),
        metric_text_row("Input (uncached)", uncached_input_label(totals), left.width),
        metric_row("Output", totals.output_tokens, left.width),
        metric_text_row("Cache read", cache_read_label(totals), left.width),
        metric_row("Cache write", totals.cache_write_tokens, left.width),
        metric_text_row(
            "Uncached / turn",
            uncached_per_turn_label(totals.conversation),
            left.width,
        ),
    ];
    let right_lines = vec![
        metric_row("Reasoning", totals.reasoning_tokens, right.width),
        metric_text_row("Sessions", totals.sessions.to_string(), right.width),
        metric_text_row("Requests", totals.requests.to_string(), right.width),
        metric_text_row("Active days", totals.active_days.to_string(), right.width),
        metric_text_row(
            "Cache hit",
            cache_hit_label(totals.conversation),
            right.width,
        ),
        metric_text_row(
            "Aux cache hit",
            cache_hit_label(totals.auxiliary()),
            right.width,
        ),
    ];
    Paragraph::new(left_lines)
        .style(Style::default().bg(modal_bg()))
        .render(left, buf);
    Paragraph::new(right_lines)
        .style(Style::default().bg(modal_bg()))
        .render(right, buf);
}

fn render_compact_overview(
    snapshot: &mimir_memory::UsageSnapshot,
    selected: StatsPeriod,
    area: Rect,
    buf: &mut Buffer,
) {
    let totals = selected.totals(&snapshot.overview);
    let lines = vec![
        Line::from(vec![
            metric("Tokens", format_tokens(total_tokens(totals))),
            Span::raw("    "),
            metric("Requests", totals.requests.to_string()),
            Span::raw("    "),
            metric("Sessions", totals.sessions.to_string()),
        ]),
        metric_text_row(
            "Cache hit",
            cache_hit_label(totals.conversation),
            area.width,
        ),
        metric_text_row(
            "Uncached / turn",
            uncached_per_turn_label(totals.conversation),
            area.width,
        ),
        metric_text_row(
            "Aux cache hit",
            cache_hit_label(totals.auxiliary()),
            area.width,
        ),
        cache_coverage_note(totals, area.width),
        heading("Token breakdown"),
        metric_text_row("Input (uncached)", uncached_input_label(totals), area.width),
        metric_row("Output", totals.output_tokens, area.width),
        metric_row("Reasoning", totals.reasoning_tokens, area.width),
        metric_text_row("Cache read", cache_read_label(totals), area.width),
        metric_row("Cache write", totals.cache_write_tokens, area.width),
    ];
    Paragraph::new(lines)
        .style(Style::default().fg(text_color()).bg(modal_bg()))
        .render(area, buf);
}

fn activity_heatmap_lines(activity: &[mimir_memory::DailyUsage], width: u16) -> Vec<Line<'static>> {
    let days = activity
        .iter()
        .map(|day| (day.date, day.tokens))
        .collect::<Vec<_>>();
    calendar::activity_calendar(&days, width)
}

fn favorite_model(snapshot: &mimir_memory::UsageSnapshot, selected: StatsPeriod) -> Option<String> {
    snapshot
        .models
        .iter()
        .filter(|model| selected.totals(&model.periods).requests > 0)
        .max_by_key(|model| total_tokens(selected.totals(&model.periods)))
        .map(|model| format!("{}/{}", model.provider, model.model))
}

fn total_tokens(totals: &mimir_memory::UsageTotals) -> u64 {
    totals
        .input_tokens
        .saturating_add(totals.output_tokens)
        .saturating_add(totals.reasoning_tokens)
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "the display helper accepts freshly formatted owned values from its callers"
)]
fn metric(label: &'static str, value: String) -> Span<'static> {
    Span::styled(
        format!("{label} {value}"),
        Style::default()
            .fg(text_color())
            .bg(modal_bg())
            .add_modifier(Modifier::BOLD),
    )
}

fn heading(label: &'static str) -> Line<'static> {
    Line::from(Span::styled(
        label,
        Style::default()
            .fg(accent_color())
            .bg(modal_bg())
            .add_modifier(Modifier::BOLD),
    ))
}

fn metric_row(label: &str, value: u64, width: u16) -> Line<'static> {
    metric_text_row(label, format_tokens(value), width)
}

fn metric_text_row(label: &str, value: String, width: u16) -> Line<'static> {
    let spacing = usize::from(width)
        .saturating_sub(label.chars().count() + value.chars().count())
        .max(1);
    Line::from(vec![
        Span::styled(
            label.to_string(),
            Style::default().fg(muted_color()).bg(modal_bg()),
        ),
        Span::raw(" ".repeat(spacing)),
        Span::styled(
            value,
            Style::default()
                .fg(text_color())
                .bg(modal_bg())
                .add_modifier(Modifier::BOLD),
        ),
    ])
}

fn render_models(stats: &StatsOverlay, area: Rect, buf: &mut Buffer) {
    let Some(snapshot) = &stats.snapshot else {
        return;
    };

    let [area, coverage] =
        Layout::vertical([Constraint::Min(1), Constraint::Length(1)]).areas(area);
    Paragraph::new(cache_coverage_note(
        stats.period.totals(&snapshot.overview),
        coverage.width,
    ))
    .render(coverage, buf);
    let mut models = snapshot
        .models
        .iter()
        .filter(|model| stats.period.totals(&model.periods).requests > 0)
        .collect::<Vec<_>>();
    models.sort_by_key(|model| {
        let totals = stats.period.totals(&model.periods);
        std::cmp::Reverse(
            totals
                .input_tokens
                .saturating_add(totals.output_tokens)
                .saturating_add(totals.reasoning_tokens),
        )
    });
    if models.is_empty() {
        Paragraph::new(Span::styled(
            format!("No model requests recorded for {}.", stats.period.label()),
            Style::default().fg(subtle_color()).bg(modal_bg()),
        ))
        .render(area, buf);
        return;
    }
    let compact = area.width < 64;
    let mut lines = vec![model_header(area.width, compact)];
    let rows_per_model = if compact { 2 } else { 1 };
    let visible = (usize::from(area.height.saturating_sub(1)) / rows_per_model).max(1);
    let selected = stats.model_index.min(models.len().saturating_sub(1));
    let start = selected.saturating_sub(visible.saturating_sub(1));
    for model in models.into_iter().skip(start).take(visible) {
        let totals = stats.period.totals(&model.periods);
        let total = totals
            .input_tokens
            .saturating_add(totals.output_tokens)
            .saturating_add(totals.reasoning_tokens);
        let name = format!("{}/{}", model.provider, model.model);
        let style = Style::default().fg(text_color()).bg(modal_bg());
        if compact {
            lines.push(Line::from(Span::styled(
                truncate_to_width_with_ellipsis(&name, usize::from(area.width)),
                style.add_modifier(Modifier::BOLD),
            )));
            lines.push(Line::from(Span::styled(
                format!(
                    "{} tokens · {} hit · {} req",
                    format_tokens(total),
                    cache_hit_label(totals.conversation),
                    totals.requests,
                ),
                style,
            )));
        } else {
            lines.push(Line::from(Span::styled(
                model_columns(
                    &name,
                    &format_tokens(total),
                    &uncached_input_label(totals),
                    &format_tokens(totals.output_tokens),
                    &cache_hit_label(totals.conversation),
                    &totals.requests.to_string(),
                    area.width,
                ),
                style,
            )));
        }
    }
    Paragraph::new(lines)
        .style(Style::default().bg(modal_bg()))
        .render(area, buf);
}

fn model_header(width: u16, compact: bool) -> Line<'static> {
    let text = if compact {
        "Model usage".to_string()
    } else {
        model_columns(
            "Model",
            "Tokens",
            "Uncached",
            "Output",
            "Cache hit",
            "Requests",
            width,
        )
    };
    Line::from(Span::styled(
        text,
        Style::default()
            .fg(muted_color())
            .bg(modal_bg())
            .add_modifier(Modifier::BOLD),
    ))
}

fn model_columns(
    name: &str,
    total: &str,
    input: &str,
    output: &str,
    cache_hit: &str,
    requests: &str,
    width: u16,
) -> String {
    const VALUE_WIDTH: usize = 10;
    let name_width = usize::from(width).saturating_sub(VALUE_WIDTH * 5);
    let name = truncate_to_width_with_ellipsis(name, name_width);
    let name_padding = name_width.saturating_sub(usize::from(name.cell_width()));
    format!(
        "{name}{}{total:>VALUE_WIDTH$}{input:>VALUE_WIDTH$}{output:>VALUE_WIDTH$}{cache_hit:>VALUE_WIDTH$}{requests:>VALUE_WIDTH$}",
        " ".repeat(name_padding),
    )
}

#[expect(
    clippy::cast_precision_loss,
    reason = "abbreviated display intentionally rounds token totals to one decimal place"
)]
fn format_tokens(value: u64) -> String {
    if value >= 1_000_000_000 {
        format!("{:.1}b", value as f64 / 1_000_000_000.0)
    } else if value >= 1_000_000 {
        format!("{:.1}m", value as f64 / 1_000_000.0)
    } else if value >= 1_000 {
        format!("{:.1}k", value as f64 / 1_000.0)
    } else {
        value.to_string()
    }
}
