// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_tools::status_update::StatusItemStatus;
use mimir_types::PlanProposal;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};

use super::card;
use crate::state::PlanCard;
use crate::ui::hyperlink::LinkedLine;
use crate::ui::text::{width::truncate_to_width_with_ellipsis, wrap::WrapOptions};
use crate::ui::{markdown, terminal_text, theme};

/// Cached by position so only stages whose text or mark changed re-render.
#[derive(Debug, Default, Clone)]
pub(super) struct StageRows {
    inner: usize,
    rows: Vec<(StageKey, Vec<LinkedLine>)>,
}

type StageKey = (String, String, Option<StatusItemStatus>);

impl StageRows {
    fn render(
        &mut self,
        index: usize,
        stage: &mimir_types::PlanDeliveryStage,
        mark: Option<StatusItemStatus>,
        inner: usize,
    ) -> &[LinkedLine] {
        if self.inner != inner {
            self.inner = inner;
            self.rows.clear();
        }
        let key = (stage.title.clone(), stage.body.clone(), mark);
        if self
            .rows
            .get(index)
            .is_none_or(|(cached, _)| *cached != key)
        {
            let rows = stage_rows(index, &stage.title, &stage.body, mark, inner);
            self.rows.truncate(index);
            self.rows.push((key, rows));
        }
        &self.rows[index].1
    }
}

pub(super) fn plan_card_lines(
    card: &PlanCard,
    width: u16,
    stages: &mut StageRows,
) -> Vec<LinkedLine> {
    let width = usize::from(width);
    let inner = card::inner_width(width);
    let plan = PlanProposal::from_markdown(&card.markdown);

    let mut rows = vec![header(card, plan.as_ref(), inner)];
    match &plan {
        Some(plan) if !plan.delivery_steps.is_empty() => {
            for (index, stage) in plan.delivery_steps.iter().enumerate() {
                rows.push(LinkedLine::default());
                let mark = card.progress.get(index).copied().flatten();
                rows.extend_from_slice(stages.render(index, stage, mark, inner));
            }
        }
        // Until the first stage arrives, name the sections so far rather than show text that will collapse later.
        Some(plan) if !card.complete => rows.push(drafting(plan, inner)),
        Some(plan) => {
            for tab in &plan.tabs {
                rows.push(LinkedLine::default());
                rows.extend(section_rows(&tab.title, &tab.body, inner));
            }
        }
        None if card.complete => rows.push(card::muted("This plan block has no content.")),
        None => rows.push(card::muted("Drafting…")),
    }
    // Ctrl+P opens the current plan, so only its card offers it.
    if card.complete && !card.superseded && plan.is_some() {
        rows.push(LinkedLine::default());
        rows.push(footer(plan.as_ref(), inner));
    }
    card::paint(rows, width)
}

fn header(card: &PlanCard, plan: Option<&PlanProposal>, inner: usize) -> LinkedLine {
    let name = plan.map_or_else(String::new, |plan| terminal_text(&plan.name));
    let name = markdown::render_inline(&name, theme::body_style().add_modifier(Modifier::BOLD));
    let stages = plan.map_or(0, |plan| plan.delivery_steps.len());
    let status = if !card.complete {
        "drafting…".to_string()
    } else if card.progress.iter().any(Option::is_some) {
        let done = card
            .progress
            .iter()
            .filter(|mark| matches!(mark, Some(StatusItemStatus::Completed)))
            .count();
        format!("{done}/{stages} done")
    } else if stages == 0 {
        String::new()
    } else if stages == 1 {
        "1 stage".to_string()
    } else {
        format!("{stages} stages")
    };
    card::header(
        Span::styled("Plan", theme::system_marker_style()),
        name,
        &status,
        inner,
    )
}

fn stage_rows(
    index: usize,
    title: &str,
    body: &str,
    mark: Option<StatusItemStatus>,
    inner: usize,
) -> Vec<LinkedLine> {
    let number = format!("{}. ", index + 1);
    let (marker, title_style) = match mark {
        None => (None, theme::body_style().add_modifier(Modifier::BOLD)),
        Some(StatusItemStatus::Pending) => (
            Some(("○ ", theme::muted_style())),
            theme::body_style().add_modifier(Modifier::BOLD),
        ),
        Some(StatusItemStatus::InProgress) => (
            Some(("◐ ", theme::system_marker_style())),
            theme::body_style().add_modifier(Modifier::BOLD),
        ),
        Some(StatusItemStatus::Completed) => (
            Some(("● ", Style::default().fg(theme::success_color()))),
            theme::muted_style().add_modifier(Modifier::BOLD),
        ),
        Some(StatusItemStatus::Failed) => (
            Some(("✕ ", theme::error_style())),
            theme::body_style().add_modifier(Modifier::BOLD),
        ),
        Some(StatusItemStatus::Cancelled) => (
            Some(("⊘ ", theme::muted_style())),
            theme::muted_style().add_modifier(Modifier::BOLD),
        ),
    };
    let lead = marker.map_or(0, |(glyph, _)| glyph.chars().count()) + number.len();
    let indent = " ".repeat(lead);
    let mut title_line = Line::default();
    if let Some((glyph, style)) = marker {
        title_line.spans.push(Span::styled(glyph, style));
    }
    title_line
        .spans
        .push(Span::styled(number, theme::system_marker_style()));
    title_line
        .spans
        .extend(markdown::render_inline(&terminal_text(title), title_style).spans);
    let mut rows = LinkedLine::from(title_line)
        .wrap(&WrapOptions::new(inner.max(1)).subsequent_indent(indent.clone()));
    if !body.trim().is_empty() {
        let body_width = u16::try_from(inner.saturating_sub(lead).max(1)).unwrap_or(u16::MAX);
        rows.extend(
            markdown::render_markdown(body, body_width)
                .into_iter()
                .map(|line| line.prefix(Span::raw(indent.clone()))),
        );
    }
    rows
}

fn section_rows(title: &str, body: &str, inner: usize) -> Vec<LinkedLine> {
    let title = markdown::render_inline(
        &terminal_text(title),
        theme::body_style().add_modifier(Modifier::BOLD),
    );
    let mut rows = LinkedLine::from(title).wrap(&WrapOptions::new(inner.max(1)));
    rows.extend(markdown::render_markdown(
        body,
        u16::try_from(inner.max(1)).unwrap_or(u16::MAX),
    ));
    rows
}

fn drafting(plan: &PlanProposal, inner: usize) -> LinkedLine {
    let sections = plan
        .tabs
        .iter()
        .map(|tab| terminal_text(&tab.title))
        .collect::<Vec<_>>()
        .join(" · ");
    let text = if sections.is_empty() {
        "Drafting…".to_string()
    } else {
        format!("Drafting {sections}…")
    };
    card::muted(&truncate_to_width_with_ellipsis(&text, inner))
}

fn footer(plan: Option<&PlanProposal>, inner: usize) -> LinkedLine {
    let sections = plan
        .map(|plan| {
            plan.tabs
                .iter()
                .map(|tab| terminal_text(&tab.title))
                .collect::<Vec<_>>()
                .join(" · ")
        })
        .unwrap_or_default();
    let hint = "Ctrl+P full plan";
    let text = if sections.is_empty() {
        hint.to_string()
    } else {
        format!("{hint}  ·  {sections}")
    };
    card::muted(&truncate_to_width_with_ellipsis(&text, inner))
}
