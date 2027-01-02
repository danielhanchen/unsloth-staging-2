// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::GoalRecord;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};

use super::card;
use crate::ui::hyperlink::LinkedLine;
use crate::ui::text::wrap::WrapOptions;
use crate::ui::{markdown, terminal_text, theme};

const CHECK: &str = "✓ ";

pub(super) fn goal_card_lines(goal: &GoalRecord, width: u16) -> Vec<LinkedLine> {
    let width = usize::from(width);
    let inner = card::inner_width(width);
    let Some(completion) = &goal.completion else {
        return Vec::new();
    };
    let mut rows = vec![card::header(
        Span::styled(
            "Goal complete",
            Style::default()
                .fg(theme::success_color())
                .add_modifier(Modifier::BOLD),
        ),
        markdown::render_inline(
            &terminal_text(&goal.objective),
            theme::body_style().add_modifier(Modifier::BOLD),
        ),
        &summary(goal, &completion.completed_at),
        inner,
    )];
    rows.push(LinkedLine::default());
    let indent = " ".repeat(CHECK.chars().count());
    for entry in &completion.checklist {
        let mut requirement = Line::from(Span::styled(
            CHECK,
            Style::default().fg(theme::success_color()),
        ));
        requirement.spans.extend(
            markdown::render_inline(
                &terminal_text(&entry.requirement),
                theme::body_style().add_modifier(Modifier::BOLD),
            )
            .spans,
        );
        rows.extend(
            LinkedLine::from(requirement)
                .wrap(&WrapOptions::new(inner.max(1)).subsequent_indent(indent.clone())),
        );
        let evidence =
            markdown::render_inline(&terminal_text(&entry.evidence), theme::muted_style());
        rows.extend(
            LinkedLine::from(evidence).wrap(
                &WrapOptions::new(inner.max(1))
                    .initial_indent(indent.clone())
                    .subsequent_indent(indent.clone()),
            ),
        );
    }
    if let Some(limitations) = &completion.limitations {
        rows.push(LinkedLine::default());
        let mut line = Line::from(Span::styled("Limitations  ", theme::system_marker_style()));
        line.spans.extend(
            markdown::render_inline(&terminal_text(limitations), theme::body_style()).spans,
        );
        rows.extend(LinkedLine::from(line).wrap(&WrapOptions::new(inner.max(1))));
    }
    card::paint(rows, width)
}

fn summary(goal: &GoalRecord, completed_at: &str) -> String {
    let turns = match goal.work_rounds_started {
        1 => "1 turn".to_string(),
        turns => format!("{turns} turns"),
    };
    crate::goal::elapsed_seconds(&goal.started_at, completed_at).map_or(turns.clone(), |seconds| {
        format!(
            "{} · {turns}",
            crate::duration::format_duration(std::time::Duration::from_secs(seconds))
        )
    })
}
