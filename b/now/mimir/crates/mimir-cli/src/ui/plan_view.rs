// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::sync::Arc;

use crate::ui::hyperlink::{self, LineLinks, LinkArea, LinkedLine};
use ratatui::{
    buffer::Buffer,
    layout::Alignment,
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::{app::App, plan::PlanSection, state::PlanState};

use super::{
    layout::pad_to_width,
    markdown, tabs,
    theme::{accent_color, app_bg, muted_color, subtle_color, text_color},
};

const HEADER_HEIGHT: u16 = 3;
const FOOTER_HEIGHT: u16 = 1;

const PLAN_VIEW_OVERSCAN_ROWS: usize = 2;

/// `PlanState` releases it when its source or tab changes.
#[derive(Debug, Clone)]
pub(crate) struct PlanViewBody {
    width: u16,
    theme_revision: u64,
    lines: Arc<[LinkedLine]>,
}

pub(super) struct PreparedPlanView {
    area: Rect,
    layout: PlanLayout,
    body_lines: Arc<[LinkedLine]>,
    scroll_offset: usize,
    pub(super) links: Vec<LinkArea>,
}

pub(super) fn prepare_plan_view(app: &mut App, area: Rect) -> PreparedPlanView {
    let layout = plan_layout(area);
    let body_lines = body_lines(app, layout.body.width);
    app.state
        .plan
        .update_scroll_dimensions(body_lines.len(), layout.body.height);
    let scroll_offset = app
        .state
        .plan
        .scroll_offset_for_dimensions(body_lines.len(), layout.body.height);
    let (visible, annotations) = visible_plan_lines(&body_lines, scroll_offset, layout.body.height);
    let links = hyperlink::link_areas(layout.body, &visible, &annotations);
    PreparedPlanView {
        area,
        layout,
        body_lines,
        scroll_offset,
        links,
    }
}

pub(super) fn render_plan_view(app: &App, prepared: &PreparedPlanView, buf: &mut Buffer) {
    let layout = prepared.layout;
    buf.set_style(
        prepared.area,
        Style::default().fg(text_color()).bg(app_bg()),
    );
    render_header(app, layout.header, buf);
    let (lines, _) = visible_plan_lines(
        &prepared.body_lines,
        prepared.scroll_offset,
        layout.body.height,
    );
    Paragraph::new(lines)
        .style(Style::default().fg(text_color()).bg(app_bg()))
        .render(layout.body, buf);
    render_footer(layout.footer, buf);
}

pub(crate) fn tab_at(plan: &PlanState, area: Rect, column: u16, row: u16) -> Option<usize> {
    if row != area.y.saturating_add(1) || column < area.x {
        return None;
    }
    tabs::tab_at(&tab_strip(plan, area.width)?, column - area.x)
}

fn tab_strip(plan: &PlanState, width: u16) -> Option<mimir_plugin::TabStrip> {
    let sections = &plan.document()?.sections;
    (!sections.is_empty()).then(|| {
        tabs::strip(
            sections.iter().map(|section| section.title.as_str()),
            plan.selected_tab(),
            width,
        )
    })
}

fn visible_plan_lines(
    lines: &[LinkedLine],
    scroll_offset: usize,
    viewport_height: u16,
) -> (Vec<Line<'static>>, Vec<LineLinks>) {
    if viewport_height == 0 {
        return (Vec::new(), Vec::new());
    }
    let start = scroll_offset.min(lines.len());
    let visible_len = usize::from(viewport_height).saturating_add(PLAN_VIEW_OVERSCAN_ROWS);
    let end = start.saturating_add(visible_len).min(lines.len());
    let visible = &lines[start..end];
    let annotations = visible
        .iter()
        .enumerate()
        .filter(|(_, line)| !line.annotations.is_empty())
        .map(|(row, line)| LineLinks {
            row,
            annotations: line.annotations.clone(),
        })
        .collect();
    (
        visible.iter().map(|line| line.line.clone()).collect(),
        annotations,
    )
}

#[derive(Debug, Clone, Copy)]
struct PlanLayout {
    header: Rect,
    body: Rect,
    footer: Rect,
}

fn plan_layout(area: Rect) -> PlanLayout {
    let rect = mimir_plugin::SceneRect {
        x: area.x,
        y: area.y,
        width: area.width,
        height: area.height,
    };
    let [header, body, footer] = mimir_plugin::split_viewport(rect, HEADER_HEIGHT, FOOTER_HEIGHT)
        .map(|rect| Rect::new(rect.x, rect.y, rect.width, rect.height));

    PlanLayout {
        header,
        body,
        footer,
    }
}

fn render_header(app: &App, area: Rect, buf: &mut Buffer) {
    if area.height == 0 {
        return;
    }

    let style = Style::default()
        .fg(accent_color())
        .bg(app_bg())
        .add_modifier(Modifier::BOLD);
    let title = app.state.plan.document().map_or_else(
        || Line::from(Span::styled("Plan Mode", style)),
        |document| {
            let mut title = Line::from(Span::styled("Plan · ", style));
            title.spans.extend(
                crate::ui::markdown::render_inline(
                    &crate::ui::terminal_text(&document.display_name()),
                    style,
                )
                .spans,
            );
            title
        },
    );
    Paragraph::new(title)
        .alignment(Alignment::Center)
        .render(Rect::new(area.x, area.y, area.width, 1), buf);

    if area.height > 1 {
        Paragraph::new(tab_line(app, area.width)).render(
            Rect::new(area.x, area.y.saturating_add(1), area.width, 1),
            buf,
        );
    }

    if area.height > 2 {
        Paragraph::new(Span::styled(
            "─".repeat(usize::from(area.width)),
            Style::default().fg(muted_color()).bg(app_bg()),
        ))
        .render(
            Rect::new(area.x, area.y.saturating_add(2), area.width, 1),
            buf,
        );
    }
}

fn tab_line(app: &App, width: u16) -> Line<'static> {
    tab_strip(&app.state.plan, width).map_or_else(
        || {
            Line::from(Span::styled(
                "No plan proposed yet",
                Style::default().fg(subtle_color()).bg(app_bg()),
            ))
        },
        |strip| tabs::line(&strip),
    )
}

fn body_lines(app: &App, width: u16) -> Arc<[LinkedLine]> {
    let plan = &app.state.plan;
    let Some(document) = plan.document() else {
        return vec![
            Line::from(Span::styled(
                "No plan proposed yet",
                Style::default().fg(subtle_color()).bg(app_bg()),
            ))
            .into(),
        ]
        .into();
    };
    let Some(section) = document.selected_section(plan.selected_tab()) else {
        return Arc::default();
    };
    let revision = super::theme::theme_revision();
    let mut cached = plan.rendered_section.borrow_mut();
    if let Some(body) = cached.as_ref()
        && body.width == width
        && body.theme_revision == revision
    {
        return Arc::clone(&body.lines);
    }
    // Frees the old lines before allocating new ones.
    *cached = None;
    let lines: Arc<[LinkedLine]> = render_section(section, width).into();
    *cached = Some(PlanViewBody {
        width,
        theme_revision: revision,
        lines: Arc::clone(&lines),
    });
    lines
}

#[cfg(test)]
thread_local! {
    static SECTION_RENDERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn render_section(section: &PlanSection, width: u16) -> Vec<LinkedLine> {
    #[cfg(test)]
    SECTION_RENDERS.set(SECTION_RENDERS.get() + 1);
    if section.body.is_empty() {
        Vec::new()
    } else {
        markdown::render_markdown(&section.body, width)
    }
}

fn render_footer(area: Rect, buf: &mut Buffer) {
    if area.height == 0 {
        return;
    }

    let text = "Back to the chat Ctrl+P · Tab/←/→ tabs";
    Paragraph::new(Span::styled(
        pad_to_width(text.to_string(), area.width),
        Style::default().fg(subtle_color()).bg(app_bg()),
    ))
    .render(Rect::new(area.x, area.y, area.width, 1), buf);
}
