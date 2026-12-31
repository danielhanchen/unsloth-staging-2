// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_plugin::{
    Decoration, Emphasis, HostRegion, HostSlot, PreparedScene, ResponsiveScenes, SceneBlock,
    SceneBounds, SceneLine, SceneRect, SceneSnapshot, SceneSpan, SurfaceContribution, SurfaceKind,
    Tone, TuiDiagnostic, TuiOwner,
};
use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Clear, Paragraph, Widget},
};

use crate::app::App;

use super::{hyperlink::LinkArea, status_band, subagents, theme};

const NATIVE_STATUS_OWNER: &str = "mimir.status";
const NATIVE_SUBAGENTS_OWNER: &str = "mimir.subagents";

const NATIVE_OVERLAY_OWNER: &str = "mimir.overlays";

pub(crate) fn prepare(
    app: &App,
    area: Rect,
    host: mimir_plugin::HostFrame,
) -> (PreparedScene, Vec<(String, SceneRect)>) {
    let broker = app.tui_broker();
    let inline_menu_open = app.state.mentions.is_active()
        || matches!(
            app.state.view.overlay,
            crate::state::Overlay::CommandMenu(_)
        );
    let agents = (!inline_menu_open)
        .then(|| subagents::prepare(app, area))
        .flatten();

    let status = if inline_menu_open || app.goal_view().is_some() || app.state.plan.is_view_open() {
        None
    } else {
        let full_height = status_band::status_band_height(&app.state.status);
        let height = if agents.is_some() && full_height > 0 {
            1
        } else {
            full_height
        };
        (height > 0).then(|| {
            let width = area.width.min(mimir_plugin::MAX_SCENE_WIDTH);
            let metrics = app.state.active_task_metrics();
            let lines = status_band::scene_lines(
                &app.state.status,
                metrics.as_ref(),
                width,
                height,
                agents.is_some(),
            );
            region_contribution(
                "work-status",
                0,
                HostRegion::WorkStatus,
                scene_from_lines(lines, width, height),
            )
        })
    };
    sync_native(
        app,
        TuiOwner::native(NATIVE_STATUS_OWNER),
        status.into_iter().collect(),
    );

    let pending_markers = agents
        .as_ref()
        .map_or_else(Vec::new, subagents::PreparedAgentsWidget::pending_markers);
    let agents = agents.map(|agents| {
        let width = area.width.min(mimir_plugin::MAX_SCENE_WIDTH);
        let height = agents.height();
        region_contribution(
            "active-subagents",
            1,
            HostRegion::Subagents,
            scene_from_lines(agents.scene_lines(width), width, height),
        )
    });
    sync_native(
        app,
        TuiOwner::native(NATIVE_SUBAGENTS_OWNER),
        agents.into_iter().collect(),
    );

    sync_overlay(app, area);

    let scene = broker.prepare(area.width, area.height, theme::theme_revision(), host);
    let markers = scene.surfaces.iter()
        .find(|surface| matches!(&surface.owner, TuiOwner::Native(owner) if owner == NATIVE_SUBAGENTS_OWNER))
        .map(|surface| {
            let content = surface.content_area();
            pending_markers.into_iter().filter(|(_,row,column)| *row < content.height && *column < content.width)
                .map(|(id,row,column)| (id, SceneRect { x: content.x + column, y: content.y + row, width: 1, height: 1 }))
                .filter(|(_,marker)| pending_marker_visible(&scene, marker.x, marker.y)).collect()
        }).unwrap_or_default();
    (scene, markers)
}

pub(super) fn pending_marker_visible(scene: &PreparedScene, x: u16, y: u16) -> bool {
    !scene.surfaces.iter().any(|surface| {
        matches!(surface.kind, SurfaceKind::Overlay { modal: true })
            || matches!(surface.kind, SurfaceKind::Overlay { .. })
                && x >= surface.area.x
                && x < surface.area.x.saturating_add(surface.area.width)
                && y >= surface.area.y
                && y < surface.area.y.saturating_add(surface.area.height)
    })
}

pub(crate) fn sync_overlay(app: &App, area: Rect) {
    sync_native(
        app,
        TuiOwner::native(NATIVE_OVERLAY_OWNER),
        overlay_contribution(app, area).into_iter().collect(),
    );
}

fn sync_native(app: &App, owner: TuiOwner, contributions: Vec<SurfaceContribution>) {
    if let Err(error) = app.tui_broker().sync_owner(owner.clone(), contributions) {
        app.tui_broker().note_diagnostic(TuiDiagnostic {
            owner,
            stable_id: "native-scene".to_string(),
            message: error.to_string(),
        });
    }
}

fn region_contribution(
    stable_id: &str,
    author_order: i32,
    region: HostRegion,
    scene: SceneSnapshot,
) -> SurfaceContribution {
    let mut contribution = contribution(stable_id, author_order, scene);
    contribution.kind = SurfaceKind::Replacement { region };
    contribution
}

fn contribution(stable_id: &str, author_order: i32, scene: SceneSnapshot) -> SurfaceContribution {
    SurfaceContribution {
        stable_id: stable_id.to_string(),
        author_order,
        kind: SurfaceKind::HostSlot {
            slot: HostSlot::AboveComposer,
        },
        scenes: Some(ResponsiveScenes {
            wide: scene,
            narrow: None,
            tiny: None,
        }),
    }
}

fn overlay_contribution(app: &App, area: Rect) -> Option<SurfaceContribution> {
    if matches!(
        app.state.view.overlay,
        crate::state::Overlay::None
            | crate::state::Overlay::CommandMenu(_)
            | crate::state::Overlay::Warnings(_)
    ) {
        return None;
    }
    let scene = SceneSnapshot {
        header: Vec::new(),
        footer: Vec::new(),
        bounds: SceneBounds {
            min_width: 1,
            preferred_width: area.width.clamp(1, mimir_plugin::MAX_SCENE_WIDTH),
            min_height: area.height.clamp(1, mimir_plugin::MAX_SCENE_HEIGHT),
            max_height: area.height.clamp(1, mimir_plugin::MAX_SCENE_HEIGHT),
        },
        callbacks: Vec::new(),
        blocks: Vec::new(),
    };
    Some(SurfaceContribution {
        stable_id: "active-overlay".to_string(),
        author_order: 0,
        kind: SurfaceKind::Overlay { modal: true },
        scenes: Some(ResponsiveScenes {
            wide: scene,
            narrow: None,
            tiny: None,
        }),
    })
}

fn scene_from_lines(lines: Vec<Line<'static>>, width: u16, height: u16) -> SceneSnapshot {
    SceneSnapshot {
        header: Vec::new(),
        footer: Vec::new(),
        bounds: SceneBounds {
            min_width: 1,
            preferred_width: width.max(1),
            min_height: 1,
            max_height: height.max(1),
        },
        callbacks: Vec::new(),
        blocks: lines
            .into_iter()
            .map(|line| SceneBlock::Line(semantic_line(line)))
            .collect(),
    }
}

fn semantic_line(line: Line<'static>) -> SceneLine {
    SceneLine {
        spans: line
            .spans
            .into_iter()
            .map(|span| {
                let modifiers = span.style.add_modifier;
                SceneSpan {
                    tone: style_tone(span.style),
                    emphasis: if modifiers.contains(Modifier::BOLD) {
                        Emphasis::Bold
                    } else if modifiers.contains(Modifier::DIM) {
                        Emphasis::Dim
                    } else {
                        Emphasis::Plain
                    },
                    decoration: Decoration {
                        italic: modifiers.contains(Modifier::ITALIC),
                        underline: modifiers.contains(Modifier::UNDERLINED),
                    },
                    ..SceneSpan::plain(span.content.into_owned())
                }
            })
            .collect(),
        callback: None,
    }
}

fn style_tone(style: Style) -> Tone {
    match style.fg {
        Some(color) if color == theme::accent_color() => Tone::Accent,
        Some(color) if color == theme::muted_color() || color == theme::subtle_color() => {
            Tone::Muted
        }
        Some(color) if color == theme::success_color() => Tone::Success,
        Some(color) if color == theme::warning_color() => Tone::Warning,
        Some(color) if color == theme::error_color() => Tone::Error,
        _ => Tone::Normal,
    }
}

fn drawing_order(scene: &PreparedScene) -> impl Iterator<Item = &mimir_plugin::PreparedSurface> {
    let overlay = |surface: &&mimir_plugin::PreparedSurface| {
        matches!(surface.kind, SurfaceKind::Overlay { .. })
    };
    scene
        .surfaces
        .iter()
        .filter(move |surface| !overlay(surface))
        .chain(scene.surfaces.iter().filter(overlay))
}

pub(super) fn render(app: &App, scene: &PreparedScene, origin: Rect, buffer: &mut Buffer) {
    let mut backdrop = scene
        .surfaces
        .iter()
        .any(|surface| matches!(surface.kind, SurfaceKind::Overlay { modal: true }));
    for surface in drawing_order(scene) {
        if backdrop && matches!(surface.kind, SurfaceKind::Overlay { .. }) {
            super::overlays::render_dialog_backdrop(origin, buffer);
            backdrop = false;
        }
        if matches!(&surface.owner, TuiOwner::Native(owner) if owner == NATIVE_OVERLAY_OWNER) {
            super::overlays::render_dialog(&app.state.view.overlay, origin, None, true, buffer);
        } else {
            render_surface(surface, origin, buffer);
        }
    }
}

pub(super) fn visible_links(
    scene: &PreparedScene,
    origin: Rect,
    mut links: Vec<LinkArea>,
) -> Vec<LinkArea> {
    for surface in drawing_order(scene) {
        let area = absolute_rect(surface.area, origin);
        if matches!(surface.kind, SurfaceKind::Overlay { modal: true }) {
            links.clear();
        }
        links.retain(|link| !link.area.intersects(area));
        links.extend(surface_links(surface, origin));
    }
    links
}

fn surface_links(surface: &mimir_plugin::PreparedSurface, origin: Rect) -> Vec<LinkArea> {
    let mut links = Vec::new();
    for row in &surface.content.rows {
        let area = absolute_rect(row.area, origin);
        let mut x = area.x;
        for span in &row.spans {
            let width = span.text.cell_width();
            let end = x.saturating_add(width).min(area.right());
            if let Some(destination) = &span.link
                && x < end
            {
                match links.last_mut() {
                    Some(LinkArea {
                        area: last,
                        destination: previous,
                        ..
                    }) if previous == destination && last.y == area.y && last.right() == x => {
                        last.width += end - x;
                    }
                    _ => links.push(LinkArea {
                        area: Rect::new(x, area.y, end - x, 1),
                        destination: destination.clone(),
                        in_surface: true,
                    }),
                }
            }
            x = end;
        }
    }
    links
}

fn render_surface(surface: &mimir_plugin::PreparedSurface, origin: Rect, buffer: &mut Buffer) {
    let area = absolute_rect(surface.area, origin);
    if area.width == 0 || area.height == 0 {
        return;
    }
    Clear.render(area, buffer);
    let overlay = matches!(surface.kind, SurfaceKind::Overlay { .. });
    let background = if overlay {
        theme::modal_bg()
    } else {
        theme::app_bg()
    };
    buffer.set_style(
        area,
        Style::default().fg(theme::text_color()).bg(background),
    );
    if overlay && area.width >= 8 && area.height >= 5 {
        super::overlays::render_modal_frame(area, buffer);
    }
    let content = absolute_rect(surface.content_area(), origin);
    if matches!(surface.kind, SurfaceKind::Panel { .. }) && content.x > area.x {
        for y in area.y..area.bottom() {
            buffer[(area.x, y)]
                .set_symbol("│")
                .set_style(Style::default().fg(theme::border_color()));
        }
    }
    if matches!(
        surface.kind,
        SurfaceKind::View {
            extent: mimir_plugin::ViewExtent::Composer,
            ..
        }
    ) && content.y > area.y
    {
        Paragraph::new(Line::styled(
            "─".repeat(usize::from(area.width)),
            theme::muted_style(),
        ))
        .render(Rect { height: 1, ..area }, buffer);
    }
    for selection in &surface.content.selections {
        buffer.set_style(
            absolute_rect(*selection, origin),
            Style::default().bg(theme::highlight_bg()),
        );
    }
    for row in &surface.content.rows {
        Paragraph::new(scene_row(row)).render(absolute_rect(row.area, origin), buffer);
    }
    if let Some(marker) = surface.content.marker {
        let marker_area = absolute_rect(marker.area, origin);
        if !marker_area.is_empty() {
            let style = if marker.focused {
                Style::default()
                    .fg(theme::accent_color())
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(theme::muted_color())
            };
            buffer[(marker_area.x, marker_area.y)]
                .set_symbol("›")
                .set_style(style);
        }
    }
    if let Some(thumb) = surface.content.scroll_thumb
        && let thumb = absolute_rect(thumb, origin)
        && !thumb.is_empty()
    {
        for y in thumb.y..thumb.bottom() {
            buffer[(thumb.x, y)]
                .set_symbol("┃")
                .set_style(Style::default().fg(theme::muted_color()));
        }
    }
    if let Some(cursor) = surface.content.cursor {
        let cursor = absolute_rect(cursor, origin);
        buffer.set_style(cursor, Style::default().add_modifier(Modifier::REVERSED));
    }
}

pub(crate) fn markdown_rows(source: &str, columns: u16) -> Vec<Vec<SceneSpan>> {
    if columns == 0 {
        return Vec::new();
    }
    super::markdown::render_markdown(&super::terminal_text(source), columns)
        .into_iter()
        .map(|linked| {
            let mut offset = 0;
            let mut spans = Vec::new();
            for span in linked.line.spans {
                let range = offset..offset + span.content.len();
                offset = range.end;
                if span.content.is_empty() {
                    continue;
                }
                // A link may start or end inside a span.
                let mut cuts = vec![range.start, range.end];
                for link in &linked.annotations {
                    for cut in [link.range.start, link.range.end] {
                        if range.contains(&cut) {
                            cuts.push(cut);
                        }
                    }
                }
                cuts.sort_unstable();
                cuts.dedup();
                for piece in cuts.windows(2) {
                    let (start, end) = (piece[0], piece[1]);
                    spans.push(SceneSpan {
                        style: Some(linked.line.style.patch(span.style)),
                        link: linked
                            .annotations
                            .iter()
                            .find(|link| link.range.start <= start && end <= link.range.end)
                            .map(|link| link.destination.clone()),
                        ..SceneSpan::plain(&span.content[start - range.start..end - range.start])
                    });
                }
            }
            spans
        })
        .collect()
}

pub(super) fn scene_row(row: &mimir_plugin::PreparedRow) -> Line<'static> {
    let mut spans = scene_spans(&row.spans);
    if row.indeterminate
        && let Some(first) = spans.first_mut()
    {
        static START: std::sync::LazyLock<std::time::Instant> =
            std::sync::LazyLock::new(std::time::Instant::now);
        const FRAMES: [char; 10] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];
        let frame = usize::try_from((START.elapsed().as_millis() / 80) % 10).unwrap_or(0);
        let suffix = first.content.chars().skip(1).collect::<String>();
        first.content = format!("{}{suffix}", FRAMES[frame]).into();
        first.style = theme::tool_name_style();
    }
    Line::from(spans)
}

pub(super) fn scene_spans(spans: &[SceneSpan]) -> Vec<Span<'static>> {
    spans
        .iter()
        .map(|span| {
            let color = match span.tone {
                Tone::Normal => theme::text_color(),
                Tone::Muted => theme::muted_color(),
                Tone::Accent => theme::accent_color(),
                Tone::Success => theme::success_color(),
                Tone::Warning => theme::warning_color(),
                Tone::Error => theme::error_color(),
            };
            let mut modifier = match span.emphasis {
                Emphasis::Plain => Modifier::empty(),
                Emphasis::Bold => Modifier::BOLD,
                Emphasis::Dim => Modifier::DIM,
            };
            modifier.set(Modifier::ITALIC, span.decoration.italic);
            modifier.set(Modifier::UNDERLINED, span.decoration.underline);
            Span::styled(
                span.text.clone(),
                span.style
                    .unwrap_or_else(|| Style::default().fg(color).add_modifier(modifier)),
            )
        })
        .collect()
}

pub(super) fn absolute_rect(rect: SceneRect, origin: Rect) -> Rect {
    Rect::new(
        origin.x.saturating_add(rect.x),
        origin.y.saturating_add(rect.y),
        rect.width.min(origin.width.saturating_sub(rect.x)),
        rect.height.min(origin.height.saturating_sub(rect.y)),
    )
}
