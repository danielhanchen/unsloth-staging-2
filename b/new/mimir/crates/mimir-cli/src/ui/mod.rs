// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod action_chooser;
pub(crate) mod clipboard;
mod file_reference;

mod goal_view;
mod highlight;
mod hyperlink;
pub(crate) use hyperlink::{LinkArea, link_at};
mod layout;
mod markdown;
mod overlays;
pub(crate) use overlays::{dialog_page_rows, dialog_too_small, model_details_available};
mod path;
mod plan_view;
pub(crate) use plan_view::PlanViewBody;
mod prompt;
pub(crate) mod scenes;
mod splash;
mod status;
mod status_band;
pub(crate) mod subagents;
mod tabs;
pub(crate) mod terminal;
mod text;
pub(crate) use text::terminal_text;
pub(crate) mod theme;
mod transcript;

pub(crate) use prompt::{PromptVerticalDirection, prompt_vertical_target};
use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::Style,
    widgets::{Clear, Paragraph, Widget},
};

use crate::app::App;
use crate::state::SelectionSnapshot;

use self::file_reference::{mention_picker_height, render_mention_picker};
use self::layout::{STATUS_HEIGHT, inset_x};

use self::goal_view::{PreparedGoalView, prepare as prepare_goal_view, render as render_goal_view};
use self::overlays::{command_menu_height, render_inline_command_menu};
use self::plan_view::{PreparedPlanView, prepare_plan_view, render_plan_view};
use self::prompt::{
    PromptRenderCache, prompt_area_height_cached, prompt_area_uses_full_width, prompt_area_width,
    render_composer_help, render_pending_inputs, render_prompt_area_cached, warnings_notice_area,
};
use self::status::{render_composer_status, render_header};
use self::theme::{app_bg, text_color, text_selection_style};
use self::transcript::{
    PreparedTranscriptViewport, prepare_transcript_viewport, transcript_total_height,
};

pub(crate) use self::transcript::TranscriptRenderCache;

pub(crate) fn plan_tab_at(
    plan: &crate::state::PlanState,
    area: Rect,
    column: u16,
    row: u16,
) -> Option<usize> {
    self::plan_view::tab_at(plan, area, column, row)
}

pub(crate) struct AppView<'a> {
    app: &'a App,
    prepared: &'a PreparedAppFrame,

    prompt_cache: &'a mut PromptRenderCache,
}

pub(crate) fn app_view<'a>(
    app: &'a App,
    prepared: &'a PreparedAppFrame,
    prompt_cache: &'a mut PromptRenderCache,
) -> AppView<'a> {
    AppView {
        app,
        prepared,
        prompt_cache,
    }
}

#[derive(Debug, Clone, Copy)]
struct AppAreas {
    root: Rect,
    header: Rect,
    messages: Rect,

    inline_menu: Option<Rect>,
    pending_inputs: Option<Rect>,
    composer_panel: Option<Rect>,
    composer_status: Option<Rect>,
    composer_help: Option<Rect>,
    input: Rect,
}

pub(crate) struct PreparedAppFrame {
    areas: AppAreas,
    scene: mimir_plugin::PreparedScene,
    content: PreparedContent,
    widget_markers: Vec<(String, mimir_plugin::SceneRect)>,
}

enum PreparedContent {
    Plugin,
    Goal(PreparedGoalView),
    Plan(PreparedPlanView),
    Transcript(PreparedTranscriptViewport),
}

#[cfg(test)]
pub(crate) fn render_app_for_test(app: &mut App, area: Rect, buf: &mut Buffer) {
    let mut transcript_cache = TranscriptRenderCache::default();
    let mut prompt_cache = PromptRenderCache::default();
    let prepared = prepare_app_view(app, area, &mut transcript_cache, &mut prompt_cache);
    render_app(app, &prepared, &mut prompt_cache, buf);
}

impl Widget for AppView<'_> {
    fn render(self, _area: Rect, buf: &mut Buffer) {
        render_app(self.app, self.prepared, self.prompt_cache, buf);
    }
}

pub(crate) fn prepare_app_view(
    app: &mut App,
    area: Rect,
    transcript_cache: &mut TranscriptRenderCache,

    prompt_cache: &mut PromptRenderCache,
) -> PreparedAppFrame {
    let switch_prepare = app
        .prepared_transcript_cache
        .is_some()
        .then(std::time::Instant::now);
    if let Some(prepared) = app.prepared_transcript_cache.take() {
        *transcript_cache = *prepared;
    }
    let (areas, mut scene, widget_markers) = prepare_app_layout(app, area, prompt_cache);

    for anchor in app.tui_broker().take_inline_boundaries() {
        if anchor.turn == app.state.transcript.turns.len() {
            app.state
                .transcript
                .split_progressing_at_inline_boundary(anchor.part);
        }
    }
    app.state.view.messages_area = Some(areas.messages);
    app.state.view.input_area = Some(prompt::prompt_selection_area(
        app,
        areas.input,
        prompt_cache,
    ));
    app.state.view.root_area = Some(areas.root);
    app.state.view.warnings_notice_area = areas
        .composer_help
        .and_then(|help| warnings_notice_area(app.state.view.warnings.len(), help));

    let navigation_width = prompt::prompt_navigation_width(app, areas.input.width);
    app.state.prompt.set_visual_width(navigation_width);

    let content = if matches!(
        scene.selected_view,
        Some(mimir_plugin::ViewExtent::Content | mimir_plugin::ViewExtent::Terminal)
    ) {
        PreparedContent::Plugin
    } else if app.goal_view().is_some() {
        PreparedContent::Goal(prepare_goal_view(app, areas.messages))
    } else if app.state.plan.is_view_open() {
        PreparedContent::Plan(prepare_plan_view(app, areas.messages))
    } else {
        transcript_cache.prepare_history_window(app, areas.messages.width, areas.messages.height);
        let total_height = transcript_total_height(app, areas.messages.width, transcript_cache);
        app.state
            .update_transcript_scroll_dimensions(total_height, areas.messages.height);
        let scroll_offset = app.state.transcript.transcript_scroll_offset();
        PreparedContent::Transcript(prepare_transcript_viewport(
            app,
            areas.messages.width,
            transcript_cache,
            scroll_offset,
            areas.messages.height,
        ))
    };

    if let PreparedContent::Transcript(transcript) = &content {
        let relative_messages = Rect::new(
            areas.messages.x.saturating_sub(areas.root.x),
            areas.messages.y.saturating_sub(areas.root.y),
            areas.messages.width,
            areas.messages.height,
        );
        app.tui_broker()
            .place_inline_surfaces(&mut scene, &transcript.inline_placements(relative_messages));
    }

    app.state.view.pending_tool_animation_visible = !app.state.view.overlay.is_open()
        && !app.state.mentions.is_active()
        && matches!(
            &content,
            PreparedContent::Transcript(transcript)
                if transcript.pending_headers.iter().any(|row| {
                    scenes::pending_marker_visible(
                        &scene,
                        areas.messages.x.saturating_sub(area.x),
                        areas.messages.y.saturating_sub(area.y).saturating_add(u16::try_from(*row).unwrap_or(u16::MAX)),
                    )
                })
        );
    app.state.view.visible_subagent_ids = widget_markers.iter().map(|(id, _)| id.clone()).collect();

    let mut links = match &content {
        PreparedContent::Transcript(transcript) => hyperlink::link_areas(
            areas.messages,
            &transcript.visible_lines,
            &transcript.annotations,
        ),
        PreparedContent::Plan(plan) => plan.links.clone(),
        PreparedContent::Plugin | PreparedContent::Goal(_) => Vec::new(),
    };
    if let Some(menu) = areas.inline_menu {
        links.retain(|link| !link.area.intersects(menu));
    }
    app.state.view.links = scenes::visible_links(&scene, areas.root, links);

    if let Some(phase) = switch_prepare {
        tracing::debug!(target: "mimir::session_switch", phase = "first_prepare_view", elapsed_us = %phase.elapsed().as_micros());
    }
    PreparedAppFrame {
        areas,
        scene,
        content,
        widget_markers,
    }
}

pub(crate) fn update_selection_snapshot(
    app: &mut App,
    prepared: &PreparedAppFrame,
    buffer: &mut Buffer,
) {
    if !app.state.view.text_selection.is_active() {
        app.state.view.text_selection.clear_snapshot();
        return;
    }

    let snapshot = if app.state.view.overlay.is_open()
        || prepared.scene.selected_view == Some(mimir_plugin::ViewExtent::Terminal)
    {
        SelectionSnapshot::from_buffer(buffer, prepared.areas.root)
    } else if let Some(area) = app.state.view.input_area
        && app.state.view.text_selection.is_screen_selection_in(area)
    {
        SelectionSnapshot::from_buffer(buffer, area)
    } else {
        match &prepared.content {
            PreparedContent::Plugin | PreparedContent::Goal(_) | PreparedContent::Plan(_) => {
                SelectionSnapshot::from_buffer(buffer, prepared.areas.messages)
            }
            PreparedContent::Transcript(transcript) => {
                transcript.selection_snapshot(prepared.areas.messages)
            }
        }
    };
    app.state.view.text_selection.set_snapshot(snapshot);
    app.state
        .view
        .text_selection
        .highlight(buffer, text_selection_style());
}

fn render_app(
    app: &App,
    prepared: &PreparedAppFrame,
    prompt_cache: &mut PromptRenderCache,
    buf: &mut Buffer,
) {
    Clear.render(prepared.areas.root, buf);
    buf.set_style(
        prepared.areas.root,
        Style::default().fg(text_color()).bg(app_bg()),
    );

    if prepared
        .scene
        .native_region_visible(mimir_plugin::HostRegion::Header)
    {
        render_header(app, prepared.areas.header, buf);
    }

    match &prepared.content {
        PreparedContent::Plugin => {
            render_composer(app, prepared.areas, prompt_cache, buf);
            scenes::render(app, &prepared.scene, prepared.areas.root, buf);
        }
        PreparedContent::Goal(goal) => {
            render_goal_view(app, goal, buf);
            render_composer(app, prepared.areas, prompt_cache, buf);
            scenes::render(app, &prepared.scene, prepared.areas.root, buf);
        }

        PreparedContent::Plan(plan) => {
            render_plan_view(app, plan, buf);
            render_composer(app, prepared.areas, prompt_cache, buf);
            scenes::render(app, &prepared.scene, prepared.areas.root, buf);
            render_mention_picker(&app.state.mentions, prepared.areas.inline_menu, buf);
        }
        PreparedContent::Transcript(messages) => {
            render_app_parts(app, messages, prepared, prompt_cache, buf);
        }
    }
    render_inline_command_menu(&app.state.view.overlay, prepared.areas.inline_menu, buf);
    if !app.state.view.overlay.is_open() && !app.state.mentions.is_active() {
        let elapsed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        for (_, marker) in &prepared.widget_markers {
            let area = scenes::absolute_rect(*marker, prepared.areas.root);
            buf[(area.x, area.y)].set_char(subagents::spinner_frame(elapsed));
        }
    }
    // Only links left visible above every layer take OSC 8, as they are clicked.
    hyperlink::mark_links(buf, &app.state.view.links);
}

fn prepare_app_layout(
    app: &App,
    area: Rect,
    prompt_cache: &mut PromptRenderCache,
) -> (
    AppAreas,
    mimir_plugin::PreparedScene,
    Vec<(String, mimir_plugin::SceneRect)>,
) {
    let prepared = prepare_app_layout_at_width(app, area, area.width, prompt_cache);
    let main_width = prepared.1.host_view.width;
    if main_width == area.width {
        return prepared;
    }
    // Side width ignores the bottom reservation, so one remeasure at that width is enough.
    prepare_app_layout_at_width(app, area, main_width, prompt_cache)
}

fn prepare_app_layout_at_width(
    app: &App,
    area: Rect,
    main_width: u16,
    prompt_cache: &mut PromptRenderCache,
) -> (
    AppAreas,
    mimir_plugin::PreparedScene,
    Vec<(String, mimir_plugin::SceneRect)>,
) {
    let prompt_full_width = prompt_area_uses_full_width(app);
    let host_input = app
        .state
        .view
        .host_input_state(&app.state.plan, &app.state.transcript);
    let prompt_width = prompt_area_width(main_width, prompt_full_width);
    let prompt_height = prompt_area_height_cached(app, prompt_width, prompt_cache);
    let inline_menu_open = inline_menu_open(app);
    let transcript_gap_height = if prompt_full_width || inline_menu_open {
        TRANSCRIPT_BOTTOM_GAP_HEIGHT
    } else {
        u16::try_from(
            prompt::pending_input_lines(
                app.state.transcript.pending_inputs(),
                main_width.saturating_sub(2),
            )
            .len(),
        )
        .unwrap_or(u16::MAX)
        .min(area.height / 2)
        .max(TRANSCRIPT_BOTTOM_GAP_HEIGHT)
    };
    let composer_height = if prompt_full_width {
        prompt_height
    } else if inline_menu_open {
        prompt_height.saturating_add(1)
    } else {
        prompt_height.saturating_add(2)
    };
    let available_menu_rows = area
        .height
        .saturating_sub(STATUS_HEIGHT)
        .saturating_sub(1)
        .saturating_sub(TRANSCRIPT_BOTTOM_GAP_HEIGHT)
        .saturating_sub(composer_height);
    let inline_menu_height = if app.state.mentions.is_active() {
        mention_picker_height(&app.state.mentions, available_menu_rows)
    } else if let crate::state::Overlay::CommandMenu(commands) = &app.state.view.overlay {
        command_menu_height(commands, available_menu_rows)
    } else {
        0
    };
    let (scene, markers) = scenes::prepare(
        app,
        area,
        mimir_plugin::HostFrame {
            host_input: host_input.user_request || host_input.plan_review,
            header_height: STATUS_HEIGHT,
            input_height: prompt_height,
            composer_status_height: u16::from(!prompt_full_width && !inline_menu_open),
            footer_height: u16::from(!prompt_full_width),
            inline_menu_height,
            transcript_gap_height,
            min_transcript_height: 1,

            transcript_turns: app.state.transcript.turns.len(),
            progressing_parts: app.state.transcript.progressing_parts().len(),
        },
    );
    let areas = app_areas(area, &scene, prompt_full_width);
    (areas, scene, markers)
}

fn render_app_parts(
    app: &App,
    messages: &PreparedTranscriptViewport,
    prepared: &PreparedAppFrame,
    prompt_cache: &mut PromptRenderCache,
    buf: &mut Buffer,
) {
    let areas = prepared.areas;
    Paragraph::new(messages.visible_lines.clone())
        .style(Style::default().fg(text_color()).bg(app_bg()))
        .render(areas.messages, buf);

    render_composer(app, areas, prompt_cache, buf);
    scenes::render(app, &prepared.scene, prepared.areas.root, buf);
    render_mention_picker(&app.state.mentions, areas.inline_menu, buf);
}

fn render_composer(
    app: &App,
    areas: AppAreas,
    prompt_cache: &mut PromptRenderCache,
    buf: &mut Buffer,
) {
    if let Some(panel) = areas.composer_panel {
        buf.set_style(panel, Style::default().fg(text_color()).bg(app_bg()));
    }
    if let Some(area) = areas.composer_status {
        render_composer_status(app, area, buf);
    }
    if !prompt_area_uses_full_width(app)
        && !inline_menu_open(app)
        && let Some(area) = areas.pending_inputs
    {
        render_pending_inputs(app.state.transcript.pending_inputs(), area, buf);
    }
    render_prompt_area_cached(app, areas.input, prompt_cache, buf);
    if let Some(help) = areas.composer_help {
        render_composer_help(app, help, buf);
    }
}

fn inline_menu_open(app: &App) -> bool {
    app.state.mentions.is_active()
        || matches!(
            app.state.view.overlay,
            crate::state::Overlay::CommandMenu(_)
        )
}

const TRANSCRIPT_BOTTOM_GAP_HEIGHT: u16 = 1;

fn app_areas(root: Rect, scene: &mimir_plugin::PreparedScene, full_width: bool) -> AppAreas {
    let frame = scene.frame;
    let absolute = |rect| scenes::absolute_rect(rect, root);
    let inset = |rect| inset_x(absolute(rect), 1);
    let optional = |rect: mimir_plugin::SceneRect| (rect.height > 0).then(|| inset(rect));
    let composer_hidden = matches!(
        scene.selected_view,
        Some(mimir_plugin::ViewExtent::Terminal | mimir_plugin::ViewExtent::Composer)
    );
    let input = if composer_hidden {
        Rect::default()
    } else if full_width {
        absolute(frame.input)
    } else {
        inset(frame.input)
    };
    // The pending preview stays outside history and cannot consume the last transcript row.
    let gap_end = frame
        .above_composer
        .y
        .saturating_sub(scene.host_slots.below_transcript);
    let gap_start = frame.messages.y.saturating_add(frame.messages.height);
    let pending_inputs = mimir_plugin::SceneRect {
        y: gap_start,
        height: gap_end.saturating_sub(gap_start),
        ..frame.messages
    };
    AppAreas {
        root,
        header: inset(frame.header),
        messages: inset(frame.messages),
        inline_menu: optional(frame.inline_menu),
        pending_inputs: optional(pending_inputs),
        composer_panel: (!full_width && !composer_hidden).then(|| {
            let top = if frame.composer_status.height > 0 {
                frame.composer_status.y
            } else {
                frame.input.y
            };
            absolute(mimir_plugin::SceneRect {
                x: 0,
                y: top,
                width: scene.host_view.width,
                height: frame.footer.y + frame.footer.height - top,
            })
        }),
        composer_status: scene
            .native_region_visible(mimir_plugin::HostRegion::ComposerStatus)
            .then(|| optional(frame.composer_status))
            .flatten(),
        composer_help: scene
            .native_region_visible(mimir_plugin::HostRegion::Footer)
            .then(|| optional(frame.footer))
            .flatten(),
        input,
    }
}
