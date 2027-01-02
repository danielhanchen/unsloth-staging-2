// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use ratatui::{buffer::Buffer, layout::Rect, style::Style};

use crate::app::App;

mod editor;

mod help;
mod input;
mod layout;
mod pending;
mod plan_controls;
mod transcript_controls;
mod user_request;
mod warnings;

pub(crate) use editor::{PromptRenderCache, PromptVerticalDirection, prompt_vertical_target};
pub(super) use help::{render_composer_help, warnings_notice_area};

pub(super) use input::prompt_navigation_width;
pub(super) use input::prompt_selection_area;
use input::{prompt_input_line_count_cached, render_prompt_input_cached};
use layout::prompt_height_for_text_rows;
pub(super) use pending::{pending_input_lines, render_pending_inputs};
use plan_controls::{
    plan_action_chooser_is_visible, plan_review_area_height, plan_view_control_area_height,
    plan_view_control_is_visible, render_plan_review_area, render_plan_view_control_area,
};
use transcript_controls::render_transcript_controls;
use user_request::{
    render_user_request_action_chooser, user_request_action_chooser_is_visible,
    user_request_area_height,
};

pub(super) use super::layout::{
    PROMPT_HEIGHT, PROMPT_MAX_HEIGHT, PROMPT_VERTICAL_PADDING, prompt_layout_with_gutter,
};
use super::theme::{app_bg, prompt_style, text_color};

const PROMPT_PLACEHOLDER: &str = "Ask anything…";
const USER_REQUEST_PLACEHOLDER: &str = "Reply and press Enter";
const PLAN_PLACEHOLDER: &str = "What are we planning?";
const SHELL_PLACEHOLDER: &str = "Type your command...";
pub(super) const PROMPT_BORDER_WIDTH: u16 = 1;
pub(super) const PROMPT_LEFT_PADDING: u16 = 1;
const USER_REQUEST_ROW_OFFSET: u16 = 2;
const USER_REQUEST_MARKER_WIDTH: u16 = 2;

pub(super) fn prompt_area_height_cached(
    app: &App,
    prompt_width: u16,
    cache: &mut PromptRenderCache,
) -> u16 {
    if matches!(app.state.view.overlay, crate::state::Overlay::Warnings(_)) {
        warnings::WARNINGS_VIEW_HEIGHT
    } else if user_request_action_chooser_is_visible(app) {
        user_request_area_height(app, prompt_width, cache)
    } else if plan_action_chooser_is_visible(app) {
        plan_review_area_height(app, prompt_width, cache)
    } else if plan_view_control_is_visible(app) {
        plan_view_control_area_height(app, prompt_width, cache)
    } else {
        prompt_height_for_text_rows(prompt_input_line_count_cached(app, prompt_width, cache))
    }
}

pub(super) const fn prompt_area_width(root_width: u16, prompt_full_width: bool) -> u16 {
    if prompt_full_width {
        root_width
    } else {
        root_width.saturating_sub(2)
    }
}

pub(super) fn prompt_area_uses_full_width(app: &App) -> bool {
    app.state.transcript.transcript_expansion_is_open()
        || user_request_action_chooser_is_visible(app)
        || plan_action_chooser_is_visible(app)
        || plan_view_control_is_visible(app)
}

pub(super) fn render_prompt_area_cached(
    app: &App,
    area: Rect,
    cache: &mut PromptRenderCache,
    buf: &mut Buffer,
) {
    let prompt_style = prompt_style();
    buf.set_style(area, prompt_style);

    if let crate::state::Overlay::Warnings(view) = &app.state.view.overlay {
        warnings::render_warnings_view(view, area, buf);
        return;
    }

    if app.state.transcript.transcript_expansion_is_open() {
        buf.set_style(area, Style::default().fg(text_color()).bg(app_bg()));
        render_transcript_controls(app.state.transcript.transcript_expansion(), area, buf);
        return;
    }

    if let Some(request) = app.state.transcript.active_user_request()
        && user_request_action_chooser_is_visible(app)
    {
        render_user_request_action_chooser(
            request,
            &app.state.prompt,
            app.session_id(),
            true,
            area,
            cache,
            buf,
        );
        return;
    }

    if let Some(action) = app.state.plan.review_action()
        && !app.state.view.is_streaming
        && !app.state.view.overlay.is_open()
    {
        render_plan_review_area(app, action, area, cache, buf);
        return;
    }

    if plan_view_control_is_visible(app) {
        render_plan_view_control_area(app, area, cache, buf);
        return;
    }

    render_prompt_input_cached(app, area, cache, buf);
}
