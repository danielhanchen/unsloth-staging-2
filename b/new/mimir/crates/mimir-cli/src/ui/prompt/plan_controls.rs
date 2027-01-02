// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::borrow::Cow;

use ratatui::{buffer::Buffer, layout::Rect};

use crate::{
    app::App,
    state::{PlanAction, PlanActionChooser, PlanControlFocus},
};

use super::{
    PromptRenderCache,
    input::render_prompt_input_with_cursor,
    layout::{prompt_composer_line_count_cached, prompt_height_for_text_rows},
};
use crate::ui::action_chooser::{ActionChoice, action_chooser_height, render_action_chooser};

pub(super) fn plan_review_area_height(
    app: &App,
    prompt_width: u16,
    cache: &mut PromptRenderCache,
) -> u16 {
    action_chooser_height(PlanActionChooser::actions().len()).saturating_add(
        prompt_height_for_text_rows(prompt_composer_line_count_cached(
            &app.state.prompt,
            prompt_width,
            app.session_id(),
            app.state.input_mode(),
            cache,
        )),
    )
}

pub(super) fn plan_view_control_area_height(
    app: &App,
    prompt_width: u16,
    cache: &mut PromptRenderCache,
) -> u16 {
    action_chooser_height(1).saturating_add(prompt_height_for_text_rows(
        prompt_composer_line_count_cached(
            &app.state.prompt,
            prompt_width,
            app.session_id(),
            app.state.input_mode(),
            cache,
        ),
    ))
}

fn render_plan_action_chooser(app: &App, action: &PlanActionChooser, area: Rect, buf: &mut Buffer) {
    let options = PlanActionChooser::actions()
        .iter()
        .enumerate()
        .map(|(index, option)| ActionChoice {
            label: plan_action_label(*option, app.state.plan.is_view_open()),
            description: plan_action_description(*option, app.state.plan.is_view_open()),
            selected: app.state.plan.control_focus() == PlanControlFocus::Actions
                && index == action.selected_index(),
        })
        .collect::<Vec<_>>();
    render_action_chooser("Choose next action", &options, area, buf);
}

pub(super) fn render_plan_review_area(
    app: &App,
    action: &PlanActionChooser,
    area: Rect,
    cache: &mut PromptRenderCache,

    buf: &mut Buffer,
) {
    let chooser_height = action_chooser_height(PlanActionChooser::actions().len()).min(area.height);
    let chooser = Rect::new(area.x, area.y, area.width, chooser_height);
    render_plan_action_chooser(app, action, chooser, buf);

    let prompt_y = area.y.saturating_add(chooser_height);
    if prompt_y < area.bottom() {
        let cursor_visible = app.state.plan.control_focus() == PlanControlFocus::Prompt;
        render_prompt_input_with_cursor(
            app,
            Rect::new(area.x, prompt_y, area.width, area.bottom() - prompt_y),
            cursor_visible,
            cache,
            buf,
        );
    }
}

pub(super) fn render_plan_view_control_area(
    app: &App,
    area: Rect,
    cache: &mut PromptRenderCache,
    buf: &mut Buffer,
) {
    let chooser_height = action_chooser_height(1).min(area.height);
    let chooser = Rect::new(area.x, area.y, area.width, chooser_height);
    render_action_chooser(
        "Plan view",
        &[ActionChoice {
            label: "Back to the chat Ctrl+P",
            description: Cow::Borrowed("Return to chat."),
            selected: app.state.plan.control_focus() == PlanControlFocus::Actions,
        }],
        chooser,
        buf,
    );

    let prompt_y = area.y.saturating_add(chooser_height);
    if prompt_y < area.bottom() {
        let cursor_visible = app.state.plan.control_focus() == PlanControlFocus::Prompt;
        render_prompt_input_with_cursor(
            app,
            Rect::new(area.x, prompt_y, area.width, area.bottom() - prompt_y),
            cursor_visible,
            cache,
            buf,
        );
    }
}

fn plan_action_label(action: PlanAction, plan_view_open: bool) -> &'static str {
    match action {
        PlanAction::Implement => "Confirm and implement",
        PlanAction::ImplementFresh => "Implement in a fresh context",
        PlanAction::SaveAndStop => "Save the plan and stop",
        PlanAction::ViewPlan if plan_view_open => "Back to the chat Ctrl+P",
        PlanAction::ViewPlan => "View entire plan Ctrl+P",
    }
}

fn plan_action_description(action: PlanAction, plan_view_open: bool) -> Cow<'static, str> {
    match action {
        PlanAction::Implement => Cow::Borrowed("Keep this conversation and start building."),
        PlanAction::ImplementFresh => {
            Cow::Borrowed("Clear the conversation and build from the plan alone.")
        }
        PlanAction::SaveAndStop => Cow::Borrowed("Save without starting implementation."),
        PlanAction::ViewPlan if plan_view_open => Cow::Borrowed("Return to inline review."),
        PlanAction::ViewPlan => Cow::Borrowed("Show every plan section."),
    }
}

pub(super) fn plan_action_chooser_is_visible(app: &App) -> bool {
    !app.state.transcript.transcript_expansion_is_open()
        && app.state.transcript.active_user_request().is_none()
        && app.state.plan.review_action().is_some()
        && !app.state.view.is_streaming
        && !app.state.view.overlay.is_open()
}

pub(super) fn plan_view_control_is_visible(app: &App) -> bool {
    !app.state.transcript.transcript_expansion_is_open()
        && app.state.transcript.active_user_request().is_none()
        && app.state.plan.review_action().is_none()
        && app.state.plan.is_view_open()
        && !app.state.view.is_streaming
        && !app.state.view.overlay.is_open()
}
