// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod broker;

mod overlay;
mod plan;
mod prompt;
mod transcript;
mod user_request;

use crate::state::{
    InputMode, InputSurface, SelectionPoint, SelectionScrollDirection, TranscriptPoint,
    normalize_paste_newlines,
};
use crate::ui::{clipboard, plan_tab_at};
use ratatui::termina::event::{
    KeyCode, KeyEvent, Modifiers as KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};

use super::ui_action::{GlobalAction, PromptInputAction, UiAction};
use super::{App, wheel::Direction};
use std::time::Instant;

impl App {
    pub(crate) fn prompt_argument_hint(&self) -> Option<String> {
        if self.state.view.overlay.is_open()
            || !self.state.transcript.active_requests().is_empty()
            || self.state.input_mode() != InputMode::Chat
        {
            return None;
        }
        let text = self.state.prompt.text();
        if !text.starts_with('/') {
            return None;
        }
        self.controller()
            .command_snapshot()
            .ok()?
            .argument_hint(&text)
            .map(str::to_owned)
    }

    pub(super) async fn handle_key_events(
        &mut self,
        key_event: KeyEvent,
    ) -> color_eyre::Result<()> {
        self.refresh_command_availability();
        let Some(input) = broker::key_input(key_event) else {
            return Ok(());
        };

        if key_event.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key_event.code, KeyCode::Char('c' | 'C'))
        {
            if self.copy_active_selection() {
                return Ok(());
            }
            // Without this sync an answered question keeps Ctrl+C on the question surface, which cannot quit.
            self.sync_tui_input();
            let target = self.tui_broker().host_focus();
            let input_surface = self.state.view.native_input_surface(
                target,
                &self.state.plan,
                self.state.input_is_empty(),
            );
            return self
                .handle_ui_action(UiAction::from_key(input_surface, key_event))
                .await;
        }
        let shortcut = self.tui_broker().shortcut_command(&input);
        let Some(target) = self.route_tui_input(input).await else {
            return Ok(());
        };
        if target == mimir_plugin::HostFocus::Composer
            && let Some(command_name) = shortcut
        {
            let command_text = format!("/{command_name}");
            if let Some(Ok(command)) = self
                .controller()
                .command_snapshot()
                .expect("attached TUI session is active")
                .accept(&command_text)
            {
                self.execute_accepted_command(command, None).await;
            }
            return Ok(());
        }
        if target == mimir_plugin::HostFocus::Goal && self.handle_goal_view_key(key_event).await {
            return Ok(());
        }

        let input_surface = self.state.view.native_input_surface(
            target,
            &self.state.plan,
            self.state.input_is_empty(),
        );
        let local_escape = key_event.code == KeyCode::Escape
            && match input_surface {
                InputSurface::TranscriptExpansion
                | InputSurface::CommandMenu
                | InputSurface::Overlay => true,
                InputSurface::UserRequest => self
                    .state
                    .transcript
                    .active_user_request()
                    .is_some_and(crate::state::ActiveRequest::notes_visible),
                InputSurface::Prompt => self.state.mentions.is_active(),
                _ => false,
            };

        if key_event.code == KeyCode::Escape && !local_escape && self.revoke_session_navigation() {
            return Ok(());
        }
        if key_event.code == KeyCode::Escape && !local_escape && self.stream_escape_is_available() {
            self.handle_stream_escape();
            return Ok(());
        }
        if key_event.code == KeyCode::Escape
            && !local_escape
            && self.state.view.text_selection.clear()
        {
            self.state.request_redraw();
            return Ok(());
        }

        let action = UiAction::from_key(input_surface, key_event);
        self.handle_ui_action(action).await
    }

    async fn handle_goal_view_key(&mut self, key_event: KeyEvent) -> bool {
        if self.goal_view().is_none()
            || self.state.view.is_streaming
            || self.state.view.overlay.is_open()
        {
            return false;
        }

        let mut activate = None;
        match key_event.code {
            KeyCode::Escape => self.close_goal_view(),
            KeyCode::Up => self
                .goal_view_mut()
                .expect("goal view is open")
                .select_previous_action(),
            KeyCode::Down => self
                .goal_view_mut()
                .expect("goal view is open")
                .select_next_action(),
            KeyCode::PageUp => self
                .goal_view_mut()
                .expect("goal view is open")
                .scroll_up(10),
            KeyCode::PageDown => self
                .goal_view_mut()
                .expect("goal view is open")
                .scroll_down(10),
            KeyCode::Enter if key_event.modifiers.is_empty() => {
                activate = self
                    .goal_view()
                    .expect("goal view is open")
                    .selected_action_value();
            }
            _ => return false,
        }

        if let Some(action) = activate {
            self.close_goal_view();
            match action {
                crate::goal::GoalViewAction::Resume => {
                    self.execute_session_command(
                        crate::commands::SessionCommand::Goal(
                            crate::commands::GoalCommand::Resume { guidance: None },
                        ),
                        None,
                    )
                    .await;
                }
                crate::goal::GoalViewAction::AcceptAlternative => {
                    self.execute_session_command(
                        crate::commands::SessionCommand::Goal(
                            crate::commands::GoalCommand::Resume {
                                guidance: Some(crate::commands::GoalGuidance::AcceptAlternative),
                            },
                        ),
                        None,
                    )
                    .await;
                }
                crate::goal::GoalViewAction::Edit => {
                    self.state.restore_prompt_text("/goal edit ");
                }
                crate::goal::GoalViewAction::Pause => {
                    self.execute_session_command(
                        crate::commands::SessionCommand::Goal(crate::commands::GoalCommand::Pause),
                        None,
                    )
                    .await;
                }
                crate::goal::GoalViewAction::Clear => {
                    self.execute_session_command(
                        crate::commands::SessionCommand::Goal(crate::commands::GoalCommand::Clear),
                        None,
                    )
                    .await;
                }
            }
        } else {
            self.state.request_redraw();
        }
        true
    }

    async fn handle_ui_action(&mut self, action: UiAction) -> color_eyre::Result<()> {
        match action {
            UiAction::Global(GlobalAction::OpenCommands) => self.open_commands(),
            UiAction::Global(GlobalAction::InterruptOrQuit) => self.interrupt_or_quit(),
            UiAction::Global(GlobalAction::TogglePlanView) => self.toggle_plan_view(),
            UiAction::Global(GlobalAction::ToggleDetails) => self.state.toggle_details(),
            UiAction::Global(GlobalAction::ToggleWarnings) => self.toggle_warnings(),
            UiAction::Overlay(action) => {
                self.handle_overlay_key_events(action).await?;
            }
            UiAction::UserRequest(action) => {
                self.handle_user_request_action(action);
            }
            UiAction::PlanReview(action) => {
                self.handle_plan_review_action(action);
            }
            UiAction::PlanView(action) => {
                self.handle_plan_view_action(action);
            }
            UiAction::TranscriptExpansion(action) => {
                if let Some(action) = self.handle_transcript_expansion_action(action) {
                    self.handle_prompt_action(action).await;
                }
            }
            UiAction::Prompt(action) => {
                if self.state.plan.review_is_pending() || self.state.plan.is_view_open() {
                    self.state.plan.focus_control_prompt();
                }
                if matches!(action, PromptInputAction::PasteClipboard)
                    && let Some((text, cursor)) = self.inline_command_handoff_snapshot()
                {
                    self.continue_inline_command(&text, cursor).await;
                }
                self.handle_prompt_action(action).await;
            }
            UiAction::Ignore => {}
        }
        self.cancel_closed_overlay_queries();
        Ok(())
    }

    pub(super) async fn handle_mouse_event(
        &mut self,
        mouse_event: MouseEvent,
        received_at: Instant,
    ) {
        match link_gesture(&mut self.state.view, mouse_event) {
            LinkGesture::None => self.route_mouse_event(mouse_event, received_at).await,
            LinkGesture::Pressed => {}
            LinkGesture::OpenNow(url) => self.open_link(&url),
            LinkGesture::OpenOnRelease(url) => {
                // The release still ends the zero-length selection it began.
                self.route_mouse_event(mouse_event, received_at).await;
                self.open_link(&url);
            }
        }
    }

    fn open_link(&mut self, url: &str) {
        if let Err(error) = super::open_url::open_url(url) {
            self.state
                .add_warning(format!("Could not open {url}: {error}"));
        }
        self.state.request_redraw();
    }

    async fn route_mouse_event(&mut self, mouse_event: MouseEvent, received_at: Instant) {
        if self
            .route_tui_input(broker::pointer_input(mouse_event))
            .await
            .is_none()
        {
            return;
        }
        if self.handle_selection_mouse_event(mouse_event, received_at) {
            return;
        }

        if self.state.view.overlay.is_open() {
            return;
        }

        match mouse_event.kind {
            MouseEventKind::Down(MouseButton::Left)
                if self.state.view.warnings_notice_area.is_some_and(|area| {
                    area.contains(SelectionPoint::new(mouse_event.column, mouse_event.row).into())
                }) =>
            {
                self.toggle_warnings();
            }
            MouseEventKind::Down(_) if self.state.plan.is_view_open() => {
                if let Some(area) = self.state.view.messages_area
                    && let Some(tab) =
                        plan_tab_at(&self.state.plan, area, mouse_event.column, mouse_event.row)
                {
                    self.state.plan.select_tab(tab);
                    self.state.request_redraw();
                }
            }
            MouseEventKind::ScrollUp => self.scroll_wheel(Direction::Up, received_at),
            MouseEventKind::ScrollDown => self.scroll_wheel(Direction::Down, received_at),
            _ => {}
        }
    }

    fn handle_selection_mouse_event(
        &mut self,
        mouse_event: MouseEvent,
        received_at: Instant,
    ) -> bool {
        let point = SelectionPoint::new(mouse_event.column, mouse_event.row);
        let overlay_is_open = self.state.view.overlay.is_open();
        let selecting_prompt = self
            .state
            .view
            .input_area
            .is_some_and(|area| self.state.view.text_selection.is_screen_selection_in(area));
        match mouse_event.kind {
            MouseEventKind::Down(MouseButton::Left) => {
                if overlay_is_open {
                    if self
                        .state
                        .view
                        .root_area
                        .is_some_and(|area| area.contains(point.into()))
                    {
                        self.state.view.text_selection.begin(point);
                        self.state.request_redraw();
                        return true;
                    }
                    return false;
                }

                if self.state.plan.is_view_open()
                    && let Some(area) = self.state.view.messages_area
                    && plan_tab_at(&self.state.plan, area, mouse_event.column, mouse_event.row)
                        .is_some()
                {
                    return false;
                }
                if [self.state.view.messages_area, self.state.view.input_area]
                    .into_iter()
                    .flatten()
                    .any(|area| area.contains(point.into()))
                {
                    if let Some(transcript_point) = self.transcript_point_for_selection(point) {
                        self.state
                            .view
                            .text_selection
                            .begin_transcript(transcript_point);
                    } else {
                        self.state.view.text_selection.begin(point);
                    }
                    self.state.request_redraw();
                    return true;
                }
                false
            }
            MouseEventKind::Drag(MouseButton::Left)
                if self.state.view.text_selection.is_active() =>
            {
                if overlay_is_open || selecting_prompt {
                    self.state.view.text_selection.drag_to(point);
                } else if let Some(transcript_point) = self.transcript_point_for_selection(point) {
                    self.state
                        .view
                        .text_selection
                        .drag_transcript_to(transcript_point);
                } else {
                    self.state.view.text_selection.drag_to(point);
                }
                if !overlay_is_open && !selecting_prompt {
                    self.update_selection_autoscroll(point);
                }
                self.state.request_redraw();
                true
            }
            MouseEventKind::Up(MouseButton::Left) if self.state.view.text_selection.is_active() => {
                let text = if overlay_is_open || selecting_prompt {
                    self.state.view.text_selection.finish_at(point)
                } else if let Some(transcript_point) = self.transcript_point_for_selection(point) {
                    self.state
                        .view
                        .text_selection
                        .finish_transcript_at(transcript_point)
                } else {
                    self.state.view.text_selection.finish_at(point)
                };
                self.state.view.text_selection.set_autoscroll(None);
                let Some(text) = text else {
                    self.state.request_redraw();
                    return true;
                };
                let _ = clipboard::copy_text(&text);
                self.state.request_redraw();
                true
            }
            MouseEventKind::ScrollUp if self.state.view.text_selection.is_active() => {
                self.scroll_wheel(Direction::Up, received_at);
                true
            }
            MouseEventKind::ScrollDown if self.state.view.text_selection.is_active() => {
                self.scroll_wheel(Direction::Down, received_at);
                true
            }
            _ => false,
        }
    }

    fn copy_active_selection(&mut self) -> bool {
        let Some(text) = self.state.view.text_selection.selected_text() else {
            return false;
        };
        let _ = clipboard::copy_text(&text);
        self.state.view.text_selection.clear();
        self.state.request_redraw();
        true
    }

    fn update_selection_autoscroll(&mut self, point: SelectionPoint) {
        let Some(area) = self.state.view.messages_area else {
            self.state.view.text_selection.set_autoscroll(None);
            return;
        };
        let direction = if point.row <= area.top() {
            Some(SelectionScrollDirection::Up)
        } else if point.row >= area.bottom().saturating_sub(1) {
            Some(SelectionScrollDirection::Down)
        } else {
            None
        };
        self.state.view.text_selection.set_autoscroll(direction);
        if let Some(direction) = direction {
            self.scroll_selection(direction);
        }
    }

    pub(super) fn tick_selection_autoscroll(&mut self) {
        let Some(direction) = self.state.view.text_selection.autoscroll_direction() else {
            return;
        };
        if !self.state.view.text_selection.is_active() {
            self.state.view.text_selection.set_autoscroll(None);
            return;
        }
        let Some(area) = self.state.view.messages_area else {
            self.state.view.text_selection.set_autoscroll(None);
            return;
        };

        self.scroll_selection(direction);
        let edge_point = match direction {
            SelectionScrollDirection::Up => SelectionPoint::new(area.left(), area.top()),
            SelectionScrollDirection::Down => SelectionPoint::new(
                area.right().saturating_sub(1),
                area.bottom().saturating_sub(1),
            ),
        };
        if let Some(transcript_point) = self.transcript_point_for_selection(edge_point) {
            self.state
                .view
                .text_selection
                .drag_transcript_to(transcript_point);
        } else {
            self.state.view.text_selection.drag_to(edge_point);
        }
    }

    /// Edge autoscroll ticks every frame, so one row per tick scrolls smoothly.
    fn scroll_selection(&mut self, direction: SelectionScrollDirection) {
        let direction = match direction {
            SelectionScrollDirection::Up => Direction::Up,
            SelectionScrollDirection::Down => Direction::Down,
        };
        self.scroll_active_view(direction, 1);
    }

    fn scroll_wheel(&mut self, direction: Direction, received_at: Instant) {
        let rows = self.wheel.rows(direction, received_at);
        self.scroll_active_view(direction, rows);
    }

    fn transcript_point_for_selection(&self, point: SelectionPoint) -> Option<TranscriptPoint> {
        if self.state.plan.is_view_open() {
            return None;
        }
        let area = self.state.view.messages_area?;
        if !area.contains(point.into()) {
            return None;
        }
        let row_offset = usize::from(point.row.saturating_sub(area.top()));
        Some(TranscriptPoint::new(
            point.column,
            self.state
                .transcript_scroll_offset()
                .saturating_add(row_offset),
        ))
    }

    fn scroll_active_view(&mut self, direction: Direction, rows: u16) {
        match (self.state.plan.is_view_open(), direction) {
            (true, Direction::Up) => self.state.plan.scroll_up(rows),
            (true, Direction::Down) => self.state.plan.scroll_down(rows),
            (false, Direction::Up) => self.state.scroll_up(rows),
            (false, Direction::Down) => self.state.scroll_down(rows),
        }
    }

    async fn continue_inline_command(&mut self, text: &str, cursor: usize) {
        if self.state.is_shell_mode() {
            self.set_input_mode(InputMode::Chat).await;
        }
        self.close_overlay();
        if self.state.input_is_empty() {
            self.state.restore_prompt_text(text);
        } else {
            self.state.prompt.move_cursor_to_byte_offset(0);
            self.state.prompt.insert_str(text);
            if !text.ends_with(char::is_whitespace) {
                self.state.prompt.insert_str(" ");
            }
        }
        self.state.prompt.move_cursor_to_byte_offset(cursor);
    }

    fn inline_command_handoff_snapshot(&self) -> Option<(String, usize)> {
        let crate::state::Overlay::CommandMenu(commands) = &self.state.view.overlay else {
            return None;
        };
        let mut text = commands.filter.text();
        let mut cursor = commands.filter.cursor_byte_offset().unwrap_or(text.len());
        if cursor == text.len() && !text.ends_with(char::is_whitespace) {
            text.push(' ');
            cursor += 1;
        }
        Some((text, cursor))
    }

    pub(super) async fn handle_paste(&mut self, text: &str) {
        if self
            .route_tui_input(mimir_plugin::TuiInput::Paste(text.to_string()))
            .await
            .is_none()
        {
            return;
        }
        self.disarm_quit();
        if self.state.transcript.transcript_expansion_is_open() {
            return;
        }

        if let Some((handoff_text, cursor)) = self.inline_command_handoff_snapshot()
            && let Some(path) = clipboard::normalize_pasted_path(text)
        {
            match clipboard::read_image_path(&path) {
                Ok(image) => {
                    self.continue_inline_command(&handoff_text, cursor).await;
                    self.pending_clipboard_paste = None;
                    self.insert_clipboard_image(image);
                    return;
                }
                Err(clipboard::ImageReadError::NoImage(_)) => {}
                Err(_) => {
                    self.continue_inline_command(&handoff_text, cursor).await;
                    return;
                }
            }
        }

        if self.state.view.overlay.is_open() {
            let text = normalize_paste_newlines(text);
            if self.state.view.overlay.insert_paste_text(text.as_ref()) {
                if let crate::state::Overlay::CommandMenu(commands) = &self.state.view.overlay
                    && let Some((text, cursor)) = commands.prompt_handoff()
                {
                    self.continue_inline_command(&text, cursor).await;
                } else {
                    self.state.view.dirty = true;
                }
            }
            return;
        }

        if self.insert_pasted_image_path(text) {
            return;
        }

        if self.state.transcript.active_user_request().is_some() {
            self.state.transcript.show_user_request_notes();
        }
        self.state.insert_paste(text);
    }

    fn insert_pasted_image_path(&mut self, text: &str) -> bool {
        let Some(path) = clipboard::normalize_pasted_path(text) else {
            return false;
        };

        match clipboard::read_image_path(&path) {
            Ok(image) => {
                self.pending_clipboard_paste = None;
                self.insert_clipboard_image(image);
                true
            }
            Err(clipboard::ImageReadError::NoImage(_)) => false,
            Err(_) => true,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum LinkGesture {
    None,
    /// A press on a link inside a plugin surface, kept from the surface so its row's callback does not also fire.
    Pressed,
    OpenNow(String),
    OpenOnRelease(String),
}

/// Only web and mail links open; a drag or wheel turns a plain press into selection.
fn link_gesture(view: &mut crate::state::ViewState, event: MouseEvent) -> LinkGesture {
    let (column, row) = (event.column, event.row);
    let link = || {
        crate::ui::link_at(&view.links, column, row)
            .filter(|link| {
                ["http://", "https://", "mailto:"]
                    .iter()
                    .any(|scheme| link.destination.starts_with(scheme))
            })
            .cloned()
    };
    match event.kind {
        MouseEventKind::Down(MouseButton::Left) => {
            view.pressed_link = None;
            let Some(link) = link() else {
                return LinkGesture::None;
            };
            if event
                .modifiers
                .intersects(KeyModifiers::CONTROL | KeyModifiers::SUPER)
            {
                return LinkGesture::OpenNow(link.destination);
            }
            let in_surface = link.in_surface;
            view.pressed_link = Some((column, row, link));
            if in_surface {
                LinkGesture::Pressed
            } else {
                LinkGesture::None
            }
        }
        MouseEventKind::Up(MouseButton::Left) => match view.pressed_link.take() {
            Some((pressed_column, pressed_row, pressed))
                if (pressed_column, pressed_row) == (column, row)
                    && event.modifiers.is_empty()
                    && link().as_ref() == Some(&pressed) =>
            {
                if pressed.in_surface {
                    LinkGesture::OpenNow(pressed.destination)
                } else {
                    LinkGesture::OpenOnRelease(pressed.destination)
                }
            }
            _ => LinkGesture::None,
        },
        MouseEventKind::Moved => LinkGesture::None,
        _ => {
            view.pressed_link = None;
            LinkGesture::None
        }
    }
}
