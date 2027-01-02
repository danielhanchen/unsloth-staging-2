// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_plugin::{HostFocus, InputKey, InputModifiers, InputOutcome, PointerAction, TuiInput};
use ratatui::termina::event::{
    KeyCode, KeyEvent, Modifiers, MouseButton, MouseEvent, MouseEventKind,
};

use crate::app::App;

impl App {
    pub(in crate::app) fn sync_tui_input(&self) {
        let mut host = self
            .state
            .view
            .host_input_state(&self.state.plan, &self.state.transcript);
        host.goal = self.goal_view().is_some() && !self.state.view.is_streaming;
        // The inline command menu belongs to the suspended native composer; real host overlays keep input priority.
        if matches!(
            self.state.view.overlay,
            crate::state::Overlay::CommandMenu(_)
        ) && self.tui_broker().selected_view_extent() == Some(mimir_plugin::ViewExtent::Composer)
        {
            host.overlay = false;
        }
        self.tui_broker().set_host_input(host);
        if let Some(area) = self.state.view.root_area {
            crate::ui::scenes::sync_overlay(self, area);
        }
    }

    pub(in crate::app) fn sync_tui_composer(&mut self) {
        let mut changed = false;
        for edit in self.tui_broker().take_composer_edits() {
            if edit.session_id != self.session.config.id {
                continue;
            }
            if self
                .state
                .prompt
                .edit_draft(edit.revision, edit.range, &edit.replacement, edit.cursor)
                .is_ok()
            {
                changed = true;
            }
        }
        if let Ok(draft) = self.state.prompt.draft_snapshot() {
            self.tui_broker().sync_composer(
                mimir_plugin::ComposerDraft {
                    session_id: self.session.config.id.clone(),
                    text: draft.text,
                    cursor: draft.cursor,
                    revision: draft.revision,
                },
                self.state.prompt.structured_ranges(),
            );
        }
        if changed {
            self.state.view.dirty = true;
            self.refresh_mention_picker();
        }
    }

    pub(super) async fn route_tui_input(&mut self, input: TuiInput) -> Option<HostFocus> {
        self.sync_tui_composer();
        self.sync_tui_input();
        let outcome = self.tui_broker().route_input(input).await;
        self.sync_tui_composer();
        match outcome {
            Ok(InputOutcome::Consumed) => {
                self.state.request_redraw();
                None
            }
            Ok(InputOutcome::Native(target)) => Some(target),
            Ok(InputOutcome::Reserved) => {
                // Safety bindings never go to a guest.
                Some(self.tui_broker().host_focus())
            }
            Err(_) => None,
        }
    }
}

fn modifiers(flags: Modifiers) -> InputModifiers {
    InputModifiers {
        control: flags.contains(Modifiers::CONTROL),
        alt: flags.contains(Modifiers::ALT),
        shift: flags.contains(Modifiers::SHIFT),
        super_key: flags.contains(Modifiers::SUPER),
    }
}

pub(super) fn key_input(event: KeyEvent) -> Option<TuiInput> {
    let key = match event.code {
        KeyCode::Char(character) => InputKey::Character(character),
        KeyCode::Escape => InputKey::Escape,
        KeyCode::Tab => InputKey::Tab,
        KeyCode::BackTab => InputKey::BackTab,
        KeyCode::Enter => InputKey::Enter,
        KeyCode::Backspace => InputKey::Backspace,
        KeyCode::Delete => InputKey::Delete,
        KeyCode::Up => InputKey::Up,
        KeyCode::Down => InputKey::Down,
        KeyCode::Left => InputKey::Left,
        KeyCode::Right => InputKey::Right,
        KeyCode::Home => InputKey::Home,
        KeyCode::End => InputKey::End,
        KeyCode::PageUp => InputKey::PageUp,
        KeyCode::PageDown => InputKey::PageDown,
        KeyCode::Function(number) => InputKey::Function(number),
        _ => return None,
    };
    Some(TuiInput::Key {
        key,
        modifiers: modifiers(event.modifiers),
    })
}

pub(super) fn pointer_input(event: MouseEvent) -> TuiInput {
    let (action, button) = match event.kind {
        MouseEventKind::Down(button) => (PointerAction::Down, Some(button)),
        MouseEventKind::Up(button) => (PointerAction::Up, Some(button)),
        MouseEventKind::Drag(button) => (PointerAction::Drag, Some(button)),
        MouseEventKind::ScrollUp => (PointerAction::ScrollUp, None),
        MouseEventKind::ScrollDown => (PointerAction::ScrollDown, None),
        _ => (PointerAction::Move, None),
    };
    let button = match button {
        Some(MouseButton::Left) => 1,
        Some(MouseButton::Middle) => 2,
        Some(MouseButton::Right) => 3,
        _ => 0,
    };
    TuiInput::Pointer {
        x: event.column,
        y: event.row,
        action,
        button,
        modifiers: modifiers(event.modifiers),
    }
}
