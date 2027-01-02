// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum InputMode {
    #[default]
    Chat,
    Plan,
    Shell,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InputModeState {
    mode: InputMode,
    shell_return_mode: Option<InputMode>,
}

impl InputModeState {
    #[must_use]
    pub const fn mode(&self) -> InputMode {
        self.mode
    }

    #[must_use]
    pub const fn is_shell(&self) -> bool {
        matches!(self.mode, InputMode::Shell)
    }

    #[must_use]
    pub const fn is_plan(&self) -> bool {
        matches!(self.mode, InputMode::Plan)
    }

    pub fn set(&mut self, mode: InputMode) {
        self.mode = mode;
        if !matches!(mode, InputMode::Shell) {
            self.shell_return_mode = None;
        }
    }

    #[must_use]
    pub fn toggle_plan(&mut self) -> InputMode {
        let mode = if self.is_plan() {
            InputMode::Chat
        } else {
            InputMode::Plan
        };
        self.set(mode);
        mode
    }

    #[must_use]
    pub fn enter_shell(&mut self) -> bool {
        if self.is_shell() {
            return false;
        }
        self.shell_return_mode = Some(self.mode);
        self.mode = InputMode::Shell;
        true
    }

    #[must_use]
    pub fn exit_shell(&mut self) -> bool {
        if !self.is_shell() {
            return false;
        }
        self.mode = self.shell_return_mode.take().unwrap_or(InputMode::Chat);
        true
    }
}
