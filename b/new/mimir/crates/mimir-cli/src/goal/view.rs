// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::{GoalPhase, GoalRecord};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GoalViewAction {
    Resume,
    AcceptAlternative,
    Edit,
    Pause,
    Clear,
}

impl GoalViewAction {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Resume => "Resume",
            Self::AcceptAlternative => "Accept alternative",
            Self::Edit => "Edit objective",
            Self::Pause => "Pause",
            Self::Clear => "Clear",
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct GoalViewState {
    record: GoalRecord,
    selected_action: usize,
    scroll_offset: usize,
    body_lines: usize,
    body_height: u16,
}

impl GoalViewState {
    pub(crate) fn new(record: GoalRecord) -> Self {
        Self {
            record,
            selected_action: 0,
            scroll_offset: 0,
            body_lines: 0,
            body_height: 0,
        }
    }

    pub(crate) const fn record(&self) -> &GoalRecord {
        &self.record
    }
    pub(crate) const fn selected_action(&self) -> usize {
        self.selected_action
    }
    pub(crate) const fn scroll_offset(&self) -> usize {
        self.scroll_offset
    }

    pub(crate) fn actions(&self) -> &'static [GoalViewAction] {
        match self.record.phase {
            GoalPhase::Active => &[
                GoalViewAction::Edit,
                GoalViewAction::Pause,
                GoalViewAction::Clear,
            ],
            GoalPhase::Paused | GoalPhase::Blocked if self.record.alternative.is_some() => &[
                GoalViewAction::Resume,
                GoalViewAction::AcceptAlternative,
                GoalViewAction::Edit,
                GoalViewAction::Clear,
            ],
            GoalPhase::Paused | GoalPhase::Blocked => &[
                GoalViewAction::Resume,
                GoalViewAction::Edit,
                GoalViewAction::Clear,
            ],
            GoalPhase::Complete | GoalPhase::Cleared => &[],
        }
    }

    pub(crate) fn selected_action_value(&self) -> Option<GoalViewAction> {
        self.actions().get(self.selected_action).copied()
    }

    pub(crate) fn select_next_action(&mut self) {
        self.selected_action =
            (self.selected_action + 1).min(self.actions().len().saturating_sub(1));
    }

    pub(crate) fn select_previous_action(&mut self) {
        self.selected_action = self.selected_action.saturating_sub(1);
    }

    pub(crate) fn update_scroll_dimensions(&mut self, body_lines: usize, body_height: u16) {
        self.body_lines = body_lines;
        self.body_height = body_height;
        self.scroll_offset = self.scroll_offset.min(self.max_scroll());
    }

    pub(crate) fn scroll_up(&mut self, rows: usize) {
        self.scroll_offset = self.scroll_offset.saturating_sub(rows);
    }

    pub(crate) fn scroll_down(&mut self, rows: usize) {
        self.scroll_offset = self
            .scroll_offset
            .saturating_add(rows)
            .min(self.max_scroll());
    }

    fn max_scroll(&self) -> usize {
        self.body_lines
            .saturating_sub(usize::from(self.body_height))
    }
}
