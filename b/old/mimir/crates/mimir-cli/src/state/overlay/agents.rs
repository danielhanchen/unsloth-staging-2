// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::{
    config::{AgentWidgetMode, SubagentSettings},
    state::{TextEdit, TextEditor},
    subagents::runs::{SubagentSnapshot, SubagentType},
};

// Values loaded from disk advance to the next larger choice before wrapping.
const CONCURRENCY_CHOICES: [usize; 5] = [1, 2, 4, 8, 16];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum AgentsSection {
    #[default]
    Runs,
    Subagents,
    Settings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RunActionChoice {
    Steer,
    Stop,
}

impl RunActionChoice {
    pub(crate) const fn index(self) -> usize {
        match self {
            Self::Steer => 0,
            Self::Stop => 1,
        }
    }

    const fn toggled(self) -> Self {
        match self {
            Self::Steer => Self::Stop,
            Self::Stop => Self::Steer,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum AgentsRunMode {
    List,
    Actions {
        run_id: String,
        attempt: u32,
        selected: RunActionChoice,
    },
    Steering {
        run_id: String,
        attempt: u32,
        message: Box<TextEditor>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SubagentSetting {
    Widget,
    MaxConcurrent,
}

impl SubagentSetting {
    pub(crate) const fn from_index(index: usize) -> Self {
        match index {
            1 => Self::MaxConcurrent,
            _ => Self::Widget,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum AgentsAction {
    None,
    Stop {
        run_id: String,
        attempt: u32,
    },
    Steer {
        run_id: String,
        attempt: u32,
        message: String,
    },
    Refresh,
    SetSettings {
        settings: SubagentSettings,
        changed: SubagentSetting,
    },
}

#[derive(Debug, Clone)]
pub struct AgentsOverlay {
    pub(crate) section: AgentsSection,
    pub(crate) selected: usize,
    pub(crate) runs: Vec<SubagentSnapshot>,
    pub(crate) definitions: Vec<SubagentType>,
    pub(crate) catalog_warnings: Vec<String>,
    pub(crate) settings: SubagentSettings,
    pub(crate) run_mode: AgentsRunMode,
    /// Catalog reloads and settings changes wait for an idle session; run actions do not.
    busy: bool,
    /// Why the last steer or stop was refused; cleared by the next key.
    notice: Option<String>,
}

impl AgentsOverlay {
    pub(crate) fn new(
        runs: Vec<SubagentSnapshot>,
        definitions: Vec<SubagentType>,
        catalog_warnings: Vec<String>,
        settings: SubagentSettings,
    ) -> Self {
        Self {
            section: AgentsSection::Runs,
            selected: 0,
            runs,
            definitions,
            catalog_warnings,
            settings,
            run_mode: AgentsRunMode::List,
            busy: false,
            notice: None,
        }
    }

    pub(crate) fn set_busy(&mut self, busy: bool) -> bool {
        let changed = self.busy != busy;
        self.busy = busy;
        changed
    }

    pub(crate) const fn is_busy(&self) -> bool {
        self.busy
    }

    pub(crate) fn refresh(
        &mut self,
        runs: Vec<SubagentSnapshot>,
        definitions: Vec<SubagentType>,
        catalog_warnings: Vec<String>,
    ) -> bool {
        let changed = self.runs != runs
            || self.definitions != definitions
            || self.catalog_warnings != catalog_warnings;
        let selected_run = (self.section == AgentsSection::Runs)
            .then(|| {
                self.runs
                    .get(self.selected)
                    .map(|run| (run.id.clone(), run.attempt))
            })
            .flatten();
        self.runs = runs;
        if let Some((run_id, attempt)) = selected_run
            && let Some(index) = self
                .runs
                .iter()
                .position(|run| run.id == run_id && run.attempt == attempt)
        {
            self.selected = index;
        }
        self.definitions = definitions;
        self.catalog_warnings = catalog_warnings;
        // A steering draft stays visible after its attempt ends: the runtime refuses it.
        if let AgentsRunMode::Actions {
            run_id, attempt, ..
        } = &self.run_mode
            && !self.is_active_attempt(run_id, *attempt)
        {
            self.run_mode = AgentsRunMode::List;
        }
        self.clamp_selection();
        changed
    }

    pub(crate) fn select_previous(&mut self) {
        match &mut self.run_mode {
            AgentsRunMode::Actions { selected, .. } => *selected = selected.toggled(),
            AgentsRunMode::Steering { .. } => {}
            AgentsRunMode::List => {
                let count = self.row_count();
                if count > 0 {
                    self.selected = self.selected.checked_sub(1).unwrap_or(count - 1);
                }
            }
        }
    }

    pub(crate) fn select_next(&mut self) {
        match &mut self.run_mode {
            AgentsRunMode::Actions { selected, .. } => *selected = selected.toggled(),
            AgentsRunMode::Steering { .. } => {}
            AgentsRunMode::List => {
                let count = self.row_count();
                if count > 0 {
                    self.selected = (self.selected + 1) % count;
                }
            }
        }
    }

    pub(crate) fn previous_section(&mut self) {
        if !matches!(&self.run_mode, AgentsRunMode::List) {
            return;
        }
        self.section = match self.section {
            AgentsSection::Runs => AgentsSection::Settings,
            AgentsSection::Subagents => AgentsSection::Runs,
            AgentsSection::Settings => AgentsSection::Subagents,
        };
        self.selected = 0;
    }

    pub(crate) fn next_section(&mut self) {
        if !matches!(&self.run_mode, AgentsRunMode::List) {
            return;
        }
        self.section = match self.section {
            AgentsSection::Runs => AgentsSection::Subagents,
            AgentsSection::Subagents => AgentsSection::Settings,
            AgentsSection::Settings => AgentsSection::Runs,
        };
        self.selected = 0;
    }

    pub(crate) fn back(&mut self) -> bool {
        match &self.run_mode {
            AgentsRunMode::Steering {
                run_id, attempt, ..
            } => {
                self.run_mode = if self.is_active_attempt(run_id, *attempt) {
                    AgentsRunMode::Actions {
                        run_id: run_id.clone(),
                        attempt: *attempt,
                        selected: RunActionChoice::Steer,
                    }
                } else {
                    AgentsRunMode::List
                };
                true
            }
            AgentsRunMode::Actions { .. } => {
                self.run_mode = AgentsRunMode::List;
                true
            }
            AgentsRunMode::List => false,
        }
    }

    pub(crate) fn activate(&mut self) -> AgentsAction {
        match &self.run_mode {
            AgentsRunMode::Actions {
                run_id,
                attempt,
                selected,
            } => {
                let run_id = run_id.clone();
                match selected {
                    RunActionChoice::Steer => {
                        self.run_mode = AgentsRunMode::Steering {
                            run_id,
                            attempt: *attempt,
                            message: Box::new(TextEditor::new()),
                        };
                        AgentsAction::None
                    }
                    RunActionChoice::Stop => {
                        let attempt = *attempt;
                        self.run_mode = AgentsRunMode::List;
                        AgentsAction::Stop { run_id, attempt }
                    }
                }
            }
            AgentsRunMode::Steering {
                run_id,
                attempt,
                message,
            } => {
                let text = message.text();
                let text = text.trim();
                if text.is_empty() {
                    return AgentsAction::None;
                }
                // The draft stays until `finish_run_action` reports delivery.
                AgentsAction::Steer {
                    run_id: run_id.clone(),
                    attempt: *attempt,
                    message: text.to_string(),
                }
            }
            AgentsRunMode::List => self.activate_list(),
        }
    }

    pub(crate) fn finish_run_action(&mut self, outcome: Result<(), String>) {
        match outcome {
            Ok(()) => {
                if self.is_steering() {
                    self.run_mode = AgentsRunMode::List;
                }
            }
            Err(notice) => self.notice = Some(notice),
        }
    }

    pub(crate) fn clear_notice(&mut self) {
        self.notice = None;
    }

    pub(crate) fn run_notice(&self) -> Option<String> {
        if let Some(notice) = &self.notice {
            return Some(notice.clone());
        }
        match &self.run_mode {
            AgentsRunMode::Steering {
                run_id, attempt, ..
            } if !self.is_active_attempt(run_id, *attempt) => Some(format!(
                "Attempt {attempt} of {run_id} has ended; this guidance cannot be delivered"
            )),
            _ => None,
        }
    }

    pub(crate) fn apply_message_edit(&mut self, edit: TextEdit) -> bool {
        let AgentsRunMode::Steering { message, .. } = &mut self.run_mode else {
            return false;
        };
        message.apply_edit(edit)
    }

    pub(crate) const fn is_steering(&self) -> bool {
        matches!(&self.run_mode, AgentsRunMode::Steering { .. })
    }

    pub(crate) fn insert_paste_text(&mut self, text: &str) -> bool {
        let AgentsRunMode::Steering { message, .. } = &mut self.run_mode else {
            return false;
        };
        message.insert_str(text);
        true
    }

    pub(crate) fn selected_run(&self) -> Option<&SubagentSnapshot> {
        (self.section == AgentsSection::Runs)
            .then(|| self.runs.get(self.selected))
            .flatten()
    }

    pub(crate) fn selected_definition(&self) -> Option<&SubagentType> {
        if self.section != AgentsSection::Subagents {
            return None;
        }
        self.definitions.get(self.selected)
    }

    pub(crate) fn selected_catalog_warning(&self) -> Option<&str> {
        if self.section != AgentsSection::Subagents {
            return None;
        }
        self.selected
            .checked_sub(self.definitions.len())
            .and_then(|index| self.catalog_warnings.get(index))
            .map(String::as_str)
    }

    pub(crate) fn increase_selected_setting(&mut self) -> AgentsAction {
        self.change_selected_setting(true)
    }

    pub(crate) fn decrease_selected_setting(&mut self) -> AgentsAction {
        self.change_selected_setting(false)
    }

    fn activate_list(&mut self) -> AgentsAction {
        match self.section {
            AgentsSection::Runs => {
                if let Some((run_id, attempt)) = self
                    .runs
                    .get(self.selected)
                    .filter(|run| !run.status.is_terminal())
                    .map(|run| (run.id.clone(), run.attempt))
                {
                    self.run_mode = AgentsRunMode::Actions {
                        run_id,
                        attempt,
                        selected: RunActionChoice::Steer,
                    };
                }
                AgentsAction::None
            }
            AgentsSection::Subagents if self.busy => AgentsAction::None,
            AgentsSection::Subagents => AgentsAction::Refresh,
            AgentsSection::Settings => self.increase_selected_setting(),
        }
    }

    fn change_selected_setting(&mut self, increase: bool) -> AgentsAction {
        if self.busy {
            return AgentsAction::None;
        }
        let changed = SubagentSetting::from_index(self.selected);
        match changed {
            SubagentSetting::Widget => {
                self.settings.widget_mode = match self.settings.widget_mode {
                    AgentWidgetMode::Background => AgentWidgetMode::Off,
                    AgentWidgetMode::Off => AgentWidgetMode::Background,
                };
            }
            SubagentSetting::MaxConcurrent => {
                self.settings.max_concurrent = if increase {
                    next_choice(self.settings.max_concurrent, &CONCURRENCY_CHOICES)
                } else {
                    previous_choice(self.settings.max_concurrent, &CONCURRENCY_CHOICES)
                };
            }
        }
        AgentsAction::SetSettings {
            settings: self.settings.clone(),
            changed,
        }
    }

    fn is_active_attempt(&self, run_id: &str, attempt: u32) -> bool {
        self.runs
            .iter()
            .any(|run| run.id == run_id && run.attempt == attempt && !run.status.is_terminal())
    }

    fn row_count(&self) -> usize {
        match self.section {
            AgentsSection::Runs => self.runs.len(),
            AgentsSection::Subagents => self
                .definitions
                .len()
                .saturating_add(self.catalog_warnings.len())
                .max(1),
            AgentsSection::Settings => 2,
        }
    }

    fn clamp_selection(&mut self) {
        self.selected = self.selected.min(self.row_count().saturating_sub(1));
    }
}

fn next_choice<T: Copy + Ord>(current: T, choices: &[T]) -> T {
    choices
        .iter()
        .copied()
        .find(|choice| *choice > current)
        .unwrap_or_else(|| {
            choices
                .first()
                .copied()
                .expect("setting choices must not be empty")
        })
}

fn previous_choice<T: Copy + Ord>(current: T, choices: &[T]) -> T {
    choices
        .iter()
        .copied()
        .rev()
        .find(|choice| *choice < current)
        .unwrap_or_else(|| {
            choices
                .last()
                .copied()
                .expect("setting choices must not be empty")
        })
}
