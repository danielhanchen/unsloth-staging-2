// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlanWorkflow {
    phase: PlanWorkflowPhase,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum PlanWorkflowPhase {
    #[default]
    Idle,
    ReviewPending {
        chooser: PlanActionChooser,
    },
    RevisionPending {
        chooser: PlanActionChooser,
    },
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlanActionChooser {
    selected: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanAction {
    Implement,
    ImplementFresh,
    SaveAndStop,
    ViewPlan,
}

const PLAN_ACTIONS: &[PlanAction] = &[
    PlanAction::Implement,
    PlanAction::ImplementFresh,
    PlanAction::SaveAndStop,
    PlanAction::ViewPlan,
];

impl PlanWorkflow {
    pub(super) fn finish_planning(&mut self) {
        self.phase = PlanWorkflowPhase::Idle;
    }

    /// Feedback on a plan under review keeps its chooser for a run that ends without a new proposal.
    pub(super) fn mark_proposal_pending(&mut self) {
        self.phase = match &self.phase {
            PlanWorkflowPhase::ReviewPending { chooser } => PlanWorkflowPhase::RevisionPending {
                chooser: chooser.clone(),
            },
            PlanWorkflowPhase::Idle | PlanWorkflowPhase::RevisionPending { .. } => {
                PlanWorkflowPhase::Idle
            }
        };
    }

    pub(super) fn mark_review_pending(&mut self) {
        self.phase = PlanWorkflowPhase::ReviewPending {
            chooser: PlanActionChooser::new(),
        };
    }

    pub(super) fn restore_review_after_revision(&mut self) -> bool {
        let PlanWorkflowPhase::RevisionPending { chooser } = &self.phase else {
            return false;
        };
        self.phase = PlanWorkflowPhase::ReviewPending {
            chooser: chooser.clone(),
        };
        true
    }

    pub(super) fn finish_review_finalization(&mut self) {
        if !self.restore_review_after_revision() {
            self.mark_review_pending();
        }
    }

    pub(super) fn restore_lifecycle(&mut self, status: mimir_memory::PlanLifecycleStatus) {
        match status {
            mimir_memory::PlanLifecycleStatus::ReviewPending
            | mimir_memory::PlanLifecycleStatus::Accepted => self.restore_review_lifecycle(),
            mimir_memory::PlanLifecycleStatus::SavedStopped
            | mimir_memory::PlanLifecycleStatus::Implementing
            | mimir_memory::PlanLifecycleStatus::Completed
            | mimir_memory::PlanLifecycleStatus::Abandoned => self.finish_planning(),
        }
    }

    fn restore_review_lifecycle(&mut self) {
        self.phase = match &self.phase {
            PlanWorkflowPhase::ReviewPending { chooser }
            | PlanWorkflowPhase::RevisionPending { chooser } => PlanWorkflowPhase::ReviewPending {
                chooser: chooser.clone(),
            },
            PlanWorkflowPhase::Idle => PlanWorkflowPhase::ReviewPending {
                chooser: PlanActionChooser::new(),
            },
        };
    }

    #[must_use]
    pub const fn review_action(&self) -> Option<&PlanActionChooser> {
        match &self.phase {
            PlanWorkflowPhase::ReviewPending { chooser } => Some(chooser),
            PlanWorkflowPhase::Idle | PlanWorkflowPhase::RevisionPending { .. } => None,
        }
    }

    pub fn review_action_mut(&mut self) -> Option<&mut PlanActionChooser> {
        match &mut self.phase {
            PlanWorkflowPhase::ReviewPending { chooser } => Some(chooser),
            PlanWorkflowPhase::Idle | PlanWorkflowPhase::RevisionPending { .. } => None,
        }
    }
}
impl PlanActionChooser {
    #[must_use]
    pub const fn new() -> Self {
        Self { selected: 0 }
    }

    #[must_use]
    pub fn selected_action(&self) -> PlanAction {
        PLAN_ACTIONS
            .get(self.selected)
            .copied()
            .unwrap_or(PlanAction::Implement)
    }

    #[must_use]
    pub const fn selected_index(&self) -> usize {
        self.selected
    }

    pub fn select_next(&mut self) {
        self.selected = (self.selected + 1) % PLAN_ACTIONS.len();
    }

    pub fn select_previous(&mut self) {
        self.selected = if self.selected == 0 {
            PLAN_ACTIONS.len() - 1
        } else {
            self.selected - 1
        };
    }

    pub fn select_index(&mut self, index: usize) {
        self.selected = index.min(PLAN_ACTIONS.len().saturating_sub(1));
    }

    #[must_use]
    pub fn selected_is_last(&self) -> bool {
        self.selected.saturating_add(1) >= PLAN_ACTIONS.len()
    }

    #[must_use]
    pub const fn actions() -> &'static [PlanAction] {
        PLAN_ACTIONS
    }
}
