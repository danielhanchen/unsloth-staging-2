// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::path::Path;

use crate::state::{InputMode, PlanAction};

use super::App;

impl App {
    pub(super) fn handle_plan_action(&mut self, action: PlanAction) {
        match action {
            PlanAction::Implement => {
                self.implement_current_plan(mimir_plugin::session_control::PlanDecision::Implement);
            }
            PlanAction::ImplementFresh => {
                self.implement_current_plan(
                    mimir_plugin::session_control::PlanDecision::ImplementFresh,
                );
            }
            PlanAction::SaveAndStop => self.save_plan_and_stop(),
            PlanAction::ViewPlan => self.toggle_plan_view(),
        }
    }

    pub(super) fn implement_current_plan(
        &mut self,
        decision: mimir_plugin::session_control::PlanDecision,
    ) {
        if self.session.runtime_state.is_none() {
            self.state
                .push_system("No model is set up yet. Choose one with /model.");
            return;
        }

        if !self.reload_current_plan() {
            return;
        }

        let Some(current_document) = self.state.plan.document().cloned() else {
            return;
        };

        self.start_plan_decision(current_document, decision);
    }

    fn start_plan_decision(
        &mut self,
        document: crate::plan::PlanDocument,
        decision: mimir_plugin::session_control::PlanDecision,
    ) {
        if self.transition_pending() {
            return;
        }
        let Some(lifecycle) = self.state.plan.lifecycle() else {
            return;
        };
        let controller = self.controller().clone();
        let plan_id = lifecycle.artifact.plan_id.clone();
        let status = lifecycle.status;
        let fingerprint = document.fingerprint();
        self.start_transition(async move {
            let result = controller
                .decide_plan(&plan_id, &fingerprint, status, decision)
                .await
                .map(|_| ());
            Ok(super::transition::TransitionResult::PlanDecision { document, result })
        });
    }

    /// A terminal transition retires the plan so the next Plan Mode entry drafts a fresh one.
    pub(super) fn apply_plan_lifecycle_state(
        &mut self,
        lifecycle: mimir_memory::SessionPlanLifecycle,
    ) {
        if self.tracked_plan_matches(&lifecycle)
            && matches!(
                lifecycle.status,
                mimir_memory::PlanLifecycleStatus::Completed
                    | mimir_memory::PlanLifecycleStatus::Abandoned
            )
        {
            self.clear_current_plan();
            self.state.request_redraw();
            return;
        }
        self.state.plan.set_lifecycle(lifecycle);
        self.state.plan.finish_planning();
        self.state.plan.close_view();
        self.state.set_input_mode(InputMode::Chat);
        self.state.request_redraw();
    }

    fn tracked_plan_matches(&self, lifecycle: &mimir_memory::SessionPlanLifecycle) -> bool {
        self.state
            .plan
            .lifecycle()
            .is_some_and(|current| current.artifact.plan_id == lifecycle.artifact.plan_id)
    }

    pub(super) fn reload_current_plan(&mut self) -> bool {
        let Some(artifact) = self.state.plan.tracked_artifact().cloned() else {
            return self.state.plan.has_document();
        };

        match crate::plan::PlanStore::load_artifact(&artifact) {
            Ok(Some(document)) => {
                if self.state.plan.set_document(document) {
                    self.sync_plan_artifact_watch();
                    true
                } else {
                    false
                }
            }
            Ok(None) => {
                self.plan_unavailable(format!(
                    "Plan unavailable · {} · file is missing",
                    artifact.path().display()
                ));
                false
            }
            Err(error) => {
                self.plan_unavailable(format!("Plan unavailable · {error}"));
                false
            }
        }
    }

    fn plan_unavailable(&mut self, diagnostic: String) {
        if self.state.plan.mark_unavailable(diagnostic.clone()) {
            self.state.push_system(diagnostic);
        }
        self.sync_plan_artifact_watch();
    }

    pub(super) fn handle_plan_artifact_changed(&mut self, generation: u64, path: &Path) {
        if !self.plan_watcher.accepts_event(generation, path) {
            return;
        }

        self.reload_current_plan();
        self.state.request_redraw();
    }

    pub(super) fn handle_plan_artifact_watch_failed(
        &mut self,
        generation: u64,
        path: &Path,
        message: &str,
    ) {
        if !self.plan_watcher.accepts_event(generation, path) {
            return;
        }

        self.state
            .push_system(format!("Error watching plan: {message}"));
        self.state.request_redraw();
    }

    pub(super) fn clear_current_plan(&mut self) {
        self.state.plan.clear_document();
        self.plan_watcher.clear();
    }

    pub(super) fn handle_assistant_completion(&mut self) {
        if !self.state.is_plan_mode() {
            return;
        }

        if self.state.plan.finish_review_finalization() {
            return;
        }

        if self.state.plan.review_is_pending() {
            return;
        }

        self.state.plan.begin_planning();
    }

    pub(super) fn handle_plan_proposal(
        &mut self,
        session_id: &str,
        document: Option<crate::plan::PlanDocument>,
    ) {
        if !self.state.is_plan_mode() {
            self.state.request_redraw();
            return;
        }
        if session_id != self.session.config.id {
            self.state.request_redraw();
            return;
        }

        let Some(document) = document else {
            self.state
                .push_system("Observed plan artifact is unavailable".to_string());
            return;
        };

        let lifecycle = document.lifecycle(mimir_memory::PlanLifecycleStatus::ReviewPending);
        self.state.plan.set_document(document);
        self.state.plan.set_finalizing_lifecycle(lifecycle);
        self.sync_plan_artifact_watch();
        self.refresh_status_from_session();
    }

    pub(super) fn restore_plan_for_session(
        &mut self,
        lifecycle: Option<mimir_memory::SessionPlanLifecycle>,
    ) {
        let Some(lifecycle) = lifecycle else {
            self.clear_current_plan();
            return;
        };

        if matches!(
            lifecycle.status,
            mimir_memory::PlanLifecycleStatus::Completed
                | mimir_memory::PlanLifecycleStatus::Abandoned
        ) {
            self.clear_current_plan();
            return;
        }
        let snapshot = self
            .plan_store
            .artifact_snapshot(&self.session.config.id, &lifecycle.artifact);
        self.state.plan.track_artifact(snapshot);
        self.state.plan.restore_lifecycle(lifecycle);
        self.state.plan.close_view();
        self.reload_current_plan();
        self.state.request_redraw();
    }

    fn save_plan_and_stop(&mut self) {
        if !self.reload_current_plan() {
            return;
        }
        let Some(document) = self.state.plan.document().cloned() else {
            return;
        };
        self.start_plan_decision(
            document,
            mimir_plugin::session_control::PlanDecision::SaveAndStop,
        );
    }

    fn sync_plan_artifact_watch(&mut self) {
        let Some(artifact) = self.state.plan.tracked_artifact().cloned() else {
            self.plan_watcher.clear();
            return;
        };

        let sender = self.events.sender();
        if let Err(error) = self.plan_watcher.watch(&artifact, &sender) {
            self.state
                .push_system(format!("Error watching plan: {error}"));
        }
    }
}
