// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_agent::{SessionMode, events::SessionEvent};

use crate::{
    events::{EventOutcome, EventRunState, EventRunStatsSummary, EventToolSummary},
    plan::PlanDocument,
};

#[derive(Debug, Default)]
pub(in crate::headless) struct RunState {
    run: EventRunState,
    plan: Option<PlanDocument>,
    cancel_requested: bool,
    completion: Option<mimir_types::StopReason>,
}

impl RunState {
    pub(in crate::headless) fn new() -> Self {
        Self {
            run: EventRunState::new(),
            plan: None,
            cancel_requested: false,
            completion: None,
        }
    }

    pub(in crate::headless) fn observe_event(
        &mut self,
        event: &SessionEvent,
        mode: SessionMode,
        plan_document: Option<PlanDocument>,
    ) {
        let outcome = EventOutcome::from_event(event);
        if matches!(outcome, EventOutcome::PlanProposed(_)) {
            self.plan = plan_document;
        }
        self.run.record_outcome(outcome, mode);
    }

    /// Receipt completion is authoritative even when presentation events lag.
    pub(in crate::headless) fn complete(&mut self, reason: mimir_types::StopReason) {
        self.completion = Some(reason);
    }

    pub(in crate::headless) fn stop_reason(&self) -> Option<&mimir_types::StopReason> {
        self.completion
            .as_ref()
            .or_else(|| self.output().map(|output| &output.stop_reason))
    }

    pub(in crate::headless) fn pin_primary_result(&mut self) {
        self.run.pin_primary_result();
    }

    pub(in crate::headless) fn refresh_primary_result(&mut self) {
        self.run.refresh_primary_result();
    }

    pub(in crate::headless) const fn primary_result_is_pinned(&self) -> bool {
        self.run.primary_result_is_pinned()
    }

    pub(in crate::headless) fn final_text(&self) -> String {
        self.run.final_text()
    }

    pub(in crate::headless) fn output(&self) -> Option<&mimir_agent::AgentOutput> {
        self.run.output()
    }
    pub(in crate::headless) fn execution(&self) -> Option<&mimir_agent::ExecutionSummary> {
        self.run.execution()
    }

    pub(in crate::headless) const fn total_turns(&self) -> u32 {
        self.run.total_turns()
    }

    pub(in crate::headless) fn usage(&self) -> Option<&mimir_types::Usage> {
        self.run.usage()
    }

    pub(in crate::headless) fn mode(&self) -> Option<SessionMode> {
        self.run.mode()
    }

    pub(in crate::headless) fn plan(&self) -> Option<&PlanDocument> {
        self.plan.as_ref()
    }

    pub(in crate::headless) fn error(&self) -> Option<&str> {
        self.run.error()
    }

    pub(in crate::headless) fn terminal_error(&self) -> Option<&str> {
        self.error().or_else(|| {
            if self.is_cancelled() {
                return Some("run cancelled");
            }
            if self.stop_reason() == Some(&mimir_types::StopReason::Error) {
                return Some("agent run failed");
            }
            let deadline = self.stop_reason() == Some(&mimir_types::StopReason::Deadline)
                || self.execution().is_some_and(|execution| {
                    execution.terminal_cause == mimir_types::ExecutionTerminalCause::Deadline
                });
            deadline.then_some("execution deadline reached")
        })
    }

    pub(in crate::headless) fn request_cancel(&mut self) {
        self.cancel_requested = true;
    }

    pub(in crate::headless) fn is_cancelled(&self) -> bool {
        if let Some(reason) = &self.completion {
            return *reason == mimir_types::StopReason::Cancelled;
        }
        // A signal may arrive after a deadline or provider failure: keep that cause.
        if self.error().is_some()
            || self.execution().is_some_and(|execution| {
                matches!(
                    execution.terminal_cause,
                    mimir_types::ExecutionTerminalCause::Deadline
                        | mimir_types::ExecutionTerminalCause::ProviderFailure
                        | mimir_types::ExecutionTerminalCause::Error
                )
            })
            || self.output().is_some_and(|output| {
                matches!(
                    output.stop_reason,
                    mimir_types::StopReason::Deadline | mimir_types::StopReason::Error
                )
            })
        {
            return false;
        }
        self.cancel_requested
            || self
                .output()
                .is_some_and(|output| output.stop_reason == mimir_types::StopReason::Cancelled)
            || self.execution().is_some_and(|execution| {
                matches!(
                    execution.terminal_cause,
                    mimir_types::ExecutionTerminalCause::UserCancelled
                        | mimir_types::ExecutionTerminalCause::ParentCancelled
                )
            })
    }

    pub(in crate::headless) fn is_complete(&self) -> bool {
        self.completion.is_some() || self.run.is_complete()
    }

    pub(in crate::headless) fn tools(&self) -> &[EventToolSummary] {
        self.run.tools()
    }

    pub(in crate::headless) fn stats_summary(&self, final_text: &str) -> EventRunStatsSummary {
        let mut summary = self.run.stats().finish(final_text);
        if self.run.primary_result_is_pinned() {
            summary.final_output_length = final_text.len();
        }
        summary
    }
}
