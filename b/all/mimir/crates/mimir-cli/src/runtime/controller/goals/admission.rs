// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::fmt::Write as _;

use mimir_plugin::session_control as api;
use mimir_types::{GoalControlAction as Action, GoalRecord};
use sha2::{Digest, Sha256};

use super::super::{ControllerLifecycle, SessionController};
use super::GoalCommandError;
use crate::commands::GoalCommand;

impl SessionController {
    pub(in crate::runtime::controller) fn goal_controls(
        &self,
        record: Option<&GoalRecord>,
        lifecycle: &ControllerLifecycle,
        has_agent: bool,
        stream_goal: Option<&mimir_types::GoalId>,
    ) -> api::GoalControls {
        // The epoch prevents idle -> busy -> idle ABA; the UUID changes on reopen even when the saved goal has not.
        let queued = self.follow_ups.ids();
        let identity = serde_json::to_vec(&(
            self.goal_control_owner.to_string(),
            lifecycle.goal_control_epoch,
            record.map(|record| (&record.id, record.revision)),
            &lifecycle.active_request,
            lifecycle.retiring,
            lifecycle.configuring,
            lifecycle.user_cancellation.is_pending(),
            queued,
            has_agent,
            stream_goal,
            self.configuration().selected.provider,
            self.configuration().selected.model,
        ))
        .expect("goal admission identity serializes");
        let mut revision = String::with_capacity(64);
        for byte in Sha256::digest(identity) {
            write!(revision, "{byte:02x}").expect("writing a String is infallible");
        }
        let actions = [
            (Action::Start, api::GoalAction::Start),
            (Action::Edit, api::GoalAction::Edit),
            (Action::Pause, api::GoalAction::Pause),
            (Action::Resume, api::GoalAction::Resume),
            (Action::Clear, api::GoalAction::Clear),
        ]
        .into_iter()
        .map(|(native, action)| {
            let starts = matches!(native, Action::Start | Action::Resume);
            let reason = if lifecycle.retiring {
                Some("Session is closed")
            } else if starts {
                self.goal_prompt_refusal(lifecycle)
                    .or_else(|| native.refusal(record))
                    .or_else(|| (!has_agent).then_some("Connect a model before running a goal"))
            } else {
                native.refusal(record)
            };
            api::GoalAdmission {
                action,
                admitted: reason.is_none(),
                reason: reason.map(str::to_owned),
            }
        })
        .collect();
        api::GoalControls { revision, actions }
    }

    pub(super) fn validate_goal_controls(
        &self,
        command: &GoalCommand,
        expected: &str,
        controls: &api::GoalControls,
        lifecycle: &ControllerLifecycle,
    ) -> Result<(), GoalCommandError> {
        if expected != controls.revision {
            return Err(GoalCommandError::Invalid(
                "stale goal controls; refresh the native view",
            ));
        }
        let action = match command {
            GoalCommand::Start { .. } => api::GoalAction::Start,
            GoalCommand::Edit { .. } | GoalCommand::EditTerms { .. } => api::GoalAction::Edit,
            GoalCommand::Pause => api::GoalAction::Pause,
            GoalCommand::Resume { .. } => api::GoalAction::Resume,
            GoalCommand::Clear => api::GoalAction::Clear,
            GoalCommand::Show => {
                return Err(GoalCommandError::Invalid(
                    "inspection is not a goal control",
                ));
            }
        };
        let admitted = controls
            .actions
            .iter()
            .find(|entry| entry.action == action)
            .expect("every goal action is projected");
        if !admitted.admitted {
            let reason = admitted
                .reason
                .clone()
                .expect("refused action has a reason");
            return Err(
                if matches!(action, api::GoalAction::Start | api::GoalAction::Resume)
                    && self.goal_prompt_refusal(lifecycle).is_some()
                {
                    GoalCommandError::Busy(reason)
                } else {
                    GoalCommandError::Refused(reason)
                },
            );
        }
        Ok(())
    }

    pub(in crate::runtime::controller) fn goal_prompt_refusal(
        &self,
        lifecycle: &ControllerLifecycle,
    ) -> Option<&'static str> {
        if lifecycle.retiring {
            Some("Session is closed")
        } else if self.follow_ups.has_pending() {
            Some("A follow-up is already queued; wait for it to settle")
        } else if lifecycle.configuring {
            Some("Extensions are being applied; wait for application to finish")
        } else if lifecycle.active_request.is_some() || lifecycle.user_cancellation.is_pending() {
            Some("A request is active or stopping; wait for awaited cleanup")
        } else {
            None
        }
    }
}
