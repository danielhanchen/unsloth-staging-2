// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod admission;

use std::sync::Arc;

use super::SessionController;
use crate::commands::GoalCommand;
use mimir_agent::RunInput;

/// Admission stays closed until cancelled receipts and replay turns save.
#[must_use = "retain cancellation and await settle before releasing its owner"]
pub(crate) struct UserCancellation {
    controller: Arc<SessionController>,
    interruption: Option<InterruptedTurn>,
}

pub(super) struct InterruptedTurn {
    request_id: String,
    goal_id: Option<mimir_types::GoalId>,
    steers: Vec<RunInput>,
    queued_inputs: Vec<RunInput>,
    replay: std::collections::VecDeque<RunInput>,
    completion: Option<super::commands::RequestCompletion>,
}

#[derive(Default)]
pub(super) enum UserCancellationState {
    #[default]
    Idle,
    Settling,
    /// Storage failed before a claimed input was classified; keep until retry or shutdown.
    Recovery(InterruptedTurn),
}

impl UserCancellationState {
    pub(super) fn is_pending(&self) -> bool {
        !matches!(self, Self::Idle)
    }

    pub(super) fn is_settling(&self) -> bool {
        matches!(self, Self::Settling)
    }
}

impl InterruptedTurn {
    async fn settle_root(&mut self, controller: &SessionController) -> Vec<String> {
        let pause = async {
            let locked = controller.host.lock().await;
            let Some(host) = locked.as_ref() else {
                return Ok(());
            };
            if self.goal_id.as_ref().is_some_and(|id| {
                host.session()
                    .goal_record()
                    .is_some_and(|record| &record.id == id)
            }) {
                host.session()
                    .pause_goal_for_manual_cancel()
                    .await
                    .map_err(|error| error.to_string())?;
            }
            controller.publish_presentation(host);
            Ok::<_, String>(())
        }
        .await;
        // Persistence errors cannot skip child withdrawal or root settlement.
        let (persistence, children) = tokio::join!(
            controller.flush_cancelled_requests(),
            controller.settle_goal_children(),
        );
        loop {
            let idle = controller.idle.notified();
            tokio::pin!(idle);
            idle.as_mut().enable();
            if controller
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned")
                .active_request
                .as_deref()
                != Some(self.request_id.as_str())
            {
                break;
            }
            idle.await;
        }
        // Retry only persistence here, never execution.
        let terminal = controller.retry_failed_terminal_settlement().await;
        let claims = controller
            .settle_claimed_steering(&Ok(super::PromptOutcome::new(
                mimir_types::StopReason::Cancelled,
            )))
            .await;
        let root_error = if let Some(mut completion) = self.completion.take()
            && completion.is_finished()
        {
            match completion.outcome().await {
                Ok(Ok(_)) => None,
                Ok(Err(error)) => Some(error.to_string()),
                Err(error) => Some(error),
            }
        } else {
            None
        };
        [
            pause.err(),
            persistence.err(),
            children.err(),
            terminal.err(),
            claims.err(),
            root_error,
        ]
        .into_iter()
        .flatten()
        .collect()
    }
}

#[derive(Clone, Debug)]
pub(crate) struct UserCancellationFailure {
    pub(crate) message: String,
    pub(crate) inputs: Vec<RunInput>,
}

impl UserCancellation {
    pub(crate) fn take_queued_inputs(&mut self) -> Vec<RunInput> {
        std::mem::take(
            &mut self
                .interruption
                .as_mut()
                .expect("owned interruption")
                .queued_inputs,
        )
    }

    pub(crate) async fn settle(mut self) -> Result<(), UserCancellationFailure> {
        let interruption = self.interruption.as_mut().expect("owned interruption");
        let errors = interruption.settle_root(&self.controller).await;
        interruption.replay.extend(
            self.controller
                .follow_ups
                .take_interrupted_claims()
                .into_iter()
                .chain(std::mem::take(&mut interruption.steers))
                .map(|input| {
                    input
                        .with_prompt_intent(mimir_types::PromptIntent::Fresh)
                        .with_task_intent(mimir_types::TaskIntent::Task)
                })
                .chain(std::mem::take(&mut interruption.queued_inputs)),
        );
        if !errors.is_empty() {
            // Only inputs already classified as unapplied may return to the composer.
            let inputs = std::mem::take(&mut interruption.replay).into();
            if self.controller.follow_ups.delivering().is_empty()
                && self
                    .controller
                    .lifecycle
                    .lock()
                    .expect("session lifecycle mutex poisoned")
                    .failed_terminal_settlement
                    .is_none()
            {
                self.interruption.take();
            }
            return Err(UserCancellationFailure {
                message: errors.join("; "),
                inputs,
            });
        }
        // Unsaved replay stays in the owner even if this wait is dropped.
        while let Some(input) = interruption.replay.front().cloned() {
            if let Err(error) = self
                .controller
                .submit(input, super::InputDelivery::FollowUp)
                .await
            {
                let inputs = std::mem::take(&mut interruption.replay).into();
                self.interruption.take();
                return Err(UserCancellationFailure {
                    message: error.to_string(),
                    inputs,
                });
            }
            interruption.replay.pop_front();
        }
        self.interruption.take();
        Ok(())
    }
}

impl Drop for UserCancellation {
    fn drop(&mut self) {
        {
            let mut lifecycle = self
                .controller
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            lifecycle.user_cancellation = self
                .interruption
                .take()
                .map_or(UserCancellationState::Idle, UserCancellationState::Recovery);
            lifecycle.goal_control_epoch += 1;
        }
        self.controller.idle.notify_waiters();
        self.controller.start_next();
    }
}

pub(crate) struct GoalCommandResult {
    pub(super) record: Option<mimir_types::GoalRecord>,
    pub(super) request_id: Option<String>,
}

#[derive(Debug)]
pub(crate) enum GoalCommandError {
    Busy(String),
    Closed,
    Invalid(&'static str),
    Refused(String),
    Failed(String),
}

impl std::fmt::Display for GoalCommandError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Busy(message) | Self::Refused(message) | Self::Failed(message) => {
                formatter.write_str(message)
            }
            Self::Closed => formatter.write_str("session is closed"),
            Self::Invalid(message) => formatter.write_str(message),
        }
    }
}

impl From<GoalCommandError> for String {
    fn from(error: GoalCommandError) -> Self {
        error.to_string()
    }
}

impl SessionController {
    /// Goal controls work while the owned request runs; start/resume uses the same admission and driver as a prompt.
    pub(crate) async fn execute_goal(
        self: &Arc<Self>,
        command: GoalCommand,
        input: Option<RunInput>,
        expected_controls: Option<&str>,
    ) -> Result<GoalCommandResult, GoalCommandError> {
        let mut locked = self.host.lock().await;
        let host = locked.as_mut().ok_or(GoalCommandError::Closed)?;
        let starts = matches!(
            command,
            GoalCommand::Start { .. } | GoalCommand::Resume { .. }
        );
        let (lease, action, captured_cancel, edit_root) = {
            let mut lifecycle = self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            let record = host.session().goal_record();
            let controls = self.goal_controls(
                record.as_ref(),
                &lifecycle,
                host.session().has_agent(),
                host.session().active_stream_goal_id(),
            );
            if let Some(expected) = expected_controls {
                self.validate_goal_controls(&command, expected, &controls, &lifecycle)?;
            }
            if starts && let Some(reason) = self.goal_prompt_refusal(&lifecycle) {
                return Err(GoalCommandError::Busy(reason.to_string()));
            }
            let owns_root = record
                .as_ref()
                .is_some_and(|goal| host.session().active_stream_goal_id() == Some(&goal.id));
            let edit_root = lifecycle.active_request.clone().filter(|_| {
                matches!(
                    command,
                    GoalCommand::Edit { .. } | GoalCommand::EditTerms { .. }
                ) && owns_root
            });
            let captured_cancel = (matches!(command, GoalCommand::Pause | GoalCommand::Clear)
                && owns_root
                && lifecycle.active_request.is_some())
            .then(|| {
                self.prompt_cancel
                    .lock()
                    .expect("prompt cancellation mutex poisoned")
                    .clone()
            });
            // A tool may change the goal between projection and lowering, so pass its revision.
            let expected_revision =
                expected_controls.and_then(|_| record.as_ref().map(|record| record.revision));
            let action = host
                .session_mut()
                .lower_goal(command, input, None, expected_revision)
                .map_err(GoalCommandError::Invalid)?;
            let lease = if starts {
                let id = format!("prompt-{}", mimir_memory::new_session_id());
                lifecycle
                    .begin_prompt(id.clone())
                    .map_err(GoalCommandError::Busy)?;
                Some(self.prompt_lease(id))
            } else {
                None
            };
            (lease, action, captured_cancel, edit_root)
        };
        self.publish_presentation(host);
        if let Some(cancel) = captured_cancel {
            let _lifecycle = self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            if let Some(goal_id) = host.session().active_stream_goal_id() {
                self.follow_ups.cancel_goal_guidance(goal_id);
            }
            cancel.cancel();
        }
        drop(locked);
        let mut request_id = None;
        let record = match action {
            crate::goal::GoalAction::Start(goal) | crate::goal::GoalAction::Resume(goal) => {
                let lease = lease.expect("goal startup retains admission");
                request_id = Some(lease.id().to_string());
                lease.spawn(
                    goal.input(),
                    Some(crate::runtime::config::SessionConfigChange {
                        mode: Some(mimir_agent::SessionMode::Build),
                        ..Default::default()
                    }),
                    Some(goal),
                );
                None
            }
            crate::goal::GoalAction::Show(record) => record,
            crate::goal::GoalAction::Changed(record) | crate::goal::GoalAction::Cleared(record) => {
                self.finish_goal_change(record, edit_root).await?
            }
        };
        Ok(GoalCommandResult { record, request_id })
    }

    async fn finish_goal_change(
        self: &Arc<Self>,
        record: mimir_types::GoalRecord,
        edit_root: Option<String>,
    ) -> Result<Option<mimir_types::GoalRecord>, GoalCommandError> {
        // A persistence failure must not skip the withdrawal.
        let (persistence, settlement, cancellation) = tokio::join!(
            self.persist_goal_changes(),
            self.settle_goal_children(),
            self.flush_cancelled_requests(),
        );
        settlement.map_err(GoalCommandError::Failed)?;
        persistence.map_err(GoalCommandError::Failed)?;
        cancellation.map_err(GoalCommandError::Failed)?;
        // The pre-persistence presentation update may have been read already.
        self.publish_update(super::SessionUpdate::State);
        if let Some(root) = edit_root {
            #[cfg(test)]
            self.wait_goal_edit_steering_barrier().await;
            self.submit_goal_edit_guidance(&root, &record)
                .await
                .map_err(|error| GoalCommandError::Failed(error.to_string()))?;
        }
        Ok(Some(record))
    }

    #[cfg(test)]
    async fn wait_goal_edit_steering_barrier(&self) {
        let barrier = self
            .goal_edit_steering_barrier
            .lock()
            .expect("goal edit test barrier mutex poisoned")
            .clone();
        if let Some((entered, release)) = barrier {
            entered.cancel();
            release.cancelled().await;
        }
    }

    pub(super) async fn settle_goal_children(&self) -> Result<(), String> {
        let mut locked = self.host.lock().await;
        let Some(host) = locked.as_mut() else {
            return Ok(());
        };
        let session = host.session_mut();
        let goal_id = session
            .take_finished_goal()
            .or_else(|| session.settle_terminal_goal())
            .or_else(|| {
                session
                    .goal_record()
                    .filter(|record| crate::goal::phase_stops_children(record.phase))
                    .map(|record| record.id)
            });
        let result = if let Some(goal_id) = goal_id {
            host.subagents().settle_goal(&goal_id).await.map(|_| ())
        } else {
            Ok(())
        };
        self.publish_presentation(host);
        result
    }

    /// The returned owner must be retained and settled before transition or shutdown.
    pub(crate) fn begin_user_cancel(self: &Arc<Self>) -> Option<UserCancellation> {
        let subagents = self
            .subagents
            .lock()
            .expect("Session subagent mutex poisoned");
        let mut lifecycle = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned");
        if lifecycle.retiring || lifecycle.user_cancellation.is_settling() {
            return None;
        }
        lifecycle.epoch = lifecycle.epoch.saturating_add(1);
        if let UserCancellationState::Recovery(interruption) =
            std::mem::take(&mut lifecycle.user_cancellation)
        {
            lifecycle.user_cancellation = UserCancellationState::Settling;
            lifecycle.goal_control_epoch += 1;
            return Some(UserCancellation {
                controller: self.clone(),
                interruption: Some(interruption),
            });
        }
        let request_id = lifecycle.active_request.clone()?;
        let completion = Some(self.observe_request_completion(&request_id));
        let goal_id = self.presentation().stream_goal.clone();
        lifecycle.user_cancellation = UserCancellationState::Settling;
        lifecycle.goal_control_epoch += 1;
        {
            let mut commands = self
                .command_lifetime
                .lock()
                .expect("command lifetime mutex poisoned");
            commands.cancel();
            *commands = tokio_util::sync::CancellationToken::new();
        }
        subagents.stop_all();
        let token = self
            .prompt_cancel
            .lock()
            .expect("prompt cancellation mutex poisoned");
        let inputs = self.follow_ups.interrupt_pending(&token);
        if let Some(stream) = self
            .stream_control
            .lock()
            .expect("session stream control mutex poisoned")
            .as_ref()
        {
            stream.cancel();
        }
        let (steers, queued_inputs) = inputs.into_iter().partition(|input| {
            input.prompt_intent() == mimir_types::PromptIntent::RealtimeFollowUp
        });
        Some(UserCancellation {
            controller: self.clone(),
            interruption: Some(InterruptedTurn {
                request_id,
                goal_id,
                steers,
                queued_inputs,
                replay: std::collections::VecDeque::new(),
                completion,
            }),
        })
    }

    pub(crate) fn request_is_cancelled(&self, request_id: Option<&str>) -> bool {
        let lifecycle = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned");
        request_id.is_some()
            && lifecycle.active_request.as_deref() == request_id
            && self
                .prompt_cancel
                .lock()
                .expect("prompt cancellation mutex poisoned")
                .is_cancelled()
    }
}
