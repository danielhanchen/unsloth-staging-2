// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod native;
use std::sync::Arc;

use mimir_agent::RunInput;
use mimir_memory::{PromptCommandStatus, SessionAppendItem, SessionAppendParent};
use mimir_plugin::session_control::{Completion, SessionError};
use tokio_util::sync::CancellationToken;

use super::{PromptError, PromptOutcome, SessionController, SessionUpdate};
use crate::session::{QueuedFollowUp, QueuedFollowUpPersistence};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InputDelivery {
    Start,
    FollowUp,
    Realtime,
}

pub(crate) struct InputReceipt {
    pub(crate) id: String,
    pub(crate) completion: super::commands::RequestCompletion,
}

impl SessionController {
    pub(crate) fn acquire_prompt(self: &Arc<Self>) -> Result<PromptLease, String> {
        self.acquire_request(format!("prompt-{}", mimir_memory::new_session_id()))
    }

    fn acquire_request(self: &Arc<Self>, id: String) -> Result<PromptLease, String> {
        let mut lifecycle = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned");
        if self.follow_ups.has_pending() {
            return Err("a follow-up is already queued for this session".into());
        }
        lifecycle.begin_prompt(id.clone())?;
        Ok(self.prompt_lease(id))
    }

    // The caller holds lifecycle admission until the cancellation token is installed.
    pub(super) fn prompt_lease(self: &Arc<Self>, id: String) -> PromptLease {
        self.updates.begin_request(&id);
        self.tool_runtime.state().begin_request_shells(&id);
        let token = CancellationToken::new();
        *self
            .prompt_cancel
            .lock()
            .expect("prompt cancellation mutex poisoned") = token.clone();
        PromptLease {
            actor: self.clone(),
            id,
            token,
            settled: false,
        }
    }

    /// Returns once the request is durable and admitted, before the model runs.
    pub(crate) async fn submit(
        self: &Arc<Self>,
        input: RunInput,
        delivery: InputDelivery,
    ) -> Result<InputReceipt, SessionError> {
        self.submit_identified(
            input,
            delivery,
            format!("prompt-{}", mimir_memory::new_session_id()),
        )
        .await
    }

    pub(crate) async fn submit_identified(
        self: &Arc<Self>,
        input: RunInput,
        delivery: InputDelivery,
        id: String,
    ) -> Result<InputReceipt, SessionError> {
        self.prepare_submission(input, delivery, id)?
            .persist()
            .await
    }

    /// Guidance for one exact live root, never a fallback prompt.
    pub(super) async fn submit_goal_edit_guidance(
        self: &Arc<Self>,
        root: &str,
        record: &mimir_types::GoalRecord,
    ) -> Result<(), SessionError> {
        let submission = {
            let locked = self.host.lock().await;
            let Some(host) = locked.as_ref() else {
                return Ok(());
            };
            let lifecycle = self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            let current = host.session().goal_record();
            if lifecycle.retiring
                || lifecycle.user_cancellation.is_pending()
                || lifecycle.active_request.as_deref() != Some(root)
                || host.session().active_stream_goal_id() != Some(&record.id)
                || !current.as_ref().is_some_and(|goal| {
                    goal.id == record.id
                        && goal.revision == record.revision
                        && goal.phase == mimir_types::GoalPhase::Active
                })
                || self
                    .prompt_cancel
                    .lock()
                    .expect("prompt cancellation mutex poisoned")
                    .is_cancelled()
            {
                return Ok(());
            }
            let goal = host
                .session()
                .goal_context()
                .expect("active goal has context");
            let id = format!("prompt-{}", mimir_memory::new_session_id());
            let input = RunInput::new(format!(
                "The user explicitly edited this Goal. Continue only with the new objective: {}",
                record.objective
            ))
            .with_prompt_command_id(&id)
            .realtime_follow_up()
            .with_task_intent(mimir_types::TaskIntent::Goal { goal });
            let completion = self.observe_request_completion(&id);
            // Registration shares lifecycle admission with root settlement; its queue owner is withdrawn at exit.
            self.follow_ups.push(
                QueuedFollowUp::new(id.clone(), input.clone()).with_root_owner(root.to_string()),
            );
            InputSubmission {
                actor: self.clone(),
                id,
                input,
                delivery: InputDelivery::Realtime,
                completion,
                pending: true,
                lease: None,
            }
        };
        submission.persist().await.map(|_| ())
    }

    /// Registers input before yielding to persistence, so interruption cannot miss accepted input.
    pub(crate) fn prepare_submission(
        self: &Arc<Self>,
        input: RunInput,
        delivery: InputDelivery,
        id: String,
    ) -> Result<InputSubmission, SessionError> {
        let completion = self.observe_request_completion(&id);
        let mut input = input.with_prompt_command_id(&id);
        if delivery == InputDelivery::Realtime {
            input = input.realtime_follow_up();
            let presentation = self.presentation();
            if let Some(goal) = presentation.goal.as_ref().filter(|goal| {
                goal.controller
                    .snapshot()
                    .is_some_and(|record| record.phase == mimir_types::GoalPhase::Active)
            }) {
                input =
                    input.with_task_intent(mimir_types::TaskIntent::Goal { goal: goal.clone() });
            }
        }
        let lease = {
            let mut lifecycle = self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            lifecycle
                .ensure_active()
                .map_err(|_| SessionError::Closed)?;
            // Inputs accepted after interruption belong to a successor, never to the root draining cancellation.
            if lifecycle.user_cancellation.is_pending() && delivery == InputDelivery::Realtime {
                input = input
                    .with_prompt_intent(mimir_types::PromptIntent::Fresh)
                    .with_task_intent(mimir_types::TaskIntent::Task);
            }
            if lifecycle.active_request.is_some()
                || lifecycle.user_cancellation.is_pending()
                || self.follow_ups.has_pending()
            {
                if matches!(delivery, InputDelivery::Start) {
                    return Err(SessionError::Busy(
                        "a prompt is already active for this session; queue a follow-up or steer it"
                            .into(),
                    ));
                }
                self.follow_ups
                    .push(QueuedFollowUp::new(id.clone(), input.clone()));
                None
            } else {
                lifecycle
                    .begin_prompt(id.clone())
                    .map_err(SessionError::Busy)?;
                Some(self.prompt_lease(id.clone()))
            }
        };
        Ok(InputSubmission {
            actor: self.clone(),
            id,
            input,
            delivery,
            completion,
            pending: lease.is_none(),
            lease,
        })
    }

    /// Keyed admissions are serialized; a `key` already saved returns that request's ID.
    pub(crate) async fn submit_keyed(
        self: &Arc<Self>,
        key: Option<String>,
        delivery: InputDelivery,
        input: impl FnOnce() -> Result<RunInput, SessionError>,
    ) -> Result<String, SessionError> {
        let Some(key) = key else {
            return self
                .submit(input()?, delivery)
                .await
                .map(|receipt| receipt.id);
        };
        let _keyed = self.keyed_admission.lock().await;
        if let Some(id) = self
            .memory
            .submitted_request(&self.session_id, &key)
            .await
            .map_err(|error| SessionError::Failed(format!("failed to read requests: {error}")))?
        {
            return Ok(id);
        }
        self.submit(input()?.with_submission_key(key), delivery)
            .await
            .map(|receipt| receipt.id)
    }

    /// Honours a cancel that arrived while the follow-up was being persisted.
    async fn queue_persisted_follow_up(self: &Arc<Self>, id: &str) -> Result<(), SessionError> {
        match self.follow_ups.mark_persisted(id) {
            Some(QueuedFollowUpPersistence::CancelAfterPersist) => {
                let result = self
                    .flush_cancelled_requests()
                    .await
                    .map_err(SessionError::Failed);
                self.start_next();
                result
            }
            Some(QueuedFollowUpPersistence::Queued) => {
                self.start_next();
                Ok(())
            }
            None => Err(SessionError::Failed(
                "accepted follow-up lost its queue ownership".into(),
            )),
        }
    }

    pub(super) async fn settle_steering(&self, id: &str) -> Result<(), String> {
        let Some(input) = self.follow_ups.mark_applied(id) else {
            return Ok(());
        };
        self.settle_request(
            input.input(),
            &Ok(PromptOutcome::new(mimir_types::StopReason::EndTurn)),
        )
        .await?;
        self.follow_ups.finish_delivery(id);
        self.publish_completion(
            id,
            &Ok(PromptOutcome::new(mimir_types::StopReason::EndTurn)),
            None,
        );
        Ok(())
    }

    pub(super) async fn settle_claimed_steering(
        &self,
        outcome: &Result<PromptOutcome, PromptError>,
    ) -> Result<(), String> {
        for input in self.follow_ups.delivering() {
            let user_interrupted = self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned")
                .user_cancellation
                .is_pending();
            // The durable Started receipt is authoritative too: never replay guidance already inserted.
            let return_unapplied = if user_interrupted && !input.applied() && !input.is_root_owned()
            {
                if let Some(replay) = input.replay_on_interrupt() {
                    replay
                } else {
                    let replay = !self
                        .projection()
                        .await?
                        .prompt_commands
                        .iter()
                        .any(|command| {
                            command.command_id == input.command_id()
                                && matches!(
                                    command.status,
                                    PromptCommandStatus::Started | PromptCommandStatus::Completed
                                )
                        });
                    // Classify before a fallible terminal append can replace Started in the journal's reduced projection.
                    self.follow_ups
                        .classify_interrupted_claim(input.command_id(), replay);
                    replay
                }
            } else {
                false
            };
            let failed = if input.applied() {
                Ok(PromptOutcome::new(mimir_types::StopReason::EndTurn))
            } else {
                match outcome {
                    Ok(output) if output.stop_reason == mimir_types::StopReason::Cancelled => {
                        Ok(PromptOutcome::new(mimir_types::StopReason::Cancelled))
                    }
                    Err(error) => Err(error.clone()),
                    Ok(_) => Err(PromptError::Failed(
                        "run ended before guidance application".into(),
                    )),
                }
            };
            self.settle_request(input.input(), &failed).await?;
            if let Some(finished) = self.follow_ups.finish_delivery(input.command_id())
                && return_unapplied
            {
                self.follow_ups
                    .return_interrupted_claim(finished.into_input());
            }
            self.publish_completion(input.command_id(), &failed, None);
        }
        Ok(())
    }

    /// Every lease release calls this again; with nothing queued it admits a delivery run for wake notices.
    pub(super) fn start_next(self: &Arc<Self>) {
        let next = {
            let mut lifecycle = self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            if lifecycle.retiring
                || lifecycle.active_request.is_some()
                || lifecycle.user_cancellation.is_pending()
                || lifecycle.failed_terminal_settlement.is_some()
            {
                return;
            }
            if let Some(follow_up) = self.follow_ups.pop_ready() {
                let id = follow_up.command_id().to_string();
                lifecycle
                    .begin_prompt(id.clone())
                    .expect("idle active session accepts a queued request");
                (self.prompt_lease(id), follow_up.into_input())
            } else if self.notices.waking() > 0 && !lifecycle.configuring {
                let id = format!("prompt-{}", mimir_memory::new_session_id());
                lifecycle
                    .begin_prompt(id.clone())
                    .expect("idle active session accepts a wake run");
                let input = RunInput::boundary_follow_up(Vec::new(), self.notices.take());
                (self.prompt_lease(id), input)
            } else {
                return;
            }
        };
        next.0.spawn(next.1, None, None);
    }

    pub(crate) fn has_queued_inputs(&self) -> bool {
        self.follow_ups.has_pending()
    }

    /// The caller must await `flush_cancelled_requests` after returning the input to the composer.
    pub(crate) fn withdraw_latest_follow_up(self: &Arc<Self>) -> Option<RunInput> {
        let input = {
            let _lifecycle = self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            self.follow_ups.withdraw_latest_follow_up()
        };
        if input.is_some() {
            self.start_next();
        }
        input
    }

    pub(crate) fn cancel_queued_inputs(&self) -> Vec<String> {
        let _lifecycle = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned");
        let queued = self.follow_ups.drain();
        let ids = queued
            .iter()
            .map(|input| input.command_id().to_string())
            .collect();
        for input in queued {
            self.follow_ups.retain_late_cancelled(input);
        }
        ids
    }

    pub(crate) async fn cancel_request(&self, id: &str) -> Result<bool, String> {
        let cancelled = {
            // Keep admission locked while stopping children so a successor cannot inherit this cancellation.
            let subagents = self
                .subagents
                .lock()
                .expect("Session subagent mutex poisoned");
            let lifecycle = self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            lifecycle.ensure_active()?;
            if lifecycle.active_request.as_deref() == Some(id) {
                let token = self
                    .prompt_cancel
                    .lock()
                    .expect("prompt cancellation mutex poisoned");
                if token.is_cancelled() {
                    false
                } else {
                    subagents.stop_all();
                    token.cancel();
                    true
                }
            } else {
                self.follow_ups.cancel_request(id)
            }
        };
        // Also retries an interrupted flush; unpersisted requests stay until acceptance appends the queued record.
        self.flush_cancelled_requests().await?;
        Ok(cancelled)
    }

    pub(super) fn cancel_requests(&self) {
        let _lifecycle = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned");
        self.prompt_cancel
            .lock()
            .expect("prompt cancellation mutex poisoned")
            .cancel();
        for follow_up in self.follow_ups.drain() {
            self.follow_ups.retain_late_cancelled(follow_up);
        }
    }

    pub(crate) async fn flush_cancelled_requests(&self) -> Result<(), String> {
        let _serialized = self.cancelled_flush.lock().await;
        let queued = self.follow_ups.cancelled_ready();
        if queued.is_empty() {
            return Ok(());
        }
        let entries = queued
            .iter()
            .map(|follow_up| {
                SessionAppendItem::PromptCommand(
                    follow_up
                        .input()
                        .prompt_command(follow_up.command_id(), PromptCommandStatus::Cancelled),
                )
            })
            .collect::<Vec<_>>();
        if let Err(error) = self
            .memory
            .append_entries(&self.session_id, SessionAppendParent::Active, &entries)
            .await
        {
            return Err(format!("failed to persist cancelled requests: {error}"));
        }
        for follow_up in queued {
            self.follow_ups.remove(follow_up.command_id());
            self.publish_completion(
                follow_up.command_id(),
                &Ok(PromptOutcome::new(mimir_types::StopReason::Cancelled)),
                None,
            );
        }
        self.publish_update(SessionUpdate::State);
        Ok(())
    }

    /// Recovers only the terminal journal classification, never provider execution.
    pub(super) async fn retry_failed_terminal_settlement(&self) -> Result<(), String> {
        let failed = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .failed_terminal_settlement
            .clone();
        let Some((input, error)) = failed else {
            return Ok(());
        };
        let _commit = self.observation_broker.projection_commit().await;
        let target = self
            .settle_request(&input, &Err(PromptError::Failed(error)))
            .await?;
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .failed_terminal_settlement = None;
        self.updates.checkpoint(target);
        Ok(())
    }

    pub(super) async fn persist_request(
        &self,
        input: &RunInput,
        status: PromptCommandStatus,
    ) -> Result<mimir_memory::SessionLeafTarget, String> {
        let id = input
            .prompt_command_id()
            .expect("accepted input carries its request id");
        self.memory
            .append_entries(
                &self.session_id,
                SessionAppendParent::Active,
                &[SessionAppendItem::PromptCommand(
                    input.prompt_command(id, status),
                )],
            )
            .await
            .map(|outcome| {
                mimir_memory::SessionLeafTarget::from_entry_id(outcome.entry_ids.last().cloned())
            })
            .map_err(|error| format!("failed to persist session request: {error}"))
    }

    async fn settle_request(
        &self,
        input: &RunInput,
        outcome: &Result<PromptOutcome, PromptError>,
    ) -> Result<mimir_memory::SessionLeafTarget, String> {
        let id = input
            .prompt_command_id()
            .expect("accepted input carries its request id");
        let projection = self.projection().await?;
        let status = match outcome {
            Ok(output) if output.stop_reason == mimir_types::StopReason::Cancelled => {
                PromptCommandStatus::Cancelled
            }
            Ok(_) => PromptCommandStatus::Completed,
            Err(_) => PromptCommandStatus::Errored,
        };
        if let Some(previous) = projection
            .prompt_commands
            .iter()
            .rev()
            .find(|command| command.command_id == id)
            && previous.submission_key.as_deref() == input.submission_key()
            && (previous.status == status
                || (status == PromptCommandStatus::Completed
                    && matches!(
                        previous.status,
                        PromptCommandStatus::Errored | PromptCommandStatus::Cancelled
                    )))
        {
            return Ok(projection.active_leaf.clone());
        }
        self.persist_request(input, status).await
    }

    fn publish_completion(
        &self,
        id: &str,
        outcome: &Result<PromptOutcome, PromptError>,
        sequence: Option<u64>,
    ) {
        let (reason, error) = match outcome {
            Ok(output) => (
                crate::runtime::host::observation::guest_stop_reason(&output.stop_reason),
                None,
            ),
            Err(error) => {
                let reason = match (error, error.failure_diagnostic()) {
                    (PromptError::ImageUnsupported, _) => "image_unsupported",
                    (_, mimir_types::FailureDiagnostic::ContextOverflow) => "context_overflow",
                    (_, mimir_types::FailureDiagnostic::QuotaExceeded) => "quota_exceeded",
                    _ => "error",
                };
                (reason, Some(error.to_string()))
            }
        };
        // Root completion holds lifecycle admission, so send directly rather than reacquire that lock.
        let _ = self.updates.send((None, SessionUpdate::State));
        self.updates.completed(Completion {
            request_id: id.to_string(),
            stop_reason: reason.to_string(),
            error,
        });
        self.complete_request_observer(id, outcome, sequence);
    }
}

pub(crate) struct PromptLease {
    actor: Arc<SessionController>,
    id: String,
    token: CancellationToken,
    settled: bool,
}

/// Holds admission until the frontend presents the result; dropping it admits queued work.
pub(crate) struct PromptCompletion {
    lease: PromptLease,
    pub(crate) outcome: Result<PromptOutcome, PromptError>,
    terminal_update: Option<SessionUpdate>,
    checkpoint: Option<mimir_memory::SessionLeafTarget>,
    projection_commit: Option<tokio::sync::OwnedMutexGuard<()>>,
}

impl PromptCompletion {
    pub(crate) async fn record_run_finished(
        &self,
        payload: &serde_json::Value,
    ) -> std::io::Result<()> {
        let mut host = self.lease.actor.host.lock().await;
        host.as_mut()
            .ok_or_else(|| std::io::Error::other("session is closed"))?
            .record_run_finished(payload)
            .await
    }
}

impl Drop for PromptCompletion {
    fn drop(&mut self) {
        let mut lifecycle = self
            .lease
            .actor
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned");
        self.lease
            .actor
            .stream_control
            .lock()
            .expect("session stream control mutex poisoned")
            .take();
        lifecycle.finish_prompt();
        let terminal = self
            .terminal_update
            .take()
            .unwrap_or_else(|| SessionUpdate::Finished(self.outcome.clone()));
        let sequence = self.lease.actor.updates.settle(
            (Some(self.lease.id.clone()), terminal),
            self.checkpoint.take(),
        );
        self.lease
            .actor
            .publish_completion(&self.lease.id, &self.outcome, Some(sequence));
        drop(self.projection_commit.take());
        self.lease.settled = true;
    }
}

impl PromptLease {
    pub(crate) fn cancellation_token(&self) -> CancellationToken {
        self.token.clone()
    }

    pub(crate) fn id(&self) -> &str {
        &self.id
    }

    pub(crate) async fn run(self, input: RunInput) -> Result<PromptCompletion, PromptError> {
        // A disconnected waiting frontend cancels its run; the driver drains cancellation before releasing admission.
        let _cancel = self.token.clone().drop_guard();
        self.spawn(input, None, None)
            .await
            .map_err(|_| PromptError::Failed("session request driver stopped".into()))
    }

    async fn drain_outcome(
        &self,
        outcome: Result<PromptOutcome, PromptError>,
    ) -> Result<PromptOutcome, PromptError> {
        // Lock order is subagents, then lifecycle; sealing the token stops later cancels enlarging the drain set.
        let cancelled = {
            let subagents = self
                .actor
                .subagents
                .lock()
                .expect("Session subagent mutex poisoned");
            let _lifecycle = self
                .actor
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            let cancelled = self.token.is_cancelled();
            // Frontends may cancel this token directly without `controller.cancel`.
            if cancelled {
                subagents.stop_all();
            }
            self.actor.follow_ups.cancel_root_guidance(&self.id);
            self.token.cancel();
            cancelled
        };
        // Also runs after errors and cancellation. Withdraw before waiting, so goal children enter the drain.
        let settlement = self.actor.settle_goal_children().await;
        // Persisted, unclaimed guidance has no late-persistence callback left, so settle its receipts here.
        let cancellations = self.actor.flush_cancelled_requests().await;

        let mut outcome = match self.actor.subagents().wait_for_stopped().await {
            Ok(()) => outcome,
            Err(error) => Err(PromptError::Failed(error)),
        };
        for result in [settlement, cancellations] {
            outcome = match result {
                Ok(()) => outcome,
                Err(error) => Err(PromptError::Failed(match outcome {
                    Ok(_) => error,
                    Err(prior) => format!("{prior}; {error}"),
                })),
            };
        }
        let outcome = match outcome {
            Ok(_) if cancelled => Ok(PromptOutcome::new(mimir_types::StopReason::Cancelled)),
            other => other,
        };
        // Cancellation owns this request's retained processes, even if stopped awaiting children after its run ended.
        let cancelled = cancelled
            || matches!(
                &outcome,
                Ok(output) if output.stop_reason == mimir_types::StopReason::Cancelled
            );
        self.actor
            .tool_runtime
            .state()
            .settle_request_shells(&self.id, cancelled)
            .await;
        outcome
    }

    pub(crate) fn spawn(
        self,
        input: RunInput,
        configuration: Option<crate::runtime::config::SessionConfigChange>,
        prepared_goal: Option<crate::goal::PreparedGoal>,
    ) -> tokio::sync::oneshot::Receiver<PromptCompletion> {
        let (completed, receiver) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            let input = input.with_prompt_command_id(&self.id);
            let outcome = async {
                if let Some(configuration) = configuration {
                    self.actor
                        .configure(configuration)
                        .await
                        .map_err(PromptError::Configuration)?;
                }
                self.actor
                    .run_prompt(input.clone(), &self.token, &self.id, prepared_goal)
                    .await
            }
            .await;
            let outcome = self.drain_outcome(outcome).await;
            let outcome = match self.actor.finish_local_protection(Some(&self.id)).await {
                Ok(()) => outcome,
                Err(error) => Err(PromptError::Failed(match outcome {
                    Ok(_) => error,
                    Err(prior) => format!("{prior}; {error}"),
                })),
            };
            let outcome = match self.actor.settle_claimed_steering(&outcome).await {
                Ok(()) => outcome,
                Err(error) => Err(PromptError::Failed(error)),
            };

            // Drain before taking the fence: observers may invoke tools and must not wait on our guard.
            self.actor.observation_broker.drain().await;
            let projection_commit = self.actor.observation_broker.projection_commit().await;
            let (outcome, checkpoint) = match self.actor.settle_request(&input, &outcome).await {
                Ok(target) => (outcome, Some(target)),
                Err(error) => {
                    // Recovery retries only the classification, never execution; restart stays busy.
                    self.actor
                        .lifecycle
                        .lock()
                        .expect("session lifecycle mutex poisoned")
                        .failed_terminal_settlement = Some((input.clone(), error.clone()));
                    (Err(PromptError::Failed(error)), None)
                }
            };
            // Frontends must see the plan transition before completion releases admission.
            self.actor.publish_implementing_plan_lifecycle(&input).await;

            let _ = completed.send(PromptCompletion {
                lease: self,
                outcome,
                checkpoint,
                projection_commit: Some(projection_commit),
                terminal_update: None,
            });
        });
        receiver
    }
}

impl Drop for PromptLease {
    fn drop(&mut self) {
        self.token.cancel();
        if !self.settled {
            let retained = self.actor.runtime.studio().and_then(|studio| {
                let operation = studio.protection(&self.actor.session_id)?;
                if operation.request_id != self.id {
                    return None;
                }
                studio.close_inference_admission(&self.actor.session_id);
                Some(operation)
            });
            let current = self.actor.configuration();
            let mut lifecycle = self
                .actor
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            if let Some(operation) = retained {
                lifecycle.protection_cleanup_pending = true;
                lifecycle.execution_preparation = Some(
                    mimir_plugin::session_control::ExecutionPreparation {
                        request_id: operation.request_id,
                        configuration: lifecycle.execution_preparation.as_ref().map_or_else(
                            || {
                                super::plugin::configuration(
                                    lifecycle.running_configuration.as_ref().unwrap_or(&current),
                                )
                            },
                            |preparation| preparation.configuration.clone(),
                        ),
                        phase:
                            mimir_plugin::session_control::ExecutionPreparationPhase::CleanupPending,
                        error_code: Some("local_model_cleanup_pending".into()),
                        message: Some(
                            "The request ended before the local model was released. Try again to release it."
                                .into(),
                        ),
                        retryable: true,
                    },
                );
            }
            self.actor
                .stream_control
                .lock()
                .expect("session stream control mutex poisoned")
                .take();
            self.actor.follow_ups.cancel_root_guidance(&self.id);
            lifecycle.finish_prompt();
            self.actor.updates.end_request();
        }
        self.actor.idle.notify_waiters();
        self.actor.retry_local_cleanup(&self.id);
        self.actor.start_next();
    }
}

#[must_use = "retain and persist an accepted submission"]
pub(crate) struct InputSubmission {
    actor: Arc<SessionController>,
    id: String,
    input: RunInput,
    delivery: InputDelivery,
    completion: super::commands::RequestCompletion,
    lease: Option<PromptLease>,
    pending: bool,
}

impl InputSubmission {
    pub(crate) async fn persist(mut self) -> Result<InputReceipt, SessionError> {
        self.actor
            .persist_request(&self.input, PromptCommandStatus::Queued)
            .await
            .map_err(SessionError::Failed)?;
        if self.delivery == InputDelivery::Realtime {
            self.actor.publish_update(SessionUpdate::FollowUpAccepted {
                input: Arc::new(self.input.clone()),
            });
        } else if self.lease.is_none() {
            self.actor.publish_update(SessionUpdate::State);
        }
        if let Some(lease) = self.lease.take() {
            lease.spawn(self.input.clone(), None, None);
        } else {
            self.pending = false;
            self.actor.queue_persisted_follow_up(&self.id).await?;
        }
        self.pending = false;
        Ok(InputReceipt {
            id: self.id.clone(),
            completion: self.completion.clone(),
        })
    }
}

impl Drop for InputSubmission {
    fn drop(&mut self) {
        if self.pending {
            self.actor.follow_ups.remove(&self.id);
            self.actor.start_next();
        }
    }
}
