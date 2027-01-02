// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_agent::{
    FinishedTool,
    events::{SessionEvent, ToolEvent, TreeEvent, TreeNavigationOutcome},
};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

use super::{PromptCompletion, PromptError, PromptLease, PromptOutcome};
use crate::runtime::controller::SessionUpdate;
use crate::session::ActiveStreamKind;

impl PromptLease {
    async fn native_delivery_cut(
        &self,
    ) -> Result<
        (
            mimir_memory::SessionLeafTarget,
            tokio::sync::OwnedMutexGuard<()>,
        ),
        String,
    > {
        self.actor.observation_broker.drain().await;
        let guard = self.actor.observation_broker.projection_commit().await;
        let projection = self.actor.projection().await?;
        Ok((projection.active_leaf.clone(), guard))
    }

    pub(crate) fn spawn_compression(self, cancellation: CancellationToken) {
        tokio::spawn(async move {
            let input = mimir_agent::RunInput::new("/compress").with_prompt_command_id(&self.id);
            let result = async {
                self.actor
                    .persist_request(&input, mimir_memory::PromptCommandStatus::Started)
                    .await
                    .map_err(mimir_types::MimirError::Config)?;
                // The summary provider can block before the first checkpoint event.
                // Publish the persisted request to views already following this session.
                self.actor.publish_update(SessionUpdate::State);
                let compression = self.actor.compress_history(&self.token);
                tokio::pin!(compression);
                tokio::select! {
                    result = &mut compression => result,
                    () = cancellation.cancelled() => { self.token.cancel(); compression.await },
                }
            }
            .await;
            let outcome = match &result {
                Ok(_) => Ok(PromptOutcome::new(mimir_types::StopReason::EndTurn)),
                Err(mimir_types::MimirError::Cancelled) => {
                    Ok(PromptOutcome::new(mimir_types::StopReason::Cancelled))
                }
                Err(error) => Err(PromptError::Failed(error.to_string())),
            };
            let outcome = self.drain_outcome(outcome).await;
            let outcome = match self.actor.finish_local_protection(Some(&self.id)).await {
                Ok(()) => outcome,
                Err(error) => Err(PromptError::Failed(match outcome {
                    Ok(_) => error,
                    Err(prior) => format!("{prior}; {error}"),
                })),
            };
            // Compression's terminal status must be durable under the same publication fence as ordinary prompts.
            self.actor.observation_broker.drain().await;
            let projection_commit = self.actor.observation_broker.projection_commit().await;
            let (outcome, checkpoint) = match self.actor.settle_request(&input, &outcome).await {
                Ok(target) => (outcome, Some(target)),
                Err(error) => (
                    Err(PromptError::Failed(match outcome {
                        Ok(_) => error,
                        Err(prior) => format!("{prior}; {error}"),
                    })),
                    None,
                ),
            };
            // This replaces Finished(outcome), so it must carry cleanup and persistence failures too.
            let terminal_result = match &outcome {
                Ok(_) => result.map_err(|error| error.to_string()),
                Err(error) => Err(error.to_string()),
            };
            drop(PromptCompletion {
                lease: self,
                outcome,
                terminal_update: Some(SessionUpdate::CompressionFinished(terminal_result)),
                checkpoint,
                projection_commit: Some(projection_commit),
            });
        });
    }

    pub(crate) fn spawn_navigation(self, request: mimir_agent::TreeNavigationRequest) {
        tokio::spawn(async move {
            let result = self.actor.run_navigation(request, &self.token).await;
            let result = self.drain_outcome(result).await;
            let result = match self.actor.finish_local_protection(Some(&self.id)).await {
                Ok(()) => result,
                Err(error) => Err(PromptError::Failed(error)),
            };
            let (result, checkpoint, projection_commit) = match self.native_delivery_cut().await {
                Ok((target, guard)) => (result, Some(target), Some(guard)),
                Err(error) => (Err(PromptError::Failed(error)), None, None),
            };
            drop(PromptCompletion {
                lease: self,
                outcome: result,
                terminal_update: None,
                checkpoint,
                projection_commit,
            });
        });
    }

    pub(crate) fn spawn_shell(self, command: String) {
        tokio::spawn(async move {
            let result = self.actor.run_shell(&command, &self.token).await;
            let outcome = result
                .as_ref()
                .map(|_| {
                    PromptOutcome::new(if self.token.is_cancelled() {
                        mimir_types::StopReason::Cancelled
                    } else {
                        mimir_types::StopReason::EndTurn
                    })
                })
                .map_err(|error| PromptError::Failed(error.clone()));
            let (outcome, checkpoint, projection_commit) = match self.native_delivery_cut().await {
                Ok((target, guard)) => (outcome, Some(target), Some(guard)),
                Err(error) => (Err(PromptError::Failed(error)), None, None),
            };
            drop(PromptCompletion {
                lease: self,
                outcome,
                terminal_update: Some(SessionUpdate::ShellFinished(Arc::new(result))),
                checkpoint,
                projection_commit,
            });
        });
    }
}

impl super::SessionController {
    pub(crate) fn navigate_tree(
        self: &Arc<Self>,
        request: mimir_agent::TreeNavigationRequest,
    ) -> Result<(), String> {
        self.acquire_prompt()?.spawn_navigation(request);
        Ok(())
    }

    /// Public views hold state reads from before the journal can move until the move is published.
    async fn run_navigation(
        &self,
        request: mimir_agent::TreeNavigationRequest,
        token: &CancellationToken,
    ) -> Result<PromptOutcome, PromptError> {
        let before = self
            .memory
            .active_leaf_target(&self.session_id)
            .await
            .map_err(|error| format!("failed to read active branch: {error}"))?;
        let mut change = Some(self.updates.change_branch());
        let result = self.drive_navigation(request, token, &mut change).await;
        if let Some(change) = change {
            match self.memory.resume_session(&self.session_id).await {
                Ok(projection) if projection.active_leaf != before => {
                    if let Err(error) = self.restore_branch(&projection, change).await {
                        tracing::warn!(%error, "moved branch could not be restored");
                    }
                }
                Ok(_) => drop(change),
                Err(error) => {
                    tracing::warn!(%error, "branch after navigation is unreadable");
                    drop(change);
                }
            }
        }
        result
    }

    async fn drive_navigation(
        &self,
        request: mimir_agent::TreeNavigationRequest,
        token: &CancellationToken,
        change: &mut Option<crate::runtime::controller::delivery::BranchChange>,
    ) -> Result<PromptOutcome, PromptError> {
        let execution = if matches!(
            &request.summary,
            mimir_agent::TreeSummaryMode::Summarize { .. }
        ) {
            match self.prepare_summary_execution(token).await {
                Err(_) if token.is_cancelled() => None,
                prepared => prepared?,
            }
        } else {
            None
        };
        if token.is_cancelled() {
            return Ok(PromptOutcome::new(mimir_types::StopReason::Cancelled));
        }
        let mut locked = self.host.lock().await;
        let host = locked.as_mut().ok_or("session is closed".to_string())?;
        let mut stream = host
            .session_mut()
            .navigate_tree(request)
            .map_err(|error| error.to_string())?;
        if let Some(execution) = execution.as_ref() {
            self.commit_summary_execution(execution);
        }
        self.publish_presentation(host);
        drop(locked);
        drop(execution);
        let mut cancel_deadline = None;
        loop {
            let event = if let Some(deadline) = cancel_deadline {
                if let Ok(event) = tokio::time::timeout_at(deadline, stream.next()).await {
                    event
                } else {
                    if let Some(host) = self.host.lock().await.as_mut() {
                        host.session_mut().hard_cancel();
                        self.publish_presentation(host);
                    }
                    self.recover_after_hard_cancel().await?;
                    return Ok(PromptOutcome::new(mimir_types::StopReason::Cancelled));
                }
            } else {
                tokio::select! {
                    biased;
                    () = token.cancelled() => { stream.control().cancel(); cancel_deadline = Some(tokio::time::Instant::now() + super::super::CANCEL_DRAIN_TIMEOUT); continue; }
                    event = stream.next() => event,
                }
            };
            let mut locked = self.host.lock().await;
            let host = locked.as_mut().ok_or("session is closed".to_string())?;
            host.session_mut().clear_if_stream_finished(event.as_ref());
            let Some(event) = event else {
                self.publish_presentation(host);
                return Err(PromptError::Failed(
                    "navigation stream ended without completion".into(),
                ));
            };
            let restoration = if let SessionEvent::Tree(TreeEvent::NavigationFinished(
                TreeNavigationOutcome::Succeeded { projection, .. },
            )) = &event
            {
                drop(locked);
                let change = change.take().expect("navigation finishes once");
                self.restore_branch(projection, change).await
            } else {
                if host.session().active_stream_kind().is_none() {
                    self.publish_presentation(host);
                }
                Ok(())
            };
            self.publish_update(SessionUpdate::Event {
                event: Arc::new(event.clone()),
                kind: ActiveStreamKind::TreeNavigation,
                plan: None,
            });
            // Every frontend must see the committed navigation even if its saved model cannot be configured.
            restoration?;
            match event {
                SessionEvent::Tree(TreeEvent::NavigationFinished(outcome)) => {
                    return match outcome {
                        TreeNavigationOutcome::Succeeded { .. } => {
                            Ok(PromptOutcome::new(mimir_types::StopReason::EndTurn))
                        }
                        TreeNavigationOutcome::Cancelled => {
                            Ok(PromptOutcome::new(mimir_types::StopReason::Cancelled))
                        }
                        TreeNavigationOutcome::Failed(error) => Err(PromptError::Failed(error)),
                    };
                }
                SessionEvent::Run(mimir_agent::events::RunEvent::Error {
                    message,
                    diagnostic,
                }) => {
                    return Err(PromptError::RunFailed {
                        message,
                        diagnostic,
                    });
                }
                _ => {}
            }
        }
    }

    async fn run_shell(
        &self,
        command: &str,
        token: &CancellationToken,
    ) -> Result<FinishedTool, String> {
        if token.is_cancelled() {
            return Err("Shell cancelled".into());
        }
        let agent = self
            .host
            .lock()
            .await
            .as_ref()
            .and_then(|host| host.session().agent())
            .ok_or("no agent is connected")?;
        let (finished, completion) = tokio::sync::oneshot::channel();
        let finished = Arc::new(std::sync::Mutex::new(Some(finished)));
        let updates = self.updates.clone();
        let id = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .active_request
            .clone();
        let registration = agent.observation_broker().observe_matching(
            mimir_agent::ObservationOwner::native("direct-shell"),
            |_, event| match event {
                SessionEvent::Tool(ToolEvent::OutputDelta(delta)) => {
                    delta.tool_call_id.starts_with("user-")
                }
                SessionEvent::Tool(ToolEvent::Finished(tool)) => tool.id.starts_with("user-"),
                _ => false,
            },
            move |observation| {
                if let SessionEvent::Tool(ToolEvent::Finished(tool)) = observation.event {
                    if let Some(finished) = finished
                        .lock()
                        .expect("shell completion mutex poisoned")
                        .take()
                    {
                        let _ = finished.send(tool);
                    }
                } else {
                    let _ = updates.send((
                        id.clone(),
                        SessionUpdate::Event {
                            event: Arc::new(observation.event),
                            kind: ActiveStreamKind::AgentTurn,
                            plan: None,
                        },
                    ));
                }
                std::future::ready(Ok(()))
            },
        );
        let execution = agent.execute_tool_once(
            mimir_tools::tool_names::SHELL,
            serde_json::json!({"command": command}),
        );
        tokio::pin!(execution);
        let executed = tokio::select! {
            result = &mut execution => result,
            () = token.cancelled() => { agent.cancel(); execution.await },
        };
        let result = match executed {
            Ok(_) => completion
                .await
                .map_err(|_| "shell completion observation missing".to_string()),
            Err(error) => Err(error.to_string()),
        };
        registration.retire().await;
        let record = result?;
        let duration = u64::try_from(record.duration.as_millis()).unwrap_or(u64::MAX);
        let terminal_status = record
            .details
            .get(mimir_types::TOOL_RESULT_MODEL_GUIDANCE_KEY)
            .and_then(serde_json::Value::as_str);
        let context = shell_context_message(
            command,
            &record.model_result,
            record.is_error,
            token.is_cancelled() || shell_record_was_cancelled(&record),
            terminal_status,
        );
        let mut details = record.details.clone();
        crate::state::DirectShellMessageDetails::new(
            command,
            record.is_error,
            Some(duration),
            record.model_result.clone(),
            Some(&record.invocation_id),
        )
        .write_to_details(&mut details);
        let message = mimir_types::Message::user_with_details(context, details);
        if let Err(error) = agent.append_message(message.clone()).await {
            agent.release_unpersisted_artifacts(&[message]).await;
            return Err(format!("Error adding Shell context: {error}"));
        }
        Ok(record)
    }
}

fn shell_record_was_cancelled(record: &FinishedTool) -> bool {
    record
        .result
        .to_ascii_lowercase()
        .contains("command cancelled")
}
fn shell_context_message(
    command: &str,
    output: &str,
    is_error: bool,
    cancelled: bool,
    terminal_status: Option<&str>,
) -> String {
    let status = if cancelled {
        "cancelled"
    } else if is_error {
        "failed"
    } else {
        "succeeded"
    };
    let output = output.trim_end();
    let terminal_status = terminal_status
        .filter(|status| !status.trim().is_empty())
        .map(|status| format!("\n\n<terminal_status>\n{status}\n</terminal_status>"))
        .unwrap_or_default();
    format!(
        "<user_shell_command status=\"{status}\">\ncommand: {command}\n\n{output}{terminal_status}\n</user_shell_command>"
    )
}
