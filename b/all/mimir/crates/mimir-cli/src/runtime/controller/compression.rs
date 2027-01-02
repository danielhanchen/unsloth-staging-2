// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{SessionController, SessionUpdate};
use mimir_agent::{
    Agent, HistoryCompressionOutcome, ObservationOwner, ObservationRegistration,
    events::{ContextEvent, SessionEvent},
};
use mimir_types::MimirError;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

impl SessionController {
    pub(super) async fn compress_history(
        &self,
        token: &CancellationToken,
    ) -> mimir_types::Result<HistoryCompressionOutcome> {
        let execution = match self.prepare_summary_execution(token).await {
            Ok(execution) => execution,
            Err(_) if token.is_cancelled() => return Err(MimirError::Cancelled),
            Err(error) => return Err(MimirError::Config(error.to_string())),
        };
        let agent = {
            let locked = self.host.lock().await;
            let host = locked
                .as_ref()
                .ok_or_else(|| MimirError::Config("session is closed".into()))?;
            if host.session().active_stream_kind().is_some() {
                return Err(MimirError::AlreadyRunning);
            }
            host.session()
                .agent()
                .ok_or_else(|| MimirError::Config("no agent is connected".into()))?
        };
        if token.is_cancelled() {
            return Err(MimirError::Cancelled);
        }
        if let Some(execution) = execution.as_ref() {
            self.commit_summary_execution(execution);
        }
        // The active request pins this agent through settlement.
        drop(execution);
        let registration = self.forward_checkpoint_events(&agent, "manual-compression");
        let result = agent.compress_history(token).await;
        registration.retire().await;
        // Skipped requests still need a useful answer; applied checkpoints already emitted a public lifecycle.
        if !token.is_cancelled()
            && let Ok(outcome) = &result
        {
            let message = match outcome {
                HistoryCompressionOutcome::Applied { .. } => None,
                HistoryCompressionOutcome::NoCompletedHistory => {
                    Some("There is no completed history to compress.")
                }
                HistoryCompressionOutcome::TimeUnavailable => {
                    Some("Not enough execution time remains to compress context.")
                }
                HistoryCompressionOutcome::SessionChanged => {
                    Some("Session changed while compressing context.")
                }
            };
            if let Some(message) = message {
                self.display_response(message)
                    .await
                    .map_err(MimirError::Config)?;
            }
        }
        result
    }

    pub(super) fn forward_checkpoint_events(
        &self,
        agent: &Agent,
        owner: &'static str,
    ) -> ObservationRegistration {
        let updates = self.updates.clone();
        let request_id = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .active_request
            .clone();
        agent.observation_broker().observe_matching(
            ObservationOwner::native(owner),
            |source, event| {
                source.parent_agent_id.is_none()
                    && matches!(
                        event,
                        SessionEvent::Context(
                            ContextEvent::Checkpoint(_) | ContextEvent::Projection { .. }
                        )
                    )
            },
            move |observation| {
                let _ = updates.send((
                    request_id.clone(),
                    SessionUpdate::Event {
                        event: Arc::new(observation.event),
                        kind: crate::session::ActiveStreamKind::AgentTurn,
                        plan: None,
                    },
                ));
                std::future::ready(Ok(()))
            },
        )
    }
}
