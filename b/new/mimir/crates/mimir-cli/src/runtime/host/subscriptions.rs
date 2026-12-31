// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{
    AgentTraceRecorder, Arc, PlanStore, RwLock, SessionConfig, SessionEventPersistence, SessionMode,
};

#[derive(Clone)]
pub(super) struct SessionPersistenceContext {
    pub(super) mode: SessionMode,
    pub(super) session: SessionConfig,
    pub(super) plan_store: PlanStore,
    pub(super) memory: Arc<mimir_memory::JsonlSessionStore>,
}

pub(super) fn register_persistence_observer(
    broker: &mimir_agent::SessionObservationBroker,
    persistence: Arc<tokio::sync::Mutex<SessionEventPersistence>>,
    context: Arc<RwLock<SessionPersistenceContext>>,
) -> mimir_agent::ObservationRegistration {
    broker.observe(
        mimir_agent::ObservationOwner::native("session-persistence"),
        move |observation| {
            let persistence = Arc::clone(&persistence);
            let context = context
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            async move {
                persistence
                    .lock()
                    .await
                    .apply_observation(
                        &observation.event,
                        context.mode,
                        &context.session,
                        &context.plan_store,
                        context.memory.as_ref(),
                    )
                    .await
                    .map_err(|error| error.to_string())
            }
        },
    )
}

pub(super) fn register_trace_observer(
    broker: &mimir_agent::SessionObservationBroker,
    trace: AgentTraceRecorder,
) -> mimir_agent::ObservationRegistration {
    broker.observe(
        mimir_agent::ObservationOwner::native(format!("session-trace:{}", trace.session_id())),
        move |observation| {
            let outcome = trace
                .record_observation(&observation)
                .map_err(|error| error.to_string());
            async move { outcome }
        },
    )
}
