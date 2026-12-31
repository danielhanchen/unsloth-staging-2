// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::sync::{Arc, Mutex};

use mimir_memory::SessionLeafTarget;

use super::{SessionObservation, SessionObservationBroker, SessionObservationSource};

/// Synchronous native delivery: the callback must only enqueue host presentation, never re-enter the broker.
pub enum NativeSessionDelivery<'a> {
    Observation(&'a SessionObservation),
    Checkpoint {
        source: SessionObservationSource,
        journal_session_id: &'a str,
        target: SessionLeafTarget,
    },
}

type Sink = Arc<dyn for<'a> Fn(NativeSessionDelivery<'a>) + Send + Sync>;

#[derive(Default)]
pub(super) struct NativeDeliveryState {
    next_generation: u64,
    sink: Option<(u64, Sink)>,
}

/// Drop waits for any synchronous publication to leave the sink lock; it cannot remove a replacement.
pub struct NativeDeliveryRegistration {
    state: Arc<Mutex<NativeDeliveryState>>,
    generation: u64,
}

impl Drop for NativeDeliveryRegistration {
    fn drop(&mut self) {
        let mut state = self
            .state
            .lock()
            .expect("native session delivery mutex poisoned");
        if state
            .sink
            .as_ref()
            .is_some_and(|(generation, _)| *generation == self.generation)
        {
            state.sink = None;
        }
    }
}

impl SessionObservationBroker {
    /// The owning host retains the registration until its controller retires; a second live owner panics.
    pub fn attach_native_delivery(
        &self,
        sink: impl for<'a> Fn(NativeSessionDelivery<'a>) + Send + Sync + 'static,
    ) -> NativeDeliveryRegistration {
        let mut state = self
            .core
            .native_delivery
            .lock()
            .expect("native session delivery mutex poisoned");
        assert!(
            state.sink.is_none(),
            "a session has one native delivery owner"
        );
        state.next_generation += 1;
        let generation = state.next_generation;
        state.sink = Some((generation, Arc::new(sink)));
        NativeDeliveryRegistration {
            state: self.core.native_delivery.clone(),
            generation,
        }
    }

    /// Never hold it across tool execution, plugin observers or a provider request.
    pub async fn projection_commit(&self) -> tokio::sync::OwnedMutexGuard<()> {
        self.core.projection_commit.clone().lock_owned().await
    }

    pub(super) fn deliver_native(&self, delivery: NativeSessionDelivery<'_>) {
        let state = self
            .core
            .native_delivery
            .lock()
            .expect("native session delivery mutex poisoned");
        if let Some((_, sink)) = &state.sink {
            sink(delivery);
        }
    }
}

impl super::SessionEventEmitter {
    pub(crate) async fn projection_commit(&self) -> tokio::sync::OwnedMutexGuard<()> {
        self.publisher.broker.projection_commit().await
    }

    pub(crate) fn committed_projection(&self, journal_session_id: &str, target: SessionLeafTarget) {
        let publisher = &self.publisher;
        let state = publisher.state.lock().expect("observation publisher lock");
        // `session_id` is the root lineage, not always this leaf's journal; children share the parent's broker.
        let source = SessionObservationSource {
            session_id: publisher.session_id.to_string(),
            run_id: state.run_id.clone(),
            agent_id: publisher.agent_id.to_string(),
            parent_agent_id: publisher.parent_agent_id.as_ref().map(ToString::to_string),
            command_invocation: publisher.command_invocation.clone(),
            turn: state.turn,
            model_attempt: state.model_attempt,
            tool_call_id: None,
        };
        drop(state);
        publisher
            .broker
            .deliver_native(NativeSessionDelivery::Checkpoint {
                source,
                journal_session_id,
                target,
            });
    }
}
