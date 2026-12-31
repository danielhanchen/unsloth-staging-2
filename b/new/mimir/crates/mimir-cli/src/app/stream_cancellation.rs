// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Accepted cleanup survives frontend transitions and shutdown; the host owns root settlement and replay.

use std::sync::{Arc, Weak};

use super::{
    App,
    events::{AppEvent, Event},
};
use crate::runtime::controller::{SessionController, UserCancellationFailure};

pub(super) struct StreamCancellationTask {
    pub(super) session: Weak<SessionController>,
    pub(super) handle: tokio::task::JoinHandle<Result<(), UserCancellationFailure>>,
}

impl App {
    pub(super) fn stream_escape_is_available(&self) -> bool {
        self.parent_request_is_active()
    }

    /// Once interrupted, input waits for a successor request, even while cleanup keeps the session busy.
    pub(crate) fn composer_steers_active_request(&self) -> bool {
        (self.state.view.is_streaming || self.stream_escape_is_available())
            && !self.controller().cancellation_is_pending()
    }

    pub(super) fn handle_stream_escape(&mut self) {
        self.disarm_quit();
        self.begin_agent_turn_cancel();
    }

    pub(super) fn begin_agent_turn_cancel(&mut self) {
        let controller = self.controller().clone();
        let Some(mut cancellation) = controller.begin_user_cancel() else {
            return;
        };
        self.state.end_parent_agent_execution();
        self.state.cancel_stream();
        for input in cancellation.take_queued_inputs().into_iter().rev() {
            self.restore_follow_up_input(&input);
        }
        self.reconcile_pending_guidance();
        let id = self.next_background_request_id();
        let sender = self.events.sender();
        let session = Arc::downgrade(&controller);
        let event_session = session.clone();
        let handle = tokio::spawn(async move {
            let result = cancellation.settle().await;
            let _ = sender.send(Event::App(AppEvent::StreamCancellationFinished {
                id,
                session: event_session,
                result: result.clone(),
            }));
            result
        });
        self.stream_cancellation_tasks
            .insert(id, StreamCancellationTask { session, handle });
    }

    pub(super) async fn finish_stream_cancellation(
        &mut self,
        id: u64,
        session: &Weak<SessionController>,
        result: Result<(), UserCancellationFailure>,
    ) {
        if let Some(task) = self.stream_cancellation_tasks.remove(&id) {
            let _ = task.handle.await;
        }
        self.apply_stream_cancellation_result(session, result);
        self.finish_deferred_transition();
    }

    fn apply_stream_cancellation_result(
        &mut self,
        session: &Weak<SessionController>,
        result: Result<(), UserCancellationFailure>,
    ) {
        if !Weak::ptr_eq(session, &Arc::downgrade(self.controller())) {
            return;
        }
        if let Err(failure) = result {
            self.state.push_system(failure.message);
            for input in failure.inputs.into_iter().rev() {
                self.restore_follow_up_input(&input);
            }
        }
        // A successor may already be admitted; never finish its UI from the older cleanup event.
        if !self.controller().is_busy() && self.state.view.is_cancelling_stream() {
            self.state.abort_stream();
        }
        self.reconcile_pending_guidance();
    }

    pub(super) async fn drain_stream_cancellation_tasks(&mut self) {
        while let Some(id) = self.stream_cancellation_tasks.keys().next().copied() {
            // Retain the handle if this wait itself is cancelled.
            let task = self
                .stream_cancellation_tasks
                .get_mut(&id)
                .expect("retained task");
            let result = (&mut task.handle).await;
            let session = task.session.clone();
            self.stream_cancellation_tasks.remove(&id);
            match result {
                Ok(result) => self.apply_stream_cancellation_result(&session, result),
                Err(error) => self
                    .state
                    .push_system(format!("Stream cancellation cleanup failed: {error}")),
            }
        }
        self.finish_deferred_transition();
    }
}
