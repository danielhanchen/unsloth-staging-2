// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Native and plugin readers share one lock, so they see request settlement and root cuts in the same order.
use std::{
    collections::{BTreeSet, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use mimir_memory::SessionLeafTarget;
use tokio::sync::{
    Notify,
    broadcast::error::{RecvError, TryRecvError},
};

use super::{
    SessionUpdate,
    view::{ChildCut, Journal, Read, Start, StateRead, ViewLog},
};

type Update = (Option<String>, SessionUpdate);
pub(super) const CAPACITY: usize = 256;

#[derive(Debug)]
pub(crate) struct DeliveryCheckpoint {
    pub(crate) target: SessionLeafTarget,
    pub(crate) live_invocations: Vec<String>,
    pub(crate) sequence: u64,
    pub(crate) terminal_error: Option<String>,
}

#[derive(Debug)]
struct State {
    request_active: bool,
    next: u64,
    entries: VecDeque<Update>,
    checkpoint: Arc<DeliveryCheckpoint>,
    live_invocations: BTreeSet<String>,
    view: ViewLog,
}

#[derive(Debug)]
struct Inner {
    state: Mutex<State>,
    changed: Notify,
    view_changed: Notify,
    senders: AtomicUsize,
}

#[derive(Debug)]
pub(crate) struct SessionDelivery(Arc<Inner>);

/// Retain this cursor while preparing history; a fresh subscription afterwards loses updates.
#[derive(Debug)]
pub(crate) struct DeliveryReceiver {
    inner: Arc<Inner>,
    next: u64,
    recovering: bool,
    checkpoint: Arc<DeliveryCheckpoint>,
}

impl Default for SessionDelivery {
    fn default() -> Self {
        Self(Arc::new(Inner {
            state: Mutex::new(State {
                request_active: false,
                next: 1,
                entries: VecDeque::new(),
                checkpoint: Arc::new(DeliveryCheckpoint {
                    target: SessionLeafTarget::Root,
                    live_invocations: Vec::new(),
                    sequence: 0,
                    terminal_error: None,
                }),
                live_invocations: BTreeSet::new(),
                view: ViewLog::default(),
            }),
            changed: Notify::new(),
            view_changed: Notify::new(),
            senders: AtomicUsize::new(1),
        }))
    }
}

impl Clone for SessionDelivery {
    fn clone(&self) -> Self {
        self.0.senders.fetch_add(1, Ordering::Relaxed);
        Self(self.0.clone())
    }
}

impl Drop for SessionDelivery {
    fn drop(&mut self) {
        if self.0.senders.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.0.notify();
        }
    }
}

impl Inner {
    fn notify(&self) {
        self.changed.notify_waiters();
        self.view_changed.notify_waiters();
    }

    fn update_view(&self, update: impl FnOnce(&mut ViewLog)) {
        update(
            &mut self
                .state
                .lock()
                .expect("session delivery mutex poisoned")
                .view,
        );
        self.view_changed.notify_waiters();
    }
}

impl SessionDelivery {
    pub(crate) fn begin_request(&self, id: &str) {
        let mut state = self
            .0
            .state
            .lock()
            .expect("session delivery mutex poisoned");
        state.request_active = true;
        state.view.begin_request(id);
    }

    pub(crate) fn end_request(&self) {
        let mut state = self
            .0
            .state
            .lock()
            .expect("session delivery mutex poisoned");
        state.request_active = false;
        state.view.end_request();
    }

    pub(crate) fn attach_native(
        &self,
        broker: &mimir_agent::SessionObservationBroker,
        session_id: &str,
    ) -> mimir_agent::NativeDeliveryRegistration {
        let delivery = self.clone();
        let session_id = session_id.to_owned();
        broker.attach_native_delivery(move |update| match update {
            mimir_agent::NativeSessionDelivery::Checkpoint {
                source,
                journal_session_id,
                target,
            } => {
                if journal_session_id == session_id {
                    if source.parent_agent_id.is_none() {
                        delivery.checkpoint(target);
                    }
                } else if source.parent_agent_id.as_deref() == Some(session_id.as_str()) {
                    delivery.0.update_view(|view| {
                        view.committed(Journal::Child(journal_session_id.to_owned()), &target);
                    });
                }
            }
            mimir_agent::NativeSessionDelivery::Observation(observation) => {
                delivery.observe(observation, &session_id);
            }
        })
    }

    /// Root tool activity outside the request driver also reaches native frontends, not only the public view.
    pub(super) fn observe(&self, observation: &mimir_agent::SessionObservation, session_id: &str) {
        let native = observation.source.session_id == session_id
            && observation.source.parent_agent_id.is_none()
            && observation.source.agent_id != observation.source.session_id
            && matches!(
                observation.event,
                mimir_agent::events::SessionEvent::Tool(_)
            );
        let mut state = self
            .0
            .state
            .lock()
            .expect("session delivery mutex poisoned");
        state.view.observe(observation, session_id);
        if native {
            state.push((
                observation
                    .source
                    .command_invocation
                    .as_deref()
                    .map(str::to_owned),
                SessionUpdate::Event {
                    event: Arc::new(observation.event.clone()),
                    kind: crate::session::ActiveStreamKind::AgentTurn,
                    plan: None,
                },
            ));
        }
        drop(state);
        if native {
            self.0.notify();
        } else {
            self.0.view_changed.notify_waiters();
        }
    }

    /// Reads the child under the view lock so concurrent changes are logged in the order they are read.
    pub(crate) fn child_changed(&self, runs: &crate::subagents::runs::SubagentRuns, handle: &str) {
        self.0.update_view(|view| {
            if let Some(child) = runs.child(handle) {
                view.child(&child);
            }
        });
    }

    pub(crate) fn seed_child(&self, child: &crate::subagents::runs::ChildView, cut: ChildCut) {
        self.0.update_view(|view| view.seed_child(child, cut));
    }

    pub(crate) fn completed(&self, completion: mimir_plugin::session_control::Completion) {
        self.0.update_view(|view| view.completed(completion));
    }

    /// Take this before anything can move the journal; it holds public readers' state reads.
    pub(crate) fn change_branch(&self) -> BranchChange {
        self.0.update_view(ViewLog::change_branch);
        BranchChange(Some(self.clone()))
    }

    pub(crate) fn close_view(&self) {
        self.0.update_view(ViewLog::close);
    }

    #[cfg(test)]
    pub(crate) fn view_reader_at_head(&self) -> ViewReader {
        ViewReader {
            inner: self.0.clone(),
            next: self.view_head(),
        }
    }

    #[cfg(test)]
    pub(crate) fn view_retained_payload(&self) -> usize {
        self.0
            .state
            .lock()
            .expect("session delivery mutex poisoned")
            .view
            .retained_payload()
    }

    #[cfg(test)]
    pub(crate) fn view_accounted(&self) -> usize {
        self.0
            .state
            .lock()
            .expect("session delivery mutex poisoned")
            .view
            .accounted()
    }

    #[cfg(test)]
    pub(crate) fn view_head(&self) -> u64 {
        self.0
            .state
            .lock()
            .expect("session delivery mutex poisoned")
            .view
            .head()
    }

    pub(crate) fn open_view(&self) -> ViewReader {
        ViewReader {
            inner: self.0.clone(),
            next: 0,
        }
    }

    pub(crate) fn send(&self, update: Update) -> u64 {
        let mut state = self
            .0
            .state
            .lock()
            .expect("session delivery mutex poisoned");
        let sequence = state.next;
        state.push(update);
        drop(state);
        self.0.notify();
        sequence
    }

    pub(crate) fn subscribe(&self) -> DeliveryReceiver {
        let state = self
            .0
            .state
            .lock()
            .expect("session delivery mutex poisoned");
        DeliveryReceiver {
            inner: self.0.clone(),
            next: state.next,
            recovering: false,
            checkpoint: state.checkpoint.clone(),
        }
    }

    pub(crate) fn settle(&self, update: Update, target: Option<SessionLeafTarget>) -> u64 {
        let mut state = self
            .0
            .state
            .lock()
            .expect("session delivery mutex poisoned");
        state.request_active = false;
        let sequence = state.next;
        let terminal_error = update.1.terminal_error();
        state.push(update);
        if let Some(target) = target {
            assert!(!matches!(target, SessionLeafTarget::Default));
            state.view.settled(&target);
            state.set_checkpoint(target, terminal_error);
        }
        state.view.end_request();
        drop(state);
        self.0.notify();
        sequence
    }

    /// Only the producer settling an exact durable operation may advance this cut.
    pub(crate) fn checkpoint(&self, target: SessionLeafTarget) {
        assert!(!matches!(target, SessionLeafTarget::Default));
        let mut state = self
            .0
            .state
            .lock()
            .expect("session delivery mutex poisoned");
        state.view.committed(Journal::Root, &target);
        if !state.request_active {
            let terminal_error = state.checkpoint.terminal_error.clone();
            state.set_checkpoint(target, terminal_error);
        }
        drop(state);
        self.0.notify();
    }

    /// With an incomplete suffix, the receiver suppresses transcript mutations until a durable cut.
    pub(crate) fn snapshot(&self) -> (Arc<DeliveryCheckpoint>, DeliveryReceiver) {
        let state = self
            .0
            .state
            .lock()
            .expect("session delivery mutex poisoned");
        let next = state.checkpoint.sequence + 1;
        let recovering = next < state.first_sequence();
        (
            state.checkpoint.clone(),
            DeliveryReceiver {
                inner: self.0.clone(),
                next: if recovering { state.next } else { next },
                recovering,
                checkpoint: state.checkpoint.clone(),
            },
        )
    }
}

impl State {
    fn set_checkpoint(&mut self, target: SessionLeafTarget, terminal_error: Option<String>) {
        let sequence = self.next;
        let checkpoint = Arc::new(DeliveryCheckpoint {
            target,
            live_invocations: self.live_invocations.iter().cloned().collect(),
            sequence,
            terminal_error,
        });
        self.push((None, SessionUpdate::Checkpoint(checkpoint.clone())));
        self.checkpoint = checkpoint;
    }

    fn first_sequence(&self) -> u64 {
        self.next - self.entries.len() as u64
    }

    fn push(&mut self, update: Update) {
        match &update.1 {
            SessionUpdate::Display(text) => self.view.display(text.clone()),
            SessionUpdate::Event { .. } | SessionUpdate::Checkpoint(_) => {}
            _ => self.view.state(),
        }
        if let SessionUpdate::Event { event, .. } = &update.1 {
            match event.as_ref() {
                mimir_agent::events::SessionEvent::Tool(
                    mimir_agent::events::ToolEvent::Started { invocation_id, .. },
                ) => {
                    self.live_invocations.insert(invocation_id.clone());
                }
                mimir_agent::events::SessionEvent::Tool(
                    mimir_agent::events::ToolEvent::Finished(tool),
                ) => {
                    self.live_invocations.remove(&tool.invocation_id);
                }
                _ => {}
            }
        }
        if self.entries.len() == CAPACITY {
            self.entries.pop_front();
        }
        self.entries.push_back(update);
        self.next += 1;
    }
}

impl DeliveryReceiver {
    pub(crate) fn checkpoint(&self) -> Arc<DeliveryCheckpoint> {
        self.checkpoint.clone()
    }

    pub(crate) fn live_invocations(&self) -> &[String] {
        &self.checkpoint.live_invocations
    }

    pub(crate) fn len(&self) -> usize {
        let state = self
            .inner
            .state
            .lock()
            .expect("session delivery mutex poisoned");
        usize::try_from(state.next - self.next).unwrap_or(usize::MAX)
    }

    pub(crate) fn try_recv(&mut self) -> Result<Update, TryRecvError> {
        loop {
            let state = self
                .inner
                .state
                .lock()
                .expect("session delivery mutex poisoned");
            let first = state.first_sequence();
            if self.next < first {
                let missed = first - self.next;
                self.next = first;
                return Err(TryRecvError::Lagged(missed));
            }
            let index = usize::try_from(self.next - first)
                .expect("delivery cursor stays within the bounded suffix");
            let Some(update) = state.entries.get(index).cloned() else {
                return Err(if self.inner.senders.load(Ordering::Acquire) == 0 {
                    TryRecvError::Closed
                } else {
                    TryRecvError::Empty
                });
            };
            self.next += 1;
            drop(state);
            if self.recovering
                && matches!(&update.1, SessionUpdate::Event { event, .. }
                if matches!(event.as_ref(), mimir_agent::events::SessionEvent::Tool(mimir_agent::events::ToolEvent::UserRequestReady { .. })))
            {
                return Ok((update.0, SessionUpdate::State));
            }
            if matches!(update.1, SessionUpdate::Checkpoint(_)) {
                if !self.recovering {
                    continue;
                }
                self.recovering = false;
            } else if self.recovering && !update.1.is_recovery_control() {
                continue;
            }
            return Ok(update);
        }
    }

    pub(crate) async fn recv(&mut self) -> Result<Update, RecvError> {
        let inner = self.inner.clone();
        loop {
            let notified = inner.changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            match self.try_recv() {
                Ok(update) => return Ok(update),
                Err(TryRecvError::Closed) => return Err(RecvError::Closed),
                Err(TryRecvError::Lagged(count)) => return Err(RecvError::Lagged(count)),
                Err(TryRecvError::Empty) => notified.await,
            }
        }
    }
}

/// A reader that falls behind is restarted rather than shown a gap.
pub(crate) struct ViewReader {
    inner: Arc<Inner>,
    next: u64,
}

impl ViewReader {
    async fn until<T>(&self, mut ready: impl FnMut(&ViewLog) -> Option<T>) -> Option<T> {
        loop {
            let notified = self.inner.view_changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let state = self
                    .inner
                    .state
                    .lock()
                    .expect("session delivery mutex poisoned");
                if let Some(value) = ready(&state.view) {
                    return Some(value);
                }
                if state.view.is_closed() || self.inner.senders.load(Ordering::Acquire) == 0 {
                    return None;
                }
            }
            notified.await;
        }
    }

    pub(crate) async fn read(&mut self) -> Read {
        loop {
            let notified = self.inner.view_changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let state = self
                    .inner
                    .state
                    .lock()
                    .expect("session delivery mutex poisoned");
                match state.view.read(self.next) {
                    Read::Record(position, record) => {
                        self.next = position + 1;
                        return Read::Record(position, record);
                    }
                    Read::Reset(position, start, view_state) => {
                        self.next = start.next;
                        return Read::Reset(position, start, view_state);
                    }
                    Read::Lagged => return Read::Lagged,
                    Read::Closed => return Read::Closed,
                    Read::Empty if self.inner.senders.load(Ordering::Acquire) == 0 => {
                        return Read::Closed;
                    }
                    Read::Empty => {}
                }
            }
            notified.await;
        }
    }

    /// `delivered` is the last position of a reader restarting after lag.
    pub(crate) async fn capture(&mut self, delivered: Option<u64>) -> Option<(Start, u64)> {
        let (start, branch) = self.until(|view| view.capture(delivered)).await?;
        self.next = start.next;
        Some((start, branch))
    }

    pub(crate) async fn state_branch(&self, position: u64) -> Option<u64> {
        self.until(|view| match view.state_read(position) {
            StateRead::Changing => None,
            StateRead::Superseded => Some(None),
            StateRead::Current(branch) => Some(Some(branch)),
        })
        .await
        .flatten()
    }

    pub(crate) fn unchanged(&self, branch: u64) -> bool {
        self.inner
            .state
            .lock()
            .expect("session delivery mutex poisoned")
            .view
            .unchanged(branch)
    }

    #[cfg(test)]
    pub(crate) fn try_read(&mut self) -> Option<(u64, super::view::Record)> {
        let state = self
            .inner
            .state
            .lock()
            .expect("session delivery mutex poisoned");
        match state.view.read(self.next) {
            Read::Record(position, record) => {
                self.next = position + 1;
                Some((position, record))
            }
            Read::Reset(position, start, view_state) => {
                self.next = start.next;
                Some((
                    position,
                    super::view::Record::Reset {
                        root: start.root,
                        state: view_state,
                        activity: Arc::new(start.activity),
                    },
                ))
            }
            Read::Lagged | Read::Empty | Read::Closed => None,
        }
    }
}

/// Dropping it ends the change without a move.
pub(crate) struct BranchChange(Option<SessionDelivery>);

impl BranchChange {
    pub(crate) fn reset(
        mut self,
        target: &SessionLeafTarget,
        state: mimir_plugin::session_control::ViewState,
    ) {
        let delivery = self.0.take().expect("a branch change ends once");
        delivery.0.update_view(|view| view.reset(target, state));
    }
}

impl Drop for BranchChange {
    fn drop(&mut self) {
        if let Some(delivery) = self.0.take() {
            delivery.0.update_view(ViewLog::keep_branch);
        }
    }
}

impl SessionUpdate {
    fn terminal_error(&self) -> Option<String> {
        match self {
            Self::Finished(Err(error)) => Some(format!("Error: {error}")),
            Self::ShellFinished(result) => result
                .as_ref()
                .as_ref()
                .err()
                .map(|error| format!("Error running shell: {error}")),
            Self::CompressionFinished(Err(error)) => {
                Some(format!("Error compressing context: {error}"))
            }
            _ => None,
        }
    }

    fn is_recovery_control(&self) -> bool {
        matches!(
            self,
            Self::State
                | Self::ContextWindow(_)
                | Self::WorkersChanged
                | Self::WorkerCompleted(_)
                | Self::Finished(_)
        ) || matches!(self, Self::Event { event, .. } if matches!(event.as_ref(),
            mimir_agent::events::SessionEvent::Tool(mimir_agent::events::ToolEvent::ApprovalRequested { .. } | mimir_agent::events::ToolEvent::ApprovalSettled { .. })
            | mimir_agent::events::SessionEvent::Run(mimir_agent::RunEvent::Error { .. })))
    }
}
