// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_agent::RunInput;
use std::{collections::VecDeque, sync::Arc};

#[derive(Debug, Clone)]
pub(crate) struct QueuedFollowUp {
    command_id: String,
    input: RunInput,
    /// Guidance belongs to this exact root and cannot become successor work.
    root_owner: Option<String>,
    persisted: bool,
    applied: bool,
    /// Survives a terminal append that commits before reporting failure, replacing Started in the journal projection.
    replay_on_interrupt: Option<bool>,
}

impl QueuedFollowUp {
    pub(crate) fn new(command_id: String, input: RunInput) -> Self {
        debug_assert_eq!(input.prompt_command_id(), Some(command_id.as_str()));
        Self {
            command_id,
            input,
            root_owner: None,
            persisted: false,
            applied: false,
            replay_on_interrupt: None,
        }
    }

    pub(crate) fn with_root_owner(mut self, request: String) -> Self {
        self.root_owner = Some(request);
        self
    }

    pub(crate) fn is_root_owned(&self) -> bool {
        self.root_owner.is_some()
    }

    pub(crate) fn command_id(&self) -> &str {
        &self.command_id
    }

    pub(crate) fn input(&self) -> &RunInput {
        &self.input
    }

    pub(crate) fn into_input(self) -> RunInput {
        self.input
    }

    pub(crate) const fn persisted(&self) -> bool {
        self.persisted
    }

    pub(crate) const fn applied(&self) -> bool {
        self.applied
    }

    pub(crate) const fn replay_on_interrupt(&self) -> Option<bool> {
        self.replay_on_interrupt
    }
}
#[derive(Debug, Clone)]
pub(crate) enum QueuedFollowUpPersistence {
    Queued,
    CancelAfterPersist,
}

#[derive(Clone, Default)]
pub(crate) struct FollowUpQueue {
    state: Arc<parking_lot::Mutex<QueueState>>,
    ready: Arc<tokio::sync::Notify>,
}

#[derive(Default)]
struct QueueState {
    epoch: u64,
    pending: VecDeque<QueuedFollowUp>,
    delivering: VecDeque<QueuedFollowUp>,
    late_cancelled: VecDeque<QueuedFollowUp>,
    /// Returned by the settled interrupted driver, never by an Escape snapshot.
    interrupted_claims: VecDeque<RunInput>,
}

impl FollowUpQueue {
    #[cfg(test)]
    pub(crate) fn pending_count(&self) -> usize {
        self.state.lock().pending.len()
    }

    pub(crate) fn project_pending<T>(
        &self,
        project: impl Fn(&QueuedFollowUp) -> Option<T>,
    ) -> Vec<T> {
        self.state
            .lock()
            .pending
            .iter()
            .filter_map(project)
            .collect()
    }

    pub(crate) fn is_delivering(&self, id: &str) -> bool {
        self.state
            .lock()
            .delivering
            .iter()
            .any(|entry| entry.command_id == id)
    }

    pub(crate) fn ids(&self) -> Vec<String> {
        self.state
            .lock()
            .pending
            .iter()
            .map(|item| item.command_id.clone())
            .collect()
    }

    pub(crate) fn pending_inputs(&self) -> Vec<RunInput> {
        let state = self.state.lock();
        state
            .pending
            .iter()
            .chain(&state.delivering)
            .filter(|item| !item.applied)
            .map(|item| item.input.clone())
            .collect()
    }

    /// Even an unapplied claim may already be in the journal, so it must never be replayed by a frontend.
    pub(crate) fn interrupt_pending(
        &self,
        cancellation: &tokio_util::sync::CancellationToken,
    ) -> Vec<RunInput> {
        let mut state = self.state.lock();
        let pending = state.pending.drain(..).collect::<Vec<_>>();
        let inputs = pending
            .iter()
            .filter(|item| !item.is_root_owned())
            .map(|item| item.input.clone())
            .collect();
        state.late_cancelled.extend(pending);
        cancellation.cancel();
        self.ready.notify_waiters();
        inputs
    }

    /// Keep the cancelled receipt until its original acceptance and cancellation are both durable.
    pub(crate) fn withdraw_latest_follow_up(&self) -> Option<RunInput> {
        let mut state = self.state.lock();
        let index = state.pending.iter().rposition(|item| {
            item.input.prompt_intent() != mimir_types::PromptIntent::RealtimeFollowUp
        })?;
        let item = state.pending.remove(index).expect("known queue index");
        let input = item.input.clone();
        state.late_cancelled.push_back(item);
        self.ready.notify_waiters();
        Some(input)
    }

    pub(crate) fn contains(&self, command_id: &str) -> bool {
        let state = self.state.lock();
        state
            .pending
            .iter()
            .chain(&state.delivering)
            .chain(&state.late_cancelled)
            .any(|item| item.command_id == command_id)
    }

    pub(crate) fn activity_epoch(&self) -> u64 {
        self.state.lock().epoch
    }

    pub(crate) fn has_unsettled(&self) -> bool {
        let state = self.state.lock();
        !state.pending.is_empty()
            || !state.delivering.is_empty()
            || !state.late_cancelled.is_empty()
            || !state.interrupted_claims.is_empty()
    }

    pub(crate) fn has_pending(&self) -> bool {
        !self.state.lock().pending.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn front(&self) -> Option<QueuedFollowUp> {
        self.state.lock().pending.front().cloned()
    }

    pub(crate) fn push(&self, follow_up: QueuedFollowUp) {
        let mut state = self.state.lock();
        state.epoch = state.epoch.saturating_add(1);
        state.pending.push_back(follow_up);
    }

    pub(crate) fn mark_persisted(&self, command_id: &str) -> Option<QueuedFollowUpPersistence> {
        let mut state = self.state.lock();
        if let Some(index) = follow_up_index(&state.pending, command_id) {
            state.pending[index].persisted = true;
            self.ready.notify_waiters();
            return Some(QueuedFollowUpPersistence::Queued);
        }
        let index = follow_up_index(&state.late_cancelled, command_id)?;
        state.late_cancelled[index].persisted = true;
        Some(QueuedFollowUpPersistence::CancelAfterPersist)
    }

    pub(crate) fn cancel_request(&self, command_id: &str) -> bool {
        let mut state = self.state.lock();
        let Some(follow_up) = remove_follow_up(&mut state.pending, command_id) else {
            return false;
        };
        state.late_cancelled.push_back(follow_up);
        self.ready.notify_waiters();
        true
    }

    pub(crate) fn cancel_root_guidance(&self, request: &str) {
        let mut state = self.state.lock();
        let mut index = 0;
        while index < state.pending.len() {
            if state.pending[index].root_owner.as_deref() == Some(request) {
                let item = state.pending.remove(index).expect("known queue index");
                state.late_cancelled.push_back(item);
            } else {
                index += 1;
            }
        }
        self.ready.notify_waiters();
    }

    pub(crate) fn cancel_goal_guidance(&self, goal_id: &mimir_types::GoalId) {
        let mut state = self.state.lock();
        let mut index = 0;
        while index < state.pending.len() {
            let input = state.pending[index].input();
            if input.prompt_intent() == mimir_types::PromptIntent::RealtimeFollowUp
                && matches!(input.task_intent(), mimir_types::TaskIntent::Goal { goal } if &goal.id == goal_id)
            {
                let item = state.pending.remove(index).expect("known queue index");
                state.late_cancelled.push_back(item);
            } else {
                index += 1;
            }
        }
        self.ready.notify_waiters();
    }

    pub(crate) fn remove(&self, command_id: &str) -> Option<QueuedFollowUp> {
        let mut state = self.state.lock();
        let removed = remove_follow_up(&mut state.pending, command_id)
            .or_else(|| remove_follow_up(&mut state.late_cancelled, command_id));
        if removed.is_some() {
            self.ready.notify_waiters();
        }
        removed
    }

    pub(crate) fn drain(&self) -> Vec<QueuedFollowUp> {
        self.state.lock().pending.drain(..).collect()
    }

    pub(crate) fn retain_late_cancelled(&self, follow_up: QueuedFollowUp) {
        self.state.lock().late_cancelled.push_back(follow_up);
    }

    pub(crate) fn cancelled_ready(&self) -> Vec<QueuedFollowUp> {
        self.state
            .lock()
            .late_cancelled
            .iter()
            .filter(|follow_up| follow_up.persisted())
            .cloned()
            .collect()
    }

    /// Realtime inputs never pass a realtime input whose persistence is unfinished.
    pub(crate) fn claim_realtime(&self, supports_images: bool) -> Vec<RunInput> {
        let mut state = self.state.lock();
        let mut inputs = Vec::new();
        let mut index = 0;
        while index < state.pending.len() && inputs.len() < 64 {
            let item = &state.pending[index];
            if item.input.prompt_intent() != mimir_types::PromptIntent::RealtimeFollowUp {
                index += 1;
                continue;
            }
            // The running model may lack vision: leave incompatible input and later steering together for its successor.
            if !item.persisted || (!supports_images && !item.input.images().is_empty()) {
                break;
            }
            let item = state.pending.remove(index).expect("known queue index");
            inputs.push(item.input.clone());
            state.delivering.push_back(item);
        }
        inputs
    }

    pub(crate) fn delivering(&self) -> Vec<QueuedFollowUp> {
        self.state.lock().delivering.iter().cloned().collect()
    }

    pub(crate) fn mark_applied(&self, command_id: &str) -> Option<QueuedFollowUp> {
        let mut state = self.state.lock();
        let index = follow_up_index(&state.delivering, command_id)?;
        state.delivering[index].applied = true;
        Some(state.delivering[index].clone())
    }

    pub(crate) fn classify_interrupted_claim(&self, command_id: &str, replay: bool) {
        let mut state = self.state.lock();
        if let Some(index) = follow_up_index(&state.delivering, command_id) {
            state.delivering[index].replay_on_interrupt = Some(replay);
        }
    }

    pub(crate) fn finish_delivery(&self, command_id: &str) -> Option<QueuedFollowUp> {
        remove_follow_up(&mut self.state.lock().delivering, command_id)
    }

    pub(crate) fn return_interrupted_claim(&self, input: RunInput) {
        self.state.lock().interrupted_claims.push_back(input);
    }

    pub(crate) fn take_interrupted_claims(&self) -> Vec<RunInput> {
        self.state.lock().interrupted_claims.drain(..).collect()
    }

    pub(crate) async fn realtime_ready(&self) {
        loop {
            let ready = self.ready.notified();
            tokio::pin!(ready);
            ready.as_mut().enable();
            if self
                .state
                .lock()
                .pending
                .iter()
                .find(|item| {
                    item.input.prompt_intent() == mimir_types::PromptIntent::RealtimeFollowUp
                })
                .is_some_and(|item| item.persisted)
            {
                return;
            }
            ready.await;
        }
    }

    pub(crate) fn pop_ready(&self) -> Option<QueuedFollowUp> {
        let mut state = self.state.lock();
        if !state.pending.front()?.persisted {
            return None;
        }
        state.pending.pop_front()
    }
}

fn remove_follow_up(
    follow_ups: &mut VecDeque<QueuedFollowUp>,
    command_id: &str,
) -> Option<QueuedFollowUp> {
    let index = follow_up_index(follow_ups, command_id)?;
    follow_ups.remove(index)
}

fn follow_up_index(follow_ups: &VecDeque<QueuedFollowUp>, command_id: &str) -> Option<usize> {
    follow_ups
        .iter()
        .position(|follow_up| follow_up.command_id == command_id)
}
