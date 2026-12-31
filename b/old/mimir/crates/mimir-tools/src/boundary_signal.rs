// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryUpdate {
    Steering,
    SubagentCompletion,
    PluginNotice,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BoundaryUpdates {
    pub steering: bool,
    pub subagent_completions: bool,
    pub plugin_notices: bool,
}

impl BoundaryUpdates {
    #[must_use]
    pub const fn is_empty(self) -> bool {
        !(self.steering || self.subagent_completions || self.plugin_notices)
    }

    const fn insert(&mut self, update: BoundaryUpdate) {
        match update {
            BoundaryUpdate::Steering => self.steering = true,
            BoundaryUpdate::SubagentCompletion => self.subagent_completions = true,
            BoundaryUpdate::PluginNotice => self.plugin_notices = true,
        }
    }
}

/// Read `generation` before draining input, then mark it consumed, so a racing signal stays pending.
#[derive(Debug, Clone, Default)]
pub struct BoundarySignal(Arc<Inner>);

#[derive(Debug, Default)]
struct Inner {
    state: parking_lot::Mutex<State>,
    changed: tokio::sync::Notify,
}

#[derive(Debug, Default)]
struct State {
    generation: u64,
    consumed: u64,
    pending: BoundaryUpdates,
}

impl BoundarySignal {
    pub fn signal(&self, update: BoundaryUpdate) {
        {
            let mut state = self.0.state.lock();
            state.generation = state.generation.wrapping_add(1);
            state.pending.insert(update);
        }
        self.0.changed.notify_waiters();
    }

    #[must_use]
    pub fn generation(&self) -> u64 {
        self.0.state.lock().generation
    }

    pub fn mark_consumed(&self, generation: u64) {
        let mut state = self.0.state.lock();
        if generation == state.generation {
            state.pending = BoundaryUpdates::default();
        }
        state.consumed = generation;
    }

    #[must_use]
    pub fn pending(&self) -> BoundaryUpdates {
        let state = self.0.state.lock();
        if state.generation == state.consumed {
            BoundaryUpdates::default()
        } else {
            state.pending
        }
    }

    pub async fn changed_after(&self, generation: u64) {
        loop {
            let changed = self.0.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if self.generation() != generation {
                return;
            }
            changed.await;
        }
    }
}
