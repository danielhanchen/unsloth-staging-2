// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use tokio::sync::{Mutex, MutexGuard};

/// A waiter counts as busy before it acquires the mutex.
#[derive(Default)]
pub(crate) struct OperationBoundary {
    mutex: Mutex<()>,
    epoch: AtomicU64,
    pending: AtomicUsize,
}
pub(crate) struct OperationGuard<'a> {
    boundary: &'a OperationBoundary,
    _guard: MutexGuard<'a, ()>,
}
struct Waiting<'a>(&'a OperationBoundary);
impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        self.0.pending.fetch_sub(1, Ordering::SeqCst);
    }
}
impl OperationBoundary {
    pub(crate) fn is_idle(&self) -> bool {
        self.pending.load(Ordering::SeqCst) == 0
    }
    pub(crate) fn activity_epoch(&self) -> u64 {
        self.epoch.load(Ordering::SeqCst)
    }
    pub(crate) fn try_lock(&self) -> Result<OperationGuard<'_>, tokio::sync::TryLockError> {
        let guard = self.mutex.try_lock()?;
        self.pending.fetch_add(1, Ordering::SeqCst);
        self.epoch.fetch_add(1, Ordering::SeqCst);
        Ok(OperationGuard {
            boundary: self,
            _guard: guard,
        })
    }
    pub(crate) async fn lock(&self) -> OperationGuard<'_> {
        self.pending.fetch_add(1, Ordering::SeqCst);
        self.epoch.fetch_add(1, Ordering::SeqCst);
        let waiting = Waiting(self);
        let guard = self.mutex.lock().await;
        std::mem::forget(waiting);
        OperationGuard {
            boundary: self,
            _guard: guard,
        }
    }
    pub(crate) fn idle_guard(&self) -> Option<MutexGuard<'_, ()>> {
        let guard = self.mutex.try_lock().ok()?;
        (self.pending.load(Ordering::SeqCst) == 0).then_some(guard)
    }
}
impl Drop for OperationGuard<'_> {
    fn drop(&mut self) {
        self.boundary.pending.fetch_sub(1, Ordering::SeqCst);
    }
}
