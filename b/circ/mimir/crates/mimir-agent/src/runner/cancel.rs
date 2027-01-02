// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::{MimirError, Result};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{Agent, events::AgentControl};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CancellationKind {
    Graceful,
    Hard,
}

pub(super) fn install_active_run_cancel(agent: &Agent) -> Result<CancellationToken> {
    let run_cancel = CancellationToken::new();
    let mut active_run_cancel = agent.runtime.active_run_cancel.lock();
    if active_run_cancel.is_some() {
        return Err(MimirError::AlreadyRunning);
    }
    *active_run_cancel = Some(run_cancel.clone());
    Ok(run_cancel)
}

pub(super) fn combined_cancellation(
    global_cancel: CancellationToken,
    run_cancel: CancellationToken,
    graceful_cancel: CancellationToken,
) -> CancellationToken {
    if global_cancel.is_cancelled() || run_cancel.is_cancelled() || graceful_cancel.is_cancelled() {
        let combined = CancellationToken::new();
        combined.cancel();
        return combined;
    }
    // Only forwards the global/graceful signals; run settlement closes escaped tool contexts synchronously.
    let combined = run_cancel.child_token();
    let child = combined.clone();
    tokio::spawn(async move {
        tokio::select! {
            () = global_cancel.cancelled() => child.cancel(),
            () = run_cancel.cancelled() => child.cancel(),
            () = graceful_cancel.cancelled() => child.cancel(),
        }
    });
    combined
}

pub(super) fn hard_cancelled(agent: &Agent, run_cancel: &CancellationToken) -> bool {
    agent.runtime.cancel_token.is_cancelled() || run_cancel.is_cancelled()
}

pub(super) struct ActiveRunGuard<'a> {
    agent: &'a Agent,
}

impl<'a> ActiveRunGuard<'a> {
    pub(super) const fn new(agent: &'a Agent) -> Self {
        Self { agent }
    }
}

impl Drop for ActiveRunGuard<'_> {
    fn drop(&mut self) {
        if let Some(run_cancel) = self.agent.runtime.active_run_cancel.lock().take() {
            run_cancel.cancel();
            self.agent.runtime.active_run_idle.notify_waiters();
        }
    }
}

pub(super) fn handle_control_messages(
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
) -> Result<()> {
    if poll_cancellation(control_rx, run_cancel, graceful_cancel).is_some() {
        return Err(MimirError::Cancelled);
    }
    Ok(())
}

pub(super) fn poll_cancellation(
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
) -> Option<CancellationKind> {
    if run_cancel.is_cancelled() {
        return Some(CancellationKind::Hard);
    }

    match control_rx.try_recv() {
        Ok(AgentControl::Cancel) => {
            graceful_cancel.cancel();
            return Some(CancellationKind::Graceful);
        }
        Err(mpsc::error::TryRecvError::Empty) => {}
        Err(mpsc::error::TryRecvError::Disconnected) => {
            run_cancel.cancel();
            return Some(CancellationKind::Hard);
        }
    }

    if run_cancel.is_cancelled() {
        Some(CancellationKind::Hard)
    } else {
        graceful_cancel
            .is_cancelled()
            .then_some(CancellationKind::Graceful)
    }
}
