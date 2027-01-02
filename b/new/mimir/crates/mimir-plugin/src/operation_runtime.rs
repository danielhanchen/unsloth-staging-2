// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::future::Future;

use mimir_runtime::UseGate;
use tokio::sync::{mpsc, watch};
use tokio_util::sync::CancellationToken;

pub(crate) struct Operation<E, O> {
    pub(crate) events: Option<mpsc::Receiver<E>>,
    pub(crate) transferred: &'static str,
    pub(crate) cancellation: CancellationToken,
    pub(crate) completion: watch::Receiver<Option<O>>,
    pub(crate) closed: O,
}

impl<E, O> Operation<E, O>
where
    O: Clone + Send + Sync + 'static,
{
    pub(crate) fn take_events(&mut self) -> mpsc::Receiver<E> {
        self.events.take().expect(self.transferred)
    }

    pub(crate) fn completion(&self) -> impl Future<Output = O> + Send + 'static + use<E, O> {
        let mut completion = self.completion.clone();
        let closed = self.closed.clone();
        async move {
            loop {
                if let Some(outcome) = completion.borrow_and_update().clone() {
                    return outcome;
                }
                if completion.changed().await.is_err() {
                    return closed.clone();
                }
            }
        }
    }

    pub(crate) fn cancel(&self) {
        self.cancellation.cancel();
    }

    pub(crate) fn is_finished(&self) -> bool {
        self.completion.borrow().is_some()
    }

    pub(crate) async fn shutdown(&self) {
        self.cancel();
        self.completion().await;
    }
}

impl<E, O> Drop for Operation<E, O> {
    fn drop(&mut self) {
        self.cancellation.cancel();
    }
}

pub(crate) fn is_cancelled(
    cancellation: &CancellationToken,
    parent: Option<&CancellationToken>,
    gate: Option<&UseGate>,
) -> bool {
    cancellation.is_cancelled()
        || parent.is_some_and(CancellationToken::is_cancelled)
        || gate.is_some_and(|gate| !gate.is_accepting())
}

pub(crate) async fn cancelled(
    cancellation: &CancellationToken,
    parent: Option<&CancellationToken>,
    gate: Option<&UseGate>,
) {
    if is_cancelled(cancellation, parent, gate) {
        return;
    }
    let parent_cancelled = async {
        match parent {
            Some(parent) => parent.cancelled().await,
            None => std::future::pending().await,
        }
    };
    let gate_closed = async {
        match gate {
            Some(gate) => gate.closed().await,
            None => std::future::pending().await,
        }
    };
    tokio::select! {
        () = cancellation.cancelled() => {},
        () = parent_cancelled => {},
        () = gate_closed => {},
    }
}

pub(crate) enum OperationStop {
    Cancelled,
    Deadline,
}

pub(crate) async fn select<T>(
    deadline: Option<tokio::time::Instant>,
    cancelled: impl Future<Output = ()>,
    future: impl Future<Output = T>,
) -> Result<T, OperationStop> {
    if let Some(deadline) = deadline {
        tokio::select! {
            biased;
            () = tokio::time::sleep_until(deadline) => Err(OperationStop::Deadline),
            () = cancelled => Err(OperationStop::Cancelled),
            output = future => Ok(output),
        }
    } else {
        tokio::select! {
            biased;
            () = cancelled => Err(OperationStop::Cancelled),
            output = future => Ok(output),
        }
    }
}
