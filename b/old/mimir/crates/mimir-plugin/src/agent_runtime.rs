// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{future::Future, pin::Pin, sync::Arc};

use mimir_runtime::UseGate;

pub use crate::carrier::bindings::mimir::agents::agent_runtime::{
    Brief as AgentRunBrief, CapacitySnapshot as AgentCapacitySnapshot,
    Continuation as AgentRunContinuation, Observation as AgentRunObservation,
    Outcome as AgentRunOutcome, RunStatus as AgentRunStatus, StartRequest as AgentRunRequest,
    Usage as AgentRunUsage,
};

impl AgentRunStatus {
    #[must_use]
    pub const fn terminal(self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Failed | Self::Deadline | Self::Cancelled | Self::Interrupted
        )
    }
}

#[derive(Clone)]
pub struct AgentRunCallContext {
    pub plugin_id: String,
    pub activation_id: String,
    pub operation_id: String,
    pub deadline: Option<tokio::time::Instant>,
    pub(crate) parent_cancelled: Option<tokio_util::sync::CancellationToken>,
    pub(crate) gate: Option<UseGate>,
}

impl AgentRunCallContext {
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.parent_cancelled
            .as_ref()
            .is_some_and(tokio_util::sync::CancellationToken::is_cancelled)
            || self.gate.as_ref().is_some_and(|gate| !gate.is_accepting())
    }
}

type ObserveRun = dyn Fn() -> Result<AgentRunObservation, String> + Send + Sync;
type ContinueRun =
    dyn Fn(AgentRunContinuation, AgentRunCallContext) -> Result<(), String> + Send + Sync;
type SteerRun = dyn Fn(u32, String) -> Result<(), String> + Send + Sync;
type CancelRun = dyn Fn() -> Result<(), String> + Send + Sync;
type CollectRun = dyn Fn() -> Result<Option<AgentRunOutcome>, String> + Send + Sync;
type WaitFuture = Pin<Box<dyn Future<Output = Result<(), String>> + Send>>;
type WaitRun = dyn Fn() -> WaitFuture + Send + Sync;

/// Owned by the activation; covers exactly one run.
pub struct AgentRun {
    id: String,
    observe: Arc<ObserveRun>,
    continue_run: Arc<ContinueRun>,
    steer: Arc<SteerRun>,
    cancel: Arc<CancelRun>,
    collect: Arc<CollectRun>,
    wait: Arc<WaitRun>,
}

impl std::fmt::Debug for AgentRun {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AgentRun")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl AgentRun {
    #[must_use]
    pub fn new<O, C, S, X, L, W, Fut>(
        id: impl Into<String>,
        observe: O,
        continue_run: C,
        steer: S,
        cancel: X,
        collect: L,
        wait: W,
    ) -> Self
    where
        O: Fn() -> Result<AgentRunObservation, String> + Send + Sync + 'static,
        C: Fn(AgentRunContinuation, AgentRunCallContext) -> Result<(), String>
            + Send
            + Sync
            + 'static,
        S: Fn(u32, String) -> Result<(), String> + Send + Sync + 'static,
        X: Fn() -> Result<(), String> + Send + Sync + 'static,
        L: Fn() -> Result<Option<AgentRunOutcome>, String> + Send + Sync + 'static,
        W: Fn() -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), String>> + Send + 'static,
    {
        Self {
            id: id.into(),
            observe: Arc::new(observe),
            continue_run: Arc::new(continue_run),
            steer: Arc::new(steer),
            cancel: Arc::new(cancel),
            collect: Arc::new(collect),
            wait: Arc::new(move || Box::pin(wait())),
        }
    }

    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    pub(crate) fn observe(&self) -> Result<AgentRunObservation, String> {
        (self.observe)()
    }

    pub(crate) fn continue_run(
        &self,
        request: AgentRunContinuation,
        context: AgentRunCallContext,
    ) -> Result<(), String> {
        (self.continue_run)(request, context)
    }

    pub(crate) fn steer(&self, attempt: u32, message: String) -> Result<(), String> {
        (self.steer)(attempt, message)
    }

    pub(crate) fn cancel(&self) -> Result<(), String> {
        (self.cancel)()
    }

    pub(crate) fn collect(&self) -> Result<Option<AgentRunOutcome>, String> {
        (self.collect)()
    }

    pub(crate) fn wait(
        &self,
    ) -> impl Future<Output = Result<AgentRunOutcome, String>> + Send + 'static + use<> {
        let completion = (self.wait)();
        let collect = self.collect.clone();
        async move {
            completion.await?;
            collect()?.ok_or_else(|| "Agent Runtime completed without an outcome".to_string())
        }
    }

    pub(crate) async fn shutdown(&self) -> Result<(), String> {
        let cancellation = self.cancel();
        let completion = (self.wait)().await;
        cancellation.and(completion)
    }
}

type ReadCapacity = dyn Fn() -> Result<AgentCapacitySnapshot, String> + Send + Sync;

type StartRun =
    dyn Fn(AgentRunRequest, AgentRunCallContext) -> Result<AgentRun, String> + Send + Sync;

#[derive(Clone)]
pub(crate) struct AgentRunService {
    start: Arc<StartRun>,
    capacity: Arc<ReadCapacity>,
}

impl AgentRunService {
    pub(crate) fn new<F, C>(start: F, capacity: C) -> Self
    where
        C: Fn() -> Result<AgentCapacitySnapshot, String> + Send + Sync + 'static,
        F: Fn(AgentRunRequest, AgentRunCallContext) -> Result<AgentRun, String>
            + Send
            + Sync
            + 'static,
    {
        Self {
            start: Arc::new(start),
            capacity: Arc::new(capacity),
        }
    }

    pub(crate) fn start(
        &self,
        request: AgentRunRequest,
        context: AgentRunCallContext,
    ) -> Result<AgentRun, String> {
        validate_call(&context)?;
        (self.start)(request, context)
    }

    pub(crate) fn capacity(
        &self,
        context: &AgentRunCallContext,
    ) -> Result<AgentCapacitySnapshot, String> {
        validate_call(context)?;
        (self.capacity)()
    }
}

fn validate_call(context: &AgentRunCallContext) -> Result<(), String> {
    if context.is_cancelled() {
        return Err("Agent Runtime operation is already cancelled".to_string());
    }
    if context
        .deadline
        .is_some_and(|deadline| tokio::time::Instant::now() >= deadline)
    {
        return Err("Agent Runtime operation deadline has expired".to_string());
    }
    Ok(())
}
