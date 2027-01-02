// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{
    Arc, CallContext, GuestBindings, GuestInstance, GuestModelStreamNext, GuestStore,
    GuestToolExecutionNext, MountFailure, Ordering,
};
use std::{future::Future, pin::Pin};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot, watch};
use tokio_util::sync::CancellationToken;
use wasmtime::component::{Accessor, AccessorTask};

/// Covers the slowest synchronous host call, during which a guest cannot observe cancellation.
const CANCELLATION_GRACE: super::Duration = super::Duration::from_secs(10);

pub(super) type CallFuture<'a, T> = Pin<Box<dyn Future<Output = wasmtime::Result<T>> + Send + 'a>>;
type Action = Box<
    dyn for<'a> FnOnce(
            &'a GuestBindings,
            &'a Accessor<GuestStore>,
            CallContext,
        ) -> CallFuture<'a, ()>
        + Send,
>;

#[derive(Clone)]
pub(super) struct Endpoint {
    sender: mpsc::UnboundedSender<Call>,
    admission: Arc<Semaphore>,
    gate: Option<mimir_runtime::UseGate>,
    terminal: watch::Receiver<Option<Result<(), String>>>,
}

pub(super) struct Driver {
    pub(super) endpoint: Endpoint,
    stop: CancellationToken,
    task: tokio::task::JoinHandle<Vec<String>>,
}

#[derive(Default)]
pub(super) struct Invocation {
    pub(super) command_generation: Option<u64>,
    pub(super) command_id: Option<Arc<str>>,
    pub(super) session_id: Option<Arc<str>>,
    pub(super) point: &'static str,
    pub(super) model_next: Option<GuestModelStreamNext>,
    pub(super) tool_next: Option<GuestToolExecutionNext>,
    pub(super) tool_context: Option<mimir_tools::ToolContext>,

    pub(super) tool_generation: Option<mimir_tools::ToolGeneration>,
    pub(super) deadline: Option<tokio::time::Instant>,
    pub(super) cancel: CancellationToken,
}

struct Call {
    _use: Option<mimir_runtime::UseLease>,
    _admission: OwnedSemaphorePermit,
    invocation: Invocation,
    action: Action,
}

struct Task {
    call: Call,
    bindings: Arc<GuestBindings>,
    failure: MountFailure,
    stop: CancellationToken,
}

impl Driver {
    pub(super) fn start(mut instance: GuestInstance, failure: MountFailure) -> Self {
        let (sender, mut receiver) = mpsc::unbounded_channel::<Call>();
        let admission = Arc::new(Semaphore::new(super::GUEST_ACTOR_QUEUE_CAPACITY));
        let (completed, terminal) = watch::channel(None);
        let stop = CancellationToken::new();
        let stopped = stop.clone();
        let bindings = instance.bindings.clone();
        let gate = instance.store.data().activation().gate.clone();
        let endpoint_gate = gate.clone();
        let task = tokio::spawn(async move {
            // Cancel around `run_concurrent`: a guest holding the store can stall selects in an `AccessorTask`.
            let execution = tokio::select! {
                biased;
                () = stopped.cancelled() => Ok(Ok(())),
                () = gate.closed() => Ok(Ok(())),
                result = instance.store.run_concurrent(async |accessor| -> wasmtime::Result<()> {
                    while let Some(call) = receiver.recv().await {
                        accessor.spawn(Task { call, bindings: bindings.clone(), failure: failure.clone(), stop: stopped.clone() })?;
                    }
                    Ok(())
                }) => result,
            };
            let outcome = execution
                .and_then(|result| result)
                .map_err(|error| format!("guest execution failed: {error:#}"));
            if let Err(error) = &outcome {
                failure.report("execution", error.clone());
            }
            completed.send_replace(Some(outcome));
            Self::recover(instance, receiver).await
        });
        Self {
            endpoint: Endpoint {
                sender,
                admission,
                gate: Some(endpoint_gate),
                terminal,
            },
            stop,
            task,
        }
    }

    async fn recover(
        mut instance: GuestInstance,
        receiver: mpsc::UnboundedReceiver<Call>,
    ) -> Vec<String> {
        let store = instance.store.data_mut();
        let mut services = std::mem::take(&mut store.dropped_services);
        services.extend(store.services.drain().map(|(_, service)| service));
        let inferences = store.take_model_inferences();
        let operations = store.take_mcp_operations();
        let usage_queries = std::mem::take(&mut store.usage_queries);
        for (cancellation, _) in &usage_queries {
            cancellation.cancel();
        }
        let runs = store.take_agent_runs();
        let processes = store.take_processes();
        // Activation recovery awaits these with the guest's other retirements.
        for (_, attachment) in store.mcp_attachments.drain() {
            store
                .retirements
                .spawn(async move { attachment.close().await.map_err(|error| error.message()) });
        }
        for (_, session) in store.session_handles.drain() {
            if let super::store::SessionHandle::Open(session) = session {
                store.retirements.spawn(session.release());
            }
        }
        let mut errors = Vec::new();
        for process in &processes {
            if let Err(error) = process.cancel() {
                errors.push(format!("process cancellation failed: {error:?}"));
            }
        }
        let (inputs, outputs) = store.host_system.take_io();
        #[cfg(windows)]
        let frontend_workers = store.host_system.take_frontend_workers();
        // Drop guest tasks and their gate leases before awaiting recovery.
        drop(instance);
        drop(receiver);
        for (_, query) in usage_queries {
            if let Err(error) = query.await {
                errors.push(format!("usage query cleanup failed: {error}"));
            }
        }
        for mut input in inputs {
            input.cancel().await;
        }
        for mut output in outputs {
            output.cancel().await;
        }
        #[cfg(windows)]
        if let Some(workers) = frontend_workers
            && let Err(error) = workers.shutdown().await
        {
            errors.push(format!("frontend stdio cleanup failed: {error}"));
        }
        for service in services {
            service.shutdown().await;
        }
        for inference in inferences {
            inference.shutdown().await;
        }
        for operation in operations {
            operation.shutdown().await;
        }
        for run in runs {
            if let Err(error) = run.shutdown().await {
                errors.push(error);
            }
        }
        for process in processes {
            if let Err(error) = process.shutdown().await {
                errors.push(format!("process cleanup failed: {error:?}"));
            }
        }
        errors
    }

    pub(super) async fn stop(self) -> Vec<String> {
        self.stop.cancel();
        self.task
            .await
            .unwrap_or_else(|error| vec![format!("guest execution task failed: {error}")])
    }
}

impl Endpoint {
    pub(super) async fn call<T, F>(
        &self,
        mut invocation: Invocation,
        action: F,
    ) -> Result<T, String>
    where
        T: Send + 'static,
        F: for<'a> FnOnce(
                &'a GuestBindings,
                &'a Accessor<GuestStore>,
                CallContext,
            ) -> CallFuture<'a, Result<T, String>>
            + Send
            + 'static,
    {
        invocation.deadline = invocation.deadline.or_else(|| {
            invocation
                .tool_context
                .as_ref()
                .and_then(|context| context.invocation_deadline)
                .map(mimir_tools::InvocationDeadline::instant)
        });
        let point = invocation.point;
        let deadline = invocation.deadline;
        let (reply, result) = oneshot::channel();
        let cancel = invocation.cancel.clone();
        let cancel_on_drop = cancel.clone().drop_guard();
        let receive = async {
            let use_lease = self
                .gate
                .as_ref()
                .map(mimir_runtime::UseGate::acquire)
                .transpose()
                .map_err(|_| "guest activation is not accepting work".to_string())?;
            let admission = tokio::select! {
                biased;
                () = cancel.cancelled() => return Err(format!("guest {point} cancelled")),
                permit = self.admission.clone().acquire_owned() => permit.map_err(|_| "guest activation has retired".to_string())?,
            };
            let call = Call {
                _use: use_lease,
                _admission: admission,
                invocation,
                action: Box::new(move |bindings, accessor, context| {
                    Box::pin(async move {
                        match action(bindings, accessor, context).await {
                            Ok(value) => {
                                let _ = reply.send(value);
                                Ok(())
                            }
                            Err(error) => {
                                let _ =
                                    reply.send(Err(format!("guest {point} trapped: {error:#}")));
                                Err(error)
                            }
                        }
                    })
                }),
            };
            self.sender
                .send(call)
                .map_err(|_| "guest activation has retired".to_string())?;
            if let Ok(result) = result.await {
                result
            } else {
                let mut terminal = self.terminal.clone();
                let ended = tokio::select! {
                    () = cancel.cancelled() => return Err(format!("guest {point} cancelled")),
                    ended = terminal.wait_for(Option::is_some) => ended,
                };
                Err(ended
                    .ok()
                    .and_then(|value| {
                        value
                            .as_ref()
                            .and_then(|result| result.as_ref().err())
                            .cloned()
                    })
                    .unwrap_or_else(|| format!("guest {point} cancelled or retired")))
            }
        };
        let response = match deadline {
            Some(deadline) => tokio::time::timeout_at(deadline, receive)
                .await
                .map_err(|_| format!("guest {point} deadline reached"))?,
            None => receive.await,
        };
        cancel_on_drop.disarm();
        response
    }
}

impl AccessorTask<GuestStore> for Task {
    async fn run(self, accessor: &Accessor<GuestStore>) -> wasmtime::Result<()> {
        let Self {
            call,
            bindings,
            failure,
            stop,
        } = self;
        let Call {
            _use,
            _admission,
            invocation: call,
            action,
        } = call;
        let activation = accessor.with(|mut access| access.get().activation().clone());
        let point = call.point;
        if call.cancel.is_cancelled() {
            return Ok(());
        }
        let Ok(_lease) = activation.gate.acquire() else {
            return Ok(());
        };
        let cancelled = CancellationToken::new();
        let deadline = call.deadline;
        let operation = activation.context.call(
            point,
            activation.next_operation.fetch_add(1, Ordering::Relaxed),
            call.tool_context
                .as_ref()
                .and_then(|context| context.tool_call_id.as_deref()),
            cancelled.clone(),
            deadline,
        );
        let operation = if call.command_generation.is_some() || call.session_id.is_some() {
            operation.with_command(call.session_id, call.command_id)
        } else {
            operation
        };
        let context = accessor.with(|mut access| {
            access.get().begin_call(
                operation,
                call.tool_context.clone(),
                call.tool_generation,
                call.model_next,
                call.tool_next,
                call.command_generation,
            )
        });
        let rep = context.rep();
        let completed = CancellationToken::new();
        let completion_guard = completed.clone().drop_guard();
        let watchdog_failure = failure.clone();
        // Dropping the host future cannot cancel a guest task, and a spinning guest could starve an in-store deadline.
        tokio::spawn(async move {
            let deadline_expired = async {
                match deadline {
                    Some(deadline) => tokio::time::sleep_until(deadline).await,
                    None => std::future::pending().await,
                }
            };
            let tool_cancelled = async {
                match &call.tool_context {
                    Some(context) => context.cancel_token.cancelled().await,
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                biased;
                () = completed.cancelled() => return,
                () = call.cancel.cancelled() => {},
                () = deadline_expired => {},
                () = tool_cancelled => {},
            }
            cancelled.cancel();
            tokio::select! {
                biased;
                () = completed.cancelled() => {},
                () = tokio::time::sleep(CANCELLATION_GRACE) => {
                    let grace = CANCELLATION_GRACE.as_secs();
                    let message = format!("guest {point} did not return {grace} s after cancellation");
                    watchdog_failure.report(point, message);
                    stop.cancel();
                },
            }
        });
        let outcome = action(&bindings, accessor, context).await;
        drop(completion_guard);
        accessor.with(|mut access| access.get().finish_call(rep));
        if let Err(error) = outcome {
            failure.report(point, format!("guest {point} trapped: {error:#}"));
        }
        Ok(())
    }
}
