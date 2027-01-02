// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{CallContext, GuestStore, Resource, bindings};
use bindings::mimir::{plugin_core::plugin_runtime as wit, services::plugin_services};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use wasmtime::component::{Accessor, HasSelf};

impl plugin_services::Host for GuestStore {
    fn start_service(
        &mut self,
        name: String,
        input: super::agent_types::JsonValue,
    ) -> Result<Resource<plugin_services::Service>, String> {
        if !self
            .callback_exports
            .contains("mimir:services/service-handler@2.0.0")
        {
            return Err("start-service requires a service-handler export".into());
        }
        let activation = self.activation().clone();
        let endpoint = activation.interceptor().endpoint()?;
        let rep = self.next_service_rep;
        self.next_service_rep = rep.checked_add(1).ok_or("service identity exhausted")?;
        self.dropped_services
            .retain(|service| service.completion.borrow().is_none());
        let cancel = CancellationToken::new();
        let cancelled = cancel.clone();
        let (finished, completion) = watch::channel(None);
        let work = ServiceWork::new(activation.service_work.clone());
        tokio::spawn(async move {
            let _work = work;
            let published = activation.published.notified();
            if !activation.publication.load(super::Ordering::Acquire) {
                tokio::select! {
                    biased;
                    () = cancelled.cancelled() => {
                        finished.send_replace(Some(ServiceOutcome::Stopped));
                        return;
                    },
                    () = activation.gate.closed() => {
                        finished.send_replace(Some(ServiceOutcome::Stopped));
                        return;
                    },
                    () = published => {},
                }
            }
            let result = endpoint
                .call(
                    super::driver::Invocation {
                        point: "service",
                        cancel: cancelled.clone(),
                        ..Default::default()
                    },
                    move |bindings, accessor, context| {
                        Box::pin(async move {
                            bindings
                                .callbacks
                                .service()?
                                .call_run(accessor, context, name, input)
                                .await
                        })
                    },
                )
                .await;
            let outcome = if cancelled.is_cancelled() || !activation.gate.is_accepting() {
                ServiceOutcome::Stopped
            } else {
                ServiceOutcome::Completed(result)
            };
            finished.send_replace(Some(outcome));
        });
        self.services
            .insert(rep, OwnedService { cancel, completion });
        Ok(Resource::new_own(rep))
    }
}

impl wit::Host for GuestStore {
    fn configuration(&mut self) -> String {
        self.configuration.clone()
    }

    fn capabilities(&mut self) -> Vec<wit::Capability> {
        let activation = self.activation();
        [
            (activation.tui_broker.is_some(), wit::Capability::Tui),
            (
                activation.tool_catalog.is_some(),
                wit::Capability::ToolCatalog,
            ),
            (
                activation.agent_runtime.is_some(),
                wit::Capability::AgentRuntime,
            ),
            (
                activation.model_runtime.is_some(),
                wit::Capability::ModelRuntime,
            ),
            (
                activation.provider_catalog.is_some(),
                wit::Capability::ProviderCatalog,
            ),
            (
                activation.mcp_runtime.is_some(),
                wit::Capability::McpRuntime,
            ),
            (
                activation.prompt_context.is_some(),
                wit::Capability::PromptContext,
            ),
            (
                activation.human_commands.is_some(),
                wit::Capability::HumanCommands,
            ),
            (
                activation.usage_query.is_some(),
                wit::Capability::UsageQuery,
            ),
        ]
        .into_iter()
        .filter_map(|(available, capability)| available.then_some(capability))
        .collect()
    }
}

impl wit::HostCallContext for GuestStore {
    fn snapshot(&mut self, context: CallContext) -> Result<wit::Operation, String> {
        let snapshot = self.call_context(&context)?.operation.snapshot();
        Ok(wit::Operation {
            frontend: match snapshot.frontend {
                crate::Frontend::Tui => wit::Frontend::Tui,
                crate::Frontend::Headless => wit::Frontend::Headless,
            },
            session_id: snapshot.session_id,
            workspace_id: snapshot.workspace_id,
            operation_id: snapshot.operation_id,
            deadline_remaining_ms: snapshot.deadline_remaining_ms,
            cancelled: snapshot.cancelled,
        })
    }

    fn is_cancelled(&mut self, context: CallContext) -> bool {
        self.call_context(&context)
            .map_or(true, |context| context.operation.is_cancelled())
    }

    fn emit_diagnostic(
        &mut self,
        context: CallContext,
        severity: wit::Severity,
        code: String,
        message: String,
    ) -> Result<(), String> {
        let severity = match severity {
            wit::Severity::Info => crate::DiagnosticSeverity::Info,
            wit::Severity::Warning => crate::DiagnosticSeverity::Warning,
            wit::Severity::Error => crate::DiagnosticSeverity::Error,
        };
        let context = &self.call_context(&context)?.operation;
        self.activation()
            .diagnostics
            .as_ref()
            .ok_or_else(|| "Plugin Runtime diagnostics are unavailable".to_string())?
            .emit(context, severity, code, message);
        Ok(())
    }

    fn drop(&mut self, context: CallContext) -> wasmtime::Result<()> {
        self.finish_call(context.rep());
        Ok(())
    }
}

impl wit::HostCallContextWithStore<GuestStore> for HasSelf<GuestStore> {
    async fn cancelled(accessor: &Accessor<GuestStore>, context: CallContext) {
        let operation = accessor.with(|mut access| {
            access
                .get()
                .call_context(&context)
                .map(|context| context.operation.clone())
                .ok()
        });
        if let Some(operation) = operation {
            operation.cancelled().await;
        }
    }
}

#[derive(Clone)]
pub(super) enum ServiceOutcome {
    Completed(Result<(), String>),
    Stopped,
}

pub(super) struct OwnedService {
    cancel: CancellationToken,
    pub(super) completion: watch::Receiver<Option<ServiceOutcome>>,
}

impl OwnedService {
    fn completion(&self) -> impl Future<Output = ServiceOutcome> + Send + 'static + use<> {
        let mut completion = self.completion.clone();
        async move {
            loop {
                if let Some(outcome) = completion.borrow_and_update().clone() {
                    return outcome;
                }
                if completion.changed().await.is_err() {
                    return ServiceOutcome::Stopped;
                }
            }
        }
    }

    pub(super) async fn shutdown(&self) {
        self.cancel.cancel();
        self.completion().await;
    }
}

impl Drop for OwnedService {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

struct ServiceWork(watch::Sender<usize>);
impl ServiceWork {
    fn new(work: watch::Sender<usize>) -> Self {
        work.send_modify(|active| *active += 1);
        Self(work)
    }
}
impl Drop for ServiceWork {
    fn drop(&mut self) {
        self.0.send_modify(|active| *active -= 1);
    }
}

impl plugin_services::HostService for GuestStore {
    fn drop(&mut self, service: Resource<plugin_services::Service>) -> wasmtime::Result<()> {
        if let Some(service) = self.services.remove(&service.rep()) {
            service.cancel.cancel();
            self.dropped_services.push(service);
        }
        Ok(())
    }
}

impl plugin_services::HostServiceWithStore<GuestStore> for HasSelf<GuestStore> {
    async fn wait(
        accessor: &Accessor<GuestStore>,
        service: Resource<plugin_services::Service>,
    ) -> Result<(), String> {
        let completion = accessor.with(|mut access| {
            access
                .get()
                .services
                .get(&service.rep())
                .map(OwnedService::completion)
                .ok_or_else(|| "unknown service resource".to_string())
        })?;
        match completion.await {
            ServiceOutcome::Completed(result) => result,
            ServiceOutcome::Stopped => Err("service stopped".into()),
        }
    }

    async fn stop(
        accessor: &Accessor<GuestStore>,
        service: Resource<plugin_services::Service>,
    ) -> Result<(), String> {
        let completion = accessor.with(|mut access| {
            let service = access
                .get()
                .services
                .get(&service.rep())
                .ok_or_else(|| "unknown service resource".to_string())?;
            service.cancel.cancel();
            Ok::<_, String>(service.completion())
        })?;
        match completion.await {
            ServiceOutcome::Completed(result) => result,
            ServiceOutcome::Stopped => Ok(()),
        }
    }
}
