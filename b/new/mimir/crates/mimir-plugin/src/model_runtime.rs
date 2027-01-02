// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{future::Future, pin::Pin, sync::Arc};

use mimir_runtime::{ServiceKey, UseGate};
use tokio::sync::{mpsc, watch};
use tokio_util::sync::CancellationToken;

use crate::agent_types::{ModelRequest, ModelStreamEvent, ProviderFailure, StopReason};

use crate::operation_runtime::{self, Operation, OperationStop};

pub const MODEL_RUNTIME_SERVICE: ServiceKey<ModelRuntimeService> =
    ServiceKey::new("mimir.model-runtime");

pub const MODEL_RUNTIME_STREAM_CAPACITY: usize = 64;

pub(crate) use crate::carrier::bindings::mimir::model::model_runtime::Outcome as ModelOutcome;
pub use crate::carrier::bindings::mimir::model::model_runtime::{
    Capabilities as ModelCapabilities, InferError, Model as ModelDescriptor,
    Terminal as ModelTerminal,
};

#[derive(Clone)]
pub struct ModelCallContext {
    pub plugin_id: String,
    pub activation_id: String,
    pub operation_id: String,
    pub deadline: Option<tokio::time::Instant>,
    pub cancellation: CancellationToken,
    pub(crate) parent_cancelled: Option<tokio_util::sync::CancellationToken>,
    pub(crate) gate: Option<UseGate>,
}

impl ModelCallContext {
    fn is_cancelled(&self) -> bool {
        operation_runtime::is_cancelled(
            &self.cancellation,
            self.parent_cancelled.as_ref(),
            self.gate.as_ref(),
        )
    }

    async fn cancelled(&self) {
        operation_runtime::cancelled(
            &self.cancellation,
            self.parent_cancelled.as_ref(),
            self.gate.as_ref(),
        )
        .await;
    }
}

type NextModelEvent =
    Box<dyn FnMut() -> Pin<Box<dyn Future<Output = Option<ModelStreamEvent>> + Send>> + Send>;
type CleanupModelStream = Box<dyn FnOnce() -> Pin<Box<dyn Future<Output = ()> + Send>> + Send>;

pub struct ModelEventStream {
    next: NextModelEvent,
    cleanup: Option<CleanupModelStream>,
}

impl ModelEventStream {
    /// Sources that need awaited retirement must attach cleanup with `with_cleanup`.
    #[must_use]
    pub fn new<F, Fut>(mut next: F) -> Self
    where
        F: FnMut() -> Fut + Send + 'static,
        Fut: Future<Output = Option<ModelStreamEvent>> + Send + 'static,
    {
        Self {
            next: Box::new(move || Box::pin(next())),
            cleanup: None,
        }
    }

    /// Cleanup is awaited even after cancellation or a deadline; it must cancel and settle source work.
    #[must_use]
    pub fn with_cleanup<C, Cleanup>(mut self, cleanup: C) -> Self
    where
        C: FnOnce() -> Cleanup + Send + 'static,
        Cleanup: Future<Output = ()> + Send + 'static,
    {
        self.cleanup = Some(Box::new(move || Box::pin(cleanup())));
        self
    }

    async fn settle(&mut self) {
        if let Some(cleanup) = self.cleanup.take() {
            cleanup().await;
        }
    }

    async fn next(&mut self) -> Option<ModelStreamEvent> {
        (self.next)().await
    }
}

type StartFuture = Pin<Box<dyn Future<Output = Result<ModelEventStream, ProviderFailure>> + Send>>;
type StartInference = dyn Fn(ModelRequest, ModelCallContext) -> StartFuture + Send + Sync + 'static;

type ModelCatalog = dyn Fn() -> Vec<ModelDescriptor> + Send + Sync + 'static;
pub use crate::carrier::bindings::mimir::json::types::JsonValue as ModelSettingsJson;
pub use crate::carrier::bindings::mimir::model_configuration::model_configuration::NativeModelSettings;
type NativeSettingsList = dyn Fn() -> Result<Vec<NativeModelSettings>, String> + Send + Sync;
type SaveSettingsFuture = Pin<Box<dyn Future<Output = Result<NativeModelSettings, String>> + Send>>;
type NativeSettingsSave = dyn Fn(String, String, ModelSettingsJson, Vec<String>, ModelCallContext) -> SaveSettingsFuture
    + Send
    + Sync;

#[derive(Clone)]
struct NativeConfiguration {
    list: Arc<NativeSettingsList>,
    save: Arc<NativeSettingsSave>,
}

#[derive(Clone)]
pub struct ModelRuntimeService {
    catalog: Arc<ModelCatalog>,
    start: Arc<StartInference>,
    native_configuration: Option<NativeConfiguration>,
}

impl std::fmt::Debug for ModelRuntimeService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ModelRuntimeService")
            .field("models", &self.catalog().len())
            .finish_non_exhaustive()
    }
}

impl ModelRuntimeService {
    #[must_use]
    pub fn new<F, Fut>(catalog: Vec<ModelDescriptor>, start: F) -> Self
    where
        F: Fn(ModelRequest, ModelCallContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ModelEventStream, ProviderFailure>> + Send + 'static,
    {
        Self::dynamic(move || catalog.clone(), start)
    }

    #[must_use]
    pub fn dynamic<C, F, Fut>(catalog: C, start: F) -> Self
    where
        C: Fn() -> Vec<ModelDescriptor> + Send + Sync + 'static,
        F: Fn(ModelRequest, ModelCallContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ModelEventStream, ProviderFailure>> + Send + 'static,
    {
        Self {
            catalog: Arc::new(catalog),
            start: Arc::new(move |request, context| Box::pin(start(request, context))),
            native_configuration: None,
        }
    }

    #[must_use]
    pub fn with_native_configuration<L, S, Fut>(mut self, list: L, save: S) -> Self
    where
        L: Fn() -> Result<Vec<NativeModelSettings>, String> + Send + Sync + 'static,
        S: Fn(String, String, ModelSettingsJson, Vec<String>, ModelCallContext) -> Fut
            + Send
            + Sync
            + 'static,
        Fut: Future<Output = Result<NativeModelSettings, String>> + Send + 'static,
    {
        self.native_configuration = Some(NativeConfiguration {
            list: Arc::new(list),
            save: Arc::new(move |provider, model, patch, remove, context| {
                Box::pin(save(provider, model, patch, remove, context))
            }),
        });
        self
    }

    pub fn list_native(&self) -> Result<Vec<NativeModelSettings>, String> {
        let configuration = self
            .native_configuration
            .as_ref()
            .ok_or("native model configuration is unavailable")?;
        (configuration.list)()
    }

    /// Awaits the host's configuration update after persisting; cancellation errors arise only before admission.
    pub async fn save_native(
        &self,
        provider: String,
        model: String,
        patch: ModelSettingsJson,
        remove: Vec<String>,
        context: ModelCallContext,
    ) -> Result<NativeModelSettings, String> {
        if context.is_cancelled()
            || context
                .deadline
                .is_some_and(|deadline| tokio::time::Instant::now() >= deadline)
        {
            return Err("model settings operation was cancelled or expired".into());
        }
        let configuration = self
            .native_configuration
            .as_ref()
            .ok_or("native model configuration is unavailable")?;
        (configuration.save)(provider, model, patch, remove, context).await
    }

    /// Panics if the provider lock was poisoned.
    #[must_use]
    pub fn catalog(&self) -> Vec<ModelDescriptor> {
        (self.catalog)()
    }
    pub(crate) fn infer(
        &self,
        request: ModelRequest,
        context: ModelCallContext,
        runtime: &tokio::runtime::Handle,
    ) -> Result<ModelInference, InferError> {
        if !(self.catalog)()
            .iter()
            .any(|model| model.id == request.model)
        {
            return Err(InferError::UnknownModel);
        }
        let start = Arc::clone(&self.start);
        if context
            .deadline
            .is_some_and(|deadline| tokio::time::Instant::now() >= deadline)
        {
            return Err(InferError::Deadline);
        }

        if context.is_cancelled() {
            return Err(InferError::Cancelled);
        }
        let (events, receiver) = mpsc::channel(MODEL_RUNTIME_STREAM_CAPACITY);
        let (finished, completion) = watch::channel(None);
        let inference = ModelInference {
            events: Some(receiver),
            transferred: "inference stream transferred exactly once",
            cancellation: context.cancellation.clone(),
            completion,
            closed: ModelOutcome {
                terminal: ModelTerminal::Cancelled,
                usage: None,
            },
        };
        runtime.spawn(run_inference(
            context.clone(),
            async move { start(request, context).await },
            events,
            finished,
        ));
        Ok(inference)
    }
}

pub(crate) type ModelInference = Operation<ModelStreamEvent, ModelOutcome>;

async fn run_inference(
    context: ModelCallContext,
    start: impl Future<Output = Result<ModelEventStream, ProviderFailure>> + Send,
    events: mpsc::Sender<ModelStreamEvent>,
    finished: watch::Sender<Option<ModelOutcome>>,
) {
    let mut usage = None;
    let mut stream = None;
    let terminal = async {
        tokio::pin!(start);
        match select_with_context(&context, &mut start).await {
            Ok(result) => stream = Some(result?),
            Err(outcome) => {
                // Acquisition may already own provider resources, so signal it and join rather than drop its future.
                context.cancellation.cancel();
                if let Ok(acquired) = start.await {
                    stream = Some(acquired);
                }
                return Err(outcome);
            }
        }
        let stream = stream.as_mut().expect("stream just initialized");
        let mut stop_reason = StopReason::EndTurn;
        loop {
            let Some(event) = (match select_with_context(&context, stream.next()).await? {
                Some(event) => sanitize_event(event),
                None => return Ok(ModelTerminal::End(stop_reason)),
            }) else {
                continue;
            };
            match &event {
                ModelStreamEvent::MessageDelta(delta) => {
                    if let Some(reason) = delta.stop_reason {
                        stop_reason = reason;
                    }
                    if let Some(value) = &delta.usage {
                        usage = Some(value.clone());
                    }
                }
                ModelStreamEvent::Error(failure) => {
                    return Ok(ModelTerminal::Failed(failure.clone()));
                }
                _ => {}
            }
            // MessageStop is progress only; the source must settle before completion is final.
            let _ = select_with_context(&context, events.send(event)).await?;
        }
    }
    .await;
    let terminal = match terminal {
        Ok(terminal) => terminal,
        Err(ContextOutcome::Cancelled) => ModelTerminal::Cancelled,
        Err(ContextOutcome::Deadline) => ModelTerminal::Deadline,
        Err(ContextOutcome::Failed(failure)) => ModelTerminal::Failed(failure),
    };
    if !matches!(terminal, ModelTerminal::End(_)) {
        context.cancellation.cancel();
    }
    if let Some(mut stream) = stream {
        stream.settle().await;
    }
    finished.send_replace(Some(ModelOutcome {
        terminal: sanitize_terminal(terminal),
        usage,
    }));
}

enum ContextOutcome {
    Cancelled,
    Deadline,
    Failed(ProviderFailure),
}

impl From<ProviderFailure> for ContextOutcome {
    fn from(failure: ProviderFailure) -> Self {
        Self::Failed(failure)
    }
}

impl From<OperationStop> for ContextOutcome {
    fn from(stop: OperationStop) -> Self {
        match stop {
            OperationStop::Cancelled => Self::Cancelled,
            OperationStop::Deadline => Self::Deadline,
        }
    }
}

async fn select_with_context<T>(
    context: &ModelCallContext,
    future: impl Future<Output = T>,
) -> Result<T, ContextOutcome> {
    operation_runtime::select(context.deadline, context.cancelled(), future)
        .await
        .map_err(Into::into)
}
fn sanitize_terminal(terminal: ModelTerminal) -> ModelTerminal {
    match terminal {
        ModelTerminal::Failed(failure) => ModelTerminal::Failed(sanitize_failure(failure)),
        terminal => terminal,
    }
}

fn sanitize_event(event: ModelStreamEvent) -> Option<ModelStreamEvent> {
    match event {
        ModelStreamEvent::MessageDelta(mut delta) => {
            if let Some(usage) = &mut delta.usage {
                usage.provider_usage = crate::agent_types::JsonValue {
                    root: 0,
                    nodes: vec![crate::json_types::JsonNode::Null],
                };
            }
            Some(ModelStreamEvent::MessageDelta(delta))
        }
        ModelStreamEvent::ContentBlockStart(mut block) => {
            block.provider_data = crate::agent_types::JsonValue {
                root: 0,
                nodes: vec![crate::json_types::JsonNode::Null],
            };
            Some(ModelStreamEvent::ContentBlockStart(block))
        }
        ModelStreamEvent::ThinkingSignatureDelta(_) => None,
        ModelStreamEvent::Error(failure) => {
            Some(ModelStreamEvent::Error(sanitize_failure(failure)))
        }
        event => Some(event),
    }
}

fn sanitize_failure(mut failure: ProviderFailure) -> ProviderFailure {
    failure.message = match failure.kind {
        crate::agent_types::ProviderFailureKind::Retryable => "provider request temporarily failed",
        crate::agent_types::ProviderFailureKind::ContextOverflow => "model context window exceeded",
        crate::agent_types::ProviderFailureKind::Fatal => "provider request failed",
    }
    .to_string();
    failure
}
