// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{GuestStore, Ordering, Resource, agent_types, host_model_runtime};

use super::bindings::mimir::model_configuration::model_configuration as configuration;

impl configuration::Host for GuestStore {
    fn list_native(&mut self) -> Result<Vec<configuration::NativeModelSettings>, String> {
        self.activation()
            .model_runtime
            .as_ref()
            .ok_or_else(|| "Model Runtime is unavailable".to_string())?
            .list_native()
    }
}

impl configuration::HostWithStore<GuestStore> for wasmtime::component::HasSelf<GuestStore> {
    async fn save_native(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        call_context: super::CallContext,
        provider_id: String,
        model_id: String,
        patch: super::bindings::mimir::json::types::JsonValue,
        remove: Vec<String>,
    ) -> Result<configuration::NativeModelSettings, String> {
        let (service, context) = accessor.with(|mut access| {
            let store = access.get();
            let operation = store.call_context(&call_context)?.operation.clone();
            let activation = store.activation();
            let service = activation
                .model_runtime
                .clone()
                .ok_or("Model Runtime is unavailable")?;
            let sequence = activation.next_operation.fetch_add(1, Ordering::Relaxed);
            let context = operation.model_call(
                &activation.activation_id,
                sequence,
                tokio_util::sync::CancellationToken::new(),
            );
            Ok::<_, String>((service, context))
        })?;
        service
            .save_native(provider_id, model_id, patch, remove, context)
            .await
    }
}

impl host_model_runtime::Host for GuestStore {
    fn catalog(&mut self) -> Vec<host_model_runtime::Model> {
        self.activation()
            .model_runtime
            .as_ref()
            .map(super::super::model_runtime::ModelRuntimeService::catalog)
            .unwrap_or_default()
    }
}

impl host_model_runtime::HostWithStore<GuestStore> for wasmtime::component::HasSelf<GuestStore> {
    fn infer(
        mut access: wasmtime::component::Access<GuestStore>,
        call_context: super::CallContext,
        request: agent_types::ModelRequest,
    ) -> Result<host_model_runtime::Response, host_model_runtime::InferError> {
        use host_model_runtime::InferError;
        let store = access.get();
        store
            .dropped_model_inferences
            .retain(|inference| !inference.is_finished());

        let operation = store
            .call_context(&call_context)
            .map_err(InferError::Invalid)?
            .operation
            .clone();
        let activation = store.activation().clone();
        let service = activation
            .model_runtime
            .as_ref()
            .ok_or_else(|| InferError::Failed("Model Runtime is unavailable".into()))?;
        let sequence = activation.next_operation.fetch_add(1, Ordering::Relaxed);
        let cancellation = tokio_util::sync::CancellationToken::default();
        let context = operation.model_call(&activation.activation_id, sequence, cancellation);
        let mut inference = service.infer(request, context, &activation.runtime)?;
        let rep = store.next_model_inference_rep;
        store.next_model_inference_rep =
            store
                .next_model_inference_rep
                .checked_add(1)
                .ok_or_else(|| {
                    InferError::Failed("Model Runtime inference identity exhausted".into())
                })?;
        let events = inference.take_events();
        let completion = inference.completion();
        store.model_inferences.insert(rep, inference);
        let events = wasmtime::component::StreamReader::new(
            &mut access,
            super::stream::Events(events, &mimir_types::metrics::PLUGIN_MODEL_EVENTS),
        )
        .map_err(|error| InferError::Failed(error.to_string()))?;
        let completion = wasmtime::component::FutureReader::new(&mut access, async move {
            Ok::<_, wasmtime::Error>(completion.await)
        })
        .map_err(|error| InferError::Failed(error.to_string()))?;
        Ok(host_model_runtime::Response {
            inference: Resource::new_own(rep),
            events,
            completion,
        })
    }
}

impl host_model_runtime::HostInference for GuestStore {
    fn cancel(&mut self, inference: Resource<host_model_runtime::Inference>) {
        if let Some(inference) = self.model_inferences.get(&inference.rep()) {
            inference.cancel();
        }
    }

    fn drop(&mut self, inference: Resource<host_model_runtime::Inference>) -> wasmtime::Result<()> {
        let inference = self
            .model_inferences
            .remove(&inference.rep())
            .ok_or_else(|| wasmtime::Error::msg("unknown Model Runtime inference resource"))?;
        inference.cancel();
        self.dropped_model_inferences.push(inference);
        Ok(())
    }
}
