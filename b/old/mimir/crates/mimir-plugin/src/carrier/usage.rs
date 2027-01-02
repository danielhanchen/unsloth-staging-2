// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{GuestStore, bindings};

use bindings::mimir::usage::aggregate_usage as wit;

impl wit::Host for GuestStore {}

impl wit::HostWithStore<GuestStore> for wasmtime::component::HasSelf<GuestStore> {
    async fn query(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        request: wit::QueryRequest,
    ) -> Result<wit::Snapshot, String> {
        let (response, _cancel_on_drop) = accessor.with(|mut access| {
            let store = access.get();
            let service = store
                .activation()
                .usage_query
                .clone()
                .ok_or_else(|| "Usage query service unavailable".to_string())?;
            let plugin_id = store.plugin_id.clone();
            let cancellation = tokio_util::sync::CancellationToken::new();
            let cancel_on_drop = cancellation.clone().drop_guard();
            let (sender, response) = tokio::sync::oneshot::channel();
            let task_cancellation = cancellation.clone();
            let task = tokio::spawn(async move {
                let result = service.query(plugin_id, request, task_cancellation).await;
                let _ = sender.send(result);
            });
            // The activation retains the worker's join until it settles.
            store.usage_queries.retain(|(_, task)| !task.is_finished());
            store.usage_queries.push((cancellation, task));
            Ok::<_, String>((response, cancel_on_drop))
        })?;
        response
            .await
            .map_err(|error| format!("Usage query task failed: {error}"))?
    }
}
