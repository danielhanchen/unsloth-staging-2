// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! A provider publishes one `BusEndpoint` per manifest service; provider changes reactivate its consumers.

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex, OnceLock},
};

use mimir_runtime::ServiceKey;

use super::{GuestInterceptor, GuestStore, agent_types, bindings, driver::Invocation};

use bindings::mimir::bus::bus as wit;

#[derive(Clone)]
pub(crate) struct BusEndpoint {
    interceptor: GuestInterceptor,
}

impl BusEndpoint {
    pub(super) const fn new(interceptor: GuestInterceptor) -> Self {
        Self { interceptor }
    }

    async fn call(
        &self,
        invocation: Invocation,
        service: String,
        method: String,
        input: agent_types::JsonValue,
    ) -> Result<agent_types::JsonValue, String> {
        let cancel = invocation.cancel.clone();
        let endpoint = self.interceptor.endpoint()?;
        let call = endpoint.call(invocation, move |bindings, accessor, context| {
            Box::pin(async move {
                bindings
                    .callbacks
                    .bus_provider()?
                    .call_handle(accessor, context, service, method, input)
                    .await
            })
        });
        tokio::select! {
            biased;
            () = cancel.cancelled() => Err("plugin service call cancelled".into()),
            result = call => result,
        }
    }
}

/// Names are interned: each distinct manifest name is leaked once.
pub(crate) fn service_key(name: &str) -> ServiceKey<BusEndpoint> {
    static NAMES: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    let mut names = NAMES
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let key = format!("plugin service {name}");
    let name = if let Some(name) = names.get(key.as_str()) {
        name
    } else {
        let name: &'static str = Box::leak(key.into_boxed_str());
        names.insert(name);
        name
    };
    ServiceKey::new(name)
}

pub(super) type BusEndpoints = Arc<HashMap<String, BusEndpoint>>;

impl wit::Host for GuestStore {}

impl wit::HostWithStore<GuestStore> for wasmtime::component::HasSelf<GuestStore> {
    async fn call(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        context: super::CallContext,
        service: String,
        method: String,
        input: agent_types::JsonValue,
    ) -> Result<agent_types::JsonValue, String> {
        let (endpoint, invocation) = accessor.with(|mut access| {
            let store = access.get();
            let (session_id, deadline, cancel) =
                store.call_context(&context)?.operation.forwarded();
            let endpoint = store.activation().bus.get(&service).cloned().ok_or_else(|| {
                format!(
                    "service {service} has no provider (declare it under [services] requires or optional)"
                )
            })?;
            Ok::<_, String>((
                endpoint,
                Invocation {
                    point: "bus",
                    session_id,
                    deadline,
                    cancel,
                    ..Default::default()
                },
            ))
        })?;
        endpoint.call(invocation, service, method, input).await
    }
}
