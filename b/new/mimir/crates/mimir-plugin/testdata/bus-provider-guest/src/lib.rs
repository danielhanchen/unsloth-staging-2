// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#![allow(
    clippy::unused_async_trait_impl,
    reason = "the fixture answers synchronously"
)]

use std::cell::Cell;

use mimir_plugin_sdk::{BusProvider, CallContext, Plugin, serde_json::Value};

struct Counter {
    total: Cell<u64>,
}

impl Plugin for Counter {
    async fn activate(_: &CallContext) -> Result<Self, String> {
        Ok(Self {
            total: Cell::new(0),
        })
    }
}

impl BusProvider for Counter {
    async fn handle(
        &self,
        _: &CallContext,
        service: &str,
        method: &str,
        input: Value,
    ) -> Result<Value, String> {
        match (service, method, input.as_u64()) {
            ("counter", "add", Some(amount)) => {
                self.total.set(self.total.get() + amount);
                Ok(self.total.get().into())
            }
            _ => Err(format!("unsupported call {service}.{method}({input})")),
        }
    }
}

mimir_plugin_sdk::export!(Counter, bus);
