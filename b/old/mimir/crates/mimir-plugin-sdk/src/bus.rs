// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Services plugins provide to each other. The provider lists a service under
//! `[services] provides` and implements [`BusProvider`](crate::BusProvider)
//! (`export!(MyPlugin, bus)`); a consumer lists it under `requires` or
//! `optional` and calls it:
//!
//! ```ignore
//! let total: u64 = mimir_plugin_sdk::bus::call(context, "counter", "add", &2).await?;
//! ```

use crate::{CallContext, json, raw};

/// Errors if `service` is undeclared or has no provider, (de)serialization fails, or the provider returns an error.
pub async fn call<I, O>(
    context: &CallContext,
    service: &str,
    method: &str,
    input: &I,
) -> Result<O, String>
where
    I: serde::Serialize,
    O: serde::de::DeserializeOwned,
{
    let output = raw::bus::call(
        context,
        service.to_owned(),
        method.to_owned(),
        json::to_wire(input)?,
    )
    .await?;
    json::from_wire(output)
}
