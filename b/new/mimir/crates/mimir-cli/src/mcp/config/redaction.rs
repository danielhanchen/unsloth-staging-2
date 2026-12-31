// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use serde_json::Value;

const REDACTED: &str = "[REDACTED]";

fn visible_policy(field: &str, value: &Value) -> bool {
    value.is_null()
        || match field {
            "enabled" | "serializeRequests" => value.is_boolean(),
            "connectTimeoutMs" | "requestTimeoutMs" => value.is_u64(),
            "transport" => matches!(value.as_str(), Some("http" | "sse")),
            _ => false,
        }
}

pub(super) fn inspect(raw: &Value) -> Value {
    match raw {
        Value::Null => Value::Null,
        Value::Object(fields) => Value::Object(
            fields
                .iter()
                .map(|(field, value)| {
                    (
                        field.clone(),
                        if visible_policy(field, value) {
                            value.clone()
                        } else {
                            Value::String(REDACTED.into())
                        },
                    )
                })
                .collect(),
        ),
        _ => Value::String(REDACTED.into()),
    }
}
