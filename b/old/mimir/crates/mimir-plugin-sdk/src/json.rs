// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::raw::json::{JsonField, JsonNode, JsonValue};
use serde_json::Value;

#[must_use]
pub fn encode(value: Value) -> JsonValue {
    fn push(value: Value, nodes: &mut Vec<JsonNode>) -> u32 {
        let index = u32::try_from(nodes.len()).expect("a WIT JSON tree must fit u32 node indices");
        nodes.push(JsonNode::Null);
        nodes[index as usize] = match value {
            Value::Null => JsonNode::Null,
            Value::Bool(value) => JsonNode::Boolean(value),
            Value::Number(value) if value.is_u64() => JsonNode::Unsigned(value.as_u64().unwrap()),
            Value::Number(value) if value.is_i64() => JsonNode::Signed(value.as_i64().unwrap()),
            Value::Number(value) => JsonNode::Float(value.as_f64().unwrap()),
            Value::String(value) => JsonNode::StringValue(value),
            Value::Array(values) => {
                JsonNode::Array(values.into_iter().map(|value| push(value, nodes)).collect())
            }
            Value::Object(values) => JsonNode::Object(
                values
                    .into_iter()
                    .map(|(key, value)| JsonField {
                        key,
                        value: push(value, nodes),
                    })
                    .collect(),
            ),
        };
        index
    }
    let mut nodes = Vec::new();
    let root = push(value, &mut nodes);
    JsonValue { root, nodes }
}

pub fn to_wire<T: serde::Serialize>(value: &T) -> Result<JsonValue, String> {
    serde_json::to_value(value)
        .map(encode)
        .map_err(|error| error.to_string())
}

/// Rejects invalid indices, repeated or unreachable nodes, duplicate keys, and nonfinite numbers.
pub fn decode(value: JsonValue) -> Result<Value, String> {
    fn take(index: u32, nodes: &mut [Option<JsonNode>]) -> Result<Value, String> {
        let node = nodes
            .get_mut(index as usize)
            .and_then(Option::take)
            .ok_or_else(|| "invalid or repeated JSON node".to_string())?;
        Ok(match node {
            JsonNode::Null => Value::Null,
            JsonNode::Boolean(value) => Value::Bool(value),
            JsonNode::Signed(value) => value.into(),
            JsonNode::Unsigned(value) => value.into(),
            JsonNode::Float(value) => serde_json::Number::from_f64(value)
                .map(Value::Number)
                .ok_or_else(|| "JSON number must be finite".to_string())?,
            JsonNode::StringValue(value) => Value::String(value),
            JsonNode::Array(children) => Value::Array(
                children
                    .into_iter()
                    .map(|index| take(index, nodes))
                    .collect::<Result<_, _>>()?,
            ),
            JsonNode::Object(fields) => {
                let mut values = serde_json::Map::new();
                for field in fields {
                    let value = take(field.value, nodes)?;
                    if values.insert(field.key, value).is_some() {
                        return Err("duplicate JSON key".into());
                    }
                }
                Value::Object(values)
            }
        })
    }
    let mut nodes: Vec<_> = value.nodes.into_iter().map(Some).collect();
    let value = take(value.root, &mut nodes)?;
    if nodes.iter().any(Option::is_some) {
        return Err("unreachable JSON nodes".into());
    }
    Ok(value)
}

pub fn from_wire<T: serde::de::DeserializeOwned>(value: JsonValue) -> Result<T, String> {
    serde_json::from_value(decode(value)?).map_err(|error| error.to_string())
}

/// Derive the same schema used by a typed tool's input decoder.
#[must_use]
pub fn schema<T: schemars::JsonSchema>() -> JsonValue {
    encode(schemars::schema_for!(T).to_value())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn json_round_trip_preserves_nested_values_and_integer_precision() {
        let value =
            serde_json::json!([null, true, i64::MIN, u64::MAX, 1.5, "text", {"nested": []}]);
        assert_eq!(decode(encode(value.clone())).unwrap(), value);
    }
}
