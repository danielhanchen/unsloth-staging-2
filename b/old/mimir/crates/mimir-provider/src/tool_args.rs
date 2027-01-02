// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

pub(crate) fn parse_tool_arguments(json: &str) -> (serde_json::Value, Option<String>) {
    match serde_json::from_str::<serde_json::Value>(json) {
        Ok(value)
            if value.is_object() && json_property_count(json) == value_property_count(&value) =>
        {
            (value, None)
        }
        _ => (serde_json::Value::Null, Some(json.to_owned())),
    }
}

// A count mismatch with the parsed value reveals duplicate keys lost in parsing.
fn json_property_count(json: &str) -> usize {
    let (mut quoted, mut escaped, mut count) = (false, false, 0);
    for ch in json.chars() {
        if quoted {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                quoted = false;
            }
        } else if ch == '"' {
            quoted = true;
        } else if ch == ':' {
            count += 1;
        }
    }
    count
}

fn value_property_count(value: &serde_json::Value) -> usize {
    match value {
        serde_json::Value::Object(object) => {
            object.len() + object.values().map(value_property_count).sum::<usize>()
        }
        serde_json::Value::Array(array) => array.iter().map(value_property_count).sum(),
        _ => 0,
    }
}

/// Providers reject history whose call arguments are not one JSON object.
pub(crate) fn tool_arguments_json(arguments: &serde_json::Value, raw: Option<&str>) -> String {
    match raw {
        Some(text) if replayable_object(text).is_some() => text.to_owned(),
        Some(_) => "{}".to_owned(),
        None => arguments.to_string(),
    }
}

pub(crate) fn tool_arguments_value(
    arguments: &serde_json::Value,
    raw: Option<&str>,
) -> serde_json::Value {
    match raw {
        Some(text) => replayable_object(text)
            .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::new())),
        None => arguments.clone(),
    }
}

fn replayable_object(text: &str) -> Option<serde_json::Value> {
    serde_json::from_str(text)
        .ok()
        .filter(serde_json::Value::is_object)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arguments_survive_persistence_and_replay_as_one_object() {
        for (text, replayed) in [
            (
                "{\"path\":\"a\",\"path\":\"b\"}",
                "{\"path\":\"a\",\"path\":\"b\"}",
            ),
            ("{\"files\":[", "{}"),
            ("{\"paths\":[\"a\"]}{\"paths\":[\"b\"]}", "{}"),
            ("[1,2]", "{}"),
            ("\"source\"", "{}"),
            ("null", "{}"),
            (
                r#"{"z":1,"a":{"right":2,"left":3}}"#,
                r#"{"z":1,"a":{"right":2,"left":3}}"#,
            ),
            ("{\"text\":\"λ } ,]\\n\"}", "{\"text\":\"λ } ,]\\n\"}"),
        ] {
            let (arguments, raw_arguments) = parse_tool_arguments(text);
            let call = mimir_types::ContentBlock::ToolCall {
                invocation: None,
                id: "call".into(),
                name: "edit_file".into(),
                arguments,
                raw_arguments,
                provider_data: serde_json::Value::Null,
                provider_metadata: mimir_types::ProviderMetadata::default(),
            };
            let saved = serde_json::to_string(&call).unwrap();
            let restored: mimir_types::ContentBlock = serde_json::from_str(&saved).unwrap();
            assert_eq!(restored, call);
            let mimir_types::ContentBlock::ToolCall {
                arguments,
                raw_arguments,
                ..
            } = restored
            else {
                unreachable!()
            };
            if raw_arguments.is_some() {
                assert!(arguments.is_null());
            }
            assert_eq!(
                tool_arguments_json(&arguments, raw_arguments.as_deref()),
                replayed,
                "{text}"
            );
            assert_eq!(
                tool_arguments_value(&arguments, raw_arguments.as_deref()),
                serde_json::from_str::<serde_json::Value>(replayed).unwrap(),
                "{text}"
            );
        }
    }
}
