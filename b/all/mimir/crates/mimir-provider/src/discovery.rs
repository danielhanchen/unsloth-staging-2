// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiscoveredModel {
    /// Exact upstream model ID, never rewritten or normalized.
    pub id: String,
    /// Absent fields inherit metadata; explicit false or text-only values do not.
    #[serde(default)]
    pub metadata: DiscoveredModelMetadata,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiscoveredModelMetadata {
    pub name: Option<String>,
    pub rank: Option<u32>,
    pub reasoning_efforts: Option<Vec<String>>,
    pub context_length: Option<u64>,
    pub max_input_tokens: Option<u64>,
    pub max_output_tokens: Option<u64>,
    pub input_modalities: Option<Vec<String>>,
    pub output_modalities: Option<Vec<String>>,
    pub reasoning: Option<bool>,
    pub tool_call: Option<bool>,
    /// Whether the chat template turns thinking on and off by `enable_thinking`.
    pub thinking_switch: Option<bool>,
}

impl DiscoveredModelMetadata {
    #[must_use]
    pub fn vision(&self) -> Option<bool> {
        self.input_modalities
            .as_ref()
            .map(|modalities| modalities.iter().any(|modality| modality == "image"))
    }

    #[must_use]
    pub fn max_output_tokens_u32(&self) -> Option<u32> {
        self.max_output_tokens
            .and_then(|value| u32::try_from(value).ok())
    }
}

#[derive(Debug, Deserialize)]
pub(crate) struct WireModelEntry {
    id: String,
    #[serde(flatten)]
    fields: serde_json::Map<String, serde_json::Value>,
}

pub(crate) fn is_llama_server(entry: &WireModelEntry) -> bool {
    entry
        .fields
        .get("owned_by")
        .is_some_and(|owner| owner == "llamacpp")
}

pub(crate) fn parse_discovered_models(data: Vec<WireModelEntry>) -> Vec<DiscoveredModel> {
    let mut models = data
        .into_iter()
        .filter_map(|entry| {
            if entry.id.trim().is_empty() {
                return None;
            }
            let fields = serde_json::Value::Object(entry.fields);
            let number = |paths: &[&str]| {
                paths
                    .iter()
                    .find_map(|path| fields.pointer(path).and_then(serde_json::Value::as_u64))
            };
            let modalities = |paths: &[&str]| {
                paths.iter().find_map(|path| {
                    let values = fields.pointer(path)?.as_array()?;
                    values
                        .iter()
                        .map(|value| value.as_str().map(str::to_string))
                        .collect::<Option<Vec<_>>>()
                })
            };
            Some(DiscoveredModel {
                id: entry.id,
                metadata: DiscoveredModelMetadata {
                    name: None,
                    rank: fields
                        .get("loaded")
                        .and_then(serde_json::Value::as_bool)
                        .map(|loaded| u32::from(!loaded)),
                    reasoning_efforts: None,
                    // llama-server reports one slot's context as `meta.n_ctx`, vLLM and SGLang as `max_model_len`.
                    context_length: number(&[
                        "/context_length",
                        "/limit/context",
                        "/meta/n_ctx",
                        "/max_model_len",
                    ])
                    .filter(|tokens| *tokens > 0),
                    max_input_tokens: number(&["/max_input_tokens", "/limit/input"]),
                    max_output_tokens: number(&[
                        "/max_output_tokens",
                        "/top_provider/max_completion_tokens",
                        "/limit/output",
                    ]),
                    input_modalities: modalities(&[
                        "/architecture/input_modalities",
                        "/modalities/input",
                        "/input",
                    ]),
                    output_modalities: modalities(&[
                        "/architecture/output_modalities",
                        "/modalities/output",
                    ]),
                    reasoning: fields.get("reasoning").and_then(serde_json::Value::as_bool),
                    tool_call: fields
                        .get("tool_call")
                        .or_else(|| fields.get("toolCall"))
                        .and_then(serde_json::Value::as_bool),
                    // Unsloth Studio names the switch of the loaded model.
                    thinking_switch: fields
                        .pointer("/capabilities/reasoning_style")
                        .map(|style| {
                            style == "enable_thinking"
                                && fields.pointer("/capabilities/reasoning_always_on")
                                    != Some(&serde_json::Value::Bool(true))
                        }),
                },
            })
        })
        .collect::<Vec<_>>();
    models.sort_by(|a, b| a.id.cmp(&b.id));
    models.dedup_by(|a, b| a.id == b.id);
    // A server that lists every downloaded model says which one is loaded.
    models.sort_by_key(|model| model.metadata.rank);
    models
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_loaded_model_comes_first() {
        let models = parse_discovered_models(
            [("a", false), ("c", true), ("b", false)]
                .into_iter()
                .map(|(id, loaded)| {
                    serde_json::from_value(serde_json::json!({"id": id, "loaded": loaded})).unwrap()
                })
                .collect(),
        );
        let ids: Vec<_> = models.iter().map(|model| model.id.as_str()).collect();
        assert_eq!(ids, ["c", "a", "b"]);
    }

    #[test]
    fn local_servers_report_the_context_they_run_with() {
        for (entry, expected) in [
            (
                serde_json::json!({"id": "m", "meta": {"n_ctx": 32768, "n_ctx_train": 262_144}}),
                Some(32_768),
            ),
            (
                serde_json::json!({"id": "m", "max_model_len": 40960}),
                Some(40_960),
            ),
            (serde_json::json!({"id": "m", "meta": {"n_ctx": 0}}), None),
            (serde_json::json!({"id": "m", "meta": null}), None),
            (
                serde_json::json!({"id": "m", "context_length": 8192, "max_model_len": 4096}),
                Some(8_192),
            ),
        ] {
            let models = parse_discovered_models(vec![serde_json::from_value(entry).unwrap()]);
            assert_eq!(models[0].metadata.context_length, expected);
        }
    }
}
