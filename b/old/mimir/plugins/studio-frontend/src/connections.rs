// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::protocol::Error;
use mimir_plugin_sdk::raw::{model_runtime as model, provider_catalog as catalog};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Connection {
    #[serde(default)]
    api_format: ApiFormat,
    id: String,
    name: String,
    base_url: String,
    token: String,
    models: Vec<Model>,
}

#[derive(Default, Deserialize, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ApiFormat {
    #[default]
    ChatCompletions,
    Responses,
}

#[derive(Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Model {
    #[serde(default)]
    reasoning_efforts: Vec<String>,
    id: String,
    name: String,
    supports_vision: bool,
    #[serde(default)]
    supports_tools: bool,
    context_length: Option<std::num::NonZeroU64>,
    max_output_tokens: Option<std::num::NonZeroU32>,
}

pub type Snapshot = BTreeMap<String, Connection>;

pub fn parse(params: serde_json::Value) -> Result<Snapshot, Error> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Params {
        providers: Vec<Connection>,
    }
    let Params { providers } = serde_json::from_value(params).map_err(|_| Error::invalid())?;
    let mut snapshot = Snapshot::new();
    for provider in providers {
        let id = provider
            .id
            .strip_prefix("studio-connection-")
            .ok_or_else(Error::invalid)?;
        if id.is_empty()
            || !id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
        {
            return Err(Error::invalid());
        }
        let (authority, path) = provider
            .base_url
            .strip_prefix("http://")
            .and_then(|base| base.split_once('/'))
            .ok_or_else(Error::invalid)?;
        let address: std::net::SocketAddr = authority
            .parse()
            .or_else(|_| format!("{authority}:80").parse())
            .map_err(|_| Error::invalid())?;
        if !address.ip().is_loopback()
            || address.port() == 0
            || path != format!("api/coding/connections/{id}/v1")
            || provider.name.trim().is_empty()
            || provider.token.is_empty()
            || !provider.token.bytes().all(|byte| byte.is_ascii_graphic())
        {
            return Err(Error::invalid());
        }
        let mut ids = std::collections::BTreeSet::new();
        if provider.models.iter().any(|model| {
            model.id.trim().is_empty() || model.name.trim().is_empty() || !ids.insert(&model.id)
        }) || snapshot.insert(provider.id.clone(), provider).is_some()
        {
            return Err(Error::invalid());
        }
    }
    Ok(snapshot)
}

impl Model {
    fn thinking_levels(&self) -> Vec<catalog::NativeThinkingLevel> {
        use catalog::ReasoningEffort;
        self.reasoning_efforts
            .iter()
            .filter_map(|value| {
                let effort = match value.as_str() {
                    "none" | "off" => ReasoningEffort::Off,
                    "minimal" => ReasoningEffort::Minimal,
                    "low" => ReasoningEffort::Low,
                    "medium" => ReasoningEffort::Medium,
                    "high" => ReasoningEffort::High,
                    "xhigh" => ReasoningEffort::XHigh,
                    "max" => ReasoningEffort::Max,
                    _ => return None,
                };
                Some(catalog::NativeThinkingLevel {
                    effort,
                    value: Some(value.clone()),
                })
            })
            .collect()
    }
}

impl Connection {
    fn native_provider(&self) -> catalog::NativeProvider {
        catalog::NativeProvider {
            name: self.name.clone(),
            api_format: match self.api_format {
                ApiFormat::ChatCompletions => catalog::NativeApiFormat::OpenaiChatCompletions,
                ApiFormat::Responses => catalog::NativeApiFormat::OpenaiResponses,
            },
            base_url: self.base_url.clone(),
            api_key_env: None,
            headers: vec![catalog::NativeHeader {
                name: "Authorization".into(),
                value: format!("Bearer {}", self.token),
            }],
            cache_hints: None,
            models: self
                .models
                .iter()
                .map(|entry| {
                    let thinking_levels = entry.thinking_levels();
                    catalog::NativeModel {
                        descriptor: model::Model {
                            id: entry.id.clone(),
                            name: Some(entry.name.clone()),
                            context_window: entry.context_length.map(std::num::NonZeroU64::get),
                            max_output_tokens: entry
                                .max_output_tokens
                                .map(std::num::NonZeroU32::get),
                            capabilities: model::Capabilities {
                                streaming: true,
                                tool_use: entry.supports_tools,
                                system_prompt: true,
                                vision: entry.supports_vision,
                                thinking: !thinking_levels.is_empty(),
                                caching: false,
                            },
                        },
                        api_model_id: None,
                        thinking_levels,
                        thinking_toggle: false,
                        headers: vec![],
                        body_params: mimir_plugin_sdk::json::encode(serde_json::json!({})),
                    }
                })
                .collect(),
        }
    }
}

#[cfg(target_os = "wasi")]
mod registrations {
    use super::*;
    use mimir_plugin_sdk::CallContext;

    #[derive(Default)]
    pub struct Registrations(BTreeMap<String, (Connection, catalog::Registration)>);

    impl Registrations {
        pub async fn sync(
            &mut self,
            context: &CallContext,
            snapshot: Snapshot,
        ) -> Result<(), Error> {
            let failure = |_| {
                Error::new(
                    "failed",
                    "Unable to update Studio connections. Refresh and retry.",
                )
            };
            let removed = self
                .0
                .keys()
                .filter(|id| !snapshot.contains_key(*id))
                .cloned()
                .collect::<Vec<_>>();
            for id in removed {
                self.0[&id].1.close(context).await.map_err(failure)?;
                self.0.remove(&id);
            }
            for (id, connection) in snapshot {
                if let Some((prior, handle)) = self.0.get_mut(&id) {
                    if *prior != connection {
                        handle
                            .replace_native(connection.native_provider())
                            .await
                            .map_err(failure)?;
                        *prior = connection;
                    }
                } else {
                    let registration =
                        catalog::add_native(id.clone(), connection.native_provider())
                            .await
                            .map_err(failure)?;
                    self.0.insert(id, (connection, registration));
                }
            }
            Ok(())
        }
    }
}
#[cfg(target_os = "wasi")]
pub use registrations::Registrations;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn provider() -> serde_json::Value {
        json!({"id":"studio-connection-one","name":"Lab","base_url":"http://127.0.0.1:7890/api/coding/connections/one/v1","token":"scoped-example","models":[{"id":"org/model","name":"Model","supports_vision":false}]})
    }

    #[test]
    fn subscription_models_use_responses_and_only_offer_recognized_plan_efforts() {
        let mut input = provider();
        input["api_format"] = json!("responses");
        input["models"][0]["supports_tools"] = json!(true);
        input["models"][0]["reasoning_efforts"] = json!(["none", "low", "xhigh", "future"]);
        let native =
            parse(json!({"providers":[input]})).unwrap()["studio-connection-one"].native_provider();
        assert!(matches!(
            native.api_format,
            catalog::NativeApiFormat::OpenaiResponses
        ));
        assert_eq!(native.headers.len(), 1);
        assert_eq!(native.headers[0].value, "Bearer scoped-example");
        assert!(native.api_key_env.is_none());
        let model = &native.models[0];
        assert!(model.descriptor.capabilities.tool_use);
        assert!(model.descriptor.capabilities.thinking);
        assert_eq!(model.thinking_levels.len(), 3);
        assert!(matches!(
            model.thinking_levels[0].effort,
            catalog::ReasoningEffort::Off
        ));
        assert_eq!(model.thinking_levels[0].value.as_deref(), Some("none"));
        assert!(matches!(
            model.thinking_levels[1].effort,
            catalog::ReasoningEffort::Low
        ));
        assert!(matches!(
            model.thinking_levels[2].effort,
            catalog::ReasoningEffort::XHigh
        ));
    }

    #[test]
    fn existing_connections_keep_chat_completions_without_reasoning_controls() {
        let native = parse(json!({"providers":[provider()]})).unwrap()["studio-connection-one"]
            .native_provider();
        assert!(matches!(
            native.api_format,
            catalog::NativeApiFormat::OpenaiChatCompletions
        ));
        assert!(!native.models[0].descriptor.capabilities.thinking);
        assert!(!native.models[0].descriptor.capabilities.tool_use);
        assert!(native.models[0].thinking_levels.is_empty());
    }
}
