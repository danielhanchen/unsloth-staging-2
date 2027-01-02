// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::registry::{HeaderSpec, ResolvedModel, ThinkingLevelMap};
use crate::*;
use mimir_types::*;
use serde::Deserialize;
use tokio::sync::mpsc;

mod request;
mod stream;

const OPENAI_API_BASE: &str = "https://api.openai.com/v1";

pub(crate) struct OpenAiChatCompletions {
    auth: Auth,
    base_url: String,
    default_model: String,
    headers: Vec<HeaderSpec>,
    cache_hints: ProviderCacheHintPolicy,
    reasoning_content_replay: bool,
    thinking: bool,
    thinking_level_map: Option<ThinkingLevelMap>,
    thinking_toggle: bool,
    body_params: serde_json::Map<String, serde_json::Value>,
    client: reqwest::Client,
}

impl OpenAiChatCompletions {
    pub(crate) fn from_resolved(resolved: &ResolvedModel) -> Self {
        let base_url = resolved.base_url.clone();
        Self {
            auth: resolved.auth.adapter_auth(),
            reasoning_content_replay: Self::default_reasoning_content_replay(&base_url),
            base_url,
            default_model: resolved.api_model_id().to_string(),
            headers: resolved.headers.clone(),
            cache_hints: resolved.cache_hints,
            thinking: resolved.capabilities().thinking,
            thinking_level_map: resolved.model.thinking_level_map.clone(),
            thinking_toggle: resolved.model.thinking_toggle,
            body_params: resolved.model.body_params.clone(),
            // Studio's internal workflow key must never reach an ambient proxy or redirect destination.
            client: if resolved.provider_id() == "studio-local" {
                reqwest::Client::builder()
                    .no_proxy()
                    .redirect(reqwest::redirect::Policy::none())
                    .build()
                    .expect("native Studio HTTP client")
            } else {
                crate::provider_http::client_for(&resolved.base_url)
            },
        }
    }

    fn default_reasoning_content_replay(base_url: &str) -> bool {
        base_url.trim_end_matches('/') != OPENAI_API_BASE
    }

    async fn list_models(&self) -> Result<Vec<DiscoveredModel>> {
        #[derive(Deserialize)]
        struct ModelsResponse {
            data: Vec<crate::discovery::WireModelEntry>,
        }

        let url = format!("{}/models", self.base_url.trim_end_matches('/'));
        let mut request = self.client.get(&url);
        if let Some(auth_header) = request::auth_header(&self.auth) {
            request = request.header("Authorization", auth_header);
        }
        for header in &self.headers {
            request = request.header(&header.name, &header.value);
        }

        let response = request.send().await?;
        let body: ModelsResponse = parse_models_response(response).await?;
        let llama_server = body.data.iter().any(crate::discovery::is_llama_server);
        let mut models = crate::discovery::parse_discovered_models(body.data);
        if llama_server
            && let [model] = models.as_mut_slice()
            && let Some(props) = self.llama_server_props().await
        {
            let metadata = &mut model.metadata;
            // Older versions report the context of one slot only here.
            metadata.context_length = metadata.context_length.or_else(|| {
                props
                    .pointer("/default_generation_settings/n_ctx")?
                    .as_u64()
                    .filter(|tokens| *tokens > 0)
            });
            metadata.thinking_switch = props
                .get("chat_template")
                .and_then(serde_json::Value::as_str)
                .map(|template| template.contains("enable_thinking"));
        }
        Ok(models)
    }

    /// What a llama-server says about its model in `/props`, beside `/v1`.
    async fn llama_server_props(&self) -> Option<serde_json::Value> {
        let base = self.base_url.trim_end_matches('/');
        let origin = base.strip_suffix("/v1").unwrap_or(base);
        let mut request = self.client.get(format!("{origin}/props"));
        if let Some(auth_header) = request::auth_header(&self.auth) {
            request = request.header("Authorization", auth_header);
        }
        request.send().await.ok()?.json().await.ok()
    }
}

async fn parse_models_response<T>(response: reqwest::Response) -> Result<T>
where
    T: for<'de> Deserialize<'de>,
{
    let status = response.status();
    if !status.is_success() {
        let message = response.text().await.unwrap_or_else(|_| status.to_string());
        return Err(MimirError::ProviderStatus {
            status: status.as_u16(),
            message,
        });
    }

    Ok(response.json::<T>().await?)
}

#[async_trait::async_trait]
impl Provider for OpenAiChatCompletions {
    fn name(&self) -> &str {
        "openai"
    }

    fn context_window(&self, _model: &str) -> u64 {
        0
    }

    fn capabilities(&self, _model: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            vision: true,
            thinking: self.thinking,
            system_prompt: true,
            caching: self.cache_hints.enabled,
        }
    }

    fn cache_hint_policy(&self) -> ProviderCacheHintPolicy {
        self.cache_hints
    }

    async fn complete(&self, mut request: CompletionRequest) -> Result<CompletionStream> {
        let model = if request.model.is_empty() {
            self.default_model.clone()
        } else {
            request.model.clone()
        };

        apply_cache_hint_policy(
            &mut request.options.cache_affinity,
            &mut request.options.local_cache_prompt,
            &mut request.options.prompt_cache_breakpoint,
            self.cache_hints,
        );
        let mut body = request::build_body_with_params(
            &request,
            &model,
            self.reasoning_content_replay,
            self.thinking_level_map.as_ref(),
            self.thinking_toggle,
            &self.body_params,
        );
        if crate::provider_http::is_loopback_url(&self.base_url) {
            request::pass_thinking_to_template(&mut body);
        }

        let url = format!("{}/chat/completions", self.base_url);
        let (tx, rx) = mpsc::channel(256);

        let mut req_builder = self
            .client
            .post(&url)
            .header("content-type", "application/json");
        if let Some(auth_header) = request::auth_header(&self.auth) {
            req_builder = req_builder.header("authorization", auth_header);
        }
        for header in &self.headers {
            req_builder = req_builder.header(&header.name, &header.value);
        }

        let req = req_builder.json(&body).build().map_err(MimirError::Http)?;

        let client = self.client.clone();
        Ok(CompletionStream::spawned(
            rx,
            |transport_cancel| async move {
                tokio::select! {
                    () = transport_cancel.cancelled() => {}
                    () = stream::run(client, req, tx) => {}
                }
            },
        ))
    }

    async fn list_models(&self) -> Result<Vec<DiscoveredModel>> {
        OpenAiChatCompletions::list_models(self).await
    }
}
