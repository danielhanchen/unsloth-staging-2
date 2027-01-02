// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Uses the native `generateContent` API, not the OpenAI shim, for safety settings, grounding and multimodal input.

use crate::registry::{HeaderSpec, ResolvedModel, ThinkingLevelMap};
use crate::*;
use mimir_types::*;
use tokio::sync::mpsc;

mod request;
mod stream;

pub struct GoogleGenerativeAi {
    auth: Auth,
    base_url: String,
    default_model: String,
    headers: Vec<HeaderSpec>,
    thinking: bool,
    thinking_level_map: Option<ThinkingLevelMap>,
    thinking_toggle: bool,
    body_params: serde_json::Map<String, serde_json::Value>,
    client: reqwest::Client,
}

impl GoogleGenerativeAi {
    pub(crate) fn from_resolved(resolved: &ResolvedModel) -> Self {
        Self {
            auth: resolved.auth.adapter_auth(),
            base_url: resolved.base_url.clone(),
            default_model: resolved.api_model_id().to_string(),
            headers: resolved.headers.clone(),
            thinking: resolved.capabilities().thinking,
            thinking_level_map: resolved.model.thinking_level_map.clone(),
            thinking_toggle: resolved.model.thinking_toggle,
            body_params: resolved.model.body_params.clone(),
            client: crate::provider_http::client_for(&resolved.base_url),
        }
    }
}

#[async_trait::async_trait]
impl Provider for GoogleGenerativeAi {
    fn name(&self) -> &str {
        "google"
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
            caching: true,
        }
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        let model = if request.model.is_empty() {
            self.default_model.clone()
        } else {
            request.model.clone()
        };

        let body = request::build_body(
            &request,
            self.thinking_level_map.as_ref(),
            self.thinking_toggle,
            &self.body_params,
        );

        // SECURITY: never put the API key in the URL; reqwest errors print the URL and would leak it.
        let url = format!(
            "{}/models/{}:streamGenerateContent?alt=sse",
            self.base_url, model
        );

        let (tx, rx) = mpsc::channel(256);

        let mut req_builder = self
            .client
            .post(&url)
            .header("content-type", "application/json");
        match &self.auth {
            Auth::ApiKey(key) | Auth::Bearer(key) => {
                req_builder = req_builder.header("x-goog-api-key", key);
            }
            Auth::None => {}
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
}
