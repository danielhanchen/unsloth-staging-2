// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::body_params::apply_body_params;
use crate::registry::{HeaderSpec, ResolvedModel, ThinkingLevelMap};
use crate::sse::{SseByteStream, drive_sse};
use crate::*;
use mimir_types::*;
use std::time::Duration;
use tokio::sync::mpsc;

// OpenAI Responses rejects smaller output budgets.
const OPENAI_RESPONSES_MIN_OUTPUT_TOKENS: u32 = 16;
pub struct OpenAiResponses {
    auth: Auth,
    base_url: String,
    default_model: String,
    headers: Vec<HeaderSpec>,
    cache_hints: ProviderCacheHintPolicy,
    thinking: bool,
    thinking_level_map: Option<ThinkingLevelMap>,
    body_params: serde_json::Map<String, serde_json::Value>,
    client: reqwest::Client,
}

impl OpenAiResponses {
    pub(crate) fn from_resolved(resolved: &ResolvedModel) -> Self {
        Self {
            auth: resolved.auth.adapter_auth(),
            base_url: resolved.base_url.clone(),
            default_model: resolved.api_model_id().to_string(),
            headers: resolved.headers.clone(),
            cache_hints: resolved.cache_hints,
            thinking: resolved.capabilities().thinking,
            thinking_level_map: resolved.model.thinking_level_map.clone(),
            body_params: resolved.model.body_params.clone(),
            client: crate::provider_http::client_for(&resolved.base_url),
        }
    }
}

#[async_trait::async_trait]
impl Provider for OpenAiResponses {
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
        let body = build_body(
            &request,
            &model,
            self.thinking,
            self.thinking_level_map.as_ref(),
            &self.body_params,
        );
        let url = format!("{}/responses", self.base_url.trim_end_matches('/'));

        let (tx, rx) = mpsc::channel(256);
        let mut req_builder = self
            .client
            .post(&url)
            .header("content-type", "application/json");
        if let Some(auth_header) = openai_auth_header(&self.auth) {
            req_builder = req_builder.header("authorization", auth_header);
        }
        req_builder = apply_responses_session_headers(req_builder, &request);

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
                    () = run(client, req, tx) => {}
                }
            },
        ))
    }
}

fn apply_responses_session_headers(
    mut req_builder: reqwest::RequestBuilder,
    request: &CompletionRequest,
) -> reqwest::RequestBuilder {
    if let Some(session_id) = request
        .options
        .cache_affinity
        .provider_session_id
        .as_deref()
        .filter(|session_id| !session_id.trim().is_empty())
    {
        req_builder = req_builder
            .header("session_id", session_id)
            .header("x-client-request-id", uuid::Uuid::new_v4().to_string());
    }
    req_builder
}

fn openai_auth_header(auth: &Auth) -> Option<String> {
    match auth {
        Auth::ApiKey(key) | Auth::Bearer(key) => Some(format!("Bearer {key}")),
        Auth::None => None,
    }
}

pub(crate) fn build_body(
    request: &CompletionRequest,
    model: &str,
    thinking: bool,
    thinking_level_map: Option<&ThinkingLevelMap>,
    body_params: &serde_json::Map<String, serde_json::Value>,
) -> serde_json::Value {
    let input = crate::openai_responses_request::input_items(
        request,
        model,
        crate::openai_responses_request::ResponsesConversion {
            include_system_prompt: true,
            developer_role: thinking,
        },
    );

    let mut body = serde_json::json!({
        "model": model,
        "input": input,
        "max_output_tokens": request.max_tokens.max(OPENAI_RESPONSES_MIN_OUTPUT_TOKENS),
        "stream": true,
        "store": false,
    });

    if let Some(temp) = request.temperature {
        body["temperature"] = serde_json::json!(temp);
    }

    if let Some(service_tier) = request.options.openai.service_tier {
        body["service_tier"] = serde_json::json!(service_tier.as_str());
    }

    if let Some(effort) = reasoning_effort(request, thinking_level_map) {
        body["reasoning"] = serde_json::json!({
            "effort": effort,
            "summary": request
                .options
                .openai
                .reasoning_summary
                .unwrap_or(OpenAiReasoningSummary::Auto)
                .as_str(),
        });
        body["include"] = serde_json::json!(["reasoning.encrypted_content"]);
    }

    let prompt_cache_key = request
        .options
        .cache_affinity
        .prompt_cache_key
        .as_deref()
        .filter(|family| !family.trim().is_empty());

    if let Some(prompt_cache_key) = prompt_cache_key {
        body["prompt_cache_key"] = serde_json::json!(
            crate::openai_responses_request::clamp_openai_prompt_cache_key(prompt_cache_key)
        );
    }

    if !request.tools.is_empty() {
        body["tools"] = serde_json::Value::Array(
            crate::openai_responses_request::tool_definitions(&request.tools, Some(false)),
        );
        match request.options.tool_choice {
            ToolChoice::Auto => {}
            ToolChoice::None => body["tool_choice"] = serde_json::json!("none"),
            ToolChoice::Required => body["tool_choice"] = serde_json::json!("required"),
        }
    }

    apply_body_params(&mut body, body_params, RESPONSES_RESERVED_BODY_PARAMS);
    body
}

const RESPONSES_RESERVED_BODY_PARAMS: &[&str] = &[
    "model",
    "input",
    "max_output_tokens",
    "stream",
    "store",
    "tools",
    "tool_choice",
    "prompt_cache_key",
    // Continuation is host-owned, never an endpoint configuration default.
    "previous_response_id",
    "conversation",
];

fn reasoning_effort(
    request: &CompletionRequest,
    thinking_level_map: Option<&ThinkingLevelMap>,
) -> Option<serde_json::Value> {
    let effort = request.options.reasoning_effort?;
    thinking_level_map?.map(effort)
}

async fn run(client: reqwest::Client, req: reqwest::Request, tx: mpsc::Sender<StreamEvent>) {
    let Some(response) =
        crate::provider_http::execute_stream_request(&client, req, &tx, "OpenAI Responses").await
    else {
        return;
    };
    if !response.status().is_success() {
        crate::provider_http::send_http_error(
            &tx,
            response,
            crate::provider_http::provider_response_failure,
        )
        .await;
        return;
    }
    parse_byte_stream(response.bytes_stream(), tx, STREAM_IDLE_TIMEOUT).await;
}

pub(crate) fn parse_json_stream_event(
    json: &serde_json::Value,
    state: &mut OpenAiResponsesStreamState,
) -> event::ParsedResponseEvent {
    event::handle_event(json, state)
}

pub(crate) async fn parse_byte_stream<S, B, E>(
    stream: S,
    tx: mpsc::Sender<StreamEvent>,
    idle_timeout: Duration,
) where
    S: futures::Stream<Item = std::result::Result<B, E>> + Unpin,
    B: AsRef<[u8]>,
    E: std::fmt::Display,
{
    let mut lines = SseByteStream::new(stream, idle_timeout, "OpenAI Responses");
    let mut state = OpenAiResponsesStreamState::default();

    drive_sse!(
        lines.next_data_line(&tx),
        data,
        {
            send_missing_terminal_error(&tx).await;
            return;
        },
        {
            if data == "[DONE]" {
                send_missing_terminal_error(&tx).await;
                return;
            }
            if let Ok(json) = serde_json::from_str::<serde_json::Value>(&data) {
                let parsed = event::handle_event(&json, &mut state);
                let terminal = parsed.terminal;
                for event in parsed.events {
                    if tx.send(event).await.is_err() {
                        return;
                    }
                }
                if terminal {
                    return;
                }
            }
        }
    );
}

async fn send_missing_terminal_error(tx: &mpsc::Sender<StreamEvent>) {
    crate::provider_http::send_stream_error(
        tx,
        crate::provider_http::stream_failure(
            "OpenAI Responses stream ended before a terminal response event",
            true,
        ),
    )
    .await;
}

mod event;
mod slots;

pub(crate) use slots::OpenAiResponsesStreamState;

#[cfg(test)]
mod tests;
