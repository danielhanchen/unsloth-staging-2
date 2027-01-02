// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::body_params::apply_body_params;
use crate::registry::{HeaderSpec, ReasoningEffort, ResolvedModel, ThinkingLevelMap};
use crate::sse::{self, SseByteStream, drive_sse};
use crate::tool_names::ProviderToolNameMapper;
use crate::*;
use mimir_types::*;
use std::time::Duration;
use tokio::sync::mpsc;

const ANTHROPIC_API_VERSION: &str = "2023-06-01";
const ANTHROPIC_BETA_HEADER: &str =
    "interleaved-thinking-2025-04-14,token-efficient-tools-2025-02-19";

pub(crate) struct AnthropicMessages {
    auth: Auth,
    base_url: String,
    default_model: String,
    headers: Vec<HeaderSpec>,
    cache_hints: ProviderCacheHintPolicy,
    thinking: bool,
    thinking_level_map: Option<ThinkingLevelMap>,
    thinking_toggle: bool,
    body_params: serde_json::Map<String, serde_json::Value>,
    client: reqwest::Client,
}

impl AnthropicMessages {
    pub(crate) fn from_resolved(resolved: &ResolvedModel) -> Self {
        Self {
            auth: resolved.auth.adapter_auth(),
            base_url: resolved.base_url.clone(),
            default_model: resolved.api_model_id().to_string(),
            headers: resolved.headers.clone(),
            cache_hints: resolved.cache_hints,
            thinking: resolved.capabilities().thinking,
            thinking_level_map: resolved.model.thinking_level_map.clone(),
            thinking_toggle: resolved.model.thinking_toggle,
            body_params: resolved.model.body_params.clone(),
            client: crate::provider_http::client_for(&resolved.base_url),
        }
    }
}

fn anthropic_auth_headers(auth: &Auth) -> Result<Vec<(String, String)>> {
    match auth {
        Auth::ApiKey(key) => Ok(vec![("x-api-key".into(), key.clone())]),
        Auth::Bearer(_) => Err(MimirError::Auth(
            "AnthropicMessages bearer authentication is not supported; use an API key".into(),
        )),
        Auth::None => Ok(Vec::new()),
    }
}

#[async_trait::async_trait]
impl Provider for AnthropicMessages {
    fn name(&self) -> &str {
        "anthropic"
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

        let mut api_messages = anthropic_messages(&request.messages);
        if self.cache_hints.system_cache_control {
            mark_latest_message_cache_breakpoint(&mut api_messages);
        }
        append_request_local_message(&mut api_messages, request.request_local_instructions());

        let mut body = serde_json::json!({
            "model": model,
            "max_tokens": request.max_tokens,
            "messages": api_messages,
            "stream": true,
        });

        if let Some(system) =
            anthropic_instructions(&request, self.cache_hints.system_cache_control)
        {
            body["system"] = system;
        }

        if !request.tools.is_empty() {
            let mut api_tools: Vec<serde_json::Value> = request
                .tools
                .iter()
                .map(|t| {
                    serde_json::json!({
                        "name": ProviderToolNameMapper::to_provider_name(&t.name),
                        "description": t.description,
                        "input_schema": t.input_schema,
                    })
                })
                .collect();
            if self.cache_hints.system_cache_control
                && let Some(last_tool) = api_tools.last_mut()
            {
                last_tool["cache_control"] = serde_json::json!({ "type": "ephemeral" });
            }
            body["tools"] = serde_json::Value::Array(api_tools);
            match request.options.tool_choice {
                ToolChoice::Auto => {}
                ToolChoice::None => body["tool_choice"] = serde_json::json!({ "type": "none" }),
                ToolChoice::Required => body["tool_choice"] = serde_json::json!({ "type": "any" }),
            }
        }

        if let Some(temp) = request.temperature {
            body["temperature"] = serde_json::json!(temp);
        }

        if !request.stop_sequences.is_empty() {
            body["stop_sequences"] = serde_json::json!(request.stop_sequences);
        }

        apply_anthropic_thinking(
            &mut body,
            &request,
            self.thinking_level_map.as_ref(),
            self.thinking_toggle,
        );
        apply_body_params(&mut body, &self.body_params, ANTHROPIC_RESERVED_BODY_PARAMS);

        let url = format!("{}/v1/messages", self.base_url);
        let mut req_builder = self
            .client
            .post(&url)
            .header("anthropic-version", ANTHROPIC_API_VERSION)
            .header("anthropic-beta", ANTHROPIC_BETA_HEADER)
            .header("content-type", "application/json");

        for (name, value) in anthropic_auth_headers(&self.auth)? {
            req_builder = req_builder.header(&name, &value);
        }
        for header in &self.headers {
            req_builder = req_builder.header(&header.name, &header.value);
        }

        let (tx, rx) = mpsc::channel(256);

        let request = req_builder.json(&body).build().map_err(MimirError::Http)?;
        let client = self.client.clone();
        Ok(CompletionStream::spawned(
            rx,
            |transport_cancel| async move {
                tokio::select! {
                    () = transport_cancel.cancelled() => {}
                    () = run_stream_request(client, request, tx) => {}
                }
            },
        ))
    }
}

async fn run_stream_request(
    client: reqwest::Client,
    request: reqwest::Request,
    tx: mpsc::Sender<StreamEvent>,
) {
    let Some(response) =
        crate::provider_http::execute_stream_request(&client, request, &tx, "Anthropic").await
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

    parse_byte_stream_with_idle_timeout(response.bytes_stream(), tx, STREAM_IDLE_TIMEOUT).await;
}

async fn parse_byte_stream_with_idle_timeout<S, B, E>(
    stream: S,
    tx: mpsc::Sender<StreamEvent>,
    idle_timeout: Duration,
) where
    S: futures::Stream<Item = std::result::Result<B, E>> + Unpin,
    B: AsRef<[u8]>,
    E: std::fmt::Display,
{
    let mut events = SseByteStream::new(stream, idle_timeout, "AnthropicMessages");
    let mut usage_state = AnthropicUsageState::default();

    drive_sse!(events.next_event(&tx), event_str, return, {
        if let Some(event) = parse_sse_event(&event_str, &mut usage_state) {
            if tx.send(event).await.is_err() {
                return;
            }
            if let Some(usage_event) = parse_message_start_usage_event(&event_str, &mut usage_state)
                && tx.send(usage_event).await.is_err()
            {
                return;
            }
        }
    });
}

#[derive(Clone, Copy, Default)]
struct AnthropicUsageState {
    input: u64,
    output: u64,
    cache_read: u64,
    cache_write: u64,
}

fn anthropic_instructions(
    request: &CompletionRequest,
    cache_stable: bool,
) -> Option<serde_json::Value> {
    let stable = request
        .instructions
        .stable
        .as_deref()
        .unwrap_or_default()
        .trim();
    if stable.is_empty() {
        return None;
    }
    let mut block = serde_json::json!({
        "type": "text",
        "text": stable,
    });
    if cache_stable {
        block["cache_control"] = serde_json::json!({ "type": "ephemeral" });
    }
    Some(serde_json::Value::Array(vec![block]))
}

fn mark_latest_message_cache_breakpoint(messages: &mut [serde_json::Value]) {
    for message in messages.iter_mut().rev() {
        let content = &mut message["content"];
        if let Some(text) = content.as_str().map(ToOwned::to_owned) {
            *content = serde_json::json!([{
                "type": "text",
                "text": text,
                "cache_control": { "type": "ephemeral" },
            }]);
            return;
        }
        if let Some(last_block) = content.as_array_mut().and_then(|blocks| blocks.last_mut()) {
            last_block["cache_control"] = serde_json::json!({ "type": "ephemeral" });
            return;
        }
    }
}

fn append_request_local_message(
    messages: &mut Vec<serde_json::Value>,
    request_local: Option<String>,
) {
    let Some(request_local) = request_local else {
        return;
    };
    messages.push(serde_json::json!({
        "role": "user",
        "content": [{ "type": "text", "text": request_local }],
    }));
}

fn anthropic_messages(messages: &[Message]) -> Vec<serde_json::Value> {
    let mut api_messages = Vec::new();
    let mut index = 0usize;
    while let Some(message) = messages.get(index) {
        if matches!(message, Message::ToolResult(_)) {
            let mut content = Vec::new();
            while let Some(Message::ToolResult(tool_result)) = messages.get(index) {
                content.push(anthropic_tool_result_block(tool_result));
                index = index.saturating_add(1);
            }
            api_messages.push(serde_json::json!({
                "role": "user",
                "content": content,
            }));
            continue;
        }
        if let Some(message) = anthropic_message(message) {
            api_messages.push(message);
        }
        index = index.saturating_add(1);
    }
    api_messages
}

fn anthropic_message(message: &Message) -> Option<serde_json::Value> {
    match message {
        Message::User(_) => Some(serde_json::json!({
            "role": "user",
            "content": anthropic_content(message.content()?),
        })),
        Message::Assistant(_) => Some(serde_json::json!({
            "role": "assistant",
            "content": anthropic_content(message.content()?),
        })),
        // Anthropic has no in-history system role; send host updates as user turns in chronological position.
        Message::System(_) => Some(serde_json::json!({
            "role": "user",
            "content": message.model_text(),
        })),
        Message::ToolResult(_) => None,
    }
}

fn anthropic_tool_result_block(tool_result: &ToolResultMessage) -> serde_json::Value {
    serde_json::json!({
        "type": "tool_result",
        "tool_use_id": tool_result.tool_call_id,
        "content": anthropic_tool_result_content(tool_result),
        "is_error": tool_result.is_error,
    })
}

fn anthropic_tool_result_content(tool_result: &ToolResultMessage) -> serde_json::Value {
    if !tool_result.has_model_images() {
        return serde_json::json!(tool_result.model_content_text());
    }
    serde_json::Value::Array(
        tool_result
            .model_content_blocks()
            .iter()
            .filter_map(anthropic_content_block)
            .collect(),
    )
}

fn anthropic_content(content: &MessageContent) -> serde_json::Value {
    match content {
        MessageContent::Text(text) => serde_json::json!(text),
        MessageContent::Blocks(blocks) => serde_json::Value::Array(
            blocks
                .iter()
                .filter_map(anthropic_content_block)
                .collect::<Vec<_>>(),
        ),
    }
}

fn anthropic_content_block(block: &ContentBlock) -> Option<serde_json::Value> {
    match block {
        ContentBlock::Text { text, .. } | ContentBlock::ModelContext { text } => {
            Some(serde_json::json!({
                "type": "text",
                "text": text,
            }))
        }
        ContentBlock::ToolCall {
            id,
            name,
            arguments,
            raw_arguments,
            ..
        } => Some(serde_json::json!({
            "type": "tool_use",
            "id": id,
            "name": ProviderToolNameMapper::to_provider_name(name),
            "input": crate::tool_args::tool_arguments_value(arguments, raw_arguments.as_deref()),
        })),
        ContentBlock::Thinking {
            thinking,
            signature,
            ..
        } => Some(serde_json::json!({
            "type": "thinking",
            "thinking": thinking,
            "signature": signature,
        })),
        ContentBlock::RedactedThinking { data } => Some(serde_json::json!({
            "type": "redacted_thinking",
            "data": data,
        })),
        ContentBlock::Image { source } => anthropic_image_source(source).map(|img_source| {
            serde_json::json!({
                "type": "image",
                "source": img_source,
            })
        }),
        ContentBlock::DisplayText { .. } => None,
    }
}

fn anthropic_image_source(source: &ImageSource) -> Option<serde_json::Value> {
    let media_type = crate::multimodal::image_source_media_type(source)?;
    let data = source.data.as_deref().filter(|d| !d.is_empty())?;

    Some(serde_json::json!({
        "type": "base64",
        "media_type": media_type,
        "data": data,
    }))
}

fn parse_sse_event(raw: &str, usage_state: &mut AnthropicUsageState) -> Option<StreamEvent> {
    let mut event_type = String::new();
    let mut data = String::new();

    for line in raw.lines() {
        if let Some(rest) = sse::field(line, "event") {
            event_type = rest.to_string();
        } else if let Some(rest) = sse::field(line, "data") {
            data = rest.to_string();
        }
    }

    let json: serde_json::Value = serde_json::from_str(&data).ok()?;

    match event_type.as_str() {
        "message_start" => {
            let msg = &json["message"];
            Some(StreamEvent::MessageStart {
                id: msg["id"].as_str().unwrap_or("").to_string(),
                model: msg["model"].as_str().unwrap_or("").to_string(),
            })
        }
        "content_block_start" => {
            let index = json["index"].as_u64().unwrap_or(0) as usize;
            let content_block = &json["content_block"];
            let block_type = content_block["type"].as_str().unwrap_or("text").to_string();
            let provider_data = match block_type.as_str() {
                "text" | "tool_use" | "thinking" => serde_json::Value::Null,
                _ => content_block.clone(),
            };
            Some(StreamEvent::ContentBlockStart {
                index,
                block_type,
                id: content_block["id"].as_str().map(String::from),
                name: content_block["name"]
                    .as_str()
                    .map(ProviderToolNameMapper::to_original_name),
                provider_data,
            })
        }
        "content_block_delta" => {
            let index = json["index"].as_u64().unwrap_or(0) as usize;
            let delta = &json["delta"];
            let delta_type = delta["type"].as_str().unwrap_or("");
            match delta_type {
                "text_delta" => Some(StreamEvent::TextDelta {
                    index,
                    text: delta["text"].as_str().unwrap_or("").to_string(),
                }),
                "input_json_delta" => Some(StreamEvent::InputJsonDelta {
                    index,
                    partial_json: delta["partial_json"].as_str().unwrap_or("").to_string(),
                }),
                "thinking_delta" => Some(StreamEvent::ThinkingDelta {
                    index,
                    thinking: delta["thinking"].as_str().unwrap_or("").to_string(),
                    kind: ThinkingKind::Full,
                }),
                "signature_delta" => Some(StreamEvent::ThinkingSignatureDelta {
                    index,
                    signature: delta["signature"].as_str().unwrap_or("").to_string(),
                }),
                _ => None,
            }
        }
        "content_block_stop" => {
            let index = json["index"].as_u64().unwrap_or(0) as usize;
            Some(StreamEvent::ContentBlockStop { index })
        }
        "message_delta" => {
            let stop_reason = json["delta"]["stop_reason"].as_str().and_then(|s| match s {
                "end_turn" => Some(StopReason::EndTurn),
                "max_tokens" => Some(StopReason::MaxTokens),
                "tool_use" => Some(StopReason::ToolUse),
                "stop_sequence" => Some(StopReason::StopSequence),
                _ => None,
            });
            let usage = json["usage"]
                .as_object()
                .map(|usage| anthropic_usage(usage, usage_state));
            Some(StreamEvent::MessageDelta { stop_reason, usage })
        }
        "message_stop" => Some(StreamEvent::MessageStop),
        "ping" => Some(StreamEvent::Ping),
        "error" => Some(StreamEvent::Error {
            failure: crate::provider_http::stream_failure(
                json["error"]["message"].as_str().unwrap_or("Unknown error"),
                false,
            ),
        }),
        _ => None,
    }
}

fn parse_message_start_usage_event(
    raw: &str,
    usage_state: &mut AnthropicUsageState,
) -> Option<StreamEvent> {
    let mut event_type = String::new();
    let mut data = String::new();

    for line in raw.lines() {
        if let Some(rest) = sse::field(line, "event") {
            event_type = rest.to_string();
        } else if let Some(rest) = sse::field(line, "data") {
            data = rest.to_string();
        }
    }
    if event_type != "message_start" {
        return None;
    }

    let json: serde_json::Value = serde_json::from_str(&data).ok()?;
    let usage = json["message"]["usage"].as_object()?;
    let mut usage = anthropic_usage(usage, usage_state);
    usage_state.output = 0;
    usage.output_tokens = 0;
    usage.total_tokens = usage.input_tokens;
    Some(StreamEvent::MessageDelta {
        stop_reason: None,
        usage: Some(usage),
    })
}

fn anthropic_usage(
    usage: &serde_json::Map<String, serde_json::Value>,
    state: &mut AnthropicUsageState,
) -> Usage {
    let previous = *state;
    let field = |name: &str, previous| {
        usage
            .get(name)
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(previous)
    };
    state.input = field("input_tokens", state.input);
    state.output = field("output_tokens", state.output);
    state.cache_read = field("cache_read_input_tokens", state.cache_read);
    state.cache_write = field("cache_creation_input_tokens", state.cache_write);

    let input_tokens = state
        .input
        .saturating_sub(previous.input)
        .saturating_add(state.cache_read.saturating_sub(previous.cache_read))
        .saturating_add(state.cache_write.saturating_sub(previous.cache_write));
    let output_tokens = state.output.saturating_sub(previous.output);
    Usage {
        input_tokens,
        output_tokens,
        cache_read_tokens: state.cache_read.saturating_sub(previous.cache_read),
        cache_write_tokens: state.cache_write.saturating_sub(previous.cache_write),
        total_tokens: input_tokens.saturating_add(output_tokens),
        provider_usage: anthropic_provider_usage(usage),
        ..Default::default()
    }
}

fn anthropic_provider_usage(
    usage: &serde_json::Map<String, serde_json::Value>,
) -> serde_json::Value {
    let mut provider_usage = serde_json::Map::new();
    let input_tokens = usage
        .get("input_tokens")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let mut cache_prompt_tokens = input_tokens;
    if let Some(read_tokens) = usage
        .get("cache_read_input_tokens")
        .and_then(serde_json::Value::as_u64)
        .filter(|tokens| *tokens > 0)
    {
        cache_prompt_tokens = cache_prompt_tokens.saturating_add(read_tokens);
        provider_usage.insert("cache_read_tokens".to_string(), read_tokens.into());
    }
    if let Some(write_tokens) = usage
        .get("cache_creation_input_tokens")
        .and_then(serde_json::Value::as_u64)
        .filter(|tokens| *tokens > 0)
    {
        cache_prompt_tokens = cache_prompt_tokens.saturating_add(write_tokens);
        provider_usage.insert("cache_write_tokens".to_string(), write_tokens.into());
    }
    if cache_prompt_tokens > 0 {
        provider_usage.insert(
            "cache_prompt_tokens".to_string(),
            cache_prompt_tokens.into(),
        );
    }
    provider_usage.insert(
        "anthropic".to_string(),
        serde_json::Value::Object(usage.clone()),
    );
    serde_json::Value::Object(provider_usage)
}

fn apply_anthropic_thinking(
    body: &mut serde_json::Value,
    request: &CompletionRequest,
    level_map: Option<&ThinkingLevelMap>,
    toggle: bool,
) {
    let effort = request.options.reasoning_effort;
    let budget = effort
        .and_then(|effort| level_map?.budget(effort))
        .or(request.options.thinking_budget);
    if effort == Some(ReasoningEffort::Off) {
        if toggle || level_map.is_some_and(|map| map.supports_effort(ReasoningEffort::Off)) {
            body["thinking"] = serde_json::json!({"type": "disabled"});
        }
    } else if let Some(level) = effort.and_then(|effort| level_map?.map(effort)) {
        body["thinking"] = serde_json::json!({"type": "adaptive"});
        body["output_config"]["effort"] = level;
    } else if let Some(budget) = budget {
        body["thinking"] = if budget == 0 {
            serde_json::json!({"type": "disabled"})
        } else {
            serde_json::json!({"type": "enabled", "budget_tokens": budget})
        };
    } else if toggle && effort.is_some() {
        body["thinking"] = serde_json::json!({"type": "adaptive"});
    }
}

const ANTHROPIC_RESERVED_BODY_PARAMS: &[&str] = &[
    "model",
    "max_tokens",
    "messages",
    "stream",
    "system",
    "tools",
    "tool_choice",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_space_after_a_field_name_is_optional() {
        for raw in [
            "event: message_stop\ndata: {}",
            "event:message_stop\ndata:{}",
        ] {
            let event = parse_sse_event(raw, &mut AnthropicUsageState::default());
            assert!(matches!(event, Some(StreamEvent::MessageStop)), "{raw}");
        }
    }
}
