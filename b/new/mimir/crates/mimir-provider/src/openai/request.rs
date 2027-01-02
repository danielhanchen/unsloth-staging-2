// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::body_params::apply_body_params;
use crate::registry::{ReasoningEffort, ThinkingLevelMap};
use crate::tool_args::tool_arguments_json;
use crate::tool_names::ProviderToolNameMapper;
use crate::{Auth, CompletionRequest, ToolChoice};
use mimir_types::{ContentBlock, Message, MessageContent};

#[cfg(test)]
pub(crate) fn build_body(
    request: &CompletionRequest,
    model: &str,
    replay_reasoning_content: bool,
    thinking_level_map: Option<&ThinkingLevelMap>,
    thinking_toggle: bool,
) -> serde_json::Value {
    build_body_with_params(
        request,
        model,
        replay_reasoning_content,
        thinking_level_map,
        thinking_toggle,
        &serde_json::Map::new(),
    )
}

fn chat_messages(
    request: &CompletionRequest,
    replay_reasoning_content: bool,
) -> Vec<serde_json::Value> {
    let mut messages = Vec::new();
    if let Some(system) = &request.instructions.stable {
        messages.push(serde_json::json!({
            "role": "system",
            "content": system,
        }));
    }

    let mut tool_image_messages = Vec::new();
    for message in &request.messages {
        // Chat Completions requires every parallel tool result before a user message.
        if !matches!(message, Message::ToolResult(_)) {
            messages.append(&mut tool_image_messages);
        }
        match message {
            Message::User(_) => messages.push(serde_json::json!({
                "role": "user",
                "content": user_content(message),
            })),
            Message::Assistant(assistant) => {
                let tool_calls = assistant_tool_calls(&assistant.content);
                let reasoning = replay_reasoning_content
                    .then(|| assistant_reasoning(&assistant.content))
                    .filter(|text| !text.is_empty());
                let mut api_message = serde_json::json!({
                    "role": "assistant",
                    "content": message.model_text(),
                });
                if !tool_calls.is_empty() {
                    api_message["tool_calls"] = serde_json::json!(tool_calls);
                    if api_message["content"] == "" {
                        api_message
                            .as_object_mut()
                            .expect("message object")
                            .remove("content");
                    }
                }
                if let Some(reasoning) = reasoning {
                    api_message["reasoning_content"] = serde_json::json!(reasoning);
                }
                match messages.last_mut() {
                    Some(last)
                        if last["role"] == "assistant" && last.get("tool_calls").is_none() =>
                    {
                        join_assistant_message(last, api_message);
                    }
                    _ => messages.push(api_message),
                }
            }
            Message::System(_) => append_host_update(&mut messages, &message.model_text()),
            Message::ToolResult(result) => {
                messages.push(serde_json::json!({
                    "role": "tool",
                    "tool_call_id": result.tool_call_id,
                    "content": result.model_content_text(),
                }));
                if let mimir_types::ToolResultContent::Blocks(blocks) = &result.content {
                    let images: Vec<_> = blocks.iter().filter_map(image_content).collect();
                    if !images.is_empty() {
                        let mut content = vec![serde_json::json!({
                            "type": "text",
                            "text": format!(
                                "Images from tool result {} ({}):",
                                result.tool_call_id, result.tool_name
                            ),
                        })];
                        content.extend(images);
                        tool_image_messages.push(serde_json::json!({
                            "role": "user",
                            "content": content,
                        }));
                    }
                }
            }
        }
    }
    messages.append(&mut tool_image_messages);
    if let Some(context) = request.request_local_instructions() {
        append_host_update(&mut messages, &context);
    }
    messages
}

/// Servers refuse two assistant messages in a row at the end of a request.
fn join_assistant_message(last: &mut serde_json::Value, mut next: serde_json::Value) {
    for field in ["reasoning_content", "content"] {
        let Some(serde_json::Value::String(text)) = next.get_mut(field).map(std::mem::take) else {
            continue;
        };
        match last.get_mut(field) {
            Some(serde_json::Value::String(content)) => content.push_str(&text),
            _ => last[field] = text.into(),
        }
    }
    if let Some(tool_calls) = next.get_mut("tool_calls") {
        last["tool_calls"] = tool_calls.take();
    }
}

/// Some chat templates reject mid-conversation `system` messages or a user turn after tool results.
fn append_host_update(messages: &mut Vec<serde_json::Value>, text: &str) {
    if let Some(last) = messages.last_mut()
        && matches!(last["role"].as_str(), Some("user" | "tool"))
    {
        match &mut last["content"] {
            serde_json::Value::String(content) => {
                content.push_str("\n\n");
                content.push_str(text);
                return;
            }
            serde_json::Value::Array(parts) => {
                parts.push(serde_json::json!({ "type": "text", "text": text }));
                return;
            }
            _ => {}
        }
    }
    messages.push(serde_json::json!({
        "role": "user",
        "content": text,
    }));
}

pub(crate) fn build_body_with_params(
    request: &CompletionRequest,
    model: &str,
    replay_reasoning_content: bool,
    thinking_level_map: Option<&ThinkingLevelMap>,
    thinking_toggle: bool,
    body_params: &serde_json::Map<String, serde_json::Value>,
) -> serde_json::Value {
    let api_messages = chat_messages(request, replay_reasoning_content);
    let mut body = serde_json::json!({
        "model": model,
        "messages": api_messages,
        "max_tokens": request.max_tokens,
        "stream": true,
        "stream_options": { "include_usage": true },
    });

    if let Some(temp) = request.temperature {
        body["temperature"] = serde_json::json!(temp);
    }

    if let Some(service_tier) = request.options.openai.service_tier {
        body["service_tier"] = serde_json::json!(service_tier.as_str());
    }

    apply_thinking_options(&mut body, request, thinking_level_map, thinking_toggle);

    apply_cache_hints(&mut body, request);

    apply_tools(&mut body, request);

    apply_body_params(
        &mut body,
        body_params,
        CHAT_COMPLETIONS_RESERVED_BODY_PARAMS,
    );

    allow_parallel_tool_calls(&mut body, request);

    body
}

fn apply_tools(body: &mut serde_json::Value, request: &CompletionRequest) {
    if request.tools.is_empty() {
        return;
    }
    let tools = request
        .tools
        .iter()
        .map(|tool| {
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": ProviderToolNameMapper::to_provider_name(&tool.name),
                    "description": tool.description,
                    "parameters": tool.input_schema,
                }
            })
        })
        .collect::<Vec<_>>();
    body["tools"] = serde_json::Value::Array(tools);
    match request.options.tool_choice {
        ToolChoice::Auto => {}
        ToolChoice::None => body["tool_choice"] = serde_json::json!("none"),
        ToolChoice::Required => body["tool_choice"] = serde_json::json!("required"),
    }
}

/// llama-server allows one tool call per response unless asked; set after body params so they can disable it.
fn allow_parallel_tool_calls(body: &mut serde_json::Value, request: &CompletionRequest) {
    if request.tools.is_empty() || matches!(request.options.tool_choice, ToolChoice::None) {
        return;
    }
    if let Some(body) = body.as_object_mut() {
        body.entry("parallel_tool_calls")
            .or_insert(serde_json::Value::Bool(true));
    }
}

const CHAT_COMPLETIONS_RESERVED_BODY_PARAMS: &[&str] = &[
    "model",
    "messages",
    "max_tokens",
    "max_completion_tokens",
    "stream",
    "stream_options",
    "tools",
    "tool_choice",
    "prompt_cache_key",
    "session_id",
    "cache_prompt",
];

fn apply_thinking_options(
    body: &mut serde_json::Value,
    request: &CompletionRequest,
    thinking_level_map: Option<&ThinkingLevelMap>,
    thinking_toggle: bool,
) {
    if let Some(effort) = request
        .options
        .reasoning_effort
        .and_then(|effort| thinking_level_map?.map(effort))
    {
        body["reasoning_effort"] = serde_json::json!(effort);
    }
    if thinking_toggle && let Some(effort) = request.options.reasoning_effort {
        body["enable_thinking"] = serde_json::json!(effort != ReasoningEffort::Off);
    }
}

/// Local servers hand the thinking switch to the chat template only from
/// `chat_template_kwargs`. A value set in the model's body params stays.
pub(crate) fn pass_thinking_to_template(body: &mut serde_json::Value) {
    let Some(enabled) = body.get("enable_thinking").cloned() else {
        return;
    };
    if body.get("chat_template_kwargs").is_none() {
        body["chat_template_kwargs"] = serde_json::json!({});
    }
    if let Some(options) = body["chat_template_kwargs"].as_object_mut() {
        options.entry("enable_thinking").or_insert(enabled);
    }
}

fn apply_cache_hints(body: &mut serde_json::Value, request: &CompletionRequest) {
    let prompt_cache_key = request
        .options
        .cache_affinity
        .prompt_cache_key
        .as_deref()
        .filter(|key| !key.trim().is_empty());

    if let Some(prompt_cache_key) = prompt_cache_key {
        body["prompt_cache_key"] = serde_json::json!(prompt_cache_key);
    }

    if let Some(session_id) = request
        .options
        .cache_affinity
        .provider_session_id
        .as_deref()
        .filter(|session_id| !session_id.trim().is_empty())
    {
        body["session_id"] = serde_json::json!(session_id);
    }

    if request.options.local_cache_prompt {
        body["cache_prompt"] = serde_json::json!(true);
    }
}

fn user_content(message: &Message) -> serde_json::Value {
    let Some(MessageContent::Blocks(blocks)) = message.content() else {
        return serde_json::json!(message.model_text());
    };
    if !blocks
        .iter()
        .any(|block| matches!(block, ContentBlock::Image { .. }))
    {
        return serde_json::json!(message.model_text());
    }

    let mut content = Vec::new();
    let text = message.model_text();
    if !text.is_empty() {
        content.push(serde_json::json!({ "type": "text", "text": text }));
    }
    content.extend(blocks.iter().filter_map(image_content));
    serde_json::Value::Array(content)
}

fn image_content(block: &ContentBlock) -> Option<serde_json::Value> {
    let ContentBlock::Image { source } = block else {
        return None;
    };
    let mut image_url = serde_json::json!({
        "url": crate::multimodal::image_source_data_url(source)?,
    });
    if let Some(detail) = source.detail {
        image_url["detail"] = serde_json::json!(detail.as_str());
    }
    Some(serde_json::json!({
        "type": "image_url",
        "image_url": image_url,
    }))
}

pub(crate) fn auth_header(auth: &Auth) -> Option<String> {
    match auth {
        Auth::ApiKey(key) | Auth::Bearer(key) => Some(format!("Bearer {key}")),
        Auth::None => None,
    }
}

fn assistant_tool_calls(content: &MessageContent) -> Vec<serde_json::Value> {
    let MessageContent::Blocks(blocks) = content else {
        return Vec::new();
    };

    blocks
        .iter()
        .filter_map(|block| {
            if let ContentBlock::ToolCall {
                id,
                name,
                arguments,
                raw_arguments,
                ..
            } = block
            {
                Some(serde_json::json!({
                    "id": id,
                    "type": "function",
                    "function": {
                        "name": ProviderToolNameMapper::to_provider_name(name),
                        "arguments": tool_arguments_json(arguments, raw_arguments.as_deref()),
                    }
                }))
            } else {
                None
            }
        })
        .collect()
}

fn assistant_reasoning(content: &MessageContent) -> String {
    let MessageContent::Blocks(blocks) = content else {
        return String::new();
    };

    blocks
        .iter()
        .filter_map(|block| {
            if let ContentBlock::Thinking { thinking, .. } = block {
                Some(thinking.as_str())
            } else {
                None
            }
        })
        .collect::<Vec<_>>()
        .join("")
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir_types::{ImageSource, ProviderMetadata, ThinkingKind};

    #[test]
    fn a_local_server_gets_the_thinking_switch_for_its_template() {
        for (mut body, expected) in [
            (
                serde_json::json!({"enable_thinking": false}),
                serde_json::json!({"enable_thinking": false}),
            ),
            (
                serde_json::json!({"enable_thinking": true, "chat_template_kwargs": {"enable_thinking": false, "x": 1}}),
                serde_json::json!({"enable_thinking": false, "x": 1}),
            ),
            (serde_json::json!({}), serde_json::Value::Null),
        ] {
            pass_thinking_to_template(&mut body);
            assert_eq!(body["chat_template_kwargs"], expected);
        }
    }

    #[test]
    fn replay_reasoning_content_when_enabled() {
        let mut request = CompletionRequest::new("local");
        request.messages.push(Message::assistant_blocks(vec![
            ContentBlock::Thinking {
                thinking: "thinking".to_string(),
                signature: String::new(),
                kind: ThinkingKind::Hidden,
                duration_ms: 0,

                provider_metadata: ProviderMetadata::default(),
            },
            ContentBlock::Text {
                text: "Hello".to_string(),
                provider_metadata: ProviderMetadata::default(),
            },
        ]));

        let body = build_body(&request, "local", true, None, false);

        assert_eq!(body["messages"][0]["content"], "Hello");
        assert_eq!(body["messages"][0]["reasoning_content"], "thinking");
    }

    #[test]
    fn pieces_of_one_reply_travel_as_one_message() {
        let piece = |thought: &str, text: &str| {
            Message::assistant_blocks(vec![
                ContentBlock::Thinking {
                    thinking: thought.to_string(),
                    signature: String::new(),
                    kind: ThinkingKind::Hidden,
                    duration_ms: 0,

                    provider_metadata: ProviderMetadata::default(),
                },
                ContentBlock::Text {
                    text: text.to_string(),
                    provider_metadata: ProviderMetadata::default(),
                },
            ])
        };
        let call = Message::assistant_blocks(vec![ContentBlock::ToolCall {
            raw_arguments: None,
            id: "call-1".to_string(),
            name: "read_file".to_string(),
            arguments: serde_json::json!({}),
            invocation: None,
            provider_data: serde_json::Value::Null,
            provider_metadata: ProviderMetadata::default(),
        }]);
        let mut request = CompletionRequest::new("local");
        request.messages = vec![
            Message::user("Tell a story"),
            piece("A tale", "Once "),
            piece(" of old.", "upon a"),
            Message::assistant(" time."),
            call,
            Message::tool_result("call-1", "read_file", "1|x", false),
            Message::assistant("The end."),
        ];

        let body = build_body(&request, "local", true, None, false);

        let messages = body["messages"].as_array().unwrap();
        let roles = messages
            .iter()
            .map(|message| message["role"].as_str().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(roles, ["user", "assistant", "tool", "assistant"]);
        assert_eq!(messages[1]["content"], "Once upon a time.");
        assert_eq!(messages[1]["reasoning_content"], "A tale of old.");
        assert_eq!(messages[1]["tool_calls"][0]["id"], "call-1");
    }

    #[test]
    fn omit_reasoning_content_when_replay_is_disabled() {
        let mut request = CompletionRequest::new("openai");
        request.messages.push(Message::assistant_blocks(vec![
            ContentBlock::Thinking {
                thinking: "thinking".to_string(),
                signature: String::new(),
                kind: ThinkingKind::Hidden,
                duration_ms: 0,

                provider_metadata: ProviderMetadata::default(),
            },
            ContentBlock::Text {
                text: "Hello".to_string(),
                provider_metadata: ProviderMetadata::default(),
            },
        ]));

        let body = build_body(&request, "openai", false, None, false);

        assert_eq!(body["messages"][0]["content"], "Hello");
        assert!(body["messages"][0]["reasoning_content"].is_null());
    }

    #[test]
    fn tool_result_images_follow_all_parallel_results() {
        for following_message in [
            None,
            Some(Message::assistant("seen")),
            Some(Message::user("next")),
        ] {
            let mut request = CompletionRequest::new("local");
            request.messages.push(Message::assistant_blocks(
                ["image-1", "text-2", "image-3"]
                    .into_iter()
                    .map(|id| ContentBlock::ToolCall {
                        raw_arguments: None,
                        id: id.to_string(),
                        name: "view_image".to_string(),
                        arguments: serde_json::json!({}),
                        invocation: None,
                        provider_data: serde_json::Value::Null,
                        provider_metadata: ProviderMetadata::default(),
                    })
                    .collect(),
            ));
            for id in ["image-1", "text-2", "image-3"] {
                let content = if id == "text-2" {
                    mimir_types::ToolResultContent::Text("plain result".to_string())
                } else {
                    mimir_types::ToolResultContent::Blocks(vec![
                        ContentBlock::Text {
                            text: "image result".to_string(),
                            provider_metadata: ProviderMetadata::default(),
                        },
                        ContentBlock::Image {
                            source: ImageSource {
                                source_type: "base64".to_string(),
                                media_type: Some("image/png".to_string()),
                                data: Some(id.to_string()),
                                url: None,
                                detail: Some(mimir_types::ImageDetail::High),
                            },
                        },
                    ])
                };
                request.messages.push(Message::tool_result_with_details(
                    id, "view_image", content, false,
                    serde_json::json!({mimir_types::TOOL_RESULT_MODEL_GUIDANCE_KEY: "inspect carefully"}),
                ));
            }
            if let Some(message) = following_message.clone() {
                request.messages.push(message);
            }
            let body = build_body(&request, "local", false, None, false);
            let messages = body["messages"].as_array().unwrap();
            assert_eq!(messages.len(), 6 + usize::from(following_message.is_some()));
            for (index, id) in ["image-1", "text-2", "image-3"].into_iter().enumerate() {
                assert_eq!(messages[index + 1]["role"], "tool");
                assert_eq!(messages[index + 1]["tool_call_id"], id);
                assert_eq!(
                    messages[index + 1]["content"],
                    if id == "text-2" {
                        "plain result\n\ninspect carefully"
                    } else {
                        "image result\n\ninspect carefully"
                    }
                );
            }
            for (index, id) in ["image-1", "image-3"].into_iter().enumerate() {
                let image_message = &messages[index + 4];
                assert_eq!(image_message["role"], "user");
                assert_eq!(
                    image_message["content"][0]["text"],
                    format!("Images from tool result {id} (view_image):")
                );
                assert_eq!(
                    image_message["content"][1],
                    serde_json::json!({
                        "type": "image_url",
                        "image_url": {"url": format!("data:image/png;base64,{id}"), "detail": "high"},
                    })
                );
            }
            if let Some(message) = following_message {
                assert_eq!(messages[6]["content"], message.model_text());
            }
        }
    }

    #[test]
    fn user_image_blocks_are_sent_as_chat_completion_multimodal_content() {
        let mut request = CompletionRequest::new("local");
        request.messages.push(Message::user_blocks(vec![
            ContentBlock::DisplayText {
                text: "look [Image #1]".to_string(),
            },
            ContentBlock::ModelContext {
                text: "look [Image #1]".to_string(),
            },
            ContentBlock::Image {
                source: ImageSource {
                    source_type: "base64".to_string(),
                    media_type: Some("image/png".to_string()),
                    data: Some("abc123".to_string()),
                    url: None,

                    detail: Some(mimir_types::ImageDetail::High),
                },
            },
        ]));

        let body = build_body(&request, "gpt-4o", false, None, false);

        assert_eq!(body["messages"][0]["content"][0]["type"], "text");
        assert_eq!(body["messages"][0]["content"][0]["text"], "look [Image #1]");
        assert_eq!(body["messages"][0]["content"][1]["type"], "image_url");
        assert_eq!(
            body["messages"][0]["content"][1]["image_url"]["url"],
            "data:image/png;base64,abc123"
        );

        assert_eq!(
            body["messages"][0]["content"][1]["image_url"]["detail"],
            "high"
        );
    }

    #[test]
    fn host_updates_join_the_message_they_follow_and_never_use_the_system_role() {
        let mut request = CompletionRequest::new("local");
        request.instructions.stable = Some("stable".to_string());
        request.messages = vec![
            Message::user("fix it"),
            Message::system("<runtime_context reset=\"true\">mode</runtime_context>"),
            Message::assistant_blocks(vec![ContentBlock::ToolCall {
                raw_arguments: None,
                id: "call-1".to_string(),
                name: "read_file".to_string(),
                arguments: serde_json::json!({}),
                invocation: None,
                provider_data: serde_json::Value::Null,
                provider_metadata: ProviderMetadata::default(),
            }]),
            Message::tool_result("call-1", "read_file", "1|x", false),
            Message::system("<runtime_context reset=\"false\">delta</runtime_context>"),
            Message::assistant("done"),
            Message::system("continue"),
        ];

        let first = build_body(&request, "local", false, None, false);
        let messages = first["messages"].as_array().unwrap();
        let roles = messages
            .iter()
            .map(|message| message["role"].as_str().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(
            roles,
            ["system", "user", "assistant", "tool", "assistant", "user"]
        );
        assert_eq!(
            messages[1]["content"],
            "fix it\n\n<runtime_context reset=\"true\">mode</runtime_context>"
        );
        assert_eq!(
            messages[3]["content"],
            "1|x\n\n<runtime_context reset=\"false\">delta</runtime_context>"
        );
        assert_eq!(messages[5]["content"], "continue");

        request.messages.push(Message::user("next"));
        let second = build_body(&request, "local", false, None, false);
        assert!(second["messages"].as_array().unwrap().starts_with(messages));
    }
    #[test]
    fn ollama_flash_models_serialize_max_reasoning_effort() {
        let map = ThinkingLevelMap::from_effort_values(["low", "high", "max"]);
        for model in ["glm-5.3-flash", "deepseek-v4.1-flash"] {
            let mut request = CompletionRequest::new(model);
            request.options.reasoning_effort = Some(ReasoningEffort::Max);
            let body = build_body(&request, model, false, Some(&map), false);
            assert_eq!(body["model"], model);
            assert_eq!(body["reasoning_effort"], "max");
        }
    }

    #[test]
    fn reasoning_controls_emit_only_declared_chat_completion_fields() {
        use crate::registry::ThinkingLevelValue;
        let mut map = ThinkingLevelMap::from_effort_values(["high", "max"]);
        map.medium = Some(ThinkingLevelValue::Number(100.into()));
        for model in [
            "gpt-5.5",
            "glm-5.2-urg",
            "openrouter/anthropic/claude",
            "deepseek-v4",
            "qwen3.7-max",
        ] {
            let mut request = CompletionRequest::new(model);
            for (effort, expected) in [
                (ReasoningEffort::Off, None),
                (ReasoningEffort::Low, None),
                (ReasoningEffort::Medium, Some(serde_json::json!(100))),
                (ReasoningEffort::High, Some(serde_json::json!("high"))),
                (ReasoningEffort::Max, Some(serde_json::json!("max"))),
            ] {
                request.options.reasoning_effort = Some(effort);
                let body = build_body(&request, model, false, Some(&map), false);
                assert_eq!(body.get("reasoning_effort"), expected.as_ref(), "{model}");
                assert!(body.get("enable_thinking").is_none());
                let unknown = build_body(&request, model, false, None, false);
                assert!(unknown.get("reasoning_effort").is_none());
                assert!(unknown.get("enable_thinking").is_none());
                let toggle = build_body(&request, model, false, None, true);
                assert_eq!(toggle["enable_thinking"], effort != ReasoningEffort::Off);
                assert!(toggle.get("reasoning_effort").is_none());
            }
            request.options.reasoning_effort = None;
            for budget in [1024, 4096, 8192, 32768] {
                request.options.thinking_budget = Some(budget);
                let body = build_body(&request, model, false, Some(&map), true);
                assert!(body.get("reasoning_effort").is_none());
                assert!(body.get("enable_thinking").is_none());
            }
        }
    }

    #[test]
    fn service_tier_is_sent_for_chat_completions() {
        let mut request = CompletionRequest::new("gpt-5.5");
        request.options.openai.service_tier = Some(crate::OpenAiServiceTier::Flex);

        let body = build_body(&request, "gpt-5.5", false, None, false);

        assert_eq!(body["service_tier"], "flex");
    }

    #[test]
    fn tool_requests_allow_parallel_calls_unless_a_body_param_disables_them() {
        let mut request = CompletionRequest::new("local");
        assert!(
            build_body(&request, "local", false, None, false)
                .get("parallel_tool_calls")
                .is_none()
        );
        request.tools.push(mimir_types::ToolDefinition {
            name: "read_file".to_string(),
            description: "Read a file".to_string(),
            input_schema: serde_json::json!({"type": "object"}),
        });
        assert_eq!(
            build_body(&request, "local", false, None, false)["parallel_tool_calls"],
            true
        );
        let mut params = serde_json::Map::new();
        params.insert("parallel_tool_calls".to_string(), serde_json::json!(false));
        assert_eq!(
            build_body_with_params(&request, "local", false, None, false, &params)["parallel_tool_calls"],
            false
        );
    }

    #[test]
    fn session_only_cache_hints_do_not_emit_prompt_cache_key() {
        let mut request = CompletionRequest::new("local");
        request.options.cache_affinity.provider_session_id = Some("mimir-session".to_string());

        let body = build_body(&request, "local", true, None, false);

        assert!(body.get("prompt_cache_key").is_none());
        assert_eq!(body["session_id"], "mimir-session");
    }

    #[test]
    fn tool_call_replay_serializes_arguments_matrix() {
        let cases = [
            (
                "tool_call_replay_preserves_null_arguments",
                serde_json::Value::Null,
                serde_json::Value::Null,
            ),
            (
                "tool_call_replay_preserves_object_arguments",
                serde_json::json!({ "file_path": "vm.js", "content": "code" }),
                serde_json::json!({ "file_path": "vm.js", "content": "code" }),
            ),
        ];

        for (label, arguments, expected_wire_arguments) in cases {
            let mut request = CompletionRequest::new("local");
            request
                .messages
                .push(Message::assistant_blocks(vec![ContentBlock::ToolCall {
                    raw_arguments: None,
                    invocation: None,
                    id: "call-1".to_string(),
                    name: "Write".to_string(),
                    arguments,
                    provider_data: serde_json::Value::Null,
                    provider_metadata: ProviderMetadata::default(),
                }]));

            let body = build_body(&request, "local", false, None, false);
            let wire_arguments = body["messages"][0]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .expect("wire arguments should be JSON text");
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(wire_arguments)
                    .expect("wire arguments should contain valid JSON"),
                expected_wire_arguments,
                "{label}"
            );
        }
    }
}
