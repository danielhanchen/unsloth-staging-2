// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::CompletionRequest;
use crate::body_params::apply_body_params;
use crate::registry::{ReasoningEffort, ThinkingLevelMap};
use crate::tool_names::ProviderToolNameMapper;
use mimir_types::{ContentBlock, ImageSource, Message, MessageContent, ToolResultMessage};
use std::collections::HashMap;

pub(crate) fn build_body(
    request: &CompletionRequest,
    thinking_level_map: Option<&ThinkingLevelMap>,
    thinking_toggle: bool,
    body_params: &serde_json::Map<String, serde_json::Value>,
) -> serde_json::Value {
    let tool_name_map = tool_name_map(&request.messages);
    let mut contents = gemini_contents(&request.messages, &tool_name_map);
    if let Some(context) = request.request_local_instructions() {
        contents.push(serde_json::json!({
            "role": "user",
            "parts": [{ "text": context }],
        }));
    }

    let mut body = serde_json::json!({
        "contents": contents,
        "generationConfig": {
            "maxOutputTokens": request.max_tokens,
        },
    });

    if let Some(system) = request.instructions.stable.as_deref() {
        body["systemInstruction"] = serde_json::json!({
            "parts": [{ "text": system }],
        });
    }

    if let Some(temp) = request.temperature {
        body["generationConfig"]["temperature"] = serde_json::json!(temp);
    }

    if !request.stop_sequences.is_empty() {
        body["generationConfig"]["stopSequences"] = serde_json::json!(request.stop_sequences);
    }

    if let Some(thinking_config) = thinking_config(request, thinking_level_map, thinking_toggle) {
        body["generationConfig"]["thinkingConfig"] = thinking_config;
    }

    if !request.tools.is_empty() {
        let function_declarations = request
            .tools
            .iter()
            .map(|tool| {
                serde_json::json!({
                    "name": ProviderToolNameMapper::to_provider_name(&tool.name),
                    "description": tool.description,
                    "parameters": tool.input_schema,
                })
            })
            .collect::<Vec<_>>();
        body["tools"] = serde_json::json!([{
            "functionDeclarations": function_declarations,
        }]);
        match request.options.tool_choice {
            crate::ToolChoice::Auto => {}
            crate::ToolChoice::None => {
                body["toolConfig"] = serde_json::json!({
                    "functionCallingConfig": { "mode": "NONE" }
                });
            }
            crate::ToolChoice::Required => {
                body["toolConfig"] = serde_json::json!({
                    "functionCallingConfig": { "mode": "ANY" }
                });
            }
        }
    }

    body["safetySettings"] = serde_json::json!([
        { "category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH" },
        { "category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_ONLY_HIGH" },
        { "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_ONLY_HIGH" },
        { "category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_ONLY_HIGH" },
    ]);

    apply_google_body_params(&mut body, body_params);
    body
}

fn thinking_config(
    request: &CompletionRequest,
    thinking_level_map: Option<&ThinkingLevelMap>,
    thinking_toggle: bool,
) -> Option<serde_json::Value> {
    let requested = request.options.reasoning_effort;
    let mapped_budget = requested.and_then(|effort| thinking_level_map?.budget(effort));
    let budget = mapped_budget.or(request.options.thinking_budget);
    let level = requested.and_then(|effort| thinking_level_map?.map(effort));
    let mut config = serde_json::Map::new();
    if requested == Some(ReasoningEffort::Off) {
        // Omission leaves Google's default thinking active; zero actually disables it.
        if thinking_toggle || mapped_budget == Some(0) {
            config.insert("thinkingBudget".into(), serde_json::json!(0));
        } else if let Some(level) = level {
            config.insert("thinkingLevel".into(), level);
        }
    } else if let Some(level) = level {
        config.insert("thinkingLevel".into(), level);
        config.insert("includeThoughts".into(), serde_json::json!(true));
    } else if let Some(budget) = budget {
        config.insert("thinkingBudget".into(), serde_json::json!(budget));
        config.insert("includeThoughts".into(), serde_json::json!(budget != 0));
    } else if thinking_toggle && requested.is_some() {
        config.insert("thinkingBudget".into(), serde_json::json!(-1));
        config.insert("includeThoughts".into(), serde_json::json!(true));
    }

    (!config.is_empty()).then_some(serde_json::Value::Object(config))
}

fn apply_google_body_params(
    body: &mut serde_json::Value,
    params: &serde_json::Map<String, serde_json::Value>,
) {
    let mut top_level_params = serde_json::Map::new();
    for (key, value) in params {
        if key == "generationConfig" {
            if let Some(params) = value.as_object() {
                apply_body_params(
                    &mut body["generationConfig"],
                    params,
                    GOOGLE_GENERATION_CONFIG_RESERVED_PARAMS,
                );
            }
        } else if GOOGLE_GENERATION_CONFIG_BODY_PARAMS.contains(&key.as_str()) {
            let mut params = serde_json::Map::new();
            params.insert(key.clone(), value.clone());
            apply_body_params(
                &mut body["generationConfig"],
                &params,
                GOOGLE_GENERATION_CONFIG_RESERVED_PARAMS,
            );
        } else {
            top_level_params.insert(key.clone(), value.clone());
        }
    }
    apply_body_params(body, &top_level_params, GOOGLE_RESERVED_BODY_PARAMS);
}

const GOOGLE_RESERVED_BODY_PARAMS: &[&str] = &[
    "contents",
    "systemInstruction",
    "tools",
    "toolConfig",
    "safetySettings",
    "generationConfig",
];

const GOOGLE_GENERATION_CONFIG_RESERVED_PARAMS: &[&str] =
    &["maxOutputTokens", "temperature", "stopSequences"];

const GOOGLE_GENERATION_CONFIG_BODY_PARAMS: &[&str] = &[
    "thinkingConfig",
    "topP",
    "topK",
    "candidateCount",
    "responseMimeType",
    "responseSchema",
];

fn gemini_contents(
    messages: &[Message],
    tool_name_map: &HashMap<String, String>,
) -> Vec<serde_json::Value> {
    let mut contents = Vec::new();
    let mut index = 0usize;
    while let Some(message) = messages.get(index) {
        if matches!(message, Message::ToolResult(_)) {
            let mut parts = Vec::new();
            while let Some(Message::ToolResult(tool_result)) = messages.get(index) {
                parts.extend(function_response_parts(tool_result, tool_name_map));
                index = index.saturating_add(1);
            }
            contents.push(serde_json::json!({
                "role": "user",
                "parts": parts,
            }));
            continue;
        }

        match message {
            Message::User(_) => push_user(message, &mut contents),
            Message::Assistant(_) => push_assistant(message, &mut contents),
            // Gemini only supports system instructions outside history, so updates go in as user turns.
            Message::System(_) => contents.push(serde_json::json!({
                "role": "user",
                "parts": [{ "text": message.model_text() }],
            })),
            Message::ToolResult(_) => {}
        }
        index = index.saturating_add(1);
    }
    contents
}

fn function_response_parts(
    tool_result: &ToolResultMessage,
    tool_name_map: &HashMap<String, String>,
) -> Vec<serde_json::Value> {
    let func_name = tool_name_map
        .get(&tool_result.tool_call_id)
        .cloned()
        .unwrap_or_else(|| ProviderToolNameMapper::to_provider_name(&tool_result.tool_name));
    let mut parts = vec![serde_json::json!({
        "functionResponse": {
            "name": func_name,
            "response": {
                "content": tool_result.model_content_text(),
            },
        },
    })];
    if tool_result.has_model_images() {
        parts.extend(
            tool_result
                .model_content_blocks()
                .into_iter()
                .filter_map(|block| {
                    if let ContentBlock::Image { source } = block {
                        image_part(&source)
                    } else {
                        None
                    }
                }),
        );
    }
    parts
}

fn tool_name_map(messages: &[Message]) -> HashMap<String, String> {
    messages
        .iter()
        .flat_map(|message| match message.content() {
            Some(MessageContent::Blocks(blocks)) => blocks
                .iter()
                .filter_map(|block| {
                    if let ContentBlock::ToolCall { id, name, .. } = block {
                        Some((id.clone(), ProviderToolNameMapper::to_provider_name(name)))
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>(),
            _ => Vec::new(),
        })
        .collect()
}

fn push_user(message: &Message, contents: &mut Vec<serde_json::Value>) {
    let mut parts = Vec::new();
    if let Some(MessageContent::Blocks(blocks)) = message.content() {
        for block in blocks {
            match block {
                ContentBlock::Text { text, .. } | ContentBlock::ModelContext { text } => {
                    parts.push(serde_json::json!({ "text": text }));
                }
                ContentBlock::Image { source } => {
                    if let Some(part) = image_part(source) {
                        parts.push(part);
                    }
                    // Omit malformed images rather than failing the entire request
                }
                ContentBlock::DisplayText { .. }
                | ContentBlock::ToolCall { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::RedactedThinking { .. } => {}
            }
        }
    } else {
        parts.push(serde_json::json!({ "text": message.model_text() }));
    }

    if !parts.is_empty() {
        contents.push(serde_json::json!({
            "role": "user",
            "parts": parts,
        }));
    }
}

fn image_part(source: &ImageSource) -> Option<serde_json::Value> {
    let media_type = crate::multimodal::image_source_media_type(source)?;
    let data = source.data.as_deref().filter(|data| !data.is_empty())?;

    Some(serde_json::json!({
        "inlineData": {
            "mimeType": media_type,
            "data": data,
        },
    }))
}

fn push_assistant(message: &Message, contents: &mut Vec<serde_json::Value>) {
    let mut parts = Vec::new();
    if let Some(MessageContent::Blocks(blocks)) = message.content() {
        for block in blocks {
            match block {
                ContentBlock::Text { text, .. } => {
                    parts.push(serde_json::json!({ "text": text }));
                }
                ContentBlock::ModelContext { text } => {
                    parts.push(serde_json::json!({ "text": text }));
                }
                ContentBlock::DisplayText { .. } => {}
                ContentBlock::ToolCall {
                    name,
                    arguments,
                    raw_arguments,
                    provider_data,
                    ..
                } => parts.push(function_call_part(
                    name,
                    &crate::tool_args::tool_arguments_value(arguments, raw_arguments.as_deref()),
                    provider_data,
                )),
                _ => {}
            }
        }
    } else {
        parts.push(serde_json::json!({ "text": message.model_text() }));
    }

    if !parts.is_empty() {
        contents.push(serde_json::json!({
            "role": "model",
            "parts": parts,
        }));
    }
}

fn function_call_part(
    name: &str,
    arguments: &serde_json::Value,
    provider_data: &serde_json::Value,
) -> serde_json::Value {
    let mut function_call = serde_json::json!({
        "name": ProviderToolNameMapper::to_provider_name(name),
        "args": arguments,
    });
    let mut part_obj = serde_json::Map::new();
    let gemini_data = provider_data.get("gemini");
    if let Some(fc_id) = gemini_data
        .and_then(|data| data.get("functionCallId"))
        .and_then(serde_json::Value::as_str)
    {
        function_call["id"] = serde_json::Value::String(fc_id.to_string());
    }
    part_obj.insert("functionCall".to_string(), function_call);
    if let Some(thought_signature) = gemini_data
        .and_then(|data| data.get("thoughtSignature"))
        .and_then(serde_json::Value::as_str)
    {
        part_obj.insert(
            "thoughtSignature".to_string(),
            serde_json::Value::String(thought_signature.to_string()),
        );
    }
    serde_json::Value::Object(part_obj)
}
