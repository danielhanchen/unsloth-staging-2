// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::multimodal::{responses_tool_result_output, responses_user_message_item};
use crate::tool_args::tool_arguments_json;
use crate::tool_names::ProviderToolNameMapper;
use crate::{CompletionRequest, ToolDefinition};
use mimir_types::{
    AssistantMessage, ContentBlock, Message, MessageContent, OpenAiResponsesPhase, ProviderMetadata,
};

pub(crate) fn clamp_openai_prompt_cache_key(key: &str) -> String {
    key.chars().take(64).collect()
}

#[derive(Clone, Copy)]
pub(crate) struct ResponsesConversion {
    pub(crate) include_system_prompt: bool,
    pub(crate) developer_role: bool,
}

pub(crate) fn input_items(
    request: &CompletionRequest,
    target_model: &str,
    conversion: ResponsesConversion,
) -> Vec<serde_json::Value> {
    let mut input = Vec::new();
    let instruction_role = if conversion.developer_role {
        "developer"
    } else {
        "system"
    };
    // Never send a mid-conversation `system` item; use user text without a developer channel.
    let update_role = if conversion.developer_role {
        "developer"
    } else {
        "user"
    };

    if conversion.include_system_prompt
        && let Some(system) = &request.instructions.stable
    {
        let mut item = message_item(instruction_role, "input_text", system);
        if request.options.prompt_cache_breakpoint
            && let Some(content) = item["content"].as_array_mut()
            && let Some(block) = content.first_mut()
        {
            block["prompt_cache_breakpoint"] = serde_json::json!({ "mode": "explicit" });
        }
        input.push(item);
    }

    for message in &request.messages {
        match message {
            Message::User(_) => input.push(responses_user_message_item(message)),
            Message::System(_) => input.push(message_item(
                update_role,
                "input_text",
                &message.model_text(),
            )),
            Message::Assistant(assistant) => {
                input.extend(assistant_items(assistant, target_model));
            }
            Message::ToolResult(tool_result) => input.push(serde_json::json!({
                "type": "function_call_output",
                "call_id": tool_result.tool_call_id,
                "output": responses_tool_result_output(tool_result),
            })),
        }
    }

    if let Some(context) = request.request_local_instructions() {
        input.push(message_item(update_role, "input_text", &context));
    }
    input
}

pub(crate) fn tool_definitions(
    tools: &[ToolDefinition],
    strict: Option<bool>,
) -> Vec<serde_json::Value> {
    tools
        .iter()
        .map(|tool| {
            let mut definition = serde_json::json!({
                "type": "function",
                "name": ProviderToolNameMapper::to_provider_name(&tool.name),
                "description": tool.description,
                "parameters": tool.input_schema,
            });
            if let Some(strict) = strict {
                definition["strict"] = serde_json::json!(strict);
            }
            definition
        })
        .collect()
}

pub(crate) fn message_item(role: &str, content_type: &str, text: &str) -> serde_json::Value {
    serde_json::json!({
        "role": role,
        "content": [{
            "type": content_type,
            "text": text,
        }],
    })
}

fn assistant_items(assistant: &AssistantMessage, target_model: &str) -> Vec<serde_json::Value> {
    let different_model = assistant
        .model
        .as_deref()
        .is_some_and(|source_model| source_model != target_model);
    match &assistant.content {
        MessageContent::Text(text) if text.is_empty() => Vec::new(),
        MessageContent::Text(text) => vec![message_item("assistant", "output_text", text)],
        MessageContent::Blocks(blocks) => blocks
            .iter()
            .filter_map(|block| assistant_block_item(block, different_model))
            .collect(),
    }
}

fn assistant_block_item(block: &ContentBlock, different_model: bool) -> Option<serde_json::Value> {
    match block {
        ContentBlock::Text { text, .. } if text.is_empty() => None,
        ContentBlock::Text {
            text,
            provider_metadata,
        } => Some(text_item(text, provider_metadata)),
        ContentBlock::Thinking {
            signature,
            provider_metadata,
            ..
        } if !different_model => reasoning_item(signature, provider_metadata),
        ContentBlock::Thinking { .. } => None,
        ContentBlock::ToolCall {
            id,
            name,
            arguments,
            raw_arguments,
            provider_metadata,
            ..
        } => Some(tool_call_item(
            id,
            name,
            arguments,
            raw_arguments.as_deref(),
            provider_metadata,
            different_model,
        )),
        ContentBlock::ModelContext { .. }
        | ContentBlock::DisplayText { .. }
        | ContentBlock::Image { .. }
        | ContentBlock::RedactedThinking { .. } => None,
    }
}

fn text_item(text: &str, metadata: &ProviderMetadata) -> serde_json::Value {
    let Some(metadata) = metadata.openai_responses.as_ref() else {
        return message_item("assistant", "output_text", text);
    };
    let mut item = serde_json::json!({
        "type": "message",
        "role": "assistant",
        "content": [{
            "type": "output_text",
            "text": text,
            "annotations": [],
        }],
        "status": "completed",
        "id": metadata.item_id,
    });
    if let Some(phase) = metadata.phase {
        item["phase"] = serde_json::Value::String(phase_label(phase).to_string());
    }
    item
}

fn reasoning_item(signature: &str, metadata: &ProviderMetadata) -> Option<serde_json::Value> {
    let mut item = serde_json::from_str::<serde_json::Value>(signature).ok()?;
    if let Some(metadata) = metadata.openai_responses.as_ref() {
        item["id"] = serde_json::Value::String(metadata.item_id.clone());
        if let Some(phase) = metadata.phase {
            item["phase"] = serde_json::Value::String(phase_label(phase).to_string());
        }
    }
    Some(item)
}

fn tool_call_item(
    id: &str,
    name: &str,
    arguments: &serde_json::Value,
    raw_arguments: Option<&str>,
    metadata: &ProviderMetadata,
    different_model: bool,
) -> serde_json::Value {
    let mut item = serde_json::json!({
        "type": "function_call",
        "call_id": id,
        "name": ProviderToolNameMapper::to_provider_name(name),
        "arguments": tool_arguments_json(arguments, raw_arguments),
    });
    if let Some(item_id) = metadata
        .openai_responses
        .as_ref()
        .map(|metadata| metadata.item_id.as_str())
        .filter(|item_id| !(different_model && item_id.starts_with("fc_")))
    {
        item["id"] = serde_json::Value::String(item_id.to_string());
    }
    item
}

const fn phase_label(phase: OpenAiResponsesPhase) -> &'static str {
    match phase {
        OpenAiResponsesPhase::Commentary => "commentary",
        OpenAiResponsesPhase::FinalAnswer => "final_answer",
    }
}
