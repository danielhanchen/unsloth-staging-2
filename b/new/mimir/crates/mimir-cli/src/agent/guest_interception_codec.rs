// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::collections::HashSet;
use std::time::Duration;

use mimir_agent::{ToolExecution, ToolPostExecution, ToolPreExecution, TurnStopping};
use mimir_plugin::{agent_types as wit, json_types as json, presentation_types as presentation};
use mimir_provider::{
    CacheAffinity, CompletionRequest, OpenAiOauthTransport, OpenAiProviderOptions,
    OpenAiReasoningSummary, OpenAiServiceTier, OpenAiTextVerbosity, ProviderOptions, ToolChoice,
    registry::ReasoningEffort,
};
use mimir_tools::{ShellExecutionMetadata, ToolResult, ToolRetryPolicy};
use mimir_types::{
    AssistantMessage, CacheContinuation, CacheDecision, CacheResetReason, CacheTransport,
    ContentBlock, ImageDetail, ImageSource, Message, MessageContent, OpenAiResponsesMetadata,
    OpenAiResponsesPhase, ProviderFailure, ProviderMetadata, RequestTokenAnchor, StopReason,
    StreamEvent, SystemMessage, ThinkingKind, ToolDefinition, ToolOutcome, ToolResultContent,
    ToolResultMessage, Usage, UserMessage,
};
use serde_json::{Map, Number, Value};

pub(crate) fn model_request_to_wit(
    request: &CompletionRequest,
) -> Result<wit::ModelRequest, String> {
    Ok(wit::ModelRequest {
        model: request.model.clone(),
        messages: request
            .messages
            .iter()
            .map(message_to_wit)
            .collect::<Result<_, _>>()?,
        stable_instructions: request.instructions.stable.clone(),
        request_local_instructions: request.instructions.request_local.clone(),
        tools: request
            .tools
            .iter()
            .map(tool_definition_to_wit)
            .collect::<Result<_, _>>()?,
        max_tokens: request.max_tokens,
        temperature: request.temperature,
        stop_sequences: request.stop_sequences.clone(),
        options: provider_options_to_wit(&request.options),
    })
}

pub(crate) fn apply_model_request(
    mut request: CompletionRequest,
    effective: wit::ModelRequest,
) -> Result<CompletionRequest, String> {
    let original_model = request.model.clone();
    let original_messages = request.messages.clone();
    let effective_model = effective.model;
    let mut effective_messages = effective
        .messages
        .into_iter()
        .map(message_from_wit)
        .collect::<Result<Vec<_>, _>>()?;
    restore_unchanged_anchor_provenance(
        &original_model,
        &original_messages,
        &effective_model,
        &mut effective_messages,
    );
    request.model = effective_model;
    request.messages = effective_messages;
    request.instructions.stable = effective.stable_instructions;
    request.instructions.request_local = effective.request_local_instructions;
    request.tools = effective
        .tools
        .into_iter()
        .map(tool_definition_from_wit)
        .collect::<Result<_, _>>()?;
    request.max_tokens = effective.max_tokens;
    request.temperature = effective.temperature;
    request.stop_sequences = effective.stop_sequences;
    request.options = provider_options_from_wit(effective.options);
    Ok(request)
}

fn restore_unchanged_anchor_provenance(
    original_model: &str,
    original_messages: &[Message],
    effective_model: &str,
    effective_messages: &mut [Message],
) {
    if original_model != effective_model || original_messages.len() != effective_messages.len() {
        return;
    }

    let mut expected = original_messages.to_vec();
    for message in &mut expected {
        clear_anchor_provenance(message);
    }
    if expected != effective_messages {
        return;
    }

    for (effective, original) in effective_messages.iter_mut().zip(original_messages) {
        let (Message::Assistant(effective), Message::Assistant(original)) = (effective, original)
        else {
            continue;
        };
        let (Some(effective), Some(original)) = (
            effective.request_token_anchor.as_mut(),
            original.request_token_anchor.as_ref(),
        ) else {
            continue;
        };
        effective.provider_id.clone_from(&original.provider_id);
        effective.model_id.clone_from(&original.model_id);
        effective
            .local_accounting
            .clone_from(&original.local_accounting);
    }
}

fn clear_anchor_provenance(message: &mut Message) {
    let Message::Assistant(message) = message else {
        return;
    };
    let Some(anchor) = &mut message.request_token_anchor else {
        return;
    };
    anchor.provider_id = None;
    anchor.model_id = None;
    anchor.local_accounting = None;
}

pub(crate) fn stream_event_to_wit(event: &StreamEvent) -> Result<wit::ModelStreamEvent, String> {
    Ok(match event {
        StreamEvent::CacheDecision(decision) => {
            wit::ModelStreamEvent::CacheDecision(cache_decision_to_wit(decision))
        }
        StreamEvent::MessageStart { id, model } => {
            wit::ModelStreamEvent::MessageStart(wit::MessageStart {
                id: id.clone(),
                model: model.clone(),
            })
        }
        StreamEvent::ContentBlockStart {
            index,
            block_type,
            id,
            name,
            provider_data,
        } => wit::ModelStreamEvent::ContentBlockStart(wit::ContentBlockStart {
            index: host_index_to_wit(*index, "stream content block index")?,
            block_type: block_type.clone(),
            id: id.clone(),
            name: name.clone(),
            provider_data: json_to_wit(provider_data)?,
        }),
        StreamEvent::TextDelta { index, text } => {
            wit::ModelStreamEvent::TextDelta(wit::TextDelta {
                index: host_index_to_wit(*index, "stream text index")?,
                text: text.clone(),
            })
        }
        StreamEvent::InputJsonDelta {
            index,
            partial_json,
        } => wit::ModelStreamEvent::InputJsonDelta(wit::InputJsonDelta {
            index: host_index_to_wit(*index, "stream input JSON index")?,
            partial_json: partial_json.clone(),
        }),
        StreamEvent::ThinkingDelta {
            index,
            thinking,
            kind,
        } => wit::ModelStreamEvent::ThinkingDelta(wit::ThinkingDelta {
            index: host_index_to_wit(*index, "stream thinking index")?,
            thinking: thinking.clone(),
            kind: thinking_kind_to_wit(*kind),
        }),
        StreamEvent::ThinkingSignatureDelta { index, signature } => {
            wit::ModelStreamEvent::ThinkingSignatureDelta(wit::ThinkingSignatureDelta {
                index: host_index_to_wit(*index, "stream thinking signature index")?,
                signature: signature.clone(),
            })
        }
        StreamEvent::ContentBlockStop { index } => {
            wit::ModelStreamEvent::ContentBlockStop(wit::ContentBlockStop {
                index: host_index_to_wit(*index, "stream content block index")?,
            })
        }
        StreamEvent::MessageDelta { stop_reason, usage } => {
            wit::ModelStreamEvent::MessageDelta(wit::MessageDelta {
                stop_reason: stop_reason.as_ref().map(stop_reason_to_wit),
                usage: usage.as_ref().map(usage_to_wit).transpose()?,
            })
        }
        StreamEvent::MessageStop => wit::ModelStreamEvent::MessageStop,
        StreamEvent::Error { failure } => {
            let kind = if failure.is_retryable() {
                wit::ProviderFailureKind::Retryable
            } else if failure.is_context_overflow() {
                wit::ProviderFailureKind::ContextOverflow
            } else {
                wit::ProviderFailureKind::Fatal
            };
            wit::ModelStreamEvent::Error(wit::ProviderFailure {
                kind,
                message: failure.message.clone(),
                retry_after_ms: failure
                    .retry_after()
                    .map(|duration| u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)),
            })
        }
        StreamEvent::Ping => wit::ModelStreamEvent::Ping,
    })
}

pub(crate) fn stream_event_from_wit(event: wit::ModelStreamEvent) -> Result<StreamEvent, String> {
    Ok(match event {
        wit::ModelStreamEvent::CacheDecision(decision) => {
            StreamEvent::CacheDecision(cache_decision_from_wit(decision))
        }
        wit::ModelStreamEvent::MessageStart(value) => StreamEvent::MessageStart {
            id: value.id,
            model: value.model,
        },
        wit::ModelStreamEvent::ContentBlockStart(value) => StreamEvent::ContentBlockStart {
            index: wit_index_to_host(value.index, "stream content block index")?,
            block_type: value.block_type,
            id: value.id,
            name: value.name,
            provider_data: json_from_wit(value.provider_data)?,
        },
        wit::ModelStreamEvent::TextDelta(value) => StreamEvent::TextDelta {
            index: wit_index_to_host(value.index, "stream text index")?,
            text: value.text,
        },
        wit::ModelStreamEvent::InputJsonDelta(value) => StreamEvent::InputJsonDelta {
            index: wit_index_to_host(value.index, "stream input JSON index")?,
            partial_json: value.partial_json,
        },
        wit::ModelStreamEvent::ThinkingDelta(value) => StreamEvent::ThinkingDelta {
            index: wit_index_to_host(value.index, "stream thinking index")?,
            thinking: value.thinking,
            kind: thinking_kind_from_wit(value.kind),
        },
        wit::ModelStreamEvent::ThinkingSignatureDelta(value) => {
            StreamEvent::ThinkingSignatureDelta {
                index: wit_index_to_host(value.index, "stream thinking signature index")?,
                signature: value.signature,
            }
        }
        wit::ModelStreamEvent::ContentBlockStop(value) => StreamEvent::ContentBlockStop {
            index: wit_index_to_host(value.index, "stream content block index")?,
        },
        wit::ModelStreamEvent::MessageDelta(value) => StreamEvent::MessageDelta {
            stop_reason: value.stop_reason.map(stop_reason_from_wit),
            usage: value.usage.map(usage_from_wit).transpose()?,
        },
        wit::ModelStreamEvent::MessageStop => StreamEvent::MessageStop,
        wit::ModelStreamEvent::Error(value) => {
            let retry_after = value.retry_after_ms.map(Duration::from_millis);
            let failure = match value.kind {
                wit::ProviderFailureKind::Retryable => {
                    ProviderFailure::retryable(value.message, retry_after)
                }
                wit::ProviderFailureKind::ContextOverflow => {
                    ProviderFailure::context_overflow(value.message, retry_after)
                }
                wit::ProviderFailureKind::Fatal => {
                    ProviderFailure::fatal(value.message, retry_after)
                }
            };
            StreamEvent::Error { failure }
        }
        wit::ModelStreamEvent::Ping => StreamEvent::Ping,
    })
}

pub(super) fn tool_pre_to_wit(input: &ToolPreExecution) -> Result<wit::ToolPreExecution, String> {
    Ok(wit::ToolPreExecution {
        tool_call_id: input.tool_call_id().to_string(),
        tool_name: input.tool_name().to_string(),
        input: json_to_wit(&input.input)?,
        context: input.context.clone(),
        turn: input.turn(),
        message_count: u64::try_from(input.message_count())
            .map_err(|_| "tool message count exceeds WIT range".to_string())?,
    })
}

pub(super) fn tool_pre_from_wit(
    input: wit::ToolPreExecution,
    mut template: ToolPreExecution,
) -> Result<ToolPreExecution, String> {
    let message_count = usize::try_from(input.message_count)
        .map_err(|_| "tool message count exceeds host range".to_string())?;
    if input.tool_call_id != template.tool_call_id()
        || input.tool_name != template.tool_name()
        || input.turn != template.turn()
        || message_count != template.message_count()
    {
        return Err(
            "tool-pre-execution identity and lifecycle metadata are host-owned".to_string(),
        );
    }
    template.input = json_from_wit(input.input)?;
    template.context = input.context;
    Ok(template)
}

pub(super) fn tool_execution_to_wit(input: &ToolExecution) -> Result<wit::ToolExecution, String> {
    Ok(wit::ToolExecution {
        tool_call_id: input.tool_call_id().to_string(),
        tool_name: input.tool_name().to_string(),
        input: json_to_wit(input.input())?,
    })
}

pub(super) fn tool_execution_from_wit(
    input: wit::ToolExecution,
    template: &ToolExecution,
) -> Result<ToolExecution, String> {
    if input.tool_call_id != template.tool_call_id() || input.tool_name != template.tool_name() {
        return Err("tool-execution identity is host-owned".to_string());
    }
    Ok(template.clone().with_input(json_from_wit(input.input)?))
}

pub(super) fn tool_post_to_wit(
    input: &ToolPostExecution,
) -> Result<wit::ToolPostExecution, String> {
    Ok(wit::ToolPostExecution {
        tool_call_id: input.tool_call_id().to_string(),
        tool_name: input.tool_name().to_string(),
        input: json_to_wit(input.input())?,
        output: tool_result_to_wit(&input.result)?,
        context: input.context.clone(),
        turn: input.turn(),
        message_count: u64::try_from(input.message_count())
            .map_err(|_| "tool message count exceeds WIT range".to_string())?,
    })
}

pub(super) fn tool_post_from_wit(
    input: wit::ToolPostExecution,
    mut template: ToolPostExecution,
) -> Result<ToolPostExecution, String> {
    let message_count = usize::try_from(input.message_count)
        .map_err(|_| "tool message count exceeds host range".to_string())?;
    if input.tool_call_id != template.tool_call_id()
        || input.tool_name != template.tool_name()
        || input.turn != template.turn()
        || message_count != template.message_count()
    {
        return Err(
            "tool-post-execution identity and lifecycle metadata are host-owned".to_string(),
        );
    }
    if json_from_wit(input.input)? != *template.input() {
        return Err("tool-post-execution input is host-owned".to_string());
    }
    template.result = apply_tool_result(template.result, input.output)?;
    template.context = input.context;
    Ok(template)
}

fn structured_value_to_wit<T: serde::Serialize>(
    value: &T,
    label: &str,
) -> Result<json::JsonValue, String> {
    let value = serde_json::to_value(value)
        .map_err(|error| format!("cannot encode tool {label}: {error}"))?;
    json_to_wit(&value)
}

fn structured_value_from_wit<T: serde::de::DeserializeOwned>(
    value: json::JsonValue,
    label: &str,
) -> Result<T, String> {
    let value = json_from_wit(value)?;
    serde_json::from_value(value).map_err(|error| format!("invalid tool {label}: {error}"))
}

use super::guest_presentation_codec::{
    display_from_wit, display_to_wit, invocation_from_wit, invocation_to_wit, overrides_from_wit,
    overrides_to_wit, presentation_from_wit, presentation_to_wit,
};

pub(super) fn tool_result_to_wit(result: &ToolResult) -> Result<wit::ToolResult, String> {
    Ok(wit::ToolResult {
        content: result.content.clone(),

        model_content: result
            .model_content
            .as_ref()
            .map(|blocks| {
                blocks
                    .iter()
                    .map(content_block_to_wit)
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?,
        is_error: result.is_error,
        metadata: result.metadata.as_ref().map(json_to_wit).transpose()?,

        output_profile: structured_value_to_wit(&result.output_profile, "output profile")?,
        presentation: result.presentation.as_ref().map(overrides_to_wit),
        display_content: result.display_content.iter().map(display_to_wit).collect(),
        // The WIT contract has no outage policy: a later call may succeed.
        retry_policy: match result.retry_policy {
            ToolRetryPolicy::Retryable | ToolRetryPolicy::Unavailable => {
                wit::ToolRetryPolicy::Retryable
            }
            ToolRetryPolicy::ContractRejected => wit::ToolRetryPolicy::ContractRejected,
            ToolRetryPolicy::PolicyDenied => wit::ToolRetryPolicy::PolicyDenied,
            ToolRetryPolicy::Refused => wit::ToolRetryPolicy::Refused,
        },
        model_guidance: result.model_guidance.clone(),
    })
}

pub(super) fn apply_tool_result(
    mut result: ToolResult,
    effective: wit::ToolResult,
) -> Result<ToolResult, String> {
    result.content = effective.content;

    result.model_content = effective
        .model_content
        .map(|blocks| {
            blocks
                .into_iter()
                .map(content_block_from_wit)
                .collect::<Result<Vec<_>, _>>()
        })
        .transpose()?;
    result.is_error = effective.is_error;
    result.metadata = effective.metadata.map(json_from_wit).transpose()?;

    result.output_profile = structured_value_from_wit(effective.output_profile, "output profile")?;
    result.presentation = effective.presentation.map(overrides_from_wit);
    result.display_content = mimir_types::bounded_display_content(
        effective
            .display_content
            .into_iter()
            .map(display_from_wit)
            .collect(),
    );
    result.shell_execution = result
        .metadata
        .as_ref()
        .and_then(ShellExecutionMetadata::from_metadata);
    result.retry_policy = match (effective.retry_policy, result.retry_policy) {
        (wit::ToolRetryPolicy::Retryable, ToolRetryPolicy::Unavailable) => {
            ToolRetryPolicy::Unavailable
        }
        (wit::ToolRetryPolicy::Retryable, _) => ToolRetryPolicy::Retryable,
        (wit::ToolRetryPolicy::ContractRejected, _) => ToolRetryPolicy::ContractRejected,
        (wit::ToolRetryPolicy::PolicyDenied, _) => ToolRetryPolicy::PolicyDenied,
        (wit::ToolRetryPolicy::Refused, _) => ToolRetryPolicy::Refused,
    };
    result.model_guidance = effective.model_guidance;
    Ok(result)
}

pub(super) fn tool_result_from_wit(result: wit::ToolResult) -> Result<ToolResult, String> {
    let result = apply_tool_result(ToolResult::success(String::new()), result)?;
    for block in &result.display_content {
        if let mimir_types::DisplayContent::Image { source } = block
            && source.source_type != mimir_types::IMAGE_SOURCE_TYPE_BASE64
        {
            return Err(
                "guest display images must use inline base64, not host-owned paths".to_string(),
            );
        }
    }
    if let Some(blocks) = result.model_content() {
        for block in blocks {
            match block {
                ContentBlock::Image { source }
                    if source.source_type != mimir_types::IMAGE_SOURCE_TYPE_BASE64 =>
                {
                    return Err(
                        "guest tool model-content images must use inline base64 sources"
                            .to_string(),
                    );
                }
                ContentBlock::ToolCall { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::RedactedThinking { .. } => {
                    return Err(
                        "guest tool model content cannot contain host-owned content blocks"
                            .to_string(),
                    );
                }
                ContentBlock::Text { .. }
                | ContentBlock::DisplayText { .. }
                | ContentBlock::ModelContext { .. }
                | ContentBlock::Image { .. } => {}
            }
        }
    }
    Ok(result)
}

pub(super) fn turn_stopping_to_wit(input: TurnStopping) -> Result<wit::TurnStopping, String> {
    Ok(wit::TurnStopping {
        turn: input.turn,
        message_count: u64::try_from(input.message_count)
            .map_err(|_| "turn-stopping message count exceeds WIT range".to_string())?,
        stop_reason: stop_reason_to_wit(&input.stop_reason),
        proposed_stop: input.proposed_stop,
        tool_calls: input
            .tool_calls
            .into_iter()
            .map(|tool| {
                Ok(wit::FinishedTool {
                    tool_name: tool.name,
                    input: json_to_wit(&tool.input)?,
                    output: tool.result,
                    is_error: tool.is_error,
                })
            })
            .collect::<Result<_, String>>()?,
    })
}

pub(crate) fn json_to_wit(value: &Value) -> Result<json::JsonValue, String> {
    fn encode(value: &Value, nodes: &mut Vec<json::JsonNode>) -> Result<u32, String> {
        let node = match value {
            Value::Null => json::JsonNode::Null,
            Value::Bool(value) => json::JsonNode::Boolean(*value),
            Value::Number(value) => {
                if let Some(value) = value.as_i64() {
                    json::JsonNode::Signed(value)
                } else if let Some(value) = value.as_u64() {
                    json::JsonNode::Unsigned(value)
                } else {
                    let value = value
                        .as_f64()
                        .filter(|value| value.is_finite())
                        .ok_or_else(|| "JSON number cannot cross the WIT boundary".to_string())?;
                    json::JsonNode::Float(value)
                }
            }
            Value::String(value) => json::JsonNode::StringValue(value.clone()),
            Value::Array(values) => json::JsonNode::Array(
                values
                    .iter()
                    .map(|value| encode(value, nodes))
                    .collect::<Result<_, _>>()?,
            ),
            Value::Object(values) => json::JsonNode::Object(
                values
                    .iter()
                    .map(|(key, value)| {
                        Ok(json::JsonField {
                            key: key.clone(),
                            value: encode(value, nodes)?,
                        })
                    })
                    .collect::<Result<_, String>>()?,
            ),
        };
        let index = u32::try_from(nodes.len())
            .map_err(|_| "JSON value exceeds the WIT node range".to_string())?;
        nodes.push(node);
        Ok(index)
    }

    let mut nodes = Vec::new();
    let root = encode(value, &mut nodes)?;
    Ok(json::JsonValue { root, nodes })
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "decoding consumes the received wire packet after validating its exclusively owned tree"
)]
pub(crate) fn json_from_wit(value: json::JsonValue) -> Result<Value, String> {
    fn decode(
        index: usize,
        nodes: &[json::JsonNode],
        visiting: &mut [bool],
    ) -> Result<Value, String> {
        if visiting[index] {
            return Err("WIT JSON tree contains a cycle".to_string());
        }
        visiting[index] = true;
        let decoded = match &nodes[index] {
            json::JsonNode::Null => Value::Null,
            json::JsonNode::Boolean(value) => Value::Bool(*value),
            json::JsonNode::Signed(value) => Value::Number(Number::from(*value)),
            json::JsonNode::Unsigned(value) => Value::Number(Number::from(*value)),
            json::JsonNode::Float(value) => Value::Number(
                Number::from_f64(*value)
                    .ok_or_else(|| "WIT JSON float must be finite".to_string())?,
            ),
            json::JsonNode::StringValue(value) => Value::String(value.clone()),
            json::JsonNode::Array(children) => Value::Array(
                children
                    .iter()
                    .map(|child| {
                        let child = usize::try_from(*child)
                            .map_err(|_| "WIT JSON child index is out of range".to_string())?;
                        decode(child, nodes, visiting)
                    })
                    .collect::<Result<_, _>>()?,
            ),
            json::JsonNode::Object(fields) => {
                let mut keys = HashSet::new();
                let mut object = Map::new();
                for field in fields {
                    if !keys.insert(field.key.clone()) {
                        return Err(format!("WIT JSON object repeats key `{}`", field.key));
                    }
                    let child = usize::try_from(field.value)
                        .map_err(|_| "WIT JSON child index is out of range".to_string())?;
                    object.insert(field.key.clone(), decode(child, nodes, visiting)?);
                }
                Value::Object(object)
            }
        };
        visiting[index] = false;
        Ok(decoded)
    }

    if value.nodes.is_empty() {
        return Err("WIT JSON tree has no nodes".to_string());
    }
    let root =
        usize::try_from(value.root).map_err(|_| "WIT JSON root is out of range".to_string())?;
    if root >= value.nodes.len() {
        return Err("WIT JSON root is out of range".to_string());
    }

    let mut parents = vec![0_u32; value.nodes.len()];
    for node in &value.nodes {
        let children: Box<dyn Iterator<Item = u32> + '_> = match node {
            json::JsonNode::Array(children) => Box::new(children.iter().copied()),
            json::JsonNode::Object(fields) => Box::new(fields.iter().map(|field| field.value)),
            _ => Box::new(std::iter::empty()),
        };
        for child in children {
            let child = usize::try_from(child)
                .map_err(|_| "WIT JSON child index is out of range".to_string())?;
            let Some(count) = parents.get_mut(child) else {
                return Err("WIT JSON child index is out of range".to_string());
            };
            *count = count
                .checked_add(1)
                .ok_or_else(|| "WIT JSON parent count overflowed".to_string())?;
        }
    }
    if parents[root] != 0 {
        return Err("WIT JSON root cannot be owned by another node".to_string());
    }
    if parents
        .iter()
        .enumerate()
        .any(|(index, count)| index != root && *count != 1)
    {
        return Err("WIT JSON nodes must form one exclusively owned tree".to_string());
    }

    decode(root, &value.nodes, &mut vec![false; value.nodes.len()])
}

pub(crate) fn message_to_wit(message: &Message) -> Result<wit::Message, String> {
    Ok(match message {
        Message::User(message) => wit::Message::User(wit::UserMessage {
            content: message_content_to_wit(&message.content)?,
            details: json_to_wit(&message.details)?,
        }),
        Message::Assistant(message) => wit::Message::Assistant(wit::AssistantMessage {
            content: message_content_to_wit(&message.content)?,
            model: message.model.clone(),
            usage: message.usage.as_ref().map(usage_to_wit).transpose()?,
            request_token_anchor: message
                .request_token_anchor
                .as_ref()
                .map(|anchor| request_token_anchor_to_wit(anchor)),
            stop_reason: message.stop_reason.as_ref().map(stop_reason_to_wit),
            provider_data: json_to_wit(&message.provider_data)?,
        }),
        Message::System(message) => wit::Message::System(wit::SystemMessage {
            content: message_content_to_wit(&message.content)?,
        }),
        Message::ToolResult(message) => wit::Message::ToolResult(wit::ToolResultMessage {
            invocation_id: message.invocation_id.clone(),
            presentation: message.presentation.as_ref().map(presentation_to_wit),
            display_content: message.display_content.iter().map(display_to_wit).collect(),
            tool_call_id: message.tool_call_id.clone(),
            tool_name: message.tool_name.clone(),
            content: tool_result_content_to_wit(&message.content)?,
            is_error: message.is_error,
            details: json_to_wit(&message.details)?,
            output_profile: mimir_tools::ToolOutputProfile::from_details(&message.details)
                .as_ref()
                .map(super::guest_presentation_codec::output_profile_to_wit),
            outcome: message.outcome.as_ref().map(tool_outcome_to_wit),
        }),
    })
}

pub(crate) fn message_from_wit(message: wit::Message) -> Result<Message, String> {
    Ok(match message {
        wit::Message::User(message) => Message::User(UserMessage {
            content: message_content_from_wit(message.content)?,
            details: json_from_wit(message.details)?,
        }),
        wit::Message::Assistant(message) => Message::Assistant(AssistantMessage {
            content: message_content_from_wit(message.content)?,
            model: message.model,
            usage: message.usage.map(usage_from_wit).transpose()?,
            request_token_anchor: message
                .request_token_anchor
                .map(request_token_anchor_from_wit)
                .map(Box::new),
            stop_reason: message.stop_reason.map(stop_reason_from_wit),
            provider_data: json_from_wit(message.provider_data)?,
        }),
        wit::Message::System(message) => Message::System(SystemMessage {
            content: message_content_from_wit(message.content)?,
        }),
        wit::Message::ToolResult(message) => Message::ToolResult(ToolResultMessage {
            invocation_id: message.invocation_id,
            presentation: message.presentation.map(presentation_from_wit),
            display_content: mimir_types::bounded_display_content(
                message
                    .display_content
                    .into_iter()
                    .map(display_from_wit)
                    .collect(),
            ),
            tool_call_id: message.tool_call_id,
            tool_name: message.tool_name,
            content: tool_result_content_from_wit(message.content)?,
            is_error: message.is_error,
            details: json_from_wit(message.details)?,
            outcome: message.outcome.map(|outcome| match outcome {
                wit::ToolOutcome::Completed => ToolOutcome::Completed,
                wit::ToolOutcome::Failed => ToolOutcome::Failed,
                wit::ToolOutcome::Denied(reason) => ToolOutcome::Denied { reason },
                wit::ToolOutcome::Refused(reason) => ToolOutcome::Refused { reason },
                wit::ToolOutcome::Cancelled => ToolOutcome::Cancelled,
            }),
        }),
    })
}

pub(crate) fn tool_outcome_to_wit(outcome: &ToolOutcome) -> wit::ToolOutcome {
    match outcome {
        ToolOutcome::Completed => wit::ToolOutcome::Completed,
        ToolOutcome::Failed => wit::ToolOutcome::Failed,
        ToolOutcome::Denied { reason } => wit::ToolOutcome::Denied(reason.clone()),
        ToolOutcome::Refused { reason } => wit::ToolOutcome::Refused(reason.clone()),
        ToolOutcome::Cancelled => wit::ToolOutcome::Cancelled,
    }
}

fn message_content_to_wit(content: &MessageContent) -> Result<wit::MessageContent, String> {
    Ok(match content {
        MessageContent::Text(text) => wit::MessageContent::Text(text.clone()),
        MessageContent::Blocks(blocks) => wit::MessageContent::Blocks(
            blocks
                .iter()
                .map(content_block_to_wit)
                .collect::<Result<_, _>>()?,
        ),
    })
}

fn message_content_from_wit(content: wit::MessageContent) -> Result<MessageContent, String> {
    Ok(match content {
        wit::MessageContent::Text(text) => MessageContent::Text(text),
        wit::MessageContent::Blocks(blocks) => MessageContent::Blocks(
            blocks
                .into_iter()
                .map(content_block_from_wit)
                .collect::<Result<_, _>>()?,
        ),
    })
}

fn tool_result_content_to_wit(
    content: &ToolResultContent,
) -> Result<wit::ToolResultContent, String> {
    Ok(match content {
        ToolResultContent::Text(text) => wit::ToolResultContent::Text(text.clone()),
        ToolResultContent::Blocks(blocks) => wit::ToolResultContent::Blocks(
            blocks
                .iter()
                .map(content_block_to_wit)
                .collect::<Result<_, _>>()?,
        ),
    })
}

fn tool_result_content_from_wit(
    content: wit::ToolResultContent,
) -> Result<ToolResultContent, String> {
    Ok(match content {
        wit::ToolResultContent::Text(text) => ToolResultContent::Text(text),
        wit::ToolResultContent::Blocks(blocks) => ToolResultContent::Blocks(
            blocks
                .into_iter()
                .map(content_block_from_wit)
                .collect::<Result<_, _>>()?,
        ),
    })
}

fn content_block_to_wit(block: &ContentBlock) -> Result<wit::ContentBlock, String> {
    Ok(match block {
        ContentBlock::Text {
            text,
            provider_metadata,
        } => wit::ContentBlock::Text(wit::TextBlock {
            text: text.clone(),
            provider_metadata: provider_metadata_to_wit(provider_metadata),
        }),
        ContentBlock::DisplayText { text } => wit::ContentBlock::DisplayText(text.clone()),
        ContentBlock::ModelContext { text } => wit::ContentBlock::ModelContext(text.clone()),
        ContentBlock::Image { source } => wit::ContentBlock::Image(image_source_to_wit(source)),
        ContentBlock::ToolCall {
            raw_arguments,
            invocation,
            id,
            name,
            arguments,
            provider_data,
            provider_metadata,
        } => wit::ContentBlock::ToolCall(wit::ToolCallBlock {
            raw_arguments: raw_arguments.clone(),
            invocation: invocation.as_ref().map(invocation_to_wit),
            id: id.clone(),
            name: name.clone(),
            arguments: json_to_wit(arguments)?,
            provider_data: json_to_wit(provider_data)?,
            provider_metadata: provider_metadata_to_wit(provider_metadata),
        }),
        ContentBlock::Thinking {
            thinking,
            signature,
            kind,
            duration_ms,
            provider_metadata,
        } => wit::ContentBlock::Thinking(wit::ThinkingBlock {
            thinking: thinking.clone(),
            signature: signature.clone(),
            kind: thinking_kind_to_wit(*kind),
            duration_ms: *duration_ms,
            provider_metadata: provider_metadata_to_wit(provider_metadata),
        }),
        ContentBlock::RedactedThinking { data } => {
            wit::ContentBlock::RedactedThinking(data.clone())
        }
    })
}

fn content_block_from_wit(block: wit::ContentBlock) -> Result<ContentBlock, String> {
    Ok(match block {
        wit::ContentBlock::Text(block) => ContentBlock::Text {
            text: block.text,
            provider_metadata: provider_metadata_from_wit(block.provider_metadata),
        },
        wit::ContentBlock::DisplayText(text) => ContentBlock::DisplayText { text },
        wit::ContentBlock::ModelContext(text) => ContentBlock::ModelContext { text },
        wit::ContentBlock::Image(source) => ContentBlock::Image {
            source: image_source_from_wit(source),
        },
        wit::ContentBlock::ToolCall(block) => {
            let arguments = json_from_wit(block.arguments)?;
            // Parsed input supersedes its raw text.
            let raw_arguments = arguments.is_null().then_some(block.raw_arguments).flatten();
            ContentBlock::ToolCall {
                raw_arguments,
                invocation: block.invocation.map(invocation_from_wit),
                id: block.id,
                name: block.name,
                arguments,
                provider_data: json_from_wit(block.provider_data)?,
                provider_metadata: provider_metadata_from_wit(block.provider_metadata),
            }
        }
        wit::ContentBlock::Thinking(block) => ContentBlock::Thinking {
            thinking: block.thinking,
            signature: block.signature,
            kind: thinking_kind_from_wit(block.kind),
            duration_ms: block.duration_ms,
            provider_metadata: provider_metadata_from_wit(block.provider_metadata),
        },
        wit::ContentBlock::RedactedThinking(data) => ContentBlock::RedactedThinking { data },
    })
}

fn image_source_to_wit(source: &ImageSource) -> presentation::ImageSource {
    presentation::ImageSource {
        source_type: source.source_type.clone(),
        media_type: source.media_type.clone(),
        data: source.data.clone(),
        url: source.url.clone(),
        detail: source.detail.map(|detail| match detail {
            ImageDetail::Auto => presentation::ImageDetail::Auto,
            ImageDetail::Low => presentation::ImageDetail::Low,
            ImageDetail::High => presentation::ImageDetail::High,
        }),
    }
}

fn image_source_from_wit(source: presentation::ImageSource) -> ImageSource {
    ImageSource {
        source_type: source.source_type,
        media_type: source.media_type,
        data: source.data,
        url: source.url,
        detail: source.detail.map(|detail| match detail {
            presentation::ImageDetail::Auto => ImageDetail::Auto,
            presentation::ImageDetail::Low => ImageDetail::Low,
            presentation::ImageDetail::High => ImageDetail::High,
        }),
    }
}

fn provider_metadata_to_wit(metadata: &ProviderMetadata) -> wit::ProviderMetadata {
    wit::ProviderMetadata {
        openai_responses: metadata.openai_responses.as_ref().map(|metadata| {
            wit::OpenaiResponsesMetadata {
                item_id: metadata.item_id.clone(),
                phase: metadata.phase.map(|phase| match phase {
                    OpenAiResponsesPhase::Commentary => wit::OpenaiResponsesPhase::Commentary,
                    OpenAiResponsesPhase::FinalAnswer => wit::OpenaiResponsesPhase::FinalAnswer,
                }),
            }
        }),
    }
}

fn provider_metadata_from_wit(metadata: wit::ProviderMetadata) -> ProviderMetadata {
    ProviderMetadata {
        openai_responses: metadata
            .openai_responses
            .map(|metadata| OpenAiResponsesMetadata {
                item_id: metadata.item_id,
                phase: metadata.phase.map(|phase| match phase {
                    wit::OpenaiResponsesPhase::Commentary => OpenAiResponsesPhase::Commentary,
                    wit::OpenaiResponsesPhase::FinalAnswer => OpenAiResponsesPhase::FinalAnswer,
                }),
            }),
    }
}

pub(crate) fn usage_to_wit(usage: &Usage) -> Result<wit::Usage, String> {
    Ok(wit::Usage {
        input_tokens: usage.input_tokens,
        output_tokens: usage.output_tokens,
        reasoning_tokens: usage.reasoning_tokens,
        cache_read_tokens: usage.cache_read_tokens,
        cache_write_tokens: usage.cache_write_tokens,
        total_tokens: usage.total_tokens,
        provider_usage: json_to_wit(&usage.provider_usage)?,
    })
}

pub(crate) fn usage_from_wit(usage: wit::Usage) -> Result<Usage, String> {
    Ok(Usage {
        input_tokens: usage.input_tokens,
        output_tokens: usage.output_tokens,
        reasoning_tokens: usage.reasoning_tokens,
        cache_read_tokens: usage.cache_read_tokens,
        cache_write_tokens: usage.cache_write_tokens,
        total_tokens: usage.total_tokens,
        provider_usage: json_from_wit(usage.provider_usage)?,
    })
}

fn request_token_anchor_to_wit(anchor: &RequestTokenAnchor) -> wit::RequestTokenAnchor {
    wit::RequestTokenAnchor {
        confirmed_prompt_tokens: anchor.confirmed_prompt_tokens,
        local_prompt_tokens: anchor.local_prompt_tokens,
        local_messages_tokens: anchor.local_messages_tokens,
    }
}

fn request_token_anchor_from_wit(anchor: wit::RequestTokenAnchor) -> RequestTokenAnchor {
    RequestTokenAnchor {
        provider_id: None,
        model_id: None,
        local_accounting: None,
        confirmed_prompt_tokens: anchor.confirmed_prompt_tokens,
        local_prompt_tokens: anchor.local_prompt_tokens,
        local_messages_tokens: anchor.local_messages_tokens,
    }
}

fn tool_definition_to_wit(tool: &ToolDefinition) -> Result<wit::ToolDefinition, String> {
    Ok(wit::ToolDefinition {
        name: tool.name.clone(),
        description: tool.description.clone(),
        input_schema: json_to_wit(&tool.input_schema)?,
    })
}

fn tool_definition_from_wit(tool: wit::ToolDefinition) -> Result<ToolDefinition, String> {
    Ok(ToolDefinition {
        name: tool.name,
        description: tool.description,
        input_schema: json_from_wit(tool.input_schema)?,
    })
}

fn provider_options_to_wit(options: &ProviderOptions) -> wit::ProviderOptions {
    wit::ProviderOptions {
        provider_turn_id: options.provider_turn_id.clone(),
        thinking_budget: options.thinking_budget,
        reasoning_effort: options.reasoning_effort.map(reasoning_effort_to_wit),
        cache_affinity: wit::CacheAffinity {
            prompt_cache_key: options.cache_affinity.prompt_cache_key.clone(),
            provider_session_id: options.cache_affinity.provider_session_id.clone(),
        },
        prompt_cache_breakpoint: options.prompt_cache_breakpoint,
        local_cache_prompt: options.local_cache_prompt,
        tool_choice: match options.tool_choice {
            ToolChoice::Auto => wit::ToolChoice::Auto,
            ToolChoice::None => wit::ToolChoice::None,
            ToolChoice::Required => wit::ToolChoice::Required,
        },
        openai: openai_options_to_wit(&options.openai),
    }
}

fn provider_options_from_wit(options: wit::ProviderOptions) -> ProviderOptions {
    ProviderOptions {
        provider_turn_id: options.provider_turn_id,
        thinking_budget: options.thinking_budget,
        reasoning_effort: options.reasoning_effort.map(reasoning_effort_from_wit),
        cache_affinity: CacheAffinity {
            prompt_cache_key: options.cache_affinity.prompt_cache_key,
            provider_session_id: options.cache_affinity.provider_session_id,
        },
        prompt_cache_breakpoint: options.prompt_cache_breakpoint,
        local_cache_prompt: options.local_cache_prompt,
        tool_choice: match options.tool_choice {
            wit::ToolChoice::Auto => ToolChoice::Auto,
            wit::ToolChoice::None => ToolChoice::None,
            wit::ToolChoice::Required => ToolChoice::Required,
        },
        openai: openai_options_from_wit(options.openai),
    }
}

fn reasoning_effort_to_wit(effort: ReasoningEffort) -> wit::ReasoningEffort {
    match effort {
        ReasoningEffort::Off => wit::ReasoningEffort::Off,
        ReasoningEffort::Minimal => wit::ReasoningEffort::Minimal,
        ReasoningEffort::Low => wit::ReasoningEffort::Low,
        ReasoningEffort::Medium => wit::ReasoningEffort::Medium,
        ReasoningEffort::High => wit::ReasoningEffort::High,
        ReasoningEffort::XHigh => wit::ReasoningEffort::XHigh,
        ReasoningEffort::Max => wit::ReasoningEffort::Max,
    }
}

fn reasoning_effort_from_wit(effort: wit::ReasoningEffort) -> ReasoningEffort {
    match effort {
        wit::ReasoningEffort::Off => ReasoningEffort::Off,
        wit::ReasoningEffort::Minimal => ReasoningEffort::Minimal,
        wit::ReasoningEffort::Low => ReasoningEffort::Low,
        wit::ReasoningEffort::Medium => ReasoningEffort::Medium,
        wit::ReasoningEffort::High => ReasoningEffort::High,
        wit::ReasoningEffort::XHigh => ReasoningEffort::XHigh,
        wit::ReasoningEffort::Max => ReasoningEffort::Max,
    }
}

fn openai_options_to_wit(options: &OpenAiProviderOptions) -> wit::OpenaiOptions {
    wit::OpenaiOptions {
        reasoning_summary: options.reasoning_summary.map(|value| match value {
            OpenAiReasoningSummary::Auto => wit::OpenaiReasoningSummary::Auto,
            OpenAiReasoningSummary::Concise => wit::OpenaiReasoningSummary::Concise,
            OpenAiReasoningSummary::Detailed => wit::OpenaiReasoningSummary::Detailed,
            OpenAiReasoningSummary::Off => wit::OpenaiReasoningSummary::Off,
            OpenAiReasoningSummary::On => wit::OpenaiReasoningSummary::On,
        }),
        text_verbosity: options.text_verbosity.map(|value| match value {
            OpenAiTextVerbosity::Low => wit::OpenaiTextVerbosity::Low,
            OpenAiTextVerbosity::Medium => wit::OpenaiTextVerbosity::Medium,
            OpenAiTextVerbosity::High => wit::OpenaiTextVerbosity::High,
        }),
        service_tier: options.service_tier.map(|value| match value {
            OpenAiServiceTier::Auto => wit::OpenaiServiceTier::Auto,
            OpenAiServiceTier::Default => wit::OpenaiServiceTier::Default,
            OpenAiServiceTier::Flex => wit::OpenaiServiceTier::Flex,
            OpenAiServiceTier::Priority => wit::OpenaiServiceTier::Priority,
        }),
        oauth_transport: options.oauth_transport.map(|value| match value {
            OpenAiOauthTransport::Auto => wit::OpenaiOauthTransport::Auto,
            OpenAiOauthTransport::WebSocket => wit::OpenaiOauthTransport::WebSocket,
            OpenAiOauthTransport::WebSocketCached => wit::OpenaiOauthTransport::WebSocketCached,
            OpenAiOauthTransport::Sse => wit::OpenaiOauthTransport::Sse,
        }),
    }
}

fn openai_options_from_wit(options: wit::OpenaiOptions) -> OpenAiProviderOptions {
    OpenAiProviderOptions {
        reasoning_summary: options.reasoning_summary.map(|value| match value {
            wit::OpenaiReasoningSummary::Auto => OpenAiReasoningSummary::Auto,
            wit::OpenaiReasoningSummary::Concise => OpenAiReasoningSummary::Concise,
            wit::OpenaiReasoningSummary::Detailed => OpenAiReasoningSummary::Detailed,
            wit::OpenaiReasoningSummary::Off => OpenAiReasoningSummary::Off,
            wit::OpenaiReasoningSummary::On => OpenAiReasoningSummary::On,
        }),
        text_verbosity: options.text_verbosity.map(|value| match value {
            wit::OpenaiTextVerbosity::Low => OpenAiTextVerbosity::Low,
            wit::OpenaiTextVerbosity::Medium => OpenAiTextVerbosity::Medium,
            wit::OpenaiTextVerbosity::High => OpenAiTextVerbosity::High,
        }),
        service_tier: options.service_tier.map(|value| match value {
            wit::OpenaiServiceTier::Auto => OpenAiServiceTier::Auto,
            wit::OpenaiServiceTier::Default => OpenAiServiceTier::Default,
            wit::OpenaiServiceTier::Flex => OpenAiServiceTier::Flex,
            wit::OpenaiServiceTier::Priority => OpenAiServiceTier::Priority,
        }),
        oauth_transport: options.oauth_transport.map(|value| match value {
            wit::OpenaiOauthTransport::Auto => OpenAiOauthTransport::Auto,
            wit::OpenaiOauthTransport::WebSocket => OpenAiOauthTransport::WebSocket,
            wit::OpenaiOauthTransport::WebSocketCached => OpenAiOauthTransport::WebSocketCached,
            wit::OpenaiOauthTransport::Sse => OpenAiOauthTransport::Sse,
        }),
    }
}

fn cache_decision_to_wit(decision: &CacheDecision) -> wit::CacheDecision {
    wit::CacheDecision {
        transport: match decision.transport {
            CacheTransport::Websocket => wit::CacheTransport::Websocket,
            CacheTransport::Sse => wit::CacheTransport::Sse,
        },
        websocket_reused: decision.websocket_reused,
        continuation: match decision.continuation {
            CacheContinuation::Full => wit::CacheContinuation::Full,
            CacheContinuation::Delta => wit::CacheContinuation::Delta,
        },
        reset_reason: decision.reset_reason.map(|reason| match reason {
            CacheResetReason::RequestChangedOrHistoryNotAppendOnly => {
                wit::CacheResetReason::RequestChangedOrHistoryNotAppendOnly
            }
            CacheResetReason::PreviousResponseNotFound => {
                wit::CacheResetReason::PreviousResponseNotFound
            }
            CacheResetReason::WebsocketFallback => wit::CacheResetReason::WebsocketFallback,
            CacheResetReason::WebsocketRetry => wit::CacheResetReason::WebsocketRetry,
            CacheResetReason::ConnectionExpired => wit::CacheResetReason::ConnectionExpired,
            CacheResetReason::BusySessionFallback => wit::CacheResetReason::BusySessionFallback,
        }),
    }
}

fn cache_decision_from_wit(decision: wit::CacheDecision) -> CacheDecision {
    CacheDecision {
        transport: match decision.transport {
            wit::CacheTransport::Websocket => CacheTransport::Websocket,
            wit::CacheTransport::Sse => CacheTransport::Sse,
        },
        websocket_reused: decision.websocket_reused,
        continuation: match decision.continuation {
            wit::CacheContinuation::Full => CacheContinuation::Full,
            wit::CacheContinuation::Delta => CacheContinuation::Delta,
        },
        reset_reason: decision.reset_reason.map(|reason| match reason {
            wit::CacheResetReason::RequestChangedOrHistoryNotAppendOnly => {
                CacheResetReason::RequestChangedOrHistoryNotAppendOnly
            }
            wit::CacheResetReason::PreviousResponseNotFound => {
                CacheResetReason::PreviousResponseNotFound
            }
            wit::CacheResetReason::WebsocketFallback => CacheResetReason::WebsocketFallback,
            wit::CacheResetReason::WebsocketRetry => CacheResetReason::WebsocketRetry,
            wit::CacheResetReason::ConnectionExpired => CacheResetReason::ConnectionExpired,
            wit::CacheResetReason::BusySessionFallback => CacheResetReason::BusySessionFallback,
        }),
    }
}

fn stop_reason_to_wit(reason: &StopReason) -> wit::StopReason {
    match reason {
        StopReason::EndTurn => wit::StopReason::EndTurn,
        StopReason::MaxTokens => wit::StopReason::MaxTokens,
        StopReason::ToolUse => wit::StopReason::ToolUse,
        StopReason::StopSequence => wit::StopReason::StopSequence,
        StopReason::ContentFilter => wit::StopReason::ContentFilter,
        StopReason::Cancelled => wit::StopReason::Cancelled,
        StopReason::Deadline => wit::StopReason::Deadline,
        StopReason::Error => wit::StopReason::Error,
    }
}

pub(crate) fn stop_reason_from_wit(reason: wit::StopReason) -> StopReason {
    match reason {
        wit::StopReason::EndTurn => StopReason::EndTurn,
        wit::StopReason::MaxTokens => StopReason::MaxTokens,
        wit::StopReason::ToolUse => StopReason::ToolUse,
        wit::StopReason::StopSequence => StopReason::StopSequence,
        wit::StopReason::ContentFilter => StopReason::ContentFilter,
        wit::StopReason::Cancelled => StopReason::Cancelled,
        wit::StopReason::Deadline => StopReason::Deadline,
        wit::StopReason::Error => StopReason::Error,
    }
}

fn thinking_kind_to_wit(kind: ThinkingKind) -> wit::ThinkingKind {
    match kind {
        ThinkingKind::Hidden => wit::ThinkingKind::Hidden,
        ThinkingKind::Summary => wit::ThinkingKind::Summary,
        ThinkingKind::Full => wit::ThinkingKind::Full,
    }
}

fn thinking_kind_from_wit(kind: wit::ThinkingKind) -> ThinkingKind {
    match kind {
        wit::ThinkingKind::Hidden => ThinkingKind::Hidden,
        wit::ThinkingKind::Summary => ThinkingKind::Summary,
        wit::ThinkingKind::Full => ThinkingKind::Full,
    }
}

fn host_index_to_wit(index: usize, label: &str) -> Result<u64, String> {
    u64::try_from(index).map_err(|_| format!("{label} exceeds WIT range"))
}

fn wit_index_to_host(index: u64, label: &str) -> Result<usize, String> {
    usize::try_from(index).map_err(|_| format!("{label} exceeds host range"))
}
