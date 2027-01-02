// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::tool_args::parse_tool_arguments;
use mimir_types::{
    CacheDecision, ContentBlock, Message, MessageContent, MessageMetadata, ProviderMetadata,
    Result, StopReason, StreamEvent, ThinkingKind, Usage,
};
use std::{
    collections::{BTreeMap, VecDeque},
    sync::atomic::{AtomicU64, Ordering},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

static NEXT_GENERATED_TOOL_CALL_ID: AtomicU64 = AtomicU64::new(1);

/// MiniMax's internal channel delimiter must never appear in assistant text.
const MINIMAX_CONTROL_DELIMITER: &str = "]<]minimax[>[";

const MINIMAX_PROTOCOL_ERROR_TEXT: &str = "Provider returned malformed MiniMax tool-call protocol instead of a structured tool call or final response.";

/// Caps persisted diagnostics at 4,096 Unicode scalar values, roughly 16 KiB encoded.
const MINIMAX_PROTOCOL_DIAGNOSTIC_CHAR_LIMIT: usize = 4_096;

/// The leading window gives framing context; most of the budget is for the payload after the delimiter.
const MINIMAX_PROTOCOL_DIAGNOSTIC_LEADING_CHARS: usize = 512;

#[derive(Debug, PartialEq, Eq)]
struct MiniMaxProtocolDiagnostic {
    raw_text: String,
    original_char_count: usize,
    truncated: bool,
}

#[derive(Default)]
struct PendingBlock {
    block_type: Option<String>,
    text: Option<String>,
    json: Option<String>,
    thinking: Option<String>,
    thinking_kind: Option<ThinkingKind>,
    /// The first word of thinking that is streamed whole. The wait before it was
    /// the prompt being read, or a model being loaded.
    full_thinking_since: Option<Instant>,
    thinking_signature: Option<String>,
    tool_call_id: Option<String>,
    tool_call_name: Option<String>,
    provider_data: Option<serde_json::Value>,
}

impl PendingBlock {
    fn has_content(&self) -> bool {
        self.text.is_some()
            || self.json.is_some()
            || self.thinking.is_some()
            || self.thinking_signature.is_some()
    }
}

pub struct StreamAccumulator {
    content_blocks: BTreeMap<usize, ContentBlock>,
    pending_blocks: BTreeMap<usize, PendingBlock>,
    stop_reason: Option<StopReason>,
    usage: Usage,
    model: Option<String>,
    message_id: Option<String>,
    /// Last decision of this attempt: a reconnect or fallback supersedes the initial one.
    cache_decision: Option<CacheDecision>,
    /// End of the previous block, initially the attempt start, so reasoning before the first delta counts.
    previous_block_end: Instant,
}

impl StreamAccumulator {
    #[must_use]
    pub fn new() -> Self {
        Self {
            content_blocks: BTreeMap::new(),
            pending_blocks: BTreeMap::new(),
            stop_reason: None,
            usage: Usage::default(),
            model: None,
            message_id: None,
            cache_decision: None,
            previous_block_end: Instant::now(),
        }
    }

    pub fn process_event(&mut self, event: StreamEvent) {
        match event {
            StreamEvent::MessageStart { id, model } => {
                self.message_id = Some(id);
                self.model = Some(model);
            }
            StreamEvent::ContentBlockStart {
                index,
                block_type,
                id,
                name,
                provider_data,
            } => {
                let pending = self.pending_blocks.entry(index).or_default();
                pending.block_type = Some(block_type);
                if !provider_data.is_null() {
                    pending.provider_data = Some(provider_data);
                }
                if let Some(id) = id {
                    pending.tool_call_id = Some(id);
                }
                if let Some(name) = name {
                    pending.tool_call_name = Some(name);
                }
            }
            StreamEvent::TextDelta { index, text } => {
                self.pending_blocks
                    .entry(index)
                    .or_default()
                    .text
                    .get_or_insert_default()
                    .push_str(&text);
            }
            StreamEvent::InputJsonDelta {
                index,
                partial_json,
            } => {
                self.pending_blocks
                    .entry(index)
                    .or_default()
                    .json
                    .get_or_insert_default()
                    .push_str(&partial_json);
            }
            StreamEvent::ThinkingDelta {
                index,
                thinking,
                kind,
            } => self.push_thinking(index, &thinking, kind),
            StreamEvent::ThinkingSignatureDelta { index, signature } => {
                self.pending_blocks
                    .entry(index)
                    .or_default()
                    .thinking_signature
                    .get_or_insert_default()
                    .push_str(&signature);
            }
            StreamEvent::ContentBlockStop { index } => {
                if let Some(block) = self.finish_content_block(index) {
                    self.content_blocks.insert(index, block);
                }
            }
            StreamEvent::MessageDelta { stop_reason, usage } => {
                if let Some(sr) = stop_reason {
                    self.stop_reason = Some(sr);
                }
                if let Some(u) = usage {
                    self.usage.merge(&u);
                }
            }
            StreamEvent::CacheDecision(decision) => self.cache_decision = Some(decision),
            StreamEvent::MessageStop | StreamEvent::Ping | StreamEvent::Error { .. } => {}
        }
    }

    fn push_thinking(&mut self, index: usize, thinking: &str, kind: ThinkingKind) {
        let pending = self.pending_blocks.entry(index).or_default();
        pending
            .block_type
            .get_or_insert_with(|| "thinking".to_string());
        if kind == ThinkingKind::Full {
            pending.full_thinking_since.get_or_insert_with(Instant::now);
        }
        match pending.thinking_kind {
            Some(previous) if previous.is_visible() && kind == ThinkingKind::Hidden => {}
            Some(ThinkingKind::Hidden) if kind.is_visible() => {
                pending.thinking = Some(thinking.to_string());
                pending.thinking_kind = Some(kind);
            }
            _ => {
                pending.thinking.get_or_insert_default().push_str(thinking);
                pending.thinking_kind.get_or_insert(kind);
            }
        }
    }

    fn finish_content_block(&mut self, index: usize) -> Option<ContentBlock> {
        let pending = self.pending_blocks.remove(&index)?;
        let ended = Instant::now();
        let started = std::mem::replace(&mut self.previous_block_end, ended);
        match pending.block_type.as_deref().unwrap_or_default() {
            "text" => {
                let (provider_metadata, _) = split_provider_data(pending.provider_data);
                Some(ContentBlock::Text {
                    text: pending.text.unwrap_or_default(),
                    provider_metadata,
                })
            }
            "tool_use" => {
                let (arguments, raw_arguments) =
                    parse_tool_arguments(&pending.json.unwrap_or_default());
                let (provider_metadata, provider_data) = split_provider_data(pending.provider_data);
                Some(ContentBlock::ToolCall {
                    raw_arguments,
                    invocation: None,
                    id: pending
                        .tool_call_id
                        .filter(|id| !id.is_empty())
                        .unwrap_or_else(|| generated_tool_call_id(index)),
                    name: pending.tool_call_name.unwrap_or_default(),
                    arguments,
                    provider_data,
                    provider_metadata,
                })
            }
            "thinking" => {
                let (provider_metadata, _) = split_provider_data(pending.provider_data);
                let started = pending.full_thinking_since.unwrap_or(started);
                Some(ContentBlock::Thinking {
                    thinking: pending.thinking.unwrap_or_default(),
                    signature: pending.thinking_signature.unwrap_or_default(),
                    kind: pending.thinking_kind.unwrap_or_default(),
                    duration_ms: u64::try_from(
                        ended.saturating_duration_since(started).as_millis(),
                    )
                    .unwrap_or(u64::MAX),
                    provider_metadata,
                })
            }
            "redacted_thinking" | "redactedThinking" => Some(ContentBlock::RedactedThinking {
                data: redacted_thinking_data(pending.provider_data),
            }),
            _ => None,
        }
    }

    /// The block list is empty when no output arrived; journals retain this assistant shape.
    pub fn into_response(mut self) -> Result<super::CompletionResponse> {
        self.finish_open_blocks();
        let mut content_blocks = std::mem::take(&mut self.content_blocks)
            .into_values()
            .collect::<Vec<_>>();
        let protocol_diagnostic = minimax_protocol_diagnostic(&content_blocks);
        if protocol_diagnostic.is_some() {
            content_blocks = vec![ContentBlock::Text {
                text: MINIMAX_PROTOCOL_ERROR_TEXT.to_string(),
                provider_metadata: ProviderMetadata::default(),
            }];
            if self.stop_reason != Some(StopReason::Cancelled) {
                self.stop_reason = Some(StopReason::Error);
            }
        }
        let content = MessageContent::Blocks(content_blocks);
        let mut provider_data = serde_json::Map::new();
        if let Some(id) = self.message_id.filter(|id| !id.is_empty()) {
            provider_data.insert("providerMessageId".to_string(), id.into());
        }
        if let Some(decision) = self.cache_decision.take() {
            provider_data.insert(
                "cacheDecision".to_string(),
                serde_json::to_value(decision).unwrap_or_default(),
            );
        }
        if let Some(diagnostic) = protocol_diagnostic {
            provider_data.insert(
                "providerProtocolError".to_string(),
                serde_json::json!({
                    "kind": "minimaxControlDelimiter",
                    "rawText": diagnostic.raw_text,
                    "originalCharCount": diagnostic.original_char_count,
                    "truncated": diagnostic.truncated,
                }),
            );
        }
        let provider_data = if provider_data.is_empty() {
            serde_json::Value::Null
        } else {
            serde_json::Value::Object(provider_data)
        };
        let response_stop_reason = self.stop_reason.clone().unwrap_or(StopReason::EndTurn);
        let message = Message::assistant_with_metadata(
            content,
            MessageMetadata {
                model: self.model,
                usage: Some(self.usage.clone()),

                request_token_anchor: None,
                stop_reason: self.stop_reason.clone(),
                provider_data,
            },
        );

        Ok(super::CompletionResponse {
            message,
            usage: self.usage,
            stop_reason: response_stop_reason,
        })
    }
    #[must_use]
    pub fn usage(&self) -> &Usage {
        &self.usage
    }

    #[must_use]
    pub fn has_output(&self) -> bool {
        !self.content_blocks.is_empty()
            || self.pending_blocks.values().any(|pending| {
                pending.text.is_some()
                    || pending.thinking.is_some()
                    || pending.thinking_signature.is_some()
                    || pending.block_type.as_deref() == Some("thinking")
            })
    }

    /// Builds a cancelled response from the content so far, without its tool calls.
    pub fn into_cancelled_response(
        mut self,
        fallback_model: &str,
    ) -> Result<super::CompletionResponse> {
        self.finish_open_blocks();
        self.discard_tool_call_blocks();
        if self.model.is_none() && !fallback_model.is_empty() {
            self.model = Some(fallback_model.to_string());
        }
        self.stop_reason = Some(StopReason::Cancelled);
        self.into_response()
    }

    fn finish_open_blocks(&mut self) {
        let indices = self.pending_blocks.keys().copied().collect::<Vec<_>>();
        for index in indices {
            let has_pending_content = self
                .pending_blocks
                .get(&index)
                .is_some_and(PendingBlock::has_content);
            if self.content_blocks.contains_key(&index) && !has_pending_content {
                self.pending_blocks.remove(&index);
                continue;
            }
            if let Some(block) = self.finish_content_block(index) {
                self.content_blocks.insert(index, block);
            }
        }
    }

    fn discard_tool_call_blocks(&mut self) {
        self.content_blocks
            .retain(|_, block| !matches!(block, ContentBlock::ToolCall { .. }));
    }
}

fn split_provider_data(
    provider_data: Option<serde_json::Value>,
) -> (ProviderMetadata, serde_json::Value) {
    let provider_data = provider_data.unwrap_or(serde_json::Value::Null);
    match serde_json::from_value::<ProviderMetadata>(provider_data.clone()) {
        Ok(metadata) if !metadata.is_empty() => (metadata, serde_json::Value::Null),
        _ => (ProviderMetadata::default(), provider_data),
    }
}

fn redacted_thinking_data(provider_data: Option<serde_json::Value>) -> String {
    provider_data
        .and_then(|value| match value {
            serde_json::Value::Object(mut map) => map.remove("data"),
            _ => None,
        })
        .and_then(|value| value.as_str().map(ToString::to_string))
        .unwrap_or_default()
}

fn minimax_protocol_diagnostic(
    content_blocks: &[ContentBlock],
) -> Option<MiniMaxProtocolDiagnostic> {
    let delimiter_chars = MINIMAX_CONTROL_DELIMITER.chars().count();
    let mut leading_context = VecDeque::with_capacity(MINIMAX_PROTOCOL_DIAGNOSTIC_LEADING_CHARS);
    let mut raw_text: Option<String> = None;
    let mut raw_char_count = 0;
    let mut original_char_count = 0;

    for character in content_blocks
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .flat_map(str::chars)
    {
        original_char_count += 1;

        if let Some(text) = raw_text.as_mut() {
            if raw_char_count < MINIMAX_PROTOCOL_DIAGNOSTIC_CHAR_LIMIT {
                text.push(character);
                raw_char_count += 1;
            }
            continue;
        }

        leading_context.push_back(character);
        if leading_context.len() > MINIMAX_PROTOCOL_DIAGNOSTIC_LEADING_CHARS {
            leading_context.pop_front();
        }

        let delimiter_found = leading_context.len() >= delimiter_chars
            && leading_context
                .iter()
                .rev()
                .take(delimiter_chars)
                .copied()
                .eq(MINIMAX_CONTROL_DELIMITER.chars().rev());
        if delimiter_found {
            raw_char_count = leading_context.len();
            raw_text = Some(leading_context.iter().collect::<String>());
        }
    }

    raw_text.map(|raw_text| MiniMaxProtocolDiagnostic {
        raw_text,
        original_char_count,
        truncated: raw_char_count < original_char_count,
    })
}

fn generated_tool_call_id(index: usize) -> String {
    let sequence = NEXT_GENERATED_TOOL_CALL_ID.fetch_add(1, Ordering::Relaxed);
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    format!("generated-tool-{timestamp}-{sequence}-{index}")
}

impl Default for StreamAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_call_block_preserves_provider_data() {
        let mut accumulator = StreamAccumulator::new();
        accumulator.process_event(StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "tool_use".into(),
            id: Some("gemini-tool-0".into()),
            name: Some("Read".into()),
            provider_data: serde_json::json!({
                "gemini": {
                    "functionCallId": "fc-1",
                    "thoughtSignature": "sig-1"
                }
            }),
        });
        accumulator.process_event(StreamEvent::InputJsonDelta {
            index: 0,
            partial_json: "{}".into(),
        });
        accumulator.process_event(StreamEvent::ContentBlockStop { index: 0 });

        let response = accumulator.into_response().unwrap();
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("expected block content");
        };
        let ContentBlock::ToolCall {
            id, provider_data, ..
        } = &blocks[0]
        else {
            panic!("expected tool call");
        };
        assert_eq!(id, "gemini-tool-0");
        assert_eq!(provider_data["gemini"]["functionCallId"], "fc-1");
    }

    #[test]
    fn tool_call_block_gets_unique_generated_id_when_provider_omits_id() {
        let (id, name) = tool_call_with_provider_id(3, Some(String::new()));
        assert!(id.starts_with("generated-tool-"));
        assert!(id.ends_with("-3"));
        assert_eq!(name, "read_file");

        let (next_id, _) = tool_call_with_provider_id(3, None);
        assert_ne!(id, next_id);
    }

    #[test]
    fn malformed_tool_call_arguments_use_null_without_fabricating_an_object() {
        for partial_json in ["null", "{"] {
            assert_eq!(
                tool_call_arguments_from(partial_json),
                serde_json::Value::Null,
                "partial JSON: {partial_json}"
            );
        }
    }

    #[test]
    fn empty_cancelled_response_serializes_as_assistant_blocks() {
        let response = StreamAccumulator::new()
            .into_cancelled_response("test-model")
            .unwrap();
        assert_eq!(response.stop_reason, StopReason::Cancelled);
        let wire = serde_json::to_value(&response.message).unwrap();
        assert_eq!(wire["role"], "assistant");
        assert_eq!(wire["model"], "test-model");
        assert_eq!(wire["stopReason"], "cancelled");
        assert_eq!(
            wire["usage"],
            serde_json::to_value(&response.usage).unwrap()
        );
        assert_eq!(
            wire["content"],
            serde_json::json!([]),
            "cancelled assistant payload: {wire}"
        );
    }

    #[test]
    fn cancelled_response_drops_unexecuted_tool_calls() {
        let mut accumulator = StreamAccumulator::new();
        accumulator.process_event(StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "text".into(),
            id: None,
            name: None,
            provider_data: serde_json::Value::Null,
        });
        accumulator.process_event(StreamEvent::TextDelta {
            index: 0,
            text: "before tool".into(),
        });
        accumulator.process_event(StreamEvent::ContentBlockStop { index: 0 });
        accumulator.process_event(StreamEvent::ContentBlockStart {
            index: 1,
            block_type: "tool_use".into(),
            id: Some("call-1".into()),
            name: Some("submit".into()),
            provider_data: serde_json::Value::Null,
        });
        accumulator.process_event(StreamEvent::InputJsonDelta {
            index: 1,
            partial_json: "{}".into(),
        });
        accumulator.process_event(StreamEvent::ContentBlockStop { index: 1 });

        let response = accumulator.into_cancelled_response("test-model").unwrap();

        assert_eq!(response.stop_reason, StopReason::Cancelled);
        assert_eq!(response.message.display_text(), "before tool");
        assert!(!response.message.has_tool_call());
    }

    fn tool_call_arguments_from(partial_json: &str) -> serde_json::Value {
        let mut accumulator = StreamAccumulator::new();
        accumulator.process_event(StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "tool_use".into(),
            id: Some("call-1".into()),
            name: Some("Write".into()),
            provider_data: serde_json::Value::Null,
        });
        accumulator.process_event(StreamEvent::InputJsonDelta {
            index: 0,
            partial_json: partial_json.into(),
        });
        accumulator.process_event(StreamEvent::ContentBlockStop { index: 0 });

        let response = accumulator.into_response().unwrap();
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("expected block content");
        };
        let ContentBlock::ToolCall { arguments, .. } = &blocks[0] else {
            panic!("expected tool call");
        };
        arguments.clone()
    }

    fn tool_call_with_provider_id(index: usize, id: Option<String>) -> (String, String) {
        let mut accumulator = StreamAccumulator::new();
        accumulator.process_event(StreamEvent::ContentBlockStart {
            index,
            block_type: "tool_use".into(),
            id,
            name: Some("read_file".into()),
            provider_data: serde_json::Value::Null,
        });
        accumulator.process_event(StreamEvent::InputJsonDelta {
            index,
            partial_json: "{}".into(),
        });
        accumulator.process_event(StreamEvent::ContentBlockStop { index });

        let response = accumulator.into_response().unwrap();
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("expected block content");
        };
        let ContentBlock::ToolCall { id, name, .. } = &blocks[0] else {
            panic!("expected tool call");
        };
        (id.clone(), name.clone())
    }

    #[test]
    fn thinking_duration_includes_reasoning_latency() {
        let mut accumulator = StreamAccumulator::new();
        accumulator.previous_block_end = Instant::now()
            .checked_sub(std::time::Duration::from_secs(2))
            .unwrap();
        for event in [
            StreamEvent::ContentBlockStart {
                index: 0,
                block_type: "thinking".into(),
                id: None,
                name: None,
                provider_data: serde_json::Value::Null,
            },
            StreamEvent::ContentBlockStop { index: 0 },
            StreamEvent::ContentBlockStart {
                index: 1,
                block_type: "text".into(),
                id: None,
                name: None,
                provider_data: serde_json::Value::Null,
            },
            StreamEvent::TextDelta {
                index: 1,
                text: "checking".into(),
            },
            StreamEvent::ContentBlockStop { index: 1 },
            StreamEvent::ThinkingDelta {
                index: 2,
                thinking: "next step".into(),
                kind: ThinkingKind::Summary,
            },
            StreamEvent::ContentBlockStop { index: 2 },
        ] {
            accumulator.process_event(event);
        }

        let response = accumulator.into_response().unwrap();
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("expected block content");
        };
        assert!(matches!(
            &blocks[0],
            ContentBlock::Thinking { duration_ms, .. } if *duration_ms >= 2_000
        ));
        assert!(
            matches!(
                &blocks[2],
                ContentBlock::Thinking { duration_ms, .. } if *duration_ms < 2_000
            ),
            "later thinking starts at the end of the previous block"
        );
    }

    #[test]
    fn thinking_streamed_whole_is_timed_from_its_first_word() {
        let mut accumulator = StreamAccumulator::new();
        // The server read the prompt for a minute.
        accumulator.previous_block_end = Instant::now()
            .checked_sub(std::time::Duration::from_secs(60))
            .unwrap();
        accumulator.process_event(StreamEvent::ThinkingDelta {
            index: 0,
            thinking: "Hm.".into(),
            kind: ThinkingKind::Full,
        });
        let response = accumulator.into_response().unwrap();
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("expected block content");
        };
        assert!(matches!(
            &blocks[0],
            ContentBlock::Thinking { duration_ms, .. } if *duration_ms < 60_000
        ));
    }

    #[test]
    fn cancelled_response_settles_unstopped_thinking_with_required_duration() {
        let mut accumulator = StreamAccumulator::new();
        accumulator.process_event(StreamEvent::ThinkingDelta {
            index: 0,
            thinking: "reasoning".into(),
            kind: ThinkingKind::Hidden,
        });
        accumulator.previous_block_end = Instant::now()
            .checked_sub(std::time::Duration::from_millis(1_250))
            .unwrap();

        let response = accumulator.into_cancelled_response("test-model").unwrap();
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("expected block content");
        };
        assert_eq!(response.stop_reason, StopReason::Cancelled);
        assert!(matches!(
            &blocks[0],
            ContentBlock::Thinking { duration_ms, .. } if *duration_ms >= 1_250
        ));
    }

    #[test]
    fn thinking_block_preserves_signature() {
        let mut accumulator = StreamAccumulator::new();
        accumulator.process_event(StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "thinking".into(),
            id: None,
            name: None,
            provider_data: serde_json::Value::Null,
        });
        accumulator.process_event(StreamEvent::ThinkingDelta {
            index: 0,
            thinking: "reasoning".into(),
            kind: ThinkingKind::Hidden,
        });
        accumulator.process_event(StreamEvent::ThinkingSignatureDelta {
            index: 0,
            signature: "sig-1".into(),
        });
        accumulator.process_event(StreamEvent::ContentBlockStop { index: 0 });

        let response = accumulator.into_response().unwrap();
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("expected block content");
        };
        assert!(matches!(
            &blocks[0],
            ContentBlock::Thinking {
                thinking,
                signature,
                kind,
                ..
            } if thinking == "reasoning" && signature == "sig-1" && *kind == ThinkingKind::Hidden
        ));
    }

    #[test]
    fn out_of_order_deltas_and_partial_cancellation_preserve_non_tool_blocks() {
        let mut accumulator = StreamAccumulator::new();
        accumulator.process_event(StreamEvent::TextDelta {
            index: 2,
            text: "partial answer".into(),
        });
        accumulator.process_event(StreamEvent::ContentBlockStart {
            index: 2,
            block_type: "text".into(),
            id: None,
            name: None,
            provider_data: serde_json::to_value(ProviderMetadata::openai_responses(
                "msg-2",
                Some(mimir_types::OpenAiResponsesPhase::FinalAnswer),
            ))
            .unwrap(),
        });
        accumulator.process_event(StreamEvent::ThinkingSignatureDelta {
            index: 1,
            signature: "sig-1".into(),
        });
        accumulator.process_event(StreamEvent::ThinkingDelta {
            index: 1,
            thinking: "partial reasoning".into(),
            kind: ThinkingKind::Hidden,
        });
        accumulator.process_event(StreamEvent::InputJsonDelta {
            index: 3,
            partial_json: "{\"path\":\"ignored\"}".into(),
        });
        accumulator.process_event(StreamEvent::ContentBlockStart {
            index: 3,
            block_type: "tool_use".into(),
            id: Some("call-3".into()),
            name: Some("read_file".into()),
            provider_data: serde_json::Value::Null,
        });

        let response = accumulator.into_cancelled_response("test-model").unwrap();
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("expected block content");
        };

        assert_eq!(response.stop_reason, StopReason::Cancelled);
        assert_eq!(blocks.len(), 2);
        assert!(matches!(
            &blocks[0],
            ContentBlock::Thinking { thinking, signature, .. }
                if thinking == "partial reasoning" && signature == "sig-1"
        ));
        assert!(matches!(
            &blocks[1],
            ContentBlock::Text { text, provider_metadata }
                if text == "partial answer"
                    && provider_metadata
                        .openai_responses
                        .as_ref()
                        .is_some_and(|metadata| metadata.item_id == "msg-2")
        ));
        assert!(!response.message.has_tool_call());
    }

    #[test]

    fn redacted_thinking_block_preserves_data() {
        let mut accumulator = StreamAccumulator::new();
        accumulator.process_event(StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "redacted_thinking".into(),
            id: None,
            name: None,
            provider_data: serde_json::json!({
                "type": "redacted_thinking",
                "data": "encrypted-payload"
            }),
        });
        accumulator.process_event(StreamEvent::ContentBlockStop { index: 0 });

        let response = accumulator.into_response().unwrap();
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("expected block content");
        };
        assert!(matches!(
            &blocks[0],
            ContentBlock::RedactedThinking { data } if data == "encrypted-payload"
        ));
    }
}
