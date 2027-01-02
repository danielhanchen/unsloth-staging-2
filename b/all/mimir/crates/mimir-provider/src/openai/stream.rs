// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::{
    sse::{SseByteStream, drive_sse},
    tool_names::ProviderToolNameMapper,
};
use mimir_types::{StopReason, StreamEvent, ThinkingKind, Usage};
use std::{collections::HashMap, time::Duration};
use tokio::sync::mpsc;

use crate::STREAM_IDLE_TIMEOUT;

#[derive(Default)]
struct OpenAiStreamState {
    next_index: usize,
    text_index: Option<usize>,
    thinking_index: Option<usize>,
    tool_calls: HashMap<usize, OpenAiToolCall>,
    has_tool_calls: bool,
    stop_reason: Option<StopReason>,
    usage: OpenAiUsageSnapshot,
}

#[derive(Clone, Copy, Default)]
struct OpenAiUsageSnapshot {
    prompt: u64,
    completion: u64,
    reasoning: u64,
    cache: CacheTokens,
}

struct OpenAiToolCall {
    block_index: usize,
    id: String,
    name: String,
    args: String,
    started: bool,
}

impl OpenAiStreamState {
    fn next_block_index(&mut self) -> usize {
        let index = self.next_index;
        self.next_index += 1;
        index
    }

    fn tool_call_mut(&mut self, delta_index: usize) -> &mut OpenAiToolCall {
        if !self.tool_calls.contains_key(&delta_index) {
            let block_index = self.next_block_index();
            self.tool_calls.insert(
                delta_index,
                OpenAiToolCall {
                    block_index,
                    id: String::new(),
                    name: String::new(),
                    args: String::new(),
                    started: false,
                },
            );
        }
        self.tool_calls
            .get_mut(&delta_index)
            .expect("tool call should exist after insertion")
    }
}

pub(crate) async fn run(
    client: reqwest::Client,
    req: reqwest::Request,
    tx: mpsc::Sender<StreamEvent>,
) {
    let Some(response) =
        crate::provider_http::execute_stream_request(&client, req, &tx, "OpenAI").await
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

    let _ = tx
        .send(StreamEvent::MessageStart {
            id: String::new(),
            model: String::new(),
        })
        .await;
    parse_response(response, tx).await;
}

async fn parse_response(response: reqwest::Response, tx: mpsc::Sender<StreamEvent>) {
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
    let mut lines = SseByteStream::new(stream, idle_timeout, "OpenAI Chat Completions");
    let mut state = OpenAiStreamState::default();

    drive_sse!(lines.next_data_line(&tx), data, break, {
        if data == "[DONE]" {
            finish_stream(&tx, &state).await;
            return;
        }

        if let Ok(json) = serde_json::from_str::<serde_json::Value>(&data)
            && let Some(reason) = handle_chunk(&tx, &json, &mut state).await
        {
            state.stop_reason = Some(reason);
        }
    });

    // Some servers close a finished reply without `[DONE]`.
    if state.stop_reason.is_some() {
        finish_stream(&tx, &state).await;
    }
}

async fn finish_stream(tx: &mpsc::Sender<StreamEvent>, state: &OpenAiStreamState) {
    let mut tool_calls = state.tool_calls.values().collect::<Vec<_>>();
    tool_calls.sort_by_key(|call| call.block_index);

    for tool_call in tool_calls {
        let index = tool_call.block_index;
        if !tool_call.started {
            let _ = tx
                .send(StreamEvent::ContentBlockStart {
                    index,
                    block_type: "tool_use".into(),
                    id: Some(tool_call.id.clone()),
                    name: Some(tool_call.name.clone()),
                    provider_data: serde_json::Value::Null,
                })
                .await;
            if !tool_call.args.is_empty() {
                let _ = tx
                    .send(StreamEvent::InputJsonDelta {
                        index,
                        partial_json: tool_call.args.clone(),
                    })
                    .await;
            }
        }
        let _ = tx.send(StreamEvent::ContentBlockStop { index }).await;
    }

    let mut open_blocks = [state.thinking_index, state.text_index]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    open_blocks.sort_unstable();
    for index in open_blocks {
        let _ = tx.send(StreamEvent::ContentBlockStop { index }).await;
    }

    let stop = final_stream_stop_reason(state);
    let _ = tx
        .send(StreamEvent::MessageDelta {
            stop_reason: Some(stop),
            usage: None,
        })
        .await;
    let _ = tx.send(StreamEvent::MessageStop).await;
}

async fn handle_chunk(
    tx: &mpsc::Sender<StreamEvent>,
    json: &serde_json::Value,
    state: &mut OpenAiStreamState,
) -> Option<StopReason> {
    let delta = &json["choices"][0]["delta"];
    let finish_reason = json["choices"][0]["finish_reason"].as_str();

    if let Some(thinking) = reasoning_delta(delta) {
        let index = if let Some(index) = state.thinking_index {
            index
        } else {
            let index = state.next_block_index();
            state.thinking_index = Some(index);
            let _ = tx
                .send(StreamEvent::ContentBlockStart {
                    index,
                    block_type: "thinking".into(),
                    id: None,
                    name: None,
                    provider_data: serde_json::Value::Null,
                })
                .await;
            index
        };
        let _ = tx
            .send(StreamEvent::ThinkingDelta {
                index,
                thinking: thinking.to_string(),
                kind: ThinkingKind::Full,
            })
            .await;
    }

    if let Some(text) = delta["content"].as_str().filter(|text| !text.is_empty()) {
        end_thinking(tx, state).await;
        let index = if let Some(index) = state.text_index {
            index
        } else {
            let index = state.next_block_index();
            state.text_index = Some(index);
            let _ = tx
                .send(StreamEvent::ContentBlockStart {
                    index,
                    block_type: "text".into(),
                    id: None,
                    name: None,
                    provider_data: serde_json::Value::Null,
                })
                .await;
            index
        };
        let _ = tx
            .send(StreamEvent::TextDelta {
                index,
                text: text.to_string(),
            })
            .await;
    }

    if let Some(tc_array) = delta["tool_calls"].as_array() {
        if !tc_array.is_empty() {
            end_thinking(tx, state).await;
            state.has_tool_calls = true;
        }
        for tool_call in tc_array {
            merge_tool_call_delta(tx, state, tool_call).await;
        }
    }

    let finish_reason =
        finish_reason.and_then(|reason| openai_stop_reason(reason, state.has_tool_calls));

    if let Some(usage) = json["usage"].as_object() {
        let usage = openai_usage_delta(usage, &mut state.usage);
        let _ = tx
            .send(StreamEvent::MessageDelta {
                stop_reason: finish_reason.clone(),
                usage: Some(usage),
            })
            .await;
    }

    finish_reason
}

/// Thinking is over with the first word of the answer or of a tool call, not
/// with the end of the stream. Thinking after that is a block of its own.
async fn end_thinking(tx: &mpsc::Sender<StreamEvent>, state: &mut OpenAiStreamState) {
    if let Some(index) = state.thinking_index.take() {
        let _ = tx.send(StreamEvent::ContentBlockStop { index }).await;
    }
}

async fn merge_tool_call_delta(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiStreamState,
    tool_call: &serde_json::Value,
) {
    let idx = tool_call["index"]
        .as_u64()
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(0);
    let start_event;
    let args_event;
    {
        let entry = state.tool_call_mut(idx);
        let old_id = entry.id.clone();
        let old_name = entry.name.clone();
        if let Some(id) = non_empty_str(&tool_call["id"]) {
            entry.id = id.to_string();
        }
        if let Some(name) = tool_call_name(tool_call) {
            entry.name = ProviderToolNameMapper::to_original_name(name);
        }

        let metadata_changed = entry.started && (entry.id != old_id || entry.name != old_name);
        if !entry.started || metadata_changed {
            entry.started = true;
            start_event = Some((entry.block_index, entry.id.clone(), entry.name.clone()));
        } else {
            start_event = None;
        }

        args_event = tool_call["function"]["arguments"]
            .as_str()
            .filter(|args| !args.is_empty())
            .map(|args| {
                entry.args.push_str(args);
                (entry.block_index, args.to_string())
            });
    }

    if let Some((index, id, name)) = start_event {
        let _ = tx
            .send(StreamEvent::ContentBlockStart {
                index,
                block_type: "tool_use".into(),
                id: Some(id),
                name: Some(name),
                provider_data: serde_json::Value::Null,
            })
            .await;
    }
    if let Some((index, partial_json)) = args_event {
        let _ = tx
            .send(StreamEvent::InputJsonDelta {
                index,
                partial_json,
            })
            .await;
    }
}

fn tool_call_name(tool_call: &serde_json::Value) -> Option<&str> {
    non_empty_str(&tool_call["function"]["name"]).or_else(|| non_empty_str(&tool_call["name"]))
}

fn non_empty_str(value: &serde_json::Value) -> Option<&str> {
    value.as_str().filter(|text| !text.is_empty())
}

fn reasoning_delta(delta: &serde_json::Value) -> Option<&str> {
    non_empty_str(&delta["reasoning_content"]).or_else(|| non_empty_str(&delta["reasoning"]))
}

// Chat usage objects are cumulative snapshots, but `StreamAccumulator` adds deltas.
fn openai_usage_delta(
    usage: &serde_json::Map<String, serde_json::Value>,
    state: &mut OpenAiUsageSnapshot,
) -> Usage {
    let previous = *state;
    let advance = |old: u64, next: Option<u64>| old.max(next.unwrap_or(old));
    state.prompt = advance(
        previous.prompt,
        usage
            .get("prompt_tokens")
            .and_then(serde_json::Value::as_u64),
    );
    state.completion = advance(
        previous.completion,
        usage
            .get("completion_tokens")
            .and_then(serde_json::Value::as_u64),
    );
    state.reasoning = advance(
        previous.reasoning,
        reasoning_tokens_from_details(usage, "completion_tokens_details")
            .or_else(|| reasoning_tokens_from_details(usage, "output_tokens_details")),
    );
    let cache = cache_tokens_from_usage(usage);
    state.cache.read = previous.cache.read.max(cache.read);
    state.cache.write = previous.cache.write.max(cache.write);
    let input_tokens = state.prompt - previous.prompt;
    let completion_tokens = state.completion - previous.completion;
    let reasoning_tokens = state.reasoning - previous.reasoning;
    Usage {
        input_tokens,
        output_tokens: completion_tokens.saturating_sub(reasoning_tokens),
        reasoning_tokens,
        cache_read_tokens: state.cache.read - previous.cache.read,
        cache_write_tokens: state.cache.write - previous.cache.write,
        total_tokens: input_tokens.saturating_add(completion_tokens),
        provider_usage: openai_provider_usage(usage, cache),
    }
}

fn openai_provider_usage(
    usage: &serde_json::Map<String, serde_json::Value>,
    cache_tokens: CacheTokens,
) -> serde_json::Value {
    let mut provider_usage = serde_json::Map::new();
    if let Some(prompt_tokens) = positive_token(usage.get("prompt_tokens")) {
        provider_usage.insert("cache_prompt_tokens".to_string(), prompt_tokens.into());
    }
    if cache_tokens.read > 0 {
        provider_usage.insert("cache_read_tokens".to_string(), cache_tokens.read.into());
    }
    if cache_tokens.write > 0 {
        provider_usage.insert("cache_write_tokens".to_string(), cache_tokens.write.into());
    }
    provider_usage.insert(
        "openai".to_string(),
        serde_json::Value::Object(usage.clone()),
    );
    serde_json::Value::Object(provider_usage)
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct CacheTokens {
    read: u64,
    write: u64,
}

fn cache_tokens_from_usage(usage: &serde_json::Map<String, serde_json::Value>) -> CacheTokens {
    let prompt_details = usage.get("prompt_tokens_details");
    CacheTokens {
        read: prompt_details
            .and_then(|details| details.get("cached_tokens"))
            .and_then(serde_json::Value::as_u64)
            .or_else(|| {
                usage
                    .get("prompt_cache_hit_tokens")
                    .and_then(serde_json::Value::as_u64)
            })
            .or_else(|| {
                usage
                    .get("cached_tokens")
                    .and_then(serde_json::Value::as_u64)
            })
            .unwrap_or(0),
        write: prompt_details
            .and_then(|details| details.get("cache_write_tokens"))
            .and_then(serde_json::Value::as_u64)
            .or_else(|| {
                prompt_details
                    .and_then(|details| details.get("created_cache_tokens"))
                    .and_then(serde_json::Value::as_u64)
            })
            .unwrap_or(0),
    }
}

fn positive_token(value: Option<&serde_json::Value>) -> Option<u64> {
    value
        .and_then(serde_json::Value::as_u64)
        .filter(|tokens| *tokens > 0)
}

fn reasoning_tokens_from_details(
    usage: &serde_json::Map<String, serde_json::Value>,
    details_key: &str,
) -> Option<u64> {
    usage
        .get(details_key)?
        .get("reasoning_tokens")
        .and_then(serde_json::Value::as_u64)
}

fn final_stream_stop_reason(state: &OpenAiStreamState) -> StopReason {
    match state.stop_reason.clone() {
        None | Some(StopReason::EndTurn | StopReason::ToolUse) if state.has_tool_calls => {
            StopReason::ToolUse
        }
        // Without a call to run, the same request would be sent again and again.
        None | Some(StopReason::ToolUse) => StopReason::EndTurn,
        Some(reason) => reason,
    }
}

fn openai_stop_reason(reason: &str, has_tool_calls: bool) -> Option<StopReason> {
    match reason {
        "stop" if has_tool_calls => Some(StopReason::ToolUse),
        "stop" => Some(StopReason::EndTurn),
        "tool_calls" | "function_call" => Some(StopReason::ToolUse),
        "length" => Some(StopReason::MaxTokens),
        "content_filter" => Some(StopReason::ContentFilter),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::StreamAccumulator;
    use futures::StreamExt;
    use mimir_types::{ContentBlock, MessageContent};

    async fn collect_response(mut rx: mpsc::Receiver<StreamEvent>) -> crate::CompletionResponse {
        let mut accumulator = StreamAccumulator::new();
        while let Some(event) = rx.recv().await {
            let is_stop = matches!(event, StreamEvent::MessageStop);
            accumulator.process_event(event);
            if is_stop {
                break;
            }
        }
        accumulator
            .into_response()
            .expect("stream should accumulate into a response")
    }

    #[test]
    fn usage_snapshots_preserve_absence_and_do_not_recount_regressions() {
        let mut state = OpenAiUsageSnapshot::default();
        for (raw, expected) in [
            (
                serde_json::json!({"prompt_tokens": 10, "completion_tokens": 4,
                "completion_tokens_details": {"reasoning_tokens": 2},
                "prompt_tokens_details": {"cached_tokens": 5, "cache_write_tokens": 2}}),
                (10, 2, 2, 5, 2, 14),
            ),
            (serde_json::json!({}), (0, 0, 0, 0, 0, 0)),
            (
                serde_json::json!({"prompt_tokens": null, "prompt_tokens_details": {"cached_tokens": "bad"}}),
                (0, 0, 0, 0, 0, 0),
            ),
            (
                serde_json::json!({"prompt_tokens": 8, "completion_tokens": 3,
                "prompt_tokens_details": {"cached_tokens": 0}}),
                (0, 0, 0, 0, 0, 0),
            ),
            (
                serde_json::json!({"prompt_tokens": 10, "completion_tokens": 4,
                "prompt_tokens_details": {"cached_tokens": 5}}),
                (0, 0, 0, 0, 0, 0),
            ),
            (
                serde_json::json!({"prompt_tokens": 12, "completion_tokens": 7,
                "completion_tokens_details": {"reasoning_tokens": 3},
                "prompt_tokens_details": {"cached_tokens": 6, "cache_write_tokens": 3}}),
                (2, 2, 1, 1, 1, 5),
            ),
        ] {
            let usage = openai_usage_delta(raw.as_object().unwrap(), &mut state);
            assert_eq!(usage.provider_usage["openai"], raw);
            assert_eq!(
                (
                    usage.input_tokens,
                    usage.output_tokens,
                    usage.reasoning_tokens,
                    usage.cache_read_tokens,
                    usage.cache_write_tokens,
                    usage.total_tokens
                ),
                expected
            );
        }
    }

    #[tokio::test]
    async fn usage_chunks_map_provider_token_fields_matrix() {
        struct Case {
            label: &'static str,
            payload: serde_json::Value,
            input_tokens: u64,
            output_tokens: u64,
            reasoning_tokens: u64,
            total_tokens: u64,
            cache_prompt_tokens: u64,
            cache_read_tokens: u64,
            cache_write_tokens: u64,

            openai_prompt_tokens: u64,
        }

        let cases = [
            Case {
                label: "usage_chunk_extracts_reasoning_tokens",
                payload: serde_json::json!({
                    "choices": [{"delta": {}, "finish_reason": null}],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 15,
                        "prompt_tokens_details": {"cached_tokens": 7, "cache_write_tokens": 2},
                        "completion_tokens_details": {"reasoning_tokens": 6}
                    }
                }),
                input_tokens: 10,
                output_tokens: 9,
                reasoning_tokens: 6,
                total_tokens: 25,
                cache_prompt_tokens: 10,
                cache_read_tokens: 7,
                cache_write_tokens: 2,

                openai_prompt_tokens: 10,
            },
            Case {
                label: "usage_chunk_extracts_openai_cache_fields",
                payload: serde_json::json!({
                    "choices": [{"delta": {}, "finish_reason": null}],
                    "usage": {
                        "prompt_tokens": 20,
                        "completion_tokens": 1,
                        "prompt_cache_hit_tokens": 5,
                        "prompt_tokens_details": {"cache_write_tokens": 3}
                    }
                }),
                input_tokens: 20,
                output_tokens: 1,
                reasoning_tokens: 0,
                total_tokens: 21,
                cache_prompt_tokens: 20,
                cache_read_tokens: 5,
                cache_write_tokens: 3,

                openai_prompt_tokens: 20,
            },
        ];

        for case in cases {
            let (tx, mut rx) = mpsc::channel(4);
            let mut state = OpenAiStreamState::default();
            handle_chunk(&tx, &case.payload, &mut state).await;

            let Some(StreamEvent::MessageDelta {
                usage: Some(usage), ..
            }) = rx.recv().await
            else {
                panic!("{}: usage delta should be emitted", case.label);
            };
            assert_eq!(usage.input_tokens, case.input_tokens, "{}", case.label);
            assert_eq!(usage.output_tokens, case.output_tokens, "{}", case.label);
            assert_eq!(
                usage.reasoning_tokens, case.reasoning_tokens,
                "{}",
                case.label
            );
            assert_eq!(usage.total_tokens, case.total_tokens, "{}", case.label);
            assert_eq!(
                usage.provider_usage["cache_prompt_tokens"], case.cache_prompt_tokens,
                "{}",
                case.label
            );
            assert_eq!(
                usage.cache_read_tokens, case.cache_read_tokens,
                "{}",
                case.label
            );
            assert_eq!(
                usage.cache_write_tokens, case.cache_write_tokens,
                "{}",
                case.label
            );

            assert_eq!(
                usage.provider_usage["openai"]["prompt_tokens"], case.openai_prompt_tokens,
                "{}",
                case.label
            );
        }
    }

    #[tokio::test]
    async fn idle_stream_returns_error() {
        let stream = futures::stream::iter([Ok::<_, String>(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n"
                .to_vec(),
        )])
        .chain(futures::stream::pending());
        let (tx, mut rx) = mpsc::channel(8);

        parse_byte_stream_with_idle_timeout(stream, tx, Duration::from_millis(20)).await;

        let mut saw_text = false;
        let mut saw_timeout = false;
        while let Some(event) = rx.recv().await {
            match event {
                StreamEvent::TextDelta { text, .. } if text == "hi" => saw_text = true,
                StreamEvent::Error { failure }
                    if failure.message.contains("timed out") && failure.is_retryable() =>
                {
                    saw_timeout = true;
                }
                _ => {}
            }
        }

        assert!(saw_text);
        assert!(saw_timeout);
    }

    async fn response_to(wire: &str) -> Option<crate::CompletionResponse> {
        let stream = futures::stream::iter([Ok::<_, String>(wire.as_bytes().to_vec())]);
        let (tx, mut rx) = mpsc::channel(64);
        parse_byte_stream_with_idle_timeout(stream, tx, Duration::from_secs(1)).await;
        let mut accumulator = StreamAccumulator::new();
        while let Some(event) = rx.recv().await {
            if matches!(event, StreamEvent::MessageStop) {
                return accumulator.into_response().ok();
            }
            accumulator.process_event(event);
        }
        None
    }

    #[tokio::test]
    async fn a_reply_without_tool_calls_never_asks_for_a_tool_round() {
        for (tool_calls, reason) in [("[]", "stop"), ("[]", "tool_calls"), ("null", "tool_calls")] {
            let wire = format!(
                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"hi\",\"tool_calls\":{tool_calls}}},\"finish_reason\":\"{reason}\"}}]}}\n\ndata: [DONE]\n\n"
            );
            let response = response_to(&wire).await.expect("a complete reply");
            assert_eq!(response.stop_reason, StopReason::EndTurn, "{wire}");
        }
    }

    #[tokio::test]
    async fn the_space_after_data_is_optional() {
        let wire = "data:{\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\ndata:[DONE]\n\n";
        let response = response_to(wire).await.expect("a complete reply");
        assert_eq!(response.message.model_text(), "hi");
    }

    #[tokio::test]
    async fn a_finished_reply_needs_no_done_line() {
        let chunk = |reason: &str| {
            format!(
                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"hi\"}},\"finish_reason\":{reason}}}]}}\n\n"
            )
        };
        let response = response_to(&chunk("\"length\"")).await;
        assert_eq!(
            response.expect("a complete reply").stop_reason,
            StopReason::MaxTokens
        );
        assert!(response_to(&chunk("null")).await.is_none(), "cut off");
    }

    #[tokio::test]
    async fn reasoning_content_streams_as_thinking_block() {
        let (tx, rx) = mpsc::channel(16);
        let mut state = OpenAiStreamState::default();

        handle_chunk(
            &tx,
            &serde_json::json!({
                "choices": [{
                    "delta": { "reasoning_content": "thinking" },
                    "finish_reason": null
                }]
            }),
            &mut state,
        )
        .await;
        handle_chunk(
            &tx,
            &serde_json::json!({
                "choices": [{
                    "delta": { "content": "Hello" },
                    "finish_reason": "stop"
                }]
            }),
            &mut state,
        )
        .await;
        finish_stream(&tx, &state).await;
        drop(tx);

        let response = collect_response(rx).await;
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("response should contain content blocks");
        };

        assert!(matches!(
            &blocks[0],
            ContentBlock::Thinking { thinking, kind, .. }
                if thinking == "thinking" && serde_json::to_value(kind).unwrap() == serde_json::json!("full")
        ));
        assert!(matches!(
            &blocks[1],
            ContentBlock::Text { text, .. } if text == "Hello"
        ));
    }

    #[tokio::test]
    async fn thinking_ends_with_the_first_word_of_the_answer() {
        let (tx, mut rx) = mpsc::channel(16);
        let mut state = OpenAiStreamState::default();
        for delta in [
            serde_json::json!({"reasoning_content": "Hm."}),
            serde_json::json!({"content": "Hel"}),
            serde_json::json!({"content": "lo"}),
        ] {
            let chunk = serde_json::json!({"choices": [{"delta": delta, "finish_reason": null}]});
            handle_chunk(&tx, &chunk, &mut state).await;
        }
        finish_stream(&tx, &state).await;
        drop(tx);

        let mut order = Vec::new();
        while let Some(event) = rx.recv().await {
            match event {
                StreamEvent::ContentBlockStop { index } => order.push(format!("stop {index}")),
                StreamEvent::TextDelta { text, .. } => order.push(text),
                _ => {}
            }
        }
        assert_eq!(order, ["stop 0", "Hel", "lo", "stop 1"]);
    }

    #[tokio::test]
    async fn reasoning_streams_as_thinking_block() {
        let (tx, rx) = mpsc::channel(16);
        let mut state = OpenAiStreamState::default();

        handle_chunk(
            &tx,
            &serde_json::json!({
                "choices": [{
                    "delta": { "reasoning": "thinking" },
                    "finish_reason": null
                }]
            }),
            &mut state,
        )
        .await;
        handle_chunk(
            &tx,
            &serde_json::json!({
                "choices": [{
                    "delta": { "content": "Hello" },
                    "finish_reason": "stop"
                }]
            }),
            &mut state,
        )
        .await;
        finish_stream(&tx, &state).await;
        drop(tx);

        let response = collect_response(rx).await;
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("response should contain content blocks");
        };

        assert!(matches!(
            &blocks[0],
            ContentBlock::Thinking { thinking, kind, .. }
                if thinking == "thinking" && serde_json::to_value(kind).unwrap() == serde_json::json!("full")
        ));
        assert!(matches!(
            &blocks[1],
            ContentBlock::Text { text, .. } if text == "Hello"
        ));
    }

    #[tokio::test]
    async fn reasoning_before_tool_call_preserves_block_order() {
        let (tx, rx) = mpsc::channel(16);
        let mut state = OpenAiStreamState::default();

        handle_chunk(
            &tx,
            &serde_json::json!({
                "choices": [{
                    "delta": { "reasoning_content": "Need a tool." },
                    "finish_reason": null
                }]
            }),
            &mut state,
        )
        .await;
        let provider_name = ProviderToolNameMapper::to_provider_name("lookup-weather.v2");
        handle_chunk(
            &tx,
            &serde_json::json!({
                "choices": [{
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "id": "call-1",
                            "function": {
                                "name": provider_name,
                                "arguments": "{\"query\""
                            }
                        }]
                    },
                    "finish_reason": null
                }]
            }),
            &mut state,
        )
        .await;
        handle_chunk(
            &tx,
            &serde_json::json!({
                "choices": [{
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "function": { "arguments": ":\"weather\"}" }
                        }]
                    },
                    "finish_reason": "tool_calls"
                }]
            }),
            &mut state,
        )
        .await;
        finish_stream(&tx, &state).await;
        drop(tx);

        let response = collect_response(rx).await;
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("response should contain content blocks");
        };

        assert!(matches!(
            &blocks[0],
            ContentBlock::Thinking { thinking, .. } if thinking == "Need a tool."
        ));
        assert!(matches!(
            &blocks[1],
            ContentBlock::ToolCall { id, name, arguments, .. }
                if id == "call-1" && name == "lookup-weather.v2" && arguments["query"] == "weather"
        ));
        assert_eq!(response.stop_reason, StopReason::ToolUse);
    }

    #[tokio::test]
    async fn tool_call_with_stop_finish_reason_returns_tool_use() {
        let (tx, rx) = mpsc::channel(16);
        let mut state = OpenAiStreamState::default();
        let provider_name = ProviderToolNameMapper::to_provider_name("search_paths_by_glob");

        let reason = handle_chunk(
            &tx,
            &serde_json::json!({
                "choices": [{
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "id": "call-1",
                            "function": {
                                "name": provider_name,
                                "arguments": "{\"pattern\":\"crates/*/Cargo.toml\"}"
                            }
                        }]
                    },
                    "finish_reason": "stop"
                }]
            }),
            &mut state,
        )
        .await;
        assert_eq!(reason, Some(StopReason::ToolUse));

        finish_stream(&tx, &state).await;
        drop(tx);

        let response = collect_response(rx).await;
        assert_eq!(response.stop_reason, StopReason::ToolUse);
        assert!(response.message.has_tool_call());
    }

    #[tokio::test]
    async fn tool_call_deltas_stream_before_finish() {
        let (tx, mut rx) = mpsc::channel(16);
        let mut state = OpenAiStreamState::default();
        let provider_name = ProviderToolNameMapper::to_provider_name("lookup-weather.v2");

        handle_chunk(
            &tx,
            &serde_json::json!({
                "choices": [{
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "id": "call-1",
                            "function": {
                                "name": provider_name,
                                "arguments": "{\"query\""
                            }
                        }]
                    },
                    "finish_reason": null
                }]
            }),
            &mut state,
        )
        .await;

        assert!(matches!(
            rx.recv().await,
            Some(StreamEvent::ContentBlockStart {
                index: 0,
                block_type,
                id: Some(id),
                name: Some(name),
                ..
            }) if block_type == "tool_use" && id == "call-1" && name == "lookup-weather.v2"
        ));
        assert!(matches!(
            rx.recv().await,
            Some(StreamEvent::InputJsonDelta {
                index: 0,
                partial_json,
            }) if partial_json == "{\"query\""
        ));
        assert!(rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn empty_tool_call_name_delta_does_not_clear_previous_name() {
        let (tx, rx) = mpsc::channel(16);
        let mut state = OpenAiStreamState::default();

        handle_chunk(
            &tx,
            &serde_json::json!({
                "choices": [{
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "id": "call-1",
                            "function": {
                                "name": "update_status",
                                "arguments": ""
                            }
                        }]
                    },
                    "finish_reason": null
                }]
            }),
            &mut state,
        )
        .await;
        handle_chunk(
            &tx,
            &serde_json::json!({
                "choices": [{
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "id": "",
                            "function": {
                                "name": "",
                                "arguments": "{\"analysis\":\"work\"}"
                            }
                        }]
                    },
                    "finish_reason": "tool_calls"
                }]
            }),
            &mut state,
        )
        .await;
        finish_stream(&tx, &state).await;
        drop(tx);

        let response = collect_response(rx).await;
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("response should contain content blocks");
        };

        assert!(matches!(
            &blocks[0],
            ContentBlock::ToolCall { id, name, arguments, .. }
                if id == "call-1" && name == "update_status" && arguments["analysis"] == "work"
        ));
    }
}
