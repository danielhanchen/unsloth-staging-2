// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::slots::{
    OpenAiResponsesStreamState, ResponsesOutputSlot, ResponsesSlotKind, append_thinking_delta,
    event_slot_keys, final_text_delta, final_thinking_delta, finish_summary_part,
    finish_summary_text, mark_summary_part_finished,
};
use crate::tool_names::ProviderToolNameMapper;
use mimir_types::*;

#[derive(Clone, Copy)]
enum WireEventName {
    Created,
    Text(TextEvent),
    Thinking(ThinkingEvent),
    OutputItem,
    ToolArguments(ToolArgumentsEvent),
    Terminal(TerminalEvent),
    Error,
    Ignored,
    Unknown,
}

#[derive(Clone, Copy)]
enum TextEvent {
    Delta,
    Done,
}

#[derive(Clone, Copy)]
enum ThinkingEvent {
    HiddenDelta,
    SummaryDelta,
    HiddenDone,
    SummaryDone,
    SummaryPartAdded,
    SummaryPartDone,
}

#[derive(Clone, Copy)]
enum ToolArgumentsEvent {
    Delta,
    Done,
}

#[derive(Clone, Copy)]
enum TerminalEvent {
    Completed,
    Incomplete,
}

pub(crate) struct ParsedResponseEvent {
    pub(crate) events: Vec<StreamEvent>,
    pub(crate) terminal: bool,
}

fn wire_event_name(name: Option<&str>) -> WireEventName {
    match name {
        Some("response.created") => WireEventName::Created,
        Some("response.output_text.delta" | "response.refusal.delta") => {
            WireEventName::Text(TextEvent::Delta)
        }
        Some("response.output_text.done" | "response.refusal.done") => {
            WireEventName::Text(TextEvent::Done)
        }
        Some("response.reasoning_text.delta") => {
            WireEventName::Thinking(ThinkingEvent::HiddenDelta)
        }
        Some("response.reasoning_summary_text.delta") => {
            WireEventName::Thinking(ThinkingEvent::SummaryDelta)
        }
        Some("response.reasoning_text.done") => WireEventName::Thinking(ThinkingEvent::HiddenDone),
        Some("response.reasoning_summary_text.done") => {
            WireEventName::Thinking(ThinkingEvent::SummaryDone)
        }
        Some("response.reasoning_summary_part.added") => {
            WireEventName::Thinking(ThinkingEvent::SummaryPartAdded)
        }
        Some("response.reasoning_summary_part.done") => {
            WireEventName::Thinking(ThinkingEvent::SummaryPartDone)
        }
        Some("response.output_item.added" | "response.output_item.done") => {
            WireEventName::OutputItem
        }
        Some("response.function_call_arguments.delta") => {
            WireEventName::ToolArguments(ToolArgumentsEvent::Delta)
        }
        Some("response.function_call_arguments.done") => {
            WireEventName::ToolArguments(ToolArgumentsEvent::Done)
        }
        Some("response.completed" | "response.done") => {
            WireEventName::Terminal(TerminalEvent::Completed)
        }
        Some("response.incomplete") => WireEventName::Terminal(TerminalEvent::Incomplete),
        Some("response.failed" | "error") => WireEventName::Error,
        Some(
            "response.queued"
            | "response.in_progress"
            | "response.content_part.added"
            | "response.content_part.done",
        ) => WireEventName::Ignored,
        Some(_) | None => WireEventName::Unknown,
    }
}

pub(super) fn handle_event(
    json: &serde_json::Value,
    state: &mut OpenAiResponsesStreamState,
) -> ParsedResponseEvent {
    let mut parser = EventParser {
        state,
        events: Vec::new(),
    };
    let terminal = parser.handle(json);
    ParsedResponseEvent {
        events: parser.events,
        terminal,
    }
}

struct EventParser<'a> {
    state: &'a mut OpenAiResponsesStreamState,
    events: Vec<StreamEvent>,
}

impl EventParser<'_> {
    fn handle(&mut self, json: &serde_json::Value) -> bool {
        match wire_event_name(json["type"].as_str()) {
            WireEventName::Created => {
                let response = &json["response"];
                self.state.response_id = response["id"].as_str().map(str::to_string);
                self.events.push(StreamEvent::MessageStart {
                    id: response["id"].as_str().unwrap_or_default().to_string(),
                    model: response["model"].as_str().unwrap_or_default().to_string(),
                });
                false
            }
            WireEventName::Text(event) => {
                self.handle_text_event(json, event);
                false
            }
            WireEventName::Thinking(event) => {
                self.handle_thinking_event(json, event);
                false
            }
            WireEventName::OutputItem => {
                self.handle_output_item(json);
                false
            }
            WireEventName::ToolArguments(event) => {
                self.handle_tool_arguments(json, event);
                false
            }
            WireEventName::Terminal(event) => self.handle_terminal_event(json, event),
            WireEventName::Error => {
                self.handle_error_event(json);
                true
            }
            WireEventName::Ignored | WireEventName::Unknown => false,
        }
    }

    fn handle_text_event(&mut self, json: &serde_json::Value, event: TextEvent) {
        match event {
            TextEvent::Delta => {
                if let Some(delta) = non_empty_str(&json["delta"]) {
                    self.send_text_delta(json, delta);
                }
            }
            TextEvent::Done => {
                if let Some(text) = final_text_from_event(json) {
                    self.send_text_done(json, text);
                }
            }
        }
    }

    fn handle_thinking_event(&mut self, json: &serde_json::Value, event: ThinkingEvent) {
        match event {
            ThinkingEvent::HiddenDelta => {
                self.handle_thinking_delta_event(json, ThinkingKind::Hidden);
            }
            ThinkingEvent::SummaryDelta => {
                self.handle_thinking_delta_event(json, ThinkingKind::Summary);
            }
            ThinkingEvent::HiddenDone => {
                if let Some(text) = final_text_from_event(json) {
                    self.send_thinking_done(json, text, ThinkingKind::Hidden);
                }
            }
            ThinkingEvent::SummaryDone => {
                if let Some(text) = final_text_from_event(json) {
                    self.send_summary_text_done(json, text);
                }
            }
            ThinkingEvent::SummaryPartAdded => {
                let keys = event_slot_keys(self.state, ResponsesSlotKind::Thinking, json);
                let key = self.state.ensure_slot(ResponsesSlotKind::Thinking, &keys);
                self.start_slot(&key);
            }
            ThinkingEvent::SummaryPartDone => self.send_summary_part_done(json),
        }
    }

    fn handle_thinking_delta_event(&mut self, json: &serde_json::Value, kind: ThinkingKind) {
        if let Some(delta) = non_empty_str(&json["delta"]) {
            self.send_thinking_delta(json, delta, kind);
        }
    }

    fn handle_tool_arguments(&mut self, json: &serde_json::Value, event: ToolArgumentsEvent) {
        let keys = event_slot_keys(self.state, ResponsesSlotKind::ToolCall, json);
        let key = self.state.ensure_slot(ResponsesSlotKind::ToolCall, &keys);
        if self.state.slots.get(&key).is_some_and(|slot| slot.stopped) {
            return;
        }
        let value = match event {
            ToolArgumentsEvent::Delta => json["delta"].as_str(),
            ToolArgumentsEvent::Done => json["arguments"].as_str(),
        };
        if let Some(value) = value {
            match event {
                ToolArgumentsEvent::Delta => self.state.slot_mut(&key).args.push_str(value),
                ToolArgumentsEvent::Done => self.state.slot_mut(&key).args = value.to_string(),
            }
        }
    }

    fn handle_terminal_event(&mut self, json: &serde_json::Value, event: TerminalEvent) -> bool {
        let response = &json["response"];
        if !response.is_object() {
            return false;
        }
        if let Some(id) = response["id"].as_str() {
            self.state.response_id = Some(id.to_string());
        }
        self.send_usage(response);
        let event = match response["status"].as_str() {
            Some("failed" | "cancelled") => {
                self.handle_error_event(json);
                return true;
            }
            Some("incomplete") => TerminalEvent::Incomplete,
            _ => event,
        };
        if let Some(output) = response["output"].as_array() {
            for (index, item) in output.iter().enumerate() {
                if item["type"].as_str() == Some("reasoning") {
                    if let Some(id) = non_empty_str(&item["id"])
                        && non_empty_str(&item["encrypted_content"]).is_some()
                        && let Some(slot) = self.state.slots.values_mut().find(|slot| {
                            slot.kind == ResponsesSlotKind::Thinking
                                && slot.item_id == id
                                && slot.pending_signature.is_some()
                        })
                    {
                        slot.pending_signature = Some(item.to_string());
                    }
                    self.handle_output_item(&serde_json::json!({
                        "type": "response.output_item.done", "output_index": index, "item": item,
                    }));
                }
            }
        }
        let stop = match event {
            TerminalEvent::Completed if has_tool_call(self.state) => StopReason::ToolUse,
            TerminalEvent::Completed => StopReason::EndTurn,
            TerminalEvent::Incomplete => match response["incomplete_details"]["reason"].as_str() {
                Some("max_output_tokens") => StopReason::MaxTokens,
                Some("content_filter") => StopReason::ContentFilter,
                _ => StopReason::EndTurn,
            },
        };
        self.finish_stream(stop);
        true
    }

    fn handle_error_event(&mut self, json: &serde_json::Value) {
        let message = json["response"]["error"]["message"]
            .as_str()
            .or_else(|| json["error"]["message"].as_str())
            .or_else(|| json["message"].as_str())
            .unwrap_or("OpenAI Responses stream failed")
            .to_string();
        self.events.push(StreamEvent::Error {
            failure: crate::provider_http::stream_failure(message, false),
        });
    }

    fn send_text_delta(&mut self, json: &serde_json::Value, text: &str) {
        let keys = event_slot_keys(self.state, ResponsesSlotKind::Text, json);
        let key = self.state.ensure_slot(ResponsesSlotKind::Text, &keys);
        if self.state.slots.get(&key).is_some_and(|slot| slot.stopped) {
            return;
        }
        self.start_slot(&key);
        let index = {
            let slot = self.state.slot_mut(&key);
            slot.text.push_str(text);
            slot.block_index
        };
        self.events.push(StreamEvent::TextDelta {
            index,
            text: text.to_string(),
        });
    }

    fn send_text_done(&mut self, json: &serde_json::Value, text: &str) {
        let keys = event_slot_keys(self.state, ResponsesSlotKind::Text, json);
        let key = self.state.ensure_slot(ResponsesSlotKind::Text, &keys);
        self.start_slot(&key);
        self.send_final_text_delta(&key, text);
    }

    fn send_thinking_delta(
        &mut self,
        json: &serde_json::Value,
        thinking: &str,
        kind: ThinkingKind,
    ) {
        let keys = event_slot_keys(self.state, ResponsesSlotKind::Thinking, json);
        let key = self.state.ensure_slot(ResponsesSlotKind::Thinking, &keys);
        if self
            .state
            .slots
            .get(&key)
            .is_some_and(|slot| slot.stopped || slot.pending_signature.is_some())
        {
            return;
        }
        self.start_slot(&key);
        let Some(delta) = append_thinking_delta(self.state.slot_mut(&key), thinking, kind) else {
            return;
        };
        let index = self.state.slot_mut(&key).block_index;
        self.events.push(StreamEvent::ThinkingDelta {
            index,
            thinking: delta,
            kind,
        });
    }

    fn send_thinking_done(&mut self, json: &serde_json::Value, thinking: &str, kind: ThinkingKind) {
        let keys = event_slot_keys(self.state, ResponsesSlotKind::Thinking, json);
        let key = self.state.ensure_slot(ResponsesSlotKind::Thinking, &keys);
        self.start_slot(&key);
        self.send_final_thinking_delta(&key, thinking, kind);
    }

    fn send_summary_text_done(&mut self, json: &serde_json::Value, text: &str) {
        let keys = event_slot_keys(self.state, ResponsesSlotKind::Thinking, json);
        let key = self.state.ensure_slot(ResponsesSlotKind::Thinking, &keys);
        self.start_slot(&key);
        self.send_summary_delta(&key, finish_summary_text, text);
    }

    fn send_summary_part_done(&mut self, json: &serde_json::Value) {
        let keys = event_slot_keys(self.state, ResponsesSlotKind::Thinking, json);
        let key = self.state.ensure_slot(ResponsesSlotKind::Thinking, &keys);
        self.start_slot(&key);
        if let Some(text) = non_empty_str(&json["part"]["text"]) {
            self.send_summary_delta(&key, finish_summary_part, text);
        } else {
            mark_summary_part_finished(self.state.slot_mut(&key));
        }
    }

    fn send_summary_delta(
        &mut self,
        key: &str,
        finish: fn(&mut ResponsesOutputSlot, &str) -> Option<String>,
        text: &str,
    ) {
        let Some(delta) = finish(self.state.slot_mut(key), text) else {
            return;
        };
        let index = self.state.slot_mut(key).block_index;
        self.events.push(StreamEvent::ThinkingDelta {
            index,
            thinking: delta,
            kind: ThinkingKind::Summary,
        });
    }

    fn handle_output_item(&mut self, json: &serde_json::Value) {
        let item = &json["item"];
        if json["type"].as_str() == Some("response.output_item.done")
            && item["type"].as_str() != Some("function_call_output")
        {
            record_completed_item(self.state, item);
        }
        match item["type"].as_str() {
            Some("message") => self.handle_message_item(json, item),
            Some("reasoning") => self.handle_reasoning_item(json, item),
            Some("function_call") => self.handle_tool_call_item(json, item),
            _ => {}
        }
    }

    fn handle_message_item(&mut self, json: &serde_json::Value, item: &serde_json::Value) {
        let keys = event_slot_keys(self.state, ResponsesSlotKind::Text, json);
        let key = self.state.ensure_slot(ResponsesSlotKind::Text, &keys);
        merge_item_metadata(self.state.slot_mut(&key), item);
        self.start_slot(&key);
        if json["type"].as_str() == Some("response.output_item.done") {
            let final_text = message_item_text(item);
            self.send_final_text_delta(&key, &final_text);
            self.finish_slot(&key);
        }
    }

    fn handle_reasoning_item(&mut self, json: &serde_json::Value, item: &serde_json::Value) {
        let keys = event_slot_keys(self.state, ResponsesSlotKind::Thinking, json);
        let key = self.state.ensure_slot(ResponsesSlotKind::Thinking, &keys);
        if json["type"].as_str() == Some("response.output_item.done")
            && self
                .state
                .slots
                .get(&key)
                .is_some_and(|slot| slot.stopped || slot.pending_signature.is_some())
        {
            return;
        }
        merge_item_metadata(self.state.slot_mut(&key), item);
        self.start_slot(&key);
        if json["type"].as_str() == Some("response.output_item.done") {
            let (final_text, kind) = reasoning_item_text(item);
            self.send_final_thinking_delta(&key, &final_text, kind);
            self.state.slot_mut(&key).pending_signature = Some(item.to_string());
            // Some endpoints supply the encrypted item only in the terminal response.
            if non_empty_str(&item["encrypted_content"]).is_some() {
                self.finish_slot(&key);
            }
        }
    }

    fn handle_tool_call_item(&mut self, json: &serde_json::Value, item: &serde_json::Value) {
        let keys = event_slot_keys(self.state, ResponsesSlotKind::ToolCall, json);
        let key = self.state.ensure_slot(ResponsesSlotKind::ToolCall, &keys);
        merge_tool_call_item(self.state.slot_mut(&key), item);
        if json["type"].as_str() == Some("response.output_item.done") {
            self.finish_slot(&key);
        } else if !self.state.slot_mut(&key).name.is_empty() {
            self.start_slot(&key);
        }
    }

    fn start_slot(&mut self, key: &str) {
        let Some(slot) = self.state.slots.get_mut(key) else {
            return;
        };
        if slot.started {
            return;
        }
        let provider_data = responses_provider_metadata(&slot.item_id, slot.phase);
        let (block_type, id, name) = match slot.kind {
            ResponsesSlotKind::Text => ("text", None, None),
            ResponsesSlotKind::Thinking => ("thinking", None, None),
            ResponsesSlotKind::ToolCall => {
                ("tool_use", Some(slot.id.clone()), Some(slot.name.clone()))
            }
        };
        slot.started = true;
        self.events.push(StreamEvent::ContentBlockStart {
            index: slot.block_index,
            block_type: block_type.into(),
            id,
            name,
            provider_data,
        });
    }

    fn finish_slot(&mut self, key: &str) {
        if self
            .state
            .slots
            .get(key)
            .is_some_and(|slot| slot.kind == ResponsesSlotKind::ToolCall && slot.name.is_empty())
        {
            return;
        }
        self.start_slot(key);
        let Some(slot) = self.state.slots.get_mut(key) else {
            return;
        };
        if slot.stopped {
            return;
        }
        if slot.kind == ResponsesSlotKind::ToolCall && !slot.args.is_empty() {
            self.events.push(StreamEvent::InputJsonDelta {
                index: slot.block_index,
                partial_json: slot.args.clone(),
            });
        }
        if let Some(signature) = slot.pending_signature.take() {
            self.events.push(StreamEvent::ThinkingSignatureDelta {
                index: slot.block_index,
                signature,
            });
        }
        slot.stopped = true;
        self.events.push(StreamEvent::ContentBlockStop {
            index: slot.block_index,
        });
    }

    fn send_final_text_delta(&mut self, key: &str, final_text: &str) {
        if let Some(delta) = final_text_delta(self.state.slot_mut(key), final_text) {
            let index = self.state.slot_mut(key).block_index;
            self.events
                .push(StreamEvent::TextDelta { index, text: delta });
        }
    }

    fn send_final_thinking_delta(&mut self, key: &str, final_text: &str, kind: ThinkingKind) {
        if let Some(delta) = final_thinking_delta(self.state.slot_mut(key), final_text, kind) {
            let index = self.state.slot_mut(key).block_index;
            self.events.push(StreamEvent::ThinkingDelta {
                index,
                thinking: delta,
                kind,
            });
        }
    }

    fn send_usage(&mut self, response: &serde_json::Value) {
        let usage = &response["usage"];
        if !usage.is_object() {
            return;
        }
        let prompt_tokens = usage["input_tokens"].as_u64().unwrap_or(0);
        let cache_read_tokens = response_cache_read_tokens(usage);
        let cache_write_tokens = response_cache_write_tokens(usage);
        let output_with_reasoning = usage["output_tokens"].as_u64().unwrap_or(0);
        let total_tokens = usage["total_tokens"]
            .as_u64()
            .unwrap_or(prompt_tokens + output_with_reasoning);
        let reasoning_tokens = usage["output_tokens_details"]["reasoning_tokens"]
            .as_u64()
            .unwrap_or(0);
        let output_tokens = output_with_reasoning.saturating_sub(reasoning_tokens);
        let provider_usage = responses_provider_usage(usage, cache_read_tokens, cache_write_tokens);
        self.events.push(StreamEvent::MessageDelta {
            stop_reason: None,
            usage: Some(Usage {
                input_tokens: prompt_tokens,
                output_tokens,
                reasoning_tokens,
                cache_read_tokens,
                cache_write_tokens,
                total_tokens,
                provider_usage,
            }),
        });
    }

    fn finish_stream(&mut self, stop_reason: StopReason) {
        for key in self.state.ordered_slot_keys() {
            self.finish_slot(&key);
        }
        self.events.push(StreamEvent::MessageDelta {
            stop_reason: Some(stop_reason),
            usage: None,
        });
        self.events.push(StreamEvent::MessageStop);
    }
}

fn has_tool_call(state: &OpenAiResponsesStreamState) -> bool {
    state
        .slots
        .values()
        .any(|slot| slot.kind == ResponsesSlotKind::ToolCall && !slot.name.is_empty())
}

fn record_completed_item(state: &mut OpenAiResponsesStreamState, item: &serde_json::Value) {
    let Some(item_id) = non_empty_str(&item["id"]) else {
        state.completed_items.push(item.clone());
        return;
    };
    if let Some(existing) = state
        .completed_items
        .iter_mut()
        .find(|existing| existing["id"].as_str() == Some(item_id))
    {
        *existing = item.clone();
    } else {
        state.completed_items.push(item.clone());
    }
}

fn merge_item_metadata(slot: &mut ResponsesOutputSlot, item: &serde_json::Value) {
    if let Some(item_id) = non_empty_str(&item["id"]) {
        slot.item_id = item_id.to_string();
    }
    slot.phase = match item["phase"].as_str() {
        Some("commentary") => Some(OpenAiResponsesPhase::Commentary),
        Some("final_answer") => Some(OpenAiResponsesPhase::FinalAnswer),
        _ => slot.phase,
    };
}

fn merge_tool_call_item(call: &mut ResponsesOutputSlot, item: &serde_json::Value) {
    merge_item_metadata(call, item);
    if let Some(id) = non_empty_str(&item["call_id"]).or_else(|| non_empty_str(&item["id"])) {
        call.id = id.to_string();
    }
    if let Some(name) = non_empty_str(&item["name"]) {
        call.name = ProviderToolNameMapper::to_original_name(name);
    }
    if let Some(args) = item["arguments"].as_str().filter(|args| !args.is_empty()) {
        call.args = args.to_string();
    }
}

fn final_text_from_event(json: &serde_json::Value) -> Option<&str> {
    non_empty_str(&json["text"]).or_else(|| non_empty_str(&json["refusal"]))
}

fn message_item_text(item: &serde_json::Value) -> String {
    item["content"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|content| {
            content["text"]
                .as_str()
                .or_else(|| content["refusal"].as_str())
        })
        .collect()
}

fn reasoning_item_text(item: &serde_json::Value) -> (String, ThinkingKind) {
    let summary = text_array_field(item, "summary");
    if summary.is_empty() {
        (text_array_field(item, "content"), ThinkingKind::Hidden)
    } else {
        (summary, ThinkingKind::Summary)
    }
}

fn text_array_field(item: &serde_json::Value, field: &str) -> String {
    item[field]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|entry| entry["text"].as_str())
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn responses_provider_metadata(
    item_id: &str,
    phase: Option<OpenAiResponsesPhase>,
) -> serde_json::Value {
    if item_id.is_empty() {
        return serde_json::Value::Null;
    }
    serde_json::to_value(ProviderMetadata::openai_responses(item_id, phase))
        .expect("provider metadata serialization should be infallible")
}

pub(super) fn responses_provider_usage(
    usage: &serde_json::Value,
    cache_read_tokens: u64,
    cache_write_tokens: u64,
) -> serde_json::Value {
    let mut provider_usage = serde_json::Map::new();
    if let Some(prompt_tokens) = positive_usage_token(usage.get("input_tokens")) {
        provider_usage.insert("cache_prompt_tokens".to_string(), prompt_tokens.into());
    }
    if cache_read_tokens > 0 {
        provider_usage.insert("cache_read_tokens".to_string(), cache_read_tokens.into());
    }
    if cache_write_tokens > 0 {
        provider_usage.insert("cache_write_tokens".to_string(), cache_write_tokens.into());
    }
    provider_usage.insert("openai".to_string(), usage.clone());
    serde_json::Value::Object(provider_usage)
}

pub(super) fn response_cache_read_tokens(usage: &serde_json::Value) -> u64 {
    positive_usage_token(
        usage
            .get("input_tokens_details")
            .and_then(|details| details.get("cached_tokens")),
    )
    .unwrap_or(0)
}

pub(super) fn response_cache_write_tokens(usage: &serde_json::Value) -> u64 {
    positive_usage_token(
        usage
            .get("input_tokens_details")
            .and_then(|details| details.get("cache_write_tokens")),
    )
    .unwrap_or(0)
}

fn positive_usage_token(value: Option<&serde_json::Value>) -> Option<u64> {
    value
        .and_then(serde_json::Value::as_u64)
        .filter(|tokens| *tokens > 0)
}

fn non_empty_str(value: &serde_json::Value) -> Option<&str> {
    value.as_str().filter(|text| !text.is_empty())
}
