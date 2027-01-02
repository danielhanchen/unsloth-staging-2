// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::{OpenAiResponsesPhase, ThinkingKind};
use std::collections::HashMap;

#[derive(Default)]
pub(crate) struct OpenAiResponsesStreamState {
    next_index: usize,
    pub(super) slots: HashMap<String, ResponsesOutputSlot>,
    aliases: HashMap<String, String>,
    order: Vec<String>,
    active_text_key: Option<String>,
    active_thinking_key: Option<String>,
    active_tool_key: Option<String>,
    pub(crate) response_id: Option<String>,
    pub(crate) completed_items: Vec<serde_json::Value>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ResponsesSlotKind {
    Text,
    Thinking,
    ToolCall,
}

pub(super) struct ResponsesOutputSlot {
    pub(super) block_index: usize,
    pub(super) kind: ResponsesSlotKind,
    pub(super) started: bool,
    pub(super) stopped: bool,
    pub(super) id: String,
    pub(super) name: String,
    pub(super) item_id: String,

    pub(super) phase: Option<OpenAiResponsesPhase>,
    pub(super) text: String,
    pub(super) thinking_kind: Option<ThinkingKind>,
    pub(super) thinking_part_text: String,
    pub(super) pending_thinking_separator: bool,
    pub(super) pending_signature: Option<String>,
    pub(super) args: String,
}

impl OpenAiResponsesStreamState {
    pub(super) fn next_block_index(&mut self) -> usize {
        let index = self.next_index;
        self.next_index += 1;
        index
    }

    pub(super) fn slot_key(&self, keys: &[String]) -> Option<String> {
        keys.iter().find_map(|key| {
            self.aliases
                .get(key)
                .cloned()
                .or_else(|| self.slots.contains_key(key).then(|| key.clone()))
        })
    }

    pub(super) fn ensure_slot(&mut self, kind: ResponsesSlotKind, keys: &[String]) -> String {
        if let Some(key) = self.slot_key(keys) {
            self.add_aliases(&key, keys);
            self.set_active_key(kind, &key);
            return key;
        }

        let key = keys
            .first()
            .cloned()
            .unwrap_or_else(|| fallback_slot_key(kind));
        let block_index = self.next_block_index();
        self.slots.insert(
            key.clone(),
            ResponsesOutputSlot {
                block_index,
                kind,
                started: false,
                stopped: false,
                id: String::new(),
                name: String::new(),
                item_id: String::new(),

                phase: None,
                text: String::new(),
                thinking_kind: None,
                thinking_part_text: String::new(),
                pending_thinking_separator: false,
                pending_signature: None,
                args: String::new(),
            },
        );
        self.order.push(key.clone());
        self.add_aliases(&key, keys);
        self.set_active_key(kind, &key);
        key
    }

    pub(super) fn add_aliases(&mut self, key: &str, aliases: &[String]) {
        for alias in aliases {
            self.aliases.insert(alias.clone(), key.to_string());
        }
    }

    pub(super) fn active_key(&self, kind: ResponsesSlotKind) -> Option<String> {
        match kind {
            ResponsesSlotKind::Text => self.active_text_key.clone(),
            ResponsesSlotKind::Thinking => self.active_thinking_key.clone(),
            ResponsesSlotKind::ToolCall => self.active_tool_key.clone(),
        }
    }

    pub(super) fn set_active_key(&mut self, kind: ResponsesSlotKind, key: &str) {
        let active_key = Some(key.to_string());
        match kind {
            ResponsesSlotKind::Text => self.active_text_key = active_key,
            ResponsesSlotKind::Thinking => self.active_thinking_key = active_key,
            ResponsesSlotKind::ToolCall => self.active_tool_key = active_key,
        }
    }

    pub(super) fn ordered_slot_keys(&self) -> Vec<String> {
        let mut keys = self.order.clone();
        keys.sort_by_key(|key| {
            self.slots
                .get(key)
                .map_or(usize::MAX, |slot| slot.block_index)
        });
        keys
    }

    pub(super) fn slot_mut(&mut self, key: &str) -> &mut ResponsesOutputSlot {
        self.slots
            .get_mut(key)
            .expect("response output slot should exist after insertion")
    }
}

pub(super) fn event_slot_keys(
    state: &OpenAiResponsesStreamState,
    kind: ResponsesSlotKind,
    json: &serde_json::Value,
) -> Vec<String> {
    let mut keys = explicit_event_slot_keys(json);
    if keys.is_empty() {
        keys.push(
            state
                .active_key(kind)
                .unwrap_or_else(|| fallback_slot_key(kind)),
        );
    }
    keys
}

pub(super) fn explicit_event_slot_keys(json: &serde_json::Value) -> Vec<String> {
    let mut keys = Vec::new();
    if let Some(output_index) = json["output_index"].as_u64() {
        keys.push(format!("output:{output_index}"));
    }
    if let Some(item_id) = non_empty_str(&json["item_id"]) {
        keys.push(format!("item:{item_id}"));
    }
    if let Some(id) = non_empty_str(&json["id"]) {
        keys.push(format!("item:{id}"));
    }
    if let Some(id) = non_empty_str(&json["item"]["id"]) {
        keys.push(format!("item:{id}"));
    }
    keys
}

pub(super) fn fallback_slot_key(kind: ResponsesSlotKind) -> String {
    match kind {
        ResponsesSlotKind::Text => "fallback:text".to_string(),
        ResponsesSlotKind::Thinking => "fallback:thinking".to_string(),
        ResponsesSlotKind::ToolCall => "fallback:tool".to_string(),
    }
}

pub(super) fn final_text_delta(slot: &mut ResponsesOutputSlot, final_text: &str) -> Option<String> {
    if slot.stopped || final_text.is_empty() || slot.text == final_text {
        return None;
    }
    let delta = final_text
        .strip_prefix(&slot.text)
        .unwrap_or(final_text)
        .to_string();
    slot.text = final_text.to_string();
    (!delta.is_empty()).then_some(delta)
}

pub(super) fn append_thinking_delta(
    slot: &mut ResponsesOutputSlot,
    thinking: &str,
    kind: ThinkingKind,
) -> Option<String> {
    if slot.stopped || slot.pending_signature.is_some() || thinking.is_empty() {
        return None;
    }
    match slot.thinking_kind {
        Some(ThinkingKind::Summary) if kind == ThinkingKind::Hidden => None,
        Some(ThinkingKind::Hidden) if kind == ThinkingKind::Summary => {
            slot.text = thinking.to_string();
            slot.thinking_kind = Some(kind);
            slot.thinking_part_text.clear();
            slot.thinking_part_text.push_str(thinking);
            slot.pending_thinking_separator = false;
            Some(thinking.to_string())
        }
        _ => {
            let delta = thinking_delta_with_pending_separator(slot, thinking, kind);
            slot.text.push_str(&delta);
            slot.thinking_kind.get_or_insert(kind);
            Some(delta)
        }
    }
}

pub(super) fn thinking_delta_with_pending_separator(
    slot: &mut ResponsesOutputSlot,
    thinking: &str,
    kind: ThinkingKind,
) -> String {
    if kind != ThinkingKind::Summary {
        return thinking.to_string();
    }

    let mut delta = String::new();
    if slot.pending_thinking_separator && !slot.text.is_empty() {
        delta.push_str("\n\n");
    }
    delta.push_str(thinking);
    slot.pending_thinking_separator = false;
    slot.thinking_part_text.push_str(thinking);
    delta
}

pub(super) fn finish_summary_text(slot: &mut ResponsesOutputSlot, text: &str) -> Option<String> {
    if slot.stopped || slot.pending_signature.is_some() {
        return None;
    }
    let delta = summary_part_text_delta(slot, text);
    slot.thinking_kind = Some(ThinkingKind::Summary);
    slot.thinking_part_text.clear();
    slot.thinking_part_text.push_str(text);
    slot.pending_thinking_separator = false;
    if !delta.is_empty() {
        slot.text.push_str(&delta);
    }
    (!delta.is_empty()).then_some(delta)
}

pub(super) fn finish_summary_part(
    slot: &mut ResponsesOutputSlot,
    part_text: &str,
) -> Option<String> {
    if slot.stopped || slot.pending_signature.is_some() {
        return None;
    }
    let delta = summary_part_text_delta(slot, part_text);
    slot.thinking_kind = Some(ThinkingKind::Summary);
    slot.thinking_part_text.clear();
    slot.pending_thinking_separator = false;
    if !delta.is_empty() {
        slot.text.push_str(&delta);
    }
    mark_summary_part_finished(slot);
    (!delta.is_empty()).then_some(delta)
}

pub(super) fn summary_part_text_delta(slot: &ResponsesOutputSlot, part_text: &str) -> String {
    let suffix = part_text
        .strip_prefix(&slot.thinking_part_text)
        .unwrap_or(part_text);
    let mut delta = String::new();
    if slot.pending_thinking_separator && !slot.text.is_empty() {
        delta.push_str("\n\n");
    }
    delta.push_str(suffix);
    delta
}

pub(super) fn mark_summary_part_finished(slot: &mut ResponsesOutputSlot) {
    if slot.kind == ResponsesSlotKind::Thinking
        && slot.thinking_kind == Some(ThinkingKind::Summary)
        && !slot.text.is_empty()
    {
        slot.pending_thinking_separator = true;
    }
    slot.thinking_part_text.clear();
}

pub(super) fn final_thinking_delta(
    slot: &mut ResponsesOutputSlot,
    final_text: &str,
    kind: ThinkingKind,
) -> Option<String> {
    if slot.stopped || slot.pending_signature.is_some() || final_text.is_empty() {
        return None;
    }
    match slot.thinking_kind {
        Some(ThinkingKind::Summary) if kind == ThinkingKind::Hidden => None,
        Some(ThinkingKind::Hidden) if kind == ThinkingKind::Summary => {
            slot.thinking_kind = Some(kind);
            slot.thinking_part_text.clear();
            slot.pending_thinking_separator = false;
            if slot.text == final_text {
                return None;
            }
            slot.text = final_text.to_string();
            Some(final_text.to_string())
        }
        _ => {
            if slot.text == final_text {
                slot.thinking_kind.get_or_insert(kind);
                slot.thinking_part_text.clear();
                slot.pending_thinking_separator = false;
                return None;
            }
            let delta = final_text
                .strip_prefix(&slot.text)
                .unwrap_or(final_text)
                .to_string();
            slot.text = final_text.to_string();
            slot.thinking_kind.get_or_insert(kind);
            slot.thinking_part_text.clear();
            slot.pending_thinking_separator = false;
            (!delta.is_empty()).then_some(delta)
        }
    }
}

fn non_empty_str(value: &serde_json::Value) -> Option<&str> {
    value.as_str().filter(|text| !text.is_empty())
}
