// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_agent::{context_analyzer::PromptTokenUsage, events::ContextSnapshot};
use mimir_types::Usage;

#[derive(Debug, Clone, Default)]
pub struct StatsState {
    pub cumulative_input_tokens: u64,
    pub cumulative_output_tokens: u64,
    pub cumulative_reasoning_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_write_tokens: u64,
    pub cache_prompt_tokens: u64,
    pub last_cache_read_tokens: u64,
    pub last_cache_write_tokens: u64,
    pub last_cache_prompt_tokens: u64,
    pub context_usage: PromptTokenUsage,
    pub context_message_count: usize,
    pub context_window: u64,
    pub tool_result_chars: usize,
    pub turn_count: u32,
    pub tool_count: u32,
}

#[derive(Debug, Clone, Copy, Default)]
#[expect(
    clippy::struct_field_names,
    reason = "field names retain explicit units and domain identity in serialized data or contract assertions"
)]
pub struct CumulativeUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_write_tokens: u64,
    pub cache_prompt_tokens: u64,
}

impl StatsState {
    pub const fn record_tool(&mut self) {
        self.tool_count = self.tool_count.saturating_add(1);
    }

    pub const fn record_assistant_turn(&mut self) {
        self.turn_count = self.turn_count.saturating_add(1);
    }

    pub const fn update_cumulative_usage(&mut self, usage: CumulativeUsage) {
        self.cumulative_input_tokens = usage.input_tokens;
        self.cumulative_output_tokens = usage.output_tokens;
        self.cumulative_reasoning_tokens = usage.reasoning_tokens;
        self.cache_read_tokens = usage.cache_read_tokens;
        self.cache_write_tokens = usage.cache_write_tokens;
        self.cache_prompt_tokens = usage.cache_prompt_tokens;
    }

    pub fn update_cumulative_usage_from_usage(&mut self, usage: &Usage) {
        self.update_cumulative_usage(CumulativeUsage {
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
            reasoning_tokens: usage.reasoning_tokens,
            cache_read_tokens: usage.cache_read_tokens,
            cache_write_tokens: usage.cache_write_tokens,
            cache_prompt_tokens: usage.input_tokens,
        });
    }

    pub fn record_turn_usage(&mut self, usage: &Usage) {
        // Cancelled streams may have no provider usage; keep the last measured rate.
        if usage.input_tokens == 0 {
            return;
        }
        self.last_cache_read_tokens = usage.cache_read_tokens;
        self.last_cache_write_tokens = usage.cache_write_tokens;
        self.last_cache_prompt_tokens = usage.input_tokens;
    }

    pub fn update_context_snapshot(&mut self, snapshot: &ContextSnapshot) {
        self.context_usage = snapshot.usage;
        self.context_message_count = snapshot.message_count;
        self.context_window = snapshot.context_window;
        self.tool_result_chars = snapshot.tool_result_chars;
    }

    pub const fn reset_context_estimate(&mut self) {
        self.context_usage = PromptTokenUsage {
            used_prompt_tokens: 0,
            confirmed_prompt_tokens: 0,
            estimated_tail_tokens: 0,
            provider_confirmed: false,
        };
        self.context_message_count = 0;
        self.tool_result_chars = 0;
    }

    pub fn replace_transcript_counts(&mut self, assistant_turn_count: usize, tool_count: usize) {
        self.turn_count = bounded_count(assistant_turn_count);
        self.tool_count = bounded_count(tool_count);
    }
}

fn bounded_count(count: usize) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX)
}
