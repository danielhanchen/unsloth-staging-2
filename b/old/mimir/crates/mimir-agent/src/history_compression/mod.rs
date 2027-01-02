// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod evidence;
mod processor;

use crate::context_analyzer::ContextWindow;
pub(crate) use processor::{
    ActiveCheckpointContext, ActiveCut, CHECKPOINT_ISSUE_UPDATES_KEY, HistoryProcessor,
};

pub(crate) const CHECKPOINT_ISSUE_UPDATES: usize = 8;
pub(crate) const CHECKPOINT_ISSUE_UPDATE_CHARS: usize = 16_000;

pub(crate) fn bounded_issue_updates(authored: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let authored = authored
        .into_iter()
        .filter(|text| !text.trim().is_empty() && seen.insert(text.clone()))
        .collect::<Vec<_>>();
    let mut selected = authored
        .first()
        .into_iter()
        .cloned()
        .chain(
            authored
                .iter()
                .skip(1)
                .rev()
                .take(CHECKPOINT_ISSUE_UPDATES - 1)
                .rev()
                .cloned(),
        )
        .collect::<Vec<_>>();
    if selected.len() <= 1 {
        return selected
            .into_iter()
            .map(|text| mimir_types::text::take_chars(&text, CHECKPOINT_ISSUE_UPDATE_CHARS))
            .filter(|text| !text.is_empty())
            .collect();
    }

    let first =
        mimir_types::text::take_chars(&selected.remove(0), CHECKPOINT_ISSUE_UPDATE_CHARS / 2);
    let mut remaining = CHECKPOINT_ISSUE_UPDATE_CHARS.saturating_sub(first.chars().count());
    let mut recent = selected
        .into_iter()
        .rev()
        .filter_map(|text| {
            if remaining == 0 {
                return None;
            }
            let text = mimir_types::text::take_chars(&text, remaining);
            remaining = remaining.saturating_sub(text.chars().count());
            (!text.is_empty()).then_some(text)
        })
        .collect::<Vec<_>>();
    recent.reverse();
    std::iter::once(first)
        .filter(|text| !text.is_empty())
        .chain(recent)
        .collect()
}

/// The room is 3/16 of the window up to this cap, and at least a tenth of the usable window.
const CHECKPOINT_OUTPUT_ROOM_CAP: u64 = 16_384;

/// A shorter reply is not worth its request; a longer one goes on after the checkpoint. A large window starts its checkpoint long before.
pub(crate) fn smallest_reply_tokens(window: impl Into<ContextWindow>) -> u64 {
    let window = window.into();
    if window.is_small() {
        (window.tokens / 16).min(512)
    } else if window.measured {
        1_024
    } else {
        1
    }
}

pub(crate) fn checkpoint_input_pressure(
    input_tokens: u64,
    window: impl Into<ContextWindow>,
) -> bool {
    // Reserve admission's safety budget first, or small windows fail admission before checkpoint pressure.
    let window = window.into();
    let usable = window
        .tokens
        .saturating_sub(crate::context_analyzer::context_safety_tokens(window));
    window.tokens > 0 && input_tokens >= usable.saturating_sub(checkpoint_output_room(window))
}

/// Below half of the output room a checkpoint is worth any saving; a large window waits until nothing fits.
pub(crate) fn keeps_half_output_room(input_tokens: u64, window: impl Into<ContextWindow>) -> bool {
    let window = window.into();
    if !window.is_small() {
        return true;
    }
    input_tokens
        .saturating_add(crate::context_analyzer::context_safety_tokens(window))
        .saturating_add(checkpoint_output_room(window) / 2)
        < window.tokens
}

fn checkpoint_output_room(window: ContextWindow) -> u64 {
    // A small or measured window keeps history whole while the smallest useful reply fits; a longer one goes on after the checkpoint.
    if window.is_small() || window.measured {
        return smallest_reply_tokens(window);
    }
    let usable = window
        .tokens
        .saturating_sub(crate::context_analyzer::context_safety_tokens(window));
    // At 32k a tenth (2.9k) cut turns off and a quarter left too little room. DeepSeek completions there: 1.5k at p95, 2.8k at p99.
    let share = window.tokens / 16 * 3;
    share.min(CHECKPOINT_OUTPUT_ROOM_CAP).max(usable / 10)
}

#[derive(Debug, Clone)]
pub enum HistoryCompressionOutcome {
    Applied {
        projection: std::sync::Arc<mimir_memory::SessionProjectionSnapshot>,
        used_prompt_tokens: u64,
    },
    NoCompletedHistory,
    SessionChanged,
    TimeUnavailable,
}

use mimir_types::Result;

use tokio_util::sync::CancellationToken;

use crate::Agent;

impl Agent {
    pub(crate) async fn compress_history_now(
        &self,
        cancel: &CancellationToken,
    ) -> Result<HistoryCompressionOutcome> {
        self.runtime
            .history_compression
            .process_manual(self, cancel)
            .await
    }

    /// Call it while the agent is idle.
    pub async fn start_fresh_context(
        &self,
        accepted_plan: &str,
    ) -> Result<HistoryCompressionOutcome> {
        self.runtime
            .history_compression
            .process_plan_handoff(self, accepted_plan)
            .await
    }
}
