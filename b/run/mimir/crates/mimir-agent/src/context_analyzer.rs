// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::{ContentBlock, Message, MessageContent, RequestTokenAnchor, ToolResultContent};

// Fallback when provider usage is missing; a lower value would trigger compaction early.
const APPROX_CHARS_PER_TOKEN: u64 = 4;

// Deliberately high: provider image tokenization varies substantially.
const CONSERVATIVE_IMAGE_TOKENS: u64 = 8_192;

const CONTEXT_SAFETY_TOKENS: u64 = 4_096;

/// `measured`: the running server reported it. Such a window fills to the end: a refused request is compacted and sent again.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ContextWindow {
    pub(crate) tokens: u64,
    pub(crate) measured: bool,
}

impl ContextWindow {
    pub(crate) fn of(model: &mimir_provider::catalog::ModelDescriptor) -> Self {
        Self {
            tokens: model.context_window.unwrap_or_default(),
            measured: model.context_window_measured,
        }
    }

    pub(crate) const fn is_small(self) -> bool {
        is_small_window(self.tokens)
    }

    /// Whether every digit and the provider's density count: in windows with no room for a wrong estimate.
    pub(crate) const fn counts_closely(self) -> bool {
        self.is_small() || (self.measured && self.tokens > 0)
    }
}

impl From<u64> for ContextWindow {
    fn from(tokens: u64) -> Self {
        Self {
            tokens,
            measured: false,
        }
    }
}

/// Reserve shared by request admission and proactive checkpoints. Small and server-reported windows fill to the end, see `UNSEEN_SHARE`.
pub(crate) fn context_safety_tokens(window: impl Into<ContextWindow>) -> u64 {
    let window = window.into();
    if window.tokens == 0 || window.is_small() || window.measured {
        0
    } else {
        CONTEXT_SAFETY_TOKENS
    }
}

/// In a small window, text the server has not counted is taken for a tenth more than its estimate.
const UNSEEN_SHARE: u64 = 10;

/// Windows below this have no room for a wrong estimate, so they count more closely.
pub(crate) const SMALL_WINDOW: u64 = 65_536;

pub(crate) const fn is_small_window(context_window: u64) -> bool {
    context_window > 0 && context_window < SMALL_WINDOW
}

/// Identity of the local estimator used by persisted request-token anchors.
#[must_use]
pub fn local_token_accounting(context_window: impl Into<ContextWindow>) -> &'static str {
    if context_window.into().counts_closely() {
        "mimir_chars4_digits1_images8192_v2"
    } else {
        "mimir_chars4_images8192_v1"
    }
}

#[derive(Debug, Clone, Default)]
pub struct ContextAnalysis {
    pub system_prompt_tokens: u64,
    pub tool_definitions_tokens: u64,
    pub conversation_history_tokens: u64,
    pub tool_results_tokens: u64,
    pub attachments_tokens: u64,
    pub total_tokens: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct PromptTokenUsage {
    pub used_prompt_tokens: u64,
    pub confirmed_prompt_tokens: u64,
    pub estimated_tail_tokens: i64,
    pub provider_confirmed: bool,
}

#[must_use]
pub fn reconcile_prompt_tokens(
    messages: &[Message],
    local_prompt_tokens: u64,
    provider_id: &str,
    model_id: &str,
    context_window: impl Into<ContextWindow>,
) -> PromptTokenUsage {
    let context_window = context_window.into();
    reconcile_prompt_tokens_from_anchor(
        messages,
        local_prompt_tokens,
        context_window,
        |anchor| anchor.local_prompt_tokens,
        |anchor| {
            anchor.provider_id.as_deref() == Some(provider_id)
                && anchor.model_id.as_deref() == Some(model_id)
                && anchor.local_accounting.as_deref()
                    == Some(local_token_accounting(context_window))
        },
    )
}

#[must_use]
pub fn reconcile_projected_prompt_tokens(
    messages: &[Message],
    context_window: impl Into<ContextWindow>,
) -> PromptTokenUsage {
    let context_window = context_window.into();
    let local_messages_tokens = analyze_context(None, None, messages, context_window).total_tokens;
    reconcile_prompt_tokens_from_anchor(
        messages,
        local_messages_tokens,
        context_window,
        |anchor| anchor.local_messages_tokens,
        |anchor| {
            anchor.provider_id.is_some()
                && anchor.model_id.is_some()
                && anchor.local_accounting.as_deref()
                    == Some(local_token_accounting(context_window))
        },
    )
}

fn reconcile_prompt_tokens_from_anchor(
    messages: &[Message],
    local_tokens: u64,
    context_window: ContextWindow,
    anchor_tokens: impl FnOnce(&RequestTokenAnchor) -> u64,
    accepts_anchor: impl FnOnce(&RequestTokenAnchor) -> bool,
) -> PromptTokenUsage {
    let anchor = messages.iter().rev().find_map(|message| match message {
        Message::Assistant(assistant) => assistant.request_token_anchor.as_ref(),
        Message::User(_) | Message::System(_) | Message::ToolResult(_) => None,
    });
    let unseen = |tokens: u64| {
        if context_window.is_small() {
            tokens / UNSEEN_SHARE
        } else {
            0
        }
    };
    let Some(anchor) = anchor.filter(|anchor| accepts_anchor(anchor)) else {
        return PromptTokenUsage {
            used_prompt_tokens: local_tokens + unseen(local_tokens),
            confirmed_prompt_tokens: 0,
            estimated_tail_tokens: i64::try_from(local_tokens).unwrap_or(i64::MAX),
            provider_confirmed: false,
        };
    };
    // Text denser than the estimate stays dense: scale the change by the provider's count.
    let counted = i128::from(anchor.confirmed_prompt_tokens);
    let estimated = i128::from(anchor.local_prompt_tokens);
    let mut delta = i128::from(local_tokens) - i128::from(anchor_tokens(anchor));
    let mut floor = 0;
    if context_window.counts_closely() && estimated > 0 && counted > estimated {
        delta = delta.saturating_mul(counted) / estimated;
        floor = i128::from(local_tokens);
    }
    let unseen = i128::from(unseen(u64::try_from(delta).unwrap_or(0)));
    let used = (counted + delta + unseen).clamp(floor, i128::from(u64::MAX));
    PromptTokenUsage {
        used_prompt_tokens: u64::try_from(used).unwrap_or(u64::MAX),
        confirmed_prompt_tokens: anchor.confirmed_prompt_tokens,
        estimated_tail_tokens: i64::try_from(delta).unwrap_or(if delta < 0 {
            i64::MIN
        } else {
            i64::MAX
        }),
        provider_confirmed: true,
    }
}

// ─── Analysis ────────────────────────────────────────────────────────────────

/// Many tokenizers give every digit its own token, so numbers and logs have about two characters a token, not four.
pub(crate) fn estimate_tokens(text: &str, context_window: impl Into<ContextWindow>) -> u64 {
    let digits = if context_window.into().counts_closely() {
        text.bytes().filter(u8::is_ascii_digit).count()
    } else {
        0
    };
    let count = |bytes: usize| u64::try_from(bytes).unwrap_or(u64::MAX);
    count(text.len() - digits)
        .div_ceil(APPROX_CHARS_PER_TOKEN)
        .saturating_add(count(digits))
}

#[must_use]
pub fn analyze_context(
    system_prompt: Option<&str>,
    tool_defs_json: Option<&str>,
    messages: &[Message],
    context_window: impl Into<ContextWindow>,
) -> ContextAnalysis {
    let context_window = context_window.into();
    let estimate = |text: &str| estimate_tokens(text, context_window);
    let system_prompt_tokens = system_prompt.map_or(0, estimate);
    let tool_definitions_tokens = tool_defs_json.map_or(0, estimate);

    let mut conversation_tokens: u64 = 0;
    let mut tool_result_tokens: u64 = 0;
    let mut attachment_tokens: u64 = 0;

    for msg in messages {
        if let Message::ToolResult(tool_result) = msg {
            let (tokens, attachments) =
                estimate_tool_result_tokens(&tool_result.content, context_window);
            tool_result_tokens = tool_result_tokens.saturating_add(tokens);
            attachment_tokens = attachment_tokens.saturating_add(attachments);
            continue;
        }

        let (message_tokens, attachments) = match msg.content() {
            Some(MessageContent::Text(text)) => (estimate(text), 0),
            Some(MessageContent::Blocks(blocks)) => estimate_content_blocks(blocks, context_window),
            None => (0, 0),
        };
        conversation_tokens = conversation_tokens.saturating_add(message_tokens);
        attachment_tokens = attachment_tokens.saturating_add(attachments);
    }

    let total = system_prompt_tokens
        .saturating_add(tool_definitions_tokens)
        .saturating_add(conversation_tokens)
        .saturating_add(tool_result_tokens)
        .saturating_add(attachment_tokens);

    ContextAnalysis {
        system_prompt_tokens,
        tool_definitions_tokens,
        conversation_history_tokens: conversation_tokens,
        tool_results_tokens: tool_result_tokens,
        attachments_tokens: attachment_tokens,
        total_tokens: total,
    }
}

fn estimate_tool_result_tokens(
    content: &ToolResultContent,
    context_window: ContextWindow,
) -> (u64, u64) {
    match content {
        ToolResultContent::Text(text) => (estimate_tokens(text, context_window), 0),
        ToolResultContent::Blocks(blocks) => estimate_content_blocks(blocks, context_window),
    }
}

fn estimate_content_blocks(blocks: &[ContentBlock], context_window: ContextWindow) -> (u64, u64) {
    blocks.iter().fold((0u64, 0u64), |(text, images), block| {
        if matches!(block, ContentBlock::Image { .. }) {
            (text, images.saturating_add(CONSERVATIVE_IMAGE_TOKENS))
        } else {
            (
                text.saturating_add(estimate_content_block_tokens(block, context_window)),
                images,
            )
        }
    })
}

fn estimate_content_block_tokens(block: &ContentBlock, context_window: ContextWindow) -> u64 {
    match block {
        ContentBlock::Text { text, .. } | ContentBlock::ModelContext { text } => {
            estimate_tokens(text, context_window)
        }
        ContentBlock::ToolCall { arguments, .. } => estimate_tokens(
            &serde_json::to_string(arguments).unwrap_or_default(),
            context_window,
        ),
        ContentBlock::Thinking { thinking, .. } => estimate_tokens(thinking, context_window),
        _ => 10,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history_compression::{checkpoint_input_pressure, keeps_half_output_room};

    #[test]
    fn every_digit_counts_as_a_token() {
        assert_eq!(estimate_tokens("four words of text..", 8_192), 5);
        // Tokenizers with one token a digit count 16.
        assert_eq!(estimate_tokens("2025-04-01,12.50", 8_192), 13);
        // A large window keeps the plain estimate, and compacts no earlier.
        assert_eq!(estimate_tokens("2025-04-01,12.50", 65_536), 4);
    }

    #[test]
    fn text_denser_than_the_estimate_is_counted_as_dense() {
        // The provider counted twice the estimate: a page of numbers.
        let page = "7,".repeat(16_000);
        let used_in = |window, local| {
            let mut answer = Message::assistant("read on");
            if let Message::Assistant(message) = &mut answer {
                message.request_token_anchor = Some(Box::new(RequestTokenAnchor {
                    provider_id: Some("p".into()),
                    model_id: Some("m".into()),
                    local_accounting: Some(local_token_accounting(window).into()),
                    confirmed_prompt_tokens: 16_000,
                    local_prompt_tokens: 8_000,
                    local_messages_tokens: 6_000,
                }));
            }
            let page = Message::tool_result("c", "read_file", page.clone(), false);
            reconcile_prompt_tokens(&[answer, page], local, "p", "m", window).used_prompt_tokens
        };
        // 8,000 estimated tokens came since, really 16,000: counted as 24,000, the request passed the 32k window.
        let used = |local| used_in(32_768, local);
        // A tenth is added for what the provider has not counted.
        assert_eq!(used(16_000), 32_000 + 1_600);
        // What a checkpoint takes away was dense too.
        assert_eq!(used(4_000), 8_000);
        assert_eq!(used(0), 0);
        assert!(checkpoint_input_pressure(used(16_000), 32_768));
        // A large window has room for the difference and compacts no earlier.
        assert_eq!(used_in(65_536, 16_000), 24_000);
    }

    /// The numbers from before small windows were tuned: that must not change a large one.
    #[test]
    fn a_large_window_compacts_where_it_always_did() {
        let call = ContentBlock::ToolCall {
            raw_arguments: None,
            invocation: None,
            id: "c".into(),
            name: "write_file".into(),
            arguments: serde_json::json!({"content": "1234567 ".repeat(500)}),
            provider_data: serde_json::Value::Null,
            provider_metadata: mimir_types::ProviderMetadata::default(),
        };
        let mut reply = Message::assistant_blocks(vec![call]);
        if let Message::Assistant(message) = &mut reply {
            message.request_token_anchor = Some(Box::new(RequestTokenAnchor {
                provider_id: Some("p".into()),
                model_id: Some("m".into()),
                local_accounting: Some("mimir_chars4_images8192_v1".into()),
                confirmed_prompt_tokens: 40_000,
                local_prompt_tokens: 20_000,
                local_messages_tokens: 15_000,
            }));
        }
        // Dense numbers, a written file and a provider that counted double each once moved the start.
        let page = "2025-04-01,12.50\n".repeat(1_000);
        let history = [reply, Message::tool_result("c", "read_file", page, false)];
        for (window, start) in [
            (65_536, 49_152),
            (131_072, 110_592),
            (204_800, 180_634),
            (1_048_576, 940_032),
        ] {
            let local = analyze_context(None, None, &history, window).total_tokens;
            assert_eq!(local, 4_013_u64.div_ceil(4) + 17_000 / 4);
            let used = reconcile_prompt_tokens(&history, 20_000 + local, "p", "m", window);
            assert_eq!(used.used_prompt_tokens, 40_000 + local);
            assert!(!checkpoint_input_pressure(start - 1, window));
            assert!(checkpoint_input_pressure(start, window));
            // A server-reported window was unknown before and filled up until the server refused.
            let measured = ContextWindow {
                tokens: window,
                measured: true,
            };
            assert!(!checkpoint_input_pressure(window - 1_025, measured));
            assert!(checkpoint_input_pressure(window - 1_024, measured));
            // It has no reserve, so there the page counts as dense as it is.
            let page = analyze_context(None, None, &history[1..], measured).total_tokens;
            assert_eq!(page, 12_000 + 5_000 / 4);
        }
    }

    #[test]
    fn small_windows_keep_room_for_work() {
        for window in [0, 4_096, 32_768] {
            assert_eq!(context_safety_tokens(window), 0);
        }
        for window in [65_536, 131_072, 1_048_576] {
            assert_eq!(context_safety_tokens(window), CONTEXT_SAFETY_TOKENS);
        }
        // A small window fills up until a reply of 512 tokens just fits.
        for (window, input) in [(8_192, 7_680), (16_384, 15_872), (32_768, 32_256)] {
            assert!(!checkpoint_input_pressure(input - 1, window));
            assert!(checkpoint_input_pressure(input, window));
        }
        // Pressure starts with the whole output room; from half of it on, any saving counts.
        for (window, input) in [(8_192, 7_700), (32_768, 32_300)] {
            assert!(checkpoint_input_pressure(input, window));
            assert!(keeps_half_output_room(input, window));
            assert!(!keeps_half_output_room(input + 256, window));
        }
    }
}
