// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::{ContentBlock, Message, MessageContent, StopReason, Usage};

#[must_use]
pub fn persisted_usage_from_messages(messages: &[Message]) -> Usage {
    let mut cumulative = Usage::default();
    for message in messages {
        let Message::Assistant(assistant) = message else {
            continue;
        };
        let Some(usage) = &assistant.usage else {
            continue;
        };
        cumulative.merge(usage);
    }
    cumulative
}

pub(crate) fn normalize_cancelled_tool_call_artifacts(messages: &mut [Message]) {
    for message in messages {
        let Message::Assistant(assistant) = message else {
            continue;
        };
        if assistant.stop_reason != Some(StopReason::Cancelled) {
            continue;
        }
        let MessageContent::Blocks(blocks) = &mut assistant.content else {
            continue;
        };
        blocks.retain(|block| !matches!(block, ContentBlock::ToolCall { .. }));
    }
}
