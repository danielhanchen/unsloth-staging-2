// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::{error::ProviderFailure, message::ThinkingKind, usage::Usage};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum StopReason {
    EndTurn,
    MaxTokens,
    ToolUse,
    StopSequence,
    ContentFilter,
    Cancelled,
    Deadline,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum StreamEvent {
    CacheDecision(CacheDecision),
    MessageStart {
        id: String,
        model: String,
    },
    ContentBlockStart {
        index: usize,
        block_type: String,
        /// For tool call blocks: the tool call ID.
        id: Option<String>,
        name: Option<String>,
        provider_data: Value,
    },
    TextDelta {
        index: usize,
        text: String,
    },
    InputJsonDelta {
        index: usize,
        partial_json: String,
    },
    ThinkingDelta {
        index: usize,
        thinking: String,
        kind: ThinkingKind,
    },
    ThinkingSignatureDelta {
        index: usize,
        signature: String,
    },
    ContentBlockStop {
        index: usize,
    },
    MessageDelta {
        stop_reason: Option<StopReason>,
        usage: Option<Usage>,
    },
    MessageStop,
    Error {
        failure: ProviderFailure,
    },
    Ping,
}

impl StreamEvent {
    #[must_use]
    pub fn commits_output(&self) -> bool {
        match self {
            Self::TextDelta { text, .. } => !text.is_empty(),
            Self::ThinkingDelta { thinking, .. } => !thinking.is_empty(),
            Self::InputJsonDelta { partial_json, .. } => !partial_json.is_empty(),
            Self::ContentBlockStart { block_type, .. } => block_type == "tool_use",
            Self::MessageDelta { stop_reason, .. } => stop_reason.is_some(),
            Self::MessageStop => true,
            Self::MessageStart { .. }
            | Self::CacheDecision(_)
            | Self::ThinkingSignatureDelta { .. }
            | Self::ContentBlockStop { .. }
            | Self::Error { .. }
            | Self::Ping => false,
        }
    }
}

/// Redacted provider cache/transport decision for observability.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CacheDecision {
    pub transport: CacheTransport,
    pub websocket_reused: bool,
    pub continuation: CacheContinuation,
    pub reset_reason: Option<CacheResetReason>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CacheTransport {
    Websocket,
    Sse,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CacheContinuation {
    Full,
    Delta,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CacheResetReason {
    ConnectionExpired,
    BusySessionFallback,
    RequestChangedOrHistoryNotAppendOnly,
    PreviousResponseNotFound,
    WebsocketFallback,
    WebsocketRetry,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_semantic_events_commit_model_output() {
        assert!(
            !StreamEvent::MessageStart {
                id: "response-1".to_string(),
                model: "gpt-test".to_string(),
            }
            .commits_output()
        );
        assert!(
            !StreamEvent::TextDelta {
                index: 0,
                text: String::new(),
            }
            .commits_output()
        );
        assert!(
            !StreamEvent::MessageDelta {
                stop_reason: None,
                usage: Some(Usage::default()),
            }
            .commits_output()
        );

        assert!(!StreamEvent::Ping.commits_output());
        assert!(
            StreamEvent::TextDelta {
                index: 0,
                text: "answer".to_string(),
            }
            .commits_output()
        );
        assert!(
            StreamEvent::ContentBlockStart {
                index: 0,
                block_type: "tool_use".to_string(),
                id: Some("call-1".to_string()),
                name: Some("shell".to_string()),
                provider_data: Value::Null,
            }
            .commits_output()
        );
        assert!(StreamEvent::MessageStop.commits_output());
    }
}
