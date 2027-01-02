// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use mimir_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
use mimir_types::{Result, StopReason, StreamEvent, Usage};

pub const DEFAULT_CONTEXT_WINDOW: u64 = 128_000;

/// Once `stop_reasons` run out, replies end with `EndTurn`.
#[derive(Clone)]
pub struct CapturingProvider {
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
    stop_reasons: Arc<Mutex<VecDeque<StopReason>>>,
    context_window: u64,
    input_tokens: u64,
}

impl CapturingProvider {
    pub fn new(stop_reasons: impl IntoIterator<Item = StopReason>) -> Self {
        Self {
            requests: Arc::new(Mutex::new(Vec::new())),
            stop_reasons: Arc::new(Mutex::new(stop_reasons.into_iter().collect())),
            context_window: DEFAULT_CONTEXT_WINDOW,
            input_tokens: 10,
        }
    }

    #[must_use]
    pub fn with_context_window(
        stop_reasons: impl IntoIterator<Item = StopReason>,
        context_window: u64,
    ) -> Self {
        Self {
            context_window,
            ..Self::new(stop_reasons)
        }
    }

    #[must_use]
    pub fn with_input_tokens(
        stop_reasons: impl IntoIterator<Item = StopReason>,
        input_tokens: u64,
    ) -> Self {
        Self {
            input_tokens,
            ..Self::new(stop_reasons)
        }
    }

    /// # Panics
    ///
    /// Panics if the request-capture mutex was poisoned by a concurrent holder panicking, which cannot happen in test use.
    #[must_use]
    pub fn requests(&self) -> Vec<CompletionRequest> {
        self.requests
            .lock()
            .expect("request capture mutex should not be poisoned")
            .clone()
    }
}

#[async_trait]
impl Provider for CapturingProvider {
    fn name(&self) -> &'static str {
        "capture"
    }

    fn context_window(&self, _model: &str) -> u64 {
        self.context_window
    }

    fn capabilities(&self, _model: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..ProviderCapabilities::default()
        }
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        self.requests
            .lock()
            .expect("request capture mutex should not be poisoned")
            .push(request);
        let stop_reason = self
            .stop_reasons
            .lock()
            .expect("stop reason mutex should not be poisoned")
            .pop_front()
            .unwrap_or(StopReason::EndTurn);
        Ok(streaming_text_response_with_input(
            stop_reason,
            self.input_tokens,
        ))
    }
}

#[must_use]
pub fn streaming_text_response_with_input(
    stop_reason: StopReason,
    input_tokens: u64,
) -> CompletionStream {
    let (tx, rx) = tokio::sync::mpsc::channel(16);
    tokio::spawn(async move {
        let _ = tx
            .send(StreamEvent::MessageStart {
                id: "message-1".to_string(),
                model: "capture".to_string(),
            })
            .await;
        let _ = tx
            .send(StreamEvent::ContentBlockStart {
                index: 0,
                block_type: "text".to_string(),
                id: None,
                name: None,
                provider_data: serde_json::Value::Null,
            })
            .await;
        let _ = tx
            .send(StreamEvent::TextDelta {
                index: 0,
                text: "answer".to_string(),
            })
            .await;
        let _ = tx.send(StreamEvent::ContentBlockStop { index: 0 }).await;
        let _ = tx
            .send(StreamEvent::MessageDelta {
                stop_reason: Some(stop_reason),
                usage: Some(Usage {
                    input_tokens,
                    output_tokens: 5,
                    ..Usage::default()
                }),
            })
            .await;
        let _ = tx.send(StreamEvent::MessageStop).await;
    });
    CompletionStream::new(rx)
}
