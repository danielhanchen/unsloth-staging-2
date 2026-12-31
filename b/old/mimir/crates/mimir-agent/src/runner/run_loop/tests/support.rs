// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::VecDeque,
    future::pending,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use mimir_provider::{
    CompletionRequest, CompletionStream, Provider, ProviderCapabilities, StreamAccumulator,
};
use mimir_types::{
    Message, MessageContent, MessageMetadata, MimirError, Role, StreamEvent, ThinkingKind, Usage,
    classify_provider_stream_failure,
};

use crate::events::ToolEvent;

use mimir_test_support::{CapturingProvider, PendingProvider, streaming_text_response_with_input};

use super::*;

const TEST_CONTEXT_WINDOW: u64 = 128_000;
const STREAM_EVENT_TIMEOUT: Duration = Duration::from_secs(1);

fn completed_subagent() -> crate::PromptCommandSubagentCompletion {
    crate::PromptCommandSubagentCompletion::new(
        "agent-42",
        "explore",
        "Trace the relevant callers",
        crate::SubagentRunStatus::Completed,
        "Found the call graph",
    )
}

async fn next_stream_event(stream: &mut crate::AgentStream, context: &str) -> SessionEvent {
    tokio::time::timeout(STREAM_EVENT_TIMEOUT, stream.next())
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {context}"))
        .unwrap_or_else(|| panic!("stream ended before {context}"))
}

async fn wait_for_stream_event(
    stream: &mut crate::AgentStream,
    context: &str,
    mut matches_event: impl FnMut(&SessionEvent) -> bool,
) -> SessionEvent {
    loop {
        let event = next_stream_event(stream, context).await;
        if matches_event(&event) {
            return event;
        }
        if matches!(
            event,
            SessionEvent::Run(RunEvent::Complete(_) | RunEvent::Error { .. })
        ) {
            panic!("stream completed before {context}: {event:?}");
        }
    }
}

async fn wait_for_stream_completion(stream: &mut crate::AgentStream, context: &str) -> AgentOutput {
    loop {
        match next_stream_event(stream, context).await {
            SessionEvent::Run(RunEvent::Complete(output)) => return *output,
            SessionEvent::Run(RunEvent::Error { message, .. }) => {
                panic!("stream errored before {context}: {message}");
            }
            _ => {}
        }
    }
}

#[derive(Clone, Default)]
struct UsageThenPendingProvider {
    calls: Arc<AtomicUsize>,
    open_streams: Arc<Mutex<Vec<mpsc::Sender<StreamEvent>>>>,
}

#[derive(Clone, Default)]
struct PartialPendingProvider {
    calls: Arc<AtomicUsize>,
}

#[derive(Clone, Default)]
struct ThinkingPendingProvider;

#[derive(Clone, Default)]
struct OpenPendingStreamProvider {
    calls: Arc<AtomicUsize>,
    open_streams: Arc<Mutex<Vec<mpsc::Sender<StreamEvent>>>>,
}

#[derive(Clone, Default)]
struct ControlledToolThenPendingProvider {
    calls: Arc<AtomicUsize>,
}

#[derive(Clone, Default)]
struct ControlledToolThenCaptureProvider {
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
    calls: Arc<AtomicUsize>,
}

#[derive(Clone, Default)]
struct ControlledTool {
    release: Arc<tokio::sync::Notify>,
}

#[derive(Clone, Default)]
struct RetryableStreamErrorProvider {
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
    calls: Arc<AtomicUsize>,
}

struct FastTool;
struct SlowTool {
    started: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
    side_effects: Arc<AtomicUsize>,
    dropped: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
}

struct ToolFutureDropSignal(Option<tokio::sync::oneshot::Sender<()>>);

impl Drop for ToolFutureDropSignal {
    fn drop(&mut self) {
        if let Some(signal) = self.0.take() {
            let _ = signal.send(());
        }
    }
}

#[derive(Clone, Default)]
struct SlowToolOnceProvider {
    calls: Arc<AtomicUsize>,
}

#[derive(Clone, Default)]
struct FastToolThenPendingProvider {
    calls: Arc<AtomicUsize>,
}

impl UsageThenPendingProvider {
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl OpenPendingStreamProvider {
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl FastToolThenPendingProvider {
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl RetryableStreamErrorProvider {
    fn requests(&self) -> Vec<CompletionRequest> {
        self.requests
            .lock()
            .expect("request capture mutex should not be poisoned")
            .clone()
    }
}

#[async_trait]
impl mimir_tools::Tool for FastTool {
    fn name(&self) -> &'static str {
        "FastTool"
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object" })
    }

    async fn execute(
        &self,
        _input: serde_json::Value,
        _ctx: &mimir_tools::ToolContext,
    ) -> mimir_tools::ToolResult {
        mimir_tools::ToolResult::success("fast tool complete")
    }
}

#[async_trait]
impl mimir_tools::Tool for SlowTool {
    fn name(&self) -> &'static str {
        "SlowTool"
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object" })
    }

    async fn execute(
        &self,
        _input: serde_json::Value,
        _ctx: &mimir_tools::ToolContext,
    ) -> mimir_tools::ToolResult {
        let _drop_signal = ToolFutureDropSignal(
            self.dropped
                .lock()
                .expect("slow tool drop signal mutex should not poison")
                .take(),
        );
        self.started.notify_one();
        self.release.notified().await;
        self.side_effects.fetch_add(1, Ordering::SeqCst);
        mimir_tools::ToolResult::success("late slow tool result")
    }
}

#[async_trait]
impl mimir_tools::Tool for ControlledTool {
    fn name(&self) -> &'static str {
        "ControlledTool"
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object" })
    }

    async fn execute(
        &self,
        _input: serde_json::Value,
        _ctx: &mimir_tools::ToolContext,
    ) -> mimir_tools::ToolResult {
        self.release.notified().await;
        mimir_tools::ToolResult::success("controlled tool complete")
    }
}

#[async_trait]
impl Provider for OpenPendingStreamProvider {
    fn name(&self) -> &'static str {
        "open-pending-stream"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = mpsc::channel(16);
        self.open_streams
            .lock()
            .expect("stream capture mutex should not be poisoned")
            .push(tx);
        Ok(CompletionStream::new(rx))
    }
}

#[async_trait]
impl Provider for ControlledToolThenPendingProvider {
    fn name(&self) -> &'static str {
        "controlled-tool-then-pending"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
        let call_index = self.calls.fetch_add(1, Ordering::SeqCst);
        if call_index == 0 {
            Ok(streaming_tool_call_response(
                "ControlledTool",
                serde_json::json!({}),
            ))
        } else {
            pending().await
        }
    }
}

#[async_trait]
impl Provider for ControlledToolThenCaptureProvider {
    fn name(&self) -> &'static str {
        "controlled-tool-then-capture"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            vision: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        self.requests
            .lock()
            .expect("request capture mutex should not be poisoned")
            .push(request);
        let call_index = self.calls.fetch_add(1, Ordering::SeqCst);
        if call_index == 0 {
            Ok(streaming_tool_call_response(
                "ControlledTool",
                serde_json::json!({}),
            ))
        } else {
            Ok(streaming_text_content_response(
                "followed guidance",
                StopReason::EndTurn,
            ))
        }
    }
}

#[async_trait]
impl Provider for UsageThenPendingProvider {
    fn name(&self) -> &'static str {
        "usage-then-pending"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            ..Default::default()
        }
    }

    async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = mpsc::channel(4);
        tx.send(StreamEvent::MessageStart {
            id: "pending-message".to_string(),
            model: "main-model".to_string(),
        })
        .await
        .expect("model stream should remain open");
        tx.send(StreamEvent::MessageDelta {
            stop_reason: None,
            usage: Some(Usage {
                input_tokens: 17,
                output_tokens: 3,
                total_tokens: 20,
                ..Usage::default()
            }),
        })
        .await
        .expect("model stream should remain open");
        self.open_streams
            .lock()
            .expect("open model stream mutex should not be poisoned")
            .push(tx);
        Ok(CompletionStream::new(rx))
    }
}

#[async_trait]
impl Provider for PartialPendingProvider {
    fn name(&self) -> &'static str {
        "partial-pending"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(streaming_partial_then_pending_response("partial answer"))
    }
}

#[async_trait]
impl Provider for ThinkingPendingProvider {
    fn name(&self) -> &'static str {
        "thinking-pending"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            ..Default::default()
        }
    }

    async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
        Ok(streaming_thinking_then_pending_response())
    }
}

#[async_trait]
impl Provider for SlowToolOnceProvider {
    fn name(&self) -> &'static str {
        "slow-tool-once"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
        let call_index = self.calls.fetch_add(1, Ordering::SeqCst);
        if call_index == 0 {
            Ok(streaming_tool_call_response(
                "SlowTool",
                serde_json::json!({}),
            ))
        } else {
            Ok(streaming_text_response(StopReason::EndTurn))
        }
    }
}

#[async_trait]
impl Provider for FastToolThenPendingProvider {
    fn name(&self) -> &'static str {
        "fast-tool-then-pending"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
        let call_index = self.calls.fetch_add(1, Ordering::SeqCst);
        if call_index == 0 {
            Ok(streaming_tool_call_response(
                "FastTool",
                serde_json::json!({}),
            ))
        } else {
            pending().await
        }
    }
}

#[async_trait]
impl Provider for RetryableStreamErrorProvider {
    fn name(&self) -> &'static str {
        "retryable-stream-error"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        self.requests
            .lock()
            .expect("request capture mutex should not be poisoned")
            .push(request);
        let call_index = self.calls.fetch_add(1, Ordering::SeqCst);
        if call_index == 0 {
            Ok(streaming_start_then_error_response(
                "HTTP 520: {\"error\":{\"message\":\"Provider returned error\"}}",
            ))
        } else {
            Ok(streaming_text_response(StopReason::EndTurn))
        }
    }
}

fn streaming_text_response(stop_reason: StopReason) -> CompletionStream {
    streaming_text_response_with_input(stop_reason, 10)
}

fn streaming_text_content_response(text: &str, stop_reason: StopReason) -> CompletionStream {
    streaming_text_content_response_with_input(text, stop_reason, 10)
}

fn streaming_text_content_response_with_input(
    text: &str,
    stop_reason: StopReason,
    input_tokens: u64,
) -> CompletionStream {
    let (tx, rx) = mpsc::channel(16);
    let text = text.to_string();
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
        let _ = tx.send(StreamEvent::TextDelta { index: 0, text }).await;
        let _ = tx.send(StreamEvent::ContentBlockStop { index: 0 }).await;
        let _ = tx
            .send(StreamEvent::MessageDelta {
                stop_reason: Some(stop_reason),
                usage: Some(Usage {
                    input_tokens,
                    output_tokens: 5,
                    ..Default::default()
                }),
            })
            .await;
        let _ = tx.send(StreamEvent::MessageStop).await;
    });
    CompletionStream::new(rx)
}

fn streaming_start_then_error_response(message: &'static str) -> CompletionStream {
    let (tx, rx) = mpsc::channel(16);
    tokio::spawn(async move {
        let _ = tx
            .send(StreamEvent::MessageStart {
                id: "message-1".to_string(),
                model: "capture".to_string(),
            })
            .await;
        let _ = tx
            .send(StreamEvent::Error {
                failure: classify_provider_stream_failure(message, true, None),
            })
            .await;
    });
    CompletionStream::new(rx)
}

fn streaming_partial_then_pending_response(text: &'static str) -> CompletionStream {
    let (tx, rx) = mpsc::channel(16);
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
                text: text.to_string(),
            })
            .await;
        pending::<()>().await;
    });
    CompletionStream::new(rx)
}

fn streaming_thinking_then_pending_response() -> CompletionStream {
    let (tx, rx) = mpsc::channel(16);
    tokio::spawn(async move {
        let _ = tx
            .send(StreamEvent::ContentBlockStart {
                index: 0,
                block_type: "thinking".to_string(),
                id: None,
                name: None,
                provider_data: serde_json::Value::Null,
            })
            .await;
        let _ = tx
            .send(StreamEvent::ThinkingDelta {
                index: 0,
                thinking: "partial reasoning".to_string(),
                kind: ThinkingKind::Hidden,
            })
            .await;
        pending::<()>().await;
    });
    CompletionStream::new(rx)
}

fn streaming_tool_call_response(tool_name: &str, arguments: serde_json::Value) -> CompletionStream {
    streaming_tool_call_response_with_id("tool-call-1", tool_name, arguments)
}

fn streaming_tool_call_response_with_id(
    id: &str,
    tool_name: &str,
    arguments: serde_json::Value,
) -> CompletionStream {
    let (tx, rx) = mpsc::channel(16);
    let tool_name = tool_name.to_string();
    let id = id.to_string();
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
                block_type: "tool_use".to_string(),
                id: Some(id),
                name: Some(tool_name),
                provider_data: serde_json::Value::Null,
            })
            .await;
        let _ = tx
            .send(StreamEvent::InputJsonDelta {
                index: 0,
                partial_json: arguments.to_string(),
            })
            .await;
        let _ = tx.send(StreamEvent::ContentBlockStop { index: 0 }).await;
        let _ = tx
            .send(StreamEvent::MessageDelta {
                stop_reason: Some(StopReason::ToolUse),
                usage: Some(Usage {
                    input_tokens: 10,
                    output_tokens: 5,
                    ..Default::default()
                }),
            })
            .await;
        let _ = tx.send(StreamEvent::MessageStop).await;
    });
    CompletionStream::new(rx)
}

fn empty_completion_request() -> CompletionRequest {
    CompletionRequest::new("capture")
}

fn assert_cancelled_assistant(message: &Message, expected_text: &str) {
    let Message::Assistant(assistant) = message else {
        panic!("expected assistant message, got {:?}", message.role());
    };
    assert_eq!(assistant.stop_reason, Some(StopReason::Cancelled));
    assert_eq!(message.display_text(), expected_text);
}
