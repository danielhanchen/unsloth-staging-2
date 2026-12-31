// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#![allow(
    clippy::doc_markdown,
    clippy::wildcard_imports,
    reason = "existing provider docs and imports are not yet pedantic-clean"
)]
#![expect(
    clippy::cast_possible_truncation,
    clippy::format_push_string,
    clippy::match_same_arms,
    clippy::missing_errors_doc,
    clippy::must_use_candidate,
    clippy::struct_excessive_bools,
    clippy::unnecessary_literal_bound,
    reason = "mimir-provider has existing public API and parser code not yet pedantic-clean"
)]

mod anthropic;
mod body_params;
pub mod catalog;
mod discovery;
mod gemini;
mod openai;

mod multimodal;

mod chatgpt_models;
mod chatgpt_responses;
mod chatgpt_schema;
mod openai_responses;

mod openai_responses_request;
mod provider_http;
pub mod registry;
mod sse;
mod stream;
mod tool_args;
mod tool_names;

use async_trait::async_trait;
use mimir_types::*;
use std::{future::Future, time::Duration};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Must stay shorter than the harness's last-resort progress watchdog.
pub(crate) const STREAM_IDLE_TIMEOUT: Duration = Duration::from_mins(5);

pub use discovery::{DiscoveredModel, DiscoveredModelMetadata};
pub use stream::StreamAccumulator;

#[async_trait]
pub trait Provider: Send + Sync {
    fn name(&self) -> &str;

    fn context_window(&self, model: &str) -> u64;

    fn capabilities(&self, model: &str) -> ProviderCapabilities;

    fn cache_hint_policy(&self) -> ProviderCacheHintPolicy {
        ProviderCacheHintPolicy::disabled()
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream>;

    async fn list_models(&self) -> Result<Vec<DiscoveredModel>> {
        Err(MimirError::Provider(format!(
            "{} does not support model listing",
            self.name()
        )))
    }
}

#[async_trait]
impl Provider for Box<dyn Provider> {
    fn name(&self) -> &str {
        (**self).name()
    }
    fn context_window(&self, model: &str) -> u64 {
        (**self).context_window(model)
    }
    fn capabilities(&self, model: &str) -> ProviderCapabilities {
        (**self).capabilities(model)
    }
    fn cache_hint_policy(&self) -> ProviderCacheHintPolicy {
        (**self).cache_hint_policy()
    }
    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        (**self).complete(request).await
    }
    async fn list_models(&self) -> Result<Vec<DiscoveredModel>> {
        (**self).list_models().await
    }
}

#[derive(Debug, Clone)]
pub enum Auth {
    /// Sent as `x-api-key` (Anthropic) or `Authorization: Bearer` (OpenAI).
    ApiKey(String),
    Bearer(String),
    None,
}

#[derive(Debug, Clone)]
pub struct CompletionRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub instructions: CompletionInstructions,
    pub tools: Vec<ToolDefinition>,
    pub max_tokens: u32,
    pub temperature: Option<f32>,
    pub stop_sequences: Vec<String>,
    pub options: ProviderOptions,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompletionInstructions {
    /// Must be identical across requests that should share a cache prefix.
    pub stable: Option<String>,
    /// Must never become replayed conversation history.
    pub request_local: Option<String>,
}

pub const REQUEST_LOCAL_CONTEXT_PREFIX: &str = "Request-local runtime context";

impl CompletionRequest {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            messages: Vec::new(),
            instructions: CompletionInstructions::default(),
            tools: Vec::new(),
            max_tokens: 16384,
            temperature: None,
            stop_sequences: Vec::new(),
            options: ProviderOptions::default(),
        }
    }

    #[must_use]
    pub fn request_local_instructions(&self) -> Option<String> {
        let context = self.instructions.request_local.as_deref()?.trim();
        if context.is_empty() {
            return None;
        }
        Some(format!(
            "{REQUEST_LOCAL_CONTEXT_PREFIX} (current request only; supersedes earlier runtime context):\n{context}"
        ))
    }
}

#[derive(Debug, Clone, Default)]
pub struct ProviderOptions {
    /// Shared by all provider requests in one user-initiated agent run.
    pub provider_turn_id: Option<String>,
    /// In tokens.
    pub thinking_budget: Option<u32>,
    pub reasoning_effort: Option<registry::ReasoningEffort>,
    pub cache_affinity: CacheAffinity,
    pub prompt_cache_breakpoint: bool,
    pub local_cache_prompt: bool,
    pub tool_choice: ToolChoice,
    pub openai: OpenAiProviderOptions,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ToolChoice {
    #[default]
    Auto,
    None,
    /// At least one of the supplied tools must be invoked.
    Required,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OpenAiProviderOptions {
    pub reasoning_summary: Option<OpenAiReasoningSummary>,
    pub text_verbosity: Option<OpenAiTextVerbosity>,
    pub service_tier: Option<OpenAiServiceTier>,
    pub oauth_transport: Option<OpenAiOauthTransport>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenAiReasoningSummary {
    Auto,
    Concise,
    Detailed,
    Off,
    On,
}

impl OpenAiReasoningSummary {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Concise => "concise",
            Self::Detailed => "detailed",
            Self::Off => "off",
            Self::On => "on",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenAiTextVerbosity {
    Low,
    Medium,
    High,
}

impl OpenAiTextVerbosity {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenAiServiceTier {
    Auto,
    Default,
    Flex,
    Priority,
}

impl OpenAiServiceTier {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Default => "default",
            Self::Flex => "flex",
            Self::Priority => "priority",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenAiOauthTransport {
    Auto,
    WebSocket,
    WebSocketCached,
    Sse,
}

/// Shared by requests from one logical model session.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CacheAffinity {
    pub prompt_cache_key: Option<String>,
    /// Used for sticky transport/session routing.
    pub provider_session_id: Option<String>,
}

/// Controls which automatic cache hints are safe to send.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProviderCacheHintPolicy {
    pub enabled: bool,
    pub prompt_cache_key: bool,
    pub session_id: bool,
    pub system_cache_control: bool,
    pub local_cache_prompt: bool,
    pub prompt_cache_breakpoint: bool,
}

impl ProviderCacheHintPolicy {
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            prompt_cache_key: false,
            session_id: false,
            system_cache_control: false,
            local_cache_prompt: false,
            prompt_cache_breakpoint: false,
        }
    }

    #[must_use]
    pub const fn openai_responses() -> Self {
        Self {
            enabled: true,
            prompt_cache_key: true,
            session_id: true,
            system_cache_control: false,
            local_cache_prompt: false,
            prompt_cache_breakpoint: false,
        }
    }

    #[must_use]
    pub const fn openai_api() -> Self {
        Self {
            enabled: true,
            prompt_cache_key: true,
            session_id: true,
            system_cache_control: false,
            local_cache_prompt: false,
            prompt_cache_breakpoint: true,
        }
    }

    #[must_use]
    pub const fn anthropic_messages() -> Self {
        Self {
            enabled: true,
            prompt_cache_key: false,
            session_id: false,
            system_cache_control: true,
            local_cache_prompt: false,
            prompt_cache_breakpoint: false,
        }
    }
    #[must_use]
    pub const fn chatgpt_responses() -> Self {
        Self {
            enabled: true,
            prompt_cache_key: true,
            session_id: true,
            system_cache_control: false,
            local_cache_prompt: false,
            prompt_cache_breakpoint: false,
        }
    }

    #[must_use]
    pub const fn sticky_session() -> Self {
        Self {
            enabled: true,
            prompt_cache_key: false,
            session_id: true,
            system_cache_control: false,
            local_cache_prompt: false,
            prompt_cache_breakpoint: false,
        }
    }

    #[must_use]
    pub const fn local_prompt_cache() -> Self {
        Self {
            enabled: true,
            prompt_cache_key: false,
            session_id: false,
            system_cache_control: false,
            local_cache_prompt: true,
            prompt_cache_breakpoint: false,
        }
    }
}

pub(crate) fn apply_cache_hint_policy(
    affinity: &mut CacheAffinity,
    local_cache_prompt: &mut bool,
    prompt_cache_breakpoint: &mut bool,
    policy: ProviderCacheHintPolicy,
) {
    if !policy.enabled {
        *affinity = CacheAffinity::default();
        *local_cache_prompt = false;
        *prompt_cache_breakpoint = false;
        return;
    }
    if !policy.prompt_cache_key {
        affinity.prompt_cache_key = None;
    }
    if !policy.session_id {
        affinity.provider_session_id = None;
    }
    if !policy.local_cache_prompt {
        *local_cache_prompt = false;
    }
    if !policy.prompt_cache_breakpoint {
        *prompt_cache_breakpoint = false;
    }
}

#[derive(Debug, Clone)]
pub struct CompletionResponse {
    pub message: Message,
    pub usage: Usage,
    pub stop_reason: StopReason,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProviderCapabilities {
    pub streaming: bool,
    pub tool_use: bool,
    pub vision: bool,
    pub thinking: bool,
    pub system_prompt: bool,
    pub caching: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompletionTerminal {
    End(StopReason),
    Cancelled,
    Deadline,
    Failed(ProviderFailure),
}

#[derive(Clone, Debug, PartialEq)]
pub struct CompletionOutcome {
    pub terminal: CompletionTerminal,
    pub usage: Option<Usage>,
}

impl CompletionOutcome {
    #[must_use]
    pub fn end(stop_reason: StopReason, usage: Option<Usage>) -> Self {
        Self {
            terminal: CompletionTerminal::End(stop_reason),
            usage,
        }
    }

    pub fn apply(self, mut response: CompletionResponse) -> Result<CompletionResponse> {
        match self.terminal {
            CompletionTerminal::Failed(failure) => {
                return Err(MimirError::ProviderStream { failure });
            }
            CompletionTerminal::Cancelled => return Err(MimirError::Cancelled),
            CompletionTerminal::Deadline => {
                let mut failure = ProviderFailure::fatal("provider request deadline expired", None);
                failure.diagnostic = FailureDiagnostic::Timeout;
                return Err(MimirError::ProviderStream { failure });
            }
            CompletionTerminal::End(stop_reason) => {
                if response.stop_reason == StopReason::Error {
                    return Ok(response);
                }
                response.stop_reason = stop_reason.clone();
                if let Message::Assistant(message) = &mut response.message {
                    message.stop_reason = Some(stop_reason);
                    if let Some(usage) = self.usage {
                        response.usage = usage.clone();
                        message.usage = Some(usage);
                    }
                } else if let Some(usage) = self.usage {
                    response.usage = usage;
                }
            }
        }
        Ok(response)
    }
}

pub struct CompletionSender(Option<tokio::sync::watch::Sender<Option<CompletionOutcome>>>);

impl CompletionSender {
    pub fn finish(mut self, outcome: CompletionOutcome) {
        if let Some(sender) = self.0.take() {
            sender.send_replace(Some(outcome));
        }
    }
}

enum CompletionState {
    Events,
    Spawned(tokio::sync::watch::Receiver<bool>),
    Explicit(tokio::sync::watch::Receiver<Option<CompletionOutcome>>),
}

#[derive(Default)]
struct ObservedCompletion {
    stop_reason: Option<StopReason>,
    usage: Option<Usage>,
    failure: Option<ProviderFailure>,
    message_stopped: bool,
}

pub struct CompletionStream {
    rx: mpsc::Receiver<StreamEvent>,
    cancellations: Vec<CancellationToken>,
    completion: CompletionState,
    observed: ObservedCompletion,
    provider_id: Option<String>,
    generation: Option<u64>,
    lifecycle_guard: Option<Box<dyn Send>>,
}

impl CompletionStream {
    /// Completion is derived from the events only after EOF.
    pub fn new(rx: mpsc::Receiver<StreamEvent>) -> Self {
        Self {
            rx,
            cancellations: Vec::new(),
            completion: CompletionState::Events,
            observed: ObservedCompletion::default(),
            provider_id: None,
            generation: None,
            lifecycle_guard: None,
        }
    }

    /// The independent completion is authoritative over events and EOF.
    #[must_use]
    pub fn pending(
        rx: mpsc::Receiver<StreamEvent>,
        cancellation: CancellationToken,
    ) -> (Self, CompletionSender) {
        let (sender, completion) = tokio::sync::watch::channel(None);
        (
            Self {
                rx,
                cancellations: vec![cancellation],
                completion: CompletionState::Explicit(completion),
                observed: ObservedCompletion::default(),
                provider_id: None,
                generation: None,
                lifecycle_guard: None,
            },
            CompletionSender(Some(sender)),
        )
    }

    pub(crate) fn spawned<F, Fut>(rx: mpsc::Receiver<StreamEvent>, transport: F) -> Self
    where
        F: FnOnce(CancellationToken) -> Fut + Send + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        let cancel = CancellationToken::new();
        let (settled, completion) = tokio::sync::watch::channel(false);
        tokio::spawn({
            let cancel = cancel.clone();
            async move {
                transport(cancel).await;
                settled.send_replace(true);
            }
        });
        Self {
            rx,
            cancellations: vec![cancel],
            completion: CompletionState::Spawned(completion),
            observed: ObservedCompletion::default(),
            provider_id: None,
            generation: None,
            lifecycle_guard: None,
        }
    }

    pub async fn collect(mut self) -> Result<CompletionResponse> {
        let mut accumulator = StreamAccumulator::new();
        while let Some(event) = self.recv().await {
            accumulator.process_event(event);
        }
        let outcome = self.finish().await;
        outcome.apply(accumulator.into_response()?)
    }

    pub async fn recv(&mut self) -> Option<StreamEvent> {
        let event = self.rx.recv().await;
        if let Some(event) = &event {
            self.observe(event);
        }
        event
    }

    pub fn try_recv(&mut self) -> std::result::Result<StreamEvent, mpsc::error::TryRecvError> {
        let event = self.rx.try_recv()?;
        self.observe(&event);
        Ok(event)
    }

    pub async fn finish(&mut self) -> CompletionOutcome {
        match &mut self.completion {
            CompletionState::Events => {}
            CompletionState::Spawned(settled) => loop {
                if *settled.borrow_and_update() {
                    break;
                }
                if settled.changed().await.is_err() {
                    return failed_completion("provider transport dropped before settlement");
                }
            },
            CompletionState::Explicit(completion) => loop {
                if let Some(outcome) = completion.borrow_and_update().clone() {
                    return outcome;
                }
                if completion.changed().await.is_err() {
                    return failed_completion("provider dropped its terminal completion");
                }
            },
        }
        self.observed_outcome()
    }

    #[must_use]
    pub fn provider_id(&self) -> Option<&str> {
        self.provider_id.as_deref()
    }

    #[must_use]
    pub fn generation(&self) -> Option<u64> {
        self.generation
    }

    pub fn cancel(&self) {
        for cancellation in &self.cancellations {
            cancellation.cancel();
        }
    }

    pub fn cancellation_token(&self) -> Option<CancellationToken> {
        self.cancellations.first().cloned()
    }

    pub(crate) fn add_cancellation(&mut self, cancellation: CancellationToken) {
        self.cancellations.push(cancellation);
    }

    pub(crate) fn set_catalog_identity(&mut self, provider_id: String, generation: u64) {
        self.provider_id = Some(provider_id);
        self.generation = Some(generation);
    }

    pub(crate) fn set_lifecycle_guard(&mut self, guard: impl Send + 'static) {
        self.lifecycle_guard = Some(Box::new(guard));
    }

    pub fn settlement(&self) -> Option<CompletionSettlement> {
        match &self.completion {
            CompletionState::Events => None,
            CompletionState::Spawned(settled) => {
                Some(CompletionSettlement::Spawned(settled.clone()))
            }
            CompletionState::Explicit(completion) => {
                Some(CompletionSettlement::Explicit(completion.clone()))
            }
        }
    }

    fn observe(&mut self, event: &StreamEvent) {
        match event {
            StreamEvent::MessageDelta { stop_reason, usage } => {
                if let Some(stop_reason) = stop_reason {
                    self.observed.stop_reason = Some(stop_reason.clone());
                }
                if let Some(usage) = usage {
                    self.observed.usage = Some(usage.clone());
                }
            }
            StreamEvent::MessageStop => self.observed.message_stopped = true,
            StreamEvent::Error { failure } => self.observed.failure = Some(failure.clone()),
            _ => {}
        }
    }

    fn observed_outcome(&self) -> CompletionOutcome {
        if let Some(failure) = &self.observed.failure {
            return CompletionOutcome {
                terminal: CompletionTerminal::Failed(failure.clone()),
                usage: self.observed.usage.clone(),
            };
        }
        if self
            .cancellations
            .iter()
            .any(CancellationToken::is_cancelled)
            && !self.observed.message_stopped
        {
            return CompletionOutcome {
                terminal: CompletionTerminal::Cancelled,
                usage: self.observed.usage.clone(),
            };
        }
        if !self.observed.message_stopped {
            return failed_completion("provider stream ended without a terminal event");
        }
        CompletionOutcome::end(
            self.observed
                .stop_reason
                .clone()
                .unwrap_or(StopReason::EndTurn),
            None,
        )
    }
}

#[derive(Clone)]

pub enum CompletionSettlement {
    Spawned(tokio::sync::watch::Receiver<bool>),
    Explicit(tokio::sync::watch::Receiver<Option<CompletionOutcome>>),
}

impl CompletionSettlement {
    /// Waits for transport cleanup, independently of stream consumption.
    pub async fn wait(mut self) {
        match &mut self {
            Self::Spawned(settled) => {
                while !*settled.borrow_and_update() && settled.changed().await.is_ok() {}
            }
            Self::Explicit(completion) => {
                while completion.borrow_and_update().is_none() && completion.changed().await.is_ok()
                {
                }
            }
        }
    }
}

fn failed_completion(message: &str) -> CompletionOutcome {
    CompletionOutcome {
        terminal: CompletionTerminal::Failed(ProviderFailure::retryable(message, None)),
        usage: None,
    }
}

impl Drop for CompletionStream {
    fn drop(&mut self) {
        self.cancel();
    }
}
