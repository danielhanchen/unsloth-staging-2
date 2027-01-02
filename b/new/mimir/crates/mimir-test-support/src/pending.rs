// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    future::pending,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use mimir_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
use mimir_types::Result;

pub const DEFAULT_CONTEXT_WINDOW: u64 = 128_000;

#[derive(Clone)]
pub struct PendingProvider {
    calls: Arc<AtomicUsize>,
    started: Option<Arc<tokio::sync::Notify>>,
    context_window: u64,
    capabilities: ProviderCapabilities,
}

impl Default for PendingProvider {
    fn default() -> Self {
        Self {
            calls: Arc::new(AtomicUsize::new(0)),
            started: None,
            context_window: DEFAULT_CONTEXT_WINDOW,
            capabilities: ProviderCapabilities {
                streaming: true,
                tool_use: true,
                ..ProviderCapabilities::default()
            },
        }
    }
}

impl PendingProvider {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn signalling(started: Arc<tokio::sync::Notify>) -> Self {
        Self {
            started: Some(started),
            ..Self::default()
        }
    }

    #[must_use]
    pub fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    #[must_use]
    pub fn with_context_window(mut self, context_window: u64) -> Self {
        self.context_window = context_window;
        self
    }

    #[must_use]
    pub fn with_capabilities(mut self, capabilities: ProviderCapabilities) -> Self {
        self.capabilities = capabilities;
        self
    }
}

#[async_trait]
impl Provider for PendingProvider {
    fn name(&self) -> &'static str {
        "pending"
    }

    fn context_window(&self, _model: &str) -> u64 {
        self.context_window
    }

    fn capabilities(&self, _model: &str) -> ProviderCapabilities {
        self.capabilities
    }

    async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if let Some(started) = &self.started {
            started.notify_one();
        }
        pending().await
    }
}
