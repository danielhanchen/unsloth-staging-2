// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use async_trait::async_trait;
use mimir_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
use mimir_types::{MimirError, Result};

pub const DEFAULT_CONTEXT_WINDOW: u64 = 4096;

const NOOP_ERROR: &str = "noop provider should not run";

#[derive(Clone, Copy, Debug, Default)]
enum OnCall {
    #[default]
    Error,
    Unreachable(&'static str),
}

#[derive(Clone, Copy, Debug)]
pub struct NoopProvider {
    context_window: u64,
    vision: bool,
    on_call: OnCall,
}

impl Default for NoopProvider {
    fn default() -> Self {
        Self {
            context_window: DEFAULT_CONTEXT_WINDOW,
            vision: false,
            on_call: OnCall::Error,
        }
    }
}

impl NoopProvider {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn unreachable(message: &'static str) -> Self {
        Self {
            on_call: OnCall::Unreachable(message),
            ..Self::default()
        }
    }

    #[must_use]
    pub fn with_context_window(mut self, context_window: u64) -> Self {
        self.context_window = context_window;
        self
    }

    #[must_use]
    pub fn with_vision(mut self, vision: bool) -> Self {
        self.vision = vision;
        self
    }
}

#[async_trait]
impl Provider for NoopProvider {
    fn name(&self) -> &'static str {
        "noop"
    }

    fn context_window(&self, _model: &str) -> u64 {
        self.context_window
    }

    fn capabilities(&self, _model: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            vision: self.vision,
            ..ProviderCapabilities::default()
        }
    }

    async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
        match self.on_call {
            OnCall::Error => Err(MimirError::Provider(NOOP_ERROR.to_string())),
            OnCall::Unreachable(message) => unreachable!("{message}"),
        }
    }
}
