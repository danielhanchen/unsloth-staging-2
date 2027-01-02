// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::sync::OnceLock;

use super::spec::{ApiFormat, ResolvedModel};
use crate::{
    CompletionRequest, CompletionStream, Provider, ProviderCacheHintPolicy, ProviderCapabilities,
    anthropic::AnthropicMessages, chatgpt_responses::ChatGptResponses, gemini::GoogleGenerativeAi,
    openai::OpenAiChatCompletions, openai_responses::OpenAiResponses,
};

pub(super) fn build_provider(resolved: &ResolvedModel) -> ResolvedProvider {
    ResolvedProvider {
        transport: OnceLock::new(),
        resolved: resolved.clone(),
    }
}

pub(super) fn build_transport(resolved: &ResolvedModel) -> Box<dyn Provider> {
    let provider: Box<dyn Provider> = match resolved.api_format {
        ApiFormat::AnthropicMessages => Box::new(AnthropicMessages::from_resolved(resolved)),
        ApiFormat::OpenAiChatCompletions => {
            Box::new(OpenAiChatCompletions::from_resolved(resolved))
        }
        ApiFormat::OpenAiResponses => Box::new(OpenAiResponses::from_resolved(resolved)),
        ApiFormat::ChatGptResponses => Box::new(ChatGptResponses::from_resolved(resolved)),
        ApiFormat::GoogleGenerativeAi => Box::new(GoogleGenerativeAi::from_resolved(resolved)),
    };
    provider
}

pub(super) struct ResolvedProvider {
    transport: OnceLock<Box<dyn Provider>>,
    resolved: ResolvedModel,
}

#[async_trait::async_trait]
impl Provider for ResolvedProvider {
    fn name(&self) -> &str {
        self.resolved.provider_id()
    }

    fn context_window(&self, _model: &str) -> u64 {
        self.resolved.context_window().unwrap_or_default()
    }

    fn capabilities(&self, _model: &str) -> ProviderCapabilities {
        self.resolved.capabilities()
    }

    fn cache_hint_policy(&self) -> ProviderCacheHintPolicy {
        self.resolved.cache_hints
    }

    async fn complete(
        &self,
        mut request: CompletionRequest,
    ) -> mimir_types::Result<CompletionStream> {
        self.rewrite_model(&mut request.model);
        self.transport().complete(request).await
    }

    async fn list_models(&self) -> mimir_types::Result<Vec<crate::DiscoveredModel>> {
        self.transport().list_models().await
    }
}

impl ResolvedProvider {
    fn transport(&self) -> &dyn Provider {
        self.transport
            .get_or_init(|| build_transport(&self.resolved))
            .as_ref()
    }

    fn rewrite_model(&self, model: &mut String) {
        if model.trim().is_empty() || model == self.resolved.model_id() {
            *model = self.resolved.api_model_id().to_string();
        }
    }
}
