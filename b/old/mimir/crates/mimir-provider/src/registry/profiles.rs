// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::ProviderCacheHintPolicy;

use super::spec::{
    ApiFormat, AuthRequirement, CredentialKind, ModelSpec, ProviderSpec, ThinkingLevelMap,
    ThinkingLevelValue,
};

// Newest first, as the ChatGPT model listing ranks them; the first entry is the provider default.
const CHATGPT_FALLBACK_MODELS: &[(&str, &str, u64)] = &[
    ("gpt-6.2-sol", "GPT-6.2 Sol", 500_000),
    ("gpt-6.2-astra", "GPT-6.2 Astra", 272_000),
    ("gpt-6.1-terra", "GPT-6.1 Terra", 500_000),
    ("gpt-6.1-sol", "GPT-6.1 Sol", 272_000),
    ("gpt-6-astra", "GPT-6 Astra", 272_000),
    ("gpt-6-sol", "GPT-6 Sol", 272_000),
    ("gpt-6-luna", "GPT-6 Luna", 272_000),
    ("gpt-5.6-sol", "GPT-5.6 Sol", 272_000),
    ("gpt-5.6-terra", "GPT-5.6 Terra", 272_000),
    ("gpt-5.6-luna", "GPT-5.6 Luna", 272_000),
    ("gpt-5.5", "GPT-5.5", 272_000),
];
const CHATGPT_MAX_OUTPUT_TOKENS: u32 = 128_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ProviderProfile {
    pub(super) id: &'static str,
    pub(super) name: &'static str,
    pub(super) base_url: &'static str,
    pub(super) env_keys: &'static [&'static str],
    pub(super) api_format: ApiFormat,
    pub(super) credential_kind: CredentialKind,
    pub(super) auth: AuthRequirement,
    pub(super) cache_hints: ProviderCacheHintPolicy,
}

impl ProviderProfile {
    pub(super) fn base_spec(self) -> ProviderSpec {
        let models = fallback_models(self.id);
        let default_model = models
            .first()
            .map(|model| model.id.clone())
            .unwrap_or_default();
        ProviderSpec {
            id: self.id.to_string(),
            name: self.name.to_string(),
            base_url: self.base_url.to_string(),
            api_format: self.api_format,
            credential_kind: self.credential_kind,
            auth: self.auth,
            env_keys: self.env_keys.iter().map(|key| (*key).to_string()).collect(),
            headers: Vec::new(),
            cache_hints: self.cache_hints,
            cache_hints_configured: false,
            default_model,
            models: models.into(),
        }
    }
}

fn fallback_models(provider_id: &str) -> Vec<ModelSpec> {
    if provider_id != "chatgpt" {
        return Vec::new();
    }
    CHATGPT_FALLBACK_MODELS
        .iter()
        .map(|(id, name, context_window)| {
            let mut model = ModelSpec::new(*id);
            model.name = Some((*name).to_string());
            model.context_window = Some(*context_window);
            model.max_output_tokens = Some(CHATGPT_MAX_OUTPUT_TOKENS);
            model.capabilities.vision = true;
            model.capabilities.thinking = true;
            let max = (id.starts_with("gpt-5.6-")
                || id.starts_with("gpt-6-")
                || id.starts_with("gpt-6.1-")
                || id.starts_with("gpt-6.2-"))
            .then(|| ThinkingLevelValue::label("max"));
            model.thinking_level_map = Some(ThinkingLevelMap::new(
                None,
                None,
                Some(ThinkingLevelValue::label("low")),
                Some(ThinkingLevelValue::label("medium")),
                Some(ThinkingLevelValue::label("high")),
                Some(ThinkingLevelValue::label("xhigh")),
                max,
            ));
            model
        })
        .collect()
}

// Display order in /model: most active users first, with the two OpenAI providers kept together.
const PROFILES: &[ProviderProfile] = &[
    ProviderProfile {
        id: "chatgpt",
        name: "OpenAI (ChatGPT)",
        base_url: "https://chatgpt.com/backend-api",
        env_keys: &[],
        api_format: ApiFormat::ChatGptResponses,
        credential_kind: CredentialKind::OAuth,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::chatgpt_responses(),
    },
    ProviderProfile {
        id: "openai",
        name: "OpenAI (API)",
        base_url: "https://api.openai.com/v1",
        env_keys: &["OPENAI_API_KEY"],
        api_format: ApiFormat::OpenAiResponses,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::openai_api(),
    },
    ProviderProfile {
        id: "google",
        name: "Google",
        base_url: "https://generativelanguage.googleapis.com/v1beta",
        env_keys: &["GOOGLE_API_KEY", "GEMINI_API_KEY"],
        api_format: ApiFormat::GoogleGenerativeAi,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::disabled(),
    },
    ProviderProfile {
        id: "anthropic",
        name: "Anthropic",
        base_url: "https://api.anthropic.com",
        env_keys: &["ANTHROPIC_API_KEY", "ANTHROPIC_KEY"],
        api_format: ApiFormat::AnthropicMessages,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::anthropic_messages(),
    },
    ProviderProfile {
        id: "deepseek",
        name: "DeepSeek",
        base_url: "https://api.deepseek.com/v1",
        env_keys: &["DEEPSEEK_API_KEY"],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::disabled(),
    },
    ProviderProfile {
        id: "xai",
        name: "xAI",
        base_url: "https://api.x.ai/v1",
        env_keys: &["XAI_API_KEY"],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::disabled(),
    },
    ProviderProfile {
        id: "perplexity",
        name: "Perplexity",
        base_url: "https://api.perplexity.ai",
        env_keys: &["PERPLEXITY_API_KEY"],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::disabled(),
    },
    ProviderProfile {
        id: "openrouter",
        name: "OpenRouter",
        base_url: "https://openrouter.ai/api/v1",
        env_keys: &["OPENROUTER_API_KEY"],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::sticky_session(),
    },
    ProviderProfile {
        id: "ollama",
        name: "Ollama",
        base_url: "http://localhost:11434/v1",
        env_keys: &[],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::None,
        cache_hints: ProviderCacheHintPolicy::disabled(),
    },
    ProviderProfile {
        id: "groq",
        name: "Groq",
        base_url: "https://api.groq.com/openai/v1",
        env_keys: &["GROQ_API_KEY"],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::disabled(),
    },
    ProviderProfile {
        id: "mistral",
        name: "Mistral",
        base_url: "https://api.mistral.ai/v1",
        env_keys: &["MISTRAL_API_KEY"],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::disabled(),
    },
    ProviderProfile {
        id: "together",
        name: "Together",
        base_url: "https://api.together.xyz/v1",
        env_keys: &["TOGETHER_API_KEY"],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::disabled(),
    },
    ProviderProfile {
        id: "cerebras",
        name: "Cerebras",
        base_url: "https://api.cerebras.ai/v1",
        env_keys: &["CEREBRAS_API_KEY"],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::disabled(),
    },
    ProviderProfile {
        id: "fireworks",
        name: "Fireworks",
        base_url: "https://api.fireworks.ai/inference/v1",
        env_keys: &["FIREWORKS_API_KEY"],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::disabled(),
    },
    ProviderProfile {
        id: "cohere",
        name: "Cohere",
        base_url: "https://api.cohere.com/compatibility/v1",
        env_keys: &["COHERE_API_KEY", "CO_API_KEY"],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::disabled(),
    },
    ProviderProfile {
        id: "sambanova",
        name: "SambaNova",
        base_url: "https://api.sambanova.ai/v1",
        env_keys: &["SAMBANOVA_API_KEY"],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::disabled(),
    },
];

pub(super) const fn profiles() -> &'static [ProviderProfile] {
    PROFILES
}

pub(super) fn provider_specs_from_profiles() -> Vec<ProviderSpec> {
    profiles()
        .iter()
        .copied()
        .map(ProviderProfile::base_spec)
        .collect()
}
