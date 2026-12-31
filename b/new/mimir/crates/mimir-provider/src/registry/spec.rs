// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::{ProviderCacheHintPolicy, ProviderCapabilities};
use mimir_types::{MimirError, Result};
use std::{
    fmt::{self, Debug, Formatter},
    net::ToSocketAddrs,
    sync::Arc,
};

use super::auth::ResolvedAuth;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ApiFormat {
    AnthropicMessages,
    OpenAiChatCompletions,
    OpenAiResponses,
    /// Responses API through ChatGPT OAuth.
    ChatGptResponses,
    GoogleGenerativeAi,
}

/// Normalizes an OpenAI Chat Completions base URL to its `/v1` root. An
/// address without a scheme is plain HTTP when it names an IP or `localhost`.
///
/// # Errors
/// Returns a configuration error when `raw` is empty.
pub fn normalize_openai_chat_base_url(raw: &str) -> Result<String> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err(MimirError::Config("Base URL is required".to_string()));
    }

    let trimmed = trimmed.strip_suffix("/chat/completions").unwrap_or(trimmed);
    let scheme = if trimmed.contains("://") {
        ""
    } else {
        let authority = trimmed.split('/').next().unwrap_or(trimmed);
        let host = authority.split(':').next().unwrap_or(authority);
        let local = authority.starts_with('[')
            || host.eq_ignore_ascii_case("localhost")
            || host.parse::<std::net::Ipv4Addr>().is_ok();
        if local { "http://" } else { "https://" }
    };
    let root = if trimmed.ends_with("/v1") { "" } else { "/v1" };
    Ok(format!("{scheme}{trimmed}{root}"))
}

impl ApiFormat {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AnthropicMessages => "anthropic-messages",
            Self::OpenAiChatCompletions => "openai-chat-completions",
            Self::OpenAiResponses => "openai-responses",

            Self::ChatGptResponses => "chatgpt-responses",
            Self::GoogleGenerativeAi => "google-generative-ai",
        }
    }

    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim() {
            "anthropic-messages" => Some(Self::AnthropicMessages),
            "openai-chat-completions" => Some(Self::OpenAiChatCompletions),
            "openai-responses" => Some(Self::OpenAiResponses),

            "chatgpt-responses" => Some(Self::ChatGptResponses),
            "google-generative-ai" => Some(Self::GoogleGenerativeAi),
            _ => None,
        }
    }

    #[must_use]
    pub const fn default_cache_hint_policy(self) -> ProviderCacheHintPolicy {
        match self {
            Self::AnthropicMessages => ProviderCacheHintPolicy::anthropic_messages(),
            Self::OpenAiResponses => ProviderCacheHintPolicy::openai_responses(),
            Self::ChatGptResponses => ProviderCacheHintPolicy::chatgpt_responses(),
            Self::OpenAiChatCompletions | Self::GoogleGenerativeAi => {
                ProviderCacheHintPolicy::disabled()
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CredentialKind {
    ApiKey,
    OAuth,
}

impl CredentialKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ApiKey => "api_key",
            Self::OAuth => "oauth",
        }
    }

    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim() {
            "api_key" => Some(Self::ApiKey),
            "oauth" => Some(Self::OAuth),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AuthRequirement {
    Required,
    Optional,
    /// No credentials are sent.
    None,
}

impl AuthRequirement {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Required => "required",
            Self::Optional => "optional",
            Self::None => "none",
        }
    }

    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim() {
            "required" => Some(Self::Required),
            "optional" => Some(Self::Optional),
            "none" => Some(Self::None),
            _ => None,
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct HeaderSpec {
    pub name: String,
    pub value: String,
}

impl Debug for HeaderSpec {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("HeaderSpec")
            .field("name", &self.name)
            .field("value", &"(...)")
            .finish()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Off,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    /// Provider-native maximum reasoning above extra high.
    Max,
}

impl ReasoningEffort {
    const VALUES: [Self; 7] = [
        Self::Off,
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::XHigh,
        Self::Max,
    ];
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ThinkingLevelValue {
    Label(String),
    /// Serialized as a JSON number, never a string.
    Number(serde_json::Number),
    /// Token budget for an endpoint with a native budget encoding.
    Budget(u32),
}

impl ThinkingLevelValue {
    #[must_use]
    pub fn label(value: impl Into<String>) -> Self {
        Self::Label(value.into())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThinkingLevelMap {
    pub off: Option<ThinkingLevelValue>,
    pub minimal: Option<ThinkingLevelValue>,
    pub low: Option<ThinkingLevelValue>,
    pub medium: Option<ThinkingLevelValue>,
    pub high: Option<ThinkingLevelValue>,
    pub xhigh: Option<ThinkingLevelValue>,
    pub max: Option<ThinkingLevelValue>,
}

impl ThinkingLevelMap {
    #[must_use]
    pub fn new(
        off: Option<ThinkingLevelValue>,
        minimal: Option<ThinkingLevelValue>,
        low: Option<ThinkingLevelValue>,
        medium: Option<ThinkingLevelValue>,
        high: Option<ThinkingLevelValue>,
        xhigh: Option<ThinkingLevelValue>,
        max: Option<ThinkingLevelValue>,
    ) -> Self {
        Self {
            off,
            minimal,
            low,
            medium,
            high,
            xhigh,
            max,
        }
    }

    #[must_use]
    pub fn canonical() -> Self {
        Self::new(
            None,
            Some(ThinkingLevelValue::label("minimal")),
            Some(ThinkingLevelValue::label("low")),
            Some(ThinkingLevelValue::label("medium")),
            Some(ThinkingLevelValue::label("high")),
            Some(ThinkingLevelValue::label("xhigh")),
            None,
        )
    }

    #[must_use]
    pub fn from_effort_values<'value>(values: impl IntoIterator<Item = &'value str>) -> Self {
        let values = values
            .into_iter()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .collect::<Vec<_>>();
        Self::new(
            effort_value(&values, &["none", "off"]),
            effort_value(&values, &["minimal"]),
            effort_value(&values, &["low"]),
            effort_value(&values, &["medium"]),
            effort_value(&values, &["high"]),
            effort_value(&values, &["xhigh"]),
            effort_value(&values, &["max"]),
        )
    }

    #[must_use]
    pub fn map(&self, effort: ReasoningEffort) -> Option<serde_json::Value> {
        match self.configured_value(effort)? {
            ThinkingLevelValue::Label(label) => Some(serde_json::Value::String(label.clone())),
            ThinkingLevelValue::Number(number) => Some(serde_json::Value::Number(number.clone())),
            ThinkingLevelValue::Budget(_) => None,
        }
    }

    #[must_use]
    pub fn budget(&self, effort: ReasoningEffort) -> Option<u32> {
        match self.configured_value(effort)? {
            ThinkingLevelValue::Budget(tokens) => Some(*tokens),
            _ => None,
        }
    }

    /// Also false when a lower effort declares the same value.
    #[must_use]
    pub fn supports_effort(&self, effort: ReasoningEffort) -> bool {
        let Some(value) = self.configured_value(effort) else {
            return false;
        };
        !ReasoningEffort::VALUES
            .into_iter()
            .take_while(|candidate| *candidate != effort)
            .any(|candidate| self.configured_value(candidate) == Some(value))
    }

    fn configured_value(&self, effort: ReasoningEffort) -> Option<&ThinkingLevelValue> {
        match effort {
            ReasoningEffort::Off => self.off.as_ref(),
            ReasoningEffort::Minimal => self.minimal.as_ref(),
            ReasoningEffort::Low => self.low.as_ref(),
            ReasoningEffort::Medium => self.medium.as_ref(),
            ReasoningEffort::High => self.high.as_ref(),
            ReasoningEffort::XHigh => self.xhigh.as_ref(),
            ReasoningEffort::Max => self.max.as_ref(),
        }
    }
}

fn effort_value(values: &[&str], candidates: &[&str]) -> Option<ThinkingLevelValue> {
    candidates
        .iter()
        .find(|candidate| {
            values
                .iter()
                .any(|value| value.eq_ignore_ascii_case(candidate))
        })
        .map(|candidate| ThinkingLevelValue::label(*candidate))
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelSpec {
    pub id: String,
    pub name: Option<String>,
    /// Upstream model ID when this row is a catalog alias.
    pub api_model_id: Option<String>,
    pub catalog_model_id: Option<String>,
    pub api_format: Option<ApiFormat>,
    pub context_window: Option<u64>,
    /// Whether the running server reported this window itself.
    pub context_window_measured: bool,
    /// Maximum output tokens.
    pub max_output_tokens: Option<u32>,
    pub input_modalities: Option<Vec<String>>,
    pub capabilities: ProviderCapabilities,
    pub thinking_level_map: Option<ThinkingLevelMap>,
    pub thinking_toggle: bool,
    pub preserve_thinking_default: Option<bool>,
    pub headers: Vec<HeaderSpec>,
    pub body_params: serde_json::Map<String, serde_json::Value>,
}

impl ModelSpec {
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            name: None,
            api_model_id: None,
            catalog_model_id: None,
            api_format: None,
            context_window: None,
            context_window_measured: false,
            max_output_tokens: None,
            input_modalities: None,
            capabilities: ProviderCapabilities {
                streaming: true,
                tool_use: true,
                vision: false,
                thinking: false,
                system_prompt: true,
                caching: false,
            },
            thinking_level_map: None,
            thinking_toggle: false,
            preserve_thinking_default: None,
            headers: Vec::new(),
            body_params: serde_json::Map::new(),
        }
    }

    #[must_use]
    pub fn supports_image_input(&self) -> bool {
        self.capabilities.vision
    }

    #[must_use]
    pub const fn max_output_tokens(&self) -> Option<u32> {
        self.max_output_tokens
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProviderSpec {
    pub id: String,
    pub name: String,
    pub base_url: String,
    pub api_format: ApiFormat,
    pub credential_kind: CredentialKind,

    pub auth: AuthRequirement,
    pub env_keys: Vec<String>,
    pub headers: Vec<HeaderSpec>,
    pub cache_hints: ProviderCacheHintPolicy,
    /// User-configured `cache_hints` must not follow API overrides.
    pub cache_hints_configured: bool,
    pub default_model: String,
    /// Shared because settings snapshots clone providers; mutate with `Arc::make_mut`.
    pub models: Arc<Vec<ModelSpec>>,
}

impl ProviderSpec {
    #[must_use]
    pub fn api_key_from_env(&self) -> Option<String> {
        self.env_keys
            .iter()
            .filter(|key| !mimir_types::is_host_private_environment_key(key))
            .find_map(|key| {
                std::env::var(key)
                    .ok()
                    .map(|value| value.trim().to_string())
                    .filter(|value| !value.is_empty())
            })
    }

    #[must_use]
    pub const fn requires_auth(&self) -> bool {
        matches!(self.auth, AuthRequirement::Required)
    }

    /// Whether this provider can be probed without credentials.
    #[must_use]
    pub fn is_reachable(&self) -> bool {
        if self.auth != AuthRequirement::None {
            return true;
        }
        let Some(host_port) = extract_host_port(&self.base_url) else {
            return false;
        };
        let addrs: Vec<std::net::SocketAddr> = match host_port.to_socket_addrs() {
            Ok(it) => it.collect(),
            Err(_) => return false,
        };
        addrs.into_iter().any(|addr| {
            std::net::TcpStream::connect_timeout(&addr, std::time::Duration::from_millis(200))
                .is_ok()
        })
    }

    #[must_use]
    pub fn model(&self, model: &str) -> Option<&ModelSpec> {
        let model = self.canonical_model_id(model);
        self.models.iter().find(|entry| entry.id == model)
    }

    #[must_use]
    pub fn context_window(&self, model: &str) -> Option<u64> {
        self.model(model).and_then(|model| model.context_window)
    }

    #[must_use]
    pub fn effective_cache_hints(&self, api_format: ApiFormat) -> ProviderCacheHintPolicy {
        if self.cache_hints_configured
            || (self.cache_hints.enabled && api_format == self.api_format)
        {
            self.cache_hints
        } else {
            api_format.default_cache_hint_policy()
        }
    }

    fn canonical_model_id<'model>(&self, model: &'model str) -> &'model str {
        let Some((provider, model_id)) = model.split_once('/') else {
            return model;
        };
        if provider == self.id { model_id } else { model }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedModel {
    pub provider_id: String,
    pub model: ModelSpec,
    pub api_format: ApiFormat,
    pub base_url: String,
    pub auth: ResolvedAuth,
    pub headers: Vec<HeaderSpec>,
    pub cache_hints: ProviderCacheHintPolicy,
}

impl ResolvedModel {
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model.id
    }

    #[must_use]
    pub fn api_model_id(&self) -> &str {
        self.model
            .api_model_id
            .as_deref()
            .unwrap_or(self.model.id.as_str())
    }

    #[must_use]
    pub fn provider_id(&self) -> &str {
        &self.provider_id
    }

    #[must_use]
    pub const fn capabilities(&self) -> ProviderCapabilities {
        self.model.capabilities
    }

    #[must_use]
    pub const fn context_window(&self) -> Option<u64> {
        self.model.context_window
    }

    #[must_use]
    pub const fn max_output_tokens(&self) -> Option<u32> {
        self.model.max_output_tokens
    }

    #[must_use]
    pub fn supports_image_input(&self) -> bool {
        self.model.supports_image_input()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelRow {
    pub provider_id: String,
    pub provider_name: String,
    pub model_id: String,
    pub model_name: Option<String>,
    pub api_format: ApiFormat,
    pub is_default: bool,
}

fn extract_host_port(api_base: &str) -> Option<String> {
    let trimmed = api_base
        .trim_start_matches("https://")
        .trim_start_matches("http://");
    let authority = trimmed.split('/').next()?;
    if authority.contains(':') {
        Some(authority.to_string())
    } else {
        let port = if api_base.starts_with("https://") {
            443
        } else {
            80
        };
        Some(format!("{authority}:{port}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_typed_address_becomes_the_v1_root() {
        for (typed, root) in [
            ("127.0.0.1:8080", "http://127.0.0.1:8080/v1"),
            ("localhost:8888/", "http://localhost:8888/v1"),
            ("[::1]:8080", "http://[::1]:8080/v1"),
            ("api.example.com", "https://api.example.com/v1"),
            (
                "http://127.0.0.1:8080/v1/chat/completions",
                "http://127.0.0.1:8080/v1",
            ),
            ("https://api.example.com/v1/", "https://api.example.com/v1"),
        ] {
            assert_eq!(normalize_openai_chat_base_url(typed).unwrap(), root);
        }
    }
}
