// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod cache_telemetry;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// `input_tokens` includes cached input; `output_tokens` excludes reasoning.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    #[serde(default)]
    pub reasoning_tokens: u64,
    #[serde(default)]
    pub cache_read_tokens: u64,
    #[serde(default)]
    pub cache_write_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub provider_usage: Value,
}

impl Usage {
    /// A raw positive count with a zero canonical count is treated as unknown.
    #[must_use]
    pub fn cache_read_reported(&self) -> bool {
        self.cache_read_tokens > 0 || cache_telemetry::from_value(&self.provider_usage)
    }

    /// Same policy as `cache_read_reported`, without allocating the provider's diagnostic payload.
    #[must_use]
    pub fn cache_read_reported_from_json(
        cache_read_tokens: u64,
        metadata: Option<&serde_json::value::RawValue>,
    ) -> bool {
        cache_read_tokens > 0 || metadata.is_some_and(cache_telemetry::from_json)
    }

    #[must_use]
    pub fn total(&self) -> u64 {
        if self.total_tokens > 0 {
            self.total_tokens
        } else {
            self.input_tokens
                .saturating_add(self.output_tokens)
                .saturating_add(self.reasoning_tokens)
        }
    }

    pub fn merge(&mut self, other: &Usage) {
        let cache_read_reported = self.cache_read_reported() || other.cache_read_reported();
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        self.reasoning_tokens = self.reasoning_tokens.saturating_add(other.reasoning_tokens);
        self.cache_read_tokens = self
            .cache_read_tokens
            .saturating_add(other.cache_read_tokens);
        self.cache_write_tokens = self
            .cache_write_tokens
            .saturating_add(other.cache_write_tokens);
        self.total_tokens = self
            .input_tokens
            .saturating_add(self.output_tokens)
            .saturating_add(self.reasoning_tokens);
        if self.provider_usage.is_null() {
            self.provider_usage = other.provider_usage.clone();
        } else if !other.provider_usage.is_null() {
            let mut providers = self.provider_usage.as_object().cloned().unwrap_or_default();
            providers.insert(
                "last_provider_usage".to_string(),
                other.provider_usage.clone(),
            );
            self.provider_usage = Value::Object(providers);
        }
        // Keep reported zeroes when later snapshots omit usage.
        if cache_read_reported {
            if !self.provider_usage.is_object() {
                self.provider_usage = Value::Object(serde_json::Map::default());
            }
            self.provider_usage["cache_read_tokens"] = self.cache_read_tokens.into();
        }
    }

    #[must_use]
    pub fn saturating_difference(&self, earlier: &Usage) -> Self {
        Self {
            input_tokens: self.input_tokens.saturating_sub(earlier.input_tokens),
            output_tokens: self.output_tokens.saturating_sub(earlier.output_tokens),
            reasoning_tokens: self
                .reasoning_tokens
                .saturating_sub(earlier.reasoning_tokens),
            cache_read_tokens: self
                .cache_read_tokens
                .saturating_sub(earlier.cache_read_tokens),
            cache_write_tokens: self
                .cache_write_tokens
                .saturating_sub(earlier.cache_write_tokens),
            total_tokens: self.total_tokens.saturating_sub(earlier.total_tokens),
            provider_usage: Value::Null,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_reporting_distinguishes_missing_zero_and_invalid_metadata() {
        for (metadata, expected) in [
            (serde_json::json!({}), false),
            (
                serde_json::json!({"openai": {"cached_tokens": null}}),
                false,
            ),
            (serde_json::json!({"openai": {"cached_tokens": "0"}}), false),
            (serde_json::json!({"openai": {"cached_tokens": 0}}), true),
            (serde_json::json!({"openai": {"cached_tokens": 75}}), false),
            (
                serde_json::json!({"openai": {"prompt_tokens_details": {"cached_tokens": 0}}}),
                true,
            ),
            (
                serde_json::json!({"openai": {"prompt_cache_hit_tokens": 0}}),
                true,
            ),
            (
                serde_json::json!({"openai": {"input_tokens_details": {"cached_tokens": 0}}}),
                true,
            ),
            (
                serde_json::json!({"anthropic": {"cache_read_input_tokens": 0}}),
                true,
            ),
            (
                serde_json::json!({"gemini": {"cachedContentTokenCount": 0}}),
                true,
            ),
        ] {
            let usage = Usage {
                provider_usage: metadata,
                ..Usage::default()
            };
            assert_eq!(usage.cache_read_reported(), expected);
            let restored: Usage =
                serde_json::from_str(&serde_json::to_string(&usage).unwrap()).unwrap();
            assert_eq!(restored.cache_read_reported(), expected);
            let raw = serde_json::value::to_raw_value(&usage.provider_usage).unwrap();
            assert_eq!(
                Usage::cache_read_reported_from_json(0, Some(&raw)),
                expected
            );
        }
    }
}
