// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::Provider;
use mimir_types::{MimirError, Result};

use super::{
    auth::{AuthStore, resolve_provider_auth},
    builder::{build_provider, build_transport},
    profiles::provider_specs_from_profiles,
    spec::{AuthRequirement, HeaderSpec, ModelRow, ModelSpec, ProviderSpec, ResolvedModel},
};

#[derive(Debug, Clone, PartialEq)]
pub struct ProviderRegistry {
    providers: Vec<ProviderSpec>,
}

impl ProviderRegistry {
    #[must_use]
    pub fn builtin() -> Self {
        Self {
            providers: provider_specs_from_profiles(),
        }
    }

    /// Configured built-ins keep their place; other providers follow in name order.
    #[must_use]
    pub fn with_configured<I>(configured: I) -> Self
    where
        I: IntoIterator<Item = ProviderSpec>,
    {
        let mut configured = configured.into_iter().collect::<Vec<_>>();
        configured
            .sort_by_cached_key(|provider| (provider.name.to_lowercase(), provider.id.clone()));
        let mut registry = Self::builtin();
        for provider in configured {
            registry.insert(provider);
        }
        registry
    }

    pub fn insert(&mut self, provider: ProviderSpec) {
        if let Some(existing) = self
            .providers
            .iter_mut()
            .find(|existing| existing.id == provider.id)
        {
            *existing = provider;
        } else {
            self.providers.push(provider);
        }
    }

    #[must_use]
    pub fn provider(&self, provider_id: &str) -> Option<&ProviderSpec> {
        self.providers
            .iter()
            .find(|provider| provider.id == provider_id)
    }

    #[must_use]
    pub fn providers(&self) -> &[ProviderSpec] {
        &self.providers
    }

    /// Never touches the network: the caller must check reachability.
    #[must_use]
    pub fn authenticated_providers(&self, auth: &AuthStore) -> Vec<&ProviderSpec> {
        self.providers
            .iter()
            .filter(|provider| resolve_provider_auth(provider, provider.api_format, auth).is_ok())
            .collect()
    }

    /// Probes unauthenticated providers synchronously: async callers must use a blocking thread.
    #[must_use]
    pub fn available_providers(&self, auth: &AuthStore) -> Vec<&ProviderSpec> {
        self.authenticated_providers(auth)
            .into_iter()
            .filter(|provider| provider.auth != AuthRequirement::None || provider.is_reachable())
            .collect()
    }

    #[must_use]
    pub fn model_rows(&self) -> Vec<ModelRow> {
        self.providers
            .iter()
            .flat_map(provider_model_rows)
            .collect()
    }

    #[must_use]
    pub fn authenticated_model_rows(&self, auth: &AuthStore) -> Vec<ModelRow> {
        self.authenticated_providers(auth)
            .into_iter()
            .flat_map(provider_model_rows)
            .collect()
    }

    #[must_use]
    pub fn available_model_rows(&self, auth: &AuthStore) -> Vec<ModelRow> {
        self.available_providers(auth)
            .into_iter()
            .flat_map(provider_model_rows)
            .collect()
    }

    pub fn resolve_model(
        &self,
        provider_id: &str,
        model_id: &str,
        auth: &AuthStore,
    ) -> Result<ResolvedModel> {
        let provider = self
            .provider(provider_id)
            .ok_or_else(|| MimirError::Config(format!("Unknown provider: '{provider_id}'")))?;
        let model_id = if model_id.trim().is_empty() {
            provider.default_model.as_str()
        } else {
            model_id
        };
        let model = provider.model(model_id).cloned().ok_or_else(|| {
            MimirError::Config(format!(
                "Unknown model: '{model_id}' for provider '{}'",
                provider.id
            ))
        })?;
        let api_format = model.api_format.unwrap_or(provider.api_format);
        let resolved_auth = resolve_provider_auth(provider, api_format, auth)?;
        let headers = merged_headers(&provider.headers, &model.headers);
        let cache_hints = provider.effective_cache_hints(api_format);
        Ok(ResolvedModel {
            provider_id: provider.id.clone(),
            model,
            api_format,
            base_url: provider.base_url.clone(),
            auth: resolved_auth,
            headers,
            cache_hints,
        })
    }

    pub fn build_provider(resolved: &ResolvedModel) -> Box<dyn Provider> {
        Box::new(build_provider(resolved))
    }

    /// For transport-only calls such as model listing, which strict catalog resolution would block.
    pub fn build_provider_for_listing(
        provider: &ProviderSpec,
        auth: &AuthStore,
    ) -> Result<Box<dyn Provider>> {
        let api_format = provider.api_format;
        let resolved_auth = resolve_provider_auth(provider, api_format, auth)?;
        let cache_hints = provider.effective_cache_hints(api_format);
        let resolved = ResolvedModel {
            provider_id: provider.id.clone(),
            model: ModelSpec::new(String::new()),
            api_format,
            base_url: provider.base_url.clone(),
            auth: resolved_auth,
            headers: provider.headers.clone(),
            cache_hints,
        };
        Ok(build_transport(&resolved))
    }
}

fn merged_headers(
    provider_headers: &[HeaderSpec],
    model_headers: &[HeaderSpec],
) -> Vec<HeaderSpec> {
    let mut headers = provider_headers.to_vec();
    for header in model_headers {
        headers.retain(|existing| !existing.name.eq_ignore_ascii_case(&header.name));
        headers.push(header.clone());
    }
    headers
}

fn provider_model_rows(provider: &ProviderSpec) -> Vec<ModelRow> {
    provider
        .models
        .iter()
        .map(|model| ModelRow {
            provider_id: provider.id.clone(),
            provider_name: provider.name.clone(),
            model_id: model.id.clone(),
            model_name: model.name.clone(),
            api_format: model.api_format.unwrap_or(provider.api_format),
            is_default: model.id == provider.default_model,
        })
        .collect()
}
