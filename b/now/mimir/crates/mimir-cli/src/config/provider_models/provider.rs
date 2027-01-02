// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_provider::{
    ProviderCacheHintPolicy,
    registry::{ApiFormat, AuthRequirement, CredentialKind, ProviderSpec},
};
use serde_json::{Map, Value};

use super::model::{
    ModelParseContext, api_format_from_models_dev_npm, optional_string, parse_cache_hints,
    parse_headers, parse_models, parse_string_array, reject_unknown_fields,
};
use super::{CatalogSource, empty_provider, metadata::MetadataCatalog};

const API_FORMATS: &str = "anthropic-messages, openai-chat-completions, openai-responses, chatgpt-responses, google-generative-ai";
const CREDENTIAL_KINDS: &str = "api_key, oauth";

pub(super) fn parse_provider_spec(
    provider_id: &str,
    value: &Value,
    source: CatalogSource,
    base: Option<&ProviderSpec>,
    catalog: Option<&MetadataCatalog<'_>>,
) -> Result<ProviderSpec, String> {
    let provider = value
        .as_object()
        .ok_or_else(|| "provider must be a JSON object".to_string())?;
    if source == CatalogSource::LocalModelsJson {
        reject_unknown_fields(
            provider,
            &[
                "name",
                "baseUrl",
                "api",
                "auth",
                "credential",
                "env",
                "headers",
                "cacheHints",
                "defaultModel",
                "models",
            ],
            "provider",
        )?;
    }

    let mut spec = base.cloned().unwrap_or_else(|| empty_provider(provider_id));
    // Known names distinguish providers that share a vendor, so models.dev names only fill gaps.
    let keep_name =
        source == CatalogSource::ModelsDev && base.is_some_and(|base| base.id == provider_id);
    apply_provider_identity(provider_id, provider, keep_name, &mut spec);

    match source {
        CatalogSource::LocalModelsJson => apply_local_provider_fields(provider, &mut spec, base)?,
        CatalogSource::ModelsDev => apply_models_dev_provider_fields(provider, &mut spec, base)?,
    }

    if let Some(models) = parse_models(
        provider.get("models"),
        ModelParseContext {
            source,
            provider: &spec,
            preserve_native_transport: source == CatalogSource::ModelsDev && base.is_some(),
        },
        base,
        catalog,
    )? {
        spec.models = models;
    }
    if spec.models.is_empty() && source == CatalogSource::ModelsDev {
        return Err("models must contain at least one model".to_string());
    }

    normalize_default_model(provider, &mut spec);

    Ok(spec)
}

fn apply_provider_identity(
    provider_id: &str,
    provider: &Map<String, Value>,
    keep_name: bool,
    spec: &mut ProviderSpec,
) {
    spec.id = provider_id.to_string();
    if let Some(name) = optional_string(provider.get("name")).filter(|_| !keep_name) {
        spec.name = name;
    } else if spec.name.trim().is_empty() {
        spec.name = provider_id.to_string();
    }
}

fn normalize_default_model(provider: &Map<String, Value>, spec: &mut ProviderSpec) {
    if let Some(default_model) = optional_string(provider.get("defaultModel")) {
        spec.default_model = default_model;
    }
    // Discovery is composed later; a selected discovered model need not exist yet.
    if spec.default_model.trim().is_empty() && !spec.models.is_empty() {
        spec.default_model = spec
            .models
            .first()
            .map(|model| model.id.clone())
            .unwrap_or_default();
    }
}

fn apply_local_provider_fields(
    provider: &Map<String, Value>,
    spec: &mut ProviderSpec,
    base: Option<&ProviderSpec>,
) -> Result<(), String> {
    apply_local_base_url(provider, spec, base)?;
    apply_local_api_format(provider, spec, base)?;
    apply_local_auth_fields(provider, spec, base)?;
    apply_local_request_fields(provider, spec)?;

    if provider.get("credential").is_none() && base.is_none() {
        spec.credential_kind = default_credential_kind(spec.api_format);
    }
    Ok(())
}

fn apply_local_base_url(
    provider: &Map<String, Value>,
    spec: &mut ProviderSpec,
    base: Option<&ProviderSpec>,
) -> Result<(), String> {
    if let Some(base_url) = optional_string(provider.get("baseUrl")) {
        spec.base_url = base_url;
    } else if base.is_none() && spec.base_url.trim().is_empty() {
        return Err("baseUrl is required".to_string());
    }
    Ok(())
}

fn apply_local_api_format(
    provider: &Map<String, Value>,
    spec: &mut ProviderSpec,
    base: Option<&ProviderSpec>,
) -> Result<(), String> {
    if let Some(api) = provider.get("api") {
        let api_format = api
            .as_str()
            .and_then(ApiFormat::parse)
            .ok_or_else(|| format!("api must be one of: {API_FORMATS}"))?;
        if spec.api_format != api_format && provider.get("cacheHints").is_none() {
            spec.cache_hints = ProviderCacheHintPolicy::disabled();
            spec.cache_hints_configured = false;
        }
        spec.api_format = api_format;
    } else if base.is_none() {
        return Err(format!("api must be one of: {API_FORMATS}"));
    }
    Ok(())
}

fn apply_local_auth_fields(
    provider: &Map<String, Value>,
    spec: &mut ProviderSpec,
    base: Option<&ProviderSpec>,
) -> Result<(), String> {
    if let Some(auth) = provider.get("auth") {
        spec.auth = auth
            .as_str()
            .and_then(AuthRequirement::parse)
            .ok_or_else(|| "auth must be one of: required, optional, none".to_string())?;
    } else if base.is_none() {
        return Err("auth must be one of: required, optional, none".to_string());
    }
    if let Some(credential) = provider.get("credential") {
        spec.credential_kind = credential
            .as_str()
            .and_then(CredentialKind::parse)
            .ok_or_else(|| format!("credential must be one of: {CREDENTIAL_KINDS}"))?;
    }
    Ok(())
}

fn apply_local_request_fields(
    provider: &Map<String, Value>,
    spec: &mut ProviderSpec,
) -> Result<(), String> {
    if let Some(env) = provider.get("env") {
        spec.env_keys = parse_string_array(env, "env")?;
    }
    if let Some(headers) = provider.get("headers") {
        spec.headers = parse_headers(headers)?;
    }
    if let Some(cache_hints) = provider.get("cacheHints") {
        spec.cache_hints = parse_cache_hints(cache_hints)?;
        spec.cache_hints_configured = true;
    }
    Ok(())
}

fn apply_models_dev_provider_fields(
    provider: &Map<String, Value>,
    spec: &mut ProviderSpec,
    base: Option<&ProviderSpec>,
) -> Result<(), String> {
    let npm = provider
        .get("npm")
        .and_then(|value| optional_string(Some(value)));
    if let Some(base_url) = optional_string(provider.get("api")) {
        spec.base_url = base_url;
    } else if spec.base_url.trim().is_empty() {
        spec.base_url = match npm.as_deref() {
            Some("@ai-sdk/gateway") => "https://ai-gateway.vercel.sh/v1".to_string(),
            Some("venice-ai-sdk-provider") => "https://api.venice.ai/api/v1".to_string(),

            Some("@ai-sdk/vercel") => "https://api.v0.dev/v1".to_string(),
            _ => return Err("api URL is required".to_string()),
        };
    }
    if let Some(env) = provider.get("env") {
        spec.env_keys = parse_string_array(env, "env")?;
    }
    if base.is_none() {
        let npm =
            npm.ok_or_else(|| "unsupported models.dev transport: missing npm family".to_string())?;
        spec.api_format = api_format_from_models_dev_npm(&npm)
            .ok_or_else(|| format!("unsupported models.dev npm family '{npm}'"))?;
        spec.credential_kind = CredentialKind::ApiKey;
        spec.auth = if spec.env_keys.is_empty() {
            AuthRequirement::None
        } else {
            AuthRequirement::Required
        };
    }
    Ok(())
}

fn default_credential_kind(api_format: ApiFormat) -> CredentialKind {
    match api_format {
        ApiFormat::ChatGptResponses => CredentialKind::OAuth,
        ApiFormat::AnthropicMessages
        | ApiFormat::OpenAiChatCompletions
        | ApiFormat::OpenAiResponses
        | ApiFormat::GoogleGenerativeAi => CredentialKind::ApiKey,
    }
}
