// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_provider::{
    ProviderCacheHintPolicy, ProviderCapabilities,
    registry::{
        ApiFormat, HeaderSpec, ModelSpec, ProviderSpec, ThinkingLevelMap, ThinkingLevelValue,
    },
};
use serde_json::{Map, Value};
use std::sync::Arc;

use super::{CatalogSource, metadata::MetadataCatalog};

const API_FORMATS: &str = "anthropic-messages, openai-chat-completions, openai-responses, chatgpt-responses, google-generative-ai";

#[derive(Clone, Copy)]
pub(super) struct ModelParseContext<'provider> {
    pub(super) source: CatalogSource,
    pub(super) provider: &'provider ProviderSpec,
    pub(super) preserve_native_transport: bool,
}

pub(super) fn parse_models(
    value: Option<&Value>,
    context: ModelParseContext,
    base_provider: Option<&ProviderSpec>,
    catalog: Option<&MetadataCatalog<'_>>,
) -> Result<Option<Arc<Vec<ModelSpec>>>, String> {
    let models = value
        .map(|value| {
            value
                .as_object()
                .ok_or_else(|| "models must be an object keyed by model id".to_string())
        })
        .transpose()?;
    if models.is_none() && context.source == CatalogSource::ModelsDev {
        return Ok(None);
    }
    let mut merged = context.provider.models.clone();
    if context.source == CatalogSource::LocalModelsJson
        && base_provider.is_some_and(|base| {
            base.base_url != context.provider.base_url
                || base.api_format != context.provider.api_format
        })
    {
        // Provider URL/API changes invalidate inherited metadata even when `models` is absent.
        for model in Arc::make_mut(&mut merged) {
            *model = super::metadata::local_model_base(
                context.provider,
                Some((base_provider.unwrap_or(context.provider), model)),
                &model.id,
                &Value::Null,
                catalog,
            )?
            .unwrap_or_else(|| ModelSpec::new(&model.id));
        }
    }
    let mut entries = models.into_iter().flatten().collect::<Vec<_>>();
    if context.source == CatalogSource::ModelsDev {
        entries.sort_by(|(_, left), (_, right)| release_date(right).cmp(&release_date(left)));
    }
    for (model_id, model_value) in entries {
        let model_id = model_id.trim();
        if model_id.is_empty() {
            return Err("models must not contain an empty model id".to_string());
        }
        let base = if context.source == CatalogSource::LocalModelsJson {
            let previous = find_model(&context.provider.models, model_id)
                .map(|model| (base_provider.unwrap_or(context.provider), model));
            super::metadata::local_model_base(
                context.provider,
                previous,
                model_id,
                model_value,
                catalog,
            )?
        } else {
            find_model(&merged, model_id).cloned().or(catalog
                .map(|catalog| {
                    catalog.resolve(context.provider, model_id, model_value, false, None)
                })
                .transpose()?
                .flatten())
        };
        let parsed = parse_model_spec(model_id, model_value, context, base.as_ref())?;
        upsert_model(Arc::make_mut(&mut merged), parsed.clone());
        if context.source == CatalogSource::ModelsDev {
            for mode in parse_models_dev_modes(model_id, model_value, &parsed)? {
                upsert_model(Arc::make_mut(&mut merged), mode);
            }
        }
    }
    Ok(Some(merged))
}

/// ISO 8601 date, so text order is date order.
fn release_date(model: &Value) -> Option<&str> {
    model.get("release_date").and_then(Value::as_str)
}

fn find_model<'model>(models: &'model [ModelSpec], model_id: &str) -> Option<&'model ModelSpec> {
    models.iter().find(|model| model.id == model_id)
}

fn upsert_model(models: &mut Vec<ModelSpec>, model: ModelSpec) {
    if let Some(existing) = models.iter_mut().find(|existing| existing.id == model.id) {
        *existing = model;
    } else {
        models.push(model);
    }
}

pub(super) fn parse_model_spec(
    model_id: &str,
    value: &Value,
    context: ModelParseContext,
    base: Option<&ModelSpec>,
) -> Result<ModelSpec, String> {
    let model = validated_model_object(model_id, value, context.source)?;
    let mut spec = base.cloned().unwrap_or_else(|| {
        let mut spec = ModelSpec::new(model_id);
        spec.capabilities.tool_use = context.source == CatalogSource::LocalModelsJson;
        spec
    });
    spec.id = model_id.to_string();

    apply_model_identity(&mut spec, model);
    apply_explicit_model_api(
        &mut spec,
        model,
        context.source,
        context.preserve_native_transport,
    )?;
    apply_models_dev_transport(
        &mut spec,
        model,
        context.source,
        context.preserve_native_transport,
    )?;
    apply_model_limits(&mut spec, model)?;
    apply_model_input_and_request_fields(&mut spec, model, context.source)?;

    let effective_api_format = spec.api_format.unwrap_or(context.provider.api_format);
    let cache_hints = context.provider.effective_cache_hints(effective_api_format);
    apply_model_capabilities(
        &mut spec,
        model,
        context.source,
        cache_hints,
        effective_api_format,
    )?;
    Ok(spec)
}

fn validated_model_object<'value>(
    model_id: &str,
    value: &'value Value,
    source: CatalogSource,
) -> Result<&'value Map<String, Value>, String> {
    let model = value
        .as_object()
        .ok_or_else(|| format!("model '{model_id}' must be a JSON object"))?;
    if source == CatalogSource::LocalModelsJson {
        reject_unknown_fields(
            model,
            &[
                "name",
                "apiModel",
                "catalogModel",
                "api",
                "limit",
                "input",
                "reasoning",
                "reasoningOptions",
                "thinkingLevelMap",
                "toolCall",
                "headers",
                "bodyParams",
            ],
            "model",
        )?;
    }
    Ok(model)
}

fn apply_model_identity(spec: &mut ModelSpec, model: &Map<String, Value>) {
    if let Some(name) = optional_string(model.get("name")) {
        spec.name = Some(name);
    }
    if let Some(api_model) = optional_string(model.get("apiModel")) {
        spec.api_model_id = Some(api_model);
    }
}

fn apply_explicit_model_api(
    spec: &mut ModelSpec,
    model: &Map<String, Value>,
    source: CatalogSource,
    preserve_native_transport: bool,
) -> Result<(), String> {
    if let Some(api_format) = parse_model_api(model.get("api"), source)?
        && !preserve_native_transport
    {
        spec.api_format = Some(api_format);
    }
    Ok(())
}

fn apply_models_dev_transport(
    spec: &mut ModelSpec,
    model: &Map<String, Value>,
    source: CatalogSource,
    preserve_native_transport: bool,
) -> Result<(), String> {
    if source != CatalogSource::ModelsDev {
        return Ok(());
    }
    let npm = model
        .get("provider")
        .and_then(Value::as_object)
        .and_then(|provider| provider.get("npm"))
        .and_then(|value| optional_string(Some(value)));
    let Some(npm) = npm else {
        return Ok(());
    };
    let api_format = api_format_from_models_dev_npm(&npm)
        .ok_or_else(|| format!("unsupported models.dev npm family '{npm}'"))?;
    if !preserve_native_transport {
        spec.api_format = Some(api_format);
    }
    Ok(())
}

fn apply_model_limits(spec: &mut ModelSpec, model: &Map<String, Value>) -> Result<(), String> {
    let Some(limit) = model.get("limit") else {
        return Ok(());
    };
    let limit = parse_limit(limit)?;
    if let Some(context_window) = limit.context_window {
        spec.context_window = Some(context_window);
    }
    if let Some(max_output_tokens) = limit.max_output_tokens {
        spec.max_output_tokens = Some(max_output_tokens);
    }
    Ok(())
}

fn apply_model_input_and_request_fields(
    spec: &mut ModelSpec,
    model: &Map<String, Value>,
    source: CatalogSource,
) -> Result<(), String> {
    if let Some(input) = model_input_value(model, source) {
        spec.capabilities.vision = input_supports_images(input, source)?;
        spec.input_modalities = Some(parse_string_array(input, "input")?);
    }
    if let Some(body_params) = model.get("bodyParams") {
        spec.body_params = parse_body_params(body_params)?;
    }
    if let Some(headers) = model.get("headers") {
        spec.headers = parse_headers(headers)?;
    }
    Ok(())
}

fn apply_model_capabilities(
    spec: &mut ModelSpec,
    model: &Map<String, Value>,
    source: CatalogSource,
    cache_hints: ProviderCacheHintPolicy,
    api_format: ApiFormat,
) -> Result<(), String> {
    let reasoning_field = model.get("reasoning").and_then(Value::as_bool);
    let reasoning = reasoning_field.unwrap_or(spec.capabilities.thinking);
    let tool_call = model_tool_call(model, source).unwrap_or(spec.capabilities.tool_use);
    let reasoning_options_value = model_reasoning_options(model, source);
    let parsed_reasoning = parse_reasoning_options(reasoning_options_value, source, api_format)?;
    let explicit_map_present =
        source == CatalogSource::LocalModelsJson && model.contains_key("thinkingLevelMap");
    let explicit_map = if explicit_map_present {
        let map = parse_thinking_level_map(model.get("thinkingLevelMap"))?;
        if !matches!(
            api_format,
            ApiFormat::AnthropicMessages | ApiFormat::GoogleGenerativeAi
        ) && map.as_ref().is_some_and(map_has_budgets)
        {
            return Err(
                "thinkingLevelMap budgetTokens requires anthropic-messages or google-generative-ai"
                    .into(),
            );
        }
        map
    } else {
        None
    };

    spec.thinking_toggle = if reasoning_options_value.is_some() {
        reasoning && parsed_reasoning.toggle
    } else {
        reasoning && spec.thinking_toggle
    };
    spec.thinking_level_map = if reasoning {
        if explicit_map_present {
            explicit_map
        } else if parsed_reasoning.level_map.is_some() {
            parsed_reasoning.level_map
        } else if reasoning_options_value.is_some() {
            None
        } else {
            spec.thinking_level_map.clone()
        }
    } else {
        None
    };
    spec.capabilities = ProviderCapabilities {
        streaming: true,
        tool_use: tool_call,
        vision: spec.capabilities.vision,
        thinking: reasoning,
        system_prompt: true,
        caching: cache_hints.enabled,
    };
    Ok(())
}

pub(super) fn api_format_from_models_dev_npm(npm: &str) -> Option<ApiFormat> {
    match npm.trim() {
        "@ai-sdk/anthropic" | "@ai-sdk/google-vertex/anthropic" => {
            Some(ApiFormat::AnthropicMessages)
        }
        "@ai-sdk/google" | "@ai-sdk/google-vertex" => Some(ApiFormat::GoogleGenerativeAi),
        "@ai-sdk/openai"
        | "@ai-sdk/openai-compatible"
        | "@ai-sdk/gateway"
        | "venice-ai-sdk-provider"
        | "@ai-sdk/vercel"
        | "@ai-sdk/xai"
        | "@ai-sdk/groq"
        | "@ai-sdk/mistral"
        | "@openrouter/ai-sdk-provider"
        | "@llmgateway/ai-sdk-provider" => Some(ApiFormat::OpenAiChatCompletions),
        _ => None,
    }
}

fn parse_models_dev_modes(
    model_id: &str,
    value: &Value,
    base: &ModelSpec,
) -> Result<Vec<ModelSpec>, String> {
    let Some(modes) = value
        .pointer("/experimental/modes")
        .and_then(Value::as_object)
    else {
        return Ok(Vec::new());
    };

    let mut parsed = Vec::new();
    for (mode_key, mode_value) in modes {
        let mode_key = mode_key.trim();
        if mode_key.is_empty() {
            return Err(format!(
                "model '{model_id}' has an empty experimental mode id"
            ));
        }
        let mode = mode_value.as_object().ok_or_else(|| {
            format!("model '{model_id}' experimental mode '{mode_key}' must be an object")
        })?;
        let mut spec = base.clone();
        spec.id = format!("{model_id}-{mode_key}");
        spec.name = Some(mode_model_name(base, mode_key));
        spec.api_model_id = Some(model_id.to_string());

        if let Some(provider) = mode.get("provider").and_then(Value::as_object) {
            if let Some(body) = provider.get("body") {
                merge_body_params(&mut spec.body_params, parse_body_params(body)?);
            }
            if let Some(headers) = provider.get("headers") {
                merge_headers(&mut spec.headers, parse_headers(headers)?);
            }
        }
        parsed.push(spec);
    }
    Ok(parsed)
}

fn mode_model_name(base: &ModelSpec, mode_id: &str) -> String {
    let base_name = base.name.as_deref().unwrap_or(base.id.as_str());
    format!("{base_name} {}", title_mode(mode_id))
}

fn title_mode(mode_id: &str) -> String {
    mode_id
        .split(['-', '_'])
        .filter(|part| !part.is_empty())
        .map(title_word)
        .collect::<Vec<_>>()
        .join(" ")
}

fn title_word(word: &str) -> String {
    let mut chars = word.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut title = first.to_uppercase().collect::<String>();
    title.push_str(chars.as_str());
    title
}

fn merge_body_params(target: &mut Map<String, Value>, incoming: Map<String, Value>) {
    target.extend(incoming);
}

fn merge_headers(target: &mut Vec<HeaderSpec>, incoming: Vec<HeaderSpec>) {
    for header in incoming {
        target.retain(|existing| !existing.name.eq_ignore_ascii_case(&header.name));
        target.push(header);
    }
}

pub(super) fn parse_model_api(
    value: Option<&Value>,
    source: CatalogSource,
) -> Result<Option<ApiFormat>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(api) = value.as_str() else {
        return Err(format!("api must be one of: {API_FORMATS}"));
    };
    match ApiFormat::parse(api) {
        Some(format) => Ok(Some(format)),
        None if source == CatalogSource::ModelsDev => {
            Err(format!("unsupported models.dev api family '{api}'"))
        }
        None => Err(format!("api must be one of: {API_FORMATS}")),
    }
}

fn model_input_value(model: &Map<String, Value>, source: CatalogSource) -> Option<&Value> {
    match source {
        CatalogSource::LocalModelsJson => model.get("input"),
        CatalogSource::ModelsDev => model.get("modalities").and_then(|value| value.get("input")),
    }
}

fn model_tool_call(model: &Map<String, Value>, source: CatalogSource) -> Option<bool> {
    match source {
        CatalogSource::LocalModelsJson => model.get("toolCall"),
        CatalogSource::ModelsDev => model.get("tool_call"),
    }
    .and_then(Value::as_bool)
}

fn model_reasoning_options(model: &Map<String, Value>, source: CatalogSource) -> Option<&Value> {
    match source {
        CatalogSource::LocalModelsJson => model.get("reasoningOptions"),
        CatalogSource::ModelsDev => model.get("reasoning_options"),
    }
}

pub(super) fn reject_unknown_fields(
    object: &Map<String, Value>,
    allowed: &[&str],
    label: &str,
) -> Result<(), String> {
    let unknown = object
        .keys()
        .find(|key| !allowed.contains(&key.as_str()))
        .map(String::as_str);
    if let Some(field) = unknown {
        Err(format!("unsupported {label} field '{field}'"))
    } else {
        Ok(())
    }
}

pub(super) fn optional_string(value: Option<&Value>) -> Option<String> {
    value
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

pub(super) fn parse_string_array(value: &Value, label: &str) -> Result<Vec<String>, String> {
    let values = value
        .as_array()
        .ok_or_else(|| format!("{label} must be an array"))?;
    values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            value
                .as_str()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_string)
                .ok_or_else(|| format!("{label}[{index}] must be a non-empty string"))
        })
        .collect()
}

pub(super) fn parse_headers(value: &Value) -> Result<Vec<HeaderSpec>, String> {
    let headers = value
        .as_object()
        .ok_or_else(|| "headers must be an object".to_string())?;
    headers
        .iter()
        .map(|(name, value)| {
            let name = name.trim();
            if name.is_empty() {
                return Err("headers must not contain empty names".to_string());
            }
            let value = value
                .as_str()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| format!("header '{name}' must be a non-empty string"))?;
            Ok(HeaderSpec {
                name: name.to_string(),
                value: value.to_string(),
            })
        })
        .collect()
}

fn parse_body_params(value: &Value) -> Result<Map<String, Value>, String> {
    let params = value
        .as_object()
        .ok_or_else(|| "bodyParams must be an object".to_string())?;
    if params.keys().any(|key| key.trim().is_empty()) {
        return Err("bodyParams must not contain empty keys".to_string());
    }
    Ok(params.clone())
}

pub(super) fn parse_cache_hints(value: &Value) -> Result<ProviderCacheHintPolicy, String> {
    let hints = value
        .as_object()
        .ok_or_else(|| "cacheHints must be an object".to_string())?;
    reject_unknown_fields(
        hints,
        &[
            "enabled",
            "promptCacheKey",
            "sessionId",
            "systemCacheControl",
            "localCachePrompt",
            "promptCacheBreakpoint",
        ],
        "cacheHints",
    )?;
    let enabled = hints
        .get("enabled")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    Ok(ProviderCacheHintPolicy {
        enabled,
        prompt_cache_key: enabled
            && hints
                .get("promptCacheKey")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        session_id: enabled
            && hints
                .get("sessionId")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        system_cache_control: enabled
            && hints
                .get("systemCacheControl")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        local_cache_prompt: enabled
            && hints
                .get("localCachePrompt")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        prompt_cache_breakpoint: enabled
            && hints
                .get("promptCacheBreakpoint")
                .and_then(Value::as_bool)
                .unwrap_or(false),
    })
}

#[derive(Debug, Default)]
struct ParsedLimit {
    context_window: Option<u64>,
    max_output_tokens: Option<u32>,
}

fn parse_limit(value: &Value) -> Result<ParsedLimit, String> {
    let limit = value
        .as_object()
        .ok_or_else(|| "limit must be an object".to_string())?;
    let context_window = optional_u64_field(limit, "context", "limit.context")?;
    let max_output_tokens = optional_u64_field(limit, "output", "limit.output")?
        .map(u32::try_from)
        .transpose()
        .map_err(|_| "limit.output must fit in u32".to_string())?;
    Ok(ParsedLimit {
        context_window,
        max_output_tokens,
    })
}

fn optional_u64_field(
    object: &Map<String, Value>,
    field: &str,
    label: &str,
) -> Result<Option<u64>, String> {
    let Some(value) = object.get(field) else {
        return Ok(None);
    };
    value
        .as_u64()
        .map(Some)
        .ok_or_else(|| format!("{label} must be an unsigned integer"))
}

fn input_supports_images(value: &Value, source: CatalogSource) -> Result<bool, String> {
    let values = value
        .as_array()
        .ok_or_else(|| "input must be an array".to_string())?;
    let mut supports_images = false;
    for (index, value) in values.iter().enumerate() {
        let Some(raw) = value.as_str() else {
            return Err(format!("input[{index}] has unsupported modality"));
        };
        match raw.trim() {
            "image" => supports_images = true,
            "text" | "audio" | "video" | "pdf" => {}
            _ if source == CatalogSource::ModelsDev => {}
            _ => return Err(format!("input[{index}] has unsupported modality")),
        }
    }
    Ok(supports_images)
}

#[derive(Debug, Default)]
struct ParsedReasoningOptions {
    level_map: Option<ThinkingLevelMap>,
    toggle: bool,
}

fn parse_reasoning_options(
    value: Option<&Value>,
    source: CatalogSource,
    api_format: ApiFormat,
) -> Result<ParsedReasoningOptions, String> {
    let Some(value) = value else {
        return Ok(ParsedReasoningOptions::default());
    };
    let options = value
        .as_array()
        .ok_or_else(|| "reasoningOptions must be an array".to_string())?;
    let mut parsed = ParsedReasoningOptions::default();
    let mut budget_map = None;
    for (index, option) in options.iter().enumerate() {
        let option = option
            .as_object()
            .ok_or_else(|| format!("reasoningOptions[{index}] must be an object"))?;
        if source == CatalogSource::LocalModelsJson {
            reject_unknown_fields(
                option,
                &["type", "values", "min", "max"],
                "reasoningOptions entry",
            )?;
        }
        let option_type = option
            .get("type")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| format!("reasoningOptions[{index}].type is required"))?;
        match option_type {
            "effort" => {
                let values = option
                    .get("values")
                    .ok_or_else(|| format!("reasoningOptions[{index}].values is required"))?;
                let values = parse_reasoning_effort_values(
                    values,
                    &format!("reasoningOptions[{index}].values"),
                    source,
                )?;
                parsed.level_map = Some(ThinkingLevelMap::from_effort_values(
                    values.iter().map(String::as_str),
                ));
            }
            "toggle" => {
                if matches!(
                    api_format,
                    ApiFormat::OpenAiChatCompletions
                        | ApiFormat::AnthropicMessages
                        | ApiFormat::GoogleGenerativeAi
                ) {
                    parsed.toggle = true;
                } else if source == CatalogSource::LocalModelsJson {
                    return Err(
                        "toggle is not supported by Responses APIs; declare effort values instead"
                            .into(),
                    );
                }
            }
            "budget_tokens" => {
                if matches!(
                    api_format,
                    ApiFormat::AnthropicMessages | ApiFormat::GoogleGenerativeAi
                ) {
                    let min = optional_u64_field(option, "min", "reasoningOptions.min")?
                        .map(u32::try_from)
                        .transpose()
                        .map_err(|_| "reasoningOptions.min must fit in u32".to_string())?;
                    let max = optional_u64_field(option, "max", "reasoningOptions.max")?
                        .map(u32::try_from)
                        .transpose()
                        .map_err(|_| "reasoningOptions.max must fit in u32".to_string())?;
                    if min.zip(max).is_some_and(|(min, max)| min > max) {
                        return Err("reasoningOptions.min must not exceed max".into());
                    }
                    budget_map = Some(native_budget_map(min, max, api_format));
                } else if source == CatalogSource::LocalModelsJson {
                    return Err("budget_tokens requires anthropic-messages or google-generative-ai; other endpoint encodings must use bodyParams".into());
                }
            }
            _ => {}
        }
    }
    if parsed.level_map.is_none() {
        parsed.level_map = budget_map;
    }
    Ok(parsed)
}

fn parse_reasoning_effort_values(
    value: &Value,
    label: &str,
    source: CatalogSource,
) -> Result<Vec<String>, String> {
    if source == CatalogSource::LocalModelsJson {
        return parse_string_array(value, label);
    }
    let values = value
        .as_array()
        .ok_or_else(|| format!("{label} must be an array"))?;
    Ok(values
        .iter()
        .filter_map(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .collect())
}

fn parse_thinking_level_map(value: Option<&Value>) -> Result<Option<ThinkingLevelMap>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    let map = value
        .as_object()
        .ok_or_else(|| "thinkingLevelMap must be an object".to_string())?;
    reject_unknown_fields(
        map,
        &["off", "minimal", "low", "medium", "high", "xhigh", "max"],
        "thinkingLevelMap",
    )?;
    Ok(Some(ThinkingLevelMap::new(
        parse_thinking_level_value(map.get("off"), "thinkingLevelMap.off")?,
        parse_thinking_level_value(map.get("minimal"), "thinkingLevelMap.minimal")?,
        parse_thinking_level_value(map.get("low"), "thinkingLevelMap.low")?,
        parse_thinking_level_value(map.get("medium"), "thinkingLevelMap.medium")?,
        parse_thinking_level_value(map.get("high"), "thinkingLevelMap.high")?,
        parse_thinking_level_value(map.get("xhigh"), "thinkingLevelMap.xhigh")?,
        parse_thinking_level_value(map.get("max"), "thinkingLevelMap.max")?,
    )))
}

fn parse_thinking_level_value(
    value: Option<&Value>,
    label: &str,
) -> Result<Option<ThinkingLevelValue>, String> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) if !value.trim().is_empty() => {
            Ok(Some(ThinkingLevelValue::label(value.trim())))
        }
        Some(Value::Number(value)) => Ok(Some(ThinkingLevelValue::Number(value.clone()))),
        Some(Value::Object(value)) => {
            reject_unknown_fields(value, &["budgetTokens"], label)?;
            let tokens = value
                .get("budgetTokens")
                .and_then(Value::as_u64)
                .and_then(|value| u32::try_from(value).ok())
                .ok_or_else(|| format!("{label}.budgetTokens must fit in u32"))?;
            Ok(Some(ThinkingLevelValue::Budget(tokens)))
        }
        Some(_) => Err(format!(
            "{label} must be a string, number, budgetTokens object, or null"
        )),
    }
}

fn native_budget_map(min: Option<u32>, max: Option<u32>, api: ApiFormat) -> ThinkingLevelMap {
    let floor = min
        .unwrap_or(1)
        .max(if api == ApiFormat::AnthropicMessages {
            1024
        } else {
            1
        });
    let budget = |tokens: u32| {
        let tokens = tokens.max(floor);
        let tokens = max.map_or(tokens, |max| tokens.min(max));
        (tokens >= floor).then_some(ThinkingLevelValue::Budget(tokens))
    };
    ThinkingLevelMap::new(
        (min == Some(0)).then_some(ThinkingLevelValue::Budget(0)),
        None,
        budget(1024),
        budget(4096),
        budget(8192),
        budget(32768),
        None,
    )
}

fn map_has_budgets(map: &ThinkingLevelMap) -> bool {
    [
        &map.off,
        &map.minimal,
        &map.low,
        &map.medium,
        &map.high,
        &map.xhigh,
        &map.max,
    ]
    .into_iter()
    .any(|value| matches!(value, Some(ThinkingLevelValue::Budget(_))))
}
