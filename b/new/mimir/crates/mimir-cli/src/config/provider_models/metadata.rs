// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Catalog identity never rewrites the upstream model ID or selects a transport.
use std::collections::HashMap;

use mimir_provider::{
    DiscoveredModelMetadata,
    registry::{ApiFormat, ModelSpec, ProviderSpec, ThinkingLevelMap},
};
use serde_json::{Map, Value};

use super::{
    CatalogSource, empty_provider,
    model::{ModelParseContext, api_format_from_models_dev_npm, parse_model_spec},
};

/// A local overlay may keep an inherited row only while its request owner is unchanged.
pub(super) fn local_model_base(
    provider: &ProviderSpec,
    previous: Option<(&ProviderSpec, &ModelSpec)>,
    id: &str,
    patch: &Value,
    catalog: Option<&MetadataCatalog<'_>>,
) -> Result<Option<ModelSpec>, String> {
    let previous_model = previous.map(|(_, model)| model);
    let old_wire_id = previous_model
        .and_then(|model| model.api_model_id.as_deref())
        .unwrap_or(id);
    let wire_id = super::model::optional_string(patch.get("apiModel"));
    let same_identity = wire_id.as_deref().unwrap_or(old_wire_id) == old_wire_id;
    let request = previous_model.filter(|_| same_identity);
    let api = super::model::parse_model_api(patch.get("api"), CatalogSource::LocalModelsJson)?
        .or(request.and_then(|model| model.api_format))
        .unwrap_or(provider.api_format);
    let same_endpoint = previous.is_some_and(|(origin, model)| {
        normalized_url(&provider.base_url)
            .is_some_and(|url| Some(url) == normalized_url(&origin.base_url))
            && api == model.api_format.unwrap_or(origin.api_format)
    });
    if same_identity && same_endpoint && patch.get("catalogModel").is_none() {
        return Ok(previous_model.cloned());
    }
    let mut resolved = match catalog {
        Some(catalog) => catalog.resolve(provider, id, patch, true, request)?,
        None if patch.get("catalogModel").is_some() => {
            return Err("catalogModel requires an available models.dev catalog".into());
        }
        None => None,
    };
    if let Some(request) = request {
        let spec = resolved.get_or_insert_with(|| ModelSpec::new(id));
        spec.api_model_id.clone_from(&request.api_model_id);
        spec.api_format = request.api_format;
        if same_endpoint {
            spec.headers.clone_from(&request.headers);
            spec.body_params.clone_from(&request.body_params);
        }
    }
    Ok(resolved)
}

/// Parse sparse local patches after this overlay, never infer them from resolved values.
pub(in crate::config) fn apply_discovered_metadata(
    spec: &mut ModelSpec,
    metadata: &DiscoveredModelMetadata,
) {
    if let Some(context) = metadata.context_length.or(metadata.max_input_tokens) {
        spec.context_window = Some(context);
    }
    if let Some(output) = metadata.max_output_tokens_u32() {
        spec.max_output_tokens = Some(output);
    }
    if let Some(vision) = metadata.vision() {
        spec.capabilities.vision = vision;
        spec.input_modalities.clone_from(&metadata.input_modalities);
    }
    if let Some(name) = &metadata.name {
        spec.name = Some(name.clone());
    }
    if let Some(reasoning) = metadata.reasoning {
        spec.capabilities.thinking = reasoning;
    }
    if let Some(efforts) = &metadata.reasoning_efforts {
        spec.thinking_level_map = (!efforts.is_empty())
            .then(|| ThinkingLevelMap::from_effort_values(efforts.iter().map(String::as_str)));
    }
    if let Some(tool_use) = metadata.tool_call {
        spec.capabilities.tool_use = tool_use;
    }
}

pub(in crate::config) fn apply_local_model_patch(
    provider: &ProviderSpec,
    spec: &ModelSpec,
    patch: &Value,
) -> Result<ModelSpec, String> {
    parse_model_spec(
        &spec.id,
        patch,
        ModelParseContext {
            source: CatalogSource::LocalModelsJson,
            provider,
            preserve_native_transport: false,
        },
        Some(spec),
    )
}

type CatalogRow<'a> = (&'a str, &'a Value);
type UniqueRows<'a> = HashMap<String, Option<CatalogRow<'a>>>;

/// Ambiguity is represented explicitly, never resolved by catalog iteration order.
pub(in crate::config) struct CanonicalModels<'a> {
    rows: &'a Map<String, Value>,
    qualified: UniqueRows<'a>,
    leaves: UniqueRows<'a>,
    versions: UniqueRows<'a>,
}

impl<'a> CanonicalModels<'a> {
    pub(in crate::config) fn new(rows: &'a Map<String, Value>) -> Self {
        let mut qualified = HashMap::new();
        let mut leaves = HashMap::new();
        let mut versions = HashMap::new();
        for (id, value) in rows {
            insert_unique(&mut qualified, id.to_ascii_lowercase(), (id, value));
            let leaf = id.rsplit('/').next().unwrap_or(id).to_ascii_lowercase();
            insert_unique(&mut versions, normalized_version(&leaf), (id, value));
            insert_unique(&mut leaves, leaf, (id, value));
        }
        Self {
            rows,
            qualified,
            leaves,
            versions,
        }
    }

    fn row(&self, id: &str) -> Option<CatalogRow<'a>> {
        let id = id.trim();
        if let Some((key, row)) = self.rows.get_key_value(id) {
            return Some((key, row));
        }
        let folded = id.to_ascii_lowercase();
        let mut suffix = folded.as_str();
        loop {
            if let Some(row) = self.qualified.get(suffix) {
                return *row;
            }
            let Some((_, rest)) = suffix.split_once('/') else {
                break;
            };
            suffix = rest;
        }
        if let Some(row) = self.leaves.get(suffix) {
            return *row;
        }
        self.versions
            .get(&normalized_version(suffix))
            .copied()
            .flatten()
    }

    pub(in crate::config) fn model(&self, id: &str) -> Option<ModelSpec> {
        let (canonical_id, row) = self.row(id)?;
        let mut model = portable_model(id, row)?;
        model.catalog_model_id = Some(canonical_id.to_string());
        Some(model)
    }
}

fn insert_unique<'a>(rows: &mut UniqueRows<'a>, key: String, value: CatalogRow<'a>) {
    rows.entry(key)
        .and_modify(|row| *row = None)
        .or_insert(Some(value));
}

fn normalized_version(name: &str) -> String {
    name.split('-')
        .map(|part| {
            part.strip_prefix('v')
                .filter(|tail| tail.starts_with(|c: char| c.is_ascii_digit()))
                .unwrap_or(part)
        })
        .collect::<Vec<_>>()
        .join("-")
}

type EndpointModels<'a> = HashMap<(String, ApiFormat), HashMap<&'a str, Option<&'a Value>>>;

pub(in crate::config) struct MetadataCatalog<'a> {
    canonical: CanonicalModels<'a>,
    providers: &'a Map<String, Value>,
    endpoints: EndpointModels<'a>,
}

impl<'a> MetadataCatalog<'a> {
    pub(in crate::config) fn new(
        providers: &'a Map<String, Value>,
        models: &'a Map<String, Value>,
    ) -> Self {
        let mut endpoints = EndpointModels::new();
        for source in providers.values() {
            let Some(url) = source
                .get("api")
                .and_then(Value::as_str)
                .and_then(normalized_url)
            else {
                continue;
            };
            let Some(api) = source
                .get("npm")
                .and_then(Value::as_str)
                .and_then(api_format_from_models_dev_npm)
            else {
                continue;
            };
            let Some(models) = source.get("models").and_then(Value::as_object) else {
                continue;
            };
            let indexed = endpoints.entry((url, api)).or_default();
            for (id, row) in models {
                indexed
                    .entry(id.as_str())
                    .and_modify(|existing| {
                        if existing.is_some_and(|previous| previous != row) {
                            *existing = None;
                        }
                    })
                    .or_insert(Some(row));
            }
        }
        Self {
            canonical: CanonicalModels::new(models),
            providers,
            endpoints,
        }
    }

    pub(in crate::config) fn contains_provider(&self, id: &str) -> bool {
        self.providers.contains_key(id)
    }

    pub(in crate::config) fn resolve(
        &self,
        provider: &ProviderSpec,
        id: &str,
        patch: &Value,
        include_endpoint: bool,
        request: Option<&ModelSpec>,
    ) -> Result<Option<ModelSpec>, String> {
        let wire_id = patch
            .get("apiModel")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .or_else(|| request.and_then(|model| model.api_model_id.as_deref()))
            .unwrap_or(id);
        let api_format = if include_endpoint {
            super::model::parse_model_api(patch.get("api"), CatalogSource::LocalModelsJson)?
                .or(request.and_then(|model| model.api_format))
                .unwrap_or(provider.api_format)
        } else {
            provider.api_format
        };
        let endpoint = self.endpoint_row(provider, wire_id, api_format);
        let mut spec = if let Some(reference) = patch.get("catalogModel") {
            let reference = reference
                .as_str()
                .filter(|id| !id.trim().is_empty())
                .ok_or_else(|| "catalogModel must be a non-empty canonical model ID".to_string())?;
            let row = self.canonical.rows.get(reference).ok_or_else(|| {
                format!("catalogModel '{reference}' is not in the canonical catalog")
            })?;
            let mut model = portable_model(id, row).ok_or_else(|| {
                format!("catalogModel '{reference}' is not a text/tool model with valid metadata")
            })?;
            model.catalog_model_id = Some(reference.to_string());
            Some(model)
        } else {
            endpoint
                .and_then(|row| row.get("canonical_model_id"))
                .and_then(Value::as_str)
                .and_then(|reference| {
                    let row = self.canonical.rows.get(reference)?;
                    let mut model = portable_model(id, row)?;
                    model.catalog_model_id = Some(reference.to_string());
                    Some(model)
                })
                .or_else(|| self.canonical.model(wire_id))
        };
        if include_endpoint && let Some(row) = endpoint {
            let base = spec.get_or_insert_with(|| {
                let mut model = ModelSpec::new(id);
                model.capabilities.tool_use = false;
                model
            });
            // Parse controls in the selected model's dialect, not the provider default.
            base.api_format = Some(api_format);
            spec = Some(parse_model_spec(
                id,
                &metadata_fields(row, true),
                ModelParseContext {
                    source: CatalogSource::ModelsDev,
                    provider,
                    preserve_native_transport: true,
                },
                spec.as_ref(),
            )?);
        }
        if let Some(spec) = &mut spec {
            spec.id = id.to_string();
        }
        Ok(spec)
    }

    fn endpoint_row(
        &self,
        provider: &ProviderSpec,
        wire_id: &str,
        api_format: mimir_provider::registry::ApiFormat,
    ) -> Option<&'a Value> {
        self.endpoints
            .get(&(normalized_url(&provider.base_url)?, api_format))?
            .get(wire_id)
            .copied()
            .flatten()
    }
}

fn normalized_url(value: &str) -> Option<String> {
    let mut url = url::Url::parse(value.trim()).ok()?;
    // Queries can select distinct deployments, so keep them when comparing URLs.
    let path = url.path().trim_end_matches('/').to_string();
    url.set_path(&path);
    Some(url.to_string())
}

fn portable_model(id: &str, row: &Value) -> Option<ModelSpec> {
    let outputs_text = row
        .pointer("/modalities/output")
        .and_then(Value::as_array)
        .is_some_and(|values| values.iter().any(|value| value.as_str() == Some("text")));
    if !outputs_text || row.get("tool_call").and_then(Value::as_bool) != Some(true) {
        return None;
    }
    parse_model_spec(
        id,
        &metadata_fields(row, false),
        ModelParseContext {
            source: CatalogSource::ModelsDev,
            provider: &empty_provider("metadata"),
            preserve_native_transport: true,
        },
        None,
    )
    .ok()
}

fn metadata_fields(row: &Value, endpoint: bool) -> Value {
    let mut fields = Map::new();
    for key in ["name", "limit", "modalities", "reasoning", "tool_call"] {
        if let Some(value) = row.get(key) {
            fields.insert(key.to_string(), value.clone());
        }
    }
    if endpoint && let Some(value) = row.get("reasoning_options") {
        fields.insert("reasoning_options".to_string(), value.clone());
    }
    Value::Object(fields)
}
