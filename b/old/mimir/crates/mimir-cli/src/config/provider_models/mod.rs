// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{path::Path, sync::Arc};

use mimir_provider::{
    ProviderCacheHintPolicy,
    registry::{ApiFormat, AuthRequirement, CredentialKind, ProviderRegistry, ProviderSpec},
};
use serde_json::{Map, Value};

use super::{MimirSettings, json_io::read_optional_json, models_dev::ModelsDevCatalog};
pub(super) use metadata::{MetadataCatalog, apply_discovered_metadata, apply_local_model_patch};
use provider::parse_provider_spec;

#[cfg(test)]
pub(super) use metadata::CanonicalModels;

mod metadata;
mod model;
mod provider;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CatalogSource {
    LocalModelsJson,
    ModelsDev,
}

pub(super) fn apply_models_file(
    path: &Path,
    settings: &mut MimirSettings,
    warnings: &mut Vec<String>,
    catalog: Option<&ModelsDevCatalog>,
) {
    let Some(value) = read_optional_json(path, warnings) else {
        return;
    };
    let Some(providers) = value.pointer("/providers").and_then(Value::as_object) else {
        warnings.push(format!("{} is missing a providers object", path.display()));
        return;
    };
    apply_providers(path, providers, settings, warnings, catalog);
}

/// Providers a host such as Studio lends this process, in the format of models.json.
pub(super) fn apply_host_file(
    path: &Path,
    settings: &mut MimirSettings,
    warnings: &mut Vec<String>,
    catalog: Option<&ModelsDevCatalog>,
) {
    let value = read_optional_json(path, warnings);
    if let Some(providers) = value
        .as_ref()
        .and_then(|value| value.get("providers")?.as_object())
    {
        apply_providers(path, providers, settings, warnings, catalog);
    }
}

fn apply_providers(
    path: &Path,
    providers: &Map<String, Value>,
    settings: &mut MimirSettings,
    warnings: &mut Vec<String>,
    catalog: Option<&ModelsDevCatalog>,
) {
    let metadata =
        catalog.map(|catalog| MetadataCatalog::new(catalog.providers(), catalog.models()));
    let label = path.display();
    let builtin = ProviderRegistry::builtin();
    for (provider_id, provider) in providers {
        let base = settings
            .custom_providers
            .get(provider_id)
            .cloned()
            .or_else(|| builtin.provider(provider_id).cloned());
        match parse_provider_spec(
            provider_id,
            provider,
            CatalogSource::LocalModelsJson,
            base.as_ref(),
            metadata.as_ref(),
        ) {
            Ok(provider) => {
                settings
                    .custom_providers
                    .insert(provider_id.clone(), provider);
            }
            Err(error) if error == "baseUrl is required" => {
                tracing::debug!(
                    provider = %provider_id,
                    "{label} provider skipped until the catalog supplies its baseUrl"
                );
            }
            Err(error) => warnings.push(format!("{label} provider '{provider_id}': {error}")),
        }
    }
}

/// The raw document, not resolved values, decides which fields the user set.
pub(super) fn reapply_model_overrides(
    models_path: &Path,
    settings: &mut MimirSettings,
    warnings: &mut Vec<String>,
) {
    let value = read_optional_json(models_path, &mut Vec::new());
    let empty = serde_json::json!({});
    for (provider_id, provider) in &mut settings.custom_providers {
        let models = value
            .as_ref()
            .and_then(|value| value.get("providers"))
            .and_then(|providers| providers.get(provider_id))
            .and_then(|provider| provider.get("models"))
            .and_then(Value::as_object);
        for index in 0..provider.models.len() {
            let id = &provider.models[index].id;
            let patch = models
                .and_then(|models| {
                    models
                        .iter()
                        .rev()
                        .find(|(key, _)| key.trim() == id)
                        .map(|(_, value)| value)
                })
                .unwrap_or(&empty);
            match apply_local_model_patch(provider, &provider.models[index], patch) {
                // Writing only changes keeps unpatched catalog lists shared.
                Ok(model) if model != provider.models[index] => {
                    Arc::make_mut(&mut provider.models)[index] = model;
                }
                Ok(_) => {}
                Err(error) => {
                    warnings.push(format!("provider '{provider_id}' model '{id}': {error}"));
                }
            }
        }
    }
}

#[derive(Debug, Default, PartialEq)]
pub(super) struct ModelsDevProviders {
    providers: Vec<(String, ProviderSpec)>,
    errors: Vec<(String, String)>,
}

impl ModelsDevProviders {
    pub(super) fn apply(
        &self,
        label: &str,
        settings: &mut MimirSettings,
        warnings: &mut Vec<String>,
    ) {
        debug_assert!(
            settings.custom_providers.is_empty(),
            "models.dev providers are the first provider layer"
        );
        settings
            .custom_providers
            .extend(self.providers.iter().cloned());
        warnings.extend(
            self.errors
                .iter()
                .map(|(provider_id, error)| format!("{label} provider '{provider_id}': {error}")),
        );
    }
}

/// The result depends only on the document, so callers convert each parsed document once.
pub(super) fn convert_models_dev_providers(
    providers: &Map<String, Value>,
    models: &Map<String, Value>,
) -> ModelsDevProviders {
    let metadata = MetadataCatalog::new(providers, models);
    let builtin = ProviderRegistry::builtin();
    let mut converted = ModelsDevProviders::default();
    for (provider_id, provider) in providers {
        let builtin_id = if provider_id == "togetherai" {
            "together"
        } else {
            provider_id
        };
        match parse_provider_spec(
            provider_id,
            provider,
            CatalogSource::ModelsDev,
            builtin.provider(builtin_id),
            Some(&metadata),
        ) {
            Ok(spec) => converted.providers.push((provider_id.clone(), spec)),
            Err(error)
                if error == "api URL is required"
                    || error.starts_with("unsupported models.dev") => {}
            Err(error) => converted.errors.push((provider_id.clone(), error)),
        }
    }
    converted
}

pub(super) fn validate_model_patch(
    provider: &ProviderSpec,
    model: &mimir_provider::registry::ModelSpec,
    patch: &Value,
    catalog: Option<&MetadataCatalog<'_>>,
) -> Result<(), String> {
    let base =
        metadata::local_model_base(provider, Some((provider, model)), &model.id, patch, catalog)?;
    model::parse_model_spec(
        &model.id,
        patch,
        model::ModelParseContext {
            source: CatalogSource::LocalModelsJson,
            provider,
            preserve_native_transport: false,
        },
        base.as_ref(),
    )
    .map(drop)
}

pub(super) fn empty_provider(provider_id: &str) -> ProviderSpec {
    ProviderSpec {
        id: provider_id.to_string(),
        name: provider_id.to_string(),
        base_url: String::new(),
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::None,
        env_keys: Vec::new(),
        headers: Vec::new(),
        cache_hints: ProviderCacheHintPolicy::disabled(),
        cache_hints_configured: false,
        default_model: String::new(),
        models: Arc::default(),
    }
}
