// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use serde::Deserialize;

use crate::{DiscoveredModel, DiscoveredModelMetadata};

/// ChatGPT lists only models this client version supports, so newer ones stay hidden until raised.
pub(crate) const CHATGPT_CLIENT_VERSION: &str = "0.170.0";

#[derive(Deserialize)]
pub(crate) struct ModelsResponse {
    models: Vec<serde_json::Value>,
}

#[derive(Deserialize)]
struct WireModel {
    slug: String,
    display_name: Option<String>,
    visibility: Option<String>,
    priority: Option<u32>,
    context_window: Option<u64>,
    input_modalities: Option<Vec<String>>,
    #[serde(default)]
    supported_reasoning_levels: Vec<WireReasoningLevel>,
}

#[derive(Deserialize)]
struct WireReasoningLevel {
    effort: String,
}

pub(crate) fn models_url(base_url: &str) -> String {
    let base = base_url.trim_end_matches('/');
    let base = base.strip_suffix("/responses").unwrap_or(base);
    let base = base.strip_suffix("/codex").unwrap_or(base);
    format!("{base}/codex/models?client_version={CHATGPT_CLIENT_VERSION}")
}

pub(crate) fn parse_models(response: ModelsResponse) -> Vec<DiscoveredModel> {
    let mut models = response
        .models
        .into_iter()
        .filter_map(|value| serde_json::from_value::<WireModel>(value).ok())
        .filter(|model| model.visibility.as_deref() == Some("list"))
        .filter(|model| !model.slug.trim().is_empty())
        .collect::<Vec<_>>();
    models.sort_by_key(|model| model.priority.unwrap_or(u32::MAX));

    let mut discovered = Vec::<DiscoveredModel>::with_capacity(models.len());
    for model in models {
        if discovered.iter().any(|existing| existing.id == model.slug) {
            continue;
        }
        let efforts = model
            .supported_reasoning_levels
            .into_iter()
            .map(|level| level.effort)
            .collect::<Vec<_>>();
        discovered.push(DiscoveredModel {
            id: model.slug,
            metadata: DiscoveredModelMetadata {
                name: model.display_name.filter(|name| !name.trim().is_empty()),
                rank: model.priority,
                reasoning: Some(!efforts.is_empty()),
                reasoning_efforts: Some(efforts),
                context_length: model.context_window,
                input_modalities: model.input_modalities,
                output_modalities: Some(vec!["text".to_string()]),
                tool_call: Some(true),
                ..DiscoveredModelMetadata::default()
            },
        });
    }
    discovered
}
