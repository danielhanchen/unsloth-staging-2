// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{cmp::Ordering, collections::HashMap};

use mimir_provider::registry::ModelRow;
use nucleo::{
    Config, Matcher, Utf32Str,
    pattern::{AtomKind, CaseMatching, Normalization, Pattern},
};

use mimir_agent::profiles::AgentProfileDescriptor;

const SUGGESTION_LIMIT: usize = 5;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct ModelTarget {
    pub(crate) provider_id: String,
    pub(crate) model_id: String,
}

impl std::fmt::Display for ModelTarget {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}/{}", self.provider_id, self.model_id)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ModelResolutionError {
    pub(crate) query: String,
    pub(crate) suggestions: Vec<ModelTarget>,
}

impl std::fmt::Display for ModelResolutionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "no configured model matches '{}'", self.query)?;
        if !self.suggestions.is_empty() {
            write!(
                formatter,
                "; available models include {}",
                self.suggestions
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            )?;
        }
        Ok(())
    }
}

impl std::error::Error for ModelResolutionError {}

/// A definition-level model problem that falls back to the parent model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ModelConfigurationWarning {
    pub(crate) agent_name: String,
    pub(crate) requested_model: String,
    pub(crate) message: String,
}

impl std::fmt::Display for ModelConfigurationWarning {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

/// The model outcome for a catalog definition; `None` means inherit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProfileModelResolution {
    pub(crate) model: Option<ModelTarget>,
    pub(crate) warning: Option<ModelConfigurationWarning>,
}

#[derive(Debug, Clone)]
pub(crate) struct ModelResolver {
    entries: Vec<ModelEntry>,
}

impl ModelResolver {
    pub(crate) fn from_selectable_rows(
        rows: impl IntoIterator<Item = ModelRow>,
        hidden_models: &HashMap<String, Vec<String>>,
    ) -> Self {
        let mut entries = rows
            .into_iter()
            .filter(|row| {
                !hidden_models
                    .get(&row.provider_id)
                    .is_some_and(|models| models.contains(&row.model_id))
            })
            .map(ModelEntry::from)
            .collect::<Vec<_>>();
        entries.sort_unstable_by(|left, right| left.stable_key().cmp(&right.stable_key()));
        entries.dedup_by(|left, right| left.target == right.target);
        Self { entries }
    }

    pub(crate) fn resolve(
        &self,
        query: &str,
        preferred_provider: Option<&str>,
    ) -> Result<ModelTarget, ModelResolutionError> {
        let query = query.trim();
        if query.is_empty() {
            return Err(self.not_found(query, preferred_provider));
        }

        let mut exact = self
            .entries
            .iter()
            .filter(|entry| entry.is_exact_match(query))
            .collect::<Vec<_>>();
        exact.sort_unstable_by(|left, right| compare_preference(left, right, preferred_provider));
        if let Some(entry) = exact.first() {
            return Ok(entry.target.clone());
        }

        let normalized_query = normalize_fuzzy(query);
        let pattern = Pattern::new(
            &normalized_query,
            CaseMatching::Ignore,
            Normalization::Smart,
            AtomKind::Fuzzy,
        );
        let mut matcher = Matcher::new(Config::DEFAULT);
        let mut utf32_buffer = Vec::new();
        let mut fuzzy = self
            .entries
            .iter()
            .filter_map(|entry| {
                entry
                    .fuzzy_score(&pattern, &mut matcher, &mut utf32_buffer)
                    .map(|score| (entry, score))
            })
            .collect::<Vec<_>>();
        fuzzy.sort_unstable_by(|(left, left_score), (right, right_score)| {
            right_score
                .cmp(left_score)
                .then_with(|| compare_preference(left, right, preferred_provider))
        });
        fuzzy
            .first()
            .map(|(entry, _)| entry.target.clone())
            .ok_or_else(|| self.not_found(query, preferred_provider))
    }

    pub(crate) fn resolve_for_profile(
        &self,
        profile: &AgentProfileDescriptor,
        preferred_provider: Option<&str>,
    ) -> ProfileModelResolution {
        let Some(requested_model) = profile.model_class.as_deref() else {
            return ProfileModelResolution {
                model: None,
                warning: None,
            };
        };
        match self.resolve(requested_model, preferred_provider) {
            Ok(model) => ProfileModelResolution {
                model: Some(model),
                warning: None,
            },
            Err(error) => ProfileModelResolution {
                model: None,
                warning: Some(ModelConfigurationWarning {
                    agent_name: profile.name.clone(),
                    requested_model: requested_model.to_string(),
                    message: format!(
                        "Subagent '{}' requested unavailable model '{}'. {error}",
                        profile.name, requested_model
                    ),
                }),
            },
        }
    }

    fn not_found(&self, query: &str, preferred_provider: Option<&str>) -> ModelResolutionError {
        let mut entries = self.entries.iter().collect::<Vec<_>>();
        entries.sort_unstable_by(|left, right| compare_preference(left, right, preferred_provider));
        ModelResolutionError {
            query: query.to_string(),
            suggestions: entries
                .into_iter()
                .take(SUGGESTION_LIMIT)
                .map(|entry| entry.target.clone())
                .collect(),
        }
    }
}

#[derive(Debug, Clone)]
struct ModelEntry {
    target: ModelTarget,
    provider_name: String,
    model_name: Option<String>,
    is_default: bool,
}

impl ModelEntry {
    fn is_exact_match(&self, query: &str) -> bool {
        let query = query.trim();
        self.target.model_id.eq_ignore_ascii_case(query)
            || self
                .model_name
                .as_deref()
                .is_some_and(|name| name.eq_ignore_ascii_case(query))
            || self
                .full_identifiers()
                .iter()
                .any(|full| full.eq_ignore_ascii_case(query))
    }

    fn fuzzy_score(
        &self,
        pattern: &Pattern,
        matcher: &mut Matcher,
        utf32_buffer: &mut Vec<char>,
    ) -> Option<u32> {
        let mut values = vec![
            normalize_fuzzy(&self.target.model_id),
            normalize_fuzzy(&format!(
                "{}/{}",
                self.target.provider_id, self.target.model_id
            )),
            normalize_fuzzy(&format!("{}/{}", self.provider_name, self.target.model_id)),
        ];
        if let Some(model_name) = &self.model_name {
            values.push(normalize_fuzzy(model_name));
            values.push(normalize_fuzzy(&format!(
                "{}/{model_name}",
                self.target.provider_id
            )));
            values.push(normalize_fuzzy(&format!(
                "{}/{model_name}",
                self.provider_name
            )));
        }
        values
            .iter()
            .filter_map(|value| pattern.score(Utf32Str::new(value, utf32_buffer), matcher))
            .max()
    }

    fn full_identifiers(&self) -> Vec<String> {
        let mut identifiers = vec![
            format!("{}/{}", self.target.provider_id, self.target.model_id),
            format!("{}/{}", self.provider_name, self.target.model_id),
        ];
        if let Some(model_name) = &self.model_name {
            identifiers.push(format!("{}/{model_name}", self.target.provider_id));
            identifiers.push(format!("{}/{model_name}", self.provider_name));
        }
        identifiers
    }

    fn stable_key(&self) -> (&str, &str) {
        (&self.target.provider_id, &self.target.model_id)
    }
}

impl From<ModelRow> for ModelEntry {
    fn from(row: ModelRow) -> Self {
        Self {
            target: ModelTarget {
                provider_id: row.provider_id,
                model_id: row.model_id,
            },
            provider_name: row.provider_name,
            model_name: row.model_name,
            is_default: row.is_default,
        }
    }
}

fn compare_preference(
    left: &ModelEntry,
    right: &ModelEntry,
    preferred_provider: Option<&str>,
) -> Ordering {
    let left_preferred = preferred_provider
        .is_some_and(|provider| left.target.provider_id.eq_ignore_ascii_case(provider));
    let right_preferred = preferred_provider
        .is_some_and(|provider| right.target.provider_id.eq_ignore_ascii_case(provider));
    right_preferred
        .cmp(&left_preferred)
        .then_with(|| right.is_default.cmp(&left.is_default))
        .then_with(|| left.stable_key().cmp(&right.stable_key()))
}

fn normalize_fuzzy(value: &str) -> String {
    value.trim().to_ascii_lowercase().replace('.', "-")
}
