// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use serde::{Deserialize, Serialize};

const MAX_OBJECTIVE_CHARS: usize = 4_000;
const MAX_SCOPE_CHARS: usize = 2_000;
const MAX_BRIEF_ITEMS: usize = 32;
const MAX_BRIEF_ITEM_CHARS: usize = 2_000;

const MAX_BRIEF_TOTAL_CHARS: usize = 24_000;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SubagentBrief {
    pub objective: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub known_findings: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub acceptance_criteria: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub verification: Vec<String>,
}

impl SubagentBrief {
    /// Trims values and returns an error when the brief fails validation.
    pub fn normalize(mut self) -> Result<Self, String> {
        self.objective =
            normalize_required(self.objective, "brief.objective", MAX_OBJECTIVE_CHARS)?;
        self.scope = normalize_optional(self.scope, "brief.scope", MAX_SCOPE_CHARS)?;
        normalize_items(&mut self.known_findings, "brief.known_findings")?;
        normalize_items(&mut self.constraints, "brief.constraints")?;
        normalize_items(&mut self.acceptance_criteria, "brief.acceptance_criteria")?;
        normalize_items(&mut self.verification, "brief.verification")?;
        let total = self.objective.chars().count()
            + self
                .scope
                .as_deref()
                .map_or(0, |value| value.chars().count())
            + self
                .known_findings
                .iter()
                .chain(&self.constraints)
                .chain(&self.acceptance_criteria)
                .chain(&self.verification)
                .map(|value| value.chars().count())
                .sum::<usize>();
        if total > MAX_BRIEF_TOTAL_CHARS {
            return Err(format!(
                "brief exceeds the aggregate {MAX_BRIEF_TOTAL_CHARS}-character limit"
            ));
        }
        Ok(self)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "kebab-case")]
pub enum SubagentRole {
    GeneralPurpose,
    Explore,
    Plan,
    Review,
}

impl SubagentRole {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GeneralPurpose => "general-purpose",
            Self::Explore => "explore",
            Self::Plan => "plan",
            Self::Review => "review",
        }
    }
}

fn normalize_required(value: String, field: &str, max: usize) -> Result<String, String> {
    let trimmed = value.trim();
    validate_text(trimmed, field, max)?;
    if trimmed.len() == value.len() {
        Ok(value)
    } else {
        Ok(trimmed.to_owned())
    }
}

fn normalize_optional(
    value: Option<String>,
    field: &str,
    max: usize,
) -> Result<Option<String>, String> {
    value
        .filter(|value| !value.trim().is_empty())
        .map(|value| normalize_required(value, field, max))
        .transpose()
}

fn normalize_items(values: &mut Vec<String>, field: &str) -> Result<(), String> {
    *values = values
        .iter()
        .map(|value| value.trim())
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .collect();
    if values.len() > MAX_BRIEF_ITEMS {
        return Err(format!("{field} exceeds the {MAX_BRIEF_ITEMS}-item limit"));
    }
    for value in values.iter() {
        validate_text(value, field, MAX_BRIEF_ITEM_CHARS)?;
    }
    Ok(())
}

fn validate_text(value: &str, field: &str, max: usize) -> Result<(), String> {
    if !value.chars().any(char::is_alphanumeric) {
        return Err(format!("{field} must contain meaningful text"));
    }
    if value.chars().count() > max {
        return Err(format!("{field} exceeds the {max}-character limit"));
    }
    Ok(())
}
