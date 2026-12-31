// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use serde::{Deserialize, Serialize};

pub const MAX_WORKSPACE_FACTS: usize = 16;

/// `revision` is the one the mutation produced.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct WorkspaceMutation {
    pub revision: u64,
    pub tool_name: String,
    pub paths: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ValidationOutcome {
    pub revision: u64,
    pub command: String,
    pub succeeded: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct WorkspaceRuntimeState {
    pub revision: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mutations: Vec<WorkspaceMutation>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub validations: Vec<ValidationOutcome>,
}

impl WorkspaceRuntimeState {
    pub const DETAILS_KEY: &'static str = "workspace_runtime_state";

    #[must_use]
    pub fn from_details(details: &serde_json::Value) -> Option<Self> {
        serde_json::from_value(details.get(Self::DETAILS_KEY)?.clone()).ok()
    }

    pub fn write_to_details(&self, details: &mut serde_json::Value) {
        if !details.is_object() {
            *details = serde_json::json!({});
        }
        if let Some(map) = details.as_object_mut()
            && let Ok(value) = serde_json::to_value(self)
        {
            map.insert(Self::DETAILS_KEY.to_string(), value);
        }
    }
}
