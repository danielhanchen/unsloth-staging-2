// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::{ContentBlock, TOOL_RESULT_MODEL_GUIDANCE_KEY, ToolOutcome};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::output::{ShellExecutionMetadata, ToolOutputProfile};
use crate::tool_presentation::ToolPresentationOverride;

#[derive(Debug, Clone)]
pub struct ToolResult {
    pub content: String,
    /// The whole output when `content` holds only its start and end.
    pub full_output: Option<String>,

    pub model_content: Option<Vec<ContentBlock>>,
    pub is_error: bool,
    pub metadata: Option<Value>,
    pub output_profile: ToolOutputProfile,

    pub shell_execution: Option<ShellExecutionMetadata>,
    pub presentation: Option<ToolPresentationOverride>,
    pub display_content: Vec<mimir_types::DisplayContent>,
    pub retry_policy: ToolRetryPolicy,
    pub model_guidance: Option<String>,
    /// Set for a denial or refusal; the runner settles every other outcome.
    pub outcome: Option<ToolOutcome>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolRetryPolicy {
    Retryable,
    /// The same call must not be repeated.
    ContractRejected,
    PolicyDenied,
    /// A policy, plugin or the user refused this one call; the tool stays available.
    Refused,
    Unavailable,
}

impl ToolRetryPolicy {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Retryable => "retryable",
            Self::ContractRejected => "contract_rejected",
            Self::PolicyDenied => "policy_denied",
            Self::Refused => "refused",
            Self::Unavailable => "unavailable",
        }
    }
}

impl ToolResult {
    pub fn success(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            full_output: None,
            is_error: false,

            model_content: None,
            metadata: None,
            output_profile: ToolOutputProfile::Generic,

            shell_execution: None,
            presentation: None,
            display_content: Vec::new(),
            retry_policy: ToolRetryPolicy::Retryable,
            model_guidance: None,
            outcome: None,
        }
    }

    pub fn error(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            full_output: None,
            is_error: true,

            model_content: None,
            metadata: None,
            output_profile: ToolOutputProfile::Generic,

            shell_execution: None,
            presentation: None,
            display_content: Vec::new(),
            retry_policy: ToolRetryPolicy::Retryable,
            model_guidance: None,
            outcome: None,
        }
    }

    pub fn refused(content: impl Into<String>, outcome: ToolOutcome) -> Self {
        Self {
            retry_policy: ToolRetryPolicy::Refused,
            outcome: Some(outcome),
            ..Self::error(content)
        }
    }

    #[must_use]
    pub fn with_metadata(mut self, meta: Value) -> Self {
        self.metadata = Some(meta);
        self
    }

    #[must_use]
    pub fn with_shell_metadata(mut self, metadata: Value) -> Self {
        self.shell_execution = ShellExecutionMetadata::from_metadata(&metadata);
        self.metadata = Some(metadata);
        self
    }
    #[must_use]
    pub fn with_model_content(mut self, blocks: Vec<ContentBlock>) -> Self {
        self.model_content = Some(blocks);
        self
    }

    #[must_use]
    pub fn model_content(&self) -> Option<&[ContentBlock]> {
        self.model_content.as_deref()
    }

    #[must_use]
    pub fn with_output_profile(mut self, profile: ToolOutputProfile) -> Self {
        self.output_profile = profile;
        self
    }

    #[must_use]
    pub fn with_presentation(mut self, presentation: ToolPresentationOverride) -> Self {
        self.presentation = Some(presentation);
        self
    }

    #[must_use]
    pub fn with_display_content(mut self, blocks: Vec<mimir_types::DisplayContent>) -> Self {
        self.display_content = mimir_types::bounded_display_content(blocks);
        self
    }

    #[must_use]
    pub fn with_retry_policy(mut self, retry_policy: ToolRetryPolicy) -> Self {
        self.retry_policy = retry_policy;
        self
    }

    #[must_use]
    pub fn with_model_guidance(mut self, guidance: impl Into<String>) -> Self {
        let guidance = guidance.into();
        if !guidance.trim().is_empty() {
            self.model_guidance = Some(guidance);
        }
        self
    }

    #[must_use]
    pub fn details(&self) -> Value {
        let mut details = self.metadata.clone().unwrap_or(Value::Null);
        self.output_profile.write_to_details(&mut details);

        if let Some(shell_execution) = &self.shell_execution {
            shell_execution.write_to_details(&mut details);
        }
        if self.is_error && self.retry_policy != ToolRetryPolicy::Retryable {
            if !details.is_object() {
                details = serde_json::json!({});
            }
            if let Some(map) = details.as_object_mut() {
                map.insert(
                    "retry_policy".to_string(),
                    Value::String(self.retry_policy.as_str().to_string()),
                );
            }
        }
        if let Some(guidance) = self
            .model_guidance
            .as_deref()
            .filter(|guidance| !guidance.trim().is_empty())
        {
            if !details.is_object() {
                details = serde_json::json!({});
            }
            if let Some(map) = details.as_object_mut() {
                map.insert(
                    TOOL_RESULT_MODEL_GUIDANCE_KEY.to_string(),
                    Value::String(guidance.to_string()),
                );
            }
        }
        details
    }
}
