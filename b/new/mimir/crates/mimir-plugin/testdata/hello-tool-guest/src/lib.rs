// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#![allow(
    clippy::unused_async_trait_impl,
    reason = "the example does no async work"
)]

use mimir_plugin_sdk::{
    CallContext, Plugin, Tool, ToolExecution, json,
    raw::{agent_types, presentation},
    serde_json, tool,
};

struct Hello;

impl Plugin for Hello {
    async fn activate(_: &CallContext) -> Result<Self, String> {
        Ok(Hello)
    }
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Greet {
    name: String,
    #[serde(default)]
    rich: bool,
}

impl Tool for Greet {
    type Plugin = Hello;
    const NAME: &'static str = "greet";
    const DESCRIPTION: &'static str = "Greet someone by name.";

    async fn run(self, _: &Hello, _: &CallContext) -> Result<agent_types::ToolResult, String> {
        if self.name.is_empty() {
            return Err("name must not be empty".into());
        }
        let mut result = tool::text(format!("Hello, {}!", self.name));
        if self.rich {
            result.model_content = Some(vec![agent_types::ContentBlock::Text(
                agent_types::TextBlock {
                    text: format!("Model greeting for {}", self.name),
                    provider_metadata: agent_types::ProviderMetadata {
                        openai_responses: None,
                    },
                },
            )]);
            result.metadata = Some(json::encode(serde_json::json!({"recipient": self.name})));
            result.presentation = Some(presentation::ToolPresentationOverride {
                title: Some("Rich greeting".into()),
                display_kind: Some(presentation::ToolDisplayKind::Answer),
                summary: Some("A typed result".into()),
                locations: Some(Vec::new()),
                result_state: Some(presentation::ToolResultState::Normal),
                preview: Some(presentation::ToolPreviewPolicy::Compact),
                subagent: None,
            });
            result.display_content = vec![presentation::DisplayContent::Text(
                "Display greeting".into(),
            )];
            result.retry_policy = agent_types::ToolRetryPolicy::ContractRejected;
            result.model_guidance = Some("Do not repeat the greeting".into());
        }
        Ok(result)
    }
}

impl ToolExecution for Hello {
    async fn intercept_tool_execution(
        &self,
        _: &CallContext,
        handler: &str,
        _: agent_types::ToolExecution,
    ) -> Result<agent_types::ToolResult, String> {
        Err(format!("hello has no raw tool {handler}"))
    }
}

mimir_plugin_sdk::export!(Hello, tools: [Greet], tool_execution);
