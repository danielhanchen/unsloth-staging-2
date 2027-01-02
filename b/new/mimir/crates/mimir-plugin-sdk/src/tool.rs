// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Typed tools. The input type is the tool: its JSON schema comes from
//! `schemars`, and `export!(MyPlugin, tools: [Greet, ...])` publishes every
//! tool when the plugin activates and routes calls to [`Tool::run`].
//!
//! ```ignore
//! #[derive(serde::Deserialize, schemars::JsonSchema)]
//! struct Greet { name: String }
//!
//! impl Tool for Greet {
//!     type Plugin = Hello;
//!     const NAME: &'static str = "greet";
//!     const DESCRIPTION: &'static str = "Greet someone by name.";
//!     async fn run(self, _: &Hello, _: &CallContext) -> Result<agent_types::ToolResult, String> {
//!         Ok(tool::text(format!("Hello, {}!", self.name)))
//!     }
//! }
//! ```
//!
//! Return the existing [`agent_types::ToolResult`] for model content, rich display,
//! metadata, presentation, and retry policy. [`text`] supplies plain-text defaults.
#![allow(async_fn_in_trait)]

use crate::{
    CallContext, Plugin, json,
    raw::{agent_handlers, agent_types, presentation as display, tool_catalog},
};

pub use display::{ToolDisplayKind, ToolPreviewPolicy};
pub use tool_catalog::PermissionLevel;

pub trait Tool: serde::de::DeserializeOwned + schemars::JsonSchema + 'static {
    type Plugin: Plugin;
    const NAME: &'static str;
    /// What the tool does and when to use it, shown to the model.
    const DESCRIPTION: &'static str;
    const PERMISSION: PermissionLevel = PermissionLevel::ReadOnly;

    /// Transcript look, never shown to the model; external workers return `Agent` and report via `tool_updates::run`.
    #[must_use]
    fn presentation() -> agent_types::ToolPresentation {
        presentation(Self::NAME, ToolDisplayKind::Generic)
    }

    /// The final result. `Err` reports a failed call the model may retry.
    async fn run(
        self,
        plugin: &Self::Plugin,
        context: &CallContext,
    ) -> Result<agent_types::ToolResult, String>;
}

#[doc(hidden)]
#[must_use]
pub fn __contribution<T: Tool>() -> tool_catalog::Contribution {
    let mut schema =
        serde_json::to_value(schemars::schema_for!(T)).expect("tool input schema serializes");
    if let Some(schema) = schema.as_object_mut() {
        schema.remove("$schema");
    }
    tool_catalog::Contribution {
        callback: agent_handlers::AgentInterceptor::new(T::NAME),
        descriptor: tool_catalog::Descriptor {
            name: T::NAME.into(),
            summary: T::DESCRIPTION.into(),
            usage: T::DESCRIPTION.into(),
            input_schema: json::encode(schema),
            examples: Vec::new(),
            recovery: "Correct the input to match the schema and retry.".into(),
            permission_level: T::PERMISSION,
            presentation: T::presentation(),
        },
        expected_generation: None,
        pin_predecessor: false,
    }
}

#[doc(hidden)]
pub async fn __run<T: Tool>(
    plugin: &T::Plugin,
    call: &CallContext,
    input: agent_types::JsonValue,
) -> agent_types::ToolResult {
    let outcome = match json::decode(input)
        .and_then(|value| serde_json::from_value::<T>(value).map_err(|error| error.to_string()))
    {
        Ok(input) => input.run(plugin, call).await,
        Err(error) => Err(format!("invalid {} input: {error}", T::NAME)),
    };
    match outcome {
        Ok(result) => result,
        Err(error) => agent_types::ToolResult {
            is_error: true,
            ..text(error)
        },
    }
}

#[must_use]
pub fn presentation(
    title: impl Into<String>,
    kind: ToolDisplayKind,
) -> agent_types::ToolPresentation {
    agent_types::ToolPresentation {
        title: title.into(),
        running_title: None,
        display_kind: kind,
        summary: None,
        locations: Vec::new(),
        result_state: display::ToolResultState::Normal,
        preview: ToolPreviewPolicy::Full,
        subagent: None,
        semantic_content: None,
        quiet: false,
        group: None,
    }
}

/// Plain-text result with generic presentation and retryable failure policy; change fields for richer output.
#[must_use]
pub fn text(content: impl Into<String>) -> agent_types::ToolResult {
    agent_types::ToolResult {
        content: content.into(),
        model_content: None,
        is_error: false,
        metadata: None,
        output_profile: json::encode(serde_json::json!({"profile": "generic"})),
        presentation: None,
        display_content: Vec::new(),
        retry_policy: agent_types::ToolRetryPolicy::Retryable,
        model_guidance: None,
    }
}
