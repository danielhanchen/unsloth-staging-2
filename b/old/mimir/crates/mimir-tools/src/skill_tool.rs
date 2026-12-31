// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;
use std::path::{Component, Path};

use crate::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolDisplayKind, ToolPresentation,
    ToolPreviewPolicy, ToolResult,
};
pub struct SkillTool;

impl SkillTool {
    pub const fn new() -> Self {
        Self
    }
}

impl Default for SkillTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for SkillTool {
    fn name(&self) -> &str {
        crate::tool_names::SKILL
    }

    fn presentation(&self, input: &Value) -> ToolPresentation {
        let mut presentation = crate::tool_presentation::subject(
            ToolDisplayKind::FileRead,
            "Read skill",
            input,
            "name",
        )
        .with_running_title("Reading skill")
        .with_preview(ToolPreviewPolicy::Compact);
        if let Some(path) = input
            .get("path")
            .and_then(Value::as_str)
            .filter(|path| !path.trim().is_empty())
        {
            presentation.title.push_str(" / ");
            presentation.title.push_str(path);
        }
        presentation
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Exact skill name from Available skills or explicitly referenced by the user or active instructions. Referenced unlisted skills are also readable."
                },
                "path": {
                    "type": "string",
                    "description": "Optional file path relative to the named skill directory."
                }
            },
            "required": ["name"],
            "additionalProperties": false
        })
    }

    fn contract(&self) -> ToolContract {
        crate::compact_contract(
            self,
            "Read instructions for an active named skill before applying it unless already provided in <skill> context. Paths must remain inside that skill.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Input {
            name: Option<String>,
            path: Option<String>,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {}", e)),
        };

        let Some(name) = input.name.as_deref().filter(|name| !name.trim().is_empty()) else {
            return ToolResult::error("read_skill requires a non-empty name.");
        };
        let Some(catalog) = ctx
            .extensions
            .get::<crate::prompt_context::PromptContextSnapshot>()
        else {
            return ToolResult::error("The active skill catalog is unavailable.");
        };
        let Some(skill) = catalog.find_short_name(name) else {
            let suggestions = catalog
                .skills()
                .map(|skill| skill.short_name().to_string())
                .filter(|short| short.contains(name) || name.contains(short.as_str()))
                .take(5)
                .collect::<Vec<_>>();
            let mut message = format!("Skill '{name}' not found.");
            if !suggestions.is_empty() {
                message.push_str(&format!("\n\nDid you mean: {}?", suggestions.join(", ")));
            }
            message.push_str("\n\nUse the exact skill name from the active skill instructions.");
            return ToolResult::error(message);
        };

        let load_context = crate::prompt_context::SkillLoadContext::new(
            ctx.cancel_token.clone(),
            ctx.invocation_deadline
                .map(crate::InvocationDeadline::instant),
        );

        if let Some(path) = input.path.as_deref().filter(|path| !path.trim().is_empty()) {
            if let Err(error) = validate_relative_skill_path(path) {
                return ToolResult::error(error);
            }
            return match skill.load_document(path, load_context).await {
                Ok(content) => ToolResult::success(content).with_metadata(serde_json::json!({
                    "skill_name": skill.name(),
                    "path": path,
                })),
                Err(error) => ToolResult::error(error),
            };
        }

        match skill.load_body(load_context).await {
            Ok(content) => ToolResult::success(content).with_metadata(serde_json::json!({
                "skill_name": skill.name(),
                "bundled": skill.bundled(),
                "path": skill.source_path(),
            })),
            Err(error) => ToolResult::error(error),
        }
    }
}

fn validate_relative_skill_path(path: &str) -> std::result::Result<(), String> {
    let path = Path::new(path);
    if path.is_absolute() {
        return Err("read_skill path must be relative to the named skill directory.".to_string());
    }
    if path.components().any(|component| {
        matches!(
            component,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        )
    }) {
        return Err("read_skill path cannot contain '..' or root components.".to_string());
    }
    Ok(())
}
