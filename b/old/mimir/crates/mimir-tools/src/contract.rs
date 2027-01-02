// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use async_trait::async_trait;
use mimir_types::ToolDefinition;
use serde_json::{Map, Value};
use std::fmt::Write as _;

use crate::context::ToolContext;
use crate::result::ToolResult;
use crate::tool_presentation::{ToolDisplayKind, ToolPresentation};

#[derive(Debug, Clone, PartialEq)]
pub struct ToolContract {
    pub name: String,
    pub summary: String,
    pub usage: String,
    pub schema: Value,
    pub examples: Vec<String>,
    pub recovery: String,
}

impl ToolContract {
    #[must_use]
    pub fn to_definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: self.name.clone(),
            description: self.render_provider_description(),
            input_schema: self.schema.clone(),
        }
    }

    fn render_provider_description(&self) -> String {
        if !self.is_detailed() {
            return self.summary.trim().to_string();
        }

        let mut text = String::new();
        self.write_detailed_description(&mut text);
        text.trim().to_string()
    }

    fn is_detailed(&self) -> bool {
        !self.usage.trim().is_empty()
            || !self.examples.is_empty()
            || !self.recovery.trim().is_empty()
    }

    fn write_detailed_description(&self, text: &mut String) {
        text.push_str("\nDescription:\n");
        text.push_str(self.summary.trim());
        if self.usage.trim() != self.summary.trim() && !self.usage.trim().is_empty() {
            text.push_str("\n\nUsage:\n");
            text.push_str(self.usage.trim());
        }
        if !self.examples.is_empty() {
            text.push_str("\n\nExamples:\n");
            for example in &self.examples {
                let _ = writeln!(text, "- `{example}`");
            }
        }
        if !self.recovery.trim().is_empty() {
            let _ = write!(text, "\n\nRecovery:\n{}", self.recovery.trim());
        }
    }
}

#[must_use]
pub fn compact_contract<T: Tool + ?Sized>(tool: &T, summary: impl Into<String>) -> ToolContract {
    ToolContract {
        name: tool.name().to_string(),
        summary: summary.into(),
        usage: String::new(),
        schema: normalize_builtin_input_schema(tool.input_schema()),
        examples: Vec::new(),
        recovery: String::new(),
    }
}

/// Builds a complete model-facing contract for `tool`.
///
/// This constructor keeps provider descriptions consistent across built-in and
/// product-owned tools while closing every object in the supplied JSON Schema.
///
/// # Examples
/// ```
/// use mimir_tools::{explicit_contract, file_read::ReadFileTool};
///
/// let contract = explicit_contract(
///     &ReadFileTool,
///     "Read text files.",
///     "Use bounded line ranges for large files.",
///     &[r#"{"paths":["src/lib.rs"]}"#],
///     "Retry with an exact path when a file is missing.",
/// );
/// assert_eq!(contract.name, "read_file");
/// ```
#[must_use]
pub fn explicit_contract<T: Tool + ?Sized>(
    tool: &T,
    summary: impl Into<String>,
    usage: impl Into<String>,
    examples: &[&str],
    recovery: impl Into<String>,
) -> ToolContract {
    ToolContract {
        name: tool.name().to_string(),
        summary: summary.into(),
        usage: usage.into(),
        schema: normalize_builtin_input_schema(tool.input_schema()),
        examples: examples
            .iter()
            .map(|example| (*example).to_string())
            .collect(),
        recovery: recovery.into(),
    }
}

fn normalize_builtin_input_schema(mut schema: Value) -> Value {
    close_schema_objects(&mut schema);
    schema
}

fn close_schema_objects(schema: &mut Value) {
    match schema {
        Value::Object(map) => {
            if schema_describes_object(map) && !map.contains_key("additionalProperties") {
                map.insert("additionalProperties".to_string(), Value::Bool(false));
            }
            for value in map.values_mut() {
                close_schema_objects(value);
            }
        }
        Value::Array(values) => {
            for value in values {
                close_schema_objects(value);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {}
    }
}

fn schema_describes_object(map: &Map<String, Value>) -> bool {
    map.contains_key("properties") || schema_type_includes_object(map.get("type"))
}

fn schema_type_includes_object(schema_type: Option<&Value>) -> bool {
    match schema_type {
        Some(Value::String(kind)) => kind == "object",
        Some(Value::Array(kinds)) => kinds
            .iter()
            .any(|kind| kind.as_str().is_some_and(|kind| kind == "object")),
        Some(Value::Null | Value::Bool(_) | Value::Number(_) | Value::Object(_)) | None => false,
    }
}

#[async_trait]
pub trait Tool: Send + Sync + std::any::Any {
    fn name(&self) -> &str;

    fn presentation(&self, _input: &Value) -> ToolPresentation {
        ToolPresentation::new(ToolDisplayKind::Generic, self.name().replace('_', " "))
    }

    fn input_schema(&self) -> Value;

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::None
    }

    fn is_available(&self) -> bool {
        true
    }

    /// Why the provider is down, not that the tool is unsupported or hidden; calls then fail as `Unavailable`.
    fn outage(&self) -> Option<String> {
        None
    }

    /// Whether it uses the agent tree's file access; such calls in a parallel batch take it in call order (`CallOrder`).
    fn orders_file_access(&self) -> bool {
        false
    }

    /// Starts only after earlier file calls in a parallel batch finish; later calls do not wait for it.
    fn follows_earlier_file_access(&self) -> bool {
        false
    }

    /// The one file written, relative to `working_dir`; `None` if it writes none or several, or the file is outside.
    fn written_file(&self, _input: &Value, _working_dir: &std::path::Path) -> Option<String> {
        None
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult;

    fn contract(&self) -> ToolContract {
        compact_contract(self, self.name().replace('_', " "))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionLevel {
    None,
    ReadOnly,
    Write,
    Execute,
}
