// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::BTreeMap,
    fmt::{self, Display},
    path::PathBuf,
    process::{ExitStatus, Stdio},
    time::Duration,
};

use regex::Regex;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;
use tokio::io::AsyncWriteExt;

const DEFAULT_COMMAND_TIMEOUT_SECONDS: u64 = 30;
const DENY_EXIT_CODE: i32 = 2;

/// Spellings must stay compatible with existing `hooks.json` files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CommandPoint {
    TurnStart,
    BeforeModelRequest,
    AfterModelResponse,
    TurnComplete,
    PreToolUse,
    PostToolUse,
    PostToolBatch,
}

impl CommandPoint {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TurnStart => "TurnStart",
            Self::BeforeModelRequest => "BeforeModelRequest",
            Self::AfterModelResponse => "AfterModelResponse",
            Self::TurnComplete => "TurnComplete",
            Self::PreToolUse => "PreToolUse",
            Self::PostToolUse => "PostToolUse",
            Self::PostToolBatch => "PostToolBatch",
        }
    }

    fn parse(value: &str) -> Option<Self> {
        let normalized = value
            .chars()
            .filter(|character| !matches!(character, '_' | '-' | ' '))
            .flat_map(char::to_lowercase)
            .collect::<String>();
        match normalized.as_str() {
            "turnstart" => Some(Self::TurnStart),
            "beforemodelrequest" => Some(Self::BeforeModelRequest),
            "aftermodelresponse" => Some(Self::AfterModelResponse),
            "turncomplete" => Some(Self::TurnComplete),
            "pretooluse" => Some(Self::PreToolUse),
            "posttooluse" => Some(Self::PostToolUse),
            "posttoolbatch" => Some(Self::PostToolBatch),
            _ => None,
        }
    }
}

impl Display for CommandPoint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl Serialize for CommandPoint {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for CommandPoint {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Self::parse(&value).ok_or_else(|| {
            serde::de::Error::custom(format!("unknown command interception point {value:?}"))
        })
    }
}

/// Serialized payload of the configured process protocol.
#[derive(Debug, Clone, Serialize)]
pub struct CommandInput {
    pub event: CommandPoint,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cwd: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_input: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_result: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_is_error: Option<bool>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_batch: Vec<CommandToolResult>,
    pub turn: u32,
    pub message_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<Value>,
}

impl CommandInput {
    #[must_use]
    pub fn new(event: CommandPoint, turn: u32, message_count: usize) -> Self {
        Self {
            event,
            session_id: None,
            cwd: None,
            tool_id: None,
            tool_name: None,
            tool_input: None,
            file_path: None,
            tool_result: None,
            tool_is_error: None,
            tool_batch: Vec::new(),
            turn,
            message_count,
            model: None,
        }
    }

    fn matcher_value(&self) -> &str {
        self.tool_name
            .as_deref()
            .or_else(|| {
                self.model
                    .as_ref()
                    .and_then(|model| model.get("model"))
                    .and_then(Value::as_str)
            })
            .unwrap_or_else(|| self.event.as_str())
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct CommandToolResult {
    pub tool_name: String,
    pub tool_input: Value,
    pub tool_result: String,
    pub tool_is_error: bool,
}

/// The CLI maps this to the authority the interception point permits.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum CommandDecision {
    #[default]
    NoOpinion,
    Allow,
    Deny {
        reason: String,
    },
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct CommandOutput {
    pub decision: CommandDecision,
    pub updated_input: Option<Value>,
    pub context: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommandFile {
    #[serde(default)]
    pub hooks: BTreeMap<CommandPoint, Vec<CommandDefinition>>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommandDefinition {
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    pub name: Option<String>,
    pub matcher: Option<String>,
    pub command: String,
    #[serde(default = "default_timeout_seconds", rename = "timeoutSeconds")]
    pub timeout_seconds: u64,
}

const fn default_enabled() -> bool {
    true
}

fn default_timeout_seconds() -> u64 {
    DEFAULT_COMMAND_TIMEOUT_SECONDS
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandConfigurationError(String);

impl Display for CommandConfigurationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for CommandConfigurationError {}

#[derive(Debug, Clone)]
pub struct CommandProcess {
    enabled: bool,
    name: String,
    point: CommandPoint,
    matcher: Option<Regex>,
    command: String,
    timeout: Duration,
    source: Option<String>,
}

impl CommandProcess {
    pub fn from_definition_with_source(
        point: CommandPoint,
        definition: CommandDefinition,
        source: Option<String>,
    ) -> Result<Self, CommandConfigurationError> {
        let command = definition.command.trim().to_string();
        if command.is_empty() {
            return Err(CommandConfigurationError(format!(
                "Ignoring {point} command: command must not be empty"
            )));
        }
        if definition.timeout_seconds == 0 {
            return Err(CommandConfigurationError(format!(
                "Ignoring {point} command {command:?}: timeoutSeconds must be greater than zero"
            )));
        }
        let matcher = definition
            .matcher
            .as_deref()
            .map(Regex::new)
            .transpose()
            .map_err(|error| {
                CommandConfigurationError(format!(
                    "Ignoring {point} command {command:?}: invalid matcher: {error}"
                ))
            })?;
        let name = definition
            .name
            .map(|name| name.trim().to_string())
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| fallback_name(&command));
        Ok(Self {
            enabled: definition.enabled,
            name,
            point,
            matcher,
            command,
            timeout: Duration::from_secs(definition.timeout_seconds),
            source,
        })
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub const fn point(&self) -> CommandPoint {
        self.point
    }

    #[must_use]
    pub fn source(&self) -> Option<&str> {
        self.source.as_deref()
    }

    /// Spawn, I/O, timeout, non-denial status and malformed stdout fail open: they return no opinion.
    pub async fn run(&self, input: &CommandInput) -> CommandOutput {
        if !self.enabled
            || self.point != input.event
            || self
                .matcher
                .as_ref()
                .is_some_and(|matcher| !matcher.is_match(input.matcher_value()))
        {
            return CommandOutput::default();
        }
        match tokio::time::timeout(self.timeout, self.execute_once(input)).await {
            Err(_) => {
                tracing::warn!(command = %self.name, "Command interception timed out");
                CommandOutput::default()
            }
            Ok(Err(error)) => {
                tracing::warn!(command = %self.name, error = %error, "Command interception failed");
                CommandOutput::default()
            }
            Ok(Ok(output)) => {
                self.output_from_process(output.status, &output.stdout, &output.stderr)
            }
        }
    }

    async fn execute_once(&self, input: &CommandInput) -> std::io::Result<std::process::Output> {
        let mut command = tokio::process::Command::new(shell_program());
        command
            .args(shell_args(&self.command))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if let Some(cwd) = &input.cwd {
            command.current_dir(cwd);
        }
        apply_env(input, &mut command);

        let mut child = command.spawn()?;
        if let Some(mut stdin) = child.stdin.take() {
            let payload =
                serde_json::to_vec(&command_payload(input)).map_err(std::io::Error::other)?;
            stdin.write_all(&payload).await?;
        }
        child.wait_with_output().await
    }

    fn output_from_process(
        &self,
        status: ExitStatus,
        stdout: &[u8],
        stderr: &[u8],
    ) -> CommandOutput {
        if status.success() {
            return parse_stdout(&self.name, stdout);
        }
        let reason = output_body(stdout, stderr);
        if status.code() == Some(DENY_EXIT_CODE) {
            return CommandOutput {
                decision: CommandDecision::Deny {
                    reason: reason.unwrap_or_else(|| format!("Denied by {}", self.name)),
                },
                ..CommandOutput::default()
            };
        }
        tracing::warn!(
            command = %self.name,
            status = ?status.code(),
            body = %reason.as_deref().unwrap_or_default(),
            "Command interception returned non-zero status"
        );
        CommandOutput::default()
    }
}

fn command_payload(input: &CommandInput) -> CommandInput {
    let mut input = input.clone();
    if input.file_path.is_none() {
        input.file_path = input
            .tool_input
            .as_ref()
            .and_then(tool_input_file_path)
            .map(str::to_string);
    }
    input
}

fn apply_env(input: &CommandInput, command: &mut tokio::process::Command) {
    command
        .env("MIMIR", "1")
        .env("AGENT", "mimir")
        .env("AI_AGENT", "mimir")
        .env("MIMIR_HOOK_EVENT", input.event.as_str());
    if let Some(session_id) = &input.session_id {
        command.env("MIMIR_HOOK_SESSION_ID", session_id);
    }
    if let Some(cwd) = &input.cwd {
        command.env("MIMIR_HOOK_CWD", cwd);
    }
    if let Some(tool_name) = &input.tool_name {
        command.env("MIMIR_HOOK_TOOL_NAME", tool_name);
    }
    if let Some(command_text) = input
        .tool_input
        .as_ref()
        .and_then(|value| value.get("command"))
        .and_then(Value::as_str)
    {
        command.env("MIMIR_HOOK_TOOL_INPUT_COMMAND", command_text);
    }
    if let Some(file_path) = input.tool_input.as_ref().and_then(tool_input_file_path) {
        command.env("MIMIR_HOOK_TOOL_INPUT_FILE_PATH", file_path);
    }
}

fn fallback_name(command: &str) -> String {
    let mut preview = command.chars().take(40).collect::<String>();
    if command.chars().count() > 40 {
        preview.push('…');
    }
    format!("command:{preview}")
}

fn tool_input_file_path(input: &Value) -> Option<&str> {
    input
        .get("path")
        .or_else(|| input.get("file_path"))
        .or_else(|| input.get("path_abs"))
        .and_then(Value::as_str)
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ProcessEnvelope {
    decision: Option<String>,
    reason: Option<String>,
    #[serde(default)]
    updated_input: Option<Value>,
    context: Option<ContextEnvelope>,
    #[serde(default)]
    additional_context: Option<String>,
    #[serde(default)]
    hook_specific_output: Option<SpecificEnvelope>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SpecificEnvelope {
    #[serde(default)]
    additional_context: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ContextEnvelope {
    One(String),
    Many(Vec<String>),
}

fn parse_stdout(name: &str, stdout: &[u8]) -> CommandOutput {
    let text = String::from_utf8_lossy(stdout);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return CommandOutput::default();
    }
    let envelope = match serde_json::from_str::<ProcessEnvelope>(trimmed) {
        Ok(envelope) => envelope,
        Err(error) => {
            tracing::warn!(command = %name, error = %error, "Ignoring command interception stdout because it is not a valid process envelope");
            return CommandOutput::default();
        }
    };
    let decision = match envelope
        .decision
        .as_deref()
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        None | Some("continue" | "none" | "noop" | "no_op") => CommandDecision::NoOpinion,
        Some("allow") => CommandDecision::Allow,
        Some("deny" | "block") => CommandDecision::Deny {
            reason: envelope
                .reason
                .unwrap_or_else(|| format!("Denied by {name}")),
        },
        Some(other) => {
            tracing::warn!(command = %name, decision = other, "Ignoring unknown command interception decision");
            CommandDecision::NoOpinion
        }
    };
    let mut context = Vec::new();
    if let Some(value) = envelope.additional_context {
        push_context(&mut context, value);
    }
    if let Some(value) = envelope
        .hook_specific_output
        .and_then(|output| output.additional_context)
    {
        push_context(&mut context, value);
    }
    if let Some(values) = envelope.context {
        match values {
            ContextEnvelope::One(value) => push_context(&mut context, value),
            ContextEnvelope::Many(values) => {
                for value in values {
                    push_context(&mut context, value);
                }
            }
        }
    }
    CommandOutput {
        decision,
        updated_input: envelope.updated_input,
        context,
    }
}

fn push_context(context: &mut Vec<String>, value: String) {
    let trimmed = value.trim();
    if !trimmed.is_empty() {
        if trimmed.len() == value.len() {
            context.push(value);
        } else {
            context.push(trimmed.to_owned());
        }
    }
}

fn output_body(stdout: &[u8], stderr: &[u8]) -> Option<String> {
    let stderr = String::from_utf8_lossy(stderr);
    let stderr = stderr.trim();
    if !stderr.is_empty() {
        return Some(stderr.to_string());
    }
    let stdout = String::from_utf8_lossy(stdout);
    let stdout = stdout.trim();
    (!stdout.is_empty()).then(|| stdout.to_string())
}

fn shell_program() -> &'static str {
    if cfg!(windows) { "cmd" } else { "sh" }
}

fn shell_args(command: &str) -> [&str; 2] {
    if cfg!(windows) {
        ["/C", command]
    } else {
        ["-c", command]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn disabled_definition_does_not_launch_a_process() {
        let parsed: CommandDefinition =
            serde_json::from_str(r#"{"command":"echo launched"}"#).unwrap();
        assert!(parsed.enabled);
        let marker = std::env::temp_dir().join(format!(
            "mimir-disabled-hook-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let process = CommandProcess::from_definition_with_source(
            CommandPoint::PreToolUse,
            CommandDefinition {
                enabled: false,
                command: format!("echo launched > \"{}\"", marker.display()),
                ..parsed
            },
            None,
        )
        .unwrap();
        let output = process
            .run(&CommandInput::new(CommandPoint::PreToolUse, 0, 0))
            .await;
        let launched = marker.exists();
        if launched {
            std::fs::remove_file(&marker).unwrap();
        }
        assert!(
            !launched,
            "disabled command created its process-side marker"
        );
        assert_eq!(output, CommandOutput::default());
    }

    fn definition(command: &str) -> CommandDefinition {
        CommandDefinition {
            enabled: true,
            name: Some("test".to_string()),
            matcher: None,
            command: command.to_string(),
            timeout_seconds: 5,
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn command_process_can_deny_with_exit_code() {
        let process = CommandProcess::from_definition_with_source(
            CommandPoint::PreToolUse,
            CommandDefinition {
                enabled: true,
                matcher: Some("^shell$".to_string()),
                command: "cat >/dev/null; echo blocked >&2; exit 2".to_string(),
                ..definition("unused")
            },
            None,
        )
        .unwrap();
        let mut input = CommandInput::new(CommandPoint::PreToolUse, 1, 1);
        input.tool_name = Some("shell".to_string());
        let output = process.run(&input).await;
        assert_eq!(
            output.decision,
            CommandDecision::Deny {
                reason: "blocked".to_string()
            }
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn command_process_parses_rewrite_and_context() {
        let process = CommandProcess::from_definition_with_source(
            CommandPoint::PreToolUse,
            definition(r#"cat >/dev/null; printf '%s' '{"decision":"allow","updatedInput":{"command":"echo safe"},"context":["note"]}'"#),
            None,
        )
        .unwrap();
        let output = process
            .run(&CommandInput::new(CommandPoint::PreToolUse, 1, 1))
            .await;
        assert_eq!(output.decision, CommandDecision::Allow);
        assert_eq!(
            output.updated_input,
            Some(json!({ "command": "echo safe" }))
        );
        assert_eq!(output.context, ["note"]);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn timeout_is_intentionally_fail_open() {
        let process = CommandProcess::from_definition_with_source(
            CommandPoint::PreToolUse,
            CommandDefinition {
                enabled: true,
                timeout_seconds: 1,
                ..definition(
                    r#"sleep 3; printf '%s' '{"decision":"allow","context":["completed"]}'"#,
                )
            },
            None,
        )
        .unwrap();
        let input = CommandInput::new(CommandPoint::PreToolUse, 1, 1);
        let output = tokio::time::timeout(Duration::from_secs(2), process.run(&input))
            .await
            .expect("configured timeout must return before the command completes");
        assert_eq!(output, CommandOutput::default());
    }
}
