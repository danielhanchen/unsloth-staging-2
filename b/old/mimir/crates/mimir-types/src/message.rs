// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::stream::StopReason;
use crate::usage::Usage;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

/// User-message details key for exact selected mention byte ranges.
pub const USER_SELECTED_MENTION_RANGES_KEY: &str = "selected_mention_ranges";

/// Lists delivered plugin notices as `[{plugin, key, title}]`, without the notice bodies.
pub const USER_PLUGIN_NOTICES_KEY: &str = "pluginNotices";

/// Retained as `Vec<PromptCommandSubagentCompletion>` independently of private model context.
pub const USER_SUBAGENT_COMPLETIONS_KEY: &str = "subagentCompletions";

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "camelCase")]
pub enum Role {
    User,
    Assistant,
    System,
    ToolResult,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ProviderMetadata {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub openai_responses: Option<OpenAiResponsesMetadata>,
}

impl ProviderMetadata {
    #[must_use]
    pub fn openai_responses(
        item_id: impl Into<String>,
        phase: Option<OpenAiResponsesPhase>,
    ) -> Self {
        Self {
            openai_responses: Some(OpenAiResponsesMetadata {
                item_id: item_id.into(),
                phase,
            }),
        }
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.openai_responses.is_none()
    }
}

/// `OpenAI` Responses metadata needed for lossless assistant replay.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct OpenAiResponsesMetadata {
    pub item_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub phase: Option<OpenAiResponsesPhase>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OpenAiResponsesPhase {
    Commentary,
    FinalAnswer,
}

#[expect(
    clippy::large_enum_variant,
    reason = "content blocks are persisted wire values; boxing only tool-call metadata would add API and allocation churn throughout every provider adapter"
)]
#[derive(Debug, Clone, PartialEq)]
pub enum ContentBlock {
    Text {
        text: String,
        provider_metadata: ProviderMetadata,
    },
    DisplayText {
        text: String,
    },
    ModelContext {
        text: String,
    },
    Image {
        source: ImageSource,
    },
    ToolCall {
        invocation: Option<crate::ToolInvocation>,
        id: String,
        name: String,
        arguments: Value,
        /// Exact provider text when the arguments were not valid JSON.
        raw_arguments: Option<String>,
        provider_data: Value,
        provider_metadata: ProviderMetadata,
    },
    Thinking {
        thinking: String,
        signature: String,
        kind: ThinkingKind,
        duration_ms: u64,
        provider_metadata: ProviderMetadata,
    },
    RedactedThinking {
        data: String,
    },
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum ThinkingKind {
    #[default]
    Hidden,
    Summary,
    /// Readable thinking emitted by the provider, excluding opaque replay artifacts.
    Full,
}

impl ThinkingKind {
    #[must_use]
    pub const fn is_visible(self) -> bool {
        matches!(self, Self::Summary | Self::Full)
    }
}

impl Serialize for ContentBlock {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut map = Map::new();
        match self {
            Self::Text {
                text,
                provider_metadata,
            } => {
                map.insert("type".into(), Value::String("text".into()));
                map.insert("text".into(), Value::String(text.clone()));
                insert_provider_metadata(&mut map, provider_metadata, &serializer)?;
            }
            Self::DisplayText { text } => {
                map.insert("type".into(), Value::String("displayText".into()));
                map.insert("text".into(), Value::String(text.clone()));
            }
            Self::ModelContext { text } => {
                map.insert("type".into(), Value::String("modelContext".into()));
                map.insert("text".into(), Value::String(text.clone()));
            }
            Self::Image { source } => {
                map.insert("type".into(), Value::String("image".into()));
                map.insert(
                    "source".into(),
                    serde_json::to_value(source).map_err(serde::ser::Error::custom)?,
                );
            }
            Self::ToolCall {
                raw_arguments,
                invocation,
                id,
                name,
                arguments,
                provider_data,
                provider_metadata,
            } => {
                map.insert("type".into(), Value::String("toolCall".into()));
                map.insert("id".into(), Value::String(id.clone()));
                map.insert("name".into(), Value::String(name.clone()));
                map.insert("arguments".into(), arguments.clone());
                if let Some(raw) = raw_arguments {
                    map.insert("rawArguments".into(), Value::String(raw.clone()));
                }
                if let Some(invocation) = invocation {
                    map.insert(
                        "invocation".into(),
                        serde_json::to_value(invocation).map_err(serde::ser::Error::custom)?,
                    );
                }
                if !provider_data.is_null() {
                    map.insert("providerData".into(), provider_data.clone());
                }
                insert_provider_metadata(&mut map, provider_metadata, &serializer)?;
            }
            Self::Thinking {
                thinking,
                signature,
                kind,
                duration_ms,
                provider_metadata,
            } => {
                map.insert("type".into(), Value::String("thinking".into()));
                map.insert("thinking".into(), Value::String(thinking.clone()));
                map.insert("durationMs".into(), Value::Number((*duration_ms).into()));
                if *kind != ThinkingKind::Hidden {
                    map.insert(
                        "kind".into(),
                        serde_json::to_value(kind).map_err(serde::ser::Error::custom)?,
                    );
                }
                if !signature.is_empty() {
                    map.insert("signature".into(), Value::String(signature.clone()));
                }
                insert_provider_metadata(&mut map, provider_metadata, &serializer)?;
            }
            Self::RedactedThinking { data } => {
                map.insert("type".into(), Value::String("redactedThinking".into()));
                map.insert("data".into(), Value::String(data.clone()));
            }
        }
        Value::Object(map).serialize(serializer)
    }
}

fn insert_provider_metadata<S>(
    map: &mut Map<String, Value>,
    metadata: &ProviderMetadata,
    _serializer: &S,
) -> std::result::Result<(), S::Error>
where
    S: Serializer,
{
    if !metadata.is_empty() {
        map.insert(
            "providerMetadata".into(),
            serde_json::to_value(metadata).map_err(serde::ser::Error::custom)?,
        );
    }
    Ok(())
}

impl<'de> Deserialize<'de> for ContentBlock {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let mut map = Map::<String, Value>::deserialize(deserializer)?;
        let block_type = map
            .remove("type")
            .and_then(|value| value.as_str().map(ToString::to_string))
            .unwrap_or_default();

        match block_type.as_str() {
            "text" => Ok(Self::Text {
                text: take_string(&mut map, "text")?,
                provider_metadata: optional_value(&mut map, "providerMetadata")?
                    .unwrap_or_default(),
            }),
            "displayText" => Ok(Self::DisplayText {
                text: take_string(&mut map, "text")?,
            }),
            "modelContext" => Ok(Self::ModelContext {
                text: take_string(&mut map, "text")?,
            }),
            "image" => Ok(Self::Image {
                source: take_value(&mut map, "source")?,
            }),
            "toolCall" => Ok(Self::ToolCall {
                raw_arguments: optional_value(&mut map, "rawArguments")?,
                invocation: optional_value(&mut map, "invocation")?,
                id: take_string(&mut map, "id")?,
                name: take_string(&mut map, "name")?,
                arguments: map.remove("arguments").unwrap_or(Value::Null),
                provider_data: map.remove("providerData").unwrap_or(Value::Null),
                provider_metadata: optional_value(&mut map, "providerMetadata")?
                    .unwrap_or_default(),
            }),
            "thinking" => Ok(Self::Thinking {
                thinking: take_string(&mut map, "thinking")?,
                kind: optional_value(&mut map, "kind")?.unwrap_or_default(),
                duration_ms: take_value(&mut map, "durationMs")?,
                signature: map
                    .remove("signature")
                    .and_then(|value| value.as_str().map(ToString::to_string))
                    .unwrap_or_default(),
                provider_metadata: optional_value(&mut map, "providerMetadata")?
                    .unwrap_or_default(),
            }),
            "redactedThinking" => Ok(Self::RedactedThinking {
                data: take_string(&mut map, "data")?,
            }),
            other => Err(serde::de::Error::custom(format!(
                "unsupported content block type `{other}`"
            ))),
        }
    }
}

fn take_string<E>(map: &mut Map<String, Value>, key: &str) -> std::result::Result<String, E>
where
    E: serde::de::Error,
{
    map.remove(key)
        .and_then(|value| value.as_str().map(ToString::to_string))
        .ok_or_else(|| E::custom(format!("missing field `{key}`")))
}

fn take_value<T, E>(map: &mut Map<String, Value>, key: &str) -> std::result::Result<T, E>
where
    T: for<'de> Deserialize<'de>,
    E: serde::de::Error,
{
    map.remove(key)
        .map(serde_json::from_value)
        .transpose()
        .map_err(E::custom)?
        .ok_or_else(|| E::custom(format!("missing field `{key}`")))
}

fn optional_value<T, E>(
    map: &mut Map<String, Value>,
    key: &str,
) -> std::result::Result<Option<T>, E>
where
    T: for<'de> Deserialize<'de>,
    E: serde::de::Error,
{
    map.remove(key)
        .map(serde_json::from_value)
        .transpose()
        .map_err(E::custom)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum ToolResultContent {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

pub const IMAGE_SOURCE_TYPE_BASE64: &str = "base64";
pub const IMAGE_SOURCE_TYPE_LOCAL_PATH: &str = "local_path";
pub const IMAGE_SOURCE_TYPE_SESSION_ARTIFACT: &str = "session_artifact";

/// Details key for guidance that is sent to models only.
pub const TOOL_RESULT_MODEL_GUIDANCE_KEY: &str = "model_guidance";

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ImageDetail {
    Auto,
    Low,
    High,
}

impl ImageDetail {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Low => "low",
            Self::High => "high",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ImageSource {
    #[serde(rename = "type")]
    pub source_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<ImageDetail>,
}

impl ImageSource {
    #[must_use]
    pub fn base64(
        media_type: impl Into<String>,
        data: impl Into<String>,
        detail: Option<ImageDetail>,
    ) -> Self {
        Self {
            source_type: IMAGE_SOURCE_TYPE_BASE64.to_string(),
            media_type: Some(media_type.into()),
            data: Some(data.into()),
            url: None,
            detail,
        }
    }

    #[must_use]
    pub fn local_path(path: impl Into<String>, detail: Option<ImageDetail>) -> Self {
        Self {
            source_type: IMAGE_SOURCE_TYPE_LOCAL_PATH.to_string(),
            media_type: None,
            data: None,
            url: Some(path.into()),
            detail,
        }
    }

    #[must_use]
    pub fn session_artifact(path: impl Into<String>, detail: Option<ImageDetail>) -> Self {
        Self {
            source_type: IMAGE_SOURCE_TYPE_SESSION_ARTIFACT.to_string(),
            media_type: None,
            data: None,
            url: Some(path.into()),
            detail,
        }
    }

    #[must_use]
    pub fn local_source_path(&self) -> Option<&str> {
        matches!(
            self.source_type.as_str(),
            IMAGE_SOURCE_TYPE_LOCAL_PATH | IMAGE_SOURCE_TYPE_SESSION_ARTIFACT
        )
        .then(|| self.url.as_deref().filter(|path| !path.trim().is_empty()))?
    }
}

#[expect(
    clippy::large_enum_variant,
    reason = "tool-result messages retain structured display and recovery data; boxing the optional token anchor keeps assistant growth off the enum"
)]
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "role", rename_all = "camelCase")]
pub enum Message {
    User(UserMessage),
    Assistant(AssistantMessage),
    System(SystemMessage),
    ToolResult(ToolResultMessage),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UserMessage {
    pub content: MessageContent,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub details: Value,
}

/// Provider-confirmed token boundary for the exact request that produced an assistant message.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RequestTokenAnchor {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_accounting: Option<String>,
    pub confirmed_prompt_tokens: u64,
    pub local_prompt_tokens: u64,
    pub local_messages_tokens: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AssistantMessage {
    pub content: MessageContent,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_token_anchor: Option<Box<RequestTokenAnchor>>,
    #[serde(rename = "stopReason", skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<StopReason>,
    #[serde(
        default,
        rename = "providerData",
        skip_serializing_if = "Value::is_null"
    )]
    pub provider_data: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SystemMessage {
    pub content: MessageContent,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolResultMessage {
    #[serde(rename = "toolCallId")]
    pub tool_call_id: String,
    #[serde(rename = "toolName")]
    pub tool_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invocation_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presentation: Option<crate::ToolPresentation>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub display_content: Vec<crate::DisplayContent>,
    pub content: ToolResultContent,
    #[serde(rename = "isError")]
    pub is_error: bool,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub details: Value,
    /// Absent in journals written before Mimir recorded outcomes. Never model context.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcome: Option<ToolOutcome>,
}

/// How a tool call ended, decided by the runner and never read back from output.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ToolOutcome {
    Completed,
    Failed,
    /// The person declined the call, with what they typed, if anything.
    Denied {
        reason: Option<String>,
    },
    /// A plugin deny, a shell launch refusal or Mimir's approval guard refused the call before it ran.
    Refused {
        reason: String,
    },
    Cancelled,
}

impl ToolResultMessage {
    #[must_use]
    pub fn display_content_text(&self) -> String {
        tool_result_content_text(&self.content)
    }

    #[must_use]
    pub fn model_content_text(&self) -> String {
        append_model_guidance(self.display_content_text(), &self.details)
    }

    #[must_use]
    pub fn model_content_blocks(&self) -> Vec<ContentBlock> {
        let mut blocks = match &self.content {
            ToolResultContent::Text(text) => vec![ContentBlock::Text {
                text: text.clone(),
                provider_metadata: ProviderMetadata::default(),
            }],
            ToolResultContent::Blocks(blocks) => blocks.clone(),
        };
        if let Some(guidance) = model_guidance(&self.details) {
            blocks.push(ContentBlock::ModelContext {
                text: guidance.to_string(),
            });
        }
        blocks
    }

    #[must_use]
    pub fn has_model_images(&self) -> bool {
        match &self.content {
            ToolResultContent::Text(_) => false,
            ToolResultContent::Blocks(blocks) => blocks
                .iter()
                .any(|block| matches!(block, ContentBlock::Image { .. })),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct MessageMetadata {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_token_anchor: Option<Box<RequestTokenAnchor>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<StopReason>,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub provider_data: Value,
}

impl Message {
    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self::User(UserMessage {
            content: MessageContent::Text(content.into()),
            details: Value::Null,
        })
    }

    #[must_use]
    pub fn user_with_details(content: impl Into<String>, details: Value) -> Self {
        Self::User(UserMessage {
            content: MessageContent::Text(content.into()),
            details,
        })
    }

    #[must_use]
    pub fn user_blocks(blocks: Vec<ContentBlock>) -> Self {
        Self::User(UserMessage {
            content: MessageContent::Blocks(blocks),
            details: Value::Null,
        })
    }

    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::Assistant(AssistantMessage {
            content: MessageContent::Text(content.into()),
            model: None,
            usage: None,

            request_token_anchor: None,
            stop_reason: None,
            provider_data: Value::Null,
        })
    }

    #[must_use]
    pub fn assistant_blocks(blocks: Vec<ContentBlock>) -> Self {
        Self::Assistant(AssistantMessage {
            content: MessageContent::Blocks(blocks),
            model: None,
            usage: None,

            request_token_anchor: None,
            stop_reason: None,
            provider_data: Value::Null,
        })
    }

    #[must_use]
    pub fn assistant_with_metadata(content: MessageContent, metadata: MessageMetadata) -> Self {
        Self::Assistant(AssistantMessage {
            content,
            model: metadata.model,
            usage: metadata.usage,

            request_token_anchor: metadata.request_token_anchor,
            stop_reason: metadata.stop_reason,
            provider_data: metadata.provider_data,
        })
    }

    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self::System(SystemMessage {
            content: MessageContent::Text(content.into()),
        })
    }

    #[must_use]
    pub fn tool_result(
        tool_call_id: impl Into<String>,
        tool_name: impl Into<String>,
        content: impl Into<String>,
        is_error: bool,
    ) -> Self {
        Self::ToolResult(ToolResultMessage {
            tool_call_id: tool_call_id.into(),
            tool_name: tool_name.into(),
            invocation_id: None,
            presentation: None,
            display_content: Vec::new(),
            content: ToolResultContent::Text(content.into()),
            is_error,
            details: Value::Null,
            outcome: None,
        })
    }

    #[must_use]
    pub fn tool_result_with_details(
        tool_call_id: impl Into<String>,
        tool_name: impl Into<String>,
        content: ToolResultContent,
        is_error: bool,
        details: Value,
    ) -> Self {
        Self::ToolResult(ToolResultMessage {
            tool_call_id: tool_call_id.into(),
            tool_name: tool_name.into(),
            invocation_id: None,
            presentation: None,
            display_content: Vec::new(),
            content,
            is_error,
            details,
            outcome: None,
        })
    }

    #[must_use]
    pub const fn role(&self) -> Role {
        match self {
            Self::User(_) => Role::User,
            Self::Assistant(_) => Role::Assistant,
            Self::System(_) => Role::System,
            Self::ToolResult(_) => Role::ToolResult,
        }
    }

    #[must_use]
    pub const fn content(&self) -> Option<&MessageContent> {
        match self {
            Self::User(message) => Some(&message.content),
            Self::Assistant(message) => Some(&message.content),
            Self::System(message) => Some(&message.content),
            Self::ToolResult(_) => None,
        }
    }

    pub fn content_mut(&mut self) -> Option<&mut MessageContent> {
        match self {
            Self::User(message) => Some(&mut message.content),
            Self::Assistant(message) => Some(&mut message.content),
            Self::System(message) => Some(&mut message.content),
            Self::ToolResult(_) => None,
        }
    }

    #[must_use]
    pub fn metadata(&self) -> Option<MessageMetadata> {
        match self {
            Self::Assistant(message) => Some(MessageMetadata {
                model: message.model.clone(),
                usage: message.usage.clone(),

                request_token_anchor: message.request_token_anchor.clone(),
                stop_reason: message.stop_reason.clone(),
                provider_data: message.provider_data.clone(),
            }),
            _ => None,
        }
    }

    #[must_use]
    pub fn get_text(&self) -> Option<&str> {
        match self {
            Self::ToolResult(message) => match &message.content {
                ToolResultContent::Text(text) => Some(text.as_str()),
                ToolResultContent::Blocks(blocks) => blocks.iter().find_map(text_block),
            },
            _ => match self.content()? {
                MessageContent::Text(text) => Some(text.as_str()),
                MessageContent::Blocks(blocks) => blocks.iter().find_map(text_block),
            },
        }
    }

    #[must_use]
    pub fn display_text(&self) -> String {
        match self {
            Self::ToolResult(message) => message.display_content_text(),
            _ => match self.content() {
                Some(MessageContent::Text(text)) => text.clone(),
                Some(MessageContent::Blocks(blocks)) => blocks
                    .iter()
                    .filter_map(display_text_block)
                    .collect::<Vec<_>>()
                    .join(""),
                None => String::new(),
            },
        }
    }

    #[must_use]
    pub fn model_text(&self) -> String {
        match self {
            Self::ToolResult(message) => message.model_content_text(),
            _ => match self.content() {
                Some(MessageContent::Text(text)) => text.clone(),
                Some(MessageContent::Blocks(blocks)) => blocks
                    .iter()
                    .filter_map(model_text_block)
                    .collect::<Vec<_>>()
                    .join(""),
                None => String::new(),
            },
        }
    }

    #[must_use]
    pub fn get_tool_call_blocks(&self) -> Vec<&ContentBlock> {
        match self.content() {
            Some(MessageContent::Blocks(blocks)) => blocks
                .iter()
                .filter(|block| matches!(block, ContentBlock::ToolCall { .. }))
                .collect(),
            _ => Vec::new(),
        }
    }

    #[must_use]
    pub fn has_tool_call(&self) -> bool {
        !self.get_tool_call_blocks().is_empty()
    }

    #[must_use]
    pub fn content_blocks(&self) -> Vec<ContentBlock> {
        match self.content() {
            Some(MessageContent::Text(text)) => vec![ContentBlock::Text {
                text: text.clone(),
                provider_metadata: ProviderMetadata::default(),
            }],
            Some(MessageContent::Blocks(blocks)) => blocks.clone(),
            None => Vec::new(),
        }
    }

    #[must_use]
    pub const fn as_tool_result(&self) -> Option<&ToolResultMessage> {
        match self {
            Self::ToolResult(message) => Some(message),
            _ => None,
        }
    }
}

fn text_block(block: &ContentBlock) -> Option<&str> {
    display_text_block(block)
}

fn display_text_block(block: &ContentBlock) -> Option<&str> {
    match block {
        ContentBlock::Text { text, .. } | ContentBlock::DisplayText { text } => Some(text.as_str()),
        _ => None,
    }
}

fn model_text_block(block: &ContentBlock) -> Option<&str> {
    match block {
        ContentBlock::Text { text, .. } | ContentBlock::ModelContext { text } => {
            Some(text.as_str())
        }
        _ => None,
    }
}

fn tool_result_content_text(content: &ToolResultContent) -> String {
    match content {
        ToolResultContent::Text(text) => text.clone(),
        ToolResultContent::Blocks(blocks) => blocks
            .iter()
            .filter_map(text_block)
            .collect::<Vec<_>>()
            .join(""),
    }
}

fn append_model_guidance(mut content: String, details: &Value) -> String {
    let Some(guidance) = model_guidance(details) else {
        return content;
    };

    if !content.trim().is_empty() {
        content.push_str("\n\n");
    }
    content.push_str(guidance);
    content
}

fn model_guidance(details: &Value) -> Option<&str> {
    details
        .get(TOOL_RESULT_MODEL_GUIDANCE_KEY)
        .and_then(Value::as_str)
        .filter(|guidance| !guidance.trim().is_empty())
}
