// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Images must arrive pre-processed from the central agent; raw URLs or missing media types are omitted, no fallback.

use mimir_types::{ContentBlock, ImageSource, Message, MessageContent, ToolResultMessage};

/// Returns None for unprepared sources: the central agent must supply base64 data and a media type.
pub(crate) fn image_source_data_url(source: &ImageSource) -> Option<String> {
    let data = source.data.as_deref().filter(|data| !data.is_empty())?;
    let media_type = source.media_type.as_deref()?; // No fallback to image/png

    Some(format!("data:{media_type};base64,{data}"))
}

pub(crate) fn image_source_media_type(source: &ImageSource) -> Option<&str> {
    source
        .media_type
        .as_deref()
        .filter(|media_type| !media_type.is_empty())
}
pub(crate) fn responses_user_message_item(message: &Message) -> serde_json::Value {
    let image_sources = message_image_sources(message);
    if image_sources.is_empty() {
        return serde_json::json!({
            "role": "user",
            "content": [{
                "type": "input_text",
                "text": message.model_text(),
            }],
        });
    }

    let mut content = Vec::new();
    let text = message.model_text();
    if !text.is_empty() {
        content.push(serde_json::json!({ "type": "input_text", "text": text }));
    }
    content.extend(
        image_sources
            .into_iter()
            .filter_map(responses_image_content),
    );
    serde_json::json!({
        "role": "user",
        "content": content,
    })
}

pub(crate) fn responses_tool_result_output(tool_result: &ToolResultMessage) -> serde_json::Value {
    if !tool_result.has_model_images() {
        let text = tool_result.model_content_text();
        return serde_json::json!(if text.trim().is_empty() {
            "(no output)"
        } else {
            &text
        });
    }

    serde_json::Value::Array(responses_content_blocks(
        &tool_result.model_content_blocks(),
    ))
}

fn responses_content_blocks(blocks: &[ContentBlock]) -> Vec<serde_json::Value> {
    blocks
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text, .. } | ContentBlock::ModelContext { text } => {
                Some(serde_json::json!({ "type": "input_text", "text": text }))
            }
            ContentBlock::Image { source } => responses_image_content(source),
            ContentBlock::DisplayText { .. }
            | ContentBlock::ToolCall { .. }
            | ContentBlock::Thinking { .. }
            | ContentBlock::RedactedThinking { .. } => None,
        })
        .collect()
}

fn responses_image_content(source: &ImageSource) -> Option<serde_json::Value> {
    let data_url = image_source_data_url(source)?;
    let mut content = serde_json::json!({
        "type": "input_image",
        "image_url": data_url,
    });
    if let Some(detail) = source.detail {
        content["detail"] = serde_json::json!(detail.as_str());
    }
    Some(content)
}

fn message_image_sources(message: &Message) -> Vec<&ImageSource> {
    match message.content() {
        Some(MessageContent::Blocks(blocks)) => blocks
            .iter()
            .filter_map(|block| {
                if let ContentBlock::Image { source } = block {
                    Some(source)
                } else {
                    None
                }
            })
            .collect(),
        _ => Vec::new(),
    }
}
