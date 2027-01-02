// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use serde::{Deserialize, Serialize};

use crate::ImageSource;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DisplayContent {
    Text {
        text: String,
    },
    Image {
        source: ImageSource,
    },
    Audio {
        data: String,
        mime_type: String,
    },
    ResourceText {
        uri: String,
        mime_type: Option<String>,
        text: String,
    },
    ResourceBlob {
        uri: String,
        mime_type: Option<String>,
        blob: String,
    },
    ResourceLink {
        uri: String,
        name: String,
        title: Option<String>,
        description: Option<String>,
        mime_type: Option<String>,
        size: Option<u64>,
    },
}

impl DisplayContent {
    #[must_use]
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }
}

pub const MAX_DISPLAY_BLOCKS: usize = 64;
pub const MAX_DISPLAY_BYTES: usize = 24 * 1024 * 1024;
pub const MAX_DISPLAY_TEXT_BYTES: usize = 256 * 1024;
pub const MAX_DISPLAY_FIELD_BYTES: usize = 4 * 1024;

/// Binary blocks are kept whole or omitted; text truncation is UTF-8-safe and always identified.
#[must_use]
pub fn bounded_display_content(blocks: Vec<DisplayContent>) -> Vec<DisplayContent> {
    let mut output = Vec::new();
    let mut bytes = 0usize;
    let mut truncated = false;
    for mut block in blocks {
        bound_block(&mut block, &mut truncated);
        let size = serde_json::to_vec(&block).map_or(usize::MAX, |value| value.len());
        if output.len() >= MAX_DISPLAY_BLOCKS - 1
            || bytes.saturating_add(size) > MAX_DISPLAY_BYTES - 128
        {
            truncated = true;
            continue;
        }
        bytes += size;
        output.push(block);
    }
    if truncated {
        output.push(DisplayContent::text("Tool display content was truncated."));
    }
    output
}

fn bound_text(value: &mut String, limit: usize, truncated: &mut bool) {
    if value.len() > limit {
        const MARKER: &str = "…[truncated]";
        let end =
            crate::text::prefix_bytes_on_char_boundary(value, limit.saturating_sub(MARKER.len()))
                .len();
        value.truncate(end);
        value.push_str(MARKER);
        *truncated = true;
    }
}

fn bound_optional(value: &mut Option<String>, limit: usize, truncated: &mut bool) {
    if let Some(value) = value {
        bound_text(value, limit, truncated);
    }
}

fn bound_block(block: &mut DisplayContent, truncated: &mut bool) {
    match block {
        DisplayContent::Text { text } => bound_text(text, MAX_DISPLAY_TEXT_BYTES, truncated),
        DisplayContent::Image { source } => {
            bound_optional(&mut source.media_type, MAX_DISPLAY_FIELD_BYTES, truncated);
            bound_optional(&mut source.url, MAX_DISPLAY_FIELD_BYTES, truncated);
        }
        DisplayContent::Audio { mime_type, .. } => {
            bound_text(mime_type, MAX_DISPLAY_FIELD_BYTES, truncated);
        }
        DisplayContent::ResourceText {
            uri,
            mime_type,
            text,
        } => {
            bound_text(uri, MAX_DISPLAY_FIELD_BYTES, truncated);
            bound_optional(mime_type, MAX_DISPLAY_FIELD_BYTES, truncated);
            bound_text(text, MAX_DISPLAY_TEXT_BYTES, truncated);
        }
        DisplayContent::ResourceBlob { uri, mime_type, .. } => {
            bound_text(uri, MAX_DISPLAY_FIELD_BYTES, truncated);
            bound_optional(mime_type, MAX_DISPLAY_FIELD_BYTES, truncated);
        }
        DisplayContent::ResourceLink {
            uri,
            name,
            title,
            description,
            mime_type,
            ..
        } => {
            bound_text(uri, MAX_DISPLAY_FIELD_BYTES, truncated);
            bound_text(name, MAX_DISPLAY_FIELD_BYTES, truncated);
            bound_optional(title, MAX_DISPLAY_FIELD_BYTES, truncated);
            bound_optional(description, MAX_DISPLAY_TEXT_BYTES, truncated);
            bound_optional(mime_type, MAX_DISPLAY_FIELD_BYTES, truncated);
        }
    }
}
