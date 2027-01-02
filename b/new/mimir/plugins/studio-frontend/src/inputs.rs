// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::protocol::{Error, MAX_PATH};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use mimir_plugin_sdk::raw::{input, session_control as api};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::Cursor;

pub const MAX_IMAGES: usize = 4;
pub const MAX_IMAGE_BYTES: usize = 10 * 1024 * 1024;
pub const MAX_TOTAL_IMAGE_BYTES: usize = 20 * 1024 * 1024;
const MAX_MENTIONS: usize = 64;
const MAX_IMAGE_DIMENSION: u32 = 4096;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkillMention {
    pub name: String,
    pub path: Option<String>,
    pub start: u64,
    pub end: u64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SubagentMention {
    pub name: String,
    pub start: u64,
    pub end: u64,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileKind {
    File,
    Directory,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileMention {
    pub path: String,
    pub kind: FileKind,
    pub start: u64,
    pub end: u64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Image {
    pub mime_type: String,
    pub data: String,
    // Display metadata only, not a filesystem source.
    pub name: Option<String>,
}

fn skill_error() -> Error {
    Error::new(
        "invalid_skill",
        "Skill mentions must retain canonical identity and nonoverlapping UTF-8 byte ranges matching the visible @name.",
    )
}

fn subagent_error() -> Error {
    Error::new(
        "invalid_subagent",
        "Subagent mentions must use native names and nonoverlapping UTF-8 byte ranges matching the visible @name.",
    )
}

fn image_error() -> Error {
    Error::new(
        "invalid_image",
        "Images must be valid base64 PNG, JPEG, GIF or WebP matching their MIME type, at most 4096 pixels per dimension.",
    )
}

fn image_limit() -> Error {
    Error::new(
        "image_limit",
        "Attach at most four images, at most 10 MiB each and 20 MiB total decoded image data. The entire request must also fit the 32 MiB frame limit.",
    )
}

pub fn skills(descriptions: Vec<api::SkillDescription>) -> Value {
    json!({"skills": descriptions.into_iter().map(|skill| json!({
        "name":skill.name,"qualified_name":skill.name,"description":skill.description,
        "path":skill.path,"bundled":skill.bundled,
    })).collect::<Vec<_>>()})
}

pub fn native_input(
    text: String,
    mentions: Vec<SkillMention>,
    subagent_mentions: Vec<SubagentMention>,
    images: Vec<Image>,
    file_mentions: Vec<FileMention>,
) -> Result<input::Input, Error> {
    if mentions
        .len()
        .saturating_add(subagent_mentions.len())
        .saturating_add(file_mentions.len())
        > MAX_MENTIONS
    {
        return Err(Error::new(
            "mention_limit",
            "Select at most 64 skill, subagent and file mentions in total.",
        ));
    }
    let mut ranges = Vec::with_capacity(mentions.len());
    let mut skills = Vec::with_capacity(mentions.len());
    for mention in mentions {
        if mention.name.is_empty()
            || mention.name.len() > 1024
            || mention.name.contains(char::is_whitespace)
            || mention.name.contains('\0')
            || mention
                .path
                .as_ref()
                .is_some_and(|path| path.is_empty() || path.len() > MAX_PATH || path.contains('\0'))
        {
            return Err(skill_error());
        }
        let start = usize::try_from(mention.start).map_err(|_| skill_error())?;
        let end = usize::try_from(mention.end).map_err(|_| skill_error())?;
        let visible = text.get(start..end).ok_or_else(skill_error)?;
        if start >= end || visible != format!("@{}", mention.name) {
            return Err(skill_error());
        }
        ranges.push(start..end);
        skills.push(input::SkillSelection {
            name: mention.name,
            path: mention.path,
            visible_text: visible.to_string(),
            text_range: Some(input::TextRange {
                start: mention.start,
                end: mention.end,
            }),
        });
    }
    ranges.sort_unstable_by_key(|range| range.start);
    if ranges.windows(2).any(|pair| pair[0].end > pair[1].start) {
        return Err(skill_error());
    }
    let mut subagents = Vec::with_capacity(subagent_mentions.len());
    for mention in subagent_mentions {
        if mention.name.is_empty()
            || mention.name.len() > 1024
            || mention.name.contains(char::is_whitespace)
            || mention.name.contains('\0')
        {
            return Err(subagent_error());
        }
        let start = usize::try_from(mention.start).map_err(|_| subagent_error())?;
        let end = usize::try_from(mention.end).map_err(|_| subagent_error())?;
        if start >= end || text.get(start..end) != Some(format!("@{}", mention.name).as_str()) {
            return Err(subagent_error());
        }
        ranges.push(start..end);
        subagents.push(input::SubagentSelection {
            name: mention.name,
            text_range: input::TextRange {
                start: mention.start,
                end: mention.end,
            },
        });
    }
    ranges.sort_unstable_by_key(|range| range.start);
    if ranges.windows(2).any(|pair| pair[0].end > pair[1].start) {
        return Err(subagent_error());
    }
    let mut references = Vec::with_capacity(file_mentions.len());
    for mention in file_mentions {
        let start = usize::try_from(mention.start).map_err(|_| Error::invalid())?;
        let end = usize::try_from(mention.end).map_err(|_| Error::invalid())?;
        if mention.path.is_empty()
            || mention.path.len() > MAX_PATH
            || mention.path.contains('\0')
            || start >= end
            || text.get(start..end).is_none()
        {
            return Err(Error::invalid());
        }
        ranges.push(start..end);
        references.push(input::FileSelection {
            path: mention.path,
            kind: match mention.kind {
                FileKind::File => input::ReferenceKind::File,
                FileKind::Directory => input::ReferenceKind::Directory,
            },
            text_range: input::TextRange {
                start: mention.start,
                end: mention.end,
            },
        });
    }
    ranges.sort_unstable_by_key(|range| range.start);
    if ranges.windows(2).any(|pair| pair[0].end > pair[1].start) {
        return Err(Error::invalid());
    }
    if images.len() > MAX_IMAGES {
        return Err(image_limit());
    }
    let mut bytes_left = MAX_TOTAL_IMAGE_BYTES;
    let mut native_images = Vec::with_capacity(images.len());
    for image in images {
        if image
            .name
            .as_ref()
            .is_some_and(|name| name.len() > 1024 || name.contains('\0'))
        {
            return Err(image_error());
        }
        let format = match image.mime_type.as_str() {
            "image/png" => image::ImageFormat::Png,
            "image/jpeg" => image::ImageFormat::Jpeg,
            "image/gif" => image::ImageFormat::Gif,
            "image/webp" => image::ImageFormat::WebP,
            _ => return Err(image_error()),
        };
        let limit = bytes_left.min(MAX_IMAGE_BYTES);
        if image.data.len() > limit.div_ceil(3) * 4 {
            return Err(image_limit());
        }
        let bytes = STANDARD.decode(&image.data).map_err(|_| image_error())?;
        if bytes.len() > limit {
            return Err(image_limit());
        }
        bytes_left -= bytes.len();
        if image::guess_format(&bytes).ok() != Some(format) {
            return Err(image_error());
        }
        let mut reader = image::ImageReader::with_format(Cursor::new(&bytes), format);
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(MAX_IMAGE_DIMENSION);
        limits.max_image_height = Some(MAX_IMAGE_DIMENSION);
        limits.max_alloc = Some(64 * 1024 * 1024);
        reader.limits(limits);
        // Decode the whole payload: a valid extension or header does not prove a valid image.
        reader.decode().map_err(|_| image_error())?;
        native_images.push(input::Image {
            media_type: image.mime_type,
            data: bytes,
        });
    }
    Ok(input::Input {
        text,
        references,
        images: native_images,
        skills,
        subagent_mentions: subagents,
    })
}

#[cfg(test)]
mod tests;
