// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Only place that reads, validates, resizes, encodes and caches image sources before provider requests see them.

use std::collections::{HashMap, HashSet};
use std::io::Cursor;
use std::path::{Path, PathBuf};

use base64::Engine as _;
use image::{DynamicImage, GenericImageView as _, ImageFormat, imageops::FilterType};
use mimir_types::{
    ContentBlock, IMAGE_SOURCE_TYPE_BASE64, IMAGE_SOURCE_TYPE_LOCAL_PATH,
    IMAGE_SOURCE_TYPE_SESSION_ARTIFACT, ImageDetail, ImageSource, Message, MessageContent,
    MimirError, Result, ToolResultContent,
};
use sha2::{Digest, Sha256};

use crate::Agent;

const DEFAULT_MEDIA_TYPE: &str = "image/png";
const PNG_MEDIA_TYPE: &str = "image/png";
const JPEG_MEDIA_TYPE: &str = "image/jpeg";
const WEBP_MEDIA_TYPE: &str = "image/webp";

// Bounds patch count for provider token cost while keeping the long edge useful for UI critique.
const MAX_IMAGE_DIMENSION: u32 = 2048;
const PATCH_SIZE: u32 = 32;
const MAX_IMAGE_PATCHES: u32 = 1536;
// Limit inline data to 4.5 MiB across all images replayed in one request.
const MAX_REQUEST_IMAGE_BASE64_BYTES: usize = 9 * 1024 * 1024 / 2;
const MAX_MODEL_IMAGE_BYTES: usize = MAX_REQUEST_IMAGE_BASE64_BYTES / 4 * 3;
// Evicting down to this mark keeps prompt-cache breaks from eviction rare.
const REPLAY_LOW_WATER_BASE64_BYTES: usize = MAX_REQUEST_IMAGE_BASE64_BYTES / 2;
const JPEG_QUALITY_STEPS: &[u8] = &[85, 75, 60, 45];
const OMITTED_IMAGE_CONTEXT: &str = "[Image omitted from request replay.]";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PreparedImageMetadata {
    pub(crate) media_type: String,
    pub(crate) bytes: usize,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PreparedImage {
    pub(crate) source: ImageSource,
    pub(crate) metadata: PreparedImageMetadata,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct ImageCacheKey {
    sha256: String,
    detail: Option<ImageDetail>,
}

pub(crate) fn model_accepts_images(agent: &Agent) -> bool {
    let model = agent.model.model.as_deref().unwrap_or("claude-sonnet-4-6");
    agent.model_capabilities(model).vision
}

pub(crate) fn require_image_input(agent: &Agent) -> Result<()> {
    if model_accepts_images(agent) {
        Ok(())
    } else {
        Err(MimirError::Config(
            "the selected model does not support image inputs".to_string(),
        ))
    }
}

pub(crate) fn prepare_image_block(agent: &Agent, source: &ImageSource) -> Result<ContentBlock> {
    prepare_image(agent, source).map(|image| ContentBlock::Image {
        source: image.source,
    })
}

/// Omitting an image invalidates the provider's cached prefix from that image onward.
pub(crate) fn prepare_message_images(agent: &Agent, messages: &mut [Message]) -> Result<()> {
    let mut images = Vec::new();
    for message in messages.iter_mut() {
        for block in content_blocks_mut(message) {
            if let ContentBlock::Image { source } = &*block {
                let prepared = prepare_image(agent, source)?;
                images.push((block, prepared));
            }
        }
    }
    let selection = replay_selection(
        &images
            .iter()
            .map(|(_, prepared)| {
                (
                    ImageCacheKey {
                        sha256: prepared.metadata.sha256.clone(),
                        detail: prepared.source.detail,
                    },
                    prepared.source.data.as_deref().map_or(0, str::len),
                )
            })
            .collect::<Vec<_>>(),
    );
    for ((block, prepared), replayed) in images.into_iter().zip(selection) {
        *block = if replayed {
            ContentBlock::Image {
                source: prepared.source,
            }
        } else {
            ContentBlock::ModelContext {
                text: OMITTED_IMAGE_CONTEXT.to_string(),
            }
        };
    }
    Ok(())
}

fn content_blocks_mut(message: &mut Message) -> &mut [ContentBlock] {
    let content = match message {
        Message::User(message) => &mut message.content,
        Message::Assistant(message) => &mut message.content,
        Message::System(message) => &mut message.content,
        Message::ToolResult(message) => {
            return match &mut message.content {
                ToolResultContent::Blocks(blocks) => blocks,
                ToolResultContent::Text(_) => &mut [],
            };
        }
    };
    match content {
        MessageContent::Blocks(blocks) => blocks,
        MessageContent::Text(_) => &mut [],
    }
}

/// Appending an image never changes earlier choices until the window exceeds the request budget.
fn replay_selection(images: &[(ImageCacheKey, usize)]) -> Vec<bool> {
    let mut start = 0;
    let mut window = HashMap::<&ImageCacheKey, usize>::new();
    let mut bytes = 0_usize;
    for (index, (key, size)) in images.iter().enumerate() {
        let copies = window.entry(key).or_default();
        if *copies == 0 {
            bytes += size;
        }
        *copies += 1;
        if bytes > MAX_REQUEST_IMAGE_BASE64_BYTES {
            while bytes > REPLAY_LOW_WATER_BASE64_BYTES && start < index {
                let (evicted, size) = &images[start];
                let copies = window
                    .get_mut(evicted)
                    .expect("every image in the window is counted");
                *copies -= 1;
                if *copies == 0 {
                    bytes -= size;
                }
                start += 1;
            }
        }
    }
    let mut replayed = HashSet::new();
    images
        .iter()
        .enumerate()
        .map(|(index, (key, _))| index >= start && replayed.insert(key))
        .collect()
}

pub(crate) fn prepare_image(agent: &Agent, source: &ImageSource) -> Result<PreparedImage> {
    let requested_detail = source.detail;
    let source_bytes = read_source_bytes(agent, source)?;
    let sha256 = sha256_hex(&source_bytes.bytes);
    let key = ImageCacheKey {
        sha256: sha256.clone(),
        detail: requested_detail,
    };
    if let Some(cached) = agent.runtime.image_cache.lock().get(&key).cloned() {
        return Ok(cached);
    }

    let prepared = prepare_image_bytes(
        &source_bytes.bytes,
        source_bytes.media_type.as_deref(),
        requested_detail,
        sha256,
    )?;
    agent
        .runtime
        .image_cache
        .lock()
        .insert(key, prepared.clone());
    Ok(prepared)
}

fn read_source_bytes(agent: &Agent, source: &ImageSource) -> Result<SourceBytes> {
    match source.source_type.as_str() {
        IMAGE_SOURCE_TYPE_BASE64 => source_bytes_from_base64(source),
        IMAGE_SOURCE_TYPE_LOCAL_PATH => read_image_file(&resolve_local_path(agent, source)?),
        IMAGE_SOURCE_TYPE_SESSION_ARTIFACT => read_session_artifact(agent, source),
        other => Err(MimirError::Config(format!(
            "unsupported image source type `{other}`"
        ))),
    }
}

#[derive(Debug)]
struct SourceBytes {
    bytes: Vec<u8>,
    media_type: Option<String>,
}

fn source_bytes_from_base64(source: &ImageSource) -> Result<SourceBytes> {
    let data = source
        .data
        .as_deref()
        .filter(|data| !data.trim().is_empty())
        .ok_or_else(|| MimirError::Config("base64 image source is missing data".to_string()))?;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data.as_bytes())
        .map_err(|error| MimirError::Config(format!("invalid base64 image data: {error}")))?;
    Ok(SourceBytes {
        bytes,
        media_type: source.media_type.clone(),
    })
}

fn resolve_local_path(agent: &Agent, source: &ImageSource) -> Result<PathBuf> {
    let path = source
        .local_source_path()
        .ok_or_else(|| MimirError::Config("local image source is missing a path".to_string()))?;
    let path = PathBuf::from(path);
    if path.is_absolute() {
        Ok(path)
    } else {
        Ok(agent.runtime.tools.working_dir.join(path))
    }
}
fn read_session_artifact(agent: &Agent, source: &ImageSource) -> Result<SourceBytes> {
    let path = source.local_source_path().ok_or_else(|| {
        MimirError::Config("session image artifact is missing a path".to_string())
    })?;
    let path = PathBuf::from(path);
    if path.is_absolute() {
        return Err(MimirError::Config(
            "session image artifact path must be relative".to_string(),
        ));
    }
    let filesystem = agent
        .runtime
        .tools
        .artifact_filesystem
        .as_ref()
        .ok_or_else(|| {
            MimirError::Config("session image artifacts are unavailable for this agent".to_string())
        })?;
    let bytes = filesystem.root.read(&path).map_err(|error| {
        MimirError::Io(std::io::Error::new(
            error.kind(),
            format!(
                "failed to read session image artifact {}: {error}",
                path.display()
            ),
        ))
    })?;
    Ok(SourceBytes {
        media_type: media_type_from_path(&path).map(str::to_string),
        bytes,
    })
}

fn read_image_file(path: &Path) -> Result<SourceBytes> {
    let metadata = std::fs::metadata(path).map_err(|error| {
        MimirError::Io(std::io::Error::new(
            error.kind(),
            format!(
                "failed to read image metadata for {}: {error}",
                path.display()
            ),
        ))
    })?;
    if !metadata.is_file() {
        return Err(MimirError::Config(format!(
            "image path {} is not a regular file",
            path.display()
        )));
    }
    let bytes = std::fs::read(path).map_err(|error| {
        MimirError::Io(std::io::Error::new(
            error.kind(),
            format!("failed to read image {}: {error}", path.display()),
        ))
    })?;
    Ok(SourceBytes {
        media_type: media_type_from_path(path).map(str::to_string),
        bytes,
    })
}

fn prepare_image_bytes(
    bytes: &[u8],
    media_type_hint: Option<&str>,
    detail: Option<ImageDetail>,
    sha256: String,
) -> Result<PreparedImage> {
    let format = image::guess_format(bytes).map_err(|error| {
        MimirError::Config(format!(
            "image bytes are not a supported PNG, JPEG, WebP, or GIF: {error}"
        ))
    })?;
    let image = image::load_from_memory(bytes).map_err(|error| {
        MimirError::Config(format!("image bytes could not be decoded: {error}"))
    })?;
    let (width, height) = image.dimensions();
    let media_type = media_type_for_format(format)
        .or(media_type_hint)
        .unwrap_or(DEFAULT_MEDIA_TYPE);

    if preserves_original(format, width, height, bytes.len()) {
        let data = base64::engine::general_purpose::STANDARD.encode(bytes);
        return Ok(PreparedImage {
            source: ImageSource::base64(media_type, data, detail),
            metadata: PreparedImageMetadata {
                media_type: media_type.to_string(),
                bytes: bytes.len(),
                width,
                height,
                sha256,
            },
        });
    }

    let resized = resize_for_budget(image);
    let (resized_width, resized_height) = resized.dimensions();
    let encoded = encode_for_model(&resized)?;
    Ok(PreparedImage {
        source: ImageSource::base64(encoded.media_type, encoded.data, detail),
        metadata: PreparedImageMetadata {
            media_type: encoded.media_type.to_string(),
            bytes: encoded.byte_len,
            width: resized_width,
            height: resized_height,
            sha256,
        },
    })
}

fn preserves_original(format: ImageFormat, width: u32, height: u32, bytes: usize) -> bool {
    matches!(
        format,
        ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP
    ) && bytes <= MAX_MODEL_IMAGE_BYTES
        && dimensions_within_budget(width, height)
}

fn dimensions_within_budget(width: u32, height: u32) -> bool {
    width <= MAX_IMAGE_DIMENSION
        && height <= MAX_IMAGE_DIMENSION
        && patch_count(width, height) <= MAX_IMAGE_PATCHES
}

fn resize_for_budget(image: DynamicImage) -> DynamicImage {
    let (width, height) = image.dimensions();
    if dimensions_within_budget(width, height) {
        return image;
    }

    let max_edge = width.max(height).max(1);
    let (target_width, target_height) = if max_edge > MAX_IMAGE_DIMENSION {
        (
            scaled_dimension(width, max_edge),
            scaled_dimension(height, max_edge),
        )
    } else {
        (width, height)
    };
    let (target_width, target_height) = fit_dimensions_to_patch_budget(target_width, target_height);
    image.resize_exact(target_width, target_height, FilterType::Lanczos3)
}

fn scaled_dimension(value: u32, max_edge: u32) -> u32 {
    let scaled = u64::from(value).saturating_mul(u64::from(MAX_IMAGE_DIMENSION))
        / u64::from(max_edge.max(1));
    u32::try_from(scaled)
        .unwrap_or(MAX_IMAGE_DIMENSION)
        .clamp(1, MAX_IMAGE_DIMENSION)
}

fn fit_dimensions_to_patch_budget(mut width: u32, mut height: u32) -> (u32, u32) {
    while patch_count(width, height) > MAX_IMAGE_PATCHES {
        if width >= height {
            width = width.saturating_sub(PATCH_SIZE).max(1);
        } else {
            height = height.saturating_sub(PATCH_SIZE).max(1);
        }
    }
    (width, height)
}

fn patch_count(width: u32, height: u32) -> u32 {
    let x = width.div_ceil(PATCH_SIZE);
    let y = height.div_ceil(PATCH_SIZE);
    x.saturating_mul(y)
}

#[derive(Debug)]
struct EncodedImage {
    media_type: &'static str,
    data: String,
    byte_len: usize,
}

fn encode_for_model(image: &DynamicImage) -> Result<EncodedImage> {
    let png = encode_png(image)?;
    if png.byte_len <= MAX_MODEL_IMAGE_BYTES {
        return Ok(png);
    }

    for quality in JPEG_QUALITY_STEPS {
        let jpeg = encode_jpeg(image, *quality)?;
        if jpeg.byte_len <= MAX_MODEL_IMAGE_BYTES {
            return Ok(jpeg);
        }
    }

    Err(MimirError::Config(
        "image remains too large after resizing".to_string(),
    ))
}

fn encode_png(image: &DynamicImage) -> Result<EncodedImage> {
    let mut bytes = Cursor::new(Vec::new());
    image
        .write_to(&mut bytes, ImageFormat::Png)
        .map_err(|error| MimirError::Config(format!("failed to encode PNG image: {error}")))?;
    let bytes = bytes.into_inner();
    Ok(EncodedImage {
        media_type: PNG_MEDIA_TYPE,
        data: base64::engine::general_purpose::STANDARD.encode(&bytes),
        byte_len: bytes.len(),
    })
}

fn encode_jpeg(image: &DynamicImage, quality: u8) -> Result<EncodedImage> {
    let rgb = image.to_rgb8();
    let mut bytes = Vec::new();
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, quality);
    encoder
        .encode(
            rgb.as_raw(),
            rgb.width(),
            rgb.height(),
            image::ExtendedColorType::Rgb8,
        )
        .map_err(|error| MimirError::Config(format!("failed to encode JPEG image: {error}")))?;
    Ok(EncodedImage {
        media_type: JPEG_MEDIA_TYPE,
        data: base64::engine::general_purpose::STANDARD.encode(&bytes),
        byte_len: bytes.len(),
    })
}

fn media_type_for_format(format: ImageFormat) -> Option<&'static str> {
    match format {
        ImageFormat::Png => Some(PNG_MEDIA_TYPE),
        ImageFormat::Jpeg => Some(JPEG_MEDIA_TYPE),
        ImageFormat::WebP => Some(WEBP_MEDIA_TYPE),
        _ => None,
    }
}

fn media_type_from_path(path: &Path) -> Option<&'static str> {
    match path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("png") => Some(PNG_MEDIA_TYPE),
        Some("jpg" | "jpeg") => Some(JPEG_MEDIA_TYPE),
        Some("webp") => Some(WEBP_MEDIA_TYPE),
        _ => None,
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut output = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(output, "{byte:02x}");
    }
    output
}
