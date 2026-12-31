// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::path::Path;

use async_trait::async_trait;
use image::GenericImageView as _;
use mimir_types::{ContentBlock, ImageDetail, ImageSource};
use serde::Deserialize;
use serde_json::Value;

use crate::{PermissionLevel, Tool, ToolContext, ToolDisplayKind, ToolResult, ToolRetryPolicy};

/// Capability marker inserted into [`ToolContext`] for image-aware sessions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageInputSupport {
    supported: bool,
}

impl ImageInputSupport {
    #[must_use]
    pub const fn new(supported: bool) -> Self {
        Self { supported }
    }

    #[must_use]
    pub const fn is_supported(self) -> bool {
        self.supported
    }
}

pub struct ViewImageTool;

#[derive(Debug, Deserialize)]
struct ViewImageInput {
    path: String,
    #[serde(default)]
    detail: Option<ImageDetail>,
}

#[async_trait]
impl Tool for ViewImageTool {
    fn name(&self) -> &str {
        crate::tool_names::VIEW_IMAGE
    }

    fn presentation(&self, input: &Value) -> crate::ToolPresentation {
        crate::tool_presentation::files(ToolDisplayKind::ImageView, "View image", input, "path")
            .with_running_title("Viewing image")
            .with_preview(crate::ToolPreviewPolicy::Compact)
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Workspace-relative or absolute local image path."
                },
                "detail": {
                    "type": "string",
                    "description": "Optional model image detail preference.",
                    "enum": ["auto", "low", "high"]
                }
            },
            "required": ["path"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::compact_contract(
            self,
            "Attach a local image for pixel inspection. The selected model must support image input, and the path must name a supported regular image file.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        if !ctx
            .extensions
            .get::<ImageInputSupport>()
            .is_some_and(|support| support.is_supported())
        {
            return contract_error("the selected model does not support image inputs");
        }

        let input = match serde_json::from_value::<ViewImageInput>(input) {
            Ok(input) => input,
            Err(error) => return contract_error(format!("Invalid input: {error}")),
        };
        let path = match crate::path_guidance::contained_path(&input.path, "path", ctx) {
            Ok(path) => path,
            Err(message) => {
                return ToolResult::error(message).with_retry_policy(ToolRetryPolicy::Refused);
            }
        };
        let image = match read_local_image(&path).await {
            Ok(image) => image,
            Err(error) => return contract_error(error),
        };

        let display_path = display_path(&path, &ctx.working_dir);
        let frames = image
            .frames
            .map(|frames| format!(", first of {frames} frames"))
            .unwrap_or_default();
        let content = format!(
            "Attached image `{display_path}` ({}x{}, {}, {} bytes{frames}) for model viewing.",
            image.width, image.height, image.media_type, image.bytes
        );
        ToolResult::success(content)
            .with_display_content(vec![mimir_types::DisplayContent::Image {
                source: ImageSource::local_path(path.to_string_lossy(), input.detail),
            }])
            .with_metadata(serde_json::json!({
                "path": path.to_string_lossy(),
                "media_type": image.media_type,
                "width": image.width,
                "height": image.height,
                "bytes": image.bytes,
                "frames": image.frames,
            }))
            .with_model_content(vec![ContentBlock::Image {
                source: ImageSource::local_path(path.to_string_lossy(), input.detail),
            }])
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LocalImageInfo {
    media_type: &'static str,
    width: u32,
    height: u32,
    bytes: u64,
    /// Frame count of an animation; the model sees only its first frame.
    frames: Option<usize>,
}

async fn read_local_image(path: &Path) -> Result<LocalImageInfo, String> {
    let metadata = tokio::fs::metadata(path)
        .await
        .map_err(|error| format!("Image not found: {} ({error})", path.display()))?;
    if !metadata.is_file() {
        return Err(format!(
            "Path is not a regular image file: {}",
            path.display()
        ));
    }

    let bytes = tokio::fs::read(path)
        .await
        .map_err(|error| format!("Failed to read image: {} ({error})", path.display()))?;
    let format = image::guess_format(&bytes)
        .map_err(|_| format!("Unsupported or invalid image file: {}", path.display()))?;
    let media_type = image_media_type(format)
        .ok_or_else(|| format!("Unsupported image format: {}", path.display()))?;
    let invalid =
        |error: image::ImageError| format!("Invalid image file: {} ({error})", path.display());
    let decoded = image::load_from_memory_with_format(&bytes, format).map_err(invalid)?;
    let (width, height) = decoded.dimensions();
    let frames = if format == image::ImageFormat::Gif {
        Some(
            gif_frame_count(&bytes)
                .map_err(|error| format!("Invalid image file: {} ({error})", path.display()))?,
        )
    } else {
        None
    };
    Ok(LocalImageInfo {
        media_type,
        width,
        height,
        bytes: metadata.len(),
        frames,
    })
}

/// Counts GIF frames without decoding their pixels.
fn gif_frame_count(bytes: &[u8]) -> Result<usize, gif::DecodingError> {
    let mut options = gif::DecodeOptions::new();
    options.skip_frame_decoding(true);
    let mut decoder = options.read_info(bytes)?;
    let mut count = 0;
    while decoder.read_next_frame()?.is_some() {
        count += 1;
    }
    Ok(count)
}

fn image_media_type(format: image::ImageFormat) -> Option<&'static str> {
    match format {
        image::ImageFormat::Png => Some("image/png"),
        image::ImageFormat::Jpeg => Some("image/jpeg"),
        image::ImageFormat::WebP => Some("image/webp"),
        image::ImageFormat::Gif => Some("image/gif"),
        _ => None,
    }
}

fn display_path(path: &Path, working_dir: &Path) -> String {
    path.strip_prefix(working_dir)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

fn contract_error(content: impl Into<String>) -> ToolResult {
    ToolResult::error(content).with_retry_policy(ToolRetryPolicy::ContractRejected)
}
