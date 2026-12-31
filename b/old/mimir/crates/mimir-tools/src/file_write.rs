// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::{
    FileChangeFile, FileChangeProfile, FileChangeStatus, FileContextSource, PermissionLevel, Tool,
    ToolContext, ToolDisplayKind, ToolOutputProfile, ToolPresentation, ToolPreviewPolicy,
    ToolResult, ToolRetryPolicy, file_access,
    path_guidance::workspace_display,
    text::{LineEnding, split_file_text},
};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;

#[derive(Debug)]
pub struct WriteFileTool;

const FILE_CHANGE_CONTEXT_LINES: usize = 3;

#[async_trait]
impl Tool for WriteFileTool {
    fn name(&self) -> &str {
        crate::tool_names::WRITE_FILE
    }

    fn presentation(&self, input: &Value) -> ToolPresentation {
        crate::tool_presentation::files(ToolDisplayKind::FileChange, "Write", input, "path")
            .with_running_title("Writing file")
            .with_preview(ToolPreviewPolicy::Compact)
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::Write
    }

    fn orders_file_access(&self) -> bool {
        true
    }

    fn written_file(&self, input: &Value, working_dir: &std::path::Path) -> Option<String> {
        crate::tool_presentation::workspace_file(input, working_dir)
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "path": { "type": "string", "description": crate::path_guidance::FILE_PATH_DESCRIPTION },
                "content": { "type": "string", "description": "Complete file content, written exactly." }
            },
            "required": ["path", "content"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::compact_contract(
            self,
            "Create a file, or replace a whole file you have read, creating missing parent directories. Use edit_file for partial changes.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            path: String,
            content: String,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };

        // Never write between another tool's read and its rows.
        let access = file_access::write_files(ctx).await;
        let path = match crate::path_guidance::contained_path(&input.path, "path", ctx) {
            Ok(path) => path,
            Err(message) => {
                return ToolResult::error(message).with_retry_policy(ToolRetryPolicy::Refused);
            }
        };
        let before = match tokio::fs::metadata(&path).await {
            Ok(metadata) if !metadata.is_file() => {
                return ToolResult::error("write_file requires a regular text file; target is a directory or other non-regular file.")
                    .with_retry_policy(ToolRetryPolicy::ContractRejected)
                    ;
            }
            Ok(_) => match tokio::fs::read_to_string(&path).await {
                Ok(content) => Some(content),
                Err(error) => {
                    return ToolResult::error(format!(
                        "Failed to read existing file {}: {error}",
                        path.display()
                    ));
                }
            },
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => {
                return ToolResult::error(format!("Failed to inspect {}: {error}", path.display()));
            }
        };
        if let Some(refusal) = file_access::stale_approval(ctx, &path, before.as_deref()) {
            return refusal;
        }
        let content = match &before {
            Some(before) => keep_file_conventions(before, input.content),
            None => input.content,
        };
        let status = if before.is_some() {
            FileChangeStatus::Updated
        } else {
            FileChangeStatus::Created
        };
        let action = if before.is_some() {
            "Updated"
        } else {
            "Created"
        };
        let mimir_write = ctx.tool_runtime.begin_mimir_file_write(&path);
        match access
            .write(path.clone(), content.clone(), mimir_write)
            .await
        {
            Ok(()) => {
                ctx.tool_runtime.record_file_context(
                    &path,
                    &content,
                    FileContextSource::MimirEdited,
                );
                let display_path = workspace_display(&path, &ctx.working_dir);
                ToolResult::success(format!("{action} file: {display_path}")).with_output_profile(
                    ToolOutputProfile::FileChange(FileChangeProfile::single(
                        FileChangeFile::from_text_diff(
                            &display_path,
                            status,
                            before.as_deref().unwrap_or(""),
                            &content,
                            None,
                            FILE_CHANGE_CONTEXT_LINES,
                        ),
                    )),
                )
            }
            Err(e) => ToolResult::error(
                crate::path_guidance::path_io_error(
                    "Failed to write file",
                    &e,
                    "path",
                    &input.path,
                    &path,
                    ctx,
                )
                .await,
            ),
        }
    }
}

/// Rows never show the BOM or CRLF, so restore them.
fn keep_file_conventions(before: &str, mut content: String) -> String {
    let file = split_file_text(before);
    if file.newline == LineEnding::Crlf && !content.contains('\r') {
        content = content.replace('\n', "\r\n");
    }
    if file.bom && !content.starts_with('\u{feff}') {
        content.insert(0, '\u{feff}');
    }
    content
}
