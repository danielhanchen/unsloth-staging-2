// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::{
    FileContextSource, FileReadEntry, FileReadProfile, PermissionLevel, Tool, ToolContext,
    ToolOutputProfile, ToolPresentation, ToolResult, ToolRetryPolicy,
};
use crate::{
    file_access, file_context::sha256_hex, path_guidance::workspace_display, source_rows,
    text::split_file_text,
};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;
use std::fmt::Write as _;
use std::path::Path;

pub const BUDGET_REACHED: &str = "Output budget reached:";

pub struct ReadFileTool;

/// Whole files of a few hundred lines avoid ranged re-reads, whose extra turns drive session cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadPage {
    lines: usize,
    chars: usize,
}

impl ReadPage {
    const MIN_CHARS: usize = 4 * 1024;
    const MAX_CHARS: usize = 64 * 1024;

    /// The page for a context window of `tokens`; zero means unknown.
    #[must_use]
    pub fn for_context_window(tokens: u64) -> Self {
        if tokens == 0 {
            return Self {
                lines: 400,
                chars: 32 * 1024,
            };
        }
        let tokens = usize::try_from(tokens).unwrap_or(usize::MAX);
        Self {
            lines: if tokens >= 64_000 { 800 } else { 400 },
            // About four characters per token, 2.5 where numbers fill the page.
            chars: tokens
                .max((tokens.saturating_sub(5 * 1024) * 5 / 2).min(32 * 1024))
                .clamp(Self::MIN_CHARS, Self::MAX_CHARS),
        }
    }
}

impl Default for ReadPage {
    fn default() -> Self {
        Self::for_context_window(0)
    }
}

#[async_trait]
impl Tool for ReadFileTool {
    fn name(&self) -> &str {
        crate::tool_names::READ_FILE
    }

    fn presentation(&self, input: &Value) -> ToolPresentation {
        crate::tool_presentation::files(crate::ToolDisplayKind::FileRead, "Read", input, "paths")
            .with_running_title("Reading files")
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn orders_file_access(&self) -> bool {
        true
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "paths": {
                    "type": "array",
                    "description": "Files to read, workspace-relative or absolute. Not directories.",
                    "items": { "type": "string" },
                    "minItems": 1
                },
                "start_line": {
                    "type": "integer",
                    "description": "1-based first line (default 1).",
                    "minimum": 1
                },
                "end_line": {
                    "type": "integer",
                    "description": "1-based last line, inclusive (default the end of each file).",
                    "minimum": 1
                }
            },
            "required": ["paths"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::compact_contract(
            self,
            "Read text files as numbered rows, `N<TAB>line`; the number and tab are not file content. Files of a few hundred lines come back whole and longer ones in pages; the result names the next range. Prefer one whole read over many small ranges, and read several files in one call. If a path is uncertain, find it with search_paths_by_glob instead of guessing. A line too long for a page shows only its start and length.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input = match serde_json::from_value::<ReadFileInput>(input) {
            Ok(input) => input,
            Err(error) => {
                return contract_error(format!("Invalid input: {error}"));
            }
        };

        if input.paths.is_empty() {
            return contract_error("Invalid input: paths must contain at least one file path.");
        }
        if input.start_line == Some(0) {
            return contract_error("Invalid start_line: must be >= 1.");
        }
        if input.end_line == Some(0) {
            return contract_error("Invalid end_line: must be >= 1.");
        }
        if let (Some(start), Some(end)) = (input.start_line, input.end_line)
            && start > end
        {
            return contract_error(format!(
                "Invalid line range: start_line {start} cannot be greater than end_line {end}."
            ));
        }

        // Files are read after earlier calls of the batch finish, and no write lands between a read and its rows.
        let _files = file_access::read_files(ctx).await;
        let page = ctx
            .extensions
            .get::<ReadPage>()
            .map_or_else(ReadPage::default, |page| *page);
        let mut sections = Vec::with_capacity(input.paths.len());
        let mut remaining_chars = page.chars;
        let mut entries = Vec::with_capacity(input.paths.len());
        let mut failed_paths = Vec::new();
        for (index, requested_path) in input.paths.iter().enumerate() {
            if remaining_chars < 512 {
                sections.push(format!("{BUDGET_REACHED} {} paths not attempted, starting at paths[{}]. Read those paths separately.", input.paths.len() - index, index));
                break;
            }
            match read_one_file(requested_path, &input, ctx, page, &mut remaining_chars).await {
                Ok(read) => {
                    sections.push(read.section);
                    entries.push(read.entry);
                }
                Err(error) => {
                    failed_paths.push(format!(
                        "{requested_path} ({})",
                        error.lines().next().unwrap_or("read failed")
                    ));
                    let mut section = format!("Failed path: {requested_path}\n{error}");
                    if section.len() > remaining_chars {
                        let end = section.floor_char_boundary(remaining_chars.saturating_sub(64));
                        section.truncate(end);
                        section.push_str("\n[Diagnostic truncated by output budget]");
                    }
                    remaining_chars = remaining_chars.saturating_sub(section.len() + 2);
                    sections.push(section);
                }
            }
        }

        let content = sections.join("\n\n");
        let result = if failed_paths.is_empty() {
            ToolResult::success(content)
        } else {
            let mut summary = format!(
                "{} read, {} failed: {}",
                entries.len(),
                failed_paths.len(),
                failed_paths
                    .iter()
                    .take(3)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            if failed_paths.len() > 3 {
                let _ = write!(summary, ", {} more", failed_paths.len() - 3);
            }
            let unattempted = input.paths.len() - entries.len() - failed_paths.len();
            if unattempted > 0 {
                let _ = write!(summary, "; {unattempted} not attempted");
            }
            ToolResult::error(content).with_presentation(crate::ToolPresentationOverride {
                title: Some("Read files".into()),
                summary: Some(summary),
                ..crate::ToolPresentationOverride::default()
            })
        };
        if entries.is_empty() {
            result
        } else {
            let profile = FileReadProfile {
                files: entries,
                content_fingerprint: sha256_hex(result.content.as_bytes()),
            };
            result.with_output_profile(ToolOutputProfile::FileRead(profile))
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadFileInput {
    paths: Vec<String>,
    start_line: Option<usize>,
    end_line: Option<usize>,
}

struct ReadFileOutput {
    section: String,
    entry: FileReadEntry,
}

async fn read_one_file(
    requested_path: &str,
    input: &ReadFileInput,
    ctx: &ToolContext,
    page: ReadPage,
    remaining_chars: &mut usize,
) -> Result<ReadFileOutput, String> {
    let path = crate::path_guidance::readable_path(requested_path, "paths", ctx)?;
    validate_regular_file(requested_path, &path, ctx).await?;

    let raw = match tokio::fs::read_to_string(&path).await {
        Ok(raw) => raw,
        Err(error) => {
            return Err(crate::path_guidance::path_io_error(
                "Failed to read file",
                &error,
                "paths",
                requested_path,
                &path,
                ctx,
            )
            .await);
        }
    };
    let split = split_file_text(&raw);
    let total_lines = split.lines.len();
    let (start_index, requested_end_index) =
        selected_bounds(total_lines, input.start_line, input.end_line);
    let body_budget = (*remaining_chars)
        .saturating_sub(source_rows::PREVIEW_METADATA_RESERVE)
        .min(page.chars);
    let preview = source_rows::bounded_source_preview(
        &split.lines,
        start_index,
        requested_end_index,
        page.lines,
        body_budget,
    );
    let lines_returned = preview.lines_returned;
    let actual_start_line =
        (lines_returned > 0).then(|| usize_to_u64(start_index.saturating_add(1)));
    let actual_end_line = (lines_returned > 0).then(|| usize_to_u64(preview.end_index));
    let display_path = workspace_display(&path, &ctx.working_dir);
    let mut section = render_file_section(
        &display_path,
        actual_start_line,
        actual_end_line,
        total_lines,
        &preview.text,
    );
    preview.append_continuation(&mut section, &display_path, requested_end_index, page.lines);
    *remaining_chars = remaining_chars.saturating_sub(section.len().saturating_add(2));

    ctx.tool_runtime
        .record_file_context(&path, &raw, FileContextSource::ReadTool);
    let entry = FileReadEntry {
        path: display_path,
        start_line: actual_start_line,
        end_line: actual_end_line,
        total_lines: usize_to_u64(total_lines),
        lines_returned: usize_to_u64(lines_returned),
        requested_start_line: input.start_line.map(usize_to_u64),
        requested_end_line: input.end_line.map(usize_to_u64),
        content_fingerprint: sha256_hex(section.as_bytes()),
    };

    Ok(ReadFileOutput { section, entry })
}

async fn validate_regular_file(
    requested_path: &str,
    path: &Path,
    ctx: &ToolContext,
) -> Result<(), String> {
    let metadata = match tokio::fs::metadata(path).await {
        Ok(metadata) => metadata,
        Err(error) => {
            return Err(crate::path_guidance::path_io_error(
                "Failed to inspect file",
                &error,
                "paths",
                requested_path,
                path,
                ctx,
            )
            .await);
        }
    };
    if !metadata.is_file() {
        return Err(format!(
            "read_file reads regular text files only; directory paths are not valid.\nRequested path: {requested_path}\nResolved path: {}\nWorking directory: {}",
            path.display(),
            ctx.working_dir.display()
        ));
    }
    Ok(())
}

fn selected_bounds(
    total_lines: usize,
    start_line: Option<usize>,
    end_line: Option<usize>,
) -> (usize, usize) {
    let start = start_line.unwrap_or(1).saturating_sub(1).min(total_lines);
    let end = end_line.unwrap_or(total_lines).min(total_lines);
    if start > end {
        (start, start)
    } else {
        (start, end)
    }
}

fn render_file_section(
    path: &str,
    start_line: Option<u64>,
    end_line: Option<u64>,
    total_lines: usize,
    content: &str,
) -> String {
    let mut section = String::new();
    let _ = writeln!(section, "--- {path} ---");
    match (start_line, end_line) {
        (Some(start), Some(end)) => {
            let _ = writeln!(section, "[Lines: {start}-{end} of {total_lines}]");
        }
        _ => {
            let _ = writeln!(section, "[Lines: none of {total_lines}]");
        }
    }
    section.push_str(content);
    section
}

fn contract_error(content: impl Into<String>) -> ToolResult {
    ToolResult::error(content).with_retry_policy(ToolRetryPolicy::ContractRejected)
}

fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod page_tests {
    use super::ReadPage;

    #[test]
    fn a_page_fits_a_small_window() {
        for (window, chars) in [
            (0, 32_768),
            (4_096, 4_096),
            (8_192, 8_192),
            (16_384, 28_160),
            (32_768, 32_768),
            (48_000, 48_000),
            (262_144, 65_536),
        ] {
            assert_eq!(ReadPage::for_context_window(window).chars, chars);
        }
    }
}
