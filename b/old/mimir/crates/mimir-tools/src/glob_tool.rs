// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::tool_primitives::search as psearch;
use crate::{
    PermissionLevel, RetrievalAnchor, RetrievalProfile, Tool, ToolContext, ToolDisplayKind,
    ToolOutputProfile, ToolPresentation, ToolPresentationOverride, ToolResult, ToolResultState,
    path_guidance::workspace_display,
};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

pub struct GlobTool;

#[async_trait]
impl Tool for GlobTool {
    fn name(&self) -> &'static str {
        crate::tool_names::GLOB
    }

    fn presentation(&self, input: &Value) -> ToolPresentation {
        crate::tool_presentation::files(
            ToolDisplayKind::FilePathSearch,
            "Find files",
            input,
            "path",
        )
        .with_running_title("Finding files")
        .with_summary(
            input
                .get("pattern")
                .and_then(Value::as_str)
                .unwrap_or_default(),
        )
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "pattern": { "type": "string", "description": "Glob such as **/*.py, src/**/test_*.py or **/{README,AGENTS}.md; use {a,b}, not a|b." },
                "path": { "type": "string", "description": crate::path_guidance::DIRECTORY_PATH_DESCRIPTION },
                "include_ignored": { "type": "boolean", "description": "Also list ignored files (default false).", "default": false },
                "limit": { "type": "integer", "minimum": 1, "description": "Max paths (default 200)." },
                "case_sensitive": { "type": "boolean", "description": "Default false.", "default": false }
            },
            "required": ["pattern"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::compact_contract(
            self,
            "Find file paths by glob, sorted. Skips ignored files and .git.",
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one search validates its input, walks the tree and reports in order"
    )]
    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Input {
            pattern: String,
            path: Option<String>,
            #[serde(default)]
            include_ignored: bool,
            limit: Option<usize>,
            case_sensitive: Option<bool>,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };

        let limit = input.limit.unwrap_or(200).max(1);
        let case_sensitive = input.case_sensitive.unwrap_or(false);
        let requested_path = input.path.as_deref().unwrap_or(".");
        let base_dir = match crate::path_guidance::contained_path(requested_path, "path", ctx) {
            Ok(path) => path,
            Err(message) => {
                return ToolResult::error(message)
                    .with_retry_policy(crate::ToolRetryPolicy::Refused);
            }
        };
        match tokio::fs::metadata(&base_dir).await {
            Ok(metadata) if metadata.is_dir() => {}
            Ok(_) => {
                return ToolResult::error(format!(
                    "search_paths_by_glob requires a directory in path, not a file. Use its parent directory as path and its name as pattern.\nRequested path: {requested_path}\nResolved path: {}",
                    base_dir.display()
                ));
            }
            Err(error) => {
                return ToolResult::error(
                    crate::path_guidance::path_io_error(
                        "Failed to inspect search directory",
                        &error,
                        "path",
                        requested_path,
                        &base_dir,
                        ctx,
                    )
                    .await,
                );
            }
        }

        let found = match psearch::glob(
            &input.pattern,
            case_sensitive,
            input.include_ignored,
            &base_dir,
            &ctx.working_dir,
            &ctx.cancel_token,
        )
        .await
        {
            Ok(found) => found,
            Err(error) => {
                return ToolResult::error(format!(
                    "search_paths_by_glob failed: {error}\nPattern: {}\nSearch directory: {requested_path}\nHint: Check the glob syntax; wildcards belong in pattern and path must be a directory.",
                    input.pattern
                ));
            }
        };
        if found.paths.is_empty() {
            let mut output = format!(
                "No files matched `{}` in {requested_path}. The pattern is matched against file paths relative to path or the workspace, and against file names.{}",
                input.pattern,
                no_match_hint(&input.pattern, requested_path)
            );
            if found.unreadable > 0 {
                let _ = write!(output, " {} paths could not be read.", found.unreadable);
            }
            return ToolResult::success(output).with_presentation(ToolPresentationOverride {
                result_state: Some(ToolResultState::NoMatches),
                summary: Some(input.pattern),
                ..ToolPresentationOverride::default()
            });
        }
        let total = found.paths.len();
        let shown = &found.paths[..total.min(limit)];
        let mut output = format!(
            "Search Results\nPattern: {}\nPath: {requested_path}\nCase-sensitive: {case_sensitive}\nResults {}/{}{total}\n\n",
            input.pattern,
            shown.len(),
            if found.capped { "at least " } else { "" },
        );
        for path in shown {
            let _ = writeln!(output, "{}", workspace_display(path, &ctx.working_dir));
        }
        if let Some(hidden) = hidden_summary(&found.paths[shown.len()..], &ctx.working_dir) {
            let _ = write!(output, "\n{hidden}");
        }
        ToolResult::success(output.trim_end().to_string())
            .with_output_profile(glob_output_profile(
                &input.pattern,
                &base_dir,
                &ctx.working_dir,
                total,
                shown,
            ))
            .with_presentation(ToolPresentationOverride::default().with_summary(input.pattern))
    }
}

fn no_match_hint(pattern: &str, requested_path: &str) -> String {
    let pattern = pattern.trim_end_matches('/');
    let last = pattern.rsplit('/').next().unwrap_or(pattern);
    let mut hints = Vec::new();
    if pattern.contains('|') {
        hints.push(
            "`|` is literal in globs, not regex alternation; use `{a,b}` for alternatives."
                .to_string(),
        );
    }
    if !last.contains(['*', '?', '[', '{', '.']) {
        hints.push(format!(
            "Patterns match files, not directories; `{pattern}/**` lists the files under a directory."
        ));
    }
    if !pattern.starts_with("**/") && !pattern.starts_with('/') {
        hints.push(format!("`**/{pattern}` matches at any depth."));
    }
    if requested_path != "." {
        hints.push("Searching from the workspace root may find it.".to_string());
    }
    if hints.is_empty() {
        String::new()
    } else {
        format!(" {}", hints.join(" "))
    }
}

fn hidden_summary(hidden: &[PathBuf], working_dir: &Path) -> Option<String> {
    const MAX_DIRECTORIES: usize = 8;
    if hidden.is_empty() {
        return None;
    }
    let mut per_directory = BTreeMap::<String, usize>::new();
    for path in hidden {
        let directory = path
            .parent()
            .map_or_else(String::new, |parent| workspace_display(parent, working_dir));
        *per_directory.entry(directory).or_default() += 1;
    }
    let mut directories = per_directory.into_iter().collect::<Vec<_>>();
    directories.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let listed = directories
        .iter()
        .take(MAX_DIRECTORIES)
        .map(|(directory, count)| {
            format!(
                "{} ({count})",
                if directory.is_empty() { "." } else { directory }
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!(
        "Hidden: {} more paths in {}. Narrow pattern or path, or raise limit.",
        hidden.len(),
        listed
    ))
}

fn glob_output_profile(
    pattern: &str,
    base_dir: &Path,
    working_dir: &Path,
    total: usize,
    shown_paths: &[PathBuf],
) -> ToolOutputProfile {
    let anchors = shown_paths
        .iter()
        .map(|path| {
            let path = workspace_display(path, working_dir);
            RetrievalAnchor {
                label: Some(path.clone()),
                read_path: Some(path),
                start_line: None,
                end_line: None,
            }
        })
        .collect();

    ToolOutputProfile::Retrieval(RetrievalProfile {
        subject: format!(
            "pattern=\"{pattern}\"; path=\"{}\"",
            workspace_display(base_dir, working_dir)
        ),
        total: Some(total as u64),
        shown: Some(shown_paths.len() as u64),
        anchors,
    })
}
