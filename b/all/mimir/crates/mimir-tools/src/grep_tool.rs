// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{collections::BTreeMap, fmt::Write as _, path::Path};

use crate::tool_primitives::search as psearch;
use crate::{
    FileContextSource, PermissionLevel, RetrievalAnchor, RetrievalProfile, Tool, ToolContext,
    ToolDisplayKind, ToolOutputProfile, ToolPresentation, ToolPresentationOverride, ToolResult,
    ToolResultState, file_access, path_guidance::workspace_display, source_rows,
    text::split_file_text,
};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;

const MAX_GREP_CONTEXT_LINES: usize = 5;
const DEFAULT_LIMIT: usize = 100;
const MAX_HIDDEN_FILES: usize = 8;

pub struct GrepTool;

#[async_trait]
impl Tool for GrepTool {
    fn name(&self) -> &str {
        crate::tool_names::GREP
    }

    fn presentation(&self, input: &Value) -> ToolPresentation {
        crate::tool_presentation::files(
            ToolDisplayKind::FileContentSearch,
            "Search file contents",
            input,
            "path",
        )
        .with_running_title("Searching file contents")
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

    fn orders_file_access(&self) -> bool {
        true
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "pattern": { "type": "string", "description": "Regex matched per line; an invalid regex is searched as literal text." },
                "path": { "type": "string", "description": crate::path_guidance::SEARCH_PATH_DESCRIPTION },
                "glob": { "type": "string", "description": "File filter such as *.py or **/*.{ts,tsx}; use {a,b}, not a|b." },
                "include_ignored": { "type": "boolean", "description": "Also search ignored files (default false).", "default": false },
                "limit": { "type": "integer", "minimum": 1, "description": "Max matches (default 100)." },
                "case_sensitive": { "type": "boolean", "description": "Default: case-insensitive unless the pattern has an uppercase letter." },
                "context_lines": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": MAX_GREP_CONTEXT_LINES,
                    "description": "Lines of context around each match."
                }
            },
            "required": ["pattern"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::compact_contract(
            self,
            "Search file contents with a regex, like grep -rn. Matches return as N:line rows grouped by file (context rows use N-); the number and marker are not file content. Skips ignored, binary and .git files. A line over 2000 characters shows only its start and length.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Input {
            pattern: String,
            path: Option<String>,
            glob: Option<String>,
            #[serde(default)]
            include_ignored: bool,
            limit: Option<usize>,
            case_sensitive: Option<bool>,
            context_lines: Option<usize>,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return ToolResult::error(format!("Invalid input: {error}")),
        };
        // No write may land between the search and its rows.
        let _files = file_access::read_files(ctx).await;
        let requested_path = input.path.as_deref().unwrap_or(".");
        let search_path = match crate::path_guidance::readable_path(requested_path, "path", ctx) {
            Ok(path) => path,
            Err(message) => {
                return ToolResult::error(message)
                    .with_retry_policy(crate::ToolRetryPolicy::Refused);
            }
        };
        match tokio::fs::metadata(&search_path).await {
            Ok(metadata) if metadata.is_file() || metadata.is_dir() => {}
            Ok(_) => {
                return ToolResult::error(format!(
                    "search_contents_by_grep requires a regular file or directory.\nRequested path: {requested_path}\nResolved path: {}",
                    search_path.display()
                ));
            }
            Err(error) => {
                return ToolResult::error(
                    crate::path_guidance::path_io_error(
                        "Failed to inspect search path",
                        &error,
                        "path",
                        requested_path,
                        &search_path,
                        ctx,
                    )
                    .await,
                );
            }
        }

        let limit = input.limit.unwrap_or(DEFAULT_LIMIT).max(1);
        let glob = psearch::nonblank_glob(input.glob.as_deref());
        let request = psearch::GrepRequest {
            pattern: input.pattern.clone(),
            case_sensitive: input.case_sensitive,
            glob: glob.map(str::to_owned),
            include_ignored: input.include_ignored,
            keep: limit,
        };
        let found =
            match psearch::grep(request, &search_path, &ctx.working_dir, &ctx.cancel_token).await {
                Ok(found) => found,
                Err(error) => {
                    return ToolResult::error(format!(
                        "Search failed: {error}\nPattern: {}\nSearch path: {requested_path}",
                        input.pattern
                    ));
                }
            };
        let header = SearchHeader {
            pattern: &input.pattern,
            path: requested_path,
            glob,
            found: &found,
        };
        if found.total == 0 {
            return no_matches(&header);
        }

        let context_lines = input
            .context_lines
            .unwrap_or_default()
            .min(MAX_GREP_CONTEXT_LINES);
        let rendered = render_matches(&found.matches, ctx, context_lines).await;
        let mut output = header.render(rendered.shown.len());
        output.push('\n');
        output.push_str(&rendered.body);
        // The first match the output budget cut tells the model where to continue.
        let budget_cut = found.matches.get(rendered.shown.len());
        if let Some(hidden) = hidden_summary(&found, &rendered.shown, budget_cut, &ctx.working_dir)
        {
            output.push_str("\n\n");
            output.push_str(&hidden);
        }
        ToolResult::success(output)
            .with_output_profile(grep_output_profile(
                &input.pattern,
                requested_path,
                &ctx.working_dir,
                found.total,
                &rendered.shown,
            ))
            .with_presentation(ToolPresentationOverride::default().with_summary(input.pattern))
    }
}

struct SearchHeader<'a> {
    pattern: &'a str,
    path: &'a str,
    glob: Option<&'a str>,
    found: &'a psearch::GrepMatches,
}

impl SearchHeader<'_> {
    fn render(&self, shown: usize) -> String {
        let found = self.found;
        let mut output = format!(
            "Search Results\nPattern: {}\nPath: {}\n",
            self.pattern, self.path
        );
        if let Some(glob) = self.glob {
            let _ = writeln!(output, "Glob: {glob}");
        }
        let _ = writeln!(output, "Case-sensitive: {}", found.case_sensitive);
        let at_least = if found.capped { "at least " } else { "" };
        let _ = writeln!(
            output,
            "Results {shown}/{at_least}{} in {} of {} files searched",
            found.total,
            found.per_file.len(),
            found.files_searched
        );
        // Skipped binaries are routine; files too large or unreadable may hide results from the model.
        let skipped = psearch::Skipped {
            binary: 0,
            ..found.skipped
        };
        if skipped.total() > 0 {
            let _ = writeln!(output, "Not searched: {skipped}");
        }
        if let Some(error) = &found.literal_fallback {
            let _ = writeln!(
                output,
                "Pattern is not a valid regex ({}); it was searched as literal text.",
                error.lines().last().unwrap_or(error).trim()
            );
        }
        if found.bars_as_or {
            output.push_str(
                "Nothing matched \\| as a plain |, so it was searched as \"or\", which is written | here.\n",
            );
        }
        output
    }
}

fn no_matches(header: &SearchHeader<'_>) -> ToolResult {
    let mut output = header.render(0);
    let found = header.found;
    let summary = if found.files_searched == 0 && found.skipped.total() > 0 {
        let _ = write!(
            output,
            "\nNo files were searched as text: every candidate was skipped ({}). Use shell tools for binary or very large files.",
            found.skipped
        );
        "no text files searched"
    } else if found.files_searched == 0 {
        let _ = write!(
            output,
            "\nNo files were searched: {} left no candidate files. Check the path, or match the glob against paths relative to path or the workspace.",
            header
                .glob
                .map_or_else(|| "the path".to_string(), |glob| format!("glob `{glob}`"))
        );
        "no files searched"
    } else {
        let _ = write!(
            output,
            "\nNo matches found. Try a broader regex, a different case, or search_paths_by_glob to locate candidate files."
        );
        if !found.bars_as_or && psearch::has_escape(header.pattern, '|') {
            output.push_str(" \\| is a plain | here; write | for \"or\".");
        }
        if header.pattern.contains('\n') || psearch::has_escape(header.pattern, 'n') {
            output.push_str(" A pattern matches within one line, never across a line break.");
        }
        header.pattern
    };
    ToolResult::success(output).with_presentation(ToolPresentationOverride {
        result_state: Some(ToolResultState::NoMatches),
        summary: Some(summary.to_string()),
        ..ToolPresentationOverride::default()
    })
}

fn hidden_summary(
    found: &psearch::GrepMatches,
    shown: &[psearch::SearchMatch],
    budget_cut: Option<&psearch::SearchMatch>,
    working_dir: &Path,
) -> Option<String> {
    let mut shown_per_file = BTreeMap::<&Path, usize>::new();
    for search_match in shown {
        *shown_per_file.entry(&search_match.file).or_default() += 1;
    }
    let mut hidden = found
        .per_file
        .iter()
        .filter_map(|(path, count)| {
            let remaining = count - shown_per_file.get(path.as_path()).copied().unwrap_or(0);
            (remaining > 0).then_some((path, remaining))
        })
        .collect::<Vec<_>>();
    if hidden.is_empty() {
        return None;
    }
    let total = hidden.iter().map(|(_, count)| count).sum::<usize>();
    let files = hidden.len();
    hidden.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    let mut listed = hidden
        .iter()
        .take(MAX_HIDDEN_FILES)
        .map(|(path, count)| format!("{} ({count})", workspace_display(path, working_dir)))
        .collect::<Vec<_>>();
    if files > MAX_HIDDEN_FILES {
        listed.push(format!("{} more files", files - MAX_HIDDEN_FILES));
    }
    let at_least = if found.capped { "at least " } else { "" };
    let next = budget_cut.map_or_else(
        || "Narrow path or glob, or raise limit.".to_string(),
        |next| {
            let path = workspace_display(&next.file, working_dir);
            format!(
                "The output budget filled before the limit; the next match is {path}:{}. Narrow path, glob, or pattern, or read {path} from start_line {}.",
                next.line_number, next.line_number
            )
        },
    );
    Some(format!(
        "Hidden: {at_least}{total} more matches in {files} files: {}. {next}",
        listed.join(", ")
    ))
}

struct RenderedMatches {
    body: String,
    shown: Vec<psearch::SearchMatch>,
}

async fn render_matches(
    matches: &[psearch::SearchMatch],
    ctx: &ToolContext,
    context_lines: usize,
) -> RenderedMatches {
    let mut remaining = source_rows::MAX_PREVIEW_CHARS;
    let mut sections = Vec::new();
    let mut shown = Vec::new();
    for group in matches.chunk_by(|a, b| a.file == b.file) {
        let file = &group[0].file;
        let header = format!("--- {} ---", workspace_display(file, &ctx.working_dir));
        if header.len() + 1 >= remaining {
            break;
        }
        let source = FileRows::load(file).await;
        let mut rows = vec![header];
        let mut used = rows[0].len() + 1;
        let mut previous_end = 0;
        let mut rendered = 0;
        for (index, search_match) in group.iter().enumerate() {
            let line = search_match.line_number;
            let start = line
                .saturating_sub(context_lines)
                .max(previous_end + 1)
                .max(1);
            let end = group.get(index + 1).map_or(line + context_lines, |next| {
                (line + context_lines).min(next.line_number.saturating_sub(1))
            });
            let gap = usize::from(previous_end > 0 && start > previous_end + 1) * 4;
            let window = (start..=end.max(line))
                .filter_map(|number| source.row(number, number == line, search_match))
                .collect::<Vec<_>>();
            let cost = window.iter().map(|row| row.len() + 1).sum::<usize>() + gap;
            if used + cost > remaining {
                break;
            }
            if previous_end > 0 && start > previous_end + 1 {
                rows.push("...".to_string());
            }
            rows.extend(window);
            used += cost;
            previous_end = end.max(line);
            rendered += 1;
        }
        if rendered == 0 {
            break;
        }
        if let Some(raw) = &source.raw {
            ctx.tool_runtime
                .record_file_context(file, raw, FileContextSource::ReadTool);
        }
        remaining -= used;
        sections.push(rows.join("\n"));
        shown.extend(group[..rendered].iter().cloned());
        if rendered < group.len() {
            break;
        }
    }
    RenderedMatches {
        body: sections.join("\n\n"),
        shown,
    }
}

struct FileRows {
    raw: Option<String>,
    lines: Vec<String>,
}

impl FileRows {
    async fn load(path: &Path) -> Self {
        let Ok(raw) = tokio::fs::read_to_string(path).await else {
            return Self {
                raw: None,
                lines: Vec::new(),
            };
        };
        let lines = split_file_text(&raw).lines;
        Self {
            raw: Some(raw),
            lines,
        }
    }

    fn row(
        &self,
        number: usize,
        is_match: bool,
        search_match: &psearch::SearchMatch,
    ) -> Option<String> {
        let mark = if is_match {
            source_rows::RowMark::Match
        } else {
            source_rows::RowMark::Context
        };
        let line = match self.lines.get(number - 1) {
            Some(line) => line.as_str(),
            // The file changed or became unreadable since the search; keep the match itself.
            None if is_match => &search_match.line_content,
            None => return None,
        };
        Some(source_rows::row(number, mark, line))
    }
}

fn grep_output_profile(
    pattern: &str,
    requested_path: &str,
    working_dir: &Path,
    total: usize,
    matches: &[psearch::SearchMatch],
) -> ToolOutputProfile {
    let anchors = matches
        .iter()
        .map(|search_match| {
            let line = u64::try_from(search_match.line_number).ok();
            let path = workspace_display(&search_match.file, working_dir);
            RetrievalAnchor {
                label: Some(format!("{path}:{}", search_match.line_number)),
                read_path: Some(path),
                start_line: line,
                end_line: line,
            }
        })
        .collect();

    ToolOutputProfile::Retrieval(RetrievalProfile {
        subject: format!("pattern=\"{pattern}\"; path=\"{requested_path}\""),
        total: Some(total as u64),
        shown: Some(matches.len() as u64),
        anchors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn search(pattern: &str) -> String {
        let temp = tempfile::tempdir().unwrap();
        std::fs::write(
            temp.path().join("a.rs"),
            "// TODO one\n// FIXME two\nlet a = b | c;\nopen(x)\nclose(x)\n",
        )
        .unwrap();
        let ctx = crate::test_support::tool_context(temp.path());
        let input = serde_json::json!({"pattern": pattern});
        let result = GrepTool.execute(input, &ctx).await;
        assert!(!result.is_error, "{}", result.content);
        result.content
    }

    #[tokio::test]
    async fn an_escaped_bar_means_or_only_when_nothing_matches_it_as_text() {
        for (pattern, rows) in [
            (r"TODO\|FIXME", ["1:", "2:"]),
            (r"open(\|close(", ["4:", "5:"]),
        ] {
            let found = search(pattern).await;
            assert!(found.contains("Results 2/2 in 1 of 1"), "{found}");
            assert!(found.contains("searched as \"or\""), "{found}");
            assert!(rows.iter().all(|row| found.contains(row)), "{found}");
        }

        let text = search(r"b \| c").await;
        assert!(text.contains("Results 1/1 in 1 of 1"), "{text}");
        assert!(!text.contains("\"or\""), "{text}");

        // As "or" these would match lines that have nothing to do with the text asked for.
        for pattern in [r"one \| two", r"x\|\|y", r"\|TODO\|"] {
            let none = search(pattern).await;
            assert!(none.contains("No matches found"), "{none}");
            assert!(none.contains("write | for \"or\""), "{none}");
        }
        let none = search(r"absent\\|missing").await;
        assert!(!none.contains("\"or\""), "{none}");
    }

    #[tokio::test]
    async fn a_pattern_across_lines_is_told_why_it_finds_nothing() {
        for pattern in ["one\n// FIXME", r"one\n// FIXME"] {
            let none = search(pattern).await;
            assert!(none.contains("never across a line break"), "{none}");
        }
        assert!(!search("absent").await.contains("line break"));
    }
}
