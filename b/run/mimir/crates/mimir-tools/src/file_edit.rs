// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Matchers run from exact to tolerant; the first with any candidate decides, and only if it finds one place.

use crate::{
    FileChangeFile, FileChangeProfile, FileChangeStatus, PermissionLevel, Tool, ToolContext,
    ToolDisplayKind, ToolOutputProfile, ToolPresentation, ToolResult, ToolRetryPolicy, file_access,
    file_context::{self, ObservedContent},
    path_guidance::workspace_display,
    source_rows,
    text::{LineEnding, SplitText, split_file_text},
};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;
use std::fmt::Write as _;
use std::ops::Range;
use std::path::Path;

mod copied_rows;
mod line_diff;
mod matching;

use copied_rows::clean;
use line_diff::apply_lines;
use matching::{Level, Matches, closest, find, is_generic, occurrences, percent};
use source_rows::RowMark;

pub struct EditFileTool;

const FILE_CHANGE_CONTEXT_LINES: usize = 3;
const UPDATED_CONTEXT_LINES: usize = 3;
const MAX_LISTED_MATCHES: usize = 8;
const MAX_LISTED_LINES: usize = 20;
const MAX_BLOCK_ROWS: usize = 40;
/// Shorter `new_string` text is too common to show that an edit was applied.
const MIN_APPLIED_CHARS: usize = 16;
const STALE_NOTE: &str = "Note: this file changed since your last read; reread before edits that depend on surrounding content.";

#[async_trait]
impl Tool for EditFileTool {
    fn name(&self) -> &str {
        crate::tool_names::EDIT_FILE
    }

    fn presentation(&self, input: &Value) -> ToolPresentation {
        crate::tool_presentation::files(ToolDisplayKind::FileChange, "Edit", input, "path")
            .with_running_title("Editing file")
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
                "path": {"type": "string", "description": crate::path_guidance::FILE_PATH_DESCRIPTION},
                "old_string": {
                    "type": "string",
                    "description": "Exact current text to replace, copied without the line numbers of read/grep rows."
                },
                "new_string": {
                    "type": "string",
                    "description": "Replacement text; \"\" deletes the match."
                },
                "replace_all": {
                    "type": "boolean",
                    "default": false,
                    "description": "Replace every occurrence; otherwise old_string must match one place."
                }
            },
            "required": ["path", "old_string", "new_string"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::explicit_contract(
            self,
            "Replace text in an existing file.",
            "Copy old_string from read, grep or edit output without the N<TAB>, N: or N- prefixes; include enough surrounding lines to match one place, or set replace_all. Several edit_file calls in one response apply in order. Use write_file to create or fully rewrite a file.",
            &[
                r#"{"path":"src/lib.rs","old_string":"let enabled = false;","new_string":"let enabled = true;"}"#,
                r#"{"path":"src/lib.rs","old_string":"fn old() {\n    work();\n}","new_string":"fn updated() {\n    work();\n}"}"#,
                r#"{"path":"src/lib.rs","old_string":"old_name","new_string":"new_name","replace_all":true}"#,
            ],
            "A failed edit changes nothing; most errors show the current rows to copy from.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input: EditInput = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => {
                return ToolResult::error(format!(
                    "Invalid edit input: use {{path, old_string, new_string, replace_all?}}: {error}"
                ))
                .with_retry_policy(ToolRetryPolicy::ContractRejected);
            }
        };
        let request = match Request::new(&input) {
            Ok(request) => request,
            Err(message) => {
                return ToolResult::error(message)
                    .with_retry_policy(ToolRetryPolicy::ContractRejected);
            }
        };

        // Held from the read through the write, so no other tool of this agent tree changes the file in between.
        let access = file_access::write_files(ctx).await;
        let path = match crate::path_guidance::contained_path(&input.path, "path", ctx) {
            Ok(path) => path,
            Err(message) => {
                return ToolResult::error(message).with_retry_policy(ToolRetryPolicy::Refused);
            }
        };
        if !path.exists() {
            let message =
                crate::path_guidance::missing_path_error("File", "path", &input.path, &path, ctx)
                    .await;
            return ToolResult::error(message).with_retry_policy(ToolRetryPolicy::Retryable);
        }
        let display_path = workspace_display(&path, &ctx.working_dir);
        let original = match tokio::fs::read_to_string(&path).await {
            Ok(text) => text,
            Err(error) => {
                let message = crate::path_guidance::path_io_error(
                    "Failed to read file before edit",
                    &error,
                    "path",
                    &input.path,
                    &path,
                    ctx,
                )
                .await;
                return ToolResult::error(message).with_retry_policy(ToolRetryPolicy::Retryable);
            }
        };
        if let Some(refusal) = file_access::stale_approval(ctx, &path, Some(&original)) {
            return refusal;
        }
        let observed = ctx
            .tool_runtime
            .observed_file_content(&path, &file_context::sha256_hex(original.as_bytes()));

        let document = Document::new(&original);
        let edit = match plan_edit(&document, &request, observed) {
            Ok(edit) => edit,
            Err(message) => {
                return ToolResult::error(format!("{display_path}: {message}"))
                    .with_retry_policy(ToolRetryPolicy::Retryable);
            }
        };
        let updated = document.splice(&edit.replacements);
        if updated.file == original {
            return ToolResult::error(format!(
                "{display_path}: the edit leaves the file unchanged; nothing was written."
            ))
            .with_retry_policy(ToolRetryPolicy::Retryable);
        }
        let mimir_write = ctx.tool_runtime.begin_mimir_file_write(&path);
        if let Err(message) =
            write_unchanged_since_read(&access, &path, &original, &updated.file, mimir_write).await
        {
            return ToolResult::error(format!("{display_path}: {message}"))
                .with_retry_policy(ToolRetryPolicy::Retryable);
        }
        ctx.tool_runtime.record_file_context(
            &path,
            &updated.file,
            crate::FileContextSource::MimirEdited,
        );

        let change = FileChangeFile::from_text_diff(
            &display_path,
            FileChangeStatus::Updated,
            &original,
            &updated.file,
            Some(u64::try_from(edit.lines.len()).unwrap_or(u64::MAX)),
            FILE_CHANGE_CONTEXT_LINES,
        );
        let output = format_success(&display_path, &edit, &change, &updated, observed);
        ToolResult::success(output).with_output_profile(ToolOutputProfile::FileChange(
            FileChangeProfile::single(change),
        ))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EditInput {
    path: String,
    old_string: String,
    new_string: String,
    #[serde(default)]
    replace_all: bool,
}

struct Request {
    strings: Strings,
    replace_all: bool,
}

impl Request {
    fn new(input: &EditInput) -> Result<Self, &'static str> {
        let strings = Strings {
            old: input.old_string.replace("\r\n", "\n"),
            new: input.new_string.replace("\r\n", "\n"),
        };
        if strings.old.is_empty() {
            return Err(
                "old_string is empty; nothing was changed. Use write_file to create a file or replace all of it; to insert text, include a neighbouring line in both old_string and new_string.",
            );
        }
        if strings.old == strings.new {
            return Err("old_string and new_string are identical; nothing to change.");
        }
        Ok(Self {
            strings,
            replace_all: input.replace_all,
        })
    }
}

#[derive(Clone)]
struct Strings {
    old: String,
    new: String,
}

struct Replacement {
    range: Range<usize>,
    text: String,
}

struct PlannedEdit {
    replacements: Vec<Replacement>,
    /// 1-based first line of each replaced place.
    lines: Vec<usize>,
    notes: Vec<String>,
}

fn plan_edit(
    document: &Document<'_>,
    request: &Request,
    observed: ObservedContent,
) -> Result<PlannedEdit, String> {
    let mut strings = request.strings.clone();
    let mut notes = Vec::new();
    let mut found = find(document, &strings);
    if found.is_none()
        && let Some(cleaned) = clean(document, &strings)?
    {
        found = find(document, &cleaned.strings).filter(|matches| {
            cleaned.confirm_line.is_none_or(|line| {
                matches.ranges.len() == 1 && document.line_of(matches.ranges[0].start) + 1 == line
            })
        });
        if found.is_some() && cleaned.strings.old == cleaned.strings.new {
            return Err(format!(
                "old_string and new_string are identical after removing {} copied from tool output; nothing to change.",
                cleaned.removed
            ));
        }
        notes.push(format!(
            "removed {} copied from tool output before matching",
            cleaned.removed
        ));
        strings = cleaned.strings;
    }
    match found {
        Some(matches) => resolve(document, matches, request.replace_all, observed, notes),
        None => Err(not_found(document, &strings)),
    }
}

fn resolve(
    document: &Document<'_>,
    matches: Matches,
    replace_all: bool,
    observed: ObservedContent,
    mut notes: Vec<String>,
) -> Result<PlannedEdit, String> {
    let old_lines = lines_of(&matches.strings.old).len();
    let spans = matches
        .ranges
        .iter()
        .map(|range| {
            if matches.level.applies_lines() {
                document.lines_span(range, old_lines)
            } else {
                document.text_span(range)
            }
        })
        .collect::<Vec<_>>();
    check_placement(document, &matches, &spans, replace_all, observed)?;
    let Matches {
        level,
        ranges,
        strings,
        tolerated,
    } = matches;
    if let Some(ignored) = level.ignored_difference(&strings) {
        return Err(format!(
            "old_string and new_string differ only in {ignored}, which this match ignores; nothing was changed. To change only that, copy old_string exactly from the file."
        ));
    }

    let mut replacements = Vec::with_capacity(ranges.len());
    let mut reindented = false;
    let mut line_break = None;
    for (range, span) in ranges.iter().zip(&spans) {
        let floor = replacements
            .last()
            .map_or(0, |previous: &Replacement| previous.range.end);
        if !level.applies_lines() {
            let (replacement, note) =
                document.text_replacement(range, &strings.old, &strings.new, floor);
            line_break = line_break.or(note);
            replacements.push(replacement);
            continue;
        }
        let applied = apply_lines(&document.text[range.clone()], &strings.old, &strings.new)
            .map_err(|changed| changed.message(document, *span, &tolerated))?;
        reindented |= applied.reindented;
        replacements.push(document.line_replacement(range, applied.lines, floor));
    }
    if level != Level::Exact {
        notes.push(format!("old_string matched {} {tolerated}", places(&spans)));
    }
    if level == Level::SimilarBlock {
        notes.push(
            "where old_string differs from the file on lines the edit leaves unchanged, the file's text was kept".into(),
        );
    }
    if reindented {
        notes.push("new_string was re-indented to the file's indentation".into());
    }
    if let Some(note) = line_break {
        notes.push(note.into());
    }
    Ok(PlannedEdit {
        replacements,
        lines: spans.iter().map(|span| span.first + 1).collect(),
        notes,
    })
}

fn check_placement(
    document: &Document<'_>,
    matches: &Matches,
    spans: &[Span],
    replace_all: bool,
    observed: ObservedContent,
) -> Result<(), String> {
    let (level, tolerated) = (matches.level, &matches.tolerated);
    // Only a similar block tolerates different text, so only it needs a current view of the file.
    if level == Level::SimilarBlock && observed != ObservedContent::Current {
        let reason = if observed == ObservedContent::Unseen {
            "this file has not been read in this session"
        } else {
            "the file changed since your last read"
        };
        return Err(format!(
            "old_string matches {} only {tolerated}, and {reason}; nothing was changed. Copy old_string exactly from these current rows, or reread the file:\n{}",
            places(spans),
            document.match_rows(spans),
        ));
    }
    let allows_replace_all = matches!(level, Level::Exact | Level::LineTrimmed);
    if replace_all {
        if !allows_replace_all {
            return Err(format!(
                "old_string matches {} only {tolerated}, and replace_all needs it to match exactly or apart from whitespace at line ends; nothing was changed. Copy old_string exactly, or drop replace_all to edit one place:\n{}",
                places(spans),
                document.match_rows(spans),
            ));
        }
        if matches
            .ranges
            .windows(2)
            .any(|pair| pair[1].start < pair[0].end)
        {
            return Err(format!(
                "occurrences of old_string overlap ({}); nothing was changed. replace_all cannot replace overlapping text; include more surrounding text so occurrences are separate.",
                places(spans)
            ));
        }
    } else if spans.len() > 1 {
        let qualifier = if level == Level::Exact {
            String::new()
        } else {
            format!(" {tolerated}")
        };
        let alternative = if allows_replace_all {
            " or set replace_all to change every occurrence"
        } else {
            ""
        };
        return Err(format!(
            "old_string matches {} places{qualifier} ({}); nothing was changed. Include more surrounding lines so it matches one place{alternative}.\n{}",
            spans.len(),
            places(spans),
            document.match_rows(spans),
        ));
    }
    Ok(())
}

/// 0-based first and last line of a place in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Span {
    first: usize,
    last: usize,
}

struct Document<'a> {
    original: &'a str,
    split: SplitText,
    /// The lines joined by `\n`, ending with one when the file does.
    text: String,
    starts: Vec<usize>,
    original_starts: Vec<usize>,
}

impl<'a> Document<'a> {
    fn new(original: &'a str) -> Self {
        let split = split_file_text(original);
        let mut text = String::with_capacity(original.len());
        let mut starts = Vec::with_capacity(split.lines.len());
        let mut original_starts = Vec::with_capacity(split.lines.len());
        let mut offset = if split.bom { '\u{feff}'.len_utf8() } else { 0 };
        for (line, ending) in split.lines.iter().zip(&split.endings) {
            starts.push(text.len());
            original_starts.push(offset);
            text.push_str(line);
            if *ending != LineEnding::None {
                text.push('\n');
            }
            offset += line.len() + ending.as_str().len();
        }
        Self {
            original,
            split,
            text,
            starts,
            original_starts,
        }
    }

    fn lines(&self) -> &[String] {
        &self.split.lines
    }

    fn line_of(&self, offset: usize) -> usize {
        self.starts.partition_point(|&start| start <= offset) - 1
    }

    fn block(&self, first: usize, last: usize) -> Range<usize> {
        self.starts[first]..self.starts[last] + self.split.lines[last].len()
    }

    fn windows(&self, count: usize, matches: impl Fn(&str, usize) -> bool) -> Vec<Range<usize>> {
        let lines = self.lines();
        if count == 0 || count > lines.len() {
            return Vec::new();
        }
        (0..=lines.len() - count)
            .filter(|&first| (0..count).all(|index| matches(&lines[first + index], index)))
            .map(|first| self.block(first, first + count - 1))
            .collect()
    }

    fn original_offset(&self, offset: usize) -> usize {
        let line = self.line_of(offset);
        let column = offset - self.starts[line];
        let length = self.split.lines[line].len();
        if column <= length {
            self.original_starts[line] + column
        } else {
            self.original_starts[line] + length + self.split.endings[line].as_str().len()
        }
    }

    /// The ending of the line `range` starts on, or the file's usual one on a final line without an ending.
    fn ending_for(&self, range: &Range<usize>) -> &'static str {
        match self.split.endings[self.line_of(range.start)] {
            LineEnding::None => self.split.newline.as_str(),
            ending => ending.as_str(),
        }
    }

    /// A whole-line match keeps `old`'s final break and deletes lines with theirs, unless that would undo the edit.
    fn text_replacement(
        &self,
        range: &Range<usize>,
        old: &str,
        new: &str,
        floor: usize,
    ) -> (Replacement, Option<&'static str>) {
        let starts_line = range.start == 0 || self.text.as_bytes()[range.start - 1] == b'\n';
        let followed_by_break = self.text[range.end..].starts_with('\n');
        let ends_line = old.ends_with('\n') || followed_by_break || range.end == self.text.len();
        let literal = || Replacement {
            range: range.clone(),
            text: new.to_string(),
        };
        if !(starts_line && ends_line) {
            return (literal(), None);
        }
        if new.is_empty() {
            if old.ends_with('\n') {
                return (literal(), None);
            }
            let replacement = self.line_replacement(range, Vec::new(), floor);
            let note = (replacement.range != *range)
                .then_some("the deleted lines' line break was removed with them");
            return (replacement, note);
        }
        let text = match (old.ends_with('\n'), new.strip_suffix('\n')) {
            (true, None) => format!("{new}\n"),
            (false, Some(trimmed)) if followed_by_break && trimmed != old => trimmed.to_string(),
            _ => return (literal(), None),
        };
        let replacement = Replacement {
            range: range.clone(),
            text,
        };
        (
            replacement,
            Some("new_string's final line break was matched to the whole lines it replaces"),
        )
    }

    /// With no `lines`, the block's following break goes too; at end of file the one before, unless already taken.
    fn line_replacement(
        &self,
        block: &Range<usize>,
        lines: Vec<String>,
        floor: usize,
    ) -> Replacement {
        let mut range = block.clone();
        if lines.is_empty() {
            if self.text[range.end..].starts_with('\n') {
                range.end += 1;
            } else if range.start > floor {
                range.start -= 1;
            }
        }
        Replacement {
            range,
            text: lines.join("\n"),
        }
    }

    fn splice(&self, replacements: &[Replacement]) -> Updated {
        let mut file = String::with_capacity(self.original.len());
        let mut text = String::with_capacity(self.text.len());
        let mut ranges = Vec::with_capacity(replacements.len());
        let (mut cursor, mut original_cursor, mut line) = (0, 0, 0);
        for replacement in replacements {
            let range = &replacement.range;
            let start = self.original_offset(range.start);
            file.push_str(&self.original[original_cursor..start]);
            file.push_str(&replacement.text.replace('\n', self.ending_for(range)));
            original_cursor = self.original_offset(range.end);

            let kept = &self.text[cursor..range.start];
            line += kept.matches('\n').count();
            text.push_str(kept);
            text.push_str(&replacement.text);
            let added = replacement.text.matches('\n').count();
            ranges.push(source_rows::UpdatedRange {
                final_start: line,
                final_end: (!replacement.text.is_empty()).then(|| {
                    line + replacement
                        .text
                        .trim_end_matches('\n')
                        .matches('\n')
                        .count()
                }),
            });
            line += added;
            cursor = range.end;
        }
        file.push_str(&self.original[original_cursor..]);
        text.push_str(&self.text[cursor..]);
        Updated { file, text, ranges }
    }

    fn rows(&self, first: usize, last: usize) -> String {
        let last = last.min(self.lines().len() - 1);
        (first..=last)
            .map(|index| source_rows::row(index + 1, RowMark::Read, &self.lines()[index]))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// A final line break ends the last line rather than starting the next.
    fn text_span(&self, range: &Range<usize>) -> Span {
        Span {
            first: self.line_of(range.start),
            last: self.line_of(range.end.saturating_sub(1).max(range.start)),
        }
    }

    fn lines_span(&self, range: &Range<usize>, count: usize) -> Span {
        let first = self.line_of(range.start);
        Span {
            first,
            last: first + count - 1,
        }
    }

    fn block_rows(&self, span: Span) -> String {
        let shown = span.last.min(span.first + MAX_BLOCK_ROWS - 1);
        let mut rows = format!("```text\n{}\n```", self.rows(span.first, shown));
        if shown < span.last {
            let _ = write!(rows, "\n[{} more lines]", span.last - shown);
        }
        rows
    }

    fn match_rows(&self, spans: &[Span]) -> String {
        if let [span] = spans {
            return self.block_rows(*span);
        }
        let rows = first_lines(spans)
            .into_iter()
            .take(MAX_LISTED_MATCHES)
            .map(|line| self.rows(line.saturating_sub(1), line + 1))
            .collect::<Vec<_>>()
            .join("\n...\n");
        format!("```text\n{rows}\n```")
    }
}

fn places(spans: &[Span]) -> String {
    if let [span] = spans {
        return if span.first == span.last {
            format!("line {}", span.first + 1)
        } else {
            format!("lines {}-{}", span.first + 1, span.last + 1)
        };
    }
    match first_lines(spans).as_slice() {
        [line] => format!("line {}", line + 1),
        lines => {
            let lines = lines.iter().map(|line| line + 1).collect::<Vec<_>>();
            format!("lines {}", listed(&lines, MAX_LISTED_MATCHES))
        }
    }
}

fn first_lines(spans: &[Span]) -> Vec<usize> {
    let mut lines = spans.iter().map(|span| span.first).collect::<Vec<_>>();
    lines.dedup();
    lines
}

struct Updated {
    file: String,
    text: String,
    ranges: Vec<source_rows::UpdatedRange>,
}

fn listed(numbers: &[usize], limit: usize) -> String {
    let mut text = numbers
        .iter()
        .take(limit)
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    if numbers.len() > limit {
        let _ = write!(text, " and {} more", numbers.len() - limit);
    }
    text
}

/// A final line break ends the last line instead of starting an empty one.
fn lines_of(text: &str) -> Vec<&str> {
    split_final_break(text).0.split('\n').collect()
}

fn split_final_break(text: &str) -> (&str, &str) {
    text.strip_suffix('\n')
        .map_or((text, ""), |body| (body, "\n"))
}

fn not_found(document: &Document<'_>, strings: &Strings) -> String {
    if document.text.is_empty() {
        return "old_string was not found; the file is empty. Use write_file to give it content."
            .into();
    }
    if let Some(range) = already_applied(document, &strings.new) {
        let span = document.text_span(&range);
        return format!(
            "old_string was not found, and new_string is already present at {}; nothing was changed. If an earlier edit made this change, move on; otherwise copy old_string from the current rows:\n{}",
            places(&[span]),
            document.block_rows(span),
        );
    }
    let Some((first, last, score)) = closest(document, &lines_of(&strings.old)) else {
        return "old_string was not found, and no similar text was found; nothing was changed. Reread the file and copy old_string from it.".into();
    };
    let span = Span { first, last };
    format!(
        "old_string was not found; nothing was changed. Closest text ({}% similar) at {}:\n{}\nCopy old_string from these rows without the line numbers, or reread the file.",
        percent(score),
        places(&[span]),
        document.block_rows(span),
    )
}

fn already_applied(document: &Document<'_>, new: &str) -> Option<Range<usize>> {
    let wanted = new.trim();
    if wanted.chars().count() < MIN_APPLIED_CHARS || wanted.lines().all(is_generic) {
        return None;
    }
    match occurrences(&document.text, wanted).as_slice() {
        [range] => Some(range.clone()),
        _ => None,
    }
}

/// Only writers outside Mimir can change the file between this check and the write.
async fn write_unchanged_since_read(
    access: &file_access::FileWrites,
    path: &Path,
    expected: &str,
    text: &str,
    mimir_write: file_context::MimirFileWriteGuard,
) -> Result<(), String> {
    let current = tokio::fs::read_to_string(path)
        .await
        .map_err(|error| format!("Failed to recheck file before writing: {error}"))?;
    if current != expected {
        return Err(
            "the file changed on disk while the edit was prepared; nothing was written. Reread it and retry."
                .to_string(),
        );
    }
    access
        .write(path.to_path_buf(), text.to_owned(), mimir_write)
        .await
        .map_err(|error| format!("Failed to write edit: {error}"))
}

fn format_success(
    path: &str,
    edit: &PlannedEdit,
    change: &FileChangeFile,
    updated: &Updated,
    observed: ObservedContent,
) -> String {
    let (count, lines) = (edit.lines.len(), listed(&edit.lines, MAX_LISTED_LINES));
    let mut output = if count == 1 {
        format!("Edited {path}: replaced 1 occurrence at line {lines}")
    } else {
        format!("Edited {path}: replaced {count} occurrences at lines {lines}")
    };
    let _ = write!(
        output,
        " (+{}, -{} lines).",
        change
            .additions
            .map_or_else(|| "unknown".to_string(), |n| n.to_string()),
        change
            .deletions
            .map_or_else(|| "unknown".to_string(), |n| n.to_string())
    );
    if !edit.notes.is_empty() {
        output.push_str("\n\nCorrections:");
        for note in &edit.notes {
            let _ = write!(output, "\n- {note}");
        }
    }
    if observed == ObservedContent::Stale {
        output.push_str("\n\n");
        output.push_str(STALE_NOTE);
    }
    let lines = split_file_text(&updated.text).lines;
    let windows = source_rows::updated_windows(lines.len(), &updated.ranges, UPDATED_CONTEXT_LINES);
    let _ = write!(
        output,
        "\n\n```text\n{}\n```",
        source_rows::updated_context(&lines, &windows)
    );
    output
}

#[cfg(test)]
mod tests;
