// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    path::{Path, PathBuf},
    time::Duration,
};

use mimir_memory::contained_fs::ContainedDir;
use mimir_tools::{ToolOutputProfile, ToolResult};
use serde::{Deserialize, Serialize};

use super::{TOOL_OUTPUT_PROJECTION_DETAILS_KEY, usize_to_u64};

use super::artifacts::{
    RawOutputArtifact, SAVED_OUTPUT_HINT, VerifiedArtifact, artifact_hint,
    checkpoint_artifacts_from_details, runtime_artifact_hint, verified_artifact,
    write_raw_output_artifact_with_runtime,
};
use super::retention::{ToolRetentionFacts, retention_facts};
use crate::{ArtifactFilesystem, ToolExecutionRuntime};

pub(super) const MAX_MODEL_TEXT_CHARS: usize = 20_000;
const MIN_PRESSURE_READ_BODY_CHARS: usize = 2_000;
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputReductionKind {
    GenericExcerpt,
}

impl OutputReductionKind {
    #[must_use]
    pub const fn is_excerpt(self) -> bool {
        true
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputReduction {
    pub kind: OutputReductionKind,
    pub strategy: String,
    pub detail: String,
    pub original_bytes: u64,
    pub reduced_bytes: u64,
    pub lossy: bool,
}

impl OutputReduction {
    #[must_use]
    pub fn new(
        kind: OutputReductionKind,
        strategy: impl Into<String>,
        detail: impl Into<String>,
        original_bytes: usize,
        reduced_bytes: usize,
        lossy: bool,
    ) -> Self {
        Self {
            kind,
            strategy: strategy.into(),
            detail: detail.into(),
            original_bytes: usize_to_u64(original_bytes),
            reduced_bytes: usize_to_u64(reduced_bytes),
            lossy,
        }
    }

    #[must_use]
    pub const fn saved_bytes(&self) -> u64 {
        self.original_bytes.saturating_sub(self.reduced_bytes)
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolDisplayAvailability {
    Persisted,
    RawArtifactPreferred,
    CanonicalMessage,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolDisplayProjection {
    pub text: String,
    pub availability: ToolDisplayAvailability,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolOutputProjection {
    pub display: ToolDisplayProjection,
    pub model_text: String,
    pub raw_artifact: Option<RawOutputArtifact>,
    pub reductions: Vec<OutputReduction>,
    pub retention: ToolRetentionFacts,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct PersistedToolOutputProjection {
    #[serde(skip_serializing_if = "Option::is_none")]
    display_fallback: Option<String>,
    display_availability: ToolDisplayAvailability,
    raw_artifact: Option<RawOutputArtifact>,
    reductions: Vec<OutputReduction>,
    retention: ToolRetentionFacts,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestoredToolDisplaySource {
    RawArtifact,
    PersistedDisplay,
    ModelProjection,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestoredToolDisplay {
    pub text: String,
    pub source: RestoredToolDisplaySource,
    pub artifact_path: Option<PathBuf>,
}

impl ToolOutputProjection {
    pub const DETAILS_KEY: &'static str = TOOL_OUTPUT_PROJECTION_DETAILS_KEY;

    /// Reads projection metadata using canonical tool-result message content.
    #[must_use]
    pub fn from_details(
        details: &serde_json::Value,
        model_text: impl Into<String>,
    ) -> Option<Self> {
        let persisted: PersistedToolOutputProjection =
            serde_json::from_value(details.get(Self::DETAILS_KEY)?.clone()).ok()?;
        let model_text = model_text.into();
        Some(Self {
            display: ToolDisplayProjection {
                text: persisted
                    .display_fallback
                    .unwrap_or_else(|| model_text.clone()),
                availability: persisted.display_availability,
            },
            model_text,
            raw_artifact: persisted.raw_artifact,
            reductions: persisted.reductions,
            retention: persisted.retention,
        })
    }

    pub fn write_to_details(&self, details: &mut serde_json::Value) {
        if !details.is_object() {
            *details = serde_json::json!({});
        }
        let (display_availability, display_fallback) =
            if self.display.availability == ToolDisplayAvailability::RawArtifactPreferred {
                (ToolDisplayAvailability::RawArtifactPreferred, None)
            } else if self.display.text.is_empty() || self.display.text == self.model_text {
                (ToolDisplayAvailability::CanonicalMessage, None)
            } else {
                (
                    ToolDisplayAvailability::Persisted,
                    Some(self.display.text.clone()),
                )
            };
        let persisted = PersistedToolOutputProjection {
            display_fallback,
            display_availability,
            raw_artifact: self.raw_artifact.clone(),
            reductions: self.reductions.clone(),
            retention: self.retention.clone(),
        };
        if let Some(map) = details.as_object_mut()
            && let Ok(value) = serde_json::to_value(persisted)
        {
            map.insert(Self::DETAILS_KEY.to_string(), value);
        }
    }

    #[must_use]
    pub fn restored_display_text(&self, artifact_root: Option<&Path>) -> RestoredToolDisplay {
        let root = artifact_root.and_then(|path| ContainedDir::open(path, false).ok().flatten());
        self.restored_display_text_from_root(root.as_ref())
    }

    fn restored_display_text_from_root(
        &self,
        artifact_root: Option<&ContainedDir>,
    ) -> RestoredToolDisplay {
        if self.display.availability == ToolDisplayAvailability::RawArtifactPreferred
            && let (Some(root), Some(artifact)) = (artifact_root, self.raw_artifact.as_ref())
            && let Some(VerifiedArtifact { path, bytes }) = verified_artifact(root, artifact)
            && let Ok(text) = String::from_utf8(bytes)
        {
            return RestoredToolDisplay {
                text,
                source: RestoredToolDisplaySource::RawArtifact,
                artifact_path: Some(path),
            };
        }
        if self.display.availability == ToolDisplayAvailability::Persisted {
            return RestoredToolDisplay {
                text: self.display.text.clone(),
                source: RestoredToolDisplaySource::PersistedDisplay,
                artifact_path: None,
            };
        }
        RestoredToolDisplay {
            text: self.model_text.clone(),
            source: RestoredToolDisplaySource::ModelProjection,
            artifact_path: None,
        }
    }

    fn runtime_model_text(&self, artifact_root: &ArtifactFilesystem) -> String {
        let Some(artifact) = self.raw_artifact.as_ref() else {
            return self.model_text.clone();
        };
        let persisted_hint = artifact_hint(artifact);
        let Some(runtime_hint) = runtime_artifact_hint(artifact_root, artifact) else {
            return self.model_text.clone();
        };
        let runtime_hint_chars = runtime_hint.chars().count();
        if runtime_hint_chars.saturating_add(2) >= MAX_MODEL_TEXT_CHARS {
            return self.model_text.clone();
        }
        // This runs over every kept result in every request, so the usual case,
        // the hint at the end, neither searches nor copies the text.
        let Some(hint_start) = self.model_text.rfind(&persisted_hint) else {
            return self.model_text.clone();
        };
        let (before, after) = (
            &self.model_text[..hint_start],
            &self.model_text[hint_start + persisted_hint.len()..],
        );
        let body = if after.is_empty() {
            std::borrow::Cow::Borrowed(before)
        } else {
            std::borrow::Cow::Owned(format!("{before}{after}"))
        };
        let body_budget = MAX_MODEL_TEXT_CHARS - runtime_hint_chars - 2;
        let body = generic_excerpt(body.trim_end(), body_budget);
        format!("{body}\n\n{runtime_hint}")
    }
}

pub(in crate::runner) async fn project_tool_output_with_runtime(
    runtime: &ToolExecutionRuntime,
    tool_name: &str,
    tool_input: &serde_json::Value,
    result: &ToolResult,
    duration: Duration,
) -> ToolOutputProjection {
    let raw = result.content.as_str();
    let retention = retention_facts(tool_name, tool_input, result, duration);
    if matches!(result.output_profile, ToolOutputProfile::FileRead(_)) {
        if raw.chars().count() <= MAX_MODEL_TEXT_CHARS {
            return unchanged_projection(raw, retention);
        }
        return match write_raw_output_artifact_with_runtime(runtime, raw, true).await {
            Some(artifact) => exact_recoverable_projection(raw, artifact, retention),
            None => unchanged_projection(raw, retention),
        };
    }
    if let Some(full) = result.full_output.as_deref()
        && let Some(artifact) = write_raw_output_artifact_with_runtime(runtime, full, false).await
    {
        return shortened_by_tool_projection(raw, full, artifact, retention);
    }
    if raw.chars().count() <= MAX_MODEL_TEXT_CHARS {
        return unchanged_projection(raw, retention);
    }

    let Some(written_artifact) = write_raw_output_artifact_with_runtime(runtime, raw, true).await
    else {
        return unavailable_artifact_projection(raw.to_string(), Vec::new(), retention);
    };
    let hint = artifact_hint(&written_artifact);
    let target = MAX_MODEL_TEXT_CHARS.saturating_sub(hint.chars().count().saturating_add(2));
    let excerpt = generic_excerpt(raw, target);
    let reduction = OutputReduction::new(
        OutputReductionKind::GenericExcerpt,
        "hard-excerpt",
        "hard per-result safety bound",
        raw.len(),
        excerpt.len(),
        true,
    );
    let model_text = format!("{}\n\n{hint}", excerpt.trim_end());
    debug_assert!(model_text.chars().count() <= MAX_MODEL_TEXT_CHARS);

    ToolOutputProjection {
        display: ToolDisplayProjection {
            text: raw.to_string(),
            availability: ToolDisplayAvailability::RawArtifactPreferred,
        },
        model_text,
        raw_artifact: Some(written_artifact),
        reductions: vec![reduction],
        retention,
    }
}
fn shortened_by_tool_projection(
    raw: &str,
    full: &str,
    artifact: RawOutputArtifact,
    retention: ToolRetentionFacts,
) -> ToolOutputProjection {
    let hint = artifact_hint(&artifact);
    let target = MAX_MODEL_TEXT_CHARS.saturating_sub(hint.chars().count().saturating_add(2));
    let shown = generic_excerpt(raw, target);
    let reduction = OutputReduction::new(
        OutputReductionKind::GenericExcerpt,
        "tool-excerpt",
        "the tool shows the start and end of its output",
        full.len(),
        shown.len(),
        true,
    );
    ToolOutputProjection {
        display: ToolDisplayProjection {
            // The file holds the rest; a copy of every long output would stay in
            // memory for the whole session.
            text: raw.to_string(),
            availability: ToolDisplayAvailability::RawArtifactPreferred,
        },
        model_text: format!("{}\n\n{hint}", shown.trim_end()),
        raw_artifact: Some(artifact),
        reductions: vec![reduction],
        retention,
    }
}

fn exact_recoverable_projection(
    raw: &str,
    artifact: RawOutputArtifact,
    retention: ToolRetentionFacts,
) -> ToolOutputProjection {
    ToolOutputProjection {
        display: ToolDisplayProjection {
            text: raw.to_string(),
            availability: ToolDisplayAvailability::RawArtifactPreferred,
        },
        model_text: raw.to_string(),
        raw_artifact: Some(artifact),
        reductions: Vec::new(),
        retention,
    }
}

fn unavailable_artifact_projection(
    model_text: String,
    mut reductions: Vec<OutputReduction>,
    retention: ToolRetentionFacts,
) -> ToolOutputProjection {
    const NOTICE: &str = "[Exact raw recovery is unavailable: this result exceeded the hard model-result budget and no raw-output artifact could be stored; the following text is a lossy bounded projection]";

    let body_budget = MAX_MODEL_TEXT_CHARS.saturating_sub(NOTICE.chars().count().saturating_add(2));
    let bounded = if model_text.chars().count() > body_budget {
        let excerpt = generic_excerpt(&model_text, body_budget);
        reductions.push(OutputReduction::new(
            OutputReductionKind::GenericExcerpt,
            "hard-excerpt",
            "hard per-result budget without raw artifact",
            model_text.len(),
            excerpt.len(),
            true,
        ));
        excerpt
    } else {
        model_text
    };
    let model_text = format!("{NOTICE}\n\n{}", bounded.trim_end());
    debug_assert!(model_text.chars().count() <= MAX_MODEL_TEXT_CHARS);

    ToolOutputProjection {
        display: ToolDisplayProjection {
            text: model_text.clone(),
            availability: ToolDisplayAvailability::CanonicalMessage,
        },
        model_text,
        raw_artifact: None,
        reductions,
        retention,
    }
}

fn unchanged_projection(raw: &str, retention: ToolRetentionFacts) -> ToolOutputProjection {
    ToolOutputProjection {
        display: ToolDisplayProjection {
            text: raw.to_string(),
            availability: ToolDisplayAvailability::Persisted,
        },
        model_text: raw.to_string(),
        raw_artifact: None,
        reductions: Vec::new(),
        retention,
    }
}

pub(in crate::runner) fn project_largest_file_read_for_pressure(
    messages: &mut [mimir_types::Message],
    artifact_root: Option<&ArtifactFilesystem>,
    required_savings_chars: usize,
) -> Result<Option<crate::events::ToolResultCompaction>, String> {
    let Some(filesystem) = artifact_root else {
        return Err("raw-output artifact storage is unavailable".to_string());
    };

    let mut best = None::<(usize, usize, ToolOutputProjection, String, String)>;
    let mut unavailable = false;
    for (index, message) in messages.iter().enumerate() {
        let mimir_types::Message::ToolResult(result) = message else {
            continue;
        };
        if !matches!(
            ToolOutputProfile::from_details(&result.details),
            Some(ToolOutputProfile::FileRead(_))
        ) {
            continue;
        }
        let current = result.display_content_text();
        let Some(projection) = ToolOutputProjection::from_details(&result.details, current.clone())
        else {
            unavailable = true;
            continue;
        };
        if projection.model_text != current || current.chars().count() <= MAX_MODEL_TEXT_CHARS {
            continue;
        }
        let Some(artifact) = projection.raw_artifact.as_ref() else {
            unavailable = true;
            continue;
        };
        if verified_artifact(&filesystem.root, artifact).is_none() {
            unavailable = true;
            continue;
        }
        let candidate = (
            current.chars().count(),
            index,
            projection,
            result.tool_call_id.clone(),
            result.tool_name.clone(),
        );
        if best.as_ref().is_none_or(|best| candidate.0 > best.0) {
            best = Some(candidate);
        }
    }

    let Some((original_chars, index, projection, tool_call_id, tool_name)) = best else {
        return if unavailable {
            Err("an oversized file read has no verified raw-output artifact".to_string())
        } else {
            Ok(None)
        };
    };
    let artifact = projection
        .raw_artifact
        .as_ref()
        .expect("candidate was verified");
    let hint = runtime_artifact_hint(filesystem, artifact)
        .ok_or_else(|| "an oversized file-read artifact could not be verified".to_string())?;
    let minimum = hint
        .chars()
        .count()
        .saturating_add(MIN_PRESSURE_READ_BODY_CHARS + 2);
    let target = original_chars
        .saturating_sub(required_savings_chars.max(1))
        .max(minimum)
        .min(original_chars.saturating_sub(1));
    if target <= hint.chars().count().saturating_add(2) {
        return Ok(None);
    }
    let body_budget = target - hint.chars().count() - 2;
    let excerpt = file_read_excerpt(&projection.model_text, body_budget);
    let replacement = format!("{}\n\n{hint}", excerpt.trim_end());
    let reduction = OutputReduction::new(
        OutputReductionKind::GenericExcerpt,
        "request-pressure-excerpt",
        "assembled request still exceeded context after checkpoint recovery",
        projection.model_text.len(),
        replacement.len(),
        true,
    );
    let mimir_types::Message::ToolResult(result) = &mut messages[index] else {
        unreachable!("candidate remains a tool result");
    };
    replace_tool_result_text(&mut result.content, &projection.model_text, &replacement);
    Ok(Some(crate::events::ToolResultCompaction::from_reduction(
        &tool_call_id,
        &tool_name,
        "file_read",
        &reduction,
        Some(artifact),
    )))
}

pub(super) const CLEARED_OUTPUT_NOTE: &str = "[Older output cleared to fit the context window. Rerun the command or read the file again if you still need it, with narrower output.]";

fn file_heading(line: &str) -> Option<&str> {
    line.strip_prefix("--- ")
        .and_then(|line| line.strip_suffix(" ---"))
}

fn read_on_note(shown: &str, cut: &str) -> Option<String> {
    let mut path = None;
    let mut last = None;
    for line in shown.lines() {
        if let Some(named) = file_heading(line) {
            path = Some(named);
        } else if let Some((number, _)) = mimir_tools::source_rows::split_numbered_row(line) {
            last = path.map(|path| (path, number));
        }
    }
    let (path, number) = last?;
    let mut note = format!(
        "[This page ends here, the window has no room for more rows. Next read: read_file({})]",
        serde_json::json!({"paths": [path], "start_line": number + 1})
    );
    let hidden = cut.lines().filter_map(file_heading).collect::<Vec<_>>();
    if !hidden.is_empty() {
        note.push_str(&format!("\n[Not shown: {}]", hidden.join(", ")));
    }
    // The read itself can have left out files as well.
    if let Some(notice) = cut
        .lines()
        .find(|line| line.starts_with(mimir_tools::file_read::BUDGET_REACHED))
    {
        note.push('\n');
        note.push_str(notice);
    }
    Some(note)
}

fn split_saved_output_hint(text: &str) -> Option<(&str, &str)> {
    let at = text.rfind(SAVED_OUTPUT_HINT)?;
    let (output, hint) = text.split_at(at);
    (!hint.contains('\n') && (output.is_empty() || output.ends_with("\n\n")))
        .then(|| (output.trim_end(), hint))
}

/// Keeps the last lines as well, as an error is often at the end.
fn both_ends(output: &str, savings: usize) -> Option<String> {
    const GAP: &str = "[... lines not shown ...]";
    const SMALLEST: usize = 400;
    let keep = output
        .len()
        .saturating_sub(savings)
        .saturating_sub(GAP.len() + 2);
    if keep < SMALLEST {
        return None;
    }
    let head = &output[..output.floor_char_boundary(keep / 2)];
    // A line break is only worth it if most of the part stays.
    let head = head
        .rfind('\n')
        .filter(|end| *end >= head.len() / 2)
        .map_or(head, |end| &head[..end]);
    let tail = &output[output.ceil_char_boundary(output.len() - keep / 2)..];
    let tail = tail
        .find('\n')
        .filter(|end| *end <= tail.len() / 2)
        .map_or(tail, |end| &tail[end + 1..]);
    Some(format!("{head}\n{GAP}\n{tail}"))
}

/// Last resort after checkpointing; changes only this request, history keeps the full output.
pub(in crate::runner) fn clear_oldest_tool_output_for_pressure(
    messages: &mut [mimir_types::Message],
    required_tokens: u64,
    context_window: impl Into<crate::context_analyzer::ContextWindow>,
) -> Option<crate::events::ToolResultCompaction> {
    let context_window = context_window.into();
    let required_tokens = usize::try_from(required_tokens).unwrap_or(usize::MAX);
    for message in messages {
        let mimir_types::Message::ToolResult(result) = message else {
            continue;
        };
        let mimir_types::ToolResultContent::Text(text) = &mut result.content else {
            continue;
        };
        // Dense text gives up fewer characters for the same tokens.
        let tokens = usize::try_from(crate::context_analyzer::estimate_tokens(
            text,
            context_window,
        ));
        let required_savings_bytes = required_tokens
            .saturating_mul(text.len())
            .div_ceil(tokens.unwrap_or(usize::MAX).max(1));
        let shortened = |text: &mut String, shorter: String| {
            let reduction = OutputReduction::new(
                OutputReductionKind::GenericExcerpt,
                "request-pressure-clear",
                "assembled request still exceeded context after checkpoint recovery",
                text.len(),
                shorter.len(),
                true,
            );
            *text = shorter;
            crate::events::ToolResultCompaction::from_reduction(
                &result.tool_call_id,
                &result.tool_name,
                "tool_output",
                &reduction,
                None,
            )
        };
        if let Some((output, hint)) = split_saved_output_hint(text) {
            if output.is_empty() {
                continue;
            }
            let shorter = both_ends(output, required_savings_bytes)
                .map_or_else(|| hint.to_string(), |ends| format!("{ends}\n\n{hint}"));
            return Some(shortened(text, shorter));
        }
        if text.ends_with(CLEARED_OUTPUT_NOTE) || text.len() <= CLEARED_OUTPUT_NOTE.len() * 2 {
            continue;
        }
        let head = |note: usize| {
            let keep = text
                .len()
                .saturating_sub(required_savings_bytes.saturating_add(note + 1));
            text.get(..text.floor_char_boundary(keep))
                .and_then(|head| head.rfind('\n').map(|end| &head[..end]))
                .unwrap_or_default()
        };
        let is_read = matches!(
            ToolOutputProfile::from_details(&result.details),
            Some(ToolOutputProfile::FileRead(_))
        );
        let next_page = |head: &str| {
            is_read
                .then(|| read_on_note(head, &text[head.len()..]))
                .flatten()
        };
        // The note takes room of its own, so it is written twice.
        let first = next_page(head(CLEARED_OUTPUT_NOTE.len()));
        let head = head(first.map_or(CLEARED_OUTPUT_NOTE.len(), |note| note.len()));
        let next_page = next_page(head);
        let note = next_page.as_deref().unwrap_or(CLEARED_OUTPUT_NOTE);
        let replacement = if head.is_empty() {
            note.to_string()
        } else {
            format!("{head}\n{note}")
        };
        return Some(shortened(text, replacement));
    }
    None
}

const REPLY_START_NOTE: &str = "[...] ";
/// The end of a reply that always stays, so the model can go on from it.
const REPLY_TAIL_BYTES: usize = 1_024;

/// Used when no tool output is left to shorten; changes only this request, history keeps the full reply.
pub(in crate::runner) fn shorten_oldest_reply_for_pressure(
    messages: &mut [mimir_types::Message],
    required_tokens: u64,
    context_window: impl Into<crate::context_analyzer::ContextWindow>,
) -> bool {
    let context_window = context_window.into();
    use mimir_types::{ContentBlock, Message, MessageContent};

    let required_tokens = usize::try_from(required_tokens).unwrap_or(usize::MAX);
    let shorten = |text: &mut String| {
        if text.len() <= REPLY_TAIL_BYTES + REPLY_START_NOTE.len() * 2 {
            return false;
        }
        let tokens = usize::try_from(crate::context_analyzer::estimate_tokens(
            text,
            context_window,
        ));
        let cut = required_tokens
            .saturating_mul(text.len())
            .div_ceil(tokens.unwrap_or(usize::MAX).max(1))
            .saturating_add(REPLY_START_NOTE.len() * 2)
            .min(text.len() - REPLY_TAIL_BYTES);
        *text = format!(
            "{REPLY_START_NOTE}{}",
            &text[text.ceil_char_boundary(cut)..]
        );
        true
    };
    messages.iter_mut().any(|message| {
        let Message::Assistant(reply) = message else {
            return false;
        };
        match &mut reply.content {
            MessageContent::Text(text) => shorten(text),
            MessageContent::Blocks(blocks) => blocks.iter_mut().any(|block| match block {
                ContentBlock::Text { text, .. } => shorten(text),
                // A signed thought must go back unchanged.
                ContentBlock::Thinking {
                    thinking,
                    signature,
                    ..
                } if signature.is_empty() => shorten(thinking),
                _ => false,
            }),
        }
    })
}

pub(in crate::runner) fn hydrate_artifact_recovery_paths_from_filesystem(
    messages: &mut [mimir_types::Message],
    artifact_root: Option<&ArtifactFilesystem>,
) {
    let Some(filesystem) = artifact_root else {
        return;
    };
    for message in messages {
        match message {
            mimir_types::Message::ToolResult(result) => {
                let model_text = result.display_content_text();
                let Some(projection) =
                    ToolOutputProjection::from_details(&result.details, model_text)
                else {
                    continue;
                };
                let runtime_text = projection.runtime_model_text(filesystem);
                if runtime_text != projection.model_text {
                    replace_tool_result_text(
                        &mut result.content,
                        &projection.model_text,
                        &runtime_text,
                    );
                }
            }
            mimir_types::Message::User(user) => {
                let hints = checkpoint_artifacts_from_details(&user.details)
                    .iter()
                    .filter_map(|artifact| runtime_artifact_hint(filesystem, artifact))
                    .collect::<Vec<_>>();
                if hints.is_empty() {
                    continue;
                }
                let recovery = format!("\n\n## VERIFIED ARTIFACT RECOVERY\n{}", hints.join("\n"));
                match &mut user.content {
                    mimir_types::MessageContent::Text(text) => text.push_str(&recovery),
                    mimir_types::MessageContent::Blocks(blocks) => {
                        blocks.push(mimir_types::ContentBlock::ModelContext { text: recovery });
                    }
                }
            }
            mimir_types::Message::Assistant(_) | mimir_types::Message::System(_) => {}
        }
    }
}
fn replace_tool_result_text(
    content: &mut mimir_types::ToolResultContent,
    persisted_text: &str,
    runtime_text: &str,
) {
    match content {
        mimir_types::ToolResultContent::Text(text) if text == persisted_text => {
            runtime_text.clone_into(text);
        }
        mimir_types::ToolResultContent::Text(text) => {
            *text = text.replace(persisted_text, runtime_text);
        }
        mimir_types::ToolResultContent::Blocks(blocks) => {
            for block in blocks {
                if let mimir_types::ContentBlock::Text { text, .. } = block {
                    *text = text.replace(persisted_text, runtime_text);
                }
            }
        }
    }
}

fn generic_excerpt(content: &str, target: usize) -> String {
    let total_chars = content.chars().count();
    if total_chars <= target {
        return content.to_string();
    }
    if target == 0 {
        return String::new();
    }

    let maximum_marker = format!("\n\n[... {total_chars} chars omitted ...]\n\n");
    let marker_budget = maximum_marker.chars().count();
    if marker_budget >= target {
        return content.chars().take(target).collect();
    }

    let content_budget = target - marker_budget;
    let head_chars = content_budget.saturating_mul(7) / 10;
    let tail_chars = content_budget.saturating_sub(head_chars);
    let mut head_end = byte_index_after_chars(content, head_chars);
    let mut tail_start = byte_index_after_chars(content, total_chars.saturating_sub(tail_chars));
    // Cut at a nearby line break so a row such as `12:line` is kept whole or not at all.
    if let Some(newline) = content[..head_end].rfind('\n')
        && newline >= head_end / 2
    {
        head_end = newline;
    }
    if let Some(newline) = content[tail_start..].find('\n')
        && newline < (content.len() - tail_start) / 2
    {
        tail_start += newline + 1;
    }
    let omitted = content[head_end..tail_start].chars().count();
    let excerpt = format!(
        "{}\n\n[... {omitted} chars omitted ...]\n\n{}",
        &content[..head_end],
        &content[tail_start..]
    );
    debug_assert!(excerpt.chars().count() <= target);
    excerpt
}

fn file_read_excerpt(content: &str, target: usize) -> String {
    const NOTICE: &str =
        "[Remaining rows omitted; call read_file with the needed line range to see them.]";
    if content.chars().count() <= target {
        return content.to_string();
    }
    if target <= NOTICE.len() {
        return NOTICE.chars().take(target).collect();
    }
    let mut remaining = target - NOTICE.len() - 1;
    let mut output = String::new();
    for line in content.lines() {
        let cost = line.chars().count() + 1;
        if cost > remaining {
            break;
        }
        output.push_str(line);
        output.push('\n');
        remaining -= cost;
    }
    // Keep only a prefix: a detached tail would show rows under the head's last file header.
    output.push_str(NOTICE);
    output
}

fn byte_index_after_chars(content: &str, chars: usize) -> usize {
    if content.is_ascii() {
        return chars.min(content.len());
    }
    content
        .char_indices()
        .nth(chars)
        .map_or(content.len(), |(index, _)| index)
}

#[cfg(test)]
mod tests {
    use super::{
        clear_oldest_tool_output_for_pressure, read_on_note, shorten_oldest_reply_for_pressure,
    };
    use mimir_types::{ContentBlock, Message, ProviderMetadata, ThinkingKind};

    #[test]
    fn the_oldest_long_reply_loses_its_start_and_a_signed_thought_stays() {
        let thought = |signature: &str| {
            Message::assistant_blocks(vec![ContentBlock::Thinking {
                thinking: "thought ".repeat(1_000),
                signature: signature.to_string(),
                kind: ThinkingKind::default(),
                duration_ms: 0,
                provider_metadata: ProviderMetadata::default(),
            }])
        };
        let mut messages = vec![
            Message::user("task ".repeat(1_000)),
            thought("signed"),
            thought(""),
            Message::assistant(format!("{}the end", "word ".repeat(1_000))),
        ];
        let before = messages.clone();
        assert!(shorten_oldest_reply_for_pressure(&mut messages, 100, 8_192));
        assert_ne!(messages[2], before[2]);
        assert_eq!(messages[3], before[3]);

        let mut steps = 0;
        while shorten_oldest_reply_for_pressure(&mut messages, 100_000, 8_192) {
            steps += 1;
            assert!(steps < 10, "every step must make progress");
        }
        assert_eq!(messages[..2], before[..2]);
        let last = messages[3].model_text();
        assert!(last.starts_with("[...] ") && last.ends_with("the end"));
        assert!(last.len() < 1_100, "{}", last.len());
    }

    #[test]
    fn a_saved_output_keeps_both_ends_and_its_file() {
        let log = (0..500)
            .map(|step| format!("step {step} ok\n"))
            .collect::<String>();
        let hint = "The whole output is in `/tmp/out.txt`. To find the lines you need, search.";
        let output = format!("{log}build finished with 1 failed step\n\n{hint}");
        let mut messages = vec![Message::tool_result("call", "shell", output, false)];
        let text = |messages: &[Message]| messages[0].model_text();

        assert!(clear_oldest_tool_output_for_pressure(&mut messages, 1_000, 8_192).is_some());
        let shown = text(&messages);
        assert!(shown.starts_with("step 0 ok\n"), "{shown}");
        assert!(shown.contains("\n[... lines not shown ...]\nstep "));
        assert!(shown.ends_with(&format!("build finished with 1 failed step\n\n{hint}")));

        assert!(clear_oldest_tool_output_for_pressure(&mut messages, 100_000, 8_192).is_some());
        assert_eq!(text(&messages), hint);
        assert!(clear_oldest_tool_output_for_pressure(&mut messages, 100_000, 8_192).is_none());
    }

    #[test]
    fn both_ends_of_a_long_line_stay() {
        let long = "x".repeat(20_000);
        let shown = super::both_ends(&format!("200 OK\n{long}\nDone"), 10_000).expect("room");
        assert!(shown.starts_with("200 OK\nx") && shown.ends_with("x\nDone"));
        assert!((9_900..=10_012).contains(&shown.len()), "{}", shown.len());
    }

    #[test]
    fn a_shortened_read_says_where_to_read_on() {
        let shown = "--- a.csv ---\n[Lines: 1-2 of 2]\n1\tx\n2\ty\n\n--- b.csv ---\n[Lines: 5-90 of 90]\n5\tp\n6\tq";
        assert_eq!(
            read_on_note(shown, "7\tr\n").as_deref(),
            Some(
                r#"[This page ends here, the window has no room for more rows. Next read: read_file({"paths":["b.csv"],"start_line":7})]"#
            )
        );
        assert_eq!(read_on_note("--- a.csv ---\n[Lines: 1-2 of 2]", ""), None);
        let cut = "7\tr\n\n--- c.csv ---\n[Lines: 1-1 of 1]\n1\ts\n\nOutput budget reached: 2 paths not attempted, starting at paths[3]. Read those paths separately.";
        let note = read_on_note(shown, cut).expect("a note");
        assert!(note.contains("\n[Not shown: c.csv]\nOutput budget reached: 2 paths"));
    }
}
