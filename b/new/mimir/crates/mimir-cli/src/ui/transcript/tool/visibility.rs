// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_agent::{OutputReduction, OutputReductionKind};
use mimir_agent::{
    RestoredToolDisplaySource, ToolDisplayAvailability, events::ToolResultCompaction,
};
use mimir_tools::ToolDisplayKind;

use crate::state::{ToolCall, ToolContextVisibility, ToolContextVisibilityState, ToolStatus};

use super::metadata::{file_read_range, file_read_view, format_count};

pub(super) fn model_visibility_notes(tool: &ToolCall, kind: ToolDisplayKind) -> Vec<String> {
    if kind == ToolDisplayKind::Agent {
        return tool
            .output_projection
            .as_ref()
            .filter(|projection| {
                projection
                    .reductions
                    .iter()
                    .any(|reduction| reduction.lossy)
            })
            .map(|_| vec!["Model-delivered result was shortened.".to_string()])
            .unwrap_or_default();
    }
    let mut notes = Vec::new();
    if kind == ToolDisplayKind::FileRead && tool.status != ToolStatus::Error {
        notes.extend(file_read_visibility_notes(tool));
    }
    if let Some(projection) = &tool.output_projection {
        notes.extend(projection.reductions.iter().map(reduction_note));
        if projection.raw_artifact.is_some() {
            notes.push("raw artifact saved".to_string());
        }
        if projection.display.availability == ToolDisplayAvailability::RawArtifactPreferred {
            match tool.restored_display_source {
                Some(RestoredToolDisplaySource::PersistedDisplay) => notes.push(
                    "raw artifact unavailable; showing persisted display projection".to_string(),
                ),
                Some(RestoredToolDisplaySource::ModelProjection) => notes.push(
                    "raw artifact and display unavailable; showing persisted model projection"
                        .to_string(),
                ),
                Some(RestoredToolDisplaySource::RawArtifact) | None => {}
            }
        }
    } else {
        notes.extend(tool.model_compactions.iter().map(compaction_note));
    }
    notes
}

fn file_read_visibility_notes(tool: &ToolCall) -> Vec<String> {
    if let Some(visibility) = &tool.context_visibility {
        return file_read_context_visibility_notes(tool, visibility);
    }
    let Some(view) = file_read_view(tool) else {
        return Vec::new();
    };
    let mut notes = Vec::new();
    for file in view.files {
        let Some(range) = file_read_range(file) else {
            continue;
        };
        let prefix = if view.is_multi_file() {
            format!("file view: {}", file.path)
        } else {
            "file view".to_string()
        };
        notes.push(format!("{prefix}: {range}"));
        let Some(end) = file.end_line else {
            continue;
        };
        if end < file.total_lines {
            let next_line = end.saturating_add(1);
            notes.push(format!(
                "more below: call read_file with paths=[\"{}\"], start_line={}",
                file.path, next_line
            ));
        }
    }
    notes
}

fn file_read_context_visibility_notes(
    tool: &ToolCall,
    visibility: &ToolContextVisibility,
) -> Vec<String> {
    if visibility.state == ToolContextVisibilityState::Hidden {
        return Vec::new();
    }
    let Some(view) = file_read_view(tool) else {
        return Vec::new();
    };
    let mut notes = Vec::new();
    let multi_file = view.is_multi_file();
    for span in &visibility.source_spans {
        let Some(range) =
            context_span_range(tool, span.path.as_str(), span.start_line, span.end_line)
        else {
            continue;
        };
        let base = "file view";
        let prefix = if multi_file {
            format!("{base}: {}", span.path)
        } else {
            base.to_string()
        };
        notes.push(format!("{prefix}: {range}"));
    }
    notes
}

fn context_span_range(
    tool: &ToolCall,
    path: &str,
    start_line: Option<u64>,
    end_line: Option<u64>,
) -> Option<String> {
    let total_lines = file_read_view(tool)?
        .files
        .iter()
        .find(|file| file.path == path)
        .map(|file| file.total_lines);
    match (start_line, end_line, total_lines) {
        (Some(start), Some(end), Some(total)) => Some(format!(
            "{} – {} of {}",
            format_count(start),
            format_count(end),
            format_count(total)
        )),
        (Some(line), None, Some(total)) | (None, Some(line), Some(total)) => {
            Some(format!("{} of {}", format_count(line), format_count(total)))
        }
        (Some(start), Some(end), None) => {
            Some(format!("{} – {}", format_count(start), format_count(end)))
        }
        (Some(line), None, None) | (None, Some(line), None) => Some(format_count(line)),
        (None, None, _) => None,
    }
}

fn reduction_note(reduction: &OutputReduction) -> String {
    let action = match reduction.kind {
        OutputReductionKind::GenericExcerpt => "excerpted for model",
    };
    format!(
        "{action}: {} -> {}",
        compact_bytes(reduction.original_bytes),
        compact_bytes(reduction.reduced_bytes)
    )
}

fn compaction_note(compaction: &ToolResultCompaction) -> String {
    let action = if compaction.kind.is_excerpt() {
        "excerpted for model"
    } else {
        "reduced for model"
    };
    let base = format!(
        "{action}: {} -> {}",
        compact_bytes(compaction.original_bytes),
        compact_bytes(compaction.compacted_bytes)
    );
    if compaction.artifact_path.is_some() {
        return format!("{base}; raw artifact saved");
    }
    base
}

fn compact_bytes(bytes: u64) -> String {
    if bytes >= 1_000_000 {
        return compact_decimal(bytes, 1_000_000, "MB");
    }
    if bytes >= 1_000 {
        return compact_decimal(bytes, 1_000, "KB");
    }
    format!("{bytes}B")
}

fn compact_decimal(value: u64, unit: u64, suffix: &str) -> String {
    let whole = value / unit;
    let tenth = (value % unit) / (unit / 10);
    if tenth == 0 {
        format!("{whole}{suffix}")
    } else {
        format!("{whole}.{tenth}{suffix}")
    }
}
