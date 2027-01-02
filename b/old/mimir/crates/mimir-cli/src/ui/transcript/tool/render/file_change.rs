// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_tools::{
    FileChangeFile, FileChangeHunk, FileChangeLine, FileChangeLineKind, FileChangeProfile,
    FileChangeStatus,
};
use ratatui::{
    style::Style,
    text::{Line, Span},
};

use super::super::super::super::theme;
use super::super::super::formatting::DiffLineKind;
use super::super::metadata::format_count;
use super::diff::{DiffRenderLine, lang_for_path, render_diff_lines};
use super::layout::{TOOL_BODY_PREFIX, styled_body_lines, styled_tool_lead_line};

pub(super) fn file_change_profile_lines(
    profile: &mimir_tools::FileChangeProfile,
    width: u16,
) -> Vec<Line<'static>> {
    let multi_file = profile.files.len() > 1;
    let mut rendered = Vec::new();

    for file in &profile.files {
        if multi_file {
            rendered.extend(styled_body_lines(
                &file_change_summary_line(
                    file,
                    FileChangeStatusDisplay::Always,
                    theme::muted_style(),
                ),
                width,
                Some(0),
            ));
        }
        rendered.extend(file_change_file_output_lines(file, width));
    }

    rendered
}

pub(in crate::ui::transcript::tool) fn file_change_lead_lines(
    profile: &FileChangeProfile,
    width: u16,
) -> Option<Vec<Line<'static>>> {
    let lead = file_change_lead_line(profile)?;
    Some(styled_tool_lead_line(&lead, width, Some(0)))
}

fn file_change_lead_line(profile: &FileChangeProfile) -> Option<Line<'static>> {
    match profile.files.as_slice() {
        [] => None,
        [file] => Some(file_change_summary_line(
            file,
            FileChangeStatusDisplay::CreatedDeletedOnly,
            theme::body_style(),
        )),
        files => {
            let additions: Option<u64> = files.iter().map(|file| file.additions).sum();
            let deletions: Option<u64> = files.iter().map(|file| file.deletions).sum();
            let mut spans = vec![Span::styled(
                format!("{} files", files.len()),
                theme::body_style(),
            )];
            push_separator(&mut spans, theme::body_style());
            push_change_stats(&mut spans, additions, deletions);
            Some(Line::from(spans))
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum FileChangeStatusDisplay {
    Always,
    CreatedDeletedOnly,
}

fn file_change_summary_line(
    file: &FileChangeFile,
    status_display: FileChangeStatusDisplay,
    base_style: Style,
) -> Line<'static> {
    let mut spans = vec![Span::styled(file.path.clone(), theme::body_style())];
    if let Some(status) = file_change_status_label(file.status, status_display) {
        push_separator(&mut spans, base_style);
        spans.push(Span::styled(status, base_style));
    }
    push_separator(&mut spans, base_style);
    push_change_stats(&mut spans, file.additions, file.deletions);
    if let Some(replacements) = file.replacements {
        push_separator(&mut spans, base_style);
        spans.push(Span::styled(replacement_label(replacements), base_style));
    }
    Line::from(spans)
}

fn file_change_status_label(
    status: FileChangeStatus,
    display: FileChangeStatusDisplay,
) -> Option<&'static str> {
    match (status, display) {
        (FileChangeStatus::Created, _) => Some("created"),
        (FileChangeStatus::Updated, FileChangeStatusDisplay::Always) => Some("updated"),
        (FileChangeStatus::Updated, FileChangeStatusDisplay::CreatedDeletedOnly) => None,
        (FileChangeStatus::Deleted, _) => Some("deleted"),
    }
}

fn push_separator(spans: &mut Vec<Span<'static>>, style: Style) {
    spans.push(Span::styled(" · ", style));
}

fn push_change_stats(
    spans: &mut Vec<Span<'static>>,
    additions: Option<u64>,
    deletions: Option<u64>,
) {
    spans.push(Span::styled(
        additions.map_or_else(
            || "added count unavailable".to_string(),
            |n| format!("+{}", format_count(n)),
        ),
        Style::default().fg(theme::success_color()),
    ));
    spans.push(Span::styled(" ", theme::body_style()));
    spans.push(Span::styled(
        deletions.map_or_else(
            || "removed count unavailable".to_string(),
            |n| format!("-{}", format_count(n)),
        ),
        Style::default().fg(theme::error_color()),
    ));
}

fn replacement_label(replacements: u64) -> String {
    if replacements == 1 {
        "1 replacement".to_string()
    } else {
        format!("{} replacements", format_count(replacements))
    }
}

fn file_change_file_output_lines(file: &FileChangeFile, width: u16) -> Vec<Line<'static>> {
    let lang = lang_for_path(&file.path);
    let mut rendered = Vec::new();
    let flags = [
        (file.binary, "Binary change"),
        (file.partial, "Partial diff"),
        (file.truncated, "Truncated diff"),
        (file.unavailable, "Diff unavailable"),
    ];
    for (_, label) in flags.into_iter().filter(|(active, _)| *active) {
        rendered.extend(styled_body_lines(&Line::from(label), width, Some(0)));
    }
    if file.binary || file.unavailable {
        return rendered;
    }
    for (index, hunk) in file.hunks.iter().enumerate() {
        if index > 0 {
            rendered.push(diff_hunk_gap_line());
        }
        rendered.extend(file_change_hunk_output_lines(hunk, lang, width));
    }
    rendered
}

fn file_change_hunk_output_lines(
    hunk: &FileChangeHunk,
    lang: Option<&str>,
    width: u16,
) -> Vec<Line<'static>> {
    let lines = hunk
        .lines
        .iter()
        .map(diff_render_line_from_profile)
        .collect::<Vec<_>>();
    render_diff_lines(&lines, lang, width)
}

fn diff_render_line_from_profile(line: &FileChangeLine) -> DiffRenderLine {
    let (kind, prefix) = match line.kind {
        FileChangeLineKind::Context => (DiffLineKind::Context, " "),
        FileChangeLineKind::Added => (DiffLineKind::Insert, "+"),
        FileChangeLineKind::Removed => (DiffLineKind::Delete, "-"),
    };
    DiffRenderLine {
        text: format!("{prefix}{}", line.content.trim_end_matches('\n')),
        kind,
        old_line: line.old_line.and_then(u64_to_usize),
        new_line: line.new_line.and_then(u64_to_usize),
    }
}

fn u64_to_usize(value: u64) -> Option<usize> {
    usize::try_from(value).ok()
}

fn diff_hunk_gap_line() -> Line<'static> {
    Line::from(vec![
        Span::styled(TOOL_BODY_PREFIX, theme::block_border_style()),
        Span::styled("...", theme::muted_style()),
    ])
}
