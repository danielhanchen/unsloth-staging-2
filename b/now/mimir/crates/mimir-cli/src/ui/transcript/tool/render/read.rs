// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_tools::FileReadEntry;
use ratatui::text::{Line, Span};

use super::super::super::super::{highlight, theme};
use super::super::super::formatting::normalize_tool_output_line;
use super::super::metadata::{FileReadView, file_read_summary};
use super::diff::lang_for_path;
use super::layout::{plain_output_lines, styled_body_lines};

struct RenderedReadFile<'a> {
    file: &'a FileReadEntry,
    lines: Vec<String>,
}

pub(super) fn read_output_lines(
    content: &str,
    view: Option<FileReadView<'_>>,
    path: Option<&str>,
    width: u16,
) -> Vec<Line<'static>> {
    if is_read_recovery_text(content) {
        return plain_output_lines(content, width, theme::body_style())
            .into_iter()
            .map(|line| line.line)
            .collect();
    }

    let Some(view) = view else {
        return raw_read_output_lines(content, path, width);
    };
    let files = rendered_read_files(content, view);
    if files.is_empty() {
        return raw_read_output_lines(content, path, width);
    }

    let multi_file = files.len() > 1;
    let mut rendered = Vec::new();
    for file in files {
        rendered.extend(read_file_output_lines(&file, multi_file, width));
    }
    rendered
}

fn raw_read_output_lines(content: &str, path: Option<&str>, width: u16) -> Vec<Line<'static>> {
    let parsed = content
        .lines()
        .map(normalize_tool_output_line)
        .map(|line| (String::new(), line))
        .collect::<Vec<_>>();

    let lang = path.and_then(lang_for_path);
    highlighted_code_body_lines(&parsed, lang, width)
}

fn rendered_read_files<'a>(content: &str, view: FileReadView<'a>) -> Vec<RenderedReadFile<'a>> {
    if view.files.is_empty() {
        return Vec::new();
    }
    let raw_lines = content.lines().collect::<Vec<_>>();
    let header_positions = read_section_headers(&raw_lines, view.files);
    if header_positions.is_empty() {
        return fallback_rendered_read_files(&raw_lines, view.files);
    }

    view.files
        .iter()
        .filter_map(|file| {
            let start = header_positions.iter().find_map(|(index, position)| {
                (view.files[*index].path == file.path).then_some(*position)
            })?;
            let end = header_positions
                .iter()
                .filter_map(|(_, position)| (*position > start).then_some(*position))
                .min()
                .unwrap_or(raw_lines.len());
            Some(RenderedReadFile {
                file,
                lines: read_section_body(&raw_lines[start + 1..end]),
            })
        })
        .collect()
}

fn fallback_rendered_read_files<'a>(
    raw_lines: &[&str],
    files: &'a [FileReadEntry],
) -> Vec<RenderedReadFile<'a>> {
    files
        .iter()
        .enumerate()
        .map(|(index, file)| RenderedReadFile {
            file,
            lines: if index == 0 {
                read_section_body(raw_lines)
            } else {
                Vec::new()
            },
        })
        .collect()
}

fn read_section_headers(lines: &[&str], files: &[FileReadEntry]) -> Vec<(usize, usize)> {
    lines
        .iter()
        .enumerate()
        .filter_map(|(line_index, line)| {
            files
                .iter()
                .position(|file| is_read_section_header(line, &file.path))
                .map(|file_index| (file_index, line_index))
        })
        .collect()
}

fn is_read_section_header(line: &str, path: &str) -> bool {
    line.strip_prefix("--- ")
        .and_then(|line| line.strip_suffix(" ---"))
        .is_some_and(|header_path| header_path == path)
}

fn read_section_body(lines: &[&str]) -> Vec<String> {
    let mut body_start = 0usize;
    while lines
        .get(body_start)
        .is_some_and(|line| is_read_metadata_line(line))
    {
        body_start = body_start.saturating_add(1);
    }

    let mut body = lines[body_start..]
        .iter()
        .copied()
        .map(read_body_line)
        .collect::<Vec<_>>();
    while body.last().is_some_and(String::is_empty) {
        body.pop();
    }
    body
}

fn is_read_metadata_line(line: &str) -> bool {
    line.starts_with("[Lines:")
}

fn read_body_line(line: &str) -> String {
    let code = mimir_tools::source_rows::split_numbered_row(line).map_or(line, |(_, code)| code);
    normalize_tool_output_line(code)
}

fn read_file_output_lines(
    rendered_file: &RenderedReadFile<'_>,
    multi_file: bool,
    width: u16,
) -> Vec<Line<'static>> {
    let empty_file = rendered_file.lines.is_empty() && rendered_file.file.lines_returned > 0;
    let mut rendered = Vec::new();
    if multi_file {
        rendered.extend(styled_body_lines(
            &Line::from(Span::styled(
                read_file_heading(rendered_file.file, empty_file),
                theme::muted_style(),
            )),
            width,
            Some(0),
        ));
    }
    if empty_file {
        if !multi_file {
            rendered.extend(styled_body_lines(
                &Line::from(Span::styled("empty file", theme::muted_style())),
                width,
                Some(0),
            ));
        }
        return rendered;
    }
    if rendered_file.lines.is_empty() {
        return rendered;
    }

    let parsed = rendered_file
        .lines
        .iter()
        .map(|line| (String::new(), line.clone()))
        .collect::<Vec<_>>();
    let lang = lang_for_path(&rendered_file.file.path);
    rendered.extend(highlighted_code_body_lines(&parsed, lang, width));
    rendered
}

fn read_file_heading(file: &FileReadEntry, empty_file: bool) -> String {
    if empty_file {
        return format!("{} [empty file]", file.path);
    }
    file_read_summary(file)
}

fn is_read_recovery_text(content: &str) -> bool {
    let trimmed = content.trim_start();
    trimmed.starts_with("File content was compacted before model context:")
}

fn highlighted_code_body_lines(
    parsed: &[(String, String)],
    lang: Option<&str>,
    width: u16,
) -> Vec<Line<'static>> {
    let code = parsed
        .iter()
        .map(|(_, code)| code.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let highlighted =
        lang.and_then(|language| highlight::highlight_code_to_styled_spans(&code, language));

    let mut lines = Vec::new();
    for (index, (gutter, code)) in parsed.iter().enumerate() {
        let mut spans = Vec::new();
        if !gutter.is_empty() {
            spans.push(Span::styled(gutter.clone(), theme::muted_style()));
        }
        if let Some(highlighted_line) = highlighted.as_ref().and_then(|lines| lines.get(index)) {
            spans.extend(highlighted_line.clone());
        } else {
            spans.push(Span::styled(code.clone(), theme::body_style()));
        }
        lines.extend(styled_body_lines(
            &Line::from(spans),
            width,
            Some(gutter.chars().count()),
        ));
    }
    lines
}
