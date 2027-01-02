// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::ui::hyperlink::LinkedLine;
use mimir_tools::{FileChangeProfile, ToolDisplayKind};
use ratatui::{style::Style, text::Span};

use crate::{
    state::ToolCall,
    ui::{markdown, text::width::usable_content_width, theme},
};

use super::super::metadata::{FileReadView, file_change_profile, file_read_path, file_read_view};
use super::diff::{diff_language, diff_output_lines};
use super::file_change::file_change_profile_lines;
use super::layout::{
    TOOL_BODY_PREFIX, TOOL_BODY_RESERVED_COLS, mark_first_tool_body_line, plain_output_lines,
    tool_lead_style,
};
use super::read::read_output_lines;

pub(in crate::ui::transcript::tool) fn tool_output_lines(
    tool: &ToolCall,
    kind: ToolDisplayKind,
    content: &str,
    width: u16,
) -> Vec<LinkedLine> {
    let mut lines = tool_body_render(tool, kind, content).render(content, width);
    if let Some(first) = lines.first_mut() {
        let before = first
            .line
            .spans
            .first()
            .map_or(0, |span| span.content.len());
        mark_first_tool_body_line(std::slice::from_mut(&mut first.line));
        let after = first
            .line
            .spans
            .first()
            .map_or(0, |span| span.content.len());
        for link in &mut first.annotations {
            link.range.start = link.range.start - before + after;
            link.range.end = link.range.end - before + after;
        }
    }
    lines
}

enum ToolBodyRender<'a> {
    Read {
        path: Option<&'a str>,
        view: Option<FileReadView<'a>>,
    },
    FileChangeProfile(&'a FileChangeProfile),
    Diff {
        language: Option<String>,
    },
    Markdown,
    Plain {
        style: Style,
    },
}

impl ToolBodyRender<'_> {
    fn render(&self, content: &str, width: u16) -> Vec<LinkedLine> {
        match self {
            Self::Read { path, view } => read_output_lines(content, *view, *path, width)
                .into_iter()
                .map(LinkedLine::from)
                .collect(),
            Self::FileChangeProfile(profile) => file_change_profile_lines(profile, width)
                .into_iter()
                .map(LinkedLine::from)
                .collect(),
            Self::Diff { language } => diff_output_lines(content, language.as_deref(), width)
                .into_iter()
                .map(LinkedLine::from)
                .collect(),
            Self::Markdown => markdown_output_lines(content, width),
            Self::Plain { style } => plain_output_lines(content, width, *style),
        }
    }
}

fn markdown_output_lines(content: &str, width: u16) -> Vec<LinkedLine> {
    let Some(content_width) = usable_content_width(width, TOOL_BODY_RESERVED_COLS) else {
        return Vec::new();
    };
    let content_width = u16::try_from(content_width).unwrap_or(u16::MAX);
    markdown::render_markdown(content, content_width)
        .into_iter()
        .map(|line| line.prefix(Span::styled(TOOL_BODY_PREFIX, theme::block_border_style())))
        .collect()
}

fn tool_body_render<'a>(
    tool: &'a ToolCall,
    kind: ToolDisplayKind,
    content: &str,
) -> ToolBodyRender<'a> {
    if tool.status.is_error() && file_change_profile(tool).is_none() {
        return ToolBodyRender::Plain {
            style: theme::muted_style(),
        };
    }
    match kind {
        ToolDisplayKind::FileRead => ToolBodyRender::Read {
            path: file_read_path(tool),
            view: file_read_view(tool),
        },
        ToolDisplayKind::FileChange => file_change_profile(tool).map_or_else(
            || ToolBodyRender::Diff {
                language: diff_language(tool, content),
            },
            ToolBodyRender::FileChangeProfile,
        ),
        ToolDisplayKind::Answer => ToolBodyRender::Markdown,
        ToolDisplayKind::Status => ToolBodyRender::Plain {
            style: tool_lead_style(),
        },
        ToolDisplayKind::Generic | ToolDisplayKind::Agent | ToolDisplayKind::Mcp => {
            ToolBodyRender::Plain {
                style: theme::muted_style(),
            }
        }
        _ => ToolBodyRender::Plain {
            style: theme::body_style(),
        },
    }
}
