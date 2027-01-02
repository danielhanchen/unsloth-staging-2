// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod cache;
mod card;
mod cell;
mod compaction;
mod formatting;
mod goal_card;
mod keymaps;
mod plan_card;
mod subagent_notice;
mod tool;
mod turn;

#[cfg(test)]
mod tests;

use std::sync::Arc;

use crate::ui::hyperlink::{LineLinks, LinkedLine};
use ratatui::text::Line;

use crate::app::App;

pub(crate) use self::cache::{PreparedTranscriptViewport, TranscriptRenderCache};

/// Marker metadata stays out of text selection and model-provided content.
#[derive(Debug, Default, Clone)]
pub(super) struct RenderedSegment {
    pub(super) lines: Arc<[Line<'static>]>,
    pub(super) pending_headers: Vec<usize>,
    pub(super) annotations: Arc<[LineLinks]>,
}

impl From<Vec<Line<'static>>> for RenderedSegment {
    fn from(mut lines: Vec<Line<'static>>) -> Self {
        for line in &mut lines {
            line.spans.shrink_to_fit();
        }
        Self::from(Arc::from(lines.into_boxed_slice()))
    }
}

impl From<Arc<[Line<'static>]>> for RenderedSegment {
    fn from(lines: Arc<[Line<'static>]>) -> Self {
        Self {
            lines,
            pending_headers: Vec::new(),
            annotations: Arc::default(),
        }
    }
}

impl From<Vec<LinkedLine>> for RenderedSegment {
    fn from(linked: Vec<LinkedLine>) -> Self {
        let mut lines = Vec::with_capacity(linked.len());
        let mut annotations = Vec::new();
        for (row, mut linked) in linked.into_iter().enumerate() {
            linked.line.spans.shrink_to_fit();
            lines.push(linked.line);
            if !linked.annotations.is_empty() {
                annotations.push(LineLinks {
                    row,
                    annotations: linked.annotations,
                });
            }
        }
        Self {
            lines: lines.into(),
            annotations: annotations.into(),
            pending_headers: Vec::new(),
        }
    }
}

impl RenderedSegment {
    pub(super) fn with_pending_header(mut self, pending: bool) -> Self {
        if pending && !self.lines.is_empty() {
            self.pending_headers = vec![0];
        }
        self
    }
}

// A small forward overscan keeps wrapped lines stable when the user scrolls one row.
const VISIBLE_OVERSCAN_ROWS: usize = 2;
const STARTUP_SPLASH_MESSAGE_GAP_ROWS: usize = 2;

pub(super) fn hidden_running_title(app: &App) -> Option<&str> {
    let tool = app
        .state
        .transcript
        .progressing_parts()
        .iter()
        .rev()
        .find_map(|part| match part {
            crate::state::TurnPart::Tool(tool)
                if tool.status == crate::state::ToolStatus::Running =>
            {
                Some(tool)
            }
            _ => None,
        })?;
    let output_mode = if app.state.transcript_expansion() == crate::state::TranscriptExpansion::None
    {
        tool::ToolOutputMode::Preview
    } else {
        tool::ToolOutputMode::Full
    };
    tool::tool_is_hidden(tool, output_mode, app.state.transcript.details()).then(|| {
        tool.presentation
            .running_title
            .as_deref()
            .unwrap_or(&tool.presentation.title)
    })
}

pub(crate) fn transcript_total_height(
    app: &App,
    width: u16,
    cache: &mut TranscriptRenderCache,
) -> usize {
    cache.total_height(app, width)
}

pub(crate) fn prepare_transcript_viewport(
    app: &App,
    width: u16,
    cache: &mut TranscriptRenderCache,
    scroll_offset: usize,
    viewport_height: u16,
) -> PreparedTranscriptViewport {
    let mut viewport = cache.viewport(app, width, scroll_offset, viewport_height);
    let elapsed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    pulse_pending_headers(
        &mut viewport.visible_lines,
        &viewport.pending_headers,
        elapsed,
    );
    viewport
}

fn pulse_pending_headers(
    lines: &mut [Line<'static>],
    headers: &[usize],
    elapsed: std::time::Duration,
) {
    for &row in headers {
        if let Some(marker) = lines.get_mut(row).and_then(|line| {
            let index = usize::from(
                line.spans
                    .first()
                    .is_some_and(|span| span.content.starts_with("  ")),
            );
            line.spans.get_mut(index)
        }) {
            if marker.content.starts_with('⠋') {
                marker.content =
                    format!("{} ", crate::ui::subagents::spinner_frame(elapsed)).into();
                continue;
            }
            let bright = marker
                .style
                .fg
                .unwrap_or_else(crate::ui::theme::warning_color);
            marker.style.fg = Some(crate::ui::theme::pending_tool_marker_color(bright, elapsed));
        }
    }
}
