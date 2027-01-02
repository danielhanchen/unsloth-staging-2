// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use ratatui::style::Modifier;
use ratatui::text::{Line, Span};
use std::ops::Range;

use super::RenderedSegment;
use crate::state::{ShellTranscript, TextPart};
use crate::ui::hyperlink::LinkedLine;

use super::super::{
    markdown,
    text::{
        width::{truncate_to_width, usable_content_width},
        wrap::WrapOptions,
    },
    theme,
};
use super::formatting::{
    ASSISTANT_CONTINUATION_MARKER, ASSISTANT_MARKER, normalize_tool_output_line,
    tool_body_continuation_indent,
};

const USER_MARKER: &str = "> ";
const SHELL_OUTPUT_PREFIX: &str = "  │ ";
const SHELL_OUTPUT_RESERVED_COLS: u16 = 4;

#[derive(Clone, Copy)]
pub(super) enum ThinkingState {
    Streaming,
    Complete,
}

pub(super) enum TranscriptCell<'a> {
    Assistant {
        content: &'a str,
    },
    System {
        content: &'a str,
    },
    BranchSummary {
        content: &'a str,
    },
    PluginSnapshot {
        snapshot: &'a mimir_memory::PluginDisplaySnapshot,
    },
    Shell {
        transcript: &'a ShellTranscript,
    },
    Thinking {
        content: &'a str,
        state: ThinkingState,
        expanded: bool,
        elapsed_secs: u64,
        animation_tick: u64,
    },
}

#[derive(Debug, Default, Clone)]
pub(super) struct StreamingAssistantMessageCache {
    markdown: markdown::StreamingMarkdownCache,
    stable_lines: RenderedSegment,
}

impl TranscriptCell<'_> {
    pub(super) fn display_lines(&self, width: u16) -> Vec<LinkedLine> {
        match self {
            Self::Assistant { content } => assistant_message_lines(content, width),
            Self::System { content } => system_message_lines(content, width),
            Self::BranchSummary { content } => branch_summary_lines(content, width),
            Self::PluginSnapshot { snapshot } => plugin_snapshot_lines(snapshot, width),
            Self::Shell { transcript } => shell_transcript_lines(transcript, width),
            Self::Thinking {
                content,
                state,
                expanded,
                elapsed_secs,
                animation_tick,
            } => thinking_lines(
                content,
                width,
                *state,
                *expanded,
                *elapsed_secs,
                *animation_tick,
            ),
        }
    }

    pub(super) fn display_line_segments_streaming(
        &self,
        width: u16,
        cache: &mut StreamingAssistantMessageCache,
    ) -> Vec<RenderedSegment> {
        match self {
            Self::Assistant { content } => {
                assistant_message_line_segments_streaming(content, width, cache)
            }
            _ => vec![self.display_lines(width).into()],
        }
    }
}

fn plugin_snapshot_lines(
    snapshot: &mimir_memory::PluginDisplaySnapshot,
    width: u16,
) -> Vec<LinkedLine> {
    let columns = usize::from(width.max(1));
    let title = if snapshot.title.trim().is_empty() {
        snapshot.plugin_id.as_str()
    } else {
        snapshot.title.as_str()
    };
    let mut lines = vec![
        Line::from(vec![
            Span::styled("◆︎ ", theme::system_marker_style()),
            Span::styled(
                title.to_string(),
                theme::body_style().add_modifier(Modifier::BOLD),
            ),
            Span::styled(" · saved snapshot", theme::muted_style()),
        ])
        .into(),
    ];
    let options = WrapOptions::new(columns);
    if snapshot.lines.is_empty() {
        lines.extend(markdown::render_markdown(&snapshot.fallback, width.max(1)));
        return lines;
    }
    for row in &snapshot.lines {
        let mut linked = LinkedLine::default();
        for span in &row.spans {
            let style = match span.tone {
                mimir_memory::PluginSnapshotTone::Normal => theme::body_style(),
                mimir_memory::PluginSnapshotTone::Muted => theme::muted_style(),
                mimir_memory::PluginSnapshotTone::Accent => theme::tool_name_style(),
                mimir_memory::PluginSnapshotTone::Success => theme::running_style(),
                mimir_memory::PluginSnapshotTone::Warning => {
                    theme::body_style().fg(theme::warning_color())
                }
                mimir_memory::PluginSnapshotTone::Error => theme::error_style(),
            };
            let mut modifier = match span.emphasis {
                mimir_memory::PluginSnapshotEmphasis::Plain => Modifier::empty(),
                mimir_memory::PluginSnapshotEmphasis::Bold => Modifier::BOLD,
                mimir_memory::PluginSnapshotEmphasis::Dim => Modifier::DIM,
            };
            modifier.set(Modifier::ITALIC, span.italic);
            modifier.set(Modifier::UNDERLINED, span.underline);
            let start = linked.text().len();
            linked.line.spans.push(Span::styled(
                span.text.clone(),
                span.style.unwrap_or_else(|| style.add_modifier(modifier)),
            ));
            // Saved sessions are data: their links pass the same check as Markdown's.
            if let Some(destination) = span
                .link
                .as_deref()
                .and_then(crate::ui::hyperlink::normalized_href)
            {
                linked.annotations.push(crate::ui::hyperlink::Link {
                    range: start..start + span.text.len(),
                    destination,
                });
            }
        }
        lines.extend(linked.wrap(&options));
    }
    lines
}

pub(super) fn user_message_lines(content: &TextPart, width: u16) -> Vec<LinkedLine> {
    let Some(content_width) = usable_content_width(width, 2) else {
        return vec![Line::from(Span::styled(">", theme::user_marker_style())).into()];
    };
    let options = WrapOptions::new(content_width).preserve_break_spaces();
    let mut source_offset = 0;
    let lines = content
        .content()
        .split('\n')
        .flat_map(|text| {
            let line_start = source_offset;
            let line_end = line_start + text.len();
            source_offset = line_end.saturating_add(1);
            let ranges = content
                .selected_mention_ranges()
                .iter()
                .filter_map(|range| {
                    let start = range.start.max(line_start);
                    let end = range.end.min(line_end);
                    (start < end).then_some(start - line_start..end - line_start)
                })
                .collect::<Vec<_>>();
            let line = Line::from(Span::styled(text.to_string(), theme::body_style()));
            let line = style_reference_ranges(line, &ranges);
            LinkedLine::annotate_urls(style_image_placeholders(line)).wrap(&options)
        })
        .collect::<Vec<_>>();

    lines
        .into_iter()
        .enumerate()
        .map(|(index, line)| {
            let prefix = if index == 0 {
                Span::styled(USER_MARKER, theme::user_marker_style())
            } else {
                Span::raw("  ")
            };
            line.prefix(prefix)
        })
        .collect()
}

fn branch_summary_lines(content: &str, width: u16) -> Vec<LinkedLine> {
    let content_width = width.saturating_sub(2).max(1);
    let lines = markdown::render_markdown(content, content_width);
    if lines.is_empty() {
        return vec![branch_summary_line(LinkedLine::default(), width)];
    }

    lines
        .into_iter()
        .map(|line| branch_summary_line(line, width))
        .collect()
}

fn branch_summary_line(mut linked: LinkedLine, width: u16) -> LinkedLine {
    let line = &mut linked.line;
    let mut spans = Vec::with_capacity(line.spans.len().saturating_add(2));
    let used_width = 2usize.saturating_add(line.width());
    spans.push(Span::styled("  ", theme::prompt_style()));
    for span in line.spans.drain(..) {
        spans.push(Span::styled(
            span.content.into_owned(),
            span.style.bg(theme::prompt_bg()),
        ));
    }
    if used_width < usize::from(width) {
        spans.push(Span::styled(
            " ".repeat(usize::from(width) - used_width),
            theme::prompt_style(),
        ));
    }
    linked.line = Line::from(spans).style(theme::prompt_style());
    for link in &mut linked.annotations {
        link.range.start += 2;
        link.range.end += 2;
    }
    linked
}

fn style_image_placeholders(line: Line<'static>) -> Line<'static> {
    let text = line
        .spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect::<String>();
    style_reference_ranges(line, &image_placeholder_ranges(&text))
}

fn style_reference_ranges(mut line: Line<'static>, ranges: &[Range<usize>]) -> Line<'static> {
    if ranges.is_empty() {
        return line;
    }

    let mut spans = Vec::new();
    let mut span_start = 0;
    for span in line.spans {
        let text = span.content.into_owned();
        let mut cursor = 0;
        let span_end = span_start + text.len();
        for range in ranges {
            let start = range.start.max(span_start);
            let end = range.end.min(span_end);
            if start >= end {
                continue;
            }
            let start = start - span_start;
            let end = end - span_start;
            if cursor < start {
                spans.push(Span::styled(text[cursor..start].to_string(), span.style));
            }
            spans.push(Span::styled(
                text[start..end].to_string(),
                theme::reference_mention_style(),
            ));
            cursor = end;
        }
        if cursor < text.len() {
            spans.push(Span::styled(text[cursor..].to_string(), span.style));
        }
        span_start = span_end;
    }
    line.spans = spans;
    line
}

fn image_placeholder_ranges(text: &str) -> Vec<Range<usize>> {
    const PREFIX: &str = "[Image #";

    text.match_indices(PREFIX)
        .filter_map(|(start, _)| {
            let number_start = start + PREFIX.len();
            let number_end = number_start + text[number_start..].find(']')?;
            let number = &text[number_start..number_end];
            (!number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit()))
                .then_some(start..number_end + 1)
        })
        .collect()
}

fn assistant_message_lines(content: &str, width: u16) -> Vec<LinkedLine> {
    if content.is_empty() {
        return Vec::new();
    }

    markdown::render_markdown(content, width.max(1))
}

fn assistant_message_line_segments_streaming(
    content: &str,
    width: u16,
    cache: &mut StreamingAssistantMessageCache,
) -> Vec<RenderedSegment> {
    if content.is_empty() {
        return Vec::new();
    }

    let rendered = cache.markdown.render_segments(content, width.max(1));
    if rendered.stable_changed {
        cache.stable_lines = rendered
            .stable_lines
            .iter()
            .cloned()
            .collect::<Vec<_>>()
            .into();
    }

    let mut segments = Vec::new();
    if !cache.stable_lines.lines.is_empty() {
        segments.push(cache.stable_lines.clone());
    }
    if !rendered.unstable_lines.is_empty() {
        segments.push(rendered.unstable_lines.into());
    }
    segments
}

fn system_message_lines(content: &str, width: u16) -> Vec<LinkedLine> {
    let Some(content_width) = usable_content_width(width, 2) else {
        return Vec::new();
    };
    markdown::render_markdown(content, usize_to_u16_saturating(content_width))
        .into_iter()
        .enumerate()
        .map(|(index, line)| {
            let prefix = if index == 0 {
                Span::styled(ASSISTANT_MARKER, theme::system_marker_style())
            } else {
                Span::styled(ASSISTANT_CONTINUATION_MARKER, theme::block_border_style())
            };
            line.prefix(prefix)
        })
        .collect()
}

fn shell_transcript_lines(transcript: &ShellTranscript, width: u16) -> Vec<LinkedLine> {
    let status = if transcript.is_error { "error" } else { "done" };
    let mut header = vec![
        Span::styled(USER_MARKER, theme::user_marker_style()),
        Span::styled("Shell ! ", theme::tool_name_style()),
        Span::styled(transcript.command.clone(), theme::inline_code_style()),
        Span::styled(format!(" · {status}"), theme::muted_style()),
    ];
    if let Some(duration_ms) = transcript.duration_ms {
        header.push(Span::styled(
            format!(
                " · {}",
                crate::duration::format_tool_duration(std::time::Duration::from_millis(
                    duration_ms
                ))
            ),
            theme::muted_style(),
        ));
    }

    let mut lines = vec![LinkedLine::annotate_urls(
        Line::from(header).style(theme::body_style()),
    )];
    let output = transcript.output();
    let output = output.trim_end();
    if !output.is_empty() {
        lines.extend(block_body_lines(output, width, |_| {
            if transcript.is_error {
                theme::error_style()
            } else {
                theme::body_style()
            }
        }));
    }
    lines
}

fn usize_to_u16_saturating(value: usize) -> u16 {
    u16::try_from(value).unwrap_or(u16::MAX)
}

fn thinking_lines(
    content: &str,
    width: u16,
    state: ThinkingState,
    expanded: bool,
    elapsed_secs: u64,
    animation_tick: u64,
) -> Vec<LinkedLine> {
    let header = match state {
        ThinkingState::Streaming => streaming_thinking_header(elapsed_secs, animation_tick),
        ThinkingState::Complete if elapsed_secs == 0 => Line::from(Span::styled(
            "∴︎ Thought briefly",
            theme::thinking_label_style(),
        )),
        ThinkingState::Complete => Line::from(Span::styled(
            format!(
                "∴︎ Thought for {}",
                crate::duration::format_duration(std::time::Duration::from_secs(elapsed_secs))
            ),
            theme::thinking_label_style(),
        )),
    };
    let mut lines = thinking_header_lines(&header, width)
        .into_iter()
        .map(LinkedLine::from)
        .collect::<Vec<_>>();
    if expanded && !content.trim().is_empty() {
        lines.extend(thinking_body_lines(content, width));
    }
    lines
}

pub(super) fn active_thinking_header_lines(
    width: u16,
    elapsed_secs: u64,
    animation_tick: u64,
) -> Vec<Line<'static>> {
    thinking_header_lines(
        &streaming_thinking_header(elapsed_secs, animation_tick),
        width,
    )
}

fn streaming_thinking_header(elapsed_secs: u64, animation_tick: u64) -> Line<'static> {
    const SHIMMER_TEXT: &str = "Thinking";
    const TRACK_WIDTH: usize = SHIMMER_TEXT.len() + 1;
    let shimmer_style = |index| {
        theme::thinking_shimmer_style(thinking_shimmer_intensity(
            animation_tick,
            index,
            TRACK_WIDTH,
        ))
    };
    let mut spans = vec![
        Span::styled("∴︎", shimmer_style(0)),
        Span::styled(" ", theme::thinking_label_style()),
    ];
    spans.extend(SHIMMER_TEXT.chars().enumerate().map(|(index, character)| {
        Span::styled(
            character.to_string(),
            shimmer_style(index.saturating_add(1)),
        )
    }));
    spans.push(Span::styled("...", theme::thinking_label_style()));
    spans.push(Span::styled(
        format!(
            " ({})",
            crate::duration::format_duration(std::time::Duration::from_secs(elapsed_secs))
        ),
        theme::thinking_label_style(),
    ));
    Line::from(spans)
}

fn thinking_shimmer_intensity(animation_tick: u64, index: usize, track_width: usize) -> u8 {
    const SCALE: i64 = 256;
    const RADIUS: i64 = SCALE * 3;
    const SWEEP_FRAMES: u64 = 96;
    const PAUSE_FRAMES: u64 = 20;

    if track_width == 0 {
        return 0;
    }
    let cycle_frame = animation_tick % (SWEEP_FRAMES + PAUSE_FRAMES);
    if cycle_frame >= SWEEP_FRAMES {
        return 0;
    }
    let Ok(track_width) = i64::try_from(track_width) else {
        return 0;
    };
    let travel = (track_width + 5).saturating_mul(SCALE);
    let denominator = i64::try_from(SWEEP_FRAMES.saturating_sub(1)).unwrap_or(1);
    let frame = i64::try_from(cycle_frame).unwrap_or(0);
    let center = (-3 * SCALE).saturating_add(frame.saturating_mul(travel) / denominator);
    let position = i64::try_from(index)
        .unwrap_or(i64::MAX)
        .saturating_mul(SCALE);
    let distance = position.saturating_sub(center).unsigned_abs();
    let Ok(distance) = i64::try_from(distance) else {
        return 0;
    };
    if distance >= RADIUS {
        return 0;
    }
    let intensity = (RADIUS.saturating_sub(distance)).saturating_mul(255) / RADIUS;
    u8::try_from(intensity).unwrap_or(u8::MAX)
}

fn thinking_header_lines(header: &Line<'_>, width: u16) -> Vec<Line<'static>> {
    // A status header keeps to one row.
    let mut remaining = usize::from(width);
    let spans = header
        .spans
        .iter()
        .map_while(|span| {
            if remaining == 0 {
                return None;
            }
            let clipped = Span::styled(truncate_to_width(&span.content, remaining), span.style);
            remaining = remaining.saturating_sub(clipped.width());
            Some(clipped)
        })
        .collect::<Vec<_>>();
    vec![Line::from(spans)]
}

fn thinking_body_lines(content: &str, width: u16) -> Vec<LinkedLine> {
    let Some(content_width) = usable_content_width(width, 0) else {
        return Vec::new();
    };

    markdown::render_markdown(content, usize_to_u16_saturating(content_width))
        .into_iter()
        .map(|mut line| {
            for span in &mut line.line.spans {
                span.style = span.style.patch(theme::thinking_body_style());
            }
            line
        })
        .collect()
}

fn block_body_lines<F>(content: &str, width: u16, style_for_line: F) -> Vec<LinkedLine>
where
    F: Fn(&str) -> ratatui::style::Style,
{
    let Some(content_width) = usable_content_width(width, SHELL_OUTPUT_RESERVED_COLS) else {
        return Vec::new();
    };

    let mut lines = Vec::new();
    for source_line in content.lines() {
        let normalized = normalize_tool_output_line(source_line);
        if normalized.is_empty() {
            lines.push(
                Line::from(Span::styled(
                    SHELL_OUTPUT_PREFIX,
                    theme::block_border_style(),
                ))
                .into(),
            );
            continue;
        }

        let wrapped = LinkedLine::annotate_urls(Line::from(Span::styled(
            normalized.clone(),
            style_for_line(&normalized),
        )))
        .wrap(
            &WrapOptions::new(content_width)
                .subsequent_indent(" ".repeat(tool_body_continuation_indent(&normalized))),
        );
        for wrapped_line in wrapped {
            lines.push(wrapped_line.prefix(Span::styled(
                SHELL_OUTPUT_PREFIX,
                theme::block_border_style(),
            )));
        }
    }
    lines
}
