// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Adapted from the `OpenAI` TUI markdown renderer, licensed Apache-2.0.

use pulldown_cmark::{Alignment, BrokenLink, CodeBlockKind, Event, Options, Parser, Tag, TagEnd};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use std::{cell::Cell, sync::Arc};

use crate::ui::{
    highlight,
    hyperlink::{self, Link, LinkedLine},
    markdown::table,
    text::wrap,
    theme,
};

mod mermaid;

#[derive(Clone, Copy, Debug)]
struct MarkdownStyles {
    body: Style,
    h1: Style,
    h2: Style,
    h3: Style,
    code: Style,
    emphasis: Style,
    strong: Style,
    strikethrough: Style,
    link: Style,
    list_marker: Style,
    blockquote: Style,
    code_block_border: Style,
}

impl Default for MarkdownStyles {
    fn default() -> Self {
        Self {
            body: theme::body_style(),
            h1: theme::heading_style(1),
            h2: theme::heading_style(2),
            h3: theme::heading_style(3),
            code: theme::inline_code_style(),
            emphasis: Style::default().add_modifier(Modifier::ITALIC),
            strong: Style::default().add_modifier(Modifier::BOLD),
            strikethrough: Style::default().add_modifier(Modifier::CROSSED_OUT),
            link: theme::link_style(),
            list_marker: theme::list_marker_style(),
            blockquote: theme::blockquote_style(),
            code_block_border: theme::code_block_border_style(),
        }
    }
}

#[derive(Clone, Debug)]
struct MarkdownLine {
    line: LinkedLine,
    kind: MarkdownLineKind,
    list_item: Option<ListItemLine>,
}

impl MarkdownLine {
    fn new(
        line: impl Into<LinkedLine>,
        kind: MarkdownLineKind,
        list_item: Option<ListItemLine>,
    ) -> Self {
        Self {
            line: line.into(),
            kind,
            list_item,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MarkdownLineKind {
    Paragraph,
    ListItem,
    Quote,
    Heading,
    Table,
    Preformatted,
    Blank,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ListItemLine {
    id: usize,
    depth: usize,
    continuation_indent: usize,
}

#[derive(Clone, Copy, Debug)]
struct ListFrame {
    next_ordered: Option<u64>,
    current_item_id: Option<usize>,
    current_continuation_indent: usize,
}

#[derive(Clone, Debug)]
struct LinkFrame {
    label: String,
    url: String,
}

#[derive(Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "markdown parsing tracks independent inline states from pulldown-cmark events"
)]
struct RenderState {
    styles: MarkdownStyles,
    /// Web links show only their label; the destination stays clickable.
    hide_destinations: bool,
    lines: Vec<MarkdownLine>,
    spans: Vec<Span<'static>>,
    annotations: Vec<Link>,
    bare_ranges: Vec<std::ops::Range<usize>>,
    in_code_block: bool,
    code_lang: String,
    code_buffer: String,
    bold: bool,
    italic: bool,
    strike: bool,
    heading_level: u8,
    list_stack: Vec<ListFrame>,
    next_list_item_id: usize,
    link_stack: Vec<LinkFrame>,
    quote_depth: usize,
    table: Option<table::TableBuilder>,
}

impl RenderState {
    fn new(hide_destinations: bool) -> Self {
        Self {
            styles: MarkdownStyles::default(),
            hide_destinations,
            lines: Vec::new(),
            spans: Vec::new(),
            annotations: Vec::new(),
            bare_ranges: Vec::new(),
            in_code_block: false,
            code_lang: String::new(),
            code_buffer: String::new(),
            bold: false,
            italic: false,
            strike: false,
            heading_level: 0,
            list_stack: Vec::new(),
            next_list_item_id: 0,
            link_stack: Vec::new(),
            quote_depth: 0,
            table: None,
        }
    }

    fn take_line(&mut self) -> LinkedLine {
        let mut line = LinkedLine {
            line: Line::from(std::mem::take(&mut self.spans)),
            annotations: std::mem::take(&mut self.annotations),
        };
        if !self.bare_ranges.is_empty() {
            let text = line.text();
            for range in self.bare_ranges.drain(..) {
                line.annotations.extend(
                    hyperlink::url_links(&text[range.clone()])
                        .into_iter()
                        .map(|mut link| {
                            link.range.start += range.start;
                            link.range.end += range.start;
                            link
                        }),
                );
            }
            line.annotations.sort_by_key(|link| link.range.start);
        }
        line
    }

    fn flush_line(&mut self) {
        if !self.spans.is_empty() {
            let line = self.take_line();
            self.push_markdown_line(line, self.current_line_kind());
        }
    }

    fn push_blank_line(&mut self) {
        if self
            .lines
            .last()
            .is_some_and(|line| line.kind == MarkdownLineKind::Blank)
        {
            return;
        }
        self.push_markdown_line(Line::default(), MarkdownLineKind::Blank);
    }

    fn push_preformatted(&mut self, line: Line<'static>) {
        self.push_markdown_line(line, MarkdownLineKind::Preformatted);
    }

    fn push_markdown_line(&mut self, line: impl Into<LinkedLine>, kind: MarkdownLineKind) {
        self.lines
            .push(MarkdownLine::new(line, kind, self.current_list_item()));
    }

    fn push_text(&mut self, text: &str) {
        let mut style = Style::default();
        if self.bold {
            style = style.patch(self.styles.strong);
        }
        if self.italic {
            style = style.patch(self.styles.emphasis);
        }
        if self.strike {
            style = style.patch(self.styles.strikethrough);
        }
        self.push_link_text(text, style, true);
    }

    fn push_link_text(&mut self, text: &str, mut style: Style, bare_urls: bool) {
        let start = self
            .spans
            .iter()
            .map(|span| span.content.len())
            .sum::<usize>();
        if let Some(frame) = self.link_stack.last_mut() {
            frame.label.push_str(text);
            style = style.patch(self.styles.link);
            if let Some(destination) = hyperlink::normalized_href(&frame.url) {
                self.annotations.push(Link {
                    range: start..start + text.len(),
                    destination,
                });
            }
        } else if bare_urls {
            let end = start + text.len();
            if let Some(previous) = self.bare_ranges.last_mut()
                && previous.end == start
            {
                previous.end = end;
            } else {
                self.bare_ranges.push(start..end);
            }
        }
        self.spans.push(Span::styled(text.to_string(), style));
    }

    fn start_link(&mut self, url: &str) {
        self.link_stack.push(LinkFrame {
            label: String::new(),
            url: url.to_string(),
        });
    }

    fn finish_link(&mut self) {
        let Some(frame) = self.link_stack.pop() else {
            return;
        };
        let web =
            hyperlink::normalized_href(&frame.url).is_some_and(|href| href.starts_with("http"));
        if frame.label.trim().is_empty() {
            self.push_link_text(&frame.url, self.styles.link, true);
        } else if !(self.hide_destinations && web) && frame.label.trim() != frame.url.trim() {
            self.spans.push(Span::raw(" ("));
            self.push_link_text(&frame.url, self.styles.link, true);
            self.spans.push(Span::raw(")"));
        }
    }

    fn push_heading(&mut self) {
        let style = match self.heading_level {
            1 => self.styles.h1,
            2 => self.styles.h2,
            _ => self.styles.h3,
        };
        for span in &mut self.spans {
            span.style = style.patch(span.style);
        }
        self.flush_line();
        self.push_blank_line();
        self.heading_level = 0;
    }

    fn push_quote_prefix(&mut self) {
        if self.quote_depth > 0 {
            self.spans.push(Span::styled("│ ", self.styles.blockquote));
        }
    }

    fn start_code_block(&mut self, kind: CodeBlockKind<'_>) {
        self.flush_line();
        self.in_code_block = true;
        self.code_buffer.clear();
        self.code_lang = match kind {
            CodeBlockKind::Fenced(lang) => lang
                .split([',', ' ', '\t'])
                .next()
                .unwrap_or_default()
                .to_string(),
            CodeBlockKind::Indented => String::new(),
        };
        let label = if mermaid::is_mermaid_language(&self.code_lang) {
            "Mermaid"
        } else if self.code_lang.is_empty() {
            "code"
        } else {
            &self.code_lang
        };
        self.push_preformatted(Line::from(Span::styled(
            format!("┌─ {label}"),
            self.styles.code_block_border,
        )));
    }

    fn finish_code_block(&mut self, width: u16) {
        if mermaid::is_mermaid_language(&self.code_lang) {
            self.push_mermaid_body(width);
        } else {
            self.push_highlighted_code_body();
        }
        self.push_preformatted(Line::from(Span::styled(
            "└─",
            self.styles.code_block_border,
        )));
        self.push_blank_line();
        self.in_code_block = false;
        self.code_buffer.clear();
        self.code_lang.clear();
    }

    fn push_highlighted_code_body(&mut self) {
        let list_item = self.current_list_item();
        self.lines.extend(
            highlight::highlight_code_to_lines(&self.code_buffer, &self.code_lang)
                .into_iter()
                .map(|line| MarkdownLine::new(line, MarkdownLineKind::Preformatted, list_item)),
        );
    }

    fn push_mermaid_body(&mut self, width: u16) {
        match mermaid::render_body(&self.code_buffer, width, self.styles.body) {
            Ok(lines) => {
                let list_item = self.current_list_item();
                self.lines.extend(lines.into_iter().map(|mut line| {
                    line.list_item = list_item;
                    line
                }));
            }
            Err(error) => {
                self.push_preformatted(Line::from(Span::styled(
                    format!("Mermaid diagram unavailable: {error}"),
                    self.styles.code_block_border,
                )));
                self.push_highlighted_code_body();
            }
        }
    }

    fn current_list_item(&self) -> Option<ListItemLine> {
        self.list_stack
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, frame)| {
                Some(ListItemLine {
                    id: frame.current_item_id?,
                    depth: index.saturating_add(1),
                    continuation_indent: frame.current_continuation_indent,
                })
            })
    }

    fn current_line_kind(&self) -> MarkdownLineKind {
        if self.heading_level > 0 {
            MarkdownLineKind::Heading
        } else if self.table.is_some() {
            MarkdownLineKind::Table
        } else if !self.list_stack.is_empty() {
            MarkdownLineKind::ListItem
        } else if self.quote_depth > 0 {
            MarkdownLineKind::Quote
        } else {
            MarkdownLineKind::Paragraph
        }
    }

    fn list_depth(&self) -> usize {
        self.list_stack.len()
    }

    fn push_list_marker(&mut self) {
        let depth = self.list_depth();
        let indent_width = depth.saturating_sub(1).saturating_mul(2);
        let indent = "  ".repeat(depth.saturating_sub(1));
        self.spans.push(Span::raw(indent));
        let marker = self
            .list_stack
            .last_mut()
            .and_then(|frame| {
                let next = frame.next_ordered.as_mut()?;
                let marker = format!("{next}. ");
                *next = next.saturating_add(1);
                Some(marker)
            })
            .unwrap_or_else(|| "• ".to_string());
        let continuation_indent = indent_width.saturating_add(marker.chars().count());
        if let Some(frame) = self.list_stack.last_mut() {
            frame.current_continuation_indent = continuation_indent;
        }
        self.spans
            .push(Span::styled(marker, self.styles.list_marker));
    }

    fn start_table(&mut self, alignments: Vec<Alignment>) {
        self.flush_line();
        self.table = Some(table::TableBuilder::new(alignments));
    }

    fn finish_table(&mut self, width: u16) {
        let Some(table) = self.table.take() else {
            return;
        };
        self.spans.clear();
        let list_item = self.current_list_item();
        self.lines.extend(
            table::render(&table.finish(), width)
                .into_iter()
                .map(|line| MarkdownLine::new(line, MarkdownLineKind::Table, list_item)),
        );
        self.push_blank_line();
    }

    fn start_table_cell(&mut self) {
        self.spans.clear();
        self.annotations.clear();
        self.bare_ranges.clear();
    }

    fn finish_table_cell(&mut self) {
        let line = self.take_line();
        if let Some(table) = &mut self.table {
            table.push_cell(line);
        }
    }

    fn handle_event(&mut self, event: Event<'_>, width: u16) {
        match event {
            Event::Start(tag) => self.handle_start_tag(tag),
            Event::End(tag) => self.handle_end_tag(tag, width),
            Event::SoftBreak | Event::HardBreak => self.handle_break(),
            Event::Text(text) => self.handle_text(&text),
            Event::Code(code) => self.push_inline_code(&code),
            Event::Html(html) | Event::InlineHtml(html) => self.handle_text(&html),
            _ => {}
        }
    }

    fn handle_start_tag(&mut self, tag: Tag<'_>) {
        match tag {
            Tag::Table(alignments) => self.start_table(alignments),
            Tag::TableHead => {
                if let Some(table) = &mut self.table {
                    table.start_header();
                }
            }
            Tag::TableRow => {
                if let Some(table) = &mut self.table {
                    table.start_row();
                }
            }
            Tag::TableCell => self.start_table_cell(),
            Tag::Heading { level, .. } => {
                self.flush_line();
                self.heading_level = level as u8;
            }
            Tag::CodeBlock(kind) => self.start_code_block(kind),
            Tag::Link { dest_url, .. } => self.start_link(&dest_url),
            Tag::Strong => self.bold = true,
            Tag::Emphasis => self.italic = true,
            Tag::Strikethrough => self.strike = true,
            Tag::List(start) => {
                self.list_stack.push(ListFrame {
                    next_ordered: start,
                    current_item_id: None,
                    current_continuation_indent: 0,
                });
            }
            Tag::Item => {
                self.flush_line();
                let item_id = self.next_list_item_id;
                self.next_list_item_id = self.next_list_item_id.saturating_add(1);
                if let Some(frame) = self.list_stack.last_mut() {
                    frame.current_item_id = Some(item_id);
                    frame.current_continuation_indent = 0;
                }
                self.push_quote_prefix();
                self.push_list_marker();
            }
            Tag::BlockQuote(_) => {
                self.flush_line();
                self.quote_depth = self.quote_depth.saturating_add(1);
                self.push_quote_prefix();
            }
            _ => {}
        }
    }

    fn handle_end_tag(&mut self, tag: TagEnd, width: u16) {
        match tag {
            TagEnd::Table => self.finish_table(width),
            TagEnd::TableHead => {
                if let Some(table) = &mut self.table {
                    table.finish_header();
                }
            }
            TagEnd::TableRow => {
                if let Some(table) = &mut self.table {
                    table.finish_row();
                }
            }
            TagEnd::TableCell => self.finish_table_cell(),
            TagEnd::Heading(_) => self.push_heading(),
            TagEnd::CodeBlock => self.finish_code_block(width),
            TagEnd::Link => self.finish_link(),
            TagEnd::Strong => self.bold = false,
            TagEnd::Emphasis => self.italic = false,
            TagEnd::Strikethrough => self.strike = false,
            TagEnd::List(_) => {
                self.list_stack.pop();
                if self.list_stack.is_empty() {
                    self.push_blank_line();
                }
            }
            TagEnd::Item => {
                self.flush_line();
                if let Some(frame) = self.list_stack.last_mut() {
                    frame.current_item_id = None;
                    frame.current_continuation_indent = 0;
                }
            }
            TagEnd::BlockQuote(_) => {
                self.flush_line();
                self.quote_depth = self.quote_depth.saturating_sub(1);
            }
            TagEnd::Paragraph if self.table.is_none() => {
                self.flush_line();
                self.push_blank_line();
            }
            _ => {}
        }
    }

    fn handle_break(&mut self) {
        if self.table.is_some() {
            self.push_text("\n");
            return;
        }
        self.flush_line();
        // The next line continues the same block, so it keeps the quote bar.
        self.push_quote_prefix();
        if let Some(item) = self.current_list_item() {
            self.spans
                .push(Span::raw(" ".repeat(item.continuation_indent)));
        }
    }

    fn handle_text(&mut self, text: &str) {
        if self.in_code_block {
            self.code_buffer.push_str(text);
        } else {
            self.push_text(text);
        }
    }

    fn push_inline_code(&mut self, code: &str) {
        self.push_link_text(code, self.styles.code, false);
    }
}

#[derive(Debug, Default, Clone)]
pub(crate) struct StreamingMarkdownCache {
    width: u16,
    stable_prefix: String,
    stable_lines: Arc<[LinkedLine]>,
    theme_revision: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct StreamingMarkdownSegments {
    pub(crate) stable_changed: bool,
    pub(crate) stable_lines: Arc<[LinkedLine]>,
    pub(crate) unstable_lines: Vec<LinkedLine>,
}

impl StreamingMarkdownCache {
    pub(crate) fn render_segments(&mut self, text: &str, width: u16) -> StreamingMarkdownSegments {
        let theme_revision = theme::theme_revision();
        let mut stable_changed = false;
        if self.theme_revision != theme_revision {
            self.clear_for_width(width);
            self.theme_revision = theme_revision;
            stable_changed = true;
        }
        if self.width != width || !text.starts_with(&self.stable_prefix) {
            self.clear_for_width(width);
            stable_changed = true;
        }

        let Some(stable_end) = stable_markdown_prefix_end(text) else {
            if !self.stable_prefix.is_empty() || !self.stable_lines.is_empty() {
                self.clear_for_width(width);
                stable_changed = true;
            }
            return StreamingMarkdownSegments {
                stable_changed,
                stable_lines: self.stable_lines.clone(),
                unstable_lines: render_markdown(text, width),
            };
        };
        if stable_end > self.stable_prefix.len() {
            let extension = &text[self.stable_prefix.len()..stable_end];
            let extension_lines = render_markdown(extension, width);
            let mut stable_lines = Vec::with_capacity(
                self.stable_lines
                    .len()
                    .saturating_add(extension_lines.len())
                    .saturating_add(1),
            );
            stable_lines.extend(self.stable_lines.iter().cloned());
            if !stable_lines.is_empty() && !extension_lines.is_empty() {
                stable_lines.push(LinkedLine::default());
            }
            stable_lines.extend(extension_lines);
            self.stable_prefix.push_str(extension);
            self.stable_lines = Arc::from(stable_lines.into_boxed_slice());
            stable_changed = true;
        }

        let suffix = &text[self.stable_prefix.len()..];
        let mut unstable_lines = if suffix.trim().is_empty() {
            Vec::new()
        } else {
            render_markdown(suffix, width)
        };
        if !self.stable_lines.is_empty()
            && !unstable_lines.is_empty()
            && self.stable_prefix.ends_with("\n\n")
        {
            unstable_lines.insert(0, LinkedLine::default());
        }

        StreamingMarkdownSegments {
            stable_changed,
            stable_lines: self.stable_lines.clone(),
            unstable_lines,
        }
    }

    fn clear_for_width(&mut self, width: u16) {
        self.width = width;
        self.stable_prefix.clear();
        self.stable_lines = Arc::default();
    }
}
fn stable_markdown_prefix_end(text: &str) -> Option<usize> {
    let has_unresolved_reference = Cell::new(false);
    let callback = |_: BrokenLink<'_>| {
        has_unresolved_reference.set(true);
        None
    };
    let parser = Parser::new_with_broken_link_callback(text, markdown_options(), Some(callback));
    let has_reference_definition = parser.reference_definitions().iter().next().is_some();
    let mut stable_end = 0;
    let mut tag_depth = 0usize;
    let mut saw_top_level_block = false;

    for (event, range) in parser.into_offset_iter() {
        match event {
            Event::Start(_) => {
                if tag_depth == 0 {
                    if saw_top_level_block
                        && range.start < text.len()
                        && text[..range.start].ends_with("\n\n")
                    {
                        stable_end = range.start;
                    }
                    saw_top_level_block = true;
                }
                tag_depth = tag_depth.saturating_add(1);
            }
            Event::End(_) => tag_depth = tag_depth.saturating_sub(1),
            _ => {}
        }
    }

    (!has_reference_definition && !has_unresolved_reference.get()).then_some(stable_end)
}

fn markdown_options() -> Options {
    let mut options = Options::empty();
    options.insert(Options::ENABLE_STRIKETHROUGH);
    options.insert(Options::ENABLE_TABLES);
    options
}

pub fn render_markdown(text: &str, width: u16) -> Vec<LinkedLine> {
    render_markdown_with_links(text, width, hyperlink::hides_destination())
}

pub(crate) fn render_inline(text: &str, base: Style) -> Line<'static> {
    let spans = render_markdown_with_links(text, u16::MAX, true)
        .into_iter()
        .find(|line| line.line.width() > 0)
        .map(|line| line.line.spans)
        .unwrap_or_default();
    Line::from(
        spans
            .into_iter()
            .map(|span| {
                let style = base.patch(span.style);
                span.style(style)
            })
            .collect::<Vec<_>>(),
    )
}

fn render_markdown_with_links(text: &str, width: u16, hide_destinations: bool) -> Vec<LinkedLine> {
    let options = markdown_options();
    let mut state = RenderState::new(hide_destinations);
    let parser = Parser::new_ext(text, options);

    for event in parser {
        state.handle_event(event, width);
    }

    state.flush_line();
    trim_trailing_blank_lines(&mut state.lines);
    wrap_markdown_lines(state.lines, width)
}

fn wrap_markdown_lines(lines: Vec<MarkdownLine>, width: u16) -> Vec<LinkedLine> {
    let width = usize::from(width.max(1));
    let mut wrapped = Vec::with_capacity(lines.len());
    let mut current_list_item = None;
    for line in lines {
        let line_list_item = line.list_item;
        if let Some(list_item) = line_list_item {
            push_list_separator_if_needed(&mut wrapped, current_list_item, list_item);
        }
        let before = wrapped.len();
        match line.kind {
            MarkdownLineKind::Table => wrapped.push(line.line),
            MarkdownLineKind::Preformatted => {
                let continuation_indent = wrap::leading_whitespace(&line.line.line);
                wrapped.extend(
                    line.line.wrap(
                        &wrap::WrapOptions::new(width)
                            .subsequent_indent(continuation_indent)
                            .preserve_break_spaces(),
                    ),
                );
            }
            _ => {
                let continuation_indent = line_list_item.map_or_else(
                    || wrap::leading_whitespace(&line.line.line),
                    list_continuation_indent,
                );
                wrapped.extend(
                    line.line.wrap(
                        &wrap::WrapOptions::new(width).subsequent_indent(continuation_indent),
                    ),
                );
            }
        }
        current_list_item = current_list_item_after_line(
            current_list_item,
            line_list_item,
            wrapped.len().saturating_sub(before),
        );
    }
    wrapped
}

#[derive(Clone, Copy, Debug)]
struct WrappedListItem {
    info: ListItemLine,
    line_count: usize,
}

fn push_list_separator_if_needed(
    lines: &mut Vec<LinkedLine>,
    current: Option<WrappedListItem>,
    next: ListItemLine,
) {
    let Some(current) = current else {
        return;
    };
    if current.info.id == next.id
        || current.info.depth != next.depth
        || current.line_count <= 1
        || lines.last().is_some_and(|line| line.line.spans.is_empty())
    {
        return;
    }
    lines.push(LinkedLine::default());
}

fn current_list_item_after_line(
    current: Option<WrappedListItem>,
    line_item: Option<ListItemLine>,
    line_count: usize,
) -> Option<WrappedListItem> {
    let info = line_item?;
    match current {
        Some(mut current) if current.info.id == info.id => {
            current.line_count = current.line_count.saturating_add(line_count);
            Some(current)
        }
        _ => Some(WrappedListItem { info, line_count }),
    }
}

fn list_continuation_indent(info: ListItemLine) -> String {
    " ".repeat(info.continuation_indent)
}

fn trim_trailing_blank_lines(lines: &mut Vec<MarkdownLine>) {
    while lines
        .last()
        .is_some_and(|line| line.line.line.spans.is_empty())
    {
        lines.pop();
    }
}
