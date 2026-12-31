// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::raw::tui_broker::{
    Align, Block, Callback, Column, ColumnWidth, Decoration, Emphasis, InputHandler, LayoutClass,
    Line, Scene, SizedScene, Span, Table, TableRow, Tone,
};

#[must_use]
pub fn span(text: impl Into<String>, tone: Tone) -> Span {
    Span {
        text: text.into(),
        tone,
        emphasis: Emphasis::Plain,
        decoration: Decoration::empty(),
        link: None,
    }
}

#[must_use]
pub fn text(text: impl Into<String>, tone: Tone) -> Vec<Span> {
    vec![span(text, tone)]
}

#[must_use]
pub fn line(spans: Vec<Span>) -> Block<'static> {
    Block::Line(Line {
        spans,
        callback: None,
    })
}

#[must_use]
pub fn paragraph(text: impl Into<String>, tone: Tone) -> Block<'static> {
    Block::Paragraph(self::text(text, tone))
}

/// `left` fills and is clipped first; `right` keeps its width at the end.
#[must_use]
pub fn aligned(left: Vec<Span>, right: Vec<Span>) -> Block<'static> {
    Block::Table(Table {
        columns: vec![
            Column {
                width: ColumnWidth::Fill,
                align: Align::Start,
            },
            Column {
                width: ColumnWidth::Fit,
                align: Align::End,
            },
        ],
        rows: vec![TableRow {
            cells: vec![left, right],
            callback: None,
        }],
    })
}

#[must_use]
pub fn focusable(handler: &InputHandler) -> Callback<'_> {
    Callback {
        handler,
        enabled: true,
        focusable: true,
    }
}

/// The host falls back to `wide` for every layout class.
#[must_use]
pub fn wide(scene: Scene<'_>) -> Vec<SizedScene<'_>> {
    vec![SizedScene {
        layout: LayoutClass::Wide,
        scene,
    }]
}
