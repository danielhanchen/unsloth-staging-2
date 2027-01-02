// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_plugin::{SceneSpan, TabStrip, TabStyle};
use ratatui::text::Line;

use super::{scenes::scene_spans, theme::highlight_bg};

pub(super) fn strip<'a>(
    labels: impl IntoIterator<Item = &'a str>,
    selected: usize,
    width: u16,
) -> TabStrip {
    let labels = labels
        .into_iter()
        .map(|label| vec![SceneSpan::plain(label)])
        .collect::<Vec<_>>();
    mimir_plugin::tab_strip(&labels, selected, TabStyle::Filled, width)
}

pub(super) fn line(strip: &TabStrip) -> Line<'static> {
    let mut spans = scene_spans(&strip.spans);
    if let Some((start, width)) = strip.fill {
        let mut x = 0u16;
        for span in &mut spans {
            let span_width = u16::try_from(span.width()).unwrap_or(u16::MAX);
            if x >= start && x.saturating_add(span_width) <= start.saturating_add(width) {
                span.style = span.style.bg(highlight_bg());
            }
            x = x.saturating_add(span_width);
        }
    }
    Line::from(spans)
}

/// `column` is relative to the strip's first column.
pub(super) fn tab_at(strip: &TabStrip, column: u16) -> Option<usize> {
    strip
        .tabs
        .iter()
        .find(|tab| column >= tab.start && column < tab.start.saturating_add(tab.width))
        .map(|tab| tab.index)
}
