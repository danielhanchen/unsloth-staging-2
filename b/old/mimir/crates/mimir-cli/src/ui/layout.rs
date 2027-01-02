// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use ratatui::layout::{Constraint, Flex, Layout, Rect};

pub(super) use super::text::width::pad_to_width;

pub(super) const PROMPT_HEIGHT: u16 = 3;
pub(super) const PROMPT_MAX_HEIGHT: u16 = 8;
pub(super) const PROMPT_VERTICAL_PADDING: u16 = 2;
pub(super) const STATUS_HEIGHT: u16 = 1;

pub(super) fn centered_rect(area: Rect, width: u16, height: u16) -> Rect {
    let width = width.min(area.width.saturating_sub(2)).max(1);
    let height = height.min(area.height.saturating_sub(2)).max(1);
    let [centered_vertical] = Layout::vertical([Constraint::Length(height)])
        .flex(Flex::Center)
        .areas(area);
    let [centered] = Layout::horizontal([Constraint::Length(width)])
        .flex(Flex::Center)
        .areas(centered_vertical);
    centered
}

pub(super) fn prompt_layout_with_gutter(
    area: Rect,
    line_count: usize,
    gutter_width: u16,
) -> (u16, Rect) {
    let available_height = area.height.saturating_sub(PROMPT_VERTICAL_PADDING).max(1);
    let bounded_height = line_count.max(1).min(usize::from(available_height));
    let visible_height = u16::try_from(bounded_height).unwrap_or(area.height);
    let y = area
        .y
        .saturating_add(area.height.saturating_sub(visible_height).saturating_sub(1));
    let marker_y = y;
    let editor_area = Rect::new(
        area.x.saturating_add(gutter_width),
        y,
        area.width.saturating_sub(gutter_width),
        visible_height,
    );
    (marker_y, editor_area)
}

pub(super) const fn inset_x(area: Rect, padding: u16) -> Rect {
    Rect::new(
        area.x.saturating_add(padding),
        area.y,
        area.width.saturating_sub(padding.saturating_mul(2)),
        area.height,
    )
}
