// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use ratatui::buffer::CellWidth;

pub const fn usable_content_width(total_width: u16, reserved_cols: u16) -> Option<usize> {
    let Some(width) = total_width.checked_sub(reserved_cols) else {
        return None;
    };
    if width == 0 {
        None
    } else {
        Some(width as usize)
    }
}

pub(in crate::ui) fn pad_to_width(mut value: String, width: u16) -> String {
    let width = usize::from(width);
    let current_width = usize::from(value.as_str().cell_width());
    if current_width < width {
        value.push_str(&" ".repeat(width - current_width));
    }
    value
}

pub(in crate::ui) fn truncate_to_width(text: &str, max_width: usize) -> String {
    let mut value = String::new();
    let mut current_width = 0usize;
    for character in text.chars() {
        let character_width = usize::from(character.to_string().cell_width());
        if current_width.saturating_add(character_width) > max_width {
            break;
        }
        value.push(character);
        current_width = current_width.saturating_add(character_width);
    }
    value
}

pub(in crate::ui) fn truncate_to_width_with_ellipsis(text: &str, max_width: usize) -> String {
    const ELLIPSIS: &str = "...";
    let text_width = usize::from(text.cell_width());
    if text_width <= max_width {
        return text.to_string();
    }
    if max_width <= ELLIPSIS.len() {
        return ".".repeat(max_width);
    }

    let mut output = truncate_to_width(text, max_width - ELLIPSIS.len());
    output.push_str(ELLIPSIS);
    output
}
