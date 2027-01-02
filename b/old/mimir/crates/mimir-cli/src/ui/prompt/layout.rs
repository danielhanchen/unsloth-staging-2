// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::state::{InputMode, PromptComposer};

use super::{
    PROMPT_BORDER_WIDTH, PROMPT_HEIGHT, PROMPT_LEFT_PADDING, PROMPT_MAX_HEIGHT,
    PROMPT_VERTICAL_PADDING,
    editor::{PromptRenderCache, marker_width, prompt_marker, prompt_projection},
};

pub(super) fn prompt_height_for_text_rows(rows: usize) -> u16 {
    u16::try_from(rows.max(1))
        .unwrap_or(u16::MAX)
        .saturating_add(PROMPT_VERTICAL_PADDING)
        .clamp(PROMPT_HEIGHT, PROMPT_MAX_HEIGHT)
}

pub(super) fn prompt_composer_line_count_cached(
    composer: &PromptComposer,
    prompt_width: u16,
    session_id: &str,

    input_mode: InputMode,
    cache: &mut PromptRenderCache,
) -> usize {
    prompt_projection(
        cache,
        composer,
        session_id,
        prompt_text_width(prompt_width, input_mode),
        input_mode,
        false,
        true,
    )
    .line_count()
}

fn prompt_text_width(prompt_width: u16, input_mode: InputMode) -> u16 {
    prompt_width.saturating_sub(prompt_gutter_width(input_mode))
}

pub(super) fn prompt_gutter_width(input_mode: InputMode) -> u16 {
    let marker = prompt_marker(input_mode);
    PROMPT_BORDER_WIDTH
        .saturating_add(PROMPT_LEFT_PADDING)
        .saturating_add(marker_width(marker))
}
