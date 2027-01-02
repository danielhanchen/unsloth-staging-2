// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TranscriptScroll {
    offset: usize,
    content_height: usize,
    viewport_height: usize,
    sticky_bottom: bool,
    pending_bottom: bool,
    top_requested: bool,
}

impl TranscriptScroll {
    pub const fn new() -> Self {
        Self {
            offset: 0,
            content_height: 0,
            viewport_height: 0,
            sticky_bottom: true,
            pending_bottom: true,
            top_requested: false,
        }
    }

    pub const fn offset(self) -> usize {
        let max_offset = self.max_offset();
        if self.sticky_bottom || self.pending_bottom {
            return max_offset;
        }
        if self.offset > max_offset {
            max_offset
        } else {
            self.offset
        }
    }

    pub const fn is_sticky_bottom(self) -> bool {
        self.sticky_bottom
    }

    pub const fn top_requested(self) -> bool {
        self.top_requested
    }

    pub fn update_dimensions(&mut self, content_height: usize, viewport_height: u16) {
        self.top_requested = false;
        self.content_height = content_height;
        self.viewport_height = usize::from(viewport_height);
        if self.sticky_bottom || self.pending_bottom {
            self.offset = self.max_offset();
            self.pending_bottom = false;
        } else {
            self.clamp();
        }
    }

    pub fn offset_for_dimensions(self, content_height: usize, viewport_height: u16) -> usize {
        let mut scroll = self;
        scroll.update_dimensions(content_height, viewport_height);
        scroll.offset()
    }

    pub fn scroll_up(&mut self, rows: u16) {
        self.sticky_bottom = false;
        self.pending_bottom = false;
        self.offset = self.offset().saturating_sub(usize::from(rows));
    }

    pub fn scroll_down(&mut self, rows: u16) {
        if self.sticky_bottom {
            return;
        }

        self.offset = self
            .offset()
            .saturating_add(usize::from(rows))
            .min(self.max_offset());
        if self.offset >= self.max_offset() {
            self.scroll_to_bottom();
        }
    }

    pub const fn scroll_to_top(&mut self) {
        self.top_requested = true;
        self.sticky_bottom = false;
        self.pending_bottom = false;
        self.offset = 0;
    }

    pub const fn scroll_to_bottom(&mut self) {
        self.top_requested = false;
        self.sticky_bottom = true;
        self.pending_bottom = true;
    }

    const fn max_offset(self) -> usize {
        self.content_height.saturating_sub(self.viewport_height)
    }

    fn clamp(&mut self) {
        self.offset = self.offset.min(self.max_offset());
    }
}

impl Default for TranscriptScroll {
    fn default() -> Self {
        Self::new()
    }
}
