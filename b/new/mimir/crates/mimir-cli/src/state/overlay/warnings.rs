// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::cell::Cell;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarningsOverlay {
    pub warnings: Vec<String>,
    pub current: usize,
    pub offset: usize,
    /// Scroll limit from the last frame.
    pub max_offset: Cell<usize>,
}

impl WarningsOverlay {
    pub const fn new(warnings: Vec<String>) -> Self {
        Self {
            warnings,
            current: 0,
            offset: 0,
            max_offset: Cell::new(0),
        }
    }

    pub fn show_previous(&mut self) {
        self.show(self.current.saturating_sub(1));
    }

    pub fn show_next(&mut self) {
        self.show((self.current + 1).min(self.warnings.len().saturating_sub(1)));
    }

    pub fn scroll(&mut self, rows: isize) {
        self.offset = self
            .offset
            .saturating_add_signed(rows)
            .min(self.max_offset.get());
    }

    fn show(&mut self, index: usize) {
        if index != self.current {
            self.current = index;
            self.offset = 0;
        }
    }
}
