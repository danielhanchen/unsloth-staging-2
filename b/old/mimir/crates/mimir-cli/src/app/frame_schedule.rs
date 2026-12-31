// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::time::Instant;

#[derive(Debug, Default)]
pub(super) struct FrameSchedule {
    deadline: Option<Instant>,
}

impl FrameSchedule {
    pub(super) fn request(&mut self, deadline: Instant) {
        self.deadline = Some(
            self.deadline
                .map_or(deadline, |current| current.min(deadline)),
        );
    }

    pub(super) const fn deadline(&self) -> Option<Instant> {
        self.deadline
    }

    pub(super) fn take_due(&mut self, now: Instant) -> bool {
        if self.deadline.is_some_and(|deadline| deadline <= now) {
            self.deadline = None;
            true
        } else {
            false
        }
    }
}

pub(super) async fn wait_until(deadline: Option<Instant>) {
    if let Some(deadline) = deadline {
        tokio::time::sleep_until(tokio::time::Instant::from_std(deadline)).await;
    } else {
        std::future::pending::<()>().await;
    }
}

const RESIZE_RENDER_INTERVAL: std::time::Duration = std::time::Duration::from_millis(75);

#[derive(Debug, Default)]
pub(super) struct ResizeRedraw {
    pending: bool,
    last_rendered_at: Option<Instant>,
    deadline: Option<Instant>,
}

impl ResizeRedraw {
    pub(super) fn request(&mut self, now: Instant) -> bool {
        self.pending = true;
        let deadline = self
            .last_rendered_at
            .map_or(now, |last| last + RESIZE_RENDER_INTERVAL);
        if deadline <= now {
            self.deadline = None;
            true
        } else {
            self.deadline = Some(deadline);
            false
        }
    }

    pub(super) const fn deadline(&self) -> Option<Instant> {
        self.deadline
    }

    pub(super) const fn blocks_draw(&self) -> bool {
        self.pending && self.deadline.is_some()
    }

    pub(super) fn take_due(&mut self, now: Instant) -> bool {
        if self.deadline.is_some_and(|deadline| deadline <= now) {
            self.deadline = None;
            true
        } else {
            false
        }
    }

    pub(super) fn mark_rendered(&mut self, now: Instant) {
        if self.pending {
            self.pending = false;
            self.deadline = None;
            self.last_rendered_at = Some(now);
        }
    }
}
