// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::time::{Duration, Instant};

use ratatui::termina::{
    Event,
    event::{KeyCode, Modifiers as KeyModifiers},
};

const BURST_GAP: Duration = Duration::from_millis(8);

/// An Enter after a fast burst waits: it may be a pasted line break.
#[derive(Default)]
pub(super) struct PasteBurst {
    last_character: Option<Instant>,
    multiline: bool,
    pending_enter: Option<(Event, Instant)>,
}

impl PasteBurst {
    pub(super) fn poll_timeout(&self, normal: Duration) -> Duration {
        self.pending_enter
            .as_ref()
            .map_or(normal, |(_, at)| BURST_GAP.saturating_sub(at.elapsed()))
    }

    pub(super) fn flush(&mut self, now: Instant) -> Vec<(Event, Instant)> {
        if self
            .pending_enter
            .as_ref()
            .is_some_and(|(_, at)| now.duration_since(*at) >= BURST_GAP)
        {
            self.last_character = None;
            self.multiline = false;
            return self.pending_enter.take().into_iter().collect();
        }
        Vec::new()
    }

    pub(super) fn push(&mut self, event: Event, now: Instant) -> Vec<(Event, Instant)> {
        let mut output = self.flush(now);
        let plain = match &event {
            Event::Key(key)
                if key.modifiers == KeyModifiers::NONE || key.modifiers == KeyModifiers::SHIFT =>
            {
                Some(key.code)
            }
            _ => None,
        };
        let contiguous = self
            .last_character
            .is_some_and(|last| now.duration_since(last) <= BURST_GAP);
        if let Some((enter, at)) = self.pending_enter.take() {
            if matches!(plain, Some(KeyCode::Char(_) | KeyCode::Enter)) {
                self.multiline = true;
                output.push((Event::Paste("\n".into()), at));
            } else {
                output.push((enter, at));
            }
        }
        match plain {
            Some(KeyCode::Char(_)) => {
                if !contiguous {
                    self.multiline = false;
                }
                self.last_character = Some(now);
                output.push((event, now));
            }
            Some(KeyCode::Enter) if contiguous && self.multiline => {
                self.last_character = Some(now);
                output.push((Event::Paste("\n".into()), now));
            }
            Some(KeyCode::Enter) if contiguous => {
                self.pending_enter = Some((event, now));
            }
            _ => {
                self.last_character = None;
                self.multiline = false;
                output.push((event, now));
            }
        }
        output
    }
}
