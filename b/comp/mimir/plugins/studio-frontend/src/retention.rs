// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Retention is independent of model/request protection; native supplies the idle epoch, never transcript silence.

pub const RETENTION_NS: u64 = 30 * 60 * 1_000_000_000;

#[derive(Default)]
pub struct Retention {
    eligible: Option<(u64, u64)>,
}

impl Retention {
    /// Any view/admission resets the interval at once, even if a view opens and closes between maintenance ticks.
    pub fn interrupt(&mut self) {
        self.eligible = None;
    }

    /// Call only for an unviewed, unretained owner. Returns a candidate: native must recheck the epoch atomically.
    pub fn observe(&mut self, now: u64, idle_epoch: Option<u64>) -> Option<u64> {
        let Some(epoch) = idle_epoch else {
            self.interrupt();
            return None;
        };
        let (since, previous) = *self.eligible.get_or_insert((now, epoch));
        if previous != epoch || now < since {
            self.eligible = Some((now, epoch));
            return None;
        }
        (now - since >= RETENTION_NS).then_some(epoch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transient_busy_work_between_ticks_and_transient_view_reset() {
        let mut retention = Retention::default();
        retention.observe(0, Some(1));
        assert_eq!(retention.observe(RETENTION_NS, Some(2)), None);
        retention.interrupt();
        assert_eq!(retention.observe(RETENTION_NS * 2, Some(2)), None);
        assert_eq!(retention.observe(RETENTION_NS * 3, Some(2)), Some(2));
    }
}
