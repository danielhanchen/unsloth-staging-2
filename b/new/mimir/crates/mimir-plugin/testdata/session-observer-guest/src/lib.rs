// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_plugin_sdk::{
    CallContext, Observations, Plugin,
    raw::{
        plugin_runtime,
        session_observation::{Event, Mode, Observation},
    },
};
use std::cell::Cell;
struct Observer {
    count: Cell<u32>,
    sequence: Cell<u64>,
}
impl Plugin for Observer {
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT plugin ABI fixes activation as async while this fixture completes synchronously"
    )]
    async fn activate(_: &CallContext) -> Result<Self, String> {
        Ok(Self {
            count: Cell::new(0),
            sequence: Cell::new(0),
        })
    }
}
impl Observations for Observer {
    async fn observe(&self, _: &CallContext, observation: Observation) {
        if plugin_runtime::configuration() == "spin" {
            loop {
                core::hint::spin_loop();
            }
        }
        assert!(observation.sequence > self.sequence.replace(observation.sequence));
        assert!(!observation.source.session_id.is_empty());
        if plugin_runtime::configuration() == "coarse-mode" {
            let Event::ModeSelected(selected) = observation.event else {
                panic!("expected typed mode selection");
            };
            assert_eq!(
                selected.mode,
                if self.count.get() < 3 {
                    Mode::Build
                } else {
                    Mode::Plan
                }
            );
            assert_eq!(
                selected.previous_mode,
                match self.count.get() % 3 {
                    0 => None,
                    1 => Some(Mode::Build),
                    _ => Some(Mode::Plan),
                }
            );
            self.count.set(self.count.get() + 1);
            return;
        }
        match self.count.get() {
            0 => {
                assert_eq!(observation.source.agent_id, "parent");
                assert!(matches!(observation.event, Event::TextDelta(_)));
            }
            1 => {
                assert_eq!(observation.source.agent_id, "child");
                assert!(matches!(observation.event, Event::ToolProgress(_)));
            }
            2 => {
                assert_eq!(observation.source.agent_id, "child");
                assert!(matches!(observation.event, Event::ToolOutputDelta(_)));
            }
            _ => panic!("unexpected observation"),
        }
        self.count.set(self.count.get() + 1);
    }
}
mimir_plugin_sdk::export!(Observer, observations);
