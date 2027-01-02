// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_plugin_sdk::{
    json,
    raw::{
        agent_types::Usage,
        session_observation::{Event, Mode, ModeSelected, ProjectionSnapshot},
    },
};
use serde_json::json;

#[test]
fn mode_selected_has_only_coarse_mode_and_previous_mode() {
    for (mode, label) in [(Mode::Build, "build"), (Mode::Plan, "plan")] {
        for (previous_mode, previous_label) in [
            (None, None),
            (Some(Mode::Build), Some("build")),
            (Some(Mode::Plan), Some("plan")),
        ] {
            let wire = json!({"mode_selected": {
                "mode": label,
                "previous_mode": previous_label,
            }});
            let event = Event::ModeSelected(ModeSelected {
                mode,
                previous_mode,
            });
            assert_eq!(serde_json::to_value(event).unwrap(), wire);
            let Event::ModeSelected(decoded) = serde_json::from_value(wire).unwrap() else {
                panic!("mode selection must retain its variant");
            };
            assert_eq!(decoded.mode, mode);
            assert_eq!(decoded.previous_mode, previous_mode);
        }
    }
}

#[test]
fn projection_mode_is_optional_and_uses_the_observation_enum() {
    for (mode, label) in [
        (None, None),
        (Some(Mode::Build), Some("build")),
        (Some(Mode::Plan), Some("plan")),
    ] {
        let snapshot = ProjectionSnapshot {
            session_id: "session".into(),
            generation: 1,
            active_leaf: "root".into(),
            projected_entry_count: 0,
            model_messages: vec![],
            display_item_count: 0,
            mode,
            cumulative_usage: Usage {
                input_tokens: 0,
                output_tokens: 0,
                reasoning_tokens: 0,
                cache_read_tokens: 0,
                cache_write_tokens: 0,
                total_tokens: 0,
                provider_usage: json::encode(json!({})),
            },
        };
        let wire = serde_json::to_value(snapshot).unwrap();
        assert_eq!(wire["mode"], json!(label));
        let decoded: ProjectionSnapshot = serde_json::from_value(wire).unwrap();
        assert_eq!(decoded.mode, mode);
    }
}
