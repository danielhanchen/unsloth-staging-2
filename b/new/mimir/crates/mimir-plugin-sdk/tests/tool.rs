// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_plugin_sdk::{json, tool};
use serde_json::json;

#[test]
fn text_result_has_the_plain_output_defaults() {
    let result = tool::text("Hello");
    assert_eq!(result.content, "Hello");
    assert!(!result.is_error);
    assert!(result.model_content.is_none());
    assert!(result.metadata.is_none());
    assert!(result.presentation.is_none());
    assert!(result.display_content.is_empty());
    assert!(result.model_guidance.is_none());
    assert_eq!(
        json::decode(result.output_profile).unwrap(),
        json!({"profile": "generic"})
    );
    assert_eq!(
        serde_json::to_value(result.retry_policy).unwrap(),
        json!("retryable")
    );
}

#[test]
fn presentation_helper_builds_a_full_row_of_the_given_kind() {
    let row = tool::presentation("Review Bot", tool::ToolDisplayKind::Agent);
    assert_eq!(row.title, "Review Bot");
    assert!(matches!(row.display_kind, tool::ToolDisplayKind::Agent));
    assert!(matches!(row.preview, tool::ToolPreviewPolicy::Full));
    assert!(row.subagent.is_none() && row.running_title.is_none() && !row.quiet);
}

#[test]
fn public_tool_rows_count_locations_without_publishing_the_paths() {
    use mimir_plugin_sdk::public_rows::{ToolIdentity, tool_row};
    use mimir_plugin_sdk::raw::presentation::ToolLocation;

    let mut style = tool::presentation("Inspect", tool::ToolDisplayKind::FileRead);
    for path in ["private_a", "private_b"] {
        style.locations.push(ToolLocation {
            path: path.into(),
            line: None,
        });
    }
    for (entry, status) in [(None, "running"), (Some("saved"), "completed")] {
        let row = tool_row(
            "row",
            entry,
            None,
            ToolIdentity {
                invocation: None,
                call: "call",
                name: "inspect",
            },
            Some(&style),
            status,
            "",
            None,
        );
        assert_eq!(row["tool"]["location_count"], 2);
        assert!(!row.to_string().contains("private_"));
    }
}
