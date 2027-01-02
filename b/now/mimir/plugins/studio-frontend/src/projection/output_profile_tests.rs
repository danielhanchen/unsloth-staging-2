// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::*;

fn file(path: &str, old: &str, new: &str) -> presentation::FileChangeFile {
    presentation::FileChangeFile {
        path: path.into(),
        status: "updated".into(),
        additions: Some(1),
        deletions: Some(1),
        replacements: Some(1),
        binary: false,
        partial: false,
        truncated: false,
        unavailable: false,
        complete: Some(presentation::FileChangeContents {
            old_text: Some(old.into()),
            new_text: new.into(),
        }),
        hunks: vec![presentation::FileChangeHunk {
            lines: vec![
                presentation::FileChangeLine {
                    old_line: Some(1),
                    new_line: None,
                    kind: "removed".into(),
                    content: old.into(),
                },
                presentation::FileChangeLine {
                    old_line: None,
                    new_line: Some(1),
                    kind: "added".into(),
                    content: new.into(),
                },
            ],
        }],
    }
}
fn profile(files: Vec<presentation::FileChangeFile>) -> presentation::ToolOutputProfile {
    presentation::ToolOutputProfile::FileChange(presentation::FileChangeProfile { files })
}
fn saved(id: &str, profile: Option<presentation::ToolOutputProfile>) -> api::DisplayEntry {
    api::DisplayEntry {
        at: "2026-12-09T10:24:00.000Z".into(),
        id: format!("entry-{id}"),
        answer: None,
        item: api::DisplayItem::Message(agent::Message::ToolResult(agent::ToolResultMessage {
            invocation_id: Some(format!("invocation-{id}")),
            tool_call_id: format!("call-{id}"),
            tool_name: "edit_file".into(),
            presentation: Some(tests::style()),
            display_content: vec![presentation::DisplayContent::Text("public report".into())],
            content: agent::ToolResultContent::Text("PRIVATE_MODEL".into()),
            is_error: false,
            outcome: None,
            details: mimir_plugin_sdk::json::to_wire(&json!({"private":"PRIVATE_DETAILS"}))
                .unwrap(),
            output_profile: profile,
        })),
    }
}
#[test]
fn live_and_history_share_profile_and_repeated_edits_remain_exact_records() {
    let first = profile(vec![file("src/é.rs", "before\n", "middle\n")]);
    let second = profile(vec![file("src/é.rs", "middle\n", "after\n")]);
    let first_saved = entry(&saved("first", Some(first.clone()))).remove(0);
    let second_saved = entry(&saved("second", Some(second.clone()))).remove(0);
    for (id, profile, historical) in [
        ("first", first, first_saved),
        ("second", second, second_saved),
    ] {
        let event = observed::Event::ToolFinished(observed::ToolFinished {
            name: "edit_file".into(),
            id: format!("call-{id}"),
            invocation_id: format!("invocation-{id}"),
            input_json: "PRIVATE_INPUT".into(),
            output: "PRIVATE_FALLBACK".into(),
            model_output: "PRIVATE_MODEL".into(),
            outcome: agent::ToolOutcome::Completed,
            details_json: "PRIVATE_DETAILS".into(),
            output_profile: profile,
            presentation: tests::style(),
            display_content: vec![presentation::DisplayContent::Text("public report".into())],
            duration_ms: 1,
        });
        let live = Projection::default().event(&tests::live(event, 1)).unwrap()["rows"][0].clone();
        assert_eq!(
            historical["tool"]["output_profile"],
            live["tool"]["output_profile"]
        );
        assert_eq!(historical["tool"]["historical"], true);
        assert_eq!(live["tool"]["historical"], false);
        assert_eq!(historical["tool"]["call_id"], format!("call-{id}"));
        assert_eq!(
            historical["tool"]["invocation_id"],
            format!("invocation-{id}")
        );
        assert_eq!(
            historical["tool"]["output_profile"]["files"][0]["path"],
            "src/é.rs"
        );
        assert_eq!(historical["tool"]["output_profile"]["truncated"], false);
        assert!(!historical.to_string().contains("PRIVATE_"));
        assert!(
            historical["tool"]["output_profile"]["files"][0]
                .get("complete")
                .is_none()
        );
    }
}
#[test]
fn binary_partial_truncated_and_unavailable_counts_are_truthful() {
    let mut binary = file("asset.bin", "PRIVATE_BINARY", "PRIVATE_BINARY");
    binary.binary = true;
    binary.additions = None;
    binary.deletions = None;
    let mut partial = file("partial.rs", "old", "new");
    partial.partial = true;
    partial.truncated = true;
    partial.additions = None;
    let mut absent = file("absent.rs", "", "");
    absent.hunks.clear();
    absent.complete = None;
    absent.additions = None;
    absent.deletions = None;
    let result = output_profile::project(Some(&profile(vec![binary, partial, absent])));
    let files = result["files"].as_array().unwrap();
    assert_eq!(files[0]["binary"], true);
    assert_eq!(files[0]["additions"], Value::Null);
    assert_eq!(files[0]["deletions"], Value::Null);
    assert_eq!(files[0]["hunks"], json!([]));
    assert_eq!(files[1]["partial"], true);
    assert_eq!(files[1]["truncated"], true);
    assert_eq!(files[1]["additions"], Value::Null);
    assert_eq!(files[1]["deletions"], 1);
    assert_eq!(files[2]["unavailable"], true);
    assert_eq!(result["truncated"], true);
    assert!(!result.to_string().contains("PRIVATE_BINARY"));
}
#[test]
fn escaped_large_content_and_exact_paths_remain_bounded() {
    let mut large = file("exact/é.rs", "small", &"\0🦀".repeat(10000));
    large.additions = Some(10000);
    let result = output_profile::project(Some(&profile(vec![large])));
    assert!(serde_json::to_vec(&result).unwrap().len() <= 3072);
    assert_eq!(result["files"][0]["path"], "exact/é.rs");
    assert_eq!(result["files"][0]["additions"], 10000);
    assert_eq!(result["files"][0]["truncated"], true);
    assert_eq!(result["truncated"], true);
    let many = profile(
        (0..100)
            .map(|i| file(&format!("file-{i}"), "old", "new"))
            .collect(),
    );
    let result = output_profile::project(Some(&many));
    let files = result["files"].as_array().unwrap();
    assert!(files.len() <= 16);
    assert_eq!(result["omitted_files"], 100 - files.len());
    assert_eq!(result["truncated"], true);
    assert!(serde_json::to_vec(&result).unwrap().len() <= 3072);
    let result =
        output_profile::project(Some(&profile(vec![file(&"x".repeat(10000), "old", "new")])));
    assert_eq!(result["files"], json!([]));
    assert_eq!(result["omitted_files"], 1);
}
#[test]
fn complete_only_changes_are_unavailable_but_reported_zero_changes_are_not() {
    let mut complete_only = file("complete.rs", "private before", "private after");
    complete_only.hunks.clear();
    let mut zero = file("empty.rs", "", "");
    zero.hunks.clear();
    zero.additions = Some(0);
    zero.deletions = Some(0);
    let result = output_profile::project(Some(&profile(vec![complete_only, zero])));
    assert_eq!(result["files"][0]["unavailable"], true);
    assert_eq!(result["files"][1]["unavailable"], false);
    assert_eq!(result["files"][1]["additions"], 0);
    assert_eq!(result["truncated"], false);
    assert!(!result.to_string().contains("private"));
}

#[test]
fn complete_public_output_preserves_effects_and_matches_live_history() {
    let effect = profile(vec![file("exact/é.rs", "old", &"x".repeat(2500))]);
    let mut style = tests::style();
    style.title = "t".repeat(256);
    style.group = Some(presentation::ToolRowGroup {
        key: "k".repeat(128),
        label: "l".repeat(256),
        item: "i".repeat(256),
    });
    for public in [
        "ordinary public output ".repeat(50),
        "\0🦀\"".repeat(200),
        "\0".repeat(600),
    ] {
        let mut record = saved("budget", Some(effect.clone()));
        let api::DisplayItem::Message(agent::Message::ToolResult(value)) = &mut record.item else {
            unreachable!()
        };
        value.presentation = Some(style.clone());
        value.display_content = vec![presentation::DisplayContent::Text(public.clone())];
        let historical = entry(&record);
        assert_eq!(historical[0]["kind"], "tool");
        assert_eq!(historical[0]["tool"]["output"], public);
        let event = observed::Event::ToolFinished(observed::ToolFinished {
            name: "edit_file".into(),
            id: "call-budget".into(),
            invocation_id: "invocation-budget".into(),
            input_json: "PRIVATE_INPUT".into(),
            output: "PRIVATE_FALLBACK".into(),
            model_output: "PRIVATE_MODEL".into(),
            outcome: agent::ToolOutcome::Completed,
            details_json: "PRIVATE_DETAILS".into(),
            output_profile: effect.clone(),
            presentation: style.clone(),
            display_content: vec![presentation::DisplayContent::Text(public.clone())],
            duration_ms: 1,
        });
        let live = Projection::default().event(&tests::live(event, 1)).unwrap();
        assert_eq!(live["rows"][0]["tool"]["output"], public);
        for tool in [&historical[0]["tool"], &live["rows"][0]["tool"]] {
            assert_eq!(tool["invocation_id"], "invocation-budget");
            assert_eq!(tool["call_id"], "call-budget");
            assert_eq!(tool["title"], style.title);
            assert_eq!(tool["row_group"]["key"], style.group.as_ref().unwrap().key);
            assert_eq!(
                tool["row_group"]["label"],
                style.group.as_ref().unwrap().label
            );
            assert_eq!(
                tool["row_group"]["item"],
                style.group.as_ref().unwrap().item
            );
            assert_eq!(tool["output_profile"]["files"][0]["path"], "exact/é.rs");
            assert_eq!(tool["output_profile"]["files"][0]["additions"], 1);
            assert_eq!(tool["output_profile"]["files"][0]["deletions"], 1);
            assert_eq!(tool["output_profile"]["omitted_files"], 0);
            assert_eq!(
                tool["output_profile"],
                output_profile::project(Some(&effect))
            );
            assert_eq!(tool["clipped"], false);
            assert_eq!(tool["output"], public);
            assert!(!tool.to_string().contains("PRIVATE_"));
        }
        assert_eq!(
            historical[0]["tool"]["output"],
            live["rows"][0]["tool"]["output"]
        );
        assert_eq!(
            historical[0]["tool"]["output_profile"],
            live["rows"][0]["tool"]["output_profile"]
        );
    }
}

#[test]
fn indivisible_identity_floor_never_becomes_a_history_only_notice() {
    let mut record = saved(
        &"exact-id".repeat(1024),
        Some(profile(vec![file("exact/file", "old", "new")])),
    );
    let api::DisplayItem::Message(agent::Message::ToolResult(value)) = &mut record.item else {
        unreachable!()
    };
    let invocation = value.invocation_id.clone();
    let call = value.tool_call_id.clone();
    let rows = entry(&record);
    assert_eq!(rows[0]["kind"], "tool");
    let tool = &rows[0]["tool"];
    assert_eq!(tool["invocation_id"], json!(invocation));
    assert_eq!(tool["call_id"], call);
    assert_eq!(tool["output"], "public report");
    assert_eq!(tool["clipped"], false);
    assert_eq!(tool["output_profile"]["files"][0]["path"], "exact/file");
    assert_eq!(
        tool["output_profile"]["files"][0]["hunks"][0]["lines"][0]["content"],
        "old"
    );
    assert_eq!(
        tool["output_profile"]["files"][0]["hunks"][0]["lines"][1]["content"],
        "new"
    );
    assert_eq!(tool["output_profile"]["files"][0]["additions"], 1);
    assert_eq!(tool["output_profile"]["files"][0]["unavailable"], false);
    assert_eq!(tool["output_profile"]["truncated"], false);
    assert_eq!(tool["output_profile"]["omitted_files"], 0);
}
