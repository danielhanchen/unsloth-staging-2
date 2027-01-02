// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::*;

fn info(attempt: u32) -> api::ChildInfo {
    serde_json::from_value(json!({
        "handle":"agent-exact","attempt":attempt,"profile":"general","description":"Inspect parser",
        "model":"offline","status":"running","background":true,"spawned_by":"invocation",
        "completion_pending":false,"can_modify_workspace":false,"ended_by":null,
        "cut":{"journal":{"child":"agent-exact"},"leaf":"child-leaf"},
        "presentation":{"attempt":attempt,"agent_id":"agent-exact","agent":"general","model":"offline",
            "description":"Inspect parser","status":"running","continued":attempt>1,"background":true,
            "turns":1,"timeout_ms":null,"remaining_ms":null,"phase":"working","tool_uses":0,
            "tokens":0,"context_percent":null,"compactions":0,"elapsed_ms":0}
    })).unwrap()
}
fn child_live(attempt: u32, text: &str, position: u64) -> api::ViewEvent {
    child_observation(
        attempt,
        observed::Event::TextDelta(observed::IndexedValue {
            index: 0,
            value: text.into(),
        }),
        position,
    )
}
fn child_observation(attempt: u32, event: observed::Event, position: u64) -> api::ViewEvent {
    let mut event = tests::live(event, position);
    if let api::ViewItem::Observation(value) = &mut event.item {
        value.child_attempt = Some(attempt);
        value.observation.source.agent_id = "agent-exact".into();
        value.observation.source.parent_agent_id = Some("root".into());
    }
    event
}
#[test]
fn atomic_start_reset_child_updates_and_checkpoints_keep_exact_attempts() {
    let mut projection = Projection::default();
    let start = api::ViewStart {
        activity: vec![],
        state: tests::native_state(),
        children: vec![api::ViewChild::Child(info(1))],
        root: api::ViewCheckpoint {
            cut: api::JournalCut {
                journal: api::JournalRef::Root,
                leaf: None,
            },
            live_invocations: vec![],
        },
    };
    let public = projection
        .event(&api::ViewEvent {
            position: 1,
            item: api::ViewItem::Start(start.clone()),
        })
        .unwrap();
    assert_eq!(public["children"][0]["handle"], "agent-exact");
    assert_eq!(public["children"][0]["attempt"], 1);
    assert_eq!(public["children"][0]["cut"]["leaf"], "child-leaf");
    assert_eq!(public["children"][0]["can_modify_workspace"], false);
    let earlier = projection.event(&child_live(1, "old result", 2)).unwrap();
    assert_eq!(
        earlier["child"],
        json!({"handle":"agent-exact","attempt":1})
    );
    let root = projection
        .event(&tests::live(
            observed::Event::TextDelta(observed::IndexedValue {
                index: 0,
                value: "root".into(),
            }),
            3,
        ))
        .unwrap();
    assert!(root.get("child").is_none());
    projection.event(&api::ViewEvent {
        position: 4,
        item: api::ViewItem::Child(api::ViewChild::Child(info(2))),
    });
    let later = projection.event(&child_live(2, "new result", 5)).unwrap();
    assert_eq!(later["child"]["attempt"], 2);
    assert_eq!(later["delta"], "new result");
    assert_eq!(later["offset"], 0);
    assert_ne!(earlier["row"]["id"], later["row"]["id"]);
    assert_eq!(earlier["delta"], "old result");
    let checkpoint = projection
        .event(&api::ViewEvent {
            position: 6,
            item: api::ViewItem::Checkpoint(api::ViewCheckpoint {
                cut: info(2).cut.unwrap(),
                live_invocations: vec![],
            }),
        })
        .unwrap();
    assert_eq!(checkpoint["child"], later["child"]);
    assert!(
        projection.blocks.keys().any(|key| key.starts_with("root:")),
        "child checkpoint cannot erase root provisional content"
    );
    let reset = projection
        .event(&api::ViewEvent {
            position: 7,
            item: api::ViewItem::Reset(start),
        })
        .unwrap();
    assert_eq!(reset["type"], "reset");
    assert_eq!(
        reset["children"][0]["attempt"], 1,
        "branch reset rebuilds native capture rather than merging future attempts"
    );
}
#[test]
fn oversized_details_and_exact_historical_outcomes_are_bounded_not_retargeted() {
    let mut child_info = info(2);
    child_info.description = "🦀".repeat(MAX_TEXT);
    assert_eq!(
        child(&api::ViewChild::Child(child_info.clone()))["clipped"],
        true
    );
    let header = api::ViewChild::Oversized(api::ChildHeader {
        handle: "agent-exact".into(),
        attempt: 1,
        status: presentation::SubagentRunStatus::Completed,
        completion_pending: true,
        cut: info(1).cut,
        bytes: 9999999,
    });
    let public = child(&header);
    assert_eq!(public["oversized"], true);
    assert_eq!(public["completion_pending"], true);
    assert_eq!(public["attempt"], 1);
    let outcome: api::ChildOutcome = serde_json::from_value(json!({
        "handle":"agent-exact","attempt":1,"status":"failed","result":"🦀".repeat(MAX_TEXT),"error":"PRIVATE_PROVIDER_BODY",
        "changed_files":[],"usage":{"input_tokens":0,"output_tokens":0,"reasoning_tokens":0,"cache_read_tokens":0,"cache_write_tokens":0,
            "total_tokens":0,"provider_usage":mimir_plugin_sdk::json::encode(Value::Null)}
    })).unwrap();
    let detail = child_detail(&[child_info], Some(&outcome), "agent-exact", 1);
    assert_eq!(
        detail["child"],
        Value::Null,
        "a newer native child cannot be relabeled as old"
    );
    assert_eq!(detail["outcome"]["attempt"], 1);
    assert_eq!(detail["outcome"]["result_clipped"], true);
    assert_eq!(detail["outcome"]["error_clipped"], false);
    assert!(detail["outcome"]["error"].is_string());
    assert!(!detail.to_string().contains("PRIVATE_PROVIDER_BODY"));
    assert!(detail["outcome"]["result"].as_str().unwrap().len() <= MAX_TEXT);
    assert_eq!(
        child_detail(&[], Some(&outcome), "agent-exact", 2)["outcome"],
        Value::Null
    );
}
#[test]
fn saved_terminal_completion_is_compact_and_historical_without_invented_cut() {
    let mut run = info(1).presentation;
    run.status = presentation::SubagentRunStatus::Completed;
    let usage: agent::Usage = serde_json::from_value(json!({"input_tokens":0,"output_tokens":0,"reasoning_tokens":0,"cache_read_tokens":0,"cache_write_tokens":0,"total_tokens":0,"provider_usage":mimir_plugin_sdk::json::encode(Value::Null)})).unwrap();
    let rows = entry(&api::DisplayEntry {
        at: "2026-12-09T10:24:00.000Z".into(),
        id: "root-completion".into(),
        answer: None,
        item: api::DisplayItem::SubagentCompletions(vec![api::SubagentCompletion {
            run,
            changed_files: vec![],
            omitted_changed_files: 0,
            result_preview: "NO_ROOT_RESULT_FLOOD".repeat(1000),
            result_truncated: true,
            usage,
        }]),
    });
    assert_eq!(rows[0]["kind"], "child");
    assert_eq!(rows[0]["child"]["attempt"], 1);
    assert_eq!(rows[0]["child"]["historical"], true);
    assert_eq!(rows[0]["child"]["cut"], Value::Null);
    assert_eq!(rows[0]["child"]["completion_pending"], false);
    assert!(
        !serde_json::to_string(&rows)
            .unwrap()
            .contains("NO_ROOT_RESULT_FLOOD")
    );
    let mut style = tests::style();
    style.subagent = Some(info(1).presentation);
    let row = tool_row(
        "saved-tool",
        Some("root-tool-entry"),
        None,
        ToolIdentity {
            invocation: Some("invocation"),
            call: "call",
            name: "agent",
        },
        Some(&style),
        "saved",
        "",
        None,
    );
    assert_eq!(row["tool"]["subagent"]["attempt"], 1);
    assert_eq!(row["tool"]["subagent"]["historical"], true);
}

#[test]
fn oversized_completion_batch_keeps_historical_inspector_targets() {
    let mut run = info(1).presentation;
    run.status = presentation::SubagentRunStatus::Completed;
    run.agent = "a".repeat(512);
    run.description = "d".repeat(512);
    run.model = Some("m".repeat(512));
    let usage: agent::Usage = serde_json::from_value(json!({"input_tokens":0,"output_tokens":0,"reasoning_tokens":0,"cache_read_tokens":0,"cache_write_tokens":0,"total_tokens":0,"provider_usage":mimir_plugin_sdk::json::encode(Value::Null)})).unwrap();
    let completions = (1..=4)
        .map(|attempt| {
            let mut run = run.clone();
            run.attempt = Some(attempt);
            api::SubagentCompletion {
                run,
                changed_files: vec![],
                omitted_changed_files: 0,
                result_preview: String::new(),
                result_truncated: false,
                usage: usage.clone(),
            }
        })
        .collect();
    let rows = entry(&api::DisplayEntry {
        at: "2026-12-09T10:24:00.000Z".into(),
        id: "batch".into(),
        answer: None,
        item: api::DisplayItem::SubagentCompletions(completions),
    });
    assert_eq!(rows.len(), 4);
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(row["kind"], "child");
        assert_eq!(row["child"]["attempt"], index + 1);
        assert_eq!(row["child"]["presentation"]["agent"], "a".repeat(512));
        assert_eq!(row["child"]["presentation"]["description"], "d".repeat(512));
        assert_eq!(row["child"]["presentation"]["model"], "m".repeat(512));
        assert_eq!(row["child"]["presentation"]["clipped"], false);
    }
}

#[test]
fn child_items_carry_the_native_activity_line() {
    let mut running = info(1);
    assert_eq!(
        child(&api::ViewChild::Child(running.clone()))["activity"],
        Value::Null
    );
    running.activity = Some("Run tests".into());
    assert_eq!(
        child(&api::ViewChild::Child(running.clone()))["activity"],
        "Run tests"
    );
    running.activity = Some("é".repeat(400));
    let clipped = child(&api::ViewChild::Child(running));
    assert_eq!(clipped["activity"].as_str().unwrap().len(), 512);
    assert_eq!(clipped["clipped"], true);
}

#[test]
fn failed_attempt_activity_never_publishes_the_runtime_diagnostic() {
    let mut failed = info(2);
    failed.status = presentation::SubagentRunStatus::Failed;
    failed.presentation.status = failed.status;
    failed.activity = Some("PRIVATE_PROVIDER_BODY".into());
    let detail = child_detail(std::slice::from_ref(&failed), None, "agent-exact", 2);
    let event = Projection::default()
        .event(&api::ViewEvent {
            position: 2,
            item: api::ViewItem::Child(api::ViewChild::Child(failed)),
        })
        .unwrap();
    for payload in [detail, event] {
        assert_eq!(payload["child"]["status"], "failed");
        assert_eq!(payload["child"]["activity"], Value::Null);
        assert!(!payload.to_string().contains("PRIVATE_PROVIDER_BODY"));
    }
}

#[test]
fn a_child_item_says_who_or_what_ended_the_attempt() {
    let mut projection = Projection::default();
    let mut item = |status: &str, ended_by: Option<api::ChildEnd>| {
        let mut info = info(1);
        info.status = serde_json::from_value(json!(status)).unwrap();
        info.ended_by = ended_by;
        let event = projection
            .event(&api::ViewEvent {
                position: 1,
                item: api::ViewItem::Child(api::ViewChild::Child(info)),
            })
            .unwrap();
        event["child"].clone()
    };
    assert_eq!(item("running", None)["ended_by"], Value::Null);
    assert_eq!(item("completed", None)["ended_by"], Value::Null);
    assert_eq!(
        item("stopped", Some(api::ChildEnd::User))["ended_by"],
        json!({"kind":"user","message":null})
    );
    assert_eq!(
        item("stopped", Some(api::ChildEnd::Parent))["ended_by"],
        json!({"kind":"parent","message":null})
    );
    let failed = item(
        "failed",
        Some(api::ChildEnd::Failure("PRIVATE_PROVIDER_BODY".into())),
    );
    assert_eq!(failed["ended_by"], json!({"kind":"failure","message":null}));
    assert!(!failed.to_string().contains("PRIVATE_PROVIDER_BODY"));
}

#[test]
fn child_detail_reads_why_the_current_attempt_ended() {
    let mut stopped = info(1);
    stopped.status = presentation::SubagentRunStatus::Stopped;
    stopped.ended_by = Some(api::ChildEnd::User);
    assert_eq!(
        child_detail(&[stopped], None, "agent-exact", 1)["child"]["ended_by"],
        json!({"kind":"user","message":null})
    );
}

#[test]
fn only_the_root_run_error_leaves_the_fixed_notice() {
    let mut projection = Projection::default();
    let error = || {
        observed::Event::RunError(observed::RunError {
            message: "cancelled".into(),
        })
    };
    let root = projection.event(&tests::live(error(), 1)).unwrap();
    assert_eq!(
        root["rows"][0]["text"],
        "Mimir reported a runtime interruption. Awaiting terminal cleanup."
    );
    assert_eq!(projection.event(&child_observation(1, error(), 2)), None);
}
