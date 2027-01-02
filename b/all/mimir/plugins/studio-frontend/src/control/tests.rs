// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::*;
use std::time::Duration;

fn event(value: observed::Event, sequence: u64) -> api::ViewEvent {
    api::ViewEvent {
        position: sequence,
        item: api::ViewItem::Observation(api::ViewObservation {
            request_id: Some("request".into()),
            child_attempt: None,
            answer: None,
            observation: observed::Observation {
                sequence,
                source: observed::Source {
                    session_id: "conversation".into(),
                    run_id: "run".into(),
                    agent_id: "root".into(),
                    parent_agent_id: None,
                    turn: Some(1),
                    model_attempt: Some(1),
                    tool_call_id: None,
                },
                event: value,
            },
        }),
    }
}
#[test]
fn effective_descriptors_arguments_aliases_and_exact_outcomes() {
    let descriptor = commands::Descriptor {
        name: "contributor.command".into(),
        aliases: vec!["alias".into()],
        description: "Contributed".into(),
        argument: commands::Argument::Optional("tail".into()),
        availability: commands::Availability::IdleOnly,
        order: 0,
    };
    let value = catalog("conversation", &[descriptor]).unwrap();
    assert_eq!(
        value["commands"][0],
        json!({"name":"contributor.command","aliases":["alias"],"description":"Contributed","argument":"tail","availability":"idle-only"})
    );
    assert_eq!(
        outcome("c", &api::CommandResult::Handled),
        json!({"conversation_id":"c","outcome":"handled"})
    );
    assert_eq!(
        outcome(
            "c",
            &api::CommandResult::Submitted("exact-native-id".into())
        )["request_id"],
        "exact-native-id"
    );
    let display = outcome("c", &api::CommandResult::Display("🦀".repeat(MAX_TEXT)));
    assert_eq!(display["outcome"], "display");
    assert_eq!(display["clipped"], true);
    assert!(display["text"].as_str().unwrap().len() <= MAX_TEXT);
}

#[test]
fn descriptor_bound_does_not_silently_drop_effective_commands() {
    let d = commands::Descriptor {
        name: "name".into(),
        aliases: vec![],
        description: "🦀".repeat(1024),
        argument: commands::Argument::None,
        availability: commands::Availability::Any,
        order: 0,
    };
    let value = catalog("c", std::slice::from_ref(&d)).unwrap();
    assert_eq!(value["commands"][0]["argument"], Value::Null);
    assert_eq!(value["clipped"], true);
    assert_eq!(
        catalog("c", &vec![d; MAX_COMMANDS + 1]).unwrap_err().code,
        "limit"
    );
}
#[test]
fn numeric_usage_preserves_confirmed_estimated_and_omits_provider_data() {
    let mut diagnostics = Diagnostics::default();
    assert_eq!(diagnostics.usage()["prompt_tokens"], Value::Null);
    let value: observed::ContextSnapshot = serde_json::from_value(json!({"turn":1,"message_count":4,"used_prompt_tokens":100,"confirmed_prompt_tokens":90,"estimated_tail_tokens":10,"provider_confirmed":true,"system_prompt_tokens":20,"tool_definitions_tokens":30,"conversation_history_tokens":40,"tool_results_tokens":5,"attachments_tokens":5,"context_window":1000,"tool_result_chars":20,"tool_results_by_tool":[{"tool_name":"PRIVATE","count":1,"chars":20}]})).unwrap();
    assert!(diagnostics.event(
        &event(observed::Event::ContextSnapshot(value), 1),
        Instant::now(),
        0
    ));
    assert_eq!(
        diagnostics.usage()["prompt_tokens"]["provider_confirmed"],
        true
    );
    assert_eq!(
        diagnostics.usage()["prompt_tokens"]["estimated_tail_tokens"],
        10
    );
    assert_eq!(diagnostics.usage()["context_window"], 1000);
    let usage = agent::Usage {
        input_tokens: 9,
        output_tokens: 8,
        reasoning_tokens: 7,
        cache_read_tokens: 6,
        cache_write_tokens: 5,
        total_tokens: 35,
        provider_usage: mimir_plugin_sdk::json::encode(json!({"secret":"PRIVATE"})),
    };
    diagnostics.event(
        &event(
            observed::Event::CumulativeUsage(observed::CumulativeUsage {
                request: usage.clone(),
                cumulative: usage,
            }),
            2,
        ),
        Instant::now(),
        0,
    );
    assert_eq!(
        diagnostics.usage()["request_usage"],
        json!({"input_tokens":9,"output_tokens":8})
    );
    assert!(!diagnostics.usage().to_string().contains("PRIVATE"));
}
#[test]
fn compression_phase_is_not_terminal_cleanup_and_failure_details_are_private() {
    let mut diagnostics = Diagnostics::default();
    diagnostics.compression_started("exact-compression");
    diagnostics.event(
        &event(
            observed::Event::HistoryCheckpoint(observed::Checkpoint {
                trigger: "manual".into(),
                phase: "applied".into(),
                reason: Some("PRIVATE_CONTEXT".into()),
                duration_ms: Some(42),
                execution: None,
            }),
            1,
        ),
        Instant::now(),
        0,
    );
    assert_eq!(
        diagnostics.compression().as_ref().unwrap()["phase"],
        "applied"
    );
    assert_eq!(
        diagnostics.compression().as_ref().unwrap()["status"],
        "running"
    );
    let completed: api::Completion = serde_json::from_value(json!({"request_id":"exact-compression","stop_reason":"error","error":"Bearer PRIVATE_CREDENTIAL"})).unwrap();
    diagnostics.event(
        &api::ViewEvent {
            position: 2,
            item: api::ViewItem::Completed(completed),
        },
        Instant::now(),
        0,
    );
    assert_eq!(
        diagnostics.compression().as_ref().unwrap()["status"],
        "failed"
    );
    assert!(
        !json!(diagnostics.compression())
            .to_string()
            .contains("PRIVATE")
    );
}
#[test]
fn children_cannot_replace_root_usage() {
    let mut diagnostics = Diagnostics::default();
    let mut value = execution_started(1, 0);
    let api::ViewItem::Observation(observation) = &mut value.item else {
        unreachable!()
    };
    observation.child_attempt = Some(1);
    assert!(!diagnostics.event(&value, Instant::now(), 1_000));
    assert_eq!(diagnostics.usage()["execution"], Value::Null);
}

#[test]
fn receipts_reconcile_lost_replies_without_replaying() {
    let mut receipts = Receipts::default();
    assert_eq!(
        receipts.read("c", "lost-process").unwrap_err().code,
        "not_found"
    );
    receipts.reserve("operation").unwrap();
    assert_eq!(
        receipts.read("c", "operation").unwrap()["status"],
        "pending"
    );
    assert_eq!(receipts.reserve("operation").unwrap_err().code, "conflict");
    let result = json!({"conversation_id":"c","operation_id":"operation","outcome":"submitted","request_id":"exact"});
    receipts.settle("operation", &Ok(result.clone()));
    let receipt = receipts.read("c", "operation").unwrap();
    assert_eq!(receipt["status"], "completed");
    assert_eq!(receipt["result"], result);
    assert_eq!(receipts.reserve("operation").unwrap_err().code, "conflict");
    receipts.reserve("failed").unwrap();
    receipts.settle(
        "failed",
        &Err(Error::new("busy", "Native conversation is busy.")),
    );
    assert_eq!(
        receipts.read("c", "failed").unwrap()["error"]["code"],
        "busy"
    );
}

#[test]
fn settled_receipts_are_freed_oldest_first_and_pending_ones_are_kept() {
    let mut receipts = Receipts::default();
    receipts.reserve("held").unwrap();
    let commands = 3 * SETTLED_RECEIPTS;
    for i in 0..commands {
        let operation = format!("command-{i}");
        receipts.reserve(&operation).unwrap();
        receipts.settle(&operation, &Ok(json!({"operation_id":operation})));
    }
    assert_eq!(receipts.read("c", "held").unwrap()["status"], "pending");
    assert_eq!(receipts.reserve("held").unwrap_err().code, "conflict");
    let first_kept = commands - SETTLED_RECEIPTS;
    for i in first_kept..commands {
        let operation = format!("command-{i}");
        assert_eq!(
            receipts.read("c", &operation).unwrap()["result"]["operation_id"],
            operation
        );
        assert_eq!(receipts.reserve(&operation).unwrap_err().code, "conflict");
    }
    let freed = format!("command-{}", first_kept - 1);
    assert_eq!(receipts.read("c", &freed).unwrap_err().code, "not_found");
    receipts.settle("held", &Ok(json!({"operation_id":"held"})));
    assert_eq!(receipts.read("c", "held").unwrap()["status"], "completed");
    assert_eq!(
        receipts
            .read("c", &format!("command-{first_kept}"))
            .unwrap_err()
            .code,
        "not_found"
    );
}

fn execution_started(sequence: u64, elapsed_ms: u64) -> api::ViewEvent {
    event(
        observed::Event::ExecutionStarted(observed::ExecutionSnapshot {
            elapsed_ms,
            remaining_ms: None,
            hard_deadline_reached: false,
            model_calls: 0,
            tool_calls: 0,
            budget_source: observed::ExecutionBudgetSource::InteractiveUnbounded,
            finalization_reserve_active: false,
        }),
        sequence,
    )
}

#[test]
fn usage_reports_execution_start_duration_and_last_response_generation() {
    let mut diagnostics = Diagnostics::default();
    let start = Instant::now();
    assert!(diagnostics.event(&execution_started(1, 250), start, 10_000));
    assert_eq!(
        diagnostics.usage()["execution"],
        json!({"started_at_ms":9_750,"duration_ms":null})
    );
    let responding = |sequence| {
        event(
            observed::Event::ModelResponseStarted(observed::ModelResponseStarted {
                turn: 1,
                model: "model".into(),
            }),
            sequence,
        )
    };
    assert!(!diagnostics.event(&responding(2), start + Duration::from_secs(1), 11_000));
    let usage = agent::Usage {
        input_tokens: 50,
        output_tokens: 400,
        reasoning_tokens: 0,
        cache_read_tokens: 0,
        cache_write_tokens: 0,
        total_tokens: 450,
        provider_usage: mimir_plugin_sdk::json::encode(Value::Null),
    };
    let completed = |usage: agent::Usage, sequence| {
        event(
            observed::Event::TurnCompleted(observed::TurnCompleted {
                turn: 1,
                stop_reason: "end_turn".into(),
                usage,
            }),
            sequence,
        )
    };
    let unreported = agent::Usage {
        output_tokens: 0,
        ..usage.clone()
    };
    assert!(diagnostics.event(
        &completed(unreported, 3),
        start + Duration::from_secs(5),
        15_000
    ));
    assert_eq!(
        diagnostics.usage()["last_response"],
        Value::Null,
        "no rate without output"
    );
    diagnostics.event(&responding(4), start + Duration::from_secs(1), 11_000);
    assert!(diagnostics.event(&completed(usage, 5), start + Duration::from_secs(5), 15_000));
    assert_eq!(
        diagnostics.usage()["last_response"],
        json!({"output_tokens":400,"duration_ms":4_000})
    );
    let finished: observed::ExecutionSummary = serde_json::from_value(json!({"budget_source":"interactive_unbounded",
        "budget_limit_ms":null,"started_at":"2026-12-09T10:00:00Z","deadline_at":null,"consumed_ms":5_400,
        "terminal_cause":"completed","model_calls":1,"tool_calls":0}))
    .unwrap();
    assert!(diagnostics.event(
        &event(observed::Event::ExecutionFinished(finished), 6),
        start,
        0
    ));
    assert_eq!(
        diagnostics.usage()["execution"],
        json!({"started_at_ms":9_750,"duration_ms":5_400})
    );
    let accepted = event(
        observed::Event::InputAccepted(observed::InputAccepted {
            text: "next".into(),
        }),
        7,
    );
    assert!(diagnostics.event(&accepted, start, 20_000));
    assert_eq!(diagnostics.usage()["execution"], Value::Null);
    assert_eq!(diagnostics.usage()["last_response"], Value::Null);
}
