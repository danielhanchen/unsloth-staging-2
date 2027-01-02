// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::*;
use mimir_plugin_sdk::public_rows::message;

#[path = "question_tests.rs"]
mod questions;

pub(super) fn style() -> presentation::ToolPresentation {
    serde_json::from_value(json!({"title":"Execute","running_title":"Writing file","display_kind":"shell","summary":null,
        "locations":[],"result_state":"normal","preview":"full","subagent":null,"semantic_content":"report_markdown",
        "quiet":true,"group":{"key":"changes","label":"Writes","item":"file"}})).unwrap()
}
#[test]
fn a_finished_row_says_how_its_call_ended() {
    for (outcome, status, expected) in outcomes() {
        let event = observed::Event::ToolFinished(observed::ToolFinished {
            name: "shell".into(),
            id: "call".into(),
            invocation_id: "invocation".into(),
            input_json: "{}".into(),
            output: "output".into(),
            model_output: "PRIVATE_MODEL".into(),
            outcome,
            details_json: "PRIVATE_DETAILS".into(),
            output_profile: observed::ToolOutputProfile::Generic,
            presentation: style(),
            display_content: vec![],
            duration_ms: 1,
        });
        let public = Projection::default().event(&live(event, 1)).unwrap();
        let tool = &public["rows"][0]["tool"];
        assert_eq!(tool["status"], status);
        assert_eq!(tool["outcome"], expected);
    }
}

#[test]
fn catalog_serialization_preserves_native_identity_mapping_defaults_and_offered_levels() {
    let model = api::ModelChoice {
        preserve_thinking: None,
        id: "provider-local/alias".into(),
        name: "Same label".into(),
        api_model: "vendor/model".into(),
        context_window: Some(32768),
        max_output_tokens: None,
        supports_images: true,
        default_reasoning: Some("high".into()),
        reasoning: api::ReasoningControl::Levels(vec!["low".into(), "high".into()]),
    };
    assert_eq!(
        serde_json::to_value(&model).unwrap(),
        json!({
            "id":"provider-local/alias", "name":"Same label", "api_model":"vendor/model",
            "context_window":32768, "max_output_tokens":null, "supports_images":true,
            "default_reasoning":"high", "preserve_thinking":null, "reasoning":{"levels":["low","high"]}
        })
    );
    let plain = api::ModelChoice {
        default_reasoning: None,
        reasoning: api::ReasoningControl::Unsupported,
        ..model
    };
    let value = serde_json::to_value(&plain).unwrap();
    assert_eq!(value["default_reasoning"], Value::Null);
    assert_eq!(value["reasoning"], json!("unsupported"));
}

pub(super) fn native_state() -> api::ViewState {
    serde_json::from_value(json!({
        "info":{"id":"conversation","cwd":"/project","title":null,"live":true},
        "configuration":{"provider":"external","model":"next","reasoning":null,"mode":"build"},
        "running_configuration":{"provider":"external","model":"model","reasoning":"high","mode":"build"},
        "active_request":"request",
        "requests":[{"id":"request","status":"running","submission_key":"submission"}],
        "plan":{"id":"plan","name":"Public Plan","path":"/project/plan.md","markdown":"# Public Plan\nKeep exact content.","status":"completed","version":2,"fingerprint":"a".repeat(64),"sections":[],"stages":[],"action_disabled_reason":"plan_finished"},
        "goal":null,"goal_controls":{"revision":"native-controls","actions":[]},"user_requests":[]
    }))
    .unwrap()
}
#[test]
fn execution_preparation_projects_exact_native_request_and_retry_state() {
    let mut native = native_state();
    native.execution_preparation = Some(api::ExecutionPreparation {
        request_id: "protected-request".into(),
        configuration: api::Configuration {
            preserve_thinking: None,
            provider: Some("studio-local".into()),
            model: Some("opaque-id".into()),
            reasoning: None,
            mode: api::Mode::Build,
        },
        phase: api::ExecutionPreparationPhase::CleanupPending,
        error_code: Some("local_model_cleanup_pending".into()),
        message: Some("Retry cleanup before another request.".into()),
        retryable: true,
    });
    let public = state(&native);
    assert_eq!(
        public["execution_preparation"]["request_id"],
        "protected-request"
    );
    assert_eq!(
        public["execution_preparation"]["configuration"]["model"],
        "opaque-id"
    );
    assert_eq!(public["execution_preparation"]["phase"], "cleanup_pending");
    assert_eq!(public["execution_preparation"]["retryable"], true);
    assert_eq!(
        public["execution_preparation"].as_object().unwrap().len(),
        6
    );
}

#[test]
fn unavailable_selection_projection_retains_exact_choice_and_running_model() {
    let mut native = native_state();
    native.selection_unavailable =
        Some("Selected identity is absent from inventory; retry or replace explicitly.".into());
    let public = state(&native);
    assert_eq!(public["configuration"]["provider"], "external");
    assert_eq!(public["configuration"]["model"], "next");
    assert_eq!(public["running_configuration"]["model"], "model");
    assert_eq!(
        public["selection_unavailable"],
        native.selection_unavailable.unwrap()
    );
    assert_eq!(public["active_request"], "request");
}

#[test]
fn native_goal_lifecycle_and_reviewed_evidence_are_not_inferred_from_turns() {
    let mut native = native_state();
    native.goal = Some(serde_json::from_value(json!({
        "id":"goal-1","revision":8,"objective":"Export CSV","done_when":[{"text":"CSV exported","evidence":"3 rows"}],"max_rounds":null,
        "phase":"complete","cause":"review_accepted","reason":null,"review_gap":null,
        "rounds":3,"started_at":"2026-10-13T05:00:00Z","alternative":null,"accepted_alternatives":[],
        "completion":{"checklist":[{"requirement":"CSV exported","evidence":"shell test observed header and 3 rows"}],"limitations":null,"completed_at":"2026-10-13T05:10:00Z"}
    })).unwrap());
    native.goal_controls =
        serde_json::from_value(json!({"revision":"opaque-owner-state","actions":[
            {"action":"start","admitted":false,"reason":"A request is active or stopping"},
            {"action":"clear","admitted":true,"reason":null}
        ]}))
        .unwrap();
    let projected = state(&native);
    assert_eq!(projected["goal"]["objective"], "Export CSV");
    assert_eq!(projected["goal"]["done_when"][0]["evidence"], "3 rows");
    assert_eq!(projected["goal"]["revision"], 8);
    assert_eq!(
        projected["goal"]["completion"]["checklist"][0]["requirement"],
        "CSV exported"
    );
    assert_eq!(projected["goal_controls"]["revision"], "opaque-owner-state");
    assert_eq!(projected["goal_controls"]["actions"][0]["admitted"], false);
    assert!(
        projected.get("goal_checklist").is_none(),
        "work-status is not another goal store"
    );
    native.goal.as_mut().unwrap().completion = None;
    native.goal.as_mut().unwrap().phase = api::GoalPhase::Paused;
    native.goal.as_mut().unwrap().cause = api::GoalCause::Restart;
    let reopened = state(&native);
    assert_eq!(reopened["goal"]["phase"], "paused");
    assert_eq!(reopened["goal"]["cause"], "restart");
    assert!(reopened["goal"]["completion"].is_null());
    let paused = native.goal.as_mut().unwrap();
    paused.cause = api::GoalCause::RuntimeFailure;
    paused.reason = Some("PRIVATE_PROVIDER_BODY".into());
    let saved = api::DisplayEntry {
        at: "2026-10-13T05:04:00.000Z".into(),
        answer: None,
        id: "paused".into(),
        item: api::DisplayItem::GoalEvent(api::GoalEvent {
            kind: api::GoalEventKind::Paused,
            newly_met: vec![],
            goal: paused.clone(),
        }),
    };
    assert!(!state(&native).to_string().contains("PRIVATE_PROVIDER_BODY"));
    assert!(
        !json!(entry(&saved))
            .to_string()
            .contains("PRIVATE_PROVIDER_BODY")
    );
}

#[test]
fn oversized_goal_display_fits_frames_without_changing_native_admission_or_completion() {
    let mut native = native_state();
    let escaped = "\u{1}".repeat(crate::protocol::MAX_FRAME / 18);
    let mut checklist = (0..1000)
        .map(|_| json!({"requirement":"delivered","evidence":"observed"}))
        .collect::<Vec<_>>();
    checklist[0]["evidence"] = json!(escaped);
    native.goal = Some(serde_json::from_value(json!({
        "id":"goal-exact","revision":42,"objective":"🦀".repeat(100_000),"done_when":[],"max_rounds":5,
        "phase":"complete","cause":"review_accepted",
        "reason":escaped,"review_gap":escaped,"rounds":3,"started_at":"2026-10-13T05:00:00Z","alternative":null,"accepted_alternatives":[],
        "completion":{"checklist":checklist,"limitations":escaped,"completed_at":"2026-10-13T05:10:00Z"}
    })).unwrap());
    let raw = serde_json::to_value(&native).unwrap();
    assert!(
        crate::protocol::encode(&raw).is_err(),
        "raw native evidence exceeds MAX_FRAME"
    );
    let shown = state(&native);
    assert_eq!(shown["goal_controls"], raw["goal_controls"]);
    for field in ["id", "revision", "phase", "cause", "rounds", "started_at"] {
        assert_eq!(shown["goal"][field], raw["goal"][field]);
    }
    assert_eq!(shown["goal"]["display_clipped"], true);
    assert_eq!(
        shown["goal"]["completion"]["omitted_checklist_entries"],
        872
    );
    assert_eq!(
        shown["goal"]["completion"]["completed_at"],
        raw["goal"]["completion"]["completed_at"]
    );
    assert_eq!(shown["goal"]["objective"], "🦀".repeat(MAX_TEXT / 4));
    for kind in ["start", "reset", "state"] {
        let frame =
            json!({"subscription":"view-1","position":42,"event":{"type":kind,"state":shown}});
        assert!(crate::protocol::encode(&frame).is_ok());
    }
    assert!(crate::protocol::encode(&json!({"id":42,"result":shown})).is_ok());
    assert_eq!(
        native
            .goal
            .as_ref()
            .unwrap()
            .completion
            .as_ref()
            .unwrap()
            .checklist
            .len(),
        1000
    );
}

pub(super) fn live(event: observed::Event, position: u64) -> api::ViewEvent {
    api::ViewEvent {
        position,
        item: api::ViewItem::Observation(api::ViewObservation {
            answer: None,
            request_id: Some("request".into()),
            child_attempt: None,
            observation: observed::Observation {
                sequence: position,
                source: observed::Source {
                    session_id: "conversation".into(),
                    run_id: "run".into(),
                    agent_id: "root".into(),
                    parent_agent_id: None,
                    turn: Some(1),
                    model_attempt: Some(1),
                    tool_call_id: None,
                },
                event,
            },
        }),
    }
}
#[test]
fn saved_user_image_count_comes_only_from_native_public_blocks() {
    let user = agent::Message::User(agent::UserMessage {
        content: agent::MessageContent::Blocks(vec![
            agent::ContentBlock::DisplayText("inspect @org.first:review [Image #1]".into()),
            agent::ContentBlock::ModelContext("PRIVATE_SKILL_CONTEXT".into()),
            agent::ContentBlock::Image(presentation::ImageSource {
                source_type: "base64".into(),
                media_type: Some("image/png".into()),
                data: Some("PRIVATE_IMAGE_BYTES".into()),
                url: None,
                detail: None,
            }),
        ]),
        details: mimir_plugin_sdk::json::encode(json!({"private_skill_ids":["PRIVATE_SKILL_ID"]})),
    });
    let rows = message("entry-user", Some("entry-user"), None, &user);
    assert_eq!(rows[0]["image_count"], 1);
    assert!(!rows[0].to_string().contains("PRIVATE_"));
    assert!(rows[0].get("skills").is_none());
    assert!(rows[0].get("skill_mentions").is_none());
    let literal = agent::Message::User(agent::UserMessage {
        content: agent::MessageContent::Text("[Image #1] @review is literal text".into()),
        details: mimir_plugin_sdk::json::encode(Value::Null),
    });
    assert_eq!(
        message("literal", None, None, &literal)[0]["image_count"],
        0
    );
    let mut projection = Projection::default();
    let live = projection
        .event(&live(
            observed::Event::InputAccepted(observed::InputAccepted {
                text: "[Image #1] @review".into(),
            }),
            1,
        ))
        .unwrap();
    assert!(
        live["rows"][0].get("image_count").is_none(),
        "text-only admission observations cannot certify image metadata"
    );
}

#[test]
fn atomic_cut_reset_and_submission_identity_are_retained_without_private_state() {
    let mut projection = Projection::default();
    for reset in [false, true] {
        let start = api::ViewStart {
            activity: vec![],
            state: native_state(),
            children: vec![],
            root: api::ViewCheckpoint {
                cut: api::JournalCut {
                    journal: api::JournalRef::Root,
                    leaf: Some("leaf".into()),
                },
                live_invocations: vec!["invocation".into()],
            },
        };
        let public = projection
            .event(&api::ViewEvent {
                position: 7,
                item: if reset {
                    api::ViewItem::Reset(start)
                } else {
                    api::ViewItem::Start(start)
                },
            })
            .unwrap();
        assert_eq!(public["root"]["cut"]["leaf"], "leaf");
        assert_eq!(public["root"]["live_invocations"], json!(["invocation"]));
        assert_eq!(public["activity"], json!([]));
        assert_eq!(public["state"]["configuration"]["model"], "next");
        assert_eq!(public["state"]["running_configuration"]["model"], "model");
        assert_eq!(
            public["state"]["requests"][0]["submission_key"],
            "submission"
        );
        assert!(!public.to_string().contains("PRIVATE_"));
        assert_eq!(public["children"], json!([]));
        assert_eq!(public["state"]["plan"]["name"], "Public Plan");
        assert_eq!(public["state"]["plan"]["version"], 2);
        assert_eq!(
            public["state"]["plan"]["revision"],
            format!("completed:{}", "a".repeat(64))
        );
        assert_eq!(public["state"]["action_disabled_reason"], "busy");
        assert_eq!(
            public["state"]["plan"]["action_disabled_reason"],
            "plan_finished"
        );
    }
}
#[test]
fn streaming_text_is_a_complete_utf8_delta_and_checkpoint_releases_offsets() {
    let mut projection = Projection::default();
    let first = projection
        .event(&live(
            observed::Event::TextDelta(observed::IndexedValue {
                index: 0,
                value: "Hello ".into(),
            }),
            1,
        ))
        .unwrap();
    let second = projection
        .event(&live(
            observed::Event::TextDelta(observed::IndexedValue {
                index: 0,
                value: "世界".into(),
            }),
            2,
        ))
        .unwrap();
    assert_eq!(first["type"], "text_delta");
    assert_eq!(first["row"]["kind"], "assistant");
    assert_eq!(first["row"]["id"], second["row"]["id"]);
    assert_eq!(first["offset"], 0);
    assert_eq!(first["delta"], "Hello ");
    assert_eq!(second["offset"], 6);
    assert_eq!(second["delta"], "世界");
    let complete = projection
        .event(&live(
            observed::Event::TextDelta(observed::IndexedValue {
                index: 0,
                value: "🦀".repeat(MAX_TEXT),
            }),
            3,
        ))
        .unwrap();
    assert_eq!(complete["delta"], "🦀".repeat(MAX_TEXT));
    assert_eq!(complete["offset"], "Hello 世界".len());
    assert_eq!(complete["row"], first["row"]);
    assert!(complete.get("rows").is_none());
    let checkpoint = api::ViewCheckpoint {
        cut: api::JournalCut {
            journal: api::JournalRef::Root,
            leaf: Some("leaf".into()),
        },
        live_invocations: vec!["running".into()],
    };
    let public = projection
        .event(&api::ViewEvent {
            position: 4,
            item: api::ViewItem::Checkpoint(checkpoint),
        })
        .unwrap();
    assert_eq!(public["live_invocations"], json!(["running"]));
    assert!(projection.blocks.is_empty());
}
#[test]
fn public_content_order_binary_metadata_and_no_model_fallback() {
    let content = vec![
        presentation::DisplayContent::Text("public".into()),
        presentation::DisplayContent::ResourceText(presentation::DisplayResourceText {
            uri: "file:///readme".into(),
            mime_type: None,
            text: "resource text".into(),
        }),
        presentation::DisplayContent::ResourceLink(presentation::DisplayResourceLink {
            uri: "file:///result".into(),
            name: "result".into(),
            title: None,
            description: None,
            mime_type: None,
            size: None,
        }),
        presentation::DisplayContent::Audio(presentation::DisplayAudio {
            mime_type: "audio/wav".into(),
            data: "PRIVATE_BINARY".into(),
        }),
    ];
    let public = output(&content, "PRIVATE_MODEL");
    assert_eq!(
        public,
        "public\nresource text\nresult\nfile:///result\n[Audio: audio/wav]"
    );
    assert!(!public.contains("PRIVATE_"));
    assert_eq!(output(&[], "fallback"), "fallback");
}
#[test]
fn actual_tool_result_and_identity_not_model_report_or_private_details() {
    let event = observed::Event::ToolFinished(observed::ToolFinished {
        name: "shell".into(),
        id: "call".into(),
        invocation_id: "invocation".into(),
        input_json: "PRIVATE_INPUT".into(),
        output: "PRIVATE_FALLBACK".into(),
        model_output: "PRIVATE_MODEL".into(),
        outcome: agent::ToolOutcome::Failed,
        details_json: "PRIVATE_DETAILS".into(),
        output_profile: observed::ToolOutputProfile::Generic,
        presentation: style(),
        display_content: vec![presentation::DisplayContent::Text(
            "actual public failure".into(),
        )],
        duration_ms: 1,
    });
    let public = Projection::default().event(&live(event, 1)).unwrap();
    let tool = &public["rows"][0]["tool"];
    assert_eq!(public["rows"][0]["id"], "tool:invocation");
    assert_eq!(tool["invocation_id"], "invocation");
    assert_eq!(tool["call_id"], "call");
    assert_eq!(tool["request_id"], "request");
    assert_eq!(tool["status"], "failed");
    assert_eq!(tool["output"], "actual public failure");
    assert_eq!(tool["quiet"], true);
    assert_eq!(tool["row_group"]["key"], "changes");
    assert!(!public.to_string().contains("PRIVATE_"));
}
fn outcomes() -> [(agent::ToolOutcome, &'static str, Value); 6] {
    [
        (
            agent::ToolOutcome::Completed,
            "completed",
            json!({"kind":"completed","reason":null}),
        ),
        (
            agent::ToolOutcome::Failed,
            "failed",
            json!({"kind":"failed","reason":null}),
        ),
        (
            agent::ToolOutcome::Denied(None),
            "failed",
            json!({"kind":"denied","reason":null}),
        ),
        (
            agent::ToolOutcome::Denied(Some("Use the staging database instead.".into())),
            "failed",
            json!({"kind":"denied","reason":"Use the staging database instead."}),
        ),
        (
            agent::ToolOutcome::Refused("network access is off in this mode".into()),
            "failed",
            json!({"kind":"refused","reason":"network access is off in this mode"}),
        ),
        (
            agent::ToolOutcome::Cancelled,
            "failed",
            json!({"kind":"cancelled","reason":null}),
        ),
    ]
}
#[test]
fn private_observations_and_unidentified_child_activity_are_withheld() {
    let mut projection = Projection::default();
    assert!(
        projection
            .event(&live(
                observed::Event::InputJsonDelta(observed::IndexedValue {
                    index: 0,
                    value: "PRIVATE_INPUT".into()
                }),
                1
            ))
            .is_none()
    );
    assert!(
        projection
            .event(&live(
                observed::Event::ToolOutputDelta(observed::ToolOutput {
                    tool_call_id: "call".into(),
                    output_stream: "stdout".into(),
                    bytes: b"PRIVATE_UNCOMMITTED".to_vec()
                }),
                2
            ))
            .is_none()
    );
    let mut child = live(
        observed::Event::InputAccepted(observed::InputAccepted {
            text: "PRIVATE_CHILD_PROMPT".into(),
        }),
        3,
    );
    if let api::ViewItem::Observation(value) = &mut child.item {
        value.child_attempt = Some(1);
    }
    assert!(projection.event(&child).is_none());
}
#[test]
fn terminal_failure_is_truthful_and_diagnostics_are_static() {
    let mut projection = Projection::default();
    for (reason, error, failed) in [
        ("cancelled", None, false),
        ("cancelled", Some("PRIVATE_CLEANUP"), true),
        ("error", None, true),
        (
            "error",
            Some("PRIVATE_context overflow: 9999/8192 tokens"),
            true,
        ),
        ("context_overflow", Some("PRIVATE_PROVIDER_ERROR"), true),
        ("context_overflow", None, true),
        ("quota_exceeded", Some("PRIVATE_PROVIDER_ERROR"), true),
        ("quota_exceeded", None, true),
        ("error", Some("PRIVATE_token_limit_reached"), true),
        ("image_unsupported", Some("PRIVATE_MODEL_DETAIL"), true),
    ] {
        let event = api::ViewEvent {
            position: 1,
            item: api::ViewItem::Completed(api::Completion {
                request_id: "request".into(),
                stop_reason: reason.into(),
                error: error.map(str::to_owned),
            }),
        };
        let public = projection.event(&event).unwrap();
        assert_eq!(public["request_id"], "request");
        assert_eq!(public["failed"], failed);
        assert!(!public.to_string().contains("PRIVATE_"));
        assert_eq!(public["error"].is_null(), !failed);
        assert_eq!(
            public["error"]
                .as_str()
                .is_some_and(|message| message.contains("Shorten your message")),
            reason == "context_overflow",
        );
        assert_eq!(
            public["error"]
                .as_str()
                .is_some_and(|message| message.contains("usage limit")),
            reason == "quota_exceeded",
        );
        assert_eq!(
            public["error"]
                .as_str()
                .is_some_and(|message| message.contains("does not accept image input")),
            reason == "image_unsupported",
        );
    }
}
#[test]
fn public_reasoning_preserves_live_identity_and_saved_order() {
    for kind in [agent::ThinkingKind::Summary, agent::ThinkingKind::Full] {
        assert_public_reasoning(kind);
    }
}

fn assert_public_reasoning(kind: agent::ThinkingKind) {
    let mut projection = Projection::default();
    let delta = |value: &str, kind| {
        observed::Event::ThinkingDelta(observed::ThinkingDelta {
            index: 0,
            value: value.into(),
            kind,
        })
    };
    assert!(
        projection
            .event(&live(
                delta("PRIVATE_HIDDEN", agent::ThinkingKind::Hidden),
                1
            ))
            .is_none()
    );
    let first = projection.event(&live(delta("Inspect ", kind), 2)).unwrap();
    let second = projection
        .event(&live(delta("the parser", kind), 3))
        .unwrap();
    assert_eq!(first["row"]["kind"], "reasoning");
    assert_eq!(first["row"]["id"], second["row"]["id"]);
    assert_eq!(first["delta"], "Inspect ");
    assert_eq!(second["delta"], "the parser");
    assert_eq!(first["offset"], 0);
    assert_eq!(second["offset"], "Inspect ".len());
    assert_eq!(second["row"]["request_id"], "request");
    let answer = projection
        .event(&live(
            observed::Event::TextDelta(observed::IndexedValue {
                index: 1,
                value: "Answer".into(),
            }),
            4,
        ))
        .unwrap();
    assert_eq!(answer["row"]["kind"], "assistant");
    assert_ne!(answer["row"]["id"], second["row"]["id"]);
    projection.event(&api::ViewEvent {
        position: 5,
        item: api::ViewItem::Checkpoint(api::ViewCheckpoint {
            cut: api::JournalCut {
                journal: api::JournalRef::Root,
                leaf: Some("saved".into()),
            },
            live_invocations: vec![],
        }),
    });
    let after_cut = projection.event(&live(delta("Fresh", kind), 6)).unwrap();
    assert_eq!(after_cut["delta"], "Fresh");
    assert_eq!(after_cut["offset"], 0);
    let thinking = |kind, value: &str| {
        agent::ContentBlock::Thinking(agent::ThinkingBlock {
            thinking: value.into(),
            signature: "PRIVATE_SIGNATURE".into(),
            kind,
            duration_ms: 1,
            provider_metadata: agent::ProviderMetadata {
                openai_responses: None,
            },
        })
    };
    let saved = api::DisplayEntry {
        at: "2026-12-09T10:24:00.000Z".into(),
        answer: None,
        id: "saved".into(),
        item: api::DisplayItem::Message(agent::Message::Assistant(agent::AssistantMessage {
            content: agent::MessageContent::Blocks(vec![
                thinking(agent::ThinkingKind::Hidden, "PRIVATE_HIDDEN"),
                thinking(kind, "Inspect the parser"),
                agent::ContentBlock::DisplayText("Answer".into()),
                thinking(kind, "Check the result"),
                agent::ContentBlock::RedactedThinking("PRIVATE_REDACTED".into()),
            ]),
            model: None,
            usage: None,
            request_token_anchor: None,
            stop_reason: None,
            provider_data: mimir_plugin_sdk::json::encode(Value::Null),
        })),
    };
    let rows = entry(&saved);
    assert_eq!(
        rows.iter()
            .map(|r| r["kind"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["reasoning", "assistant", "reasoning"]
    );
    assert_eq!(rows[0]["id"], "saved:1");
    assert_eq!(rows[0]["entry_id"], "saved");
    assert!(
        rows.iter()
            .all(|row| row["at"] == "2026-12-09T10:24:00.000Z"),
        "every row of a saved entry carries its saved time"
    );
    assert_eq!(
        rows[0]["text"],
        format!(
            "{}{}",
            first["delta"].as_str().unwrap(),
            second["delta"].as_str().unwrap()
        )
    );
    assert!(!serde_json::to_string(&rows).unwrap().contains("PRIVATE_"));
}

#[test]
fn saved_blocks_preserve_display_text_and_drop_thinking_and_model_context() {
    let blocks = vec![
        agent::ContentBlock::DisplayText("visible".into()),
        agent::ContentBlock::ModelContext("PRIVATE_CONTEXT".into()),
        agent::ContentBlock::RedactedThinking("PRIVATE_THINKING".into()),
    ];
    let item = api::DisplayEntry {
        at: "2026-12-09T10:24:00.000Z".into(),
        answer: None,
        id: "entry".into(),
        item: api::DisplayItem::Message(agent::Message::User(agent::UserMessage {
            content: agent::MessageContent::Blocks(blocks),
            details: mimir_plugin_sdk::json::encode(Value::Null),
        })),
    };
    let rows = entry(&item);
    assert_eq!(rows[0]["text"], "visible");
    assert_eq!(rows[0]["id"], "entry");
    assert_eq!(rows[0]["entry_id"], "entry");
    assert!(!serde_json::to_string(&rows).unwrap().contains("PRIVATE_"));
}
#[test]
fn large_public_entries_are_complete() {
    let item = api::DisplayEntry {
        at: "2026-12-09T10:24:00.000Z".into(),
        answer: None,
        id: "entry".into(),
        item: api::DisplayItem::BranchSummary("\0".repeat(MAX_TEXT)),
    };
    let rows = entry(&item);
    assert_eq!(rows[0]["text"], "\0".repeat(MAX_TEXT));
    assert_eq!(rows[0]["clipped"], false);
    assert_eq!(rows[0]["entry_id"], "entry");
}

#[test]
fn tool_restyle_preserves_exact_invocation_and_checkpoint_retains_only_live_tools() {
    let mut projection = Projection::default();
    let started = observed::Event::ToolStarted(observed::ToolStarted {
        name: "shell".into(),
        id: "call".into(),
        invocation_id: "invocation".into(),
        input_json: "PRIVATE_INPUT".into(),
        presentation: style(),
        target_path: Some("src/parser.rs".into()),
    });
    let public = projection.event(&live(started, 1)).unwrap();
    assert_eq!(public["rows"][0]["tool"]["title"], "Writing file");
    assert_eq!(public["rows"][0]["tool"]["target_path"], "src/parser.rs");
    let checkpoint = api::ViewCheckpoint {
        cut: api::JournalCut {
            journal: api::JournalRef::Root,
            leaf: Some("leaf".into()),
        },
        live_invocations: vec!["invocation".into()],
    };
    projection.event(&api::ViewEvent {
        position: 2,
        item: api::ViewItem::Checkpoint(checkpoint),
    });
    let restyled = observed::Event::ToolStyled(observed::ToolStyled {
        id: "call".into(),
        style: presentation::ToolRowStyle {
            title: Some("Verifying".into()),
            quiet: false,
            group: None,
        },
    });
    let public = projection.event(&live(restyled.clone(), 3)).unwrap();
    assert_eq!(public["rows"][0]["tool"]["invocation_id"], "invocation");
    assert_eq!(public["rows"][0]["tool"]["title"], "Verifying");
    assert_eq!(public["rows"][0]["tool"]["quiet"], false);
    assert_eq!(public["rows"][0]["tool"]["row_group"], Value::Null);
    let checkpoint = api::ViewCheckpoint {
        cut: api::JournalCut {
            journal: api::JournalRef::Root,
            leaf: Some("new-leaf".into()),
        },
        live_invocations: vec![],
    };
    projection.event(&api::ViewEvent {
        position: 4,
        item: api::ViewItem::Checkpoint(checkpoint),
    });
    assert!(projection.event(&live(restyled, 5)).is_none());
}

#[test]
fn saved_assistant_blocks_keep_chronology_and_tool_generation_with_only_the_command() {
    let null = || mimir_plugin_sdk::json::encode(Value::Null);
    let call = agent::ToolCallBlock {
        invocation: Some(presentation::ToolInvocation {
            id: "invocation".into(),
            start: style(),
        }),
        id: "call".into(),
        name: "shell".into(),
        arguments: mimir_plugin_sdk::json::encode(
            json!({"command":"  cargo test\n","secret":"PRIVATE_ARGUMENT"}),
        ),
        raw_arguments: Some("PRIVATE_RAW_ARGUMENT".into()),
        provider_data: null(),
        provider_metadata: agent::ProviderMetadata {
            openai_responses: None,
        },
    };
    let item = api::DisplayEntry {
        at: "2026-12-09T10:24:00.000Z".into(),
        answer: None,
        id: "entry".into(),
        item: api::DisplayItem::Message(agent::Message::Assistant(agent::AssistantMessage {
            content: agent::MessageContent::Blocks(vec![
                agent::ContentBlock::DisplayText("before".into()),
                agent::ContentBlock::ToolCall(call),
                agent::ContentBlock::DisplayText("after".into()),
            ]),
            model: None,
            usage: None,
            request_token_anchor: None,
            stop_reason: None,
            provider_data: null(),
        })),
    };
    let rows = entry(&item);
    assert_eq!(
        rows.iter()
            .map(|row| row["kind"].as_str().unwrap())
            .collect::<Vec<_>>(),
        vec!["assistant", "tool", "assistant"]
    );
    assert_eq!(rows[0]["text"], "before");
    assert_eq!(rows[2]["text"], "after");
    assert_eq!(rows[1]["tool"]["invocation_id"], "invocation");
    assert_eq!(rows[1]["tool"]["argument"], "cargo test");
    assert!(!serde_json::to_string(&rows).unwrap().contains("PRIVATE_"));
}

#[test]
fn plan_history_keeps_saved_content_identity_and_lifecycle_without_text_duplication() {
    let markdown = format!(
        "# Original Plan\n{}",
        "Exact 🦀 saved \"content\".\n".repeat(10_000)
    );
    assert!(markdown.len() > 64 * 1024);
    let saved = api::DisplayEntry {
        at: "2026-12-09T10:24:00.000Z".into(),
        answer: None,
        id: "native-entry".into(),
        item: api::DisplayItem::PlanLifecycle(api::PlanLifecycle {
            plan_id: "native-plan".into(),
            name: "Original Plan".into(),
            status: api::PlanStatus::SavedStopped,
            markdown: Some(markdown.clone()),
            fingerprint: "b".repeat(64),
        }),
    };
    let rows = entry(&saved);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["entry_id"], "native-entry");
    assert_eq!(rows[0]["kind"], "plan");
    assert_eq!(rows[0]["text"], "");
    assert_eq!(rows[0]["plan"]["id"], "native-plan");
    assert_eq!(rows[0]["plan"]["markdown"], markdown);
    assert_eq!(
        rows[0]["plan"]["revision"],
        format!("saved_stopped:{}", "b".repeat(64))
    );
    assert_eq!(rows[0]["plan"]["clipped"], false);
}

#[test]
fn absent_historical_body_is_explicit_and_terminal_plan_does_not_disable_mode() {
    let saved = api::DisplayEntry {
        at: "2026-12-09T10:24:00.000Z".into(),
        answer: None,
        id: "older-entry".into(),
        item: api::DisplayItem::PlanLifecycle(api::PlanLifecycle {
            plan_id: "older-plan".into(),
            name: "Older plan".into(),
            status: api::PlanStatus::Completed,
            markdown: None,
            fingerprint: "a".repeat(64),
        }),
    };
    let rows = entry(&saved);
    assert_eq!(rows[0]["text"], "Saved plan content unavailable.");
    assert_eq!(rows[0]["plan"]["markdown"], "");
    assert_eq!(rows[0]["plan"]["content_unavailable"], true);
    let mut native = native_state();
    native.active_request = None;
    native.requests.clear();
    let public = state(&native);
    assert!(public["action_disabled_reason"].is_null());
    assert_eq!(public["plan"]["action_disabled_reason"], "plan_finished");
    assert_eq!(public["configuration"]["mode"], "build");
}

#[test]
fn oversized_current_plan_discloses_clipping_and_disables_admission() {
    let mut native = native_state();
    native.plan.as_mut().unwrap().markdown = "🦀".repeat(MAX_PLAN_TEXT);
    let public = state(&native);
    assert_eq!(public["plan"]["clipped"], true);
    assert_eq!(
        public["plan"]["action_disabled_reason"],
        "plan_content_clipped"
    );
    assert!(public["plan"]["markdown"].as_str().unwrap().len() <= MAX_PLAN_TEXT);
    assert!(crate::protocol::encode(&public).is_ok());
}

#[test]
fn terminals_project_status_and_a_bounded_command() {
    let mut native = api::TerminalInfo {
        launch_id: "launch".into(),
        agent: api::SessionAgent::Child(api::ChildAttemptRef {
            handle: "agent-1".into(),
            attempt: 2,
        }),
        session_id: 3,
        command: "npm run dev".into(),
        cwd: "/project".into(),
        status: api::TerminalStatus::Terminated,
        exit_code: None,
        duration_ms: 1200,
        termination_reason: Some(api::TerminationReason::StoppedByUser),
        unread_output: true,
    };
    assert_eq!(
        terminal(&native),
        json!({"launch_id":"launch","agent":{"kind":"child","handle":"agent-1","attempt":2},
            "session_id":3,"command":"npm run dev","cwd":"/project",
            "status":"terminated","exit_code":null,"duration_ms":1200,
            "termination_reason":"stopped_by_user","unread_output":true,"clipped":false})
    );
    native.command = "x".repeat(5000);
    let projected = terminal(&native);
    assert_eq!(projected["command"].as_str().unwrap().len(), 4096);
    assert_eq!(projected["clipped"], true);
}

#[test]
fn goal_events_become_goal_rows_with_the_native_goal() {
    let saved = api::DisplayEntry {
        at: "2026-10-13T05:04:00.000Z".into(),
        answer: None,
        id: "goal-entry".into(),
        item: api::DisplayItem::GoalEvent(
            serde_json::from_value(json!({
                "kind":"criteria_met","newly_met":[0],
                "goal":{"id":"goal-1","revision":4,"objective":"Export CSV",
                    "done_when":[{"text":"CSV exported","evidence":"3 rows"}],"max_rounds":null,
                    "phase":"active","cause":"review_gap","reason":null,
                    "review_gap":"run the CLI","rounds":2,"started_at":"2026-10-13T05:00:00Z","alternative":null,"accepted_alternatives":[],
                    "completion":null}
            }))
            .unwrap(),
        ),
    };
    let rows = entry(&saved);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["entry_id"], "goal-entry");
    assert_eq!(rows[0]["kind"], "goal");
    assert_eq!(rows[0]["goal_event"]["kind"], "criteria_met");
    assert_eq!(rows[0]["at"], "2026-10-13T05:04:00.000Z");
    assert_eq!(rows[0]["goal_event"]["newly_met"], json!([0]));
    assert_eq!(rows[0]["goal_event"]["goal"]["objective"], "Export CSV");
    assert_eq!(
        rows[0]["goal_event"]["goal"]["done_when"][0]["evidence"],
        "3 rows"
    );
}
