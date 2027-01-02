// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::*;

fn waiting() -> api::ViewState {
    let mut state = native_state();
    state.user_requests = serde_json::from_value(json!([
        {"request":{"id":"question","questions":[
            {"id":"path","prompt":"Which path?","allow_multiple":true,"options":[{"label":"src","description":"Sources"},{"label":"tests","description":"Tests"}]}]},
         "source":"main"},
        {"request":{"id":"child-approval","questions":[]},
         "source":{"child":{"handle":"child-handle","attempt":2}}}
    ]))
    .unwrap();
    state
}
#[test]
fn pending_requests_project_in_order_with_source_and_bind_this_views_answers() {
    let mut projection = Projection::default();
    let state = waiting();
    let event = projection
        .event(&api::ViewEvent {
            position: 1,
            item: api::ViewItem::State(state.clone()),
        })
        .unwrap();
    let requests = &event["state"]["user_requests"];
    assert_eq!(requests[0]["id"], "question");
    assert_eq!(requests[0]["source"], json!({"kind":"main"}));
    assert_eq!(requests[0]["questions"][0]["prompt"], "Which path?");
    assert_eq!(requests[0]["questions"][0]["allow_multiple"], true);
    assert_eq!(
        requests[0]["questions"][0]["options"][0]["description"],
        "Sources"
    );
    assert_eq!(requests[1]["id"], "child-approval");
    assert_eq!(
        requests[1]["source"],
        json!({"kind":"child","handle":"child-handle","attempt":2})
    );
    for question in ["question", "child-approval"] {
        assert!(projection.matches_answer("conversation", question));
        assert!(!projection.matches_answer("other", question));
    }
    assert!(!projection.matches_answer("conversation", "other"));
    let mut replaced = state;
    replaced.user_requests.truncate(1);
    replaced.user_requests[0].request.id = "replacement".into();
    projection.event(&api::ViewEvent {
        position: 2,
        item: api::ViewItem::Reset(api::ViewStart {
            activity: vec![],
            state: replaced,
            children: vec![],
            root: api::ViewCheckpoint {
                cut: api::JournalCut {
                    journal: api::JournalRef::Root,
                    leaf: None,
                },
                live_invocations: vec![],
            },
        }),
    });
    assert!(!projection.matches_answer("conversation", "question"));
    assert!(!projection.matches_answer("conversation", "child-approval"));
    assert!(projection.matches_answer("conversation", "replacement"));
    projection.event(&api::ViewEvent {
        position: 3,
        item: api::ViewItem::State(native_state()),
    });
    assert!(!projection.matches_answer("conversation", "replacement"));
    assert_eq!(
        super::super::state(&native_state())["user_requests"],
        json!([])
    );
}

#[test]
fn saved_answer_metadata_is_typed_lossless_and_does_not_decode_private_details() {
    let answer = api::AcceptedAnswer {
        request_id: "request".into(),
        user_request_id: "question".into(),
        answers: vec![api::Answer {
            question_id: "path".into(),
            selected_options: vec!["src".into()],
            freeform_text: Some(format!("  {}  ", "exact\n".repeat(1800))),
            none_of_above: false,
        }],
        questions: Some(vec![observed::Question {
            id: "path".into(),
            prompt: "Which path?".into(),
            allow_multiple: false,
            options: vec![observed::QuestionOption {
                label: "src".into(),
                description: "The source tree".into(),
            }],
        }]),
    };
    let saved = api::DisplayEntry {
        at: "2026-12-09T10:24:00.000Z".into(),
        id: "native-entry".into(),
        answer: Some(answer.clone()),
        item: api::DisplayItem::Message(agent::Message::ToolResult(agent::ToolResultMessage {
            invocation_id: Some("invocation".into()),
            presentation: None,
            display_content: vec![],
            output_profile: None,
            tool_call_id: "call".into(),
            tool_name: "ask_user".into(),
            content: agent::ToolResultContent::Text("User replied".into()),
            is_error: false,
            outcome: None,
            details: mimir_plugin_sdk::json::encode(
                json!({"secret":"PRIVATE_SECRET", "ask_user_response":{"answers":[]}}),
            ),
        })),
    };
    let rows = entry(&saved);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["kind"], "tool");
    assert!(rows[0].get("answer").is_none());
    assert_eq!(rows[1]["kind"], "user");
    assert_eq!(rows[1]["id"], "answer:native-entry");
    assert_eq!(rows[1]["answer"], json!(answer));
    assert_eq!(rows[1]["answer"]["questions"][0]["prompt"], "Which path?");
    assert_eq!(
        rows[1]["answer"]["questions"][0]["options"][0]["label"],
        rows[1]["answer"]["answers"][0]["selected_options"][0]
    );
    assert_eq!(rows[1]["entry_id"], "native-entry");
    assert_eq!(rows[1]["request_id"], "request");
    assert!(rows[1]["text"].as_str().unwrap().contains("src"));
    assert!(rows[1]["text"].as_str().unwrap().contains("exact\n"));
    assert!(!json!(rows).to_string().contains("PRIVATE_SECRET"));
    assert!(crate::protocol::encode(&json!({"id":1,"result":{"rows":rows}})).is_ok());
    let mut private_only = saved;
    private_only.answer = None;
    assert_eq!(entry(&private_only).len(), 1);
    assert!(entry(&private_only)[0].get("answer").is_none());
}

#[test]
fn live_accepted_user_row_keeps_tool_failure_separate_and_checkpoint_is_native() {
    let answer = api::AcceptedAnswer {
        request_id: "request".into(),
        user_request_id: "question".into(),
        answers: vec![api::Answer {
            question_id: "path".into(),
            selected_options: vec!["src".into()],
            freeform_text: Some("  exact answer  ".into()),
            none_of_above: false,
        }],
        questions: None,
    };
    let event = observed::Event::ToolFinished(observed::ToolFinished {
        name: "ask_user".into(),
        id: "call".into(),
        invocation_id: "invocation".into(),
        input_json: "PRIVATE_INPUT".into(),
        output: "cancelled in post-execution".into(),
        model_output: "PRIVATE_MODEL".into(),
        outcome: agent::ToolOutcome::Failed,
        details_json: "PRIVATE_DETAILS".into(),
        output_profile: observed::ToolOutputProfile::Generic,
        presentation: style(),
        display_content: vec![],
        duration_ms: 1,
    });
    let mut event = live(event, 15);
    let api::ViewItem::Observation(value) = &mut event.item else {
        unreachable!()
    };
    value.answer = Some(answer.clone());
    let mut projection = Projection::default();
    let public = projection.event(&event).unwrap();
    let rows = public["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["kind"], "tool");
    assert_eq!(rows[0]["tool"]["status"], "failed");
    assert!(rows[0].get("answer").is_none());
    assert_eq!(rows[1]["kind"], "user");
    assert_eq!(rows[1]["id"], "answer:live:15");
    assert_eq!(rows[1]["entry_id"], Value::Null);
    assert_eq!(rows[1]["request_id"], "request");
    assert_eq!(rows[1]["answer"], json!(answer));
    assert_eq!(rows[1]["text"], "src\n  exact answer  ");
    assert!(!public.to_string().contains("PRIVATE_"));
    assert_eq!(
        projection.event(&event).unwrap(),
        public,
        "repeat delivery upserts the same provisional identity"
    );
    let checkpoint = projection
        .event(&api::ViewEvent {
            position: 16,
            item: api::ViewItem::Checkpoint(api::ViewCheckpoint {
                cut: api::JournalCut {
                    journal: api::JournalRef::Root,
                    leaf: Some("native-entry".into()),
                },
                live_invocations: vec![],
            }),
        })
        .unwrap();
    assert_eq!(checkpoint["type"], "checkpoint");
    assert_eq!(checkpoint["cut"]["leaf"], "native-entry");
    assert!(projection.tools.is_empty());
}

#[test]
fn child_answer_activity_keeps_exact_attempt_and_receipt_without_root_answer_authority() {
    let answer = api::AcceptedAnswer {
        request_id: "child-request".into(),
        user_request_id: "child-question".into(),
        answers: vec![api::Answer {
            question_id: "path".into(),
            selected_options: vec![],
            freeform_text: Some("  exact child answer  ".into()),
            none_of_above: false,
        }],
        questions: None,
    };
    let mut event = live(
        observed::Event::ToolFinished(observed::ToolFinished {
            name: "ask_user".into(),
            id: "child-call".into(),
            invocation_id: "child-invocation".into(),
            input_json: "PRIVATE_INPUT".into(),
            output: "User replied".into(),
            model_output: "PRIVATE_MODEL".into(),
            outcome: agent::ToolOutcome::Completed,
            details_json: "PRIVATE_DETAILS".into(),
            output_profile: observed::ToolOutputProfile::Generic,
            presentation: style(),
            display_content: vec![],
            duration_ms: 1,
        }),
        20,
    );
    let api::ViewItem::Observation(value) = &mut event.item else {
        unreachable!()
    };
    value.answer = Some(answer.clone());
    value.request_id = Some(answer.request_id.clone());
    value.child_attempt = Some(2);
    value.observation.source.agent_id = "child-exact".into();
    value.observation.source.parent_agent_id = Some("root".into());
    let mut projection = Projection::default();
    let public = projection.event(&event).unwrap();
    assert_eq!(public["child"], json!({"handle":"child-exact","attempt":2}));
    assert_eq!(public["rows"].as_array().unwrap().len(), 2);
    assert_eq!(public["rows"][0]["kind"], "tool");
    assert_eq!(
        public["rows"][1]["id"],
        "answer:child:child-exact:2:live:20"
    );
    assert_eq!(public["rows"][1]["request_id"], "child-request");
    assert_eq!(public["rows"][1]["answer"], json!(answer));
    assert_eq!(public["rows"][1]["text"], "  exact child answer  ");
    assert!(!public.to_string().contains("PRIVATE_"));
    assert!(!projection.matches_answer("conversation", "child-question"));
}
