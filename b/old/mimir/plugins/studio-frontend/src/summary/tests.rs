// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::*;

fn state() -> api::ViewState {
    serde_json::from_value(json!({
        "info":{"id":"conversation","cwd":"/project","title":null,"live":true,"updated_at":"2026-12-09T10:00:00+00:00"},
        "configuration":{"provider":"external","model":"model","reasoning":null,"mode":"build"},
        "running_configuration":null,
        "active_request":"request",
        "requests":[{"id":"request","status":"running","submission_key":null}],
        "plan":null,
        "todos":{"items":[
            {"step":"Read","active_form":"Reading","status":"completed","blocked_by":[]},
            {"step":"Write","active_form":"Writing tests","status":"in_progress","blocked_by":[]},
            {"step":"Ship","active_form":"Shipping","status":"pending","blocked_by":[2]}
        ],"next_step":null},
        "goal":null,"goal_controls":{"revision":"r","actions":[]},"user_requests":[]
    }))
    .unwrap()
}
fn child(handle: &str, status: &str, activity: Option<&str>) -> api::ViewChild {
    api::ViewChild::Child(serde_json::from_value(json!({
        "handle":handle,"attempt":1,"profile":"general","description":"Inspect parser",
        "model":"offline","status":status,"background":true,"spawned_by":"invocation",
        "completion_pending":false,"cut":{"journal":{"child":handle},"leaf":null},"activity":activity,
        "presentation":{"attempt":1,"agent_id":handle,"agent":"general","model":"offline",
            "description":"Inspect parser","status":status,"continued":false,"background":true,
            "turns":1,"timeout_ms":null,"remaining_ms":null,"phase":"working","tool_uses":0,
            "tokens":0,"context_percent":null,"compactions":0,"elapsed_ms":0}
    })).unwrap())
}
fn start(state: api::ViewState, children: Vec<api::ViewChild>) -> api::ViewItem {
    api::ViewItem::Start(api::ViewStart {
        activity: vec![],
        state,
        children,
        root: api::ViewCheckpoint {
            cut: api::JournalCut {
                journal: api::JournalRef::Root,
                leaf: None,
            },
            live_invocations: vec![],
        },
    })
}
fn no_approvals(state: &api::ViewState) -> Vec<Value> {
    crate::projection::user_requests(state)
}

#[test]
fn a_summary_reports_progress_and_only_the_children_still_working() {
    let mut watched = Watched::default();
    assert_eq!(watched.summary(no_approvals), None);
    let children = vec![
        child("agent-a", "running", Some("Read: src/lib.rs")),
        child("agent-b", "completed", Some("done")),
    ];
    assert!(watched.apply(&start(state(), children)));
    assert_eq!(
        watched.summary(no_approvals).unwrap(),
        json!({
            "conversation_id":"conversation","cwd":"/project","updated_at":"2026-12-09T10:00:00+00:00",
            "running":true,"waiting":[],
            "todos":{"completed":1,"total":3,"in_progress":"Writing tests"},
            "goal_phase":null,
            "children":[{"handle":"agent-a","attempt":1,"status":"running","label":"Inspect parser",
                "profile":"general","activity":"Read: src/lib.rs"}],
        })
    );

    assert!(watched.apply(&api::ViewItem::Child(child("agent-a", "completed", None))));
    assert!(watched.apply(&api::ViewItem::Child(child("agent-c", "queued", None))));
    let summary = watched.summary(no_approvals).unwrap();
    assert_eq!(summary["children"].as_array().unwrap().len(), 1);
    assert_eq!(summary["children"][0]["handle"], "agent-c");
    assert_eq!(summary["children"][0]["activity"], Value::Null);

    assert!(!watched.apply(&api::ViewItem::Display("output".into())));
}

#[test]
fn queued_work_counts_as_running() {
    let mut queued = state();
    queued.active_request = None;
    queued.requests[0].status = api::RequestStatus::Queued;
    let mut watched = Watched::default();
    watched.apply(&start(queued, vec![]));
    assert_eq!(watched.summary(no_approvals).unwrap()["running"], true);
}

#[test]
fn a_goal_paused_for_the_person_waits_but_their_own_pause_does_not() {
    let mut paused = state();
    paused.goal = Some(
        serde_json::from_value(json!({"id":"goal","revision":5,"objective":"Ship",
        "done_when":[],"phase":"paused","cause":"round_limit","reason":null,
        "review_gap":null,"rounds":30,"max_rounds":30,"started_at":"2026-12-09T09:00:00+00:00",
        "completion":null,"alternative":null,"accepted_alternatives":[]}))
        .unwrap(),
    );
    let mut watched = Watched::default();
    watched.apply(&api::ViewItem::State(paused.clone()));
    assert_eq!(
        watched.summary(no_approvals).unwrap()["waiting"],
        json!([{"kind":"goal_paused","source":{"kind":"main"},"cause":"round_limit","reason":null}])
    );
    paused.goal.as_mut().unwrap().cause = api::GoalCause::UserPaused;
    watched.apply(&api::ViewItem::State(paused));
    assert_eq!(watched.summary(no_approvals).unwrap()["waiting"], json!([]));
}
