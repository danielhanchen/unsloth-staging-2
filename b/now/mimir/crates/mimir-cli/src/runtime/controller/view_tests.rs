// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::sync::{Arc, Mutex};

use mimir_agent::{
    SessionObservationSource,
    events::{SessionEvent, StreamEvent},
};
use mimir_memory::{SessionAppendItem, SessionAppendParent, SessionLeafTarget};
use mimir_plugin::session_control::{PluginSession, SessionView};
use tokio_util::sync::CancellationToken;

use super::*;
use crate::{
    runtime::controller::{SessionUpdate, delivery::SessionDelivery},
    subagents::runs::{SubagentRunStatus, SubagentRuns, SubagentSnapshot},
};

const ROOT: &str = "root-session";

fn source(agent: &str, parent: Option<&str>) -> SessionObservationSource {
    SessionObservationSource {
        session_id: ROOT.into(),
        run_id: format!("{agent}:run:1"),
        agent_id: agent.into(),
        parent_agent_id: parent.map(str::to_owned),
        command_invocation: None,
        turn: Some(1),
        model_attempt: Some(1),
        tool_call_id: None,
    }
}

fn observe(delivery: &SessionDelivery, source: SessionObservationSource, event: SessionEvent) {
    delivery.observe(
        &SessionObservation {
            sequence: 0,
            source,
            event,
        },
        ROOT,
    );
}

fn text(delta: &str) -> SessionEvent {
    SessionEvent::Stream(StreamEvent::TextDelta {
        index: 0,
        text: delta.into(),
    })
}

fn committed(entry: &str) -> SessionEvent {
    SessionEvent::Run(RunEvent::MessageCommitted {
        entry_id: entry.into(),
    })
}

fn responding() -> SessionEvent {
    SessionEvent::Turn(TurnEvent::ModelResponseStarted {
        turn: 1,
        model: "model".into(),
    })
}

fn tool_started(invocation: &str) -> SessionEvent {
    SessionEvent::Tool(ToolEvent::Started {
        target_path: None,
        invocation_id: invocation.into(),
        name: "read_file".into(),
        id: format!("call-{invocation}"),
        input: serde_json::json!({}),
        presentation: mimir_types::ToolPresentation::new(
            mimir_types::ToolDisplayKind::FileRead,
            "Read",
        ),
    })
}

fn child_attempt(runs: &SubagentRuns, handle: &str, attempt: u32, status: SubagentRunStatus) {
    runs.insert_snapshot_for_test(SubagentSnapshot {
        attempt,
        id: handle.into(),
        agent: "explore".into(),
        model: None,
        description: "Inspect code".into(),
        continued: attempt > 1,
        status,
        background: true,
        parent_invocation_id: None,
        turns: 0,
        timeout: None,
        remaining: None,
        phase: "run".into(),
        tool_uses: 0,
        tokens: 0,
        context_percent: 0.0,
        compactions: 0,
        elapsed: std::time::Duration::ZERO,
        activity: String::new(),
    });
}

fn open(delivery: &SessionDelivery) -> (super::super::delivery::ViewReader, Start) {
    let mut reader = delivery.open_view();
    let (start, _) = futures::executor::block_on(reader.capture(None)).expect("the view is open");
    (reader, start)
}

fn state_with_plan(plan: Option<&str>) -> api::ViewState {
    api::ViewState {
        info: api::SessionInfo {
            id: ROOT.into(),
            cwd: String::new(),
            title: None,
            live: true,
            updated_at: None,
        },
        configuration: api::Configuration {
            preserve_thinking: None,
            provider: None,
            model: None,
            reasoning: None,
            mode: api::Mode::Build,
        },
        selection_unavailable: None,
        running_configuration: None,
        execution_preparation: None,
        active_request: None,
        requests: Vec::new(),
        todos: None,
        plan: plan.map(|plan| api::PlanArtifact {
            id: plan.into(),
            name: plan.into(),
            path: String::new(),
            markdown: String::new(),
            sections: Vec::new(),
            stages: Vec::new(),
            status: api::PlanStatus::ReviewPending,
            version: 1,
            fingerprint: String::new(),
            action_disabled_reason: None,
        }),
        goal: None,
        goal_controls: api::GoalControls {
            revision: "test".into(),
            actions: vec![],
        },
        user_requests: Vec::new(),
    }
}

#[test]
fn compact_capture_after_4000_chunks_does_not_replay_token_events() {
    let delivery = SessionDelivery::default();
    delivery.checkpoint(SessionLeafTarget::entry("before"));
    observe(&delivery, source(ROOT, None), responding());
    for _ in 0..4000 {
        observe(&delivery, source(ROOT, None), text("x"));
    }
    let (mut reader, start) = open(&delivery);
    assert_eq!(snapshot_text(&start), "x".repeat(4000));
    assert_eq!(start.activity.len(), 2);
    let replayed = drain(&mut reader).len();
    assert_eq!(
        replayed, 0,
        "capture owns current activity, not token replay"
    );
}

#[test]
fn compact_capture_after_5000_chunks_is_live_before_provider_finishes() {
    let delivery = SessionDelivery::default();
    delivery.checkpoint(SessionLeafTarget::entry("before"));
    observe(&delivery, source(ROOT, None), responding());
    for _ in 0..5000 {
        observe(&delivery, source(ROOT, None), text("x"));
    }
    let (_, start) = open(&delivery);
    assert_eq!(snapshot_text(&start), "x".repeat(5000));
    assert_eq!(start.activity.len(), 2);
    let public = view_start(&start, state_with_plan(None), false).unwrap();
    assert_eq!(public.activity.len(), 2);
    assert_eq!(
        public.root.cut.leaf.as_deref(),
        Some("before"),
        "complete activity is available before the next checkpoint"
    );
}

fn snapshot_text(start: &Start) -> String {
    start
        .activity
        .iter()
        .filter_map(|(_, record)| match record {
            Record::Observation { observation, .. } => match &observation.event {
                SessionEvent::Stream(StreamEvent::TextDelta { text, .. }) => Some(text.as_str()),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

#[test]
fn compact_snapshot_work_depends_on_content_not_chunk_count() {
    let mut expected_bytes = None;
    for chunks in [1, 4000, 5000, 10000] {
        let delivery = SessionDelivery::default();
        delivery.begin_request("exact-request");
        observe(&delivery, source(ROOT, None), responding());
        let total = 100_000;
        for index in 0..chunks {
            let bytes = total / chunks + usize::from(index < total % chunks);
            observe(&delivery, source(ROOT, None), text(&"x".repeat(bytes)));
        }
        let (_, start) = open(&delivery);
        assert_eq!(snapshot_text(&start), "x".repeat(total));
        assert_eq!(start.activity.len(), 2);
        let bytes = activity_bytes(&start.activity);
        assert_eq!(*expected_bytes.get_or_insert(bytes), bytes);
        println!(
            "REPLAY_WORK chunks={chunks} records={} content_bytes={total} accounted_snapshot_bytes={bytes}",
            start.activity.len()
        );
    }
}

#[test]
fn compact_capture_preserves_large_content_without_enlarging_the_delta_suffix() {
    let delivery = SessionDelivery::default();
    observe(&delivery, source(ROOT, None), responding());
    let chunk = "x".repeat(16 * 1024);
    for _ in 0..4000 {
        observe(&delivery, source(ROOT, None), text(&chunk));
    }
    let (mut reader, start) = open(&delivery);
    assert_eq!(snapshot_text(&start), chunk.repeat(4000));
    assert_eq!(start.activity.len(), 2);
    assert_eq!(drain(&mut reader).len(), 0);
    assert!(delivery.view_retained_payload() <= MAX_BYTES);
    println!(
        "REPLAY_WORK chunks=4000 records=2 content_bytes={} accounted_snapshot_bytes={}",
        4000 * chunk.len(),
        activity_bytes(&start.activity)
    );
}

#[test]
fn compact_capture_and_ongoing_readers_never_repeat_or_lose_deltas() {
    let delivery = SessionDelivery::default();
    let mut ongoing = delivery.view_reader_at_head();
    let mut observed = String::new();
    for index in 0..6000 {
        let delta = format!("{index}é");
        observe(&delivery, source(ROOT, None), text(&delta));
        let (_, Record::Observation { observation, .. }) = ongoing.try_read().unwrap() else {
            panic!("one delta")
        };
        let SessionEvent::Stream(StreamEvent::TextDelta { text, .. }) = &observation.event else {
            panic!("text delta")
        };
        assert_eq!(text, &delta);
        observed.push_str(text);
        assert!(ongoing.try_read().is_none());
    }
    let (mut returning, snapshot) = open(&delivery);
    assert_eq!(snapshot_text(&snapshot), observed);
    observe(&delivery, source(ROOT, None), text("after"));
    for reader in [&mut ongoing, &mut returning] {
        let (position, Record::Observation { observation, .. }) = reader.try_read().unwrap() else {
            panic!("one new delta")
        };
        assert_eq!(position, snapshot.next);
        assert!(
            matches!(&observation.event, SessionEvent::Stream(StreamEvent::TextDelta { text, .. }) if text == "after")
        );
        assert!(reader.try_read().is_none());
    }
    assert_eq!(
        snapshot_text(&snapshot),
        observed,
        "a held capture is immutable"
    );
    let (_, current) = open(&delivery);
    assert_eq!(snapshot_text(&current), format!("{observed}after"));
}

#[test]
fn compact_capture_ignores_queued_steering_and_compaction_cuts_mid_block() {
    let delivery = SessionDelivery::default();
    delivery.checkpoint(SessionLeafTarget::entry("before"));
    delivery.begin_request("prompt-exact");
    observe(&delivery, source(ROOT, None), responding());
    for _ in 0..5000 {
        observe(&delivery, source(ROOT, None), text("é"));
    }
    let mut reader = delivery.view_reader_at_head();
    for cut in ["queued-prompt", "steering-input", "compaction"] {
        delivery.checkpoint(SessionLeafTarget::entry(cut));
        delivery.send((None, SessionUpdate::State));
        let (_, start) = open(&delivery);
        assert_eq!(start.root.leaf.as_deref(), Some("before"));
        assert_eq!(snapshot_text(&start), "é".repeat(5000));
    }
    assert_eq!(drain(&mut reader), ["state", "state", "state"]);
    observe(&delivery, source(ROOT, None), text("tail"));
    assert_eq!(
        snapshot_text(&open(&delivery).1),
        format!("{}tail", "é".repeat(5000))
    );
    observe(&delivery, source(ROOT, None), committed("response"));
    let (_, saved) = open(&delivery);
    assert_eq!(saved.root.leaf.as_deref(), Some("response"));
    assert!(saved.activity.is_empty());
}

#[test]
fn compact_capture_preserves_child_activity_and_running_tools_across_root_cuts_and_resets() {
    let delivery = SessionDelivery::default();
    let runs = SubagentRuns::new(ROOT, 1, |_| {});
    child_attempt(&runs, "agent-c", 7, SubagentRunStatus::Running);
    delivery.child_changed(&runs, "agent-c");
    observe(&delivery, source("agent-c", Some(ROOT)), responding());
    observe(
        &delivery,
        source("agent-c", Some(ROOT)),
        text("child-prefix"),
    );
    delivery.begin_request("request-exact");
    observe(&delivery, source(ROOT, None), responding());
    observe(&delivery, source(ROOT, None), text("root-prefix"));
    observe(
        &delivery,
        source("plugin", None),
        tool_started("invocation-exact"),
    );
    observe(&delivery, source(ROOT, None), committed("root-saved"));
    let (_, start) = open(&delivery);
    assert_eq!(snapshot_text(&start), "child-prefix");
    let public = view_start(&start, state_with_plan(None), false).unwrap();
    assert_eq!(public.root.live_invocations, ["invocation-exact"]);
    assert!(public.activity.iter().any(|item| matches!(&item.item, api::ViewActivityItem::Observation(value) if value.child_attempt == Some(7) && value.observation.source.agent_id == "agent-c")));
    assert!(public.activity.iter().any(|item| matches!(&item.item, api::ViewActivityItem::Observation(value) if value.request_id.as_deref() == Some("request-exact") && matches!(&value.observation.event, mimir_plugin::session_observation::Event::ToolStarted(tool) if tool.invocation_id == "invocation-exact"))));
    let mut reader = delivery.view_reader_at_head();
    delivery.change_branch().reset(
        &SessionLeafTarget::entry("other"),
        state_with_plan(Some("reset-plan")),
    );
    observe(&delivery, source("agent-c", Some(ROOT)), text("-later"));
    let Read::Reset(_, reset, state) = futures::executor::block_on(reader.read()) else {
        panic!("branch reset")
    };
    assert_eq!(reset.root.leaf.as_deref(), Some("other"));
    assert_eq!(
        state.plan.as_ref().map(|plan| plan.id.as_str()),
        Some("reset-plan")
    );
    assert_eq!(snapshot_text(&reset), "child-prefix");
    assert_eq!(snapshot_text(&open(&delivery).1), "child-prefix-later");
    observe(
        &delivery,
        source("agent-c", Some(ROOT)),
        committed("child-saved"),
    );
    let (_, saved) = open(&delivery);
    assert!(saved.activity.is_empty());
    assert_eq!(
        saved.children[0].1,
        ChildCut::Saved(Some("child-saved".into()))
    );
}

#[tokio::test]
async fn compact_public_lag_reset_restores_complete_text_before_provider_finish() {
    let temp = tempfile::tempdir().unwrap();
    let (runtime, controller) = plain_controller(&temp);
    let mut view = controller.open_view(api::ViewDetail::Full).unwrap();
    let first = view.next().await.unwrap();
    observe(&controller.updates, source(ROOT, None), responding());
    for _ in 0..5000 {
        observe(&controller.updates, source(ROOT, None), text("x"));
    }
    let reset = view.next().await.unwrap();
    assert!(reset.position > first.position);
    let api::ViewItem::Reset(start) = reset.item else {
        panic!("lag recaptures current activity")
    };
    let texts = start
        .activity
        .iter()
        .filter_map(|activity| match &activity.item {
            api::ViewActivityItem::Observation(value) => match &value.observation.event {
                mimir_plugin::session_observation::Event::TextDelta(text) => {
                    Some(text.value.as_str())
                }
                _ => None,
            },
            _ => None,
        })
        .collect::<String>();
    assert_eq!(texts, "x".repeat(5000));
    observe(&controller.updates, source(ROOT, None), text("tail"));
    let tail = view.next().await.unwrap();
    assert!(tail.position > reset.position);
    assert!(
        matches!(&tail.item, api::ViewItem::Observation(value) if matches!(&value.observation.event, mimir_plugin::session_observation::Event::TextDelta(text) if text.value == "tail"))
    );
    controller.retire();
    controller.shutdown().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[test]
fn compact_capture_keeps_tool_results_and_accepted_answers_by_exact_invocation() {
    let delivery = SessionDelivery::default();
    delivery.begin_request("request");
    for invocation in ["invocation-1", "invocation-2"] {
        let presentation =
            mimir_types::ToolPresentation::new(mimir_types::ToolDisplayKind::FileRead, "Question");
        observe(
            &delivery,
            source(ROOT, None),
            SessionEvent::Tool(ToolEvent::Started {
                target_path: None,
                invocation_id: invocation.into(),
                id: "reused-call".into(),
                name: "ask_user".into(),
                input: serde_json::Value::Null,
                presentation: presentation.clone(),
            }),
        );
        for _ in 0..5000 {
            observe(
                &delivery,
                source(ROOT, None),
                SessionEvent::Tool(ToolEvent::Progress {
                    id: "reused-call".into(),
                    text: "waiting".into(),
                }),
            );
        }
        observe(
            &delivery,
            source(ROOT, None),
            SessionEvent::Tool(ToolEvent::Finished(mimir_agent::FinishedTool {
                name: "ask_user".into(),
                id: "reused-call".into(),
                invocation_id: invocation.into(),
                display_content: Vec::new(),
                input: serde_json::Value::Null,
                result: "accepted public result".into(),
                model_result: "private model result".into(),
                is_error: true,
                outcome: mimir_types::ToolOutcome::Failed,
                details: serde_json::json!({
                    "ask_user_active_request_id":"request", "ask_user_request_id":invocation,
                    "ask_user_response":{"answers":[{"question_id":"question", "selected_options":[], "freeform_text":"accepted", "none_of_above":false}]}
                }),
                output_profile: mimir_tools::ToolOutputProfile::default(),
                presentation,
                duration: std::time::Duration::ZERO,
            })),
        );
    }
    let (_, start) = open(&delivery);
    assert_eq!(
        start.activity.len(),
        4,
        "starts and final results replace progress, without merging reused calls"
    );
    let public = view_start(&start, state_with_plan(None), false).unwrap();
    let results = public
        .activity
        .iter()
        .filter_map(|item| match &item.item {
            api::ViewActivityItem::Observation(value) => match &value.observation.event {
                mimir_plugin::session_observation::Event::ToolFinished(tool) => {
                    let answer = value
                        .answer
                        .as_ref()
                        .expect("accepted answer survives a later error");
                    assert_eq!(answer.request_id, "request");
                    assert_eq!(answer.user_request_id, tool.invocation_id);
                    assert_eq!(answer.answers[0].freeform_text.as_deref(), Some("accepted"));
                    assert_eq!(tool.output, "accepted public result");
                    Some(tool.invocation_id.as_str())
                }
                _ => None,
            },
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(results, ["invocation-1", "invocation-2"]);
    delivery.checkpoint(SessionLeafTarget::entry("saved-results"));
    assert!(open(&delivery).1.activity.is_empty());
}

#[test]
fn compact_capture_preserves_block_and_attempt_identities_and_lifecycle_order() {
    let delivery = SessionDelivery::default();
    delivery.begin_request("request");
    let mut sources = vec![source(ROOT, None); 4];
    sources[1].run_id = "other-run".into();
    sources[2].turn = Some(2);
    sources[3].model_attempt = Some(2);
    for identity in &sources {
        for index in [0, 1] {
            for text in ["a", "b"] {
                observe(
                    &delivery,
                    identity.clone(),
                    SessionEvent::Stream(StreamEvent::TextDelta {
                        index,
                        text: text.into(),
                    }),
                );
            }
        }
    }
    observe(
        &delivery,
        source(ROOT, None),
        SessionEvent::Run(RunEvent::Status("before".into())),
    );
    delivery.send((None, SessionUpdate::Display("between".into())));
    observe(
        &delivery,
        source(ROOT, None),
        SessionEvent::Run(RunEvent::Status("after".into())),
    );
    let (_, start) = open(&delivery);
    assert_eq!(start.activity.len(), 10);
    for ((_, record), expected) in start
        .activity
        .iter()
        .take(8)
        .zip(sources.iter().flat_map(|source| [source, source]))
    {
        let Record::Observation {
            observation,
            request,
            ..
        } = record
        else {
            panic!("block")
        };
        assert_eq!(&observation.source, expected);
        assert_eq!(request.as_deref(), Some("request"));
        assert!(
            matches!(&observation.event, SessionEvent::Stream(StreamEvent::TextDelta { text, .. }) if text == "ab")
        );
    }
    assert!(matches!(&start.activity[8].1, Record::Display(value) if value == "between"));
    assert!(
        matches!(&start.activity[9].1, Record::Observation { observation, .. } if matches!(&observation.event, SessionEvent::Run(RunEvent::Status(value)) if value == "after"))
    );
    assert!(start.activity.windows(2).all(|pair| pair[0].0 < pair[1].0));
}

#[test]
fn compact_capture_keeps_raw_output_live_only_across_a_checkpoint() {
    let delivery = SessionDelivery::default();
    observe(&delivery, source(ROOT, None), tool_started("tool"));
    let mut reader = delivery.view_reader_at_head();
    for (stream, bytes) in [
        (mimir_tools::ShellOutputStream::Stdout, "a"),
        (mimir_tools::ShellOutputStream::Stdout, "b"),
        (mimir_tools::ShellOutputStream::Stderr, "é"),
        (mimir_tools::ShellOutputStream::Stdout, "c"),
    ] {
        observe(
            &delivery,
            source(ROOT, None),
            SessionEvent::Tool(ToolEvent::OutputDelta(mimir_tools::ShellOutputDelta {
                tool_call_id: "call-tool".into(),
                stream,
                bytes: bytes.as_bytes().to_vec(),
            })),
        );
    }
    delivery.checkpoint(SessionLeafTarget::entry("tool-admitted"));
    let (_, start) = open(&delivery);
    let output = std::iter::from_fn(|| reader.try_read())
        .filter_map(|(_, record)| match record {
            Record::Observation { observation, .. } => match &observation.event {
                SessionEvent::Tool(ToolEvent::OutputDelta(value)) => {
                    Some((value.stream, value.bytes.clone()))
                }
                _ => None,
            },
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        output,
        [
            (mimir_tools::ShellOutputStream::Stdout, b"a".to_vec()),
            (mimir_tools::ShellOutputStream::Stdout, b"b".to_vec()),
            (
                mimir_tools::ShellOutputStream::Stderr,
                "é".as_bytes().to_vec()
            ),
            (mimir_tools::ShellOutputStream::Stdout, b"c".to_vec()),
        ]
    );
    assert_eq!(
        start.activity.len(),
        1,
        "raw output belongs only to the live suffix"
    );
    let lifecycle = view_start(&start, state_with_plan(None), true).unwrap();
    assert_eq!(
        lifecycle.activity.len(),
        1,
        "lifecycle captures retain tool identity but omit output"
    );
}

fn raw_output(delta: &[u8]) -> SessionEvent {
    SessionEvent::Tool(ToolEvent::OutputDelta(mimir_tools::ShellOutputDelta {
        tool_call_id: "call-tool".into(),
        stream: mimir_tools::ShellOutputStream::Stdout,
        bytes: delta.to_vec(),
    }))
}

fn snapshot_raw_output_bytes(start: &Start) -> usize {
    start
        .activity
        .iter()
        .map(|(_, record)| match record {
            Record::Observation { observation, .. } => match &observation.event {
                SessionEvent::Tool(ToolEvent::OutputDelta(output)) => output.bytes.len(),
                _ => 0,
            },
            _ => 0,
        })
        .sum()
}

#[test]
fn raw_output_stress_does_not_accumulate_in_compact_activity() {
    let delivery = SessionDelivery::default();
    observe(&delivery, source(ROOT, None), tool_started("tool"));
    let (_, before) = open(&delivery);
    let before_bytes = activity_bytes(&before.activity);
    let mut reader = delivery.view_reader_at_head();
    let chunk = vec![b'x'; 64 * 1024];
    let chunks = 1600;
    let mut received = 0;
    for _ in 0..chunks {
        observe(&delivery, source(ROOT, None), raw_output(&chunk));
        let (_, Record::Observation { observation, .. }) = reader.try_read().unwrap() else {
            panic!("one raw delta")
        };
        let SessionEvent::Tool(ToolEvent::OutputDelta(output)) = &observation.event else {
            panic!("raw output")
        };
        assert_eq!(output.bytes, chunk);
        received += output.bytes.len();
        assert!(reader.try_read().is_none(), "the delta is delivered once");
    }
    let (_, after) = open(&delivery);
    let retained = snapshot_raw_output_bytes(&after);
    println!(
        "RAW_OUTPUT input_bytes={} live_bytes={received} snapshot_raw_bytes={retained} snapshot_records={}",
        chunks * chunk.len(),
        after.activity.len()
    );
    assert_eq!(received, 100 * 1024 * 1024);
    assert_eq!(
        retained, 0,
        "unbounded terminal output is not compact activity"
    );
    assert_eq!(activity_bytes(&after.activity), before_bytes);
    assert_eq!(after.activity.len(), 1);
    assert!(delivery.view_retained_payload() <= MAX_BYTES);
}

#[test]
fn late_finished_raw_output_does_not_grow_activity_or_replace_public_results() {
    let delivery = SessionDelivery::default();
    observe(&delivery, source(ROOT, None), tool_started("tool"));
    let result = format!("{}END", "complete public result é\n".repeat(16 * 1024));
    observe(
        &delivery,
        source(ROOT, None),
        SessionEvent::Tool(ToolEvent::Finished(mimir_agent::FinishedTool {
            name: "read_file".into(),
            id: "call-tool".into(),
            invocation_id: "tool".into(),
            display_content: Vec::new(),
            input: serde_json::Value::Null,
            result: result.clone(),
            model_result: "private model excerpt".into(),
            is_error: false,
            outcome: mimir_types::ToolOutcome::Completed,
            details: serde_json::Value::Null,
            output_profile: mimir_tools::ToolOutputProfile::default(),
            presentation: mimir_types::ToolPresentation::new(
                mimir_types::ToolDisplayKind::FileRead,
                "Read",
            ),
            duration: std::time::Duration::ZERO,
        })),
    );
    let (_, before) = open(&delivery);
    let before_bytes = activity_bytes(&before.activity);
    let mut reader = delivery.view_reader_at_head();
    let chunk = vec![b'z'; 64 * 1024];
    for _ in 0..32 {
        observe(&delivery, source(ROOT, None), raw_output(&chunk));
        let (_, Record::Observation { observation, .. }) = reader.try_read().unwrap() else {
            panic!("late raw delta remains live")
        };
        assert!(
            matches!(&observation.event, SessionEvent::Tool(ToolEvent::OutputDelta(value)) if value.bytes == chunk)
        );
    }
    let (_, after) = open(&delivery);
    println!(
        "LATE_RAW_OUTPUT input_bytes={} snapshot_raw_bytes={} before_records={} after_records={}",
        32 * chunk.len(),
        snapshot_raw_output_bytes(&after),
        before.activity.len(),
        after.activity.len()
    );
    assert_eq!(snapshot_raw_output_bytes(&after), 0);
    assert_eq!(activity_bytes(&after.activity), before_bytes);
    assert_eq!(after.activity.len(), 2);
    let public = view_start(&after, state_with_plan(None), false).unwrap();
    let results = public
        .activity
        .iter()
        .filter_map(|activity| match &activity.item {
            api::ViewActivityItem::Observation(value) => match &value.observation.event {
                mimir_plugin::session_observation::Event::ToolFinished(tool) => {
                    Some(tool.output.as_str())
                }
                _ => None,
            },
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(results, [result.as_str()]);
}

#[tokio::test]
async fn compact_capture_keeps_real_retry_resets_after_their_own_attempt_text() {
    let delivery = SessionDelivery::default();
    let broker = mimir_agent::SessionObservationBroker::new();
    let _native = delivery.attach_native(&broker, ROOT);
    let emitter =
        mimir_agent::SessionEventEmitter::activity(broker.clone(), ROOT.into(), ROOT.into());
    emitter.emit(SessionEvent::Turn(TurnEvent::Started { turn: 1 }));
    for (attempt, delta) in [(1, "first"), (2, "second")] {
        emitter.emit(SessionEvent::Run(RunEvent::ModelRetryScheduled(
            mimir_agent::events::ModelRetryScheduled {
                attempt,
                max_attempts: 3,
                delay: std::time::Duration::ZERO,
                retry_after: None,
                reason: "retry fixture".into(),
            },
        )));
        emitter.emit(text(delta));
        emitter.emit(SessionEvent::Run(RunEvent::ModelAttemptReset(
            mimir_agent::events::ModelAttemptReset { turn: 1 },
        )));
    }
    broker.drain().await;
    let (_, start) = open(&delivery);
    let events = start
        .activity
        .iter()
        .filter_map(|(_, record)| match record {
            Record::Observation { observation, .. } => match &observation.event {
                SessionEvent::Stream(StreamEvent::TextDelta { text, .. }) => {
                    Some(("text", observation.source.clone(), text.as_str()))
                }
                SessionEvent::Run(RunEvent::ModelAttemptReset(_)) => {
                    Some(("reset", observation.source.clone(), ""))
                }
                _ => None,
            },
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        events
            .iter()
            .map(|(kind, source, text)| (*kind, source.model_attempt, *text))
            .collect::<Vec<_>>(),
        [
            ("text", Some(2), "first"),
            ("reset", Some(2), ""),
            ("text", Some(3), "second"),
            ("reset", Some(3), ""),
        ]
    );
    assert_eq!(events[0].1, events[1].1);
    assert_eq!(events[2].1, events[3].1);
    assert_eq!(events[0].1.run_id, events[2].1.run_id);
    assert_ne!(events[1].1.model_attempt, events[3].1.model_attempt);
}

#[test]
fn compact_capture_state_revision_does_not_restart_for_token_deltas() {
    let delivery = SessionDelivery::default();
    let (mut reader, _) = open(&delivery);
    let (_, revision) = futures::executor::block_on(reader.capture(None)).unwrap();
    observe(&delivery, source(ROOT, None), text("new"));
    assert!(reader.unchanged(revision));
    delivery.send((None, SessionUpdate::State));
    assert!(!reader.unchanged(revision));
}

#[test]
fn durable_goal_start_boundary_announces_native_state_after_input_acceptance() {
    let delivery = SessionDelivery::default();
    let mut reader = delivery.view_reader_at_head();
    observe(
        &delivery,
        source(ROOT, None),
        SessionEvent::Turn(TurnEvent::InputAccepted {
            visible_text: "goal objective".into(),
        }),
    );
    while reader.try_read().is_some() {}
    // The runner emits `ExecutionStarted` only after flushing initial goal changes.
    observe(
        &delivery,
        source(ROOT, None),
        SessionEvent::Run(RunEvent::ExecutionStarted(
            mimir_agent::ExecutionController::new(None).snapshot(),
        )),
    );
    let mut seen_state = false;
    while let Some((_, record)) = reader.try_read() {
        seen_state |= matches!(record, Record::State);
    }
    assert!(
        seen_state,
        "durable goal startup must wake state readers while the provider remains pending"
    );
}

#[test]
fn durable_goal_round_boundary_announces_state_before_provider_output() {
    let delivery = SessionDelivery::default();
    let mut reader = delivery.view_reader_at_head();
    // Goal-round changes are flushed before `Turn::Started`; `Response::Started` may wait indefinitely.
    observe(
        &delivery,
        source(ROOT, None),
        SessionEvent::Turn(TurnEvent::Started { turn: 2 }),
    );
    let records = drain(&mut reader);
    assert_eq!(records.last().map(String::as_str), Some("state"));
    assert_eq!(
        records.len(),
        2,
        "turn observation precedes the state wakeup"
    );
}

#[tokio::test]
async fn a_finished_status_update_publishes_the_todo_list() {
    use mimir_tools::status_update::{StatusItem, StatusItemStatus, StatusSnapshot};
    let temp = tempfile::tempdir().unwrap();
    let (runtime, controller) = plain_controller(&temp);
    let mut view = controller.open_view(api::ViewDetail::Lifecycle).unwrap();
    let api::ViewItem::Start(start) = next(&mut view).await else {
        panic!("a view starts with its capture");
    };
    assert!(
        start.state.todos.is_none(),
        "no list before the model publishes one"
    );

    controller
        .tool_runtime_for_test()
        .set_status_update(StatusSnapshot {
            analysis: Some("private reasoning".into()),
            items: vec![
                StatusItem {
                    step: "Write tests".into(),
                    active_form: "Writing tests".into(),
                    status: StatusItemStatus::InProgress,
                    blocked_by: Vec::new(),
                },
                StatusItem {
                    step: "Ship".into(),
                    active_form: "Shipping".into(),
                    status: StatusItemStatus::Pending,
                    blocked_by: vec![1],
                },
            ],
            next_step: Some("Run the suite".into()),
        });
    observe(
        &controller.updates,
        source(ROOT, None),
        SessionEvent::Tool(ToolEvent::Finished(mimir_agent::FinishedTool {
            name: mimir_tools::tool_names::UPDATE_STATUS.into(),
            id: "status-call".into(),
            invocation_id: "status-invocation".into(),
            display_content: Vec::new(),
            input: serde_json::Value::Null,
            result: String::new(),
            model_result: String::new(),
            is_error: false,
            outcome: mimir_types::ToolOutcome::Completed,
            details: serde_json::Value::Null,
            output_profile: mimir_tools::ToolOutputProfile::default(),
            presentation: mimir_types::ToolPresentation::new(
                mimir_types::ToolDisplayKind::Status,
                "Status",
            ),
            duration: std::time::Duration::ZERO,
        })),
    );
    let todos = loop {
        if let api::ViewItem::State(state) = next(&mut view).await {
            break state.todos.expect("the published state carries the list");
        }
    };
    let items: Vec<_> = todos
        .items
        .iter()
        .map(|item| {
            (
                item.step.as_str(),
                item.active_form.as_str(),
                item.status,
                item.blocked_by.clone(),
            )
        })
        .collect();
    assert_eq!(
        items,
        [
            (
                "Write tests",
                "Writing tests",
                api::TodoStatus::InProgress,
                vec![]
            ),
            ("Ship", "Shipping", api::TodoStatus::Pending, vec![1]),
        ]
    );
    assert_eq!(todos.next_step.as_deref(), Some("Run the suite"));

    controller.retire();
    controller.shutdown().await.unwrap();
    runtime.shutdown().await.unwrap();
}

fn details(child: &api::ViewChild) -> &api::ChildInfo {
    match child {
        api::ViewChild::Child(info) => info,
        api::ViewChild::Oversized(header) => panic!("{} is retained whole", header.handle),
    }
}

fn drain(reader: &mut super::super::delivery::ViewReader) -> Vec<String> {
    let mut seen = Vec::new();
    while let Some((_, record)) = reader.try_read() {
        seen.push(match record {
            Record::Observation {
                observation,
                request,
                attempt,
            } => format!(
                "{} {} {request:?} {attempt:?}",
                observation.source.agent_id,
                observation.event.kind()
            ),
            Record::Checkpoint(checkpoint) => format!(
                "cut {:?} {:?} {:?}",
                checkpoint.journal, checkpoint.leaf, checkpoint.live
            ),
            Record::State => "state".into(),
            Record::Child { version, cut } => format!(
                "child {} {} {}",
                version.handle(),
                version.attempt(),
                match cut {
                    ChildCut::Saved(leaf) => format!("{leaf:?}"),
                    ChildCut::Unreadable => "unreadable".into(),
                }
            ),
            Record::Display(text) => format!("display {text}"),
            Record::Completed(completion) => format!("completed {}", completion.request_id),
            Record::Reset { root, state, .. } => format!(
                "reset {:?} {:?}",
                root.leaf,
                state.plan.as_ref().map(|plan| &plan.id)
            ),
        });
    }
    seen
}

#[test]
fn a_reader_starts_at_the_root_cut_with_its_complete_live_suffix() {
    let delivery = SessionDelivery::default();
    delivery.checkpoint(SessionLeafTarget::entry("a"));
    delivery.send((None, SessionUpdate::Display("first".into())));
    let (mut reader, start) = open(&delivery);
    assert_eq!(start.root.leaf.as_deref(), Some("a"));
    assert!(matches!(&start.activity[..], [(_, Record::Display(text))] if text == "first"));
    delivery.send((None, SessionUpdate::Display("second".into())));
    delivery.checkpoint(SessionLeafTarget::entry("b"));
    assert_eq!(
        drain(&mut reader),
        ["display second", "cut Root Some(\"b\") []"]
    );
    let (mut late, start) = open(&delivery);
    assert_eq!(start.root.leaf.as_deref(), Some("b"));
    assert!(
        drain(&mut late).is_empty(),
        "nothing follows the latest cut"
    );
    delivery.checkpoint(SessionLeafTarget::entry("b"));
    assert!(
        drain(&mut late).is_empty(),
        "repeating the same cut publishes nothing"
    );
}

#[test]
fn an_evicted_suffix_opens_complete_and_a_lagging_reader_restarts_forward() {
    let delivery = SessionDelivery::default();
    delivery.checkpoint(SessionLeafTarget::entry("a"));
    let (mut lagging, start) = open(&delivery);
    let first = start.next;
    for index in 0..=MAX_RECORDS {
        delivery.send((None, SessionUpdate::Display(index.to_string())));
    }
    let (_, start) = open(&delivery);
    assert_eq!(
        start.activity.len(),
        MAX_RECORDS + 1,
        "distinct displays remain complete after eviction"
    );
    assert_eq!(start.root.leaf.as_deref(), Some("a"));
    let head = delivery.view_head();
    assert_eq!(start.next, head);
    assert!(
        matches!(futures::executor::block_on(lagging.read()), Read::Lagged),
        "an evicted reader is restarted, never shown a gap"
    );
    let (restart, _) = futures::executor::block_on(lagging.capture(Some(first - 1))).unwrap();
    assert_eq!(restart.activity.len(), MAX_RECORDS + 1);
    assert!(restart.next > first, "positions only move forward");

    // A cut after the lag point anchors the restart without recovery.
    let (mut behind, behind_start) = open(&delivery);
    delivery.checkpoint(SessionLeafTarget::entry("b"));
    for index in 0..MAX_RECORDS - 1 {
        delivery.send((None, SessionUpdate::Display(index.to_string())));
    }
    delivery.send((None, SessionUpdate::Display("tail".into())));
    assert!(
        matches!(futures::executor::block_on(behind.read()), Read::Lagged),
        "the reader fell behind"
    );
    let (restart, _) =
        futures::executor::block_on(behind.capture(Some(behind_start.next - 1))).unwrap();
    assert_eq!(restart.activity.len(), MAX_RECORDS);
    assert_eq!(restart.root.leaf.as_deref(), Some("b"));
}

#[test]
fn a_cut_inside_a_streaming_response_waits_for_that_response() {
    let delivery = SessionDelivery::default();
    let mut reader = delivery.view_reader_at_head();
    observe(&delivery, source(ROOT, None), responding());
    observe(&delivery, source(ROOT, None), text("Hel"));
    // An independent tool commits while the root agent streams.
    observe(
        &delivery,
        source("example.plugin", None),
        tool_started("tool-1"),
    );
    delivery.checkpoint(SessionLeafTarget::entry("independent"));
    observe(&delivery, source(ROOT, None), text("lo"));
    observe(&delivery, source(ROOT, None), committed("answer"));
    delivery.checkpoint(SessionLeafTarget::entry("after-answer"));
    assert_eq!(
        drain(&mut reader),
        [
            "root-session model_response_started None None",
            "state",
            "root-session text_delta None None",
            "example.plugin tool_started None None",
            "root-session text_delta None None",
            "cut Root Some(\"answer\") [\"tool-1\"]",
            "cut Root Some(\"after-answer\") [\"tool-1\"]",
        ],
        "no cut separates a response from its own text; running tools stay live"
    );
}

#[test]
fn child_activity_carries_its_attempt_and_child_cuts_stay_separate() {
    let delivery = SessionDelivery::default();
    let runs = SubagentRuns::new(ROOT, 1, |_| {});
    let mut reader = delivery.view_reader_at_head();
    delivery.begin_request("prompt-1");
    observe(&delivery, source(ROOT, None), text("parent"));
    child_attempt(&runs, "agent-1", 1, SubagentRunStatus::Running);
    delivery.child_changed(&runs, "agent-1");
    observe(&delivery, source("agent-1", Some(ROOT)), responding());
    observe(
        &delivery,
        source("agent-1", Some(ROOT)),
        committed("child-a"),
    );
    child_attempt(&runs, "agent-1", 2, SubagentRunStatus::Running);
    delivery.child_changed(&runs, "agent-1");
    observe(&delivery, source("agent-1", Some(ROOT)), text("again"));
    observe(
        &delivery,
        SessionObservationSource {
            session_id: "another-session".into(),
            ..source("agent-9", None)
        },
        text("foreign"),
    );
    assert_eq!(
        drain(&mut reader),
        [
            "root-session text_delta Some(\"prompt-1\") None",
            "child agent-1 1 None",
            "agent-1 model_response_started None Some(1)",
            "cut Child(\"agent-1\") Some(\"child-a\") []",
            "child agent-1 2 Some(\"child-a\")",
            "agent-1 text_delta None Some(2)",
        ]
    );
    let (_, start) = open(&delivery);
    assert_eq!(
        start.root.leaf, None,
        "child commits never move the root cut"
    );
}

#[test]
fn settlement_publishes_state_then_the_final_cut_and_close_ends_readers() {
    let delivery = SessionDelivery::default();
    let mut reader = delivery.view_reader_at_head();
    delivery.begin_request("prompt-1");
    observe(&delivery, source(ROOT, None), responding());
    delivery.settle(
        (
            Some("prompt-1".into()),
            SessionUpdate::Finished(Ok(super::super::PromptOutcome::new(
                mimir_types::StopReason::EndTurn,
            ))),
        ),
        Some(SessionLeafTarget::entry("final")),
    );
    delivery.completed(mimir_plugin::session_control::Completion {
        request_id: "prompt-1".into(),
        stop_reason: "end_turn".into(),
        error: None,
    });
    observe(&delivery, source(ROOT, None), text("idle"));
    delivery.change_branch().reset(
        &SessionLeafTarget::entry("other-branch"),
        state_with_plan(Some("plan-other")),
    );
    delivery.close_view();
    assert_eq!(
        drain(&mut reader),
        [
            "root-session model_response_started Some(\"prompt-1\") None",
            "state",
            "state",
            "cut Root Some(\"final\") []",
            "completed prompt-1",
            "root-session text_delta None None",
            "reset Some(\"other-branch\") Some(\"plan-other\")",
        ]
    );
    assert!(matches!(
        futures::executor::block_on(reader.read()),
        Read::Closed
    ));
    let (_, start) = open(&delivery);
    assert_eq!(start.root.leaf.as_deref(), Some("other-branch"));
}

struct HeldProvider {
    streaming: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
}

#[async_trait]
impl mimir_provider::Provider for HeldProvider {
    fn name(&self) -> &'static str {
        "held"
    }
    fn context_window(&self, _: &str) -> u64 {
        32_768
    }
    fn capabilities(&self, _: &str) -> mimir_provider::ProviderCapabilities {
        mimir_provider::ProviderCapabilities::default()
    }
    async fn complete(
        &self,
        _: mimir_provider::CompletionRequest,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        let (sender, receiver) = tokio::sync::mpsc::channel(8);
        let streaming = self.streaming.clone();
        let release = self.release.clone();
        tokio::spawn(async move {
            let release = release.notified();
            tokio::pin!(release);
            release.as_mut().enable();
            for event in [
                mimir_types::StreamEvent::MessageStart {
                    id: "held".into(),
                    model: "model".into(),
                },
                mimir_types::StreamEvent::ContentBlockStart {
                    index: 0,
                    block_type: "text".into(),
                    id: None,
                    name: None,
                    provider_data: serde_json::Value::Null,
                },
                mimir_types::StreamEvent::TextDelta {
                    index: 0,
                    text: "Hel".into(),
                },
            ] {
                sender.send(event).await.unwrap();
            }
            for _ in 1..5000 {
                sender
                    .send(mimir_types::StreamEvent::TextDelta {
                        index: 0,
                        text: "Hel".into(),
                    })
                    .await
                    .unwrap();
            }
            streaming.notify_one();
            release.await;
            for event in [
                mimir_types::StreamEvent::TextDelta {
                    index: 0,
                    text: "lo".into(),
                },
                mimir_types::StreamEvent::ContentBlockStop { index: 0 },
                mimir_types::StreamEvent::MessageDelta {
                    stop_reason: Some(mimir_types::StopReason::EndTurn),
                    usage: Some(mimir_types::Usage::default()),
                },
                mimir_types::StreamEvent::MessageStop,
            ] {
                sender.send(event).await.unwrap();
            }
        });
        Ok(mimir_provider::CompletionStream::new(receiver))
    }
}

#[derive(Default)]
struct Rendered {
    entries: Vec<api::DisplayEntry>,
    leaf: Option<String>,
    provisional: String,
    completed: Vec<String>,
}

impl Rendered {
    async fn read(
        access: &super::super::plugin::SessionAccess,
        cut: &api::JournalCut,
        anchor: api::EntryAnchor,
    ) -> Vec<api::DisplayEntry> {
        access
            .read_entries(api::EntrySelection {
                cut: cut.clone(),
                anchor,
                max_entries: 4096,
                max_bytes: 4 * 1024 * 1024,
            })
            .await
            .unwrap()
            .entries
            .into_iter()
            .map(|entry| match entry {
                api::PageEntry::Entry(entry) => entry,
                api::PageEntry::Oversized(_) => unreachable!("entries are small"),
            })
            .collect()
    }

    async fn apply(&mut self, access: &super::super::plugin::SessionAccess, item: api::ViewItem) {
        match item {
            api::ViewItem::Start(start) | api::ViewItem::Reset(start) => {
                self.entries = Self::read(access, &start.root.cut, api::EntryAnchor::Latest).await;
                self.leaf = start.root.cut.leaf;
                self.provisional.clear();
                self.completed.clear();
                for activity in start.activity {
                    match activity.item {
                        api::ViewActivityItem::Observation(observed) => {
                            if let mimir_plugin::session_observation::Event::TextDelta(delta) =
                                observed.observation.event
                            {
                                self.provisional.push_str(&delta.value);
                            }
                        }
                        api::ViewActivityItem::Completed(completion) => {
                            self.completed.push(completion.request_id);
                        }
                        api::ViewActivityItem::Display(_) => {}
                    }
                }
            }
            api::ViewItem::Observation(observed) => {
                if let mimir_plugin::session_observation::Event::TextDelta(delta) =
                    observed.observation.event
                {
                    self.provisional.push_str(&delta.value);
                }
            }
            api::ViewItem::Checkpoint(checkpoint)
                if matches!(checkpoint.cut.journal, api::JournalRef::Root) =>
            {
                let added = match &self.leaf {
                    Some(leaf) => {
                        Self::read(
                            access,
                            &checkpoint.cut,
                            api::EntryAnchor::After(leaf.clone()),
                        )
                        .await
                    }
                    None => Self::read(access, &checkpoint.cut, api::EntryAnchor::Latest).await,
                };
                self.entries.extend(added);
                self.leaf = checkpoint.cut.leaf;
                self.provisional.clear();
            }
            api::ViewItem::Completed(completion) => self.completed.push(completion.request_id),
            _ => {}
        }
    }

    fn text(&self) -> String {
        let saved = self
            .entries
            .iter()
            .map(|entry| serde_json::to_string(&entry.item).unwrap())
            .collect::<String>();
        format!("{saved}{}", self.provisional)
    }
}

fn observed_controller(
    temp: &tempfile::TempDir,
    provider: impl mimir_provider::Provider + 'static,
) -> (crate::runtime::RuntimeHost, Arc<SessionController>) {
    let mut config = crate::session::SessionConfig::with_id(temp.path(), ROOT);
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    let runtime = crate::runtime::RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        crate::runtime::SessionFrontend::Headless,
    );
    let mut host = crate::runtime::SessionHost::for_test(config.clone());
    host.session.attach_agent(Arc::new(
        mimir_agent::Agent::builder()
            .provider(provider)
            .session_id(&config.id)
            .shared_memory(host.memory.clone())
            .observation_broker(host.observation_broker(), config.id.clone(), None)
            .build()
            .unwrap(),
    ));
    let controller = Arc::new(SessionController::new(
        runtime.clone(),
        host,
        Arc::new(Mutex::new(CancellationToken::new())),
    ));
    controller.updates.checkpoint(SessionLeafTarget::Root);
    (runtime, controller)
}

#[tokio::test]
async fn a_view_opened_mid_response_converges_on_native_history_without_duplicates() {
    let temp = tempfile::tempdir().unwrap();
    let streaming = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let (runtime, controller) = observed_controller(
        &temp,
        HeldProvider {
            streaming: streaming.clone(),
            release: release.clone(),
        },
    );
    let access = super::super::plugin::SessionAccess::Ambient(Arc::downgrade(&controller));
    let mut before = access.open_view(api::ViewDetail::Full).unwrap();
    let id = access
        .prompt(
            api::Input {
                references: Vec::new(),
                subagent_mentions: Vec::new(),
                text: "say hello".into(),
                images: Vec::new(),
                skills: Vec::new(),
            },
            api::Delivery::Start,
            None,
        )
        .await
        .unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(5), streaming.notified())
        .await
        .unwrap();
    let prefix = "Hel".repeat(5000);
    let mut early = Rendered::default();
    while early.provisional.len() < prefix.len() {
        let event = tokio::time::timeout(std::time::Duration::from_secs(5), before.next())
            .await
            .unwrap()
            .unwrap();
        early.apply(&access, event.item).await;
    }
    assert_eq!(early.provisional, prefix);
    let mut during = access.open_view(api::ViewDetail::Full).unwrap();
    let mut returned = Rendered::default();
    let start = next(&mut during).await;
    assert!(matches!(&start, api::ViewItem::Start(start) if start.activity.len() < 12));
    returned.apply(&access, start).await;
    assert_eq!(
        returned.provisional, prefix,
        "the returning view is complete while the provider is still held"
    );
    assert!(access.state().await.unwrap().active_request.is_some());
    release.notify_one();

    let mut rendered = Vec::new();
    for (mut view, mut projection) in [(before, early), (during, returned)] {
        let mut last = 0;
        while !projection.completed.contains(&id) {
            let event = tokio::time::timeout(std::time::Duration::from_secs(5), view.next())
                .await
                .unwrap()
                .expect("the view stays open");
            assert!(
                event.position > last || last == 0,
                "positions strictly increase"
            );
            last = event.position;
            projection.apply(&access, event.item).await;
        }
        rendered.push(projection);
    }
    let native = controller
        .memory
        .resume_session(&controller.session_id)
        .await
        .unwrap()
        .display_items
        .iter()
        .map(|entry| entry.entry_id.clone())
        .collect::<Vec<_>>();
    for projection in rendered {
        assert_eq!(
            projection
                .entries
                .iter()
                .map(|entry| entry.id.clone())
                .collect::<Vec<_>>(),
            native,
            "the frontend projection equals native history"
        );
        let text = projection.text();
        assert_eq!(text.matches("Hello").count(), 1, "{text}");
        assert!(projection.provisional.is_empty());
    }
    let completed = access.state().await.unwrap();
    assert!(completed.active_request.is_none());
    controller.retire();
    assert!(
        access.open_view(api::ViewDetail::Full).is_err(),
        "a retiring session opens no views"
    );
    controller.shutdown().await.unwrap();
    runtime.shutdown().await.unwrap();
}

async fn next(view: &mut Box<dyn SessionView>) -> api::ViewItem {
    tokio::time::timeout(std::time::Duration::from_secs(5), view.next())
        .await
        .unwrap()
        .unwrap()
        .item
}

#[tokio::test]
async fn a_view_reports_display_children_state_and_ends_at_retirement() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = crate::session::SessionConfig::with_id(temp.path(), ROOT);
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    let runtime = crate::runtime::RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        crate::runtime::SessionFrontend::Headless,
    );
    let controller = Arc::new(SessionController::new(
        runtime.clone(),
        crate::runtime::SessionHost::for_test(config),
        Arc::new(Mutex::new(CancellationToken::new())),
    ));
    let mut view = controller.open_view(api::ViewDetail::Full).unwrap();
    let api::ViewItem::Start(start) = next(&mut view).await else {
        panic!("a view starts with its capture");
    };
    assert_eq!(start.state.info.id, ROOT);
    assert!(start.children.is_empty());
    assert_eq!(start.root.cut.leaf, None);

    let entry = controller
        .memory
        .append_entries(
            ROOT,
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(mimir_types::Message::user(
                "saved",
            ))],
        )
        .await
        .unwrap()
        .entry_ids
        .remove(0);
    controller
        .updates
        .checkpoint(SessionLeafTarget::entry(&entry));
    let api::ViewItem::Checkpoint(checkpoint) = next(&mut view).await else {
        panic!("a saved cut is published");
    };
    assert_eq!(checkpoint.cut.leaf.as_deref(), Some(entry.as_str()));

    controller.display("transient output");
    assert!(
        matches!(next(&mut view).await, api::ViewItem::Display(text) if text == "transient output")
    );

    let runs = controller.subagents();
    runs.restore(vec![crate::subagents::test_support::delegation_record(
        "agent-child",
        mimir_types::SubagentRunStatus::Completed,
    )]);
    controller.updates.child_changed(&runs, "agent-child");
    let api::ViewItem::Child(child) = next(&mut view).await else {
        panic!("child changes are published");
    };
    let child = details(&child);
    assert_eq!(child.handle, "agent-child");
    assert_eq!(child.attempt, 1);
    assert_eq!(child.activity.as_deref(), Some("completed"));
    assert_eq!(
        child.status,
        mimir_plugin::presentation_types::SubagentRunStatus::Completed
    );
    assert!(
        matches!(&child.cut, Some(api::JournalCut { journal: api::JournalRef::Child(handle), .. }) if handle == "agent-child")
    );

    controller.publish_update(SessionUpdate::State);
    controller.publish_update(SessionUpdate::State);
    let api::ViewItem::State(state) = next(&mut view).await else {
        panic!("state changes are published");
    };
    assert_eq!(state.info.id, ROOT);

    controller.retire();
    assert!(view.next().await.is_none(), "retirement ends the view");
    controller.shutdown().await.unwrap();
    runtime.shutdown().await.unwrap();
}

fn plain_controller(
    temp: &tempfile::TempDir,
) -> (crate::runtime::RuntimeHost, Arc<SessionController>) {
    let mut config = crate::session::SessionConfig::with_id(temp.path(), ROOT);
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    let runtime = crate::runtime::RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        crate::runtime::SessionFrontend::Headless,
    );
    let controller = Arc::new(SessionController::new(
        runtime.clone(),
        crate::runtime::SessionHost::for_test(config),
        Arc::new(Mutex::new(CancellationToken::new())),
    ));
    (runtime, controller)
}

fn captured_through(activity: Vec<api::ViewActivity>, marker: &str) -> Vec<api::ViewItem> {
    let mut items = Vec::new();
    for activity in activity {
        let item = match activity.item {
            api::ViewActivityItem::Observation(value) => api::ViewItem::Observation(value),
            api::ViewActivityItem::Display(value) => api::ViewItem::Display(value),
            api::ViewActivityItem::Completed(value) => api::ViewItem::Completed(value),
        };
        if matches!(&item, api::ViewItem::Completed(value) if value.request_id == marker) {
            return items;
        }
        items.push(item);
    }
    panic!("snapshot must contain completion {marker}");
}

async fn until_completed(view: &mut Box<dyn SessionView>, marker: &str) -> Vec<api::ViewItem> {
    let mut items = Vec::new();
    loop {
        match next(view).await {
            api::ViewItem::Completed(completion) if completion.request_id == marker => {
                return items;
            }
            item => items.push(item),
        }
    }
}

fn marker(controller: &SessionController, id: &str) {
    controller.updates.completed(api::Completion {
        request_id: id.into(),
        stop_reason: "end_turn".into(),
        error: None,
    });
}

fn pending(items: &[api::ViewItem]) -> Vec<Option<String>> {
    use mimir_plugin::session_observation::Event as Observed;
    items
        .iter()
        .filter_map(|item| match item {
            api::ViewItem::State(state) => Some(
                state
                    .user_requests
                    .first()
                    .map(|pending| pending.request.id.clone()),
            ),
            api::ViewItem::Observation(observed) => match &observed.observation.event {
                Observed::UserRequestReady(ready) => Some(Some(ready.request.id.clone())),
                Observed::ToolApprovalRequested(approval) => Some(Some(approval.id.clone())),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn a_view_after_eviction_announces_pending_questions_and_approvals() {
    let temp = tempfile::tempdir().unwrap();
    let (runtime, controller) = plain_controller(&temp);
    controller.updates.checkpoint(SessionLeafTarget::Root);
    for _ in 0..=MAX_RECORDS {
        controller.display("evicted");
    }
    let mut view = controller.open_view(api::ViewDetail::Full).unwrap();
    let api::ViewItem::Start(start) = next(&mut view).await else {
        panic!("views begin with their capture");
    };
    assert_eq!(start.activity.len(), MAX_RECORDS + 1);

    let tools = controller.tool_runtime.state();
    let question = |id: &str| mimir_tools::ask_user::AskUserQuestion {
        id: id.into(),
        prompt: "Which path?".into(),
        allow_multiple: false,
        options: Vec::new(),
    };
    let wait = tools.begin_ask_user(vec![question("path")]);
    let request = wait.request().clone();
    observe(
        &controller.updates,
        source(ROOT, None),
        SessionEvent::Tool(ToolEvent::UserRequestReady {
            tool_call_id: "call-question".into(),
            request: request.clone(),
        }),
    );
    marker(&controller, "after-question");
    let items = until_completed(&mut view, "after-question").await;
    assert!(
        pending(&items).contains(&Some(request.id.clone())),
        "a question pending during recovery is announced: {items:?}"
    );

    assert!(controller.answer_user_request(
        &request.id,
        mimir_tools::ask_user::AskUserResponse {
            answers: vec![mimir_tools::ask_user::AskUserAnswer {
                question_id: "path".into(),
                selected_options: Vec::new(),
                freeform_text: Some("src".into()),
                none_of_above: false,
            }]
        }
    ));
    drop(wait);
    marker(&controller, "after-answer");
    let items = until_completed(&mut view, "after-answer").await;
    assert_eq!(
        pending(&items).last(),
        Some(&None),
        "the answered question leaves pending state: {items:?}"
    );

    let approval = tools.begin_ask_user(vec![question("approve_tool_execution")]);
    let approval_id = approval.request().id.clone();
    observe(
        &controller.updates,
        source(ROOT, None),
        SessionEvent::Tool(ToolEvent::ApprovalRequested {
            id: approval_id.clone(),
            name: "shell".into(),
            questions: vec![question("approve_tool_execution")],
        }),
    );
    marker(&controller, "after-approval");
    let items = until_completed(&mut view, "after-approval").await;
    assert!(
        pending(&items).contains(&Some(approval_id)),
        "an approval pending during recovery is announced: {items:?}"
    );
    drop(approval);
    controller.retire();
    controller.shutdown().await.unwrap();
    runtime.shutdown().await.unwrap();
}

fn open_request(config: &crate::session::SessionConfig) -> crate::runtime::SessionHostOpen {
    crate::runtime::SessionHostOpen {
        session_config: config.clone(),
        mode: mimir_agent::SessionMode::Build,
        frontend: crate::runtime::SessionFrontend::Headless,
        interactive: false,
        connection: None,
        resolve_default: false,
        mcp_servers: Vec::new(),
        require_trace: false,
        tool_extensions: mimir_tools::Extensions::default(),
    }
}

async fn child_page(
    access: &super::super::plugin::SessionAccess,
    cut: &api::JournalCut,
    after: Option<&String>,
) -> Result<Vec<api::DisplayEntry>, SessionError> {
    let page = access
        .read_entries(api::EntrySelection {
            cut: cut.clone(),
            anchor: after.map_or(api::EntryAnchor::Latest, |leaf| {
                api::EntryAnchor::After(leaf.clone())
            }),
            max_entries: 4096,
            max_bytes: 4 * 1024 * 1024,
        })
        .await?;
    Ok(page
        .entries
        .into_iter()
        .map(|entry| match entry {
            api::PageEntry::Entry(entry) => entry,
            api::PageEntry::Oversized(_) => unreachable!("entries are small"),
        })
        .collect())
}

async fn reopened_with_child(
    runtime: &crate::runtime::RuntimeHost,
    config: &crate::session::SessionConfig,
) -> Arc<crate::runtime::session_registry::SessionAttachment> {
    let (owner, _) = runtime
        .open_controller(open_request(config), false)
        .await
        .unwrap();
    owner
        .controller
        .child_journals()
        .append_entries(
            "agent-c",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(mimir_types::Message::user(
                "child brief",
            ))],
        )
        .await
        .unwrap();
    mimir_memory::DelegationStore::new(config.dir.join("delegations"), ROOT)
        .unwrap()
        .append(&crate::subagents::test_support::delegation_record(
            "agent-c",
            mimir_types::SubagentRunStatus::Completed,
        ))
        .await
        .unwrap();
    crate::runtime::session_registry::SessionAttachment::release_plugin(owner)
        .await
        .unwrap();
    runtime
        .open_controller(open_request(config), true)
        .await
        .unwrap()
        .0
}

#[tokio::test]
async fn a_view_never_moves_a_child_cut_backward() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = crate::session::SessionConfig::with_id(temp.path(), ROOT);
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    let runtime = crate::runtime::RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        crate::runtime::SessionFrontend::Headless,
    );
    let owner = reopened_with_child(&runtime, &config).await;
    let controller = owner.controller.clone();
    for answer in ["first answer", "second answer"] {
        let entry = controller
            .child_journals()
            .append_entries(
                "agent-c",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(mimir_types::Message::assistant(
                    answer,
                ))],
            )
            .await
            .unwrap()
            .entry_ids
            .remove(0);
        observe(
            &controller.updates,
            source("agent-c", Some(ROOT)),
            committed(&entry),
        );
    }
    marker(&controller, "after-children");

    let access = super::super::plugin::SessionAccess::Ambient(Arc::downgrade(&controller));
    let mut view = access.open_view(api::ViewDetail::Full).unwrap();
    let api::ViewItem::Start(start) = next(&mut view).await else {
        panic!("views begin with their capture");
    };
    let child = start
        .children
        .iter()
        .map(details)
        .find(|child| child.handle == "agent-c")
        .expect("the restored child is listed");
    let cut = child.cut.clone().expect("the restored journal is readable");
    let mut leaf = cut.leaf.clone();
    let mut shown = child_page(&access, &cut, None).await.unwrap();
    for item in captured_through(start.activity, "after-children") {
        if let api::ViewItem::Checkpoint(checkpoint) = item
            && matches!(&checkpoint.cut.journal, api::JournalRef::Child(handle) if handle == "agent-c")
        {
            let added = child_page(&access, &checkpoint.cut, leaf.as_ref())
                .await
                .unwrap_or_else(|error| {
                    panic!(
                        "checkpoint {:?} does not extend the held cut {leaf:?}: {error:?}",
                        checkpoint.cut.leaf
                    )
                });
            shown.extend(added);
            leaf = checkpoint.cut.leaf;
        }
    }
    let native = controller
        .child_journals()
        .read_display_cut("agent-c", SessionLeafTarget::Default, |cut| {
            cut.entries
                .iter()
                .map(|entry| entry.entry_id.to_string())
                .collect::<Vec<_>>()
        })
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        shown
            .iter()
            .map(|entry| entry.id.clone())
            .collect::<Vec<_>>(),
        native,
        "the child projection equals the child journal without duplicates"
    );
    drop(view);
    owner.release().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[test]
fn retained_delta_suffix_payloads_stay_within_the_byte_bound() {
    let delivery = SessionDelivery::default();
    for index in 0..12 {
        observe(
            &delivery,
            source(ROOT, None),
            SessionEvent::Run(RunEvent::Status(format!(
                "{index}{}",
                "s".repeat(1024 * 1024)
            ))),
        );
    }
    assert!(
        delivery.view_retained_payload() <= MAX_BYTES,
        "large status observations count their real size: {}",
        delivery.view_retained_payload()
    );
    let mut reader = delivery.view_reader_at_head();
    delivery.send((None, SessionUpdate::Display("d".repeat(9 * 1024 * 1024))));
    assert!(
        delivery.view_retained_payload() <= MAX_BYTES,
        "a single record above the bound is not retained: {}",
        delivery.view_retained_payload()
    );
    assert!(
        matches!(futures::executor::block_on(reader.read()), Read::Lagged),
        "a reader of an unretained record restarts explicitly"
    );
}

fn attempt(child: &api::ViewChild) -> u32 {
    match child {
        api::ViewChild::Child(info) => info.attempt,
        api::ViewChild::Oversized(header) => header.attempt,
    }
}

async fn saved_cut(controller: &SessionController, text: &str) -> String {
    let entry = controller
        .memory
        .append_entries(
            ROOT,
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(mimir_types::Message::user(text))],
        )
        .await
        .unwrap()
        .entry_ids
        .remove(0);
    controller
        .updates
        .checkpoint(SessionLeafTarget::entry(&entry));
    entry
}

#[tokio::test]
async fn a_delayed_first_read_captures_state_with_its_cut_and_replays_children_forward() {
    let temp = tempfile::tempdir().unwrap();
    let (runtime, controller) = plain_controller(&temp);
    let runs = controller.subagents();
    child_attempt(&runs, "agent-d", 1, SubagentRunStatus::Completed);
    controller.updates.child_changed(&runs, "agent-d");
    let cut = saved_cut(&controller, "saved").await;
    let mut view = controller.open_view(api::ViewDetail::Full).unwrap();

    // Everything below happens before the reader's first `next`.
    observe(
        &controller.updates,
        source("agent-d", Some(ROOT)),
        text("first"),
    );
    child_attempt(&runs, "agent-d", 2, SubagentRunStatus::Completed);
    controller.updates.child_changed(&runs, "agent-d");
    let mut plan = controller.configuration();
    plan.selected.mode = mimir_agent::SessionMode::Plan;
    *controller.config_pending.lock().unwrap() = Some(plan);
    controller.publish_update(SessionUpdate::State);
    marker(&controller, "after-changes");

    let api::ViewItem::Start(start) = next(&mut view).await else {
        panic!("views begin with their capture");
    };
    assert_eq!(start.root.cut.leaf.as_deref(), Some(cut.as_str()));
    assert_eq!(
        start.state.configuration.mode,
        api::Mode::Plan,
        "state is captured when the start is read, not when the view opened"
    );
    let mut attempts = start.children.iter().map(attempt).collect::<Vec<_>>();
    let mut modes = vec![start.state.configuration.mode];
    for item in captured_through(start.activity, "after-changes") {
        match item {
            api::ViewItem::Child(child) => attempts.push(attempt(&child)),
            api::ViewItem::Observation(observed) => {
                attempts.extend(observed.child_attempt);
            }
            api::ViewItem::State(state) => modes.push(state.configuration.mode),
            _ => {}
        }
    }
    assert_eq!(
        attempts,
        [2, 1],
        "the current header stays at attempt 2; unsaved activity keeps its original attempt 1"
    );
    assert!(
        modes.iter().all(|mode| *mode == api::Mode::Plan),
        "no state older than the start's follows it: {modes:?}"
    );
    controller.retire();
    controller.shutdown().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_start_captures_the_cut_and_children_current_when_it_is_read() {
    let temp = tempfile::tempdir().unwrap();
    let (runtime, controller) = plain_controller(&temp);
    let runs = controller.subagents();
    child_attempt(&runs, "agent-d", 1, SubagentRunStatus::Completed);
    controller.updates.child_changed(&runs, "agent-d");
    saved_cut(&controller, "opened").await;
    let mut view = controller.open_view(api::ViewDetail::Full).unwrap();
    child_attempt(&runs, "agent-d", 2, SubagentRunStatus::Completed);
    controller.updates.child_changed(&runs, "agent-d");
    let later = saved_cut(&controller, "later").await;
    observe(
        &controller.updates,
        source("agent-d", Some(ROOT)),
        text("second"),
    );
    marker(&controller, "after-later");

    let event = tokio::time::timeout(std::time::Duration::from_secs(5), view.next())
        .await
        .unwrap()
        .unwrap();
    let api::ViewItem::Start(start) = event.item else {
        panic!("views begin with their capture");
    };
    assert_eq!(start.root.cut.leaf.as_deref(), Some(later.as_str()));
    assert_eq!(
        start.children.iter().map(attempt).collect::<Vec<_>>(),
        [2],
        "children are those of the captured cut"
    );
    assert!(
        start
            .activity
            .iter()
            .all(|activity| activity.position <= event.position)
    );
    let captured = captured_through(start.activity, "after-later");
    assert!(captured.iter().any(
        |item| matches!(item, api::ViewItem::Observation(value) if value.child_attempt == Some(2))
    ));
    observe(
        &controller.updates,
        source("agent-d", Some(ROOT)),
        text("third"),
    );
    marker(&controller, "after-later");
    let mut positions = vec![event.position];
    let mut attempts = Vec::new();
    loop {
        let event = tokio::time::timeout(std::time::Duration::from_secs(5), view.next())
            .await
            .unwrap()
            .unwrap();
        positions.push(event.position);
        match event.item {
            api::ViewItem::Completed(completion) if completion.request_id == "after-later" => break,
            api::ViewItem::Child(child) => attempts.push(attempt(&child)),
            api::ViewItem::Observation(observed) => attempts.extend(observed.child_attempt),
            api::ViewItem::Checkpoint(_) | api::ViewItem::State(_) => {
                panic!("nothing captured by the start is replayed")
            }
            _ => {}
        }
    }
    assert_eq!(attempts, [2]);
    assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));
    controller.retire();
    controller.shutdown().await.unwrap();
    runtime.shutdown().await.unwrap();
}

/// Branch A is active and published; returns the leaves of A and B.
async fn branched_controller(
    temp: &tempfile::TempDir,
) -> (
    crate::runtime::RuntimeHost,
    Arc<SessionController>,
    String,
    String,
) {
    let (runtime, controller) = observed_controller(
        temp,
        HeldProvider {
            streaming: Arc::new(tokio::sync::Notify::new()),
            release: Arc::new(tokio::sync::Notify::new()),
        },
    );
    let mut leaves = Vec::new();
    for branch in ["b", "a"] {
        leaves.push(
            controller
                .memory
                .append_entries(
                    ROOT,
                    SessionAppendParent::Target(SessionLeafTarget::Root),
                    &[
                        SessionAppendItem::Message(mimir_types::Message::user(format!(
                            "branch {branch}"
                        ))),
                        SessionAppendItem::Mode(if branch == "b" {
                            mimir_agent::SessionMode::Plan
                        } else {
                            mimir_agent::SessionMode::Build
                        }),
                        SessionAppendItem::PlanLifecycle(mimir_memory::SessionPlanLifecycle {
                            artifact: mimir_types::PlanArtifactIdentity::new(
                                format!("plan-{branch}"),
                                branch,
                                format!("Plan {branch}"),
                            ),
                            status: mimir_memory::PlanLifecycleStatus::ReviewPending,
                            fingerprint: "0".repeat(64),
                            markdown: None,
                        }),
                    ],
                )
                .await
                .unwrap()
                .entry_ids
                .pop()
                .unwrap(),
        );
    }
    let (leaf_b, leaf_a) = (leaves.remove(0), leaves.remove(0));
    controller
        .updates
        .checkpoint(SessionLeafTarget::entry(&leaf_a));
    (runtime, controller, leaf_a, leaf_b)
}

async fn plan_at(
    access: &super::super::plugin::SessionAccess,
    cut: &api::JournalCut,
) -> Option<String> {
    Rendered::read(access, cut, api::EntryAnchor::Latest)
        .await
        .into_iter()
        .rev()
        .find_map(|entry| match entry.item {
            api::DisplayItem::PlanLifecycle(plan) => Some(plan.plan_id),
            _ => None,
        })
}

async fn navigate(controller: &Arc<SessionController>, leaf: &str) {
    let mut updates = controller.subscribe();
    controller
        .navigate_tree(mimir_agent::TreeNavigationRequest {
            target: mimir_agent::TreeNavigationTarget::Selection(leaf.into()),
            from: None,
            summary: mimir_agent::TreeSummaryMode::None,
        })
        .unwrap();
    loop {
        if let SessionUpdate::Finished(result) = updates.recv().await.unwrap().1 {
            result.unwrap();
            return;
        }
    }
}

async fn coherent_through(
    access: &super::super::plugin::SessionAccess,
    view: &mut Box<dyn SessionView>,
    mut cut: api::JournalCut,
    marker: &str,
) -> Vec<(Option<String>, api::Mode)> {
    let mut seen = Vec::new();
    for item in until_completed(view, marker).await {
        let state = match item {
            api::ViewItem::Reset(start) => {
                assert!(
                    start.state.info.updated_at.is_some(),
                    "a branch reset carries its newest entry time"
                );
                cut = start.root.cut;
                start.state
            }
            api::ViewItem::Checkpoint(checkpoint)
                if matches!(checkpoint.cut.journal, api::JournalRef::Root) =>
            {
                cut = checkpoint.cut;
                continue;
            }
            api::ViewItem::State(state) => state,
            _ => continue,
        };
        let plan = state.plan.map(|plan| plan.id);
        assert_eq!(
            plan,
            plan_at(access, &cut).await,
            "state belongs to the branch of the reader's cut {cut:?}"
        );
        seen.push((plan, state.configuration.mode));
    }
    seen
}

#[tokio::test]
async fn a_first_read_after_a_branch_change_reads_state_from_its_own_cut() {
    let temp = tempfile::tempdir().unwrap();
    let (runtime, controller, _, leaf_b) = branched_controller(&temp).await;
    let access = super::super::plugin::SessionAccess::Ambient(Arc::downgrade(&controller));
    let mut early = access.open_view(api::ViewDetail::Full).unwrap();
    let api::ViewItem::Start(before) = next(&mut early).await else {
        panic!("views begin with their capture");
    };
    assert_eq!(
        before.state.plan.map(|plan| plan.id).as_deref(),
        Some("plan-a")
    );
    let mut late = access.open_view(api::ViewDetail::Full).unwrap();
    navigate(&controller, &leaf_b).await;
    marker(&controller, "after-navigation");

    let api::ViewItem::Start(start) = next(&mut late).await else {
        panic!("views begin with their capture");
    };
    assert_eq!(
        start.state.plan.clone().map(|plan| plan.id),
        plan_at(&access, &start.root.cut).await,
        "the start's plan is the plan saved at its own root cut"
    );
    assert_eq!(
        (
            start.state.plan.as_ref().map(|plan| plan.id.as_str()),
            start.state.configuration.mode
        ),
        (Some("plan-b"), api::Mode::Plan),
        "a start read after the change captures the moved branch whole"
    );
    captured_through(start.activity, "after-navigation");
    let seen = coherent_through(&access, &mut early, before.root.cut, "after-navigation").await;
    assert_eq!(
        seen.first(),
        Some(&(Some("plan-b".into()), api::Mode::Plan)),
        "the earlier reader's first state after the change is its reset: {seen:?}"
    );
    controller.retire();
    controller.shutdown().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_navigation_that_moves_nothing_ends_the_branch_change() {
    let temp = tempfile::tempdir().unwrap();
    let (runtime, controller, _, _) = branched_controller(&temp).await;
    let access = super::super::plugin::SessionAccess::Ambient(Arc::downgrade(&controller));
    let mut view = access.open_view(api::ViewDetail::Full).unwrap();
    let mut updates = controller.subscribe();
    controller
        .navigate_tree(mimir_agent::TreeNavigationRequest {
            target: mimir_agent::TreeNavigationTarget::Selection("missing-entry".into()),
            from: None,
            summary: mimir_agent::TreeSummaryMode::None,
        })
        .unwrap();
    loop {
        if let SessionUpdate::Finished(result) = updates.recv().await.unwrap().1 {
            assert!(result.is_err(), "the target does not exist");
            break;
        }
    }
    marker(&controller, "after-failure");
    let api::ViewItem::Start(start) = next(&mut view).await else {
        panic!("a reader is not held by a branch change that ended");
    };
    assert_eq!(
        start.state.plan.map(|plan| plan.id).as_deref(),
        Some("plan-a")
    );
    let items = captured_through(start.activity, "after-failure");
    assert!(
        !items
            .iter()
            .any(|item| matches!(item, api::ViewItem::Reset(_))),
        "nothing moved, so nothing resets: {items:?}"
    );
    controller.retire();
    controller.shutdown().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[test]
fn state_changes_are_announced_after_the_previous_state_was_read() {
    let delivery = SessionDelivery::default();
    let mut reader = delivery.view_reader_at_head();
    delivery.send((None, SessionUpdate::State));
    assert_eq!(drain(&mut reader), ["state"]);
    delivery.send((None, SessionUpdate::State));
    assert_eq!(drain(&mut reader), ["state"]);
}

#[tokio::test]
async fn an_evicted_state_cannot_cross_a_branch_barrier() {
    let delivery = SessionDelivery::default();
    delivery.checkpoint(SessionLeafTarget::entry("a"));
    let mut reader = delivery.view_reader_at_head();
    delivery.send((None, SessionUpdate::State));
    let position = delivery.view_head() - 1;
    assert_eq!(drain(&mut reader), ["state"]);
    let change = delivery.change_branch();
    let mut state = Box::pin(reader.state_branch(position));
    assert!(futures::poll!(state.as_mut()).is_pending());
    change.reset(
        &SessionLeafTarget::entry("b"),
        state_with_plan(Some("plan-b")),
    );
    for _ in 0..MAX_RECORDS {
        delivery.send((
            None,
            SessionUpdate::Display("evict the old state and reset".into()),
        ));
    }
    assert_eq!(state.await, None);
    assert!(matches!(reader.read().await, Read::Lagged));
}

#[test]
fn a_slow_reader_rebuilds_from_each_reset_with_the_state_captured_for_it() {
    let delivery = SessionDelivery::default();
    let mut reader = delivery.view_reader_at_head();
    delivery.send((None, SessionUpdate::State));
    delivery.change_branch().reset(
        &SessionLeafTarget::entry("b"),
        state_with_plan(Some("plan-b")),
    );
    delivery.completed(api::Completion {
        request_id: "on-b".into(),
        stop_reason: "end_turn".into(),
        error: None,
    });
    delivery.change_branch().reset(
        &SessionLeafTarget::entry("c"),
        state_with_plan(Some("plan-c")),
    );
    assert_eq!(
        drain(&mut reader),
        [
            "state",
            "reset Some(\"b\") Some(\"plan-b\")",
            "completed on-b",
            "reset Some(\"c\") Some(\"plan-c\")",
        ],
        "a superseded reset keeps its own state, and nothing between resets is skipped"
    );
    let mut reader = delivery.view_reader_at_head();
    delivery.send((None, SessionUpdate::State));
    let position = delivery.view_head() - 1;
    assert!(reader.try_read().is_some());
    let (_, revision) = futures::executor::block_on(reader.capture(None)).unwrap();
    assert_eq!(
        futures::executor::block_on(reader.state_branch(position)),
        Some(revision),
        "a current state record is read on the settled branch"
    );
    delivery
        .change_branch()
        .reset(&SessionLeafTarget::entry("d"), state_with_plan(None));
    assert_eq!(
        futures::executor::block_on(reader.state_branch(position)),
        None,
        "a state record before a reset is superseded by it"
    );
}

#[tokio::test]
async fn readers_read_no_state_while_the_branch_moves() {
    let delivery = SessionDelivery::default();
    delivery.checkpoint(SessionLeafTarget::entry("a"));
    let change = delivery.change_branch();
    let mut opened = delivery.open_view();
    let mut capture = Box::pin(opened.capture(None));
    assert!(
        futures::poll!(capture.as_mut()).is_pending(),
        "a start waits for the branch change"
    );
    delivery.send((None, SessionUpdate::State));
    let reader = delivery.view_reader_at_head();
    let state = delivery.view_head() - 1;
    let mut state_read = Box::pin(reader.state_branch(state));
    assert!(futures::poll!(state_read.as_mut()).is_pending());
    drop(state_read);
    change.reset(
        &SessionLeafTarget::entry("b"),
        state_with_plan(Some("plan-b")),
    );
    let (start, branch) = tokio::time::timeout(std::time::Duration::from_secs(5), capture)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(start.root.leaf.as_deref(), Some("b"));
    assert_eq!(branch % 2, 0);
    assert_eq!(
        reader.state_branch(state).await,
        None,
        "state published during the change is superseded by its reset"
    );

    let change = delivery.change_branch();
    let mut opened = delivery.open_view();
    let mut capture = Box::pin(opened.capture(None));
    assert!(futures::poll!(capture.as_mut()).is_pending());
    drop(change);
    let (start, _) = tokio::time::timeout(std::time::Duration::from_secs(5), capture)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        start.root.leaf.as_deref(),
        Some("b"),
        "a change that moved nothing releases readers on the same cut"
    );
}

fn huge_child(handle: &str) -> SubagentSnapshot {
    SubagentSnapshot {
        attempt: 1,
        id: handle.into(),
        agent: "explore".into(),
        model: None,
        description: "d".repeat(9 * 1024 * 1024),
        continued: false,
        status: SubagentRunStatus::Running,
        background: true,
        parent_invocation_id: None,
        turns: 0,
        timeout: None,
        remaining: None,
        phase: "run".into(),
        tool_uses: 0,
        tokens: 0,
        context_percent: 0.0,
        compactions: 0,
        elapsed: std::time::Duration::ZERO,
        activity: String::new(),
    }
}

fn assert_bounded(delivery: &SessionDelivery, context: &str) {
    let retained = delivery.view_retained_payload();
    let accounted = delivery.view_accounted();
    assert!(
        retained <= accounted && accounted <= MAX_BYTES,
        "{context}: retained {retained}, accounted {accounted}"
    );
}

#[test]
fn a_huge_reported_child_is_published_as_a_header_and_kept_canonically() {
    let delivery = SessionDelivery::default();
    let runs = SubagentRuns::new(ROOT, 1, |_| {});
    let mut reader = delivery.view_reader_at_head();
    runs.insert_snapshot_for_test(huge_child("agent-huge"));
    delivery.child_changed(&runs, "agent-huge");
    assert_bounded(&delivery, "a published child counts its whole payload");
    runs.insert_snapshot_for_test(SubagentSnapshot {
        status: SubagentRunStatus::Completed,
        ..huge_child("agent-huge")
    });
    delivery.child_changed(&runs, "agent-huge");
    delivery.checkpoint(SessionLeafTarget::entry("after-child"));
    for _ in 0..MAX_RECORDS {
        delivery.send((None, SessionUpdate::Display("evicts".into())));
    }
    assert_bounded(&delivery, "the current child outlives its evicted records");
    let (_, start) = open(&delivery);
    let [(version, cut)] = start.children.as_slice() else {
        panic!("the child is listed");
    };
    let api::ViewChild::Oversized(header) = version.to_wit(cut) else {
        panic!("details beyond the view's bound are surfaced as a header");
    };
    assert_eq!(
        (header.handle.as_str(), header.attempt, header.status),
        (
            "agent-huge",
            1,
            mimir_plugin::presentation_types::SubagentRunStatus::Completed
        ),
        "its lifecycle stays exact"
    );
    assert!(
        header.bytes > 9 * 1024 * 1024,
        "it names the size to expect"
    );
    assert!(
        drain(&mut reader).is_empty(),
        "the reader of evicted records restarts"
    );
    assert_eq!(
        runs.child("agent-huge").unwrap().snapshot.description.len(),
        9 * 1024 * 1024,
        "the canonical child keeps its description"
    );
}

#[test]
fn a_huge_restored_child_is_published_as_a_header() {
    let delivery = SessionDelivery::default();
    delivery.seed_child(
        &crate::subagents::runs::ChildView {
            snapshot: huge_child("agent-restored"),
            completion_pending: false,
            can_modify_workspace: None,
            ended_by: None,
        },
        ChildCut::Saved(Some("child-leaf".into())),
    );
    delivery.checkpoint(SessionLeafTarget::entry("first-cut"));
    assert_bounded(&delivery, "a restored child counts its whole payload");
    let (_, start) = open(&delivery);
    let [(version, cut)] = start.children.as_slice() else {
        panic!("the restored child is listed");
    };
    let api::ViewChild::Oversized(header) = version.to_wit(cut) else {
        panic!("details beyond the view's bound are surfaced as a header");
    };
    assert_eq!(
        header.cut.and_then(|cut| cut.leaf).as_deref(),
        Some("child-leaf"),
        "its saved cut stays exact"
    );
}

#[test]
fn children_share_the_view_bound_and_ordinary_children_stay_whole() {
    let delivery = SessionDelivery::default();
    let runs = SubagentRuns::new(ROOT, 1, |_| {});
    for index in 0..8 {
        runs.insert_snapshot_for_test(SubagentSnapshot {
            description: "d".repeat(1024 * 1024),
            ..huge_child(&format!("agent-{index}"))
        });
        delivery.child_changed(&runs, &format!("agent-{index}"));
        assert_bounded(&delivery, "every child counts against one bound");
    }
    child_attempt(&runs, "agent-small", 1, SubagentRunStatus::Running);
    delivery.child_changed(&runs, "agent-small");
    delivery.checkpoint(SessionLeafTarget::entry("after-children"));
    let (_, start) = open(&delivery);
    let whole = start
        .children
        .iter()
        .filter(|(version, cut)| matches!(version.to_wit(cut), api::ViewChild::Child(_)))
        .count();
    assert!(
        (1..9).contains(&whole),
        "children beyond the shared bound become headers, small ones fit: {whole}"
    );
    assert!(matches!(
        start.children.last().map(|(version, cut)| version.to_wit(cut)),
        Some(api::ViewChild::Child(info)) if info.handle == "agent-small"
    ));
}

#[tokio::test]
async fn a_restored_child_whose_journal_cannot_be_read_is_not_listed_as_empty() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = crate::session::SessionConfig::with_id(temp.path(), ROOT);
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    let runtime = crate::runtime::RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        crate::runtime::SessionFrontend::Headless,
    );
    let (owner, _) = runtime
        .open_controller(open_request(&config), false)
        .await
        .unwrap();
    let journal = owner.controller.child_journals().session_path("agent-c");
    std::fs::create_dir_all(journal.parent().unwrap()).unwrap();
    std::fs::write(&journal, "not a journal\n").unwrap();
    mimir_memory::DelegationStore::new(config.dir.join("delegations"), ROOT)
        .unwrap()
        .append(&crate::subagents::test_support::delegation_record(
            "agent-c",
            mimir_types::SubagentRunStatus::Completed,
        ))
        .await
        .unwrap();
    crate::runtime::session_registry::SessionAttachment::release_plugin(owner)
        .await
        .unwrap();
    let owner = runtime
        .open_controller(open_request(&config), true)
        .await
        .unwrap()
        .0;
    let mut view = owner.controller.open_view(api::ViewDetail::Full).unwrap();
    let api::ViewItem::Start(start) = next(&mut view).await else {
        panic!("views begin with their capture");
    };
    let child = start
        .children
        .iter()
        .map(details)
        .find(|child| child.handle == "agent-c")
        .expect("the restored child is listed");
    assert!(
        child.cut.is_none(),
        "an unreadable journal is listed without a cut, never as an empty one: {:?}",
        child.cut
    );
    assert!(
        matches!(
            owner.controller.view_children().await,
            Err(SessionError::Failed(message)) if message.contains("child journal")
        ),
        "the detail read reports why"
    );
    drop(view);
    owner.release().await.unwrap();
    runtime.shutdown().await.unwrap();
}
