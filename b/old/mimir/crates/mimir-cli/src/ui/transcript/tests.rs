// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::time::{Duration, Instant};

use ratatui::text::Line;

use mimir_types::{
    Message, SubagentRunPresentation, SubagentRunStatus, ThinkingKind,
    USER_SELECTED_MENTION_RANGES_KEY,
};

use mimir_agent::HistoryCheckpointPhase;
use mimir_agent::events::StreamEvent;
use mimir_memory::SessionCompactionTrigger;
use mimir_tools::{Tool, ToolDisplayKind, ToolOutputProfile, ToolPresentation};

use crate::{
    app::App,
    state::{
        ThinkingPart, ToolCall, ToolStartedUpdate, Turn, TurnPart, TurnRole,
        finished_tool_for_test, turns_from_messages,
    },
    ui::theme,
};

use super::{
    TranscriptRenderCache,
    cell::{StreamingAssistantMessageCache, ThinkingState, TranscriptCell},
    prepare_transcript_viewport, pulse_pending_headers,
    tool::ToolOutputMode,
    turn::{PartsRenderCache, render_live_parts_segments_with_cache, render_parts, turn_lines},
};

fn all_viewport_lines(
    app: &App,
    width: u16,
    cache: &mut TranscriptRenderCache,
) -> Vec<Line<'static>> {
    prepare_transcript_viewport(app, width, cache, 0, u16::MAX).visible_lines
}

fn rendered_text(lines: &[Line<'_>]) -> String {
    lines
        .iter()
        .flat_map(|line| line.spans.iter())
        .map(|span| span.content.as_ref())
        .collect()
}

fn line_text(line: &Line<'_>) -> String {
    line.spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect()
}

#[test]
#[expect(
    clippy::single_range_in_vec_init,
    reason = "this is one selected mention span, intentionally an array containing a range"
)]
fn persisted_user_mention_range_replays_and_renders_exact_occurrence() {
    let messages = [Message::user_with_details(
        "first @explore then @explore",
        serde_json::json!({
            USER_SELECTED_MENTION_RANGES_KEY: [{ "start": 20, "end": 28 }]
        }),
    )];
    let turns = turns_from_messages(&messages);
    let [turn] = turns.as_slice() else {
        panic!("one replayed user turn");
    };
    let [TurnPart::Text(text)] = turn.parts.as_slice() else {
        panic!("replayed text part");
    };
    assert_eq!(text.selected_mention_ranges(), &[20..28]);

    let lines = turn_lines(turn, 100);
    let selected = lines[0]
        .spans
        .iter()
        .find(|span| span.content.as_ref() == "@explore")
        .expect("selected occurrence span");
    assert_eq!(selected.style, theme::reference_mention_style());
    let unselected = lines[0]
        .spans
        .iter()
        .find(|span| span.content.contains("first @explore then "))
        .expect("unselected duplicate span");
    assert_eq!(unselected.style, theme::body_style());
}

fn streaming_assistant_lines(
    content: &str,
    width: u16,
    cache: &mut StreamingAssistantMessageCache,
) -> Vec<Line<'static>> {
    TranscriptCell::Assistant { content }
        .display_line_segments_streaming(width, cache)
        .into_iter()
        .flat_map(|segment| segment.lines.iter().cloned().collect::<Vec<_>>())
        .collect()
}

fn stream_text(app: &mut App, index: usize, text: &str) {
    app.state.apply_stream_event(&StreamEvent::TextDelta {
        index,
        text: text.to_string(),
    });
}

fn stream_thinking(app: &mut App, index: usize, thinking: &str, kind: ThinkingKind) {
    app.state.apply_stream_event(&StreamEvent::ThinkingDelta {
        index,
        thinking: thinking.to_string(),
        kind,
    });
}

fn finished_tool(id: &str, name: &str, input: &serde_json::Value, output: &str) -> ToolCall {
    let presentation = match name {
        "shell" => mimir_tools::shell::ShellTool.presentation(input),
        _ => ToolPresentation::new(ToolDisplayKind::Generic, name),
    };
    let mut tool = ToolCall::running(id, name, input, presentation.clone());
    tool.finish(&finished_tool_for_test(
        id,
        name,
        output,
        false,
        ToolOutputProfile::default(),
        presentation,
        None,
    ));
    if name == "shell" {
        tool.shell_execution =
            mimir_tools::ShellExecutionMetadata::from_metadata(&serde_json::json!({
                "command": tool.input.command.as_deref().unwrap_or_default(),
                "status": "completed", "exitCode": 0, "outputEmpty": output.is_empty(),
            }));
    }
    tool
}

fn started(
    id: &str,
    name: &str,
    input: &serde_json::Value,
    presentation: mimir_tools::ToolPresentation,
) -> ToolStartedUpdate {
    ToolStartedUpdate::from_arguments(id, name, input, presentation)
}

fn finished(
    id: &str,
    name: &str,
    output: &str,
    is_error: bool,
    presentation: ToolPresentation,
) -> mimir_agent::FinishedTool {
    finished_tool_for_test(
        id,
        name,
        output,
        is_error,
        ToolOutputProfile::default(),
        presentation,
        None,
    )
}
fn compaction_outcome() -> crate::state::HistoryCheckpointNotice {
    crate::state::HistoryCheckpointNotice {
        checkpoint_id: Some("checkpoint-1".to_string()),
        trigger: SessionCompactionTrigger::Manual,
        phase: HistoryCheckpointPhase::Applied,
        reason: None,
        messages: vec![mimir_types::Message::user("persisted checkpoint")],
        before_request_tokens: None,
        after_request_tokens: None,

        measurement_basis: None,
    }
}

#[tokio::test]
async fn transcript_cache_does_not_reuse_turn_lines_across_sessions() {
    let mut first = App::new();
    let mut second = App::new();
    let mut cache = TranscriptRenderCache::default();
    first.state.push_user("old session prompt");
    second.state.push_user("new session prompt");

    let _ = all_viewport_lines(&first, 40, &mut cache);
    let lines = all_viewport_lines(&second, 40, &mut cache);
    let rendered = rendered_text(&lines);

    assert!(rendered.contains("new session prompt"));
    assert!(!rendered.contains("old session prompt"));
}

#[tokio::test]
async fn rendered_thinking_stop_preserves_history_rows() {
    use ratatui::{buffer::Buffer, layout::Rect};
    for (width, height) in [(80, 24), (40, 24), (24, 18)] {
        let mut app = App::new();
        app.state
            .transcript
            .replace_history(&[Message::user("history alpha\nhistory beta\nhistory gamma")]);
        app.state.view.begin_stream();
        stream_thinking(&mut app, 0, "late summary", ThinkingKind::Summary);
        let area = Rect::new(0, 0, width, height);
        let mut active = Buffer::empty(area);
        crate::ui::render_app_for_test(&mut app, area, &mut active);
        app.state
            .apply_stream_event(&StreamEvent::ContentBlockStop { index: 0 });
        let mut stopped = Buffer::empty(area);
        crate::ui::render_app_for_test(&mut app, area, &mut stopped);
        let rows = |buffer: &Buffer| {
            (0..height)
                .map(|y| {
                    (0..width)
                        .map(|x| buffer[(x, y)].symbol())
                        .collect::<String>()
                })
                .collect::<Vec<_>>()
        };
        let active = rows(&active);
        let stopped = rows(&stopped);
        let thinking_row = active
            .iter()
            .position(|row| row.contains("Thinking"))
            .unwrap();
        let thought_row = stopped
            .iter()
            .position(|row| row.contains("Thought"))
            .unwrap();
        assert_eq!(thinking_row, thought_row, "width={width}");
        for text in ["history alpha", "history beta", "history gamma"] {
            let before = active.iter().position(|row| row.contains(text)).unwrap();
            let after = stopped.iter().position(|row| row.contains(text)).unwrap();
            assert_eq!(before, after, "{text} moved at width={width}");
        }
        println!("THINKING_FRAME {width}x{height}\n{}", active.join("\n"));
        println!("THOUGHT_FRAME {width}x{height}\n{}", stopped.join("\n"));
    }
}

#[test]
fn turn_lines_preserves_text_tool_text_order() {
    let turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![
            TurnPart::Text("before".into()),
            TurnPart::Tool(finished_tool(
                "tool-1",
                "shell",
                &serde_json::json!({ "command": "echo ok" }),
                "ok",
            )),
            TurnPart::Text("after".into()),
        ],
    };

    let rendered = turn_lines(&turn, 80)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    let before = rendered
        .iter()
        .position(|line| line.contains("before"))
        .expect("assistant text before tool should render");
    let tool = rendered
        .iter()
        .position(|line| line.contains("echo ok"))
        .expect("tool should render");
    let after = rendered
        .iter()
        .position(|line| line.contains("after"))
        .expect("assistant text after tool should render");

    assert!(before < tool);
    assert!(tool < after);
    assert_eq!(rendered[before], "before");
    assert_eq!(rendered[tool], "◆︎ Ran echo ok");
    assert_eq!(rendered[after], "after");
    assert_eq!(rendered[tool - 1], "");
    assert_eq!(rendered[tool + 2], "");
}

#[test]
fn shell_call_left_running_in_the_background_reads_started() {
    let mut tool = finished_tool(
        "tool-1",
        "shell",
        &serde_json::json!({ "command": "sleep 40; echo done" }),
        "",
    );
    tool.shell_execution = mimir_tools::ShellExecutionMetadata::from_metadata(&serde_json::json!({
        "command": "sleep 40; echo done",
        "status": "running", "sessionId": 9165, "outputEmpty": true,
    }));
    let turn = Turn {
        role: TurnRole::Assistant,
        parts: vec![TurnPart::Tool(tool)],
    };

    let rendered = turn_lines(&turn, 80)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(
        rendered
            .iter()
            .any(|line| line == "◆︎ Started sleep 40; echo done"),
        "{rendered:?}"
    );
}

fn workflow_items() -> Vec<mimir_tools::status_update::StatusItem> {
    use mimir_tools::status_update::{StatusItem, StatusItemStatus};

    [
        StatusItemStatus::Completed,
        StatusItemStatus::InProgress,
        StatusItemStatus::Pending,
        StatusItemStatus::Failed,
        StatusItemStatus::Cancelled,
        StatusItemStatus::Pending,
        StatusItemStatus::InProgress,
        StatusItemStatus::Completed,
        StatusItemStatus::Pending,
        StatusItemStatus::Pending,
    ]
    .into_iter()
    .enumerate()
    .map(|(index, status)| StatusItem {
        step: format!("Task {} 界 café e\u{301} full label ending", index + 1),
        active_form: format!("Working {} 界 café e\u{301} active label ending", index + 1),
        status,
        blocked_by: if index == 8 { vec![2, 7] } else { Vec::new() },
    })
    .collect()
}

#[tokio::test]
async fn ctrl_t_current_workflow_survives_compaction_and_does_not_leak_across_sessions() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    stream_text(&mut app, 0, "before compression");
    app.state.commit_assistant();
    app.state.status.set_items(workflow_items(), 0, 0);
    app.state.open_latest_assistant_transcript();
    assert!(rendered_text(&all_viewport_lines(&app, 80, &mut cache)).contains("Working 7"));

    app.state
        .transcript
        .replace_history(&[Message::assistant("retained summary")]);
    app.state.transcript.turns.push(Turn {
        role: TurnRole::System,
        parts: vec![TurnPart::Checkpoint(compaction_outcome())],
    });
    app.state.open_latest_assistant_transcript();
    let compacted = rendered_text(&all_viewport_lines(&app, 80, &mut cache));
    assert!(compacted.contains("Current workflow"), "{compacted}");
    assert!(compacted.contains("Task 10"));
    assert!(!compacted.contains("before compression"));

    let mut second = App::new();
    second.state.open_latest_assistant_transcript();
    let fresh = rendered_text(&all_viewport_lines(&second, 80, &mut cache));
    assert!(fresh.contains("No response transcript yet"));
    assert!(!fresh.contains("Current workflow"));
    second.state.status.set_items(
        vec![mimir_tools::status_update::StatusItem {
            step: "New session task".into(),
            active_form: "New session working".into(),
            status: mimir_tools::status_update::StatusItemStatus::InProgress,
            blocked_by: vec![],
        }],
        0,
        0,
    );
    let new = rendered_text(&all_viewport_lines(&second, 80, &mut cache));
    assert!(new.contains("New session working"), "{new}");
    assert!(!new.contains("Task 10"));
}

#[test]
fn styled_and_interrupted_calls_render_the_same_live_and_on_replay() {
    let start = ToolPresentation::new(ToolDisplayKind::Generic, "Create task");
    let style = |item: &str| mimir_types::ToolRowStyle {
        title: Some("Creating task".into()),
        quiet: false,
        group: Some(mimir_types::ToolRowGroup {
            key: "tasks".into(),
            label: "Started tasks".into(),
            item: item.into(),
        }),
        subagent: None,
    };
    let calls = [
        ("a", "Bug fix PR", false),
        ("b", "SFT comparison", false),
        ("c", "Eval", true),
    ];
    let mut live = crate::state::TranscriptState::default();
    let mut messages = Vec::new();
    let mut results = Vec::new();
    for (id, item, interrupted) in calls {
        live.start_tool(started(
            id,
            "create_task",
            &serde_json::json!({}),
            start.clone(),
        ));
        assert!(live.style_tool(id, &style(item)));
        if id == "a" {
            let running = render_parts(
                live.progressing_parts(),
                80,
                ToolOutputMode::Preview,
                ThinkingState::Streaming,
            );
            assert_eq!(line_text(&running[0]), "◆︎ Creating task");
        }
        let mut presentation = start.clone();
        style(item).apply(&mut presentation);
        let mut finished = finished(id, "create_task", "raw result", interrupted, presentation);
        if interrupted {
            finished.details["interrupted"] = serde_json::json!(true);
        }
        messages.push(
            mimir_types::ToolInvocationStart {
                tool_call_id: id.into(),
                tool_name: "create_task".into(),
                input: serde_json::json!({}),
                invocation: mimir_types::ToolInvocation {
                    id: id.into(),
                    start: start.clone(),
                },
            }
            .message(),
        );
        results.push(Message::ToolResult(mimir_types::ToolResultMessage {
            tool_call_id: id.into(),
            tool_name: "create_task".into(),
            invocation_id: Some(id.into()),
            presentation: Some(finished.presentation.clone()),
            display_content: Vec::new(),
            content: mimir_types::ToolResultContent::Text(finished.result.clone()),
            is_error: finished.is_error,
            details: finished.details.clone(),
            outcome: None,
        }));
        live.finish_tool(&finished);
    }
    assert!(live.commit_assistant());
    messages.extend(results);
    let replayed = turns_from_messages(&messages);

    let live_rows = turn_lines(&live.turns[0], 80)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let replayed_turn = Turn {
        role: TurnRole::Assistant,
        parts: replayed.into_iter().flat_map(|turn| turn.parts).collect(),
    };
    let replayed_rows = turn_lines(&replayed_turn, 80)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert_eq!(live_rows, replayed_rows);
    assert_eq!(
        live_rows,
        [
            "◆︎ Started tasks · Bug fix PR, SFT comparison",
            "",
            "◆︎ Create task · interrupted"
        ]
    );
}

#[test]
fn replayed_thinking_folds_into_the_call_it_preceded() {
    let start = ToolPresentation::new(ToolDisplayKind::Generic, "Create task");
    let finished = finished("a", "create_task", "raw", false, start.clone());
    let messages = [
        Message::assistant_blocks(vec![
            mimir_types::ContentBlock::Thinking {
                thinking: "**Planning**".into(),
                kind: mimir_types::ThinkingKind::Summary,
                duration_ms: 8_000,
                provider_metadata: mimir_types::ProviderMetadata::default(),
                signature: "sig".into(),
            },
            mimir_types::ContentBlock::ToolCall {
                invocation: None,
                id: "a".into(),
                name: "create_task".into(),
                arguments: serde_json::json!({}),
                raw_arguments: None,
                provider_data: serde_json::Value::Null,
                provider_metadata: mimir_types::ProviderMetadata::default(),
            },
        ]),
        mimir_types::ToolInvocationStart {
            tool_call_id: "a".into(),
            tool_name: "create_task".into(),
            input: serde_json::json!({}),
            invocation: mimir_types::ToolInvocation {
                id: "a".into(),
                start,
            },
        }
        .message(),
        Message::ToolResult(mimir_types::ToolResultMessage {
            tool_call_id: "a".into(),
            tool_name: "create_task".into(),
            invocation_id: Some("a".into()),
            presentation: Some(finished.presentation.clone()),
            display_content: Vec::new(),
            content: mimir_types::ToolResultContent::Text(finished.result.clone()),
            is_error: false,
            details: finished.details.clone(),
            outcome: None,
        }),
    ];

    let replayed = turns_from_messages(&messages);
    assert_eq!(replayed.len(), 1);
    let first = line_text(&turn_lines(&replayed[0], 80)[0]);
    assert!(first.starts_with("◆︎ Create task"), "{first}");
    assert!(first.ends_with("∴︎ 8s"), "{first}");
}

#[tokio::test]
async fn transcript_cache_reuses_committed_preview_segments_while_streaming() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();
    app.state.push_user("hello");

    let _ = all_viewport_lines(&app, 40, &mut cache);
    assert_eq!(cache.committed_preview_render_count(), 1);

    app.state.begin_stream();
    stream_text(&mut app, 0, "a");
    let _ = all_viewport_lines(&app, 40, &mut cache);
    assert_eq!(cache.committed_preview_render_count(), 1);

    stream_text(&mut app, 0, "b");
    let lines = all_viewport_lines(&app, 40, &mut cache);
    assert_eq!(cache.committed_preview_render_count(), 1);
    assert!(rendered_text(&lines).contains("ab"));
}

#[tokio::test]
async fn shimmer_frames_reuse_preceding_live_segments() {
    let mut app = App::new();
    stream_text(&mut app, 0, "before");
    app.state.start_tool(started(
        "shell-1",
        mimir_tools::tool_names::SHELL,
        &serde_json::json!({ "command": "printf '%s\\n' ok" }),
        ToolPresentation::new(ToolDisplayKind::Shell, "Run command"),
    ));
    app.state.finish_tool(&finished(
        "shell-1",
        mimir_tools::tool_names::SHELL,
        "ok",
        false,
        ToolPresentation::new(ToolDisplayKind::Shell, "Ran command"),
    ));
    stream_thinking(
        &mut app,
        2,
        "checking the **expanded** reasoning body",
        ThinkingKind::Summary,
    );
    app.state.toggle_details();

    let mut cache = TranscriptRenderCache::default();
    let first = all_viewport_lines(&app, 80, &mut cache);

    assert!(rendered_text(&first).contains("expanded reasoning body"));
    let elapsed_secs = app.state.active_thinking_elapsed_secs();
    let stable_ptrs = cache.progressing_preview_segment_ptrs();
    let render_count = cache.progressing_segment_render_count();

    let wait_started = Instant::now();
    let second = loop {
        let frame = all_viewport_lines(&app, 80, &mut cache);
        if frame != first || wait_started.elapsed() >= Duration::from_millis(500) {
            break frame;
        }
        std::thread::sleep(Duration::from_millis(1));
    };

    assert_ne!(first, second, "the thinking shimmer should still animate");
    assert_eq!(cache.progressing_segment_render_count(), render_count);
    assert_eq!(cache.progressing_preview_segment_ptrs(), stable_ptrs);
    assert_eq!(app.state.active_thinking_elapsed_secs(), elapsed_secs);

    assert!(rendered_text(&second).contains("expanded reasoning body"));
    assert!(rendered_text(&second).contains("printf"));
}

#[tokio::test]
async fn inline_subagent_spinners_animate_without_rebuilding_cached_live_segments() {
    let mut app = App::new();
    let mut started = ToolStartedUpdate::from_arguments(
        "agent-call",
        "agent",
        &serde_json::json!({
            "agent": "explore", "brief": {"objective": "Inspect auth"},
            "description": "Find auth files", "run_in_background": false
        }),
        ToolPresentation::new(ToolDisplayKind::Agent, "Run agent"),
    );
    started.invocation_id = Some("agent-call".into());
    app.state.start_tool(started);
    let run = SubagentRunPresentation::new(
        "agent-1",
        "explore",
        "Find auth files",
        SubagentRunStatus::Running,
    );
    let update = app.state.update_live_subagent(
        Some("agent-call"),
        "searching…",
        &run,
        crate::state::SubagentAnimationOwner::Inline,
    );
    assert!(update.matched && update.changed);

    let mut cache = TranscriptRenderCache::default();
    let first_viewport = cache.viewport(&app, 80, 0, u16::MAX);
    assert!(!first_viewport.pending_headers.is_empty());
    let first = first_viewport.visible_lines;
    let live_renders = cache.progressing_segment_render_count();
    let second = cache.viewport(&app, 80, 0, u16::MAX).visible_lines;
    assert_eq!(cache.progressing_segment_render_count(), live_renders);
    assert_eq!(rendered_text(&first), rendered_text(&second));
    assert!(rendered_text(&first).contains('⠋'));
    let mut dim = cache.viewport(&app, 80, 0, u16::MAX);
    let mut bright = dim.clone();
    pulse_pending_headers(&mut dim.visible_lines, &dim.pending_headers, Duration::ZERO);
    pulse_pending_headers(
        &mut bright.visible_lines,
        &bright.pending_headers,
        Duration::from_millis(800),
    );
    assert_ne!(
        rendered_text(&dim.visible_lines),
        rendered_text(&bright.visible_lines)
    );
    assert_ne!(dim.visible_lines, bright.visible_lines);
    for (row, (dim_line, bright_line)) in dim
        .visible_lines
        .iter()
        .zip(&bright.visible_lines)
        .enumerate()
    {
        if dim.pending_headers.contains(&row) {
            assert_eq!(dim_line.spans[1..], bright_line.spans[1..]);
        } else {
            assert_eq!(dim_line, bright_line);
        }
    }

    let mut ordinary_text = vec![Line::from("◆︎ ⠋ user-provided text")];
    let unchanged = ordinary_text.clone();
    pulse_pending_headers(&mut ordinary_text, &[], Duration::from_millis(800));
    assert_eq!(ordinary_text, unchanged);

    app.state.push_system("history above the live row");
    let hidden = prepare_transcript_viewport(&app, 80, &mut cache, 0, 1);
    assert!(hidden.pending_headers.is_empty());
}

#[tokio::test]
async fn live_delta_reuses_committed_selection_descriptors() {
    let mut app = App::new();
    for index in 0..100 {
        app.state.push_user(format!("turn {index}"));
    }
    let mut cache = TranscriptRenderCache::default();
    let before = prepare_transcript_viewport(&app, 80, &mut cache, 0, u16::MAX);
    let descriptors = before.selection_descriptor_ptrs();
    assert!(!descriptors.is_empty());
    let line = before
        .visible_lines
        .iter()
        .position(|line| line_text(line).contains("turn 0"))
        .expect("committed user text");

    stream_text(&mut app, 0, "live");
    let after = prepare_transcript_viewport(&app, 80, &mut cache, 0, u16::MAX);
    assert_eq!(
        descriptors.first(),
        after.selection_descriptor_ptrs().first()
    );
    assert!(rendered_text(&after.visible_lines).contains("live"));
    let mut selection = crate::state::TextSelection::default();
    selection.set_snapshot(after.selection_snapshot(ratatui::layout::Rect::new(0, 0, 80, 24)));
    selection.begin_transcript(crate::state::TranscriptPoint::new(0, line));
    selection.drag_transcript_to(crate::state::TranscriptPoint::new(79, line));
    assert_eq!(selection.selected_text().as_deref(), Some("> turn 0"));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
fn streaming_assistant_cache_matches_committed_markdown_and_text_tool_layout() {
    let mut stable_cache = StreamingAssistantMessageCache::default();
    let initial = TranscriptCell::Assistant {
        content: "Stable paragraph.\n\nSuffix",
    }
    .display_line_segments_streaming(80, &mut stable_cache);
    let extended = TranscriptCell::Assistant {
        content: "Stable paragraph.\n\nSuffix grows",
    }
    .display_line_segments_streaming(80, &mut stable_cache);
    assert!(std::sync::Arc::ptr_eq(
        &initial[0].lines,
        &extended[0].lines
    ));
    let cloned = TranscriptCell::Assistant {
        content: "Stable paragraph.\n\nSuffix grows",
    }
    .display_line_segments_streaming(80, &mut stable_cache.clone());
    assert!(std::sync::Arc::ptr_eq(&extended[0].lines, &cloned[0].lines));
    let markdown_fixtures = [
        (
            "wrapped markdown",
            "**Wrapped heading**\n\nA paragraph that wraps across several terminal columns.",
            24,
        ),
        (
            "fenced code",
            "Before the fence.\n\n```rust\nlet answer = 42;\nprintln!(\"{answer}\");\n```",
            28,
        ),
        (
            "list",
            "- First item\n- Second item with a longer description\n- Third item",
            30,
        ),
    ];

    for (name, content, width) in markdown_fixtures {
        let split = content
            .find("\n\n")
            .map_or(content.len() / 2, |index| index.saturating_add(2));
        let mut cache = StreamingAssistantMessageCache::default();
        let _ = streaming_assistant_lines(&content[..split], width, &mut cache);
        let live = streaming_assistant_lines(content, width, &mut cache);
        let committed = TranscriptCell::Assistant { content }.display_lines(width);

        assert_eq!(
            live,
            committed
                .into_iter()
                .map(|line| line.line)
                .collect::<Vec<_>>(),
            "finalized {name} should exactly match its live streaming render"
        );
    }

    let initial_parts = vec![
        TurnPart::Text("Before the tool.".into()),
        TurnPart::Tool(finished_tool(
            "shell-1",
            "shell",
            &serde_json::json!({ "command": "echo ok" }),
            "ok",
        )),
        TurnPart::Text("After **stream".into()),
    ];
    let final_parts = vec![
        TurnPart::Text("Before the tool.".into()),
        TurnPart::Tool(finished_tool(
            "shell-1",
            "shell",
            &serde_json::json!({ "command": "echo ok" }),
            "ok",
        )),
        TurnPart::Text("After **streamed** text.".into()),
    ];
    let mut cache = PartsRenderCache::default();
    let _ = render_live_parts_segments_with_cache(
        &initial_parts,
        40,
        ToolOutputMode::Preview,
        false,
        ThinkingState::Streaming,
        &mut cache,
    );

    let (_, active_thinking_segment) = render_live_parts_segments_with_cache(
        &[TurnPart::Thinking(ThinkingPart::streaming(
            "stable body".to_string(),
            ThinkingKind::Summary,
            std::time::Instant::now(),
        ))],
        40,
        ToolOutputMode::Preview,
        false,
        ThinkingState::Streaming,
        &mut cache,
    );
    assert_eq!(active_thinking_segment, Some(0));
    let live = render_live_parts_segments_with_cache(
        &final_parts,
        40,
        ToolOutputMode::Preview,
        false,
        ThinkingState::Streaming,
        &mut cache,
    )
    .0
    .into_iter()
    .flat_map(|segment| segment.lines.iter().cloned().collect::<Vec<_>>())
    .collect::<Vec<_>>();
    let committed = render_parts(
        &final_parts,
        40,
        ToolOutputMode::Preview,
        ThinkingState::Complete,
    );
    assert_eq!(live, committed);

    let lines = live.iter().map(line_text).collect::<Vec<_>>();
    let before = lines
        .iter()
        .position(|line| line.contains("Before the tool"))
        .expect("leading text should render");
    let tool = lines
        .iter()
        .position(|line| line.contains("echo ok"))
        .expect("tool should render between text parts");
    let after = lines
        .iter()
        .position(|line| line.contains("After streamed text"))
        .expect("trailing streamed text should render");
    assert!(before < tool && tool < after);
    assert_eq!(lines[before + 1], "");
    assert_eq!(lines[tool - 1], "");
    assert_eq!(lines[tool + 2], "");
}

#[tokio::test]
async fn full_session_streaming_reuses_committed_full_segments() {
    let mut app = App::new();
    let mut cache = TranscriptRenderCache::default();

    app.state.push_user("first prompt");
    stream_text(&mut app, 0, "first answer");
    app.state.commit_assistant();
    app.state.open_latest_assistant_transcript();
    app.state.show_full_session_transcript();

    let _ = all_viewport_lines(&app, 80, &mut cache);
    assert_eq!(cache.committed_full_render_count(), 1);

    stream_text(&mut app, 0, "a");
    let _ = all_viewport_lines(&app, 80, &mut cache);
    assert_eq!(cache.committed_full_render_count(), 1);

    stream_text(&mut app, 0, "b");
    let lines = all_viewport_lines(&app, 80, &mut cache);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
    assert_eq!(cache.committed_full_render_count(), 1);
    assert!(rendered_text(&lines).contains("ab"));
    let live = rendered
        .iter()
        .position(|line| line.contains("ab"))
        .expect("live assistant text should render in full transcript");
    assert_eq!(rendered[live - 1], "");
}

#[test]
fn live_block_cache_reuses_unchanged_content_and_refreshes_earlier_updates() {
    let mut parts = vec![
        TurnPart::Text("Before **the tools**.".into()),
        TurnPart::Tool(finished_tool(
            "first",
            "shell",
            &serde_json::json!({"command":"echo first"}),
            "first output",
        )),
        TurnPart::Text("Between tools.".into()),
        TurnPart::Tool(ToolCall::running(
            "live",
            "shell",
            &serde_json::json!({"command":"echo live"}),
            ToolPresentation::new(ToolDisplayKind::Shell, "Run command"),
        )),
    ];
    let mut cache = PartsRenderCache::default();
    let mut initial = None;
    for step in 0..5 {
        if step == 1
            && let TurnPart::Tool(tool) = &mut parts[3]
        {
            tool.append_live_output(b"new live output");
        }
        if step == 2
            && let TurnPart::Tool(tool) = &mut parts[1]
        {
            tool.status = crate::state::ToolStatus::Error;
            tool.set_complete_output("corrected earlier result");
        }
        if step == 3 {
            parts.remove(2);
            parts.swap(1, 2);
        }
        let width = if step == 4 { 24 } else { 80 };
        let mode = if step == 4 {
            ToolOutputMode::Full
        } else {
            ToolOutputMode::Preview
        };
        let rendered = render_live_parts_segments_with_cache(
            &parts,
            width,
            mode,
            false,
            ThinkingState::Streaming,
            &mut cache,
        )
        .0;
        let expected = render_live_parts_segments_with_cache(
            &parts,
            width,
            mode,
            false,
            ThinkingState::Streaming,
            &mut PartsRenderCache::default(),
        )
        .0;
        assert_eq!(rendered.len(), expected.len());
        for (actual, expected) in rendered.iter().zip(&expected) {
            assert_eq!(actual.lines, expected.lines, "step {step}");
            assert_eq!(actual.pending_headers, expected.pending_headers);
        }
        if step == 0 {
            initial = Some(rendered);
        } else if step == 1 {
            let initial = initial.as_ref().unwrap();
            assert!(std::sync::Arc::ptr_eq(
                &initial[0].lines,
                &rendered[0].lines
            ));
            assert!(std::sync::Arc::ptr_eq(
                &initial[2].lines,
                &rendered[2].lines
            ));
        }
    }
}

#[tokio::test]
async fn direct_shell_updates_invalidate_only_the_changed_turn() {
    let mut app = App::new();
    app.state.push_user("earlier message");
    app.state.transcript.begin_live_shell("echo live");
    let mut cache = TranscriptRenderCache::default();
    let _ = all_viewport_lines(&app, 80, &mut cache);
    let earlier = app.state.transcript.turn_render_version(0);
    app.state
        .transcript
        .append_live_shell_output(b"live output");
    assert!(rendered_text(&all_viewport_lines(&app, 80, &mut cache)).contains("live output"));
    app.state
        .transcript
        .finish_live_shell("echo live", "final output", true, Some(42));
    let text = rendered_text(&all_viewport_lines(&app, 80, &mut cache));
    assert!(text.contains("final output"));
    assert!(!text.contains("live output"));
    assert!(text.contains("error"));
    assert_eq!(app.state.transcript.turn_render_version(0), earlier);
}

#[tokio::test]
async fn live_delta_visits_no_committed_segments_at_ten_thousand_turns() {
    let mut app = App::new();
    app.state.transcript.turns = (0..10_000)
        .map(|index| Turn {
            role: if index % 2 == 0 {
                TurnRole::User
            } else {
                TurnRole::Assistant
            },
            parts: vec![TurnPart::Text(format!("turn {index}").into())],
        })
        .collect();
    let mut cache = TranscriptRenderCache::default();

    let _ = prepare_transcript_viewport(&app, 80, &mut cache, 9_000, 24);
    let visited = cache.committed_segment_visits();
    assert_eq!(visited, 10_000);

    stream_text(&mut app, 0, "live");
    let viewport = prepare_transcript_viewport(&app, 80, &mut cache, 9_000, 24);
    assert_eq!(cache.committed_segment_visits(), visited);
    assert!(viewport.visible_lines.len() <= 26);
}

#[tokio::test]
async fn long_shell_progress_batches_have_constant_render_work_at_large_history() {
    let mut app = App::new();
    app.state.transcript.turns = (0..10_000)
        .map(|index| Turn {
            role: if index % 2 == 0 {
                TurnRole::User
            } else {
                TurnRole::Assistant
            },
            parts: vec![TurnPart::Text(format!("turn {index}").into())],
        })
        .collect();
    app.state.start_tool(ToolStartedUpdate::from_arguments(
        "long-shell",
        "shell",
        &serde_json::json!({"command": "sleep 600"}),
        ToolPresentation::new(ToolDisplayKind::Shell, "Run command"),
    ));

    let mut cache = TranscriptRenderCache::default();
    let _ = prepare_transcript_viewport(&app, 80, &mut cache, 9_000, 24);
    let committed_visits = cache.committed_segment_visits();
    let committed_renders = cache.committed_preview_render_count();
    let committed_segments = cache.segment_count();
    let initial_live_renders = cache.progressing_segment_render_count();
    assert_eq!(committed_visits, 10_000);

    let mut render_work = Vec::new();
    for batch in 0..64 {
        for event in 0..64 {
            app.state
                .update_tool_progress("long-shell", &format!("batch {batch} event {event}"));
        }
        let before = cache.progressing_segment_render_count();
        let _ = prepare_transcript_viewport(&app, 80, &mut cache, 9_000, 24);
        render_work.push(cache.progressing_segment_render_count() - before);
        assert_eq!(cache.committed_segment_visits(), committed_visits);
        assert_eq!(cache.committed_preview_render_count(), committed_renders);
        assert_eq!(cache.segment_count(), committed_segments);
    }

    assert_eq!(render_work.first(), Some(&1));
    assert_eq!(render_work.last(), Some(&1));
    assert!(render_work.iter().all(|work| *work == 1));
    assert_eq!(
        cache.progressing_segment_render_count(),
        initial_live_renders + render_work.len()
    );
    let latest_output =
        app.state
            .transcript
            .progressing_parts()
            .iter()
            .find_map(|part| match part {
                TurnPart::Tool(tool) => tool.output(),
                _ => None,
            });
    assert_eq!(latest_output, Some("batch 63 event 63".into()));
}
