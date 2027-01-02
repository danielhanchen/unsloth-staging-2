// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#[tokio::test]
async fn active_checkpoint_distinguishes_graceful_and_hard_cancellation() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .memory(mimir_memory::JsonlSessionStore::temporary())
        .model("model")
        .build()
        .expect("agent should build");
    let event_tx = agent.event_emitter();
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    graceful_cancel.cancel();

    let graceful = process_active_checkpoint(
        &agent,
        &event_tx,
        &run_cancel,
        &graceful_cancel,
        &ExecutionController::new(None),
        "test graceful cancellation",
        crate::history_compression::ActiveCut::Refused,
    )
    .await
    .expect("graceful cancellation should not be an error");
    assert!(graceful.is_none());

    let hard_cancel = CancellationToken::new();
    let no_graceful_cancel = CancellationToken::new();
    hard_cancel.cancel();
    let hard = process_active_checkpoint(
        &agent,
        &event_tx,
        &hard_cancel,
        &no_graceful_cancel,
        &ExecutionController::new(None),
        "test hard cancellation",
        crate::history_compression::ActiveCut::Refused,
    )
    .await;
    assert!(matches!(hard, Err(MimirError::Cancelled)));
}

#[tokio::test]
async fn stream_cancel_during_retry_wait_persists_empty_cancelled_assistant() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let provider = RetryableStreamErrorProvider::default();
    let captured = provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .memory(memory.clone())
            .session_id("stream-cancel-retry-wait")
            .build()
            .expect("agent should build"),
    );
    let mut stream = agent.run_stream(RunInput::new("cancel during retry"));

    wait_for_stream_event(&mut stream, "model retry status", |event| {
        matches!(
            event,
            SessionEvent::Run(RunEvent::ModelRetryScheduled(retry))
                if retry.attempt == 1
        )
    })
    .await;
    stream.control().cancel();

    let output = wait_for_stream_completion(&mut stream, "cancelled completion").await;

    assert_eq!(output.stop_reason, StopReason::Cancelled);
    assert_eq!(captured.requests().len(), 1);
    let transcript = memory
        .load_transcript("stream-cancel-retry-wait")
        .await
        .expect("raw transcript should load after cancel");
    let stored = transcript
        .entries
        .iter()
        .filter_map(mimir_memory::SessionEntry::message)
        .collect::<Vec<_>>();
    assert_eq!(stored.len(), 3);
    assert_eq!(stored[0].display_text(), "cancel during retry");
    assert!(matches!(stored[1], Message::System(_)));
    assert_cancelled_assistant(stored[2], "");
    let entry = transcript
        .entries
        .iter()
        .find(|entry| matches!(entry.message(), Some(Message::Assistant(_))))
        .expect("cancelled assistant entry");
    let wire = serde_json::to_value(entry).expect("serialize durable assistant");
    assert_eq!(wire["type"], "message");
    assert_eq!(wire["payload"]["role"], "assistant");
    assert_eq!(wire["payload"]["stopReason"], "cancelled");
    assert_eq!(
        wire["payload"]["content"],
        serde_json::json!([]),
        "cancelled assistant journal payload: {wire}"
    );
}

#[tokio::test]
async fn cancellation_during_slow_tool_drops_work_without_late_result_or_side_effect() {
    let cancel_token = tokio_util::sync::CancellationToken::new();
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let started = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let side_effects = Arc::new(AtomicUsize::new(0));
    let (dropped_tx, dropped_rx) = tokio::sync::oneshot::channel();
    let tool = SlowTool {
        started: Arc::clone(&started),
        release: Arc::clone(&release),
        side_effects: Arc::clone(&side_effects),
        dropped: Mutex::new(Some(dropped_tx)),
    };
    let agent = Agent::builder()
        .provider(SlowToolOnceProvider::default())
        .tool(tool)
        .memory(memory.clone())
        .session_id("cancel-slow-tool")
        .cancel_token(cancel_token.clone())
        .build()
        .expect("agent should build");

    let run = tokio::spawn(async move { run_agent(&agent, RunInput::new("use slow tool")).await });
    tokio::time::timeout(Duration::from_secs(1), started.notified())
        .await
        .expect("slow tool must start before cancellation");
    cancel_token.cancel();

    let joined = tokio::time::timeout(Duration::from_secs(1), run)
        .await
        .expect("run should return after cancellation")
        .expect("runner task should not panic");
    assert!(matches!(joined, Err(MimirError::Cancelled)));
    tokio::time::timeout(Duration::from_secs(1), dropped_rx)
        .await
        .expect("cancellation must drop the pending tool future")
        .expect("drop signal sender must survive until future cancellation");

    release.notify_waiters();
    tokio::task::yield_now().await;
    assert_eq!(
        side_effects.load(Ordering::SeqCst),
        0,
        "dropped tool work must not commit a late side effect"
    );

    let stored = memory
        .load("cancel-slow-tool")
        .await
        .expect("cancelled history must remain loadable");
    let tool_results = stored
        .iter()
        .filter_map(Message::as_tool_result)
        .collect::<Vec<_>>();
    assert_eq!(
        tool_results.len(),
        1,
        "exactly one cancellation result is durable"
    );
    assert_eq!(tool_results[0].tool_name, "SlowTool");
    assert!(tool_results[0].is_error);
    assert_eq!(
        tool_results[0].display_content_text(),
        "Tool execution cancelled"
    );
    assert!(
        stored
            .iter()
            .all(|message| message.display_text() != "late slow tool result"),
        "a successful late result must never enter durable history"
    );
}

#[tokio::test]
async fn cancellation_after_accepted_plan_start_preserves_user_turn() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let provider = PendingProvider::default();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .memory(memory.clone())
            .session_id("plan-session")
            .build()
            .expect("agent should build"),
    );
    let running_agent = Arc::clone(&agent);
    let run = tokio::spawn(async move {
        run_agent(
            &running_agent,
            RunInput::accepted_plan_artifact(
                "# Requirements\nImplement it",
                crate::AcceptedPlanContext::CurrentSession,
                mimir_types::PlanArtifactIdentity::new(
                    "accepted-plan",
                    "accepted-plan",
                    "accepted plan",
                ),
            ),
        )
        .await
    });

    for _ in 0..20 {
        if provider.calls() > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    agent.cancel();
    let joined = tokio::time::timeout(Duration::from_millis(200), run)
        .await
        .expect("active cancel should unblock run")
        .expect("runner task should not panic");
    assert!(matches!(joined, Err(MimirError::Cancelled)));

    let stored = memory
        .load("plan-session")
        .await
        .expect("history should load after cancel");
    assert_eq!(stored.len(), 2);
    assert!(matches!(stored[1], Message::System(_)));
    assert_eq!(stored[0].role(), Role::User);
    assert_eq!(
        stored[0].display_text(),
        RunInput::ACCEPTED_PLAN_VISIBLE_TEXT
    );
}

#[tokio::test]
async fn cancellation_after_tool_result_preserves_completed_tool_history() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let provider = FastToolThenPendingProvider::default();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .tool(FastTool)
            .memory(memory.clone())
            .session_id("tool-session")
            .build()
            .expect("agent should build"),
    );
    let running_agent = Arc::clone(&agent);
    let run =
        tokio::spawn(
            async move { run_agent(&running_agent, RunInput::new("use the fast tool")).await },
        );

    for _ in 0..50 {
        if provider.calls() > 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    agent.cancel();
    let joined = tokio::time::timeout(Duration::from_millis(200), run)
        .await
        .expect("active cancel should unblock run")
        .expect("runner task should not panic");
    assert!(matches!(joined, Err(MimirError::Cancelled)));

    let stored = memory
        .load("tool-session")
        .await
        .expect("history should load after cancel");
    assert_eq!(stored[0].display_text(), "use the fast tool");
    assert!(stored.iter().any(|message| {
        message.as_tool_result().is_some_and(|result| {
            result.tool_name == "FastTool" && result.model_content_text() == "fast tool complete"
        })
    }));
}

#[tokio::test]
async fn stream_cancel_during_main_model_preserves_observed_usage_once() {
    let temp = tempfile::tempdir().expect("usage journal tempdir");
    let journal = Arc::new(mimir_memory::UsageJournal::new(
        temp.path().join("usage.jsonl"),
    ));
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let provider = UsageThenPendingProvider::default();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .model("main-model")
            .memory(memory.clone())
            .shared_usage_journal(Arc::clone(&journal))
            .root_session_id("root-session")
            .session_id("stream-cancel-main")
            .build()
            .expect("agent should build"),
    );
    let mut stream = agent.run_stream(RunInput::new("cancel during inference"));

    for _ in 0..20 {
        if provider.calls() > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(provider.calls(), 1);
    tokio::task::yield_now().await;
    stream.control().cancel();

    let output = wait_for_stream_completion(&mut stream, "cancelled completion").await;

    assert_eq!(output.stop_reason, StopReason::Cancelled);
    let expected = Usage {
        input_tokens: 17,
        output_tokens: 3,
        total_tokens: 20,
        ..Usage::default()
    };
    assert_eq!(agent.auxiliary_usage(), Usage::default());
    assert_eq!(agent.usage(), expected);
    let stored = memory
        .load("stream-cancel-main")
        .await
        .expect("history should load after cancel");
    assert_eq!(stored.len(), 3);
    assert_eq!(stored[0].display_text(), "cancel during inference");
    assert!(matches!(stored[1], Message::System(_)));
    assert_cancelled_assistant(&stored[2], "");
    let projection = memory
        .project_session(
            "stream-cancel-main",
            mimir_memory::SessionLeafTarget::Default,
        )
        .await
        .expect("session projection should load");
    assert_eq!(projection.usage, expected);
    let records = journal.load().await.expect("usage journal should load");
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].source, mimir_memory::UsageSource::Main);
    assert_eq!(records[0].provider, "usage-then-pending");
    assert_eq!(records[0].model, "main-model");
    assert_eq!(records[0].usage, expected);
}

#[tokio::test]
async fn stream_cancel_before_first_token_persists_empty_cancelled_assistant() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let provider = PendingProvider::default();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .memory(memory.clone())
            .session_id("stream-cancel-empty")
            .build()
            .expect("agent should build"),
    );
    let mut stream = agent.run_stream(RunInput::new("cancel before token"));

    for _ in 0..20 {
        if provider.calls() > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    stream.control().cancel();

    let output = wait_for_stream_completion(&mut stream, "cancelled completion").await;

    assert_eq!(output.stop_reason, StopReason::Cancelled);
    let stored = memory
        .load("stream-cancel-empty")
        .await
        .expect("history should load after cancel");
    assert_eq!(stored.len(), 3);
    assert_eq!(stored[0].display_text(), "cancel before token");
    assert!(matches!(stored[1], Message::System(_)));
    assert_cancelled_assistant(&stored[2], "");
}

#[tokio::test]
async fn owner_release_records_parent_cancelled_but_a_cancel_request_stays_user_cancelled() {
    for (by_owner, expected, status) in [
        (
            false,
            crate::ExecutionTerminalCause::UserCancelled,
            mimir_memory::RunLifecycleStatus::Cancelled,
        ),
        (
            true,
            crate::ExecutionTerminalCause::ParentCancelled,
            mimir_memory::RunLifecycleStatus::Interrupted,
        ),
    ] {
        let memory = mimir_memory::JsonlSessionStore::temporary();
        let provider = PendingProvider::default();
        let agent = Arc::new(
            Agent::builder()
                .provider(provider.clone())
                .memory(memory.clone())
                .session_id("owner-release")
                .build()
                .expect("agent should build"),
        );
        let mut stream = agent.run_stream(RunInput::new("wait for the owner"));
        for _ in 0..20 {
            if provider.calls() > 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        if by_owner {
            stream.control().cancel_as_owner();
        } else {
            stream.control().cancel();
        }

        let output = wait_for_stream_completion(&mut stream, "cancelled completion").await;
        assert_eq!(output.stop_reason, StopReason::Cancelled);
        assert_eq!(output.execution.terminal_cause, expected);
        let projection = memory
            .project_session("owner-release", mimir_memory::SessionLeafTarget::Default)
            .await
            .expect("cancelled run should project");
        let run = projection.run_lifecycle.as_ref().expect("run lifecycle");
        assert_eq!(run.terminal_cause, Some(expected));
        assert_eq!(run.status, status);
    }
}

#[tokio::test]
async fn stream_cancel_after_stream_open_preserves_requested_model_metadata() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let provider = OpenPendingStreamProvider::default();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .model("test-model")
            .memory(memory.clone())
            .session_id("stream-cancel-open-pending")
            .build()
            .expect("agent should build"),
    );
    let mut stream = agent.run_stream(RunInput::new("cancel after stream opens"));

    for _ in 0..20 {
        if provider.calls() > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(provider.calls(), 1);
    stream.control().cancel();

    wait_for_stream_completion(&mut stream, "cancelled completion").await;
    let stored = memory
        .load("stream-cancel-open-pending")
        .await
        .expect("history should load after cancel");
    assert!(matches!(stored[1], Message::System(_)));
    let Message::Assistant(assistant) = &stored[2] else {
        panic!("expected assistant cancel marker");
    };
    assert_eq!(assistant.stop_reason, Some(StopReason::Cancelled));
    assert_eq!(assistant.model.as_deref(), Some("test-model"));
}

#[tokio::test]
async fn stream_cancel_mid_text_persists_partial_cancelled_assistant() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let provider = PartialPendingProvider::default();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .memory(memory.clone())
            .session_id("stream-cancel-partial")
            .build()
            .expect("agent should build"),
    );
    let mut stream = agent.run_stream(RunInput::new("cancel mid text"));

    wait_for_stream_event(&mut stream, "text delta", |event| {
        matches!(
            event,
            SessionEvent::Stream(crate::events::StreamEvent::TextDelta { .. })
        )
    })
    .await;
    stream.control().cancel();

    let output = wait_for_stream_completion(&mut stream, "cancelled completion").await;

    assert_eq!(output.stop_reason, StopReason::Cancelled);
    assert_eq!(output.text(), "partial answer");
    let stored = memory
        .load("stream-cancel-partial")
        .await
        .expect("history should load after cancel");
    assert_eq!(stored.len(), 3);
    assert_eq!(stored[0].display_text(), "cancel mid text");
    assert!(matches!(stored[1], Message::System(_)));
    assert_cancelled_assistant(&stored[2], "partial answer");
}

#[tokio::test]
async fn hard_cancel_mid_thinking_persists_settled_cancelled_assistant() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let agent = Arc::new(
        Agent::builder()
            .provider(ThinkingPendingProvider)
            .memory(memory.clone())
            .session_id("hard-cancel-thinking")
            .build()
            .expect("agent should build"),
    );
    let mut stream = agent.run_stream(RunInput::new("cancel during thinking"));

    wait_for_stream_event(&mut stream, "thinking delta", |event| {
        matches!(
            event,
            SessionEvent::Stream(crate::events::StreamEvent::ThinkingDelta { .. })
        )
    })
    .await;
    agent.cancel();

    let output = wait_for_stream_completion(&mut stream, "hard-cancelled completion").await;
    assert_eq!(output.stop_reason, StopReason::Cancelled);
    assert!(matches!(
        output.message.content(),
        Some(MessageContent::Blocks(blocks))
            if matches!(
                &blocks[0],
                mimir_types::ContentBlock::Thinking { thinking, .. }
                    if thinking == "partial reasoning"
            )
    ));

    let stored = memory
        .load("hard-cancel-thinking")
        .await
        .expect("history should load after hard cancellation");
    assert_eq!(stored.len(), 3);
    assert!(matches!(stored[1], Message::System(_)));
    assert!(matches!(
        stored[2].content(),
        Some(MessageContent::Blocks(blocks))
            if matches!(
                &blocks[0],
                mimir_types::ContentBlock::Thinking { thinking, .. }
                    if thinking == "partial reasoning"
            )
    ));
}

#[tokio::test]
async fn stream_cancel_during_tool_persists_cancelled_tool_result_and_marker() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let tool = ControlledTool::default();
    let agent = Arc::new(
        Agent::builder()
            .provider(ControlledToolThenPendingProvider::default())
            .tool(tool)
            .memory(memory.clone())
            .session_id("stream-cancel-tool-before-next-turn")
            .build()
            .expect("agent should build"),
    );
    let mut stream = agent.run_stream(RunInput::new("use the controlled tool"));

    wait_for_stream_event(&mut stream, "tool start", |event| {
        matches!(event, SessionEvent::Tool(ToolEvent::Started { .. }))
    })
    .await;
    stream.control().cancel();

    wait_for_stream_completion(&mut stream, "cancelled completion").await;
    let stored = memory
        .load("stream-cancel-tool-before-next-turn")
        .await
        .expect("history should load after cancel");

    assert!(stored.iter().any(|message| {
        message.as_tool_result().is_some_and(|result| {
            result.tool_name == "ControlledTool"
                && result.is_error
                && result.display_content_text() == "Tool execution cancelled"
        })
    }));
    assert_cancelled_assistant(
        stored.last().expect("cancel marker should be persisted"),
        "",
    );
}

#[tokio::test]
async fn boundary_source_does_not_claim_after_cancellation() {
    for hard_cancel in [false, true] {
        let pending = Arc::new(Mutex::new(None::<RunInput>));
        let source_pending = pending.clone();
        let tool = ControlledTool::default();
        let provider = ControlledToolThenCaptureProvider::default();
        let agent = Arc::new(
            Agent::builder()
                .provider(provider.clone())
                .tool(tool.clone())
                .boundary_input_source(Arc::new(move || {
                    source_pending.lock().unwrap().take().into_iter().collect()
                }))
                .build()
                .unwrap(),
        );
        let mut stream = agent.run_stream(RunInput::new("use the controlled tool"));
        wait_for_stream_event(&mut stream, "tool start", |event| {
            matches!(event, SessionEvent::Tool(ToolEvent::Started { .. }))
        })
        .await;
        *pending.lock().unwrap() = Some(RunInput::boundary_follow_up([completed_subagent()], []));
        if hard_cancel {
            agent.cancel();
        } else {
            stream.control().cancel();
        }
        tool.release.notify_one();
        loop {
            match next_stream_event(&mut stream, "cancelled boundary").await {
                SessionEvent::Run(RunEvent::Complete(output)) => {
                    assert_eq!(output.stop_reason, StopReason::Cancelled);
                    break;
                }
                SessionEvent::Run(RunEvent::Error { message: error, .. }) => {
                    assert!(hard_cancel);
                    assert_eq!(error, MimirError::Cancelled.to_string());
                    break;
                }
                _ => {}
            }
        }
        assert!(
            pending.lock().unwrap().is_some(),
            "cancelled runs must not claim completion input"
        );
        assert_eq!(provider.requests.lock().unwrap().len(), 1);
    }
}

#[tokio::test]
async fn boundary_source_continues_an_otherwise_finished_run() {
    let provider = CapturingProvider::new([StopReason::EndTurn, StopReason::EndTurn]);
    let source_provider = provider.clone();
    let pending = Arc::new(Mutex::new(Some(RunInput::boundary_follow_up(
        [completed_subagent()],
        [],
    ))));
    let source_pending = pending.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .boundary_input_source(Arc::new(move || {
                if source_provider.requests().is_empty() {
                    Vec::new()
                } else {
                    source_pending.lock().unwrap().take().into_iter().collect()
                }
            }))
            .build()
            .unwrap(),
    );
    let output = agent
        .run_stream(RunInput::new("finish normally"))
        .collect()
        .await
        .unwrap();
    assert_eq!(output.turns, 2);
    let requests = provider.requests();
    assert_eq!(requests.len(), 2);
    assert!(
        requests[1]
            .messages
            .iter()
            .any(|message| message.model_text().contains("<subagent_completion>"))
    );
    assert!(pending.lock().unwrap().is_none());
}

#[tokio::test]
async fn boundary_batch_at_last_turn_applies_each_command_once_after_history_insertion() {
    let provider = CapturingProvider::new([StopReason::EndTurn, StopReason::EndTurn]);
    let source_provider = provider.clone();
    let pending = Arc::new(Mutex::new(vec![
        RunInput::new("guidance one")
            .realtime_follow_up()
            .with_prompt_command_id("steer-one"),
        RunInput::new("guidance two")
            .realtime_follow_up()
            .with_prompt_command_id("steer-two"),
    ]));
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .memory(memory.clone())
            .session_id("batch-boundary")
            .boundary_input_source(Arc::new(move || {
                if source_provider.requests().is_empty() {
                    Vec::new()
                } else {
                    std::mem::take(&mut *pending.lock().unwrap())
                }
            }))
            .build()
            .unwrap(),
    );
    let mut stream = agent.run_stream(RunInput::new("initial"));
    let mut applied = Vec::new();
    loop {
        match stream.next().await.unwrap() {
            SessionEvent::Turn(crate::TurnEvent::SteeringApplied {
                command_id,
                visible_text,
            }) => {
                let history = memory.load("batch-boundary").await.unwrap();
                assert_eq!(
                    history
                        .iter()
                        .filter(|message| message.display_text() == visible_text)
                        .count(),
                    1
                );
                applied.push((command_id.unwrap(), visible_text));
            }
            SessionEvent::Run(RunEvent::Complete(output)) => {
                assert_eq!(output.turns, 2);
                break;
            }
            SessionEvent::Run(RunEvent::Error { message, .. }) => panic!("{message}"),
            _ => {}
        }
    }
    assert_eq!(
        applied,
        vec![
            ("steer-one".into(), "guidance one".into()),
            ("steer-two".into(), "guidance two".into())
        ]
    );
    let requests = provider.requests();
    assert_eq!(requests.len(), 2);
    for text in ["guidance one", "guidance two"] {
        assert_eq!(
            requests[1]
                .messages
                .iter()
                .filter(|message| message.display_text() == text)
                .count(),
            1
        );
    }
}

#[tokio::test]
async fn boundary_input_waits_for_the_goal_review_and_joins_the_report_request() {
    let reached = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let provider = GoalScriptProvider::new([
        finish_step(),
        GoalProviderStep::GatedText {
            reached: reached.clone(),
            release: release.clone(),
            text: r#"{"verdict":"accept","reason":"verified"}"#,
        },
        text_step(REPORT),
    ]);
    let pending = Arc::new(Mutex::new(None::<RunInput>));
    let source_pending = pending.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .tool(mimir_tools::goal::FinishGoalTool::new(|_| Vec::new()))
            .boundary_input_source(Arc::new(move || {
                source_pending.lock().unwrap().take().into_iter().collect()
            }))
            .build()
            .unwrap(),
    );
    let (input, controller) = goal_input();
    let mut stream = agent.run_stream(input);
    tokio::time::timeout(Duration::from_secs(5), reached.notified())
        .await
        .expect("the review should start");
    *pending.lock().unwrap() = Some(RunInput::boundary_follow_up([completed_subagent()], []));
    release.notify_one();
    let output = wait_for_stream_completion(&mut stream, "reviewed completion").await;

    assert!(output.goal_completion.is_some());
    assert_eq!(
        controller.snapshot().unwrap().phase,
        mimir_types::GoalPhase::Complete
    );
    let requests = provider.requests();
    assert_eq!(requests.len(), 3);
    assert!(
        !requests[1]
            .messages
            .iter()
            .any(|message| message.model_text().contains("<subagent_completion>"))
    );
    assert!(
        requests[2]
            .messages
            .iter()
            .any(|message| message.model_text().contains("<subagent_completion>"))
    );
    assert!(pending.lock().unwrap().is_none());
}

#[tokio::test]
async fn boundary_source_waits_for_tool_results_and_does_not_restart() {
    let pending = Arc::new(Mutex::new(None::<RunInput>));
    let source_pending = pending.clone();
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let tool = ControlledTool::default();
    let provider = ControlledToolThenCaptureProvider::default();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .tool(tool.clone())
            .memory(memory.clone())
            .session_id("automatic-boundary")
            .boundary_input_source(Arc::new(move || {
                source_pending.lock().unwrap().take().into_iter().collect()
            }))
            .build()
            .unwrap(),
    );
    let mut stream = agent.run_stream(RunInput::new("use the controlled tool"));
    wait_for_stream_event(&mut stream, "tool start", |event| {
        matches!(event, SessionEvent::Tool(ToolEvent::Started { .. }))
    })
    .await;
    let mut completion = completed_subagent();
    completion.usage.input_tokens = 17;
    *pending.lock().unwrap() = Some(RunInput::boundary_follow_up([completion], []));
    assert_eq!(provider.requests.lock().unwrap().len(), 1);
    assert_eq!(agent.auxiliary_usage().input_tokens, 0);
    tool.release.notify_one();
    let mut guidance_seen = false;
    let output = loop {
        let event = tokio::time::timeout(std::time::Duration::from_secs(5), stream.next())
            .await
            .unwrap()
            .expect("run must finish");
        match event {
            SessionEvent::Turn(crate::TurnEvent::SteeringApplied { .. }) => guidance_seen = true,
            SessionEvent::Run(RunEvent::Complete(output)) => break output,
            SessionEvent::Run(RunEvent::Error { message: error, .. }) => panic!("{error:?}"),
            _ => {}
        }
    };
    assert_eq!(output.turns, 2);
    assert!(!guidance_seen, "automatic completion is not user guidance");
    let requests = provider.requests.lock().unwrap().clone();
    assert_eq!(requests.len(), 2);
    assert!(
        !requests[0]
            .messages
            .iter()
            .any(|m| m.model_text().contains("<subagent_completion>"))
    );
    let stored = memory.load("automatic-boundary").await.unwrap();
    for messages in [&requests[1].messages, &stored] {
        let result = messages
            .iter()
            .position(|m| m.as_tool_result().is_some())
            .unwrap();
        let updates = messages
            .iter()
            .enumerate()
            .filter(|(_, m)| m.model_text().contains("<subagent_completion>"))
            .collect::<Vec<_>>();
        assert_eq!(updates.len(), 1, "completion must be inserted exactly once");
        assert!(
            result < updates[0].0,
            "completion must follow settled tool results"
        );
        assert!(updates[0].1.display_text().is_empty());
        assert!(!updates[0].1.model_text().contains("<real_time_follow_up>"));
    }
    assert_eq!(agent.auxiliary_usage().input_tokens, 17);
    *pending.lock().unwrap() = Some(RunInput::boundary_follow_up([completed_subagent()], []));
    assert!(stream.next().await.is_none());
    assert_eq!(provider.requests.lock().unwrap().len(), 2);
    assert!(
        pending.lock().unwrap().is_some(),
        "idle agents do not claim or restart"
    );
}

#[tokio::test]
async fn stream_steering_waits_for_tool_boundary_without_cancelling_work() {
    let guidance = "focus the final answer on boundary safety";
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let tool = ControlledTool::default();
    let provider = ControlledToolThenCaptureProvider::default();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .tool(tool.clone())
            .memory(memory.clone())
            .session_id("stream-steering-boundary")
            .build()
            .expect("agent should build"),
    );
    let mut stream = agent.run_stream(RunInput::new("use the controlled tool"));
    let control = stream.control().clone();

    wait_for_stream_event(&mut stream, "tool start", |event| {
        matches!(event, SessionEvent::Tool(ToolEvent::Started { .. }))
    })
    .await;
    let image_dir = tempfile::tempdir().unwrap();
    let image_path = image_dir.path().join("guidance.png");
    image::RgbaImage::new(2, 2).save(&image_path).unwrap();
    assert!(
        control.steer(
            crate::RunInput::new(guidance)
                .with_prompt_command_id("steer-1")
                .with_images([crate::RunImage::new(
                    "[Image #1]",
                    mimir_types::ImageSource::local_path(image_path.to_string_lossy(), None)
                )])
        )
    );
    tool.release.notify_one();

    let applied = wait_for_stream_event(&mut stream, "guidance applied", |event| {
        matches!(
            event,
            SessionEvent::Turn(crate::TurnEvent::SteeringApplied { .. })
        )
    })
    .await;
    assert!(
        matches!(applied, SessionEvent::Turn(crate::TurnEvent::SteeringApplied { command_id: Some(id), visible_text }) if id == "steer-1" && visible_text == guidance)
    );
    let output = wait_for_stream_completion(&mut stream, "steered completion").await;
    assert_eq!(output.text(), "followed guidance");
    assert_eq!(output.turns, 2);

    let requests = provider
        .requests
        .lock()
        .expect("request capture mutex should not be poisoned")
        .clone();
    assert_eq!(requests.len(), 2);
    let stored = memory
        .load("stream-steering-boundary")
        .await
        .expect("history should load after steering");
    let expected_model_text = RunInput::new(guidance)
        .realtime_follow_up()
        .model_text(false);
    for messages in [&requests[1].messages, &stored] {
        let steering = messages
            .iter()
            .find(|message| {
                message.role() == Role::User
                    && message.model_text().contains("<real_time_follow_up>")
            })
            .expect("steering should reach the next request and persisted history");
        assert_eq!(steering.display_text(), guidance);
        assert!(
            steering
                .content_blocks()
                .iter()
                .any(|block| matches!(block, mimir_types::ContentBlock::Image { .. }))
        );
        assert_eq!(steering.model_text(), expected_model_text);
    }
    assert!(stored.iter().any(|message| {
        message.as_tool_result().is_some_and(|result| {
            result.tool_name == "ControlledTool"
                && !result.is_error
                && result.display_content_text() == "controlled tool complete"
        })
    }));
    assert!(!stored.iter().any(|message| {
        matches!(
            message,
            Message::Assistant(assistant)
                if assistant.stop_reason == Some(StopReason::Cancelled)
        )
    }));

    assert!(!control.steer(crate::RunInput::new(
        "late guidance must not enter another run"
    )));
    let next = agent.run_stream(RunInput::new("continue in a separate run"));
    control.cancel();
    let output = next
        .collect()
        .await
        .expect("stale control cannot cancel the new run");
    assert_eq!(output.stop_reason, StopReason::EndTurn);
}

#[tokio::test]
async fn cancelled_marker_after_assistant_appends_distinct_turn() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .expect("agent should build");
    {
        let mut messages = agent.conversation.messages.lock();
        messages.push(Message::user("continue after max tokens"));
        messages.push(Message::assistant_with_metadata(
            MessageContent::Text("partial answer".to_string()),
            MessageMetadata {
                stop_reason: Some(StopReason::MaxTokens),
                ..Default::default()
            },
        ));
    }
    let event_tx = agent.event_emitter();

    record_cancelled_turn_if_needed(&agent, &event_tx, 2)
        .await
        .expect("cancelled marker should persist");

    let messages = agent.conversation.messages.lock();
    assert_eq!(messages.len(), 3);
    let Message::Assistant(previous) = &messages[1] else {
        panic!("expected prior assistant turn");
    };
    assert_eq!(previous.stop_reason, Some(StopReason::MaxTokens));
    assert_eq!(messages[1].display_text(), "partial answer");

    let Message::Assistant(cancelled) = &messages[2] else {
        panic!("expected distinct cancelled assistant turn");
    };
    assert_eq!(cancelled.stop_reason, Some(StopReason::Cancelled));
    assert_eq!(messages[2].display_text(), "");
}

#[tokio::test]
async fn cancelled_stream_response_after_assistant_appends_distinct_turn() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .expect("agent should build");
    {
        let mut messages = agent.conversation.messages.lock();
        messages.push(Message::user("continue after max tokens"));
        messages.push(Message::assistant_with_metadata(
            MessageContent::Text("partial answer".to_string()),
            MessageMetadata {
                stop_reason: Some(StopReason::MaxTokens),
                ..Default::default()
            },
        ));
    }
    let event_tx = agent.event_emitter();
    let response = request::cancelled_response("test-model");

    record_model_turn(&agent, &event_tx, 2, &response)
        .await
        .expect("cancelled response should record");

    let messages = agent.conversation.messages.lock();
    assert_eq!(messages.len(), 3);
    let Message::Assistant(previous) = &messages[1] else {
        panic!("expected prior assistant turn");
    };
    assert_eq!(previous.stop_reason, Some(StopReason::MaxTokens));
    assert_eq!(messages[1].display_text(), "partial answer");

    let Message::Assistant(cancelled) = &messages[2] else {
        panic!("expected distinct cancelled assistant turn");
    };
    assert_eq!(cancelled.stop_reason, Some(StopReason::Cancelled));
    assert_eq!(messages[2].display_text(), "");
}

#[tokio::test]
async fn stream_cancel_after_tool_result_preserves_tool_history() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let provider = FastToolThenPendingProvider::default();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .tool(FastTool)
            .memory(memory.clone())
            .session_id("stream-cancel-tool")
            .build()
            .expect("agent should build"),
    );
    let mut stream = agent.run_stream(RunInput::new("use the fast tool"));

    wait_for_stream_event(&mut stream, "tool finish", |event| {
        matches!(event, SessionEvent::Tool(ToolEvent::Finished(_)))
    })
    .await;
    stream.control().cancel();

    wait_for_stream_completion(&mut stream, "cancelled completion").await;
    let stored = memory
        .load("stream-cancel-tool")
        .await
        .expect("history should load after cancel");

    assert!(stored.iter().any(|message| {
        message.as_tool_result().is_some_and(|result| {
            result.tool_name == "FastTool" && result.model_content_text() == "fast tool complete"
        })
    }));
    assert_cancelled_assistant(
        stored.last().expect("cancel marker should be persisted"),
        "",
    );
}

#[tokio::test]
async fn idle_agent_cancel_does_not_cancel_future_run() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let agent = Agent::builder()
        .provider(provider)
        .build()
        .expect("agent should build");

    agent.cancel();
    let output = run_agent(&agent, RunInput::new("hello"))
        .await
        .expect("idle cancel must not poison the next run");

    assert_eq!(output.text(), "answer");
}

#[tokio::test]
async fn concurrent_runs_return_already_running() {
    let provider = PendingProvider::default();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .build()
            .expect("agent should build"),
    );
    let running_agent = Arc::clone(&agent);
    let first_run =
        tokio::spawn(async move { run_agent(&running_agent, RunInput::new("first")).await });

    for _ in 0..20 {
        if provider.calls() > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    let second_run = run_agent(&agent, RunInput::new("second"))
        .await
        .expect_err("second run should fail while the first run is active");
    assert!(matches!(second_run, MimirError::AlreadyRunning));

    agent.cancel();
    let first_result = tokio::time::timeout(Duration::from_millis(200), first_run)
        .await
        .expect("active cancel should unblock first run")
        .expect("first run task should not panic");
    assert!(matches!(first_result, Err(MimirError::Cancelled)));
}

#[test]
fn hard_cancel_takes_priority_over_graceful_cancel() {
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    graceful_cancel.cancel();
    run_cancel.cancel();

    assert_eq!(
        cancel::poll_cancellation(&mut control_rx, &run_cancel, &graceful_cancel),
        Some(cancel::CancellationKind::Hard)
    );
}

#[tokio::test]
async fn hard_cancel_takes_priority_over_graceful_during_provider_open() {
    let provider = PendingProvider::default();
    let agent = Agent::builder()
        .provider(provider)
        .build()
        .expect("agent should build");
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    graceful_cancel.cancel();
    run_cancel.cancel();

    let execution = ExecutionController::new(None);

    let selection = agent
        .model_selection(&crate::runner::resolved_model(&agent))
        .expect("test model must resolve");

    let result = request::open_stream(
        &agent,
        (empty_completion_request(), &selection),
        &mut control_rx,
        &run_cancel,
        &graceful_cancel,
        &execution,
        None,
    )
    .await;

    assert!(matches!(
        result,
        Err(request::ModelAttemptError::Cancelled {
            graceful: false,
            ..
        })
    ));
    assert_eq!(execution.snapshot().model_calls, 0);
}

#[tokio::test]
async fn closed_control_channel_cancels_provider_setup() {
    let provider = PendingProvider::default();
    let agent = Agent::builder()
        .provider(provider.clone())
        .build()
        .expect("agent should build");
    let (control_tx, mut control_rx) = mpsc::channel(1);
    drop(control_tx);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();

    let execution = ExecutionController::new(None);

    let selection = agent
        .model_selection(&crate::runner::resolved_model(&agent))
        .expect("test model must resolve");

    let result = tokio::time::timeout(
        Duration::from_millis(200),
        request::open_stream(
            &agent,
            (empty_completion_request(), &selection),
            &mut control_rx,
            &run_cancel,
            &graceful_cancel,
            &execution,
            None,
        ),
    )
    .await
    .expect("closed control channel should not hang");

    assert!(matches!(
        result,
        Err(request::ModelAttemptError::Cancelled {
            graceful: false,
            ..
        })
    ));
    assert!(run_cancel.is_cancelled());
    assert!(
        provider.calls() <= 1,
        "provider setup should not hot-loop after control channel closes"
    );
}

#[tokio::test]
async fn closed_control_channel_cancels_stream_collection() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let agent = Agent::builder()
        .provider(provider)
        .build()
        .expect("agent should build");
    let event_tx = agent.event_emitter();
    let (_stream_tx, stream_rx) = mpsc::channel(1);
    let (control_tx, mut control_rx) = mpsc::channel(1);
    drop(control_tx);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();

    let result = tokio::time::timeout(
        Duration::from_millis(200),
        request::collect_stream_response(
            &agent,
            CompletionStream::new(stream_rx),
            StreamAccumulator::new(),
            request::StreamRequestContext {
                grant: None,
                event_tx: &event_tx,

                tool_snapshot: &agent.tools.snapshot(),
                control_rx: &mut control_rx,
                turn: 1,
                run_cancel: &run_cancel,
                graceful_cancel: &graceful_cancel,
                model: "test-model",
                provider_id: "test-provider",

                usage_source: mimir_memory::UsageSource::Main,
            },
        ),
    )
    .await
    .expect("closed control channel should not hang");

    assert!(matches!(
        result,
        Err(request::ModelAttemptError::Cancelled {
            graceful: false,
            ..
        })
    ));
    assert!(run_cancel.is_cancelled());
}

#[tokio::test]
async fn hard_cancel_takes_priority_over_graceful_during_stream_collection() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let agent = Agent::builder()
        .provider(provider)
        .build()
        .expect("agent should build");
    let event_tx = agent.event_emitter();
    let (_stream_tx, stream_rx) = mpsc::channel(1);
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    graceful_cancel.cancel();
    run_cancel.cancel();

    let result = request::collect_stream_response(
        &agent,
        CompletionStream::new(stream_rx),
        StreamAccumulator::new(),
        request::StreamRequestContext {
            grant: None,
            event_tx: &event_tx,

            tool_snapshot: &agent.tools.snapshot(),
            control_rx: &mut control_rx,
            turn: 1,
            run_cancel: &run_cancel,
            graceful_cancel: &graceful_cancel,
            model: "test-model",
            provider_id: "test-provider",

            usage_source: mimir_memory::UsageSource::Main,
        },
    )
    .await;

    assert!(matches!(
        result,
        Err(request::ModelAttemptError::Cancelled {
            graceful: false,
            ..
        })
    ));
}

#[tokio::test]
async fn hard_cancel_returns_settled_partial_thinking_response() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let agent = Agent::builder()
        .provider(provider)
        .build()
        .expect("agent should build");
    let event_tx = agent.event_emitter();
    let (_stream_tx, stream_rx) = mpsc::channel(1);
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let mut accumulator = StreamAccumulator::new();
    accumulator.process_event(StreamEvent::ThinkingDelta {
        index: 0,
        thinking: "partial reasoning".to_string(),
        kind: ThinkingKind::Hidden,
    });
    run_cancel.cancel();

    let result = request::collect_stream_response(
        &agent,
        CompletionStream::new(stream_rx),
        accumulator,
        request::StreamRequestContext {
            grant: None,
            event_tx: &event_tx,

            tool_snapshot: &agent.tools.snapshot(),
            control_rx: &mut control_rx,
            turn: 1,
            run_cancel: &run_cancel,
            graceful_cancel: &graceful_cancel,
            model: "test-model",
            provider_id: "test-provider",

            usage_source: mimir_memory::UsageSource::Main,
        },
    )
    .await;

    let Err(request::ModelAttemptError::Cancelled {
        graceful: false,
        response: Some(response),
    }) = result
    else {
        panic!("hard cancellation should retain its partial response");
    };
    assert_eq!(response.stop_reason, StopReason::Cancelled);
    assert!(matches!(
        response.message.content(),
        Some(MessageContent::Blocks(blocks))
            if matches!(
                &blocks[0],
                mimir_types::ContentBlock::Thinking {
                    thinking,
                    ..
                } if thinking == "partial reasoning"
            )
    ));
}
