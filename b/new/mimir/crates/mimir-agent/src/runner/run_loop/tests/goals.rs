// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#[derive(Clone)]
struct GoalScriptProvider {
    steps: Arc<Mutex<VecDeque<GoalProviderStep>>>,
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
}

enum GoalProviderStep {
    TruncatedReview,
    Text {
        text: &'static str,
        usage: Usage,
    },
    Tools(Vec<(&'static str, serde_json::Value)>),
    Error(&'static str),
    Pending(Arc<tokio::sync::Notify>),
    GatedText {
        reached: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
        text: &'static str,
    },
}

impl GoalScriptProvider {
    fn new(steps: impl IntoIterator<Item = GoalProviderStep>) -> Self {
        Self {
            steps: Arc::new(Mutex::new(steps.into_iter().collect())),
            requests: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn requests(&self) -> Vec<CompletionRequest> {
        self.requests.lock().expect("goal requests mutex").clone()
    }
}

#[async_trait]
impl Provider for GoalScriptProvider {
    fn name(&self) -> &'static str {
        "goal-script"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        self.requests
            .lock()
            .expect("goal requests mutex")
            .push(request);
        let step = self
            .steps
            .lock()
            .expect("goal steps mutex")
            .pop_front()
            .expect("goal provider script exhausted");
        match step {
            GoalProviderStep::TruncatedReview => Ok(goal_text_response(
                r#"{"verdict":"accept"}"#,
                StopReason::MaxTokens,
                Usage::default(),
            )),
            GoalProviderStep::Text { text, usage } => {
                Ok(goal_text_response(text, StopReason::EndTurn, usage))
            }
            GoalProviderStep::Tools(tools) => Ok(goal_tool_response(tools)),
            GoalProviderStep::Error(message) => Err(MimirError::Provider(message.to_string())),
            GoalProviderStep::Pending(reached) => {
                reached.notify_one();
                pending().await
            }
            GoalProviderStep::GatedText {
                reached,
                release,
                text,
            } => {
                reached.notify_one();
                release.notified().await;
                Ok(goal_text_response(
                    text,
                    StopReason::EndTurn,
                    Usage::default(),
                ))
            }
        }
    }
}

struct GoalMutationTool(Arc<AtomicUsize>);

#[async_trait]
impl mimir_tools::Tool for GoalMutationTool {
    fn name(&self) -> &'static str {
        "goal_mutation"
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({"type": "object"})
    }

    async fn execute(
        &self,
        _input: serde_json::Value,
        _ctx: &mimir_tools::ToolContext,
    ) -> mimir_tools::ToolResult {
        self.0.fetch_add(1, Ordering::SeqCst);
        mimir_tools::ToolResult::success("mutated")
    }
}

fn goal_record() -> mimir_types::GoalRecord {
    mimir_types::GoalRecord {
        id: mimir_types::GoalId::new("goal-runtime-test"),
        revision: 1,
        objective: "Deliver the verified change".to_string(),
        phase: mimir_types::GoalPhase::Active,
        cause: mimir_types::GoalCause::Started,
        reason: None,
        review_gap: None,
        work_rounds_started: 1,
        completion: None,
        done_when: Vec::new(),
        max_rounds: None,
        started_at: "2026-09-28T10:00:00Z".into(),
        alternative: None,
        accepted_alternatives: Vec::new(),
    }
}

fn goal_input() -> (RunInput, mimir_types::GoalController) {
    let record = goal_record();
    let controller = mimir_types::GoalController::new(record.clone());
    let goal = mimir_types::GoalContext::with_controller(record.id, controller.clone());
    (
        RunInput::new("Deliver the verified change").with_task_intent(TaskIntent::Goal { goal }),
        controller,
    )
}

fn goal_agent(provider: GoalScriptProvider) -> Agent {
    Agent::builder()
        .provider(provider)
        .tool(mimir_tools::goal::FinishGoalTool::new(|_| Vec::new()))
        .build()
        .expect("goal agent should build")
}

fn finish_step() -> GoalProviderStep {
    GoalProviderStep::Tools(vec![(
        mimir_tools::tool_names::FINISH_GOAL,
        serde_json::json!({
            "checklist": [
                {"requirement": "Deliver the change", "evidence": "cargo test passed (12 tests)"}
            ]
        }),
    )])
}

fn text_step(text: &'static str) -> GoalProviderStep {
    GoalProviderStep::Text {
        text,
        usage: Usage::default(),
    }
}

const REPORT: &str = "## Outcome\nThe change is delivered.";

fn request_text(request: &CompletionRequest) -> String {
    let mut text = request.instructions.stable.clone().unwrap_or_default();
    text.push('\n');
    text.push_str(
        request
            .instructions
            .request_local
            .as_deref()
            .unwrap_or_default(),
    );
    for message in &request.messages {
        text.push('\n');
        text.push_str(&message.model_text());
    }
    text
}

fn verdict_step(verdict: &'static str, reason: &'static str) -> GoalProviderStep {
    GoalProviderStep::Text {
        text: Box::leak(
            serde_json::json!({"verdict": verdict, "reason": reason})
                .to_string()
                .into_boxed_str(),
        ),
        usage: Usage {
            input_tokens: 30,
            output_tokens: 4,
            cache_read_tokens: 20,
            total_tokens: 34,
            ..Default::default()
        },
    }
}

fn goal_text_response(
    text: &'static str,
    stop_reason: StopReason,
    usage: Usage,
) -> CompletionStream {
    let (tx, rx) = mpsc::channel(16);
    tokio::spawn(async move {
        let _ = tx
            .send(StreamEvent::MessageStart {
                id: "goal-message".to_string(),
                model: "goal-script".to_string(),
            })
            .await;
        let _ = tx
            .send(StreamEvent::ContentBlockStart {
                index: 0,
                block_type: "text".to_string(),
                id: None,
                name: None,
                provider_data: serde_json::Value::Null,
            })
            .await;
        let _ = tx
            .send(StreamEvent::TextDelta {
                index: 0,
                text: text.to_string(),
            })
            .await;
        let _ = tx.send(StreamEvent::ContentBlockStop { index: 0 }).await;
        let _ = tx
            .send(StreamEvent::MessageDelta {
                stop_reason: Some(stop_reason),
                usage: Some(usage),
            })
            .await;
        let _ = tx.send(StreamEvent::MessageStop).await;
    });
    CompletionStream::new(rx)
}

fn goal_tool_response(tools: Vec<(&'static str, serde_json::Value)>) -> CompletionStream {
    let (tx, rx) = mpsc::channel(32);
    tokio::spawn(async move {
        let _ = tx
            .send(StreamEvent::MessageStart {
                id: "goal-tools".to_string(),
                model: "goal-script".to_string(),
            })
            .await;
        for (index, (name, arguments)) in tools.into_iter().enumerate() {
            let _ = tx
                .send(StreamEvent::ContentBlockStart {
                    index,
                    block_type: "tool_use".to_string(),
                    id: Some(format!("goal-tool-{index}")),
                    name: Some(name.to_string()),
                    provider_data: serde_json::Value::Null,
                })
                .await;
            let _ = tx
                .send(StreamEvent::InputJsonDelta {
                    index,
                    partial_json: arguments.to_string(),
                })
                .await;
            let _ = tx.send(StreamEvent::ContentBlockStop { index }).await;
        }
        let _ = tx
            .send(StreamEvent::MessageDelta {
                stop_reason: Some(StopReason::ToolUse),
                usage: Some(Usage::default()),
            })
            .await;
        let _ = tx.send(StreamEvent::MessageStop).await;
    });
    CompletionStream::new(rx)
}

#[tokio::test]
async fn goal_accept_requests_the_closing_report_then_ends_the_run() {
    let provider = GoalScriptProvider::new([
        finish_step(),
        verdict_step("accept", "tests observed"),
        text_step(REPORT),
    ]);
    let captured = provider.clone();
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let agent = Agent::builder()
        .provider(provider)
        .tool(mimir_tools::goal::FinishGoalTool::new(|_| Vec::new()))
        .memory(memory.clone())
        .session_id("goal-accept")
        .max_tokens(4096)
        .build()
        .unwrap();
    agent.set_mode(SessionMode::Plan);
    let (input, controller) = goal_input();

    let output = run_agent(&agent, input)
        .await
        .expect("goal should complete");

    let requests = captured.requests();
    assert_eq!(requests.len(), 3, "work, review, closing report");
    // A gateway can hide a model's thinking capability while still counting
    // its reasoning against the same output budget as the verdict.
    assert_eq!(requests[1].max_tokens, 4096);
    assert_eq!(agent.recorded_mode(), Some(SessionMode::Build));
    assert!(
        crate::runner::retained_context::text(&requests[0])
            .contains("You are operating in [BUILD] mode.")
    );
    let review = requests[1].messages[0].display_text();
    assert!(
        review.contains(
            "1. Requirement: Deliver the change\n   Evidence: cargo test passed (12 tests)"
        )
    );
    assert!(request_text(&requests[2]).contains("Write your closing report to the user now"));
    assert_eq!(output.text(), REPORT);
    assert_eq!(output.stop_reason, StopReason::EndTurn);
    let record = controller.snapshot().unwrap();
    assert_eq!(record.phase, mimir_types::GoalPhase::Complete);
    assert_eq!(record.cause, mimir_types::GoalCause::ReviewAccepted);
    let completion = output.goal_completion.expect("completion is reported");
    assert_eq!(completion.checklist[0].requirement, "Deliver the change");
    let projection = memory
        .project_session("goal-accept", mimir_memory::SessionLeafTarget::Default)
        .await
        .unwrap();
    assert_eq!(projection.mode, Some(SessionMode::Build));
    let persisted = projection.goal.clone().expect("goal is persisted");
    assert_eq!(persisted.phase, mimir_types::GoalPhase::Complete);
    assert_eq!(persisted.completion, Some(completion));
}

#[tokio::test]
async fn goal_natural_stop_continues_with_a_plain_request() {
    let provider = GoalScriptProvider::new([
        text_step("I inspected the task but have not finished it yet."),
        finish_step(),
        verdict_step("accept", "the continued work is verified"),
        text_step(REPORT),
    ]);
    let captured = provider.clone();
    let agent = goal_agent(provider);
    let (input, controller) = goal_input();

    run_agent(&agent, input)
        .await
        .expect("goal should complete");

    let record = controller.snapshot().unwrap();
    assert_eq!(record.phase, mimir_types::GoalPhase::Complete);
    assert_eq!(record.work_rounds_started, 2);
    let requests = captured.requests();
    let continued = request_text(&requests[1]);
    assert!(continued.contains(crate::goal::prompt::CONTINUE_GUIDANCE));
    assert!(!continued.contains("[GOAL"));
}

#[tokio::test]
async fn goal_gap_keeps_the_goal_active_until_the_gap_is_closed() {
    let provider = GoalScriptProvider::new([
        finish_step(),
        verdict_step("gap", "show the focused regression"),
        text_step("I will verify the regression."),
        finish_step(),
        verdict_step("accept", "regression is now visible"),
        text_step(REPORT),
    ]);
    let captured = provider.clone();
    let agent = goal_agent(provider);
    let (input, controller) = goal_input();

    run_agent(&agent, input)
        .await
        .expect("goal should complete");

    let requests = captured.requests();
    assert_eq!(requests.len(), 6);
    assert!(request_text(&requests[2]).contains("Not complete yet: show the focused regression"));
    let retained = crate::runner::retained_context::text(&requests[2]);
    assert!(
        retained.contains(r#""reviewGap":"show the focused regression""#),
        "{retained}"
    );
    assert!(
        request_text(&requests[3])
            .contains("The completion review is still waiting on: show the focused regression")
    );
    assert!(
        requests[4].messages[0]
            .display_text()
            .contains("Previous gap: show the focused regression")
    );
    let record = controller.snapshot().unwrap();
    assert_eq!(record.phase, mimir_types::GoalPhase::Complete);
    assert_eq!(record.review_gap, None);
}

#[tokio::test]
async fn criteria_reach_the_reviewer_and_keep_their_latest_verdicts() {
    let provider = GoalScriptProvider::new([
        finish_step(),
        text_step(
            r#"{"verdict":"gap","reason":"run the hub suite","criteria":[{"met":true,"evidence":"test_partial_kept passed"},{"met":false}]}"#,
        ),
        text_step("Running the hub suite."),
        finish_step(),
        text_step(
            r#"{"verdict":"accept","reason":"both hold","criteria":[{"met":true,"evidence":"test_partial_kept passed again"},{"met":true,"evidence":"9 passed"}]}"#,
        ),
        text_step(REPORT),
    ]);
    let captured = provider.clone();
    let agent = goal_agent(provider);
    let mut record = goal_record();
    record.done_when = vec![
        mimir_types::GoalCriterion::unmet("Partial file survives"),
        mimir_types::GoalCriterion::unmet("Hub suite passes"),
    ];
    let controller = mimir_types::GoalController::new(record.clone());
    let input = RunInput::new("Deliver the verified change").with_task_intent(TaskIntent::Goal {
        goal: mimir_types::GoalContext::with_controller(record.id, controller.clone()),
    });

    run_agent(&agent, input)
        .await
        .expect("goal should complete");

    let requests = captured.requests();
    let retained = crate::runner::retained_context::text(&requests[0]);
    assert!(retained.contains(r#""doneWhen":["Partial file survives","Hub suite passes"]"#));
    assert!(retained.contains("goal_state.doneWhen lists the user's acceptance criteria"));
    let review = &requests[1];
    assert!(
        review.messages[0]
            .display_text()
            .contains("Done-when criteria:\n1. Partial file survives\n2. Hub suite passes")
    );
    assert!(
        review
            .instructions
            .stable
            .as_deref()
            .unwrap()
            .contains(r#"Add "criteria""#)
    );
    let reviewed = agent
        .conversation
        .messages
        .lock()
        .iter()
        .filter_map(|message| message.as_tool_result())
        .filter(|result| result.tool_name == mimir_tools::tool_names::FINISH_GOAL)
        .map(|result| {
            serde_json::from_value::<mimir_types::GoalRecord>(
                result.details[mimir_tools::goal::GOAL_DETAILS_KEY].clone(),
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let evidence = |record: &mimir_types::GoalRecord| {
        record
            .done_when
            .iter()
            .map(|criterion| criterion.evidence.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        evidence(&reviewed[0]),
        [Some("test_partial_kept passed".to_string()), None]
    );
    assert_eq!(reviewed[0].phase, mimir_types::GoalPhase::Active);
    let finished = controller.snapshot().unwrap();
    assert_eq!(finished.phase, mimir_types::GoalPhase::Complete);
    assert_eq!(
        evidence(&finished),
        [
            Some("test_partial_kept passed again".to_string()),
            Some("9 passed".to_string())
        ]
    );
}

#[tokio::test]
async fn the_round_limit_pauses_the_goal_after_its_last_round() {
    let provider = GoalScriptProvider::new([
        text_step("First round, not done."),
        text_step("Second round, still not done."),
    ]);
    let captured = provider.clone();
    let agent = goal_agent(provider);
    let mut record = goal_record();
    record.max_rounds = std::num::NonZeroU32::new(2);
    let controller = mimir_types::GoalController::new(record.clone());
    let input = RunInput::new("Deliver the verified change").with_task_intent(TaskIntent::Goal {
        goal: mimir_types::GoalContext::with_controller(record.id, controller.clone()),
    });

    run_agent(&agent, input)
        .await
        .expect("a goal out of rounds pauses");

    let requests = captured.requests();
    assert_eq!(requests.len(), 2, "no third round starts");
    let retained = crate::runner::retained_context::text(&requests[1]);
    assert!(
        retained.contains(r#""round":2,"reviewGap":null,"maxRounds":2"#),
        "{retained}"
    );
    assert!(retained.contains("goal_state.maxRounds caps the work rounds"));
    let record = controller.snapshot().unwrap();
    assert_eq!(record.phase, mimir_types::GoalPhase::Paused);
    assert_eq!(record.cause, mimir_types::GoalCause::RoundLimit);
    assert_eq!(record.work_rounds_started, 2);
}

#[tokio::test]
async fn goal_review_failure_pauses_and_keeps_the_review_usage() {
    let review_usage = Usage {
        input_tokens: 40,
        output_tokens: 3,
        cache_read_tokens: 31,
        total_tokens: 43,
        ..Default::default()
    };
    let provider = GoalScriptProvider::new([
        finish_step(),
        GoalProviderStep::Text {
            text: "not-json",
            usage: review_usage,
        },
    ]);
    let captured = provider.clone();
    let agent = goal_agent(provider);
    let (input, controller) = goal_input();

    let output = run_agent(&agent, input)
        .await
        .expect("failed review should settle");

    let record = controller.snapshot().unwrap();
    assert_eq!(record.phase, mimir_types::GoalPhase::Paused);
    assert_eq!(record.cause, mimir_types::GoalCause::ReviewUnavailable);
    assert_eq!(captured.requests().len(), 2, "a paused goal ends the run");
    assert_eq!(output.usage.cache_read_tokens, 31);
    assert!(output.tool_calls.iter().any(|call| {
        call.is_error
            && call
                .result
                .contains("the goal is paused until the user resumes it")
    }));
}

#[tokio::test]
async fn a_truncated_review_cannot_close_a_goal() {
    let provider = GoalScriptProvider::new([finish_step(), GoalProviderStep::TruncatedReview]);
    let agent = goal_agent(provider.clone());
    let (input, controller) = goal_input();
    let output = run_agent(&agent, input)
        .await
        .expect("review should settle");

    let record = controller.snapshot().unwrap();
    assert_eq!(record.phase, mimir_types::GoalPhase::Paused);
    assert_eq!(record.cause, mimir_types::GoalCause::ReviewUnavailable);
    assert_eq!(provider.requests().len(), 2);
    assert!(
        output
            .tool_calls
            .iter()
            .any(|call| { call.is_error && call.result.contains("output limit") })
    );
}

#[tokio::test]
async fn goal_cancelled_during_review_pauses_the_goal() {
    let reached = Arc::new(tokio::sync::Notify::new());
    let provider = GoalScriptProvider::new([
        finish_step(),
        GoalProviderStep::Pending(Arc::clone(&reached)),
    ]);
    let agent = Arc::new(goal_agent(provider));
    let (input, controller) = goal_input();
    let mut stream = agent.run_stream(input);
    tokio::time::timeout(Duration::from_secs(5), reached.notified())
        .await
        .expect("the review should start");

    stream.control().cancel();
    loop {
        if let SessionEvent::Run(RunEvent::Complete(_) | RunEvent::Error { .. }) =
            next_stream_event(&mut stream, "cancelled review").await
        {
            break;
        }
    }

    let record = controller.snapshot().unwrap();
    assert_eq!(record.phase, mimir_types::GoalPhase::Paused);
    assert_eq!(record.cause, mimir_types::GoalCause::Manual);
}

#[tokio::test]
async fn goal_provider_failure_durably_pauses_active_goal() {
    let provider = GoalScriptProvider::new([GoalProviderStep::Error("provider unavailable")]);
    let agent = goal_agent(provider);
    let (input, controller) = goal_input();

    let error = run_agent(&agent, input)
        .await
        .expect_err("provider failure should remain an error");
    let record = controller.snapshot().unwrap();

    assert!(error.to_string().contains("provider unavailable"));
    assert_eq!(record.phase, mimir_types::GoalPhase::Paused);
    assert_eq!(record.cause, mimir_types::GoalCause::RuntimeFailure);
    assert!(record.reason.unwrap().contains("provider unavailable"));
}

#[tokio::test]
async fn goal_finish_runs_alone_in_its_batch() {
    let mutations = Arc::new(AtomicUsize::new(0));
    let provider = GoalScriptProvider::new([
        GoalProviderStep::Tools(vec![
            ("goal_mutation", serde_json::json!({})),
            (
                mimir_tools::tool_names::FINISH_GOAL,
                serde_json::json!({
                    "checklist": [{"requirement": "Deliver the change", "evidence": "tests passed"}]
                }),
            ),
        ]),
        verdict_step("accept", "verified"),
        text_step(REPORT),
    ]);
    let agent = Agent::builder()
        .provider(provider)
        .tool(GoalMutationTool(Arc::clone(&mutations)))
        .tool(mimir_tools::goal::FinishGoalTool::new(|_| Vec::new()))
        .build()
        .expect("mixed goal agent should build");
    let (input, controller) = goal_input();

    let output = run_agent(&agent, input)
        .await
        .expect("isolated finish should complete");

    assert_eq!(mutations.load(Ordering::SeqCst), 0);
    assert_eq!(
        controller.snapshot().unwrap().phase,
        mimir_types::GoalPhase::Complete
    );
    assert!(output.tool_calls.iter().any(|call| {
        call.name == "goal_mutation"
            && call.is_error
            && call.result.contains("finish_goal must be called alone")
    }));
}

#[tokio::test]
async fn goal_edit_during_review_discards_the_stale_verdict() {
    let reached = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let provider = GoalScriptProvider::new([
        finish_step(),
        GoalProviderStep::GatedText {
            reached: Arc::clone(&reached),
            release: Arc::clone(&release),
            text: r#"{"verdict":"accept","reason":"stale"}"#,
        },
        finish_step(),
        verdict_step("accept", "the revised objective is verified"),
        text_step(REPORT),
    ]);
    let captured = provider.clone();
    let agent = Arc::new(goal_agent(provider));
    let (input, controller) = goal_input();
    let mut stream = agent.run_stream(input);
    tokio::time::timeout(Duration::from_secs(5), reached.notified())
        .await
        .expect("the review should start");

    let reviewing = controller.snapshot().unwrap();
    controller
        .edit(
            reviewing.revision,
            mimir_types::GoalTerms::new("Deliver the revised change", Vec::new(), None).unwrap(),
        )
        .unwrap();
    release.notify_one();
    let output =
        wait_for_stream_completion(&mut stream, "fresh completion after stale accept").await;

    assert!(request_text(&captured.requests()[2]).contains("The goal changed during the review"));
    assert!(output.goal_completion.is_some());
    let record = controller.snapshot().unwrap();
    assert_eq!(record.phase, mimir_types::GoalPhase::Complete);
    assert_eq!(record.objective, "Deliver the revised change");
}

#[tokio::test]
async fn goal_steering_waits_for_the_review_and_joins_the_report_request() {
    let reached = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let provider = GoalScriptProvider::new([
        finish_step(),
        GoalProviderStep::GatedText {
            reached: Arc::clone(&reached),
            release: Arc::clone(&release),
            text: r#"{"verdict":"accept","reason":"verified"}"#,
        },
        text_step(REPORT),
    ]);
    let captured = provider.clone();
    let agent = Arc::new(goal_agent(provider));
    let (input, controller) = goal_input();
    let mut stream = agent.run_stream(input);
    tokio::time::timeout(Duration::from_secs(5), reached.notified())
        .await
        .expect("the review should start");

    assert!(
        stream
            .control()
            .steer(crate::RunInput::new("also mention the public API"))
    );
    release.notify_one();
    let output = wait_for_stream_completion(&mut stream, "steered completion").await;

    assert_eq!(output.text(), REPORT);
    assert_eq!(
        controller.snapshot().unwrap().phase,
        mimir_types::GoalPhase::Complete
    );
    let requests = captured.requests();
    assert_eq!(requests.len(), 3);
    assert!(requests[2].messages.iter().any(|message| {
        message.role() == Role::User
            && message.model_text().contains("<real_time_follow_up>")
            && message
                .display_text()
                .contains("also mention the public API")
    }));
}

#[tokio::test]
async fn goal_rounds_without_work_pause_the_goal_and_real_tool_use_resets_the_count() {
    let mutations = Arc::new(AtomicUsize::new(0));
    let provider = GoalScriptProvider::new([
        text_step("Thinking about it."),
        GoalProviderStep::Tools(vec![("goal_mutation", serde_json::json!({}))]),
        text_step("Changed something."),
        // Bookkeeping alone is not progress.
        GoalProviderStep::Tools(vec![(
            mimir_tools::tool_names::UPDATE_STATUS,
            serde_json::json!({}),
        )]),
        text_step("Only bookkeeping."),
        text_step("Still thinking."),
        text_step("Still thinking."),
    ]);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .tool(GoalMutationTool(Arc::clone(&mutations)))
        .tool(mimir_tools::goal::FinishGoalTool::new(|_| Vec::new()))
        .build()
        .unwrap();
    let (input, controller) = goal_input();

    run_agent(&agent, input)
        .await
        .expect("a stalled goal pauses");

    let requests = captured.requests();
    assert_eq!(requests.len(), 7);
    let continuation = crate::goal::prompt::CONTINUE_GUIDANCE;
    let stalled = crate::goal::prompt::STALLED_GUIDANCE;
    assert!(request_text(&requests[1]).contains(continuation));
    assert!(request_text(&requests[3]).contains(continuation));
    assert!(request_text(&requests[5]).contains(continuation));
    assert!(!request_text(&requests[5]).contains(stalled));
    assert!(request_text(&requests[6]).contains(stalled));
    let record = controller.snapshot().unwrap();
    assert_eq!(record.phase, mimir_types::GoalPhase::Paused);
    assert_eq!(record.cause, mimir_types::GoalCause::NoProgress);
}

#[tokio::test]
async fn resumed_goal_carries_the_open_review_gap() {
    let provider = GoalScriptProvider::new([
        finish_step(),
        verdict_step("accept", "entry point verified"),
        text_step(REPORT),
    ]);
    let captured = provider.clone();
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let agent = Agent::builder()
        .provider(provider)
        .tool(mimir_tools::goal::FinishGoalTool::new(|_| Vec::new()))
        .memory(memory.clone())
        .session_id("resumed-goal")
        .build()
        .unwrap();
    let mut record = goal_record();
    record.phase = mimir_types::GoalPhase::Paused;
    record.review_gap = Some("verify the entry point".into());
    let controller = mimir_types::GoalController::restored(record.clone());
    controller.resume(1).unwrap();
    let input = RunInput::continue_task("").with_task_intent(TaskIntent::Goal {
        goal: mimir_types::GoalContext::with_controller(record.id, controller.clone()),
    });

    let output = run_agent(&agent, input)
        .await
        .expect("resumed goal should run");

    assert!(output.goal_completion.is_some());
    assert!(
        crate::runner::retained_context::text(&captured.requests()[0])
            .contains(r#""reviewGap":"verify the entry point""#)
    );
    let projection = memory
        .project_session("resumed-goal", mimir_memory::SessionLeafTarget::Default)
        .await
        .unwrap();
    assert_eq!(
        projection.goal.as_ref().unwrap().phase,
        mimir_types::GoalPhase::Complete
    );
}
