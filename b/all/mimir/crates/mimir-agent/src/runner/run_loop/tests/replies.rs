// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

#[derive(Clone)]
struct ReplyScriptProvider {
    window: u64,
    replies: Arc<Mutex<VecDeque<Vec<StreamEvent>>>>,
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
    /// Holds back the reply to a request without tools.
    hold_answer: Option<Arc<tokio::sync::Notify>>,
}

impl ReplyScriptProvider {
    fn new(replies: impl IntoIterator<Item = Vec<StreamEvent>>) -> Self {
        Self {
            window: TEST_CONTEXT_WINDOW,
            replies: Arc::new(Mutex::new(replies.into_iter().collect())),
            requests: Arc::new(Mutex::new(Vec::new())),
            hold_answer: None,
        }
    }

    fn requests(&self) -> Vec<CompletionRequest> {
        self.requests.lock().expect("reply requests").clone()
    }
}

#[async_trait]
impl Provider for ReplyScriptProvider {
    fn name(&self) -> &'static str {
        "reply-script"
    }

    fn context_window(&self, _: &str) -> u64 {
        self.window
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            thinking: true,
            ..Default::default()
        }
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        let no_tools = request.options.tool_choice == mimir_provider::ToolChoice::None;
        self.requests.lock().expect("reply requests").push(request);
        if let Some(hold) = self.hold_answer.as_ref().filter(|_| no_tools) {
            hold.notified().await;
        }
        let events = self
            .replies
            .lock()
            .expect("reply script")
            .pop_front()
            .expect("reply script exhausted");
        let (tx, rx) = mpsc::channel(32);
        tokio::spawn(async move {
            for event in events {
                let _ = tx.send(event).await;
            }
        });
        Ok(CompletionStream::new(rx))
    }
}

fn block(
    index: usize,
    block_type: &str,
    call: Option<&str>,
    body: StreamEvent,
) -> Vec<StreamEvent> {
    vec![
        StreamEvent::ContentBlockStart {
            index,
            block_type: block_type.into(),
            id: call.map(|_| format!("call-{index}")),
            name: call.map(str::to_string),
            provider_data: serde_json::Value::Null,
        },
        body,
        StreamEvent::ContentBlockStop { index },
    ]
}

fn thought(text: &str) -> Vec<StreamEvent> {
    block(
        0,
        "thinking",
        None,
        StreamEvent::ThinkingDelta {
            index: 0,
            thinking: text.into(),
            kind: ThinkingKind::Full,
        },
    )
}

fn answer(text: &str) -> Vec<StreamEvent> {
    block(
        0,
        "text",
        None,
        StreamEvent::TextDelta {
            index: 0,
            text: text.into(),
        },
    )
}

fn call(index: usize, name: &str, arguments: &str) -> Vec<StreamEvent> {
    block(
        index,
        "tool_use",
        Some(name),
        StreamEvent::InputJsonDelta {
            index,
            partial_json: arguments.into(),
        },
    )
}

fn reply(blocks: Vec<Vec<StreamEvent>>, stop_reason: StopReason) -> Vec<StreamEvent> {
    let mut events = blocks.into_iter().flatten().collect::<Vec<_>>();
    events.push(StreamEvent::MessageDelta {
        stop_reason: Some(stop_reason),
        usage: Some(Usage::default()),
    });
    events.push(StreamEvent::MessageStop);
    events
}

#[tokio::test]
async fn a_thought_alone_goes_on_and_stays_in_the_history() {
    let provider = ReplyScriptProvider::new([
        reply(
            vec![thought("I should read the file.")],
            StopReason::EndTurn,
        ),
        reply(vec![answer("The file is empty.")], StopReason::EndTurn),
    ]);
    let captured = provider.clone();
    let agent = Agent::builder().provider(provider).build().unwrap();

    let output = run_agent(&agent, RunInput::new("What is in the file?"))
        .await
        .unwrap();

    assert_eq!(output.text(), "The file is empty.");
    let requests = captured.requests();
    assert_eq!(requests.len(), 2);
    assert!(crate::runner::retained_context::text(&requests[1]).contains("held only reasoning"));
    assert!(requests[1].messages.iter().any(|message| {
        message.content_blocks().iter().any(|block| {
            matches!(block, mimir_types::ContentBlock::Thinking { thinking, .. }
                if thinking == "I should read the file.")
        })
    }));
}

#[tokio::test]
async fn an_empty_reply_is_asked_again_unchanged_at_most_twice() {
    for empties in [1, 5] {
        let replies = (0..empties)
            .map(|_| reply(Vec::new(), StopReason::EndTurn))
            .chain([reply(vec![answer("Hi.")], StopReason::EndTurn)]);
        let provider = ReplyScriptProvider::new(replies);
        let captured = provider.clone();
        let agent = Agent::builder().provider(provider).build().unwrap();

        let output = run_agent(&agent, RunInput::new("Hello")).await.unwrap();

        let requests = captured.requests();
        assert_eq!(output.text(), if empties == 1 { "Hi." } else { "" });
        assert_eq!(requests.len(), if empties == 1 { 2 } else { 3 });
        assert!(
            requests
                .iter()
                .all(|request| request.messages == requests[0].messages)
        );
    }
}

#[tokio::test]
async fn thoughts_alone_end_the_run_after_two_in_a_row() {
    let provider =
        ReplyScriptProvider::new((0..3).map(|_| reply(vec![thought("Hm.")], StopReason::EndTurn)));
    let captured = provider.clone();
    let agent = Agent::builder().provider(provider).build().unwrap();

    run_agent(&agent, RunInput::new("Hello")).await.unwrap();

    let requests = captured.requests();
    assert_eq!(requests.len(), 3);
    assert!(
        requests
            .iter()
            .all(|request| !matches!(request.messages.last(), Some(Message::Assistant(_))))
    );
}

#[tokio::test]
async fn after_a_cut_thought_the_hint_to_go_on_is_repeated() {
    let mut replies = (0..3)
        .map(|_| reply(vec![thought("First I")], StopReason::MaxTokens))
        .collect::<Vec<_>>();
    replies.push(reply(vec![answer("Done.")], StopReason::EndTurn));
    let provider = ReplyScriptProvider::new(replies);
    let captured = provider.clone();
    let agent = Agent::builder().provider(provider).build().unwrap();

    run_agent(&agent, RunInput::new("Think it over"))
        .await
        .unwrap();

    let requests = captured.requests();
    assert_eq!(requests.len(), 4);
    for request in &requests[1..] {
        let last = request.messages.last().expect("messages");
        assert!(matches!(last, Message::System(_)), "{last:?}");
        assert!(
            last.model_text().contains("Continue from exactly"),
            "{last:?}"
        );
    }
}

#[tokio::test]
async fn a_reply_cut_inside_a_call_runs_the_complete_calls_before_it() {
    let provider = ReplyScriptProvider::new([
        reply(
            vec![
                call(0, "goal_mutation", "{}"),
                call(1, "goal_mutation", r#"{"text": "unfini"#),
            ],
            StopReason::MaxTokens,
        ),
        reply(vec![answer("Done.")], StopReason::EndTurn),
    ]);
    let captured = provider.clone();
    let runs = Arc::new(AtomicUsize::new(0));
    let agent = Agent::builder()
        .provider(provider)
        .tool(GoalMutationTool(Arc::clone(&runs)))
        .build()
        .unwrap();

    let output = run_agent(&agent, RunInput::new("Change both"))
        .await
        .unwrap();

    assert_eq!(output.text(), "Done.");
    let requests = captured.requests();
    let results = requests[1]
        .messages
        .iter()
        .filter_map(Message::as_tool_result)
        .map(mimir_types::ToolResultMessage::model_content_text)
        .collect::<Vec<_>>();
    assert_eq!(results.len(), 2, "{results:?}");
    assert_eq!(results[0], "mutated", "{results:?}");
    assert_eq!(runs.load(Ordering::SeqCst), 1);
    assert!(
        results[1].contains("cut off before it was complete"),
        "{results:?}"
    );
}

#[tokio::test]
async fn oversized_request_has_a_typed_context_diagnostic() {
    let prompt = " t x".repeat(10_000);
    for window in [8_192, 32_768] {
        let mut provider =
            ReplyScriptProvider::new([reply(vec![answer("Done.")], StopReason::EndTurn)]);
        provider.window = window;
        let captured = provider.clone();
        let agent = Agent::builder().provider(provider).build().unwrap();
        let result = run_agent(&agent, RunInput::new(prompt.clone())).await;
        if window == 8_192 {
            assert_eq!(
                mimir_types::FailureDiagnostic::from(&result.unwrap_err()),
                mimir_types::FailureDiagnostic::ContextOverflow
            );
            assert!(captured.requests().is_empty());
        } else {
            assert_eq!(result.unwrap().text(), "Done.");
            assert_eq!(captured.requests().len(), 1);
        }
    }
}

struct LongTool;

#[async_trait]
impl mimir_tools::Tool for LongTool {
    fn name(&self) -> &'static str {
        "long"
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({"type": "object"})
    }

    async fn execute(
        &self,
        _input: serde_json::Value,
        _ctx: &mimir_tools::ToolContext,
    ) -> mimir_tools::ToolResult {
        mimir_tools::ToolResult::success("first line\n".to_string() + &"a, b; c.\n".repeat(1_700))
    }
}

#[tokio::test]
async fn a_first_result_the_provider_refuses_is_shown_as_far_as_it_fits() {
    let mut provider = ReplyScriptProvider::new([
        reply(vec![call(0, "long", "{}")], StopReason::ToolUse),
        vec![StreamEvent::Error {
            failure: mimir_types::ProviderFailure::context_overflow(
                "request (16723 tokens) exceeds the available context size (16384 tokens)",
                None,
            ),
        }],
        reply(vec![answer("Done.")], StopReason::EndTurn),
    ]);
    provider.window = 16_384;
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .tool(LongTool)
        .build()
        .unwrap();

    let output = run_agent(&agent, RunInput::new("Run it")).await.unwrap();

    assert_eq!(output.text(), "Done.");
    let shown = captured.requests()[1..]
        .iter()
        .map(|request| {
            let result = request.messages.iter().find_map(Message::as_tool_result);
            result.expect("the result").model_content_text()
        })
        .collect::<Vec<_>>();
    assert_eq!(shown.len(), 2);
    assert!(shown[1].starts_with("first line\n"));
    assert!(shown[1].len() + 6_000 < shown[0].len());
}

struct ProbeTool {
    changes: bool,
    runs: Arc<AtomicUsize>,
}

#[async_trait]
impl mimir_tools::Tool for ProbeTool {
    fn name(&self) -> &'static str {
        "probe"
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({"type": "object", "properties": {"x": {"type": "integer"}}})
    }

    async fn execute(
        &self,
        _input: serde_json::Value,
        _ctx: &mimir_tools::ToolContext,
    ) -> mimir_tools::ToolResult {
        let run = self.runs.fetch_add(1, Ordering::SeqCst);
        mimir_tools::ToolResult::success(if self.changes {
            format!("run {run}")
        } else {
            "nothing found".to_string()
        })
    }
}

/// `calls` times the same call, then `last`.
async fn repeat_a_call(
    calls: usize,
    changes: bool,
    last: impl IntoIterator<Item = Vec<StreamEvent>>,
) -> (String, Vec<CompletionRequest>, usize) {
    let provider = ReplyScriptProvider::new((0..calls).map(|_| probe("{}")).chain(last));
    let captured = provider.clone();
    let runs = Arc::new(AtomicUsize::new(0));
    let agent = Agent::builder()
        .provider(provider)
        .tool(ProbeTool {
            changes,
            runs: Arc::clone(&runs),
        })
        .build()
        .unwrap();
    let output = run_agent(&agent, RunInput::new("Look it up"))
        .await
        .unwrap();
    (
        output.text().to_string(),
        captured.requests(),
        runs.load(Ordering::SeqCst),
    )
}

fn probe(input: &str) -> Vec<StreamEvent> {
    reply(vec![call(0, "probe", input)], StopReason::ToolUse)
}

#[tokio::test]
async fn one_call_repeated_without_end_is_named_once_and_then_ends_the_run() {
    let limit = crate::runner::stop::SAME_CALL_LIMIT;
    let answered = || reply(vec![answer("Nothing was found.")], StopReason::EndTurn);
    let told = |request: &CompletionRequest| {
        crate::runner::retained_context::text(request).contains("calling them again returns them again")
    };
    let last = |request: &CompletionRequest| {
        request.options.tool_choice == mimir_provider::ToolChoice::None
            && crate::runner::retained_context::text(request)
                .contains("no more tools run in this run")
    };

    let (text, requests, runs) = repeat_a_call(limit, false, [answered()]).await;
    assert_eq!(text, "Nothing was found.");
    assert_eq!((requests.len(), runs), (limit + 1, limit));
    assert!(told(&requests[limit]) && !requests[..limit].iter().any(told));
    assert!(!requests.iter().any(last), "tools stay");

    // The call comes again: one request for an answer, and a call in its reply does not run.
    let (_, requests, runs) = repeat_a_call(limit + 1, false, [probe("{}")]).await;
    assert_eq!((requests.len(), runs), (limit + 2, limit + 1));
    assert!(last(&requests[limit + 1]) && !requests[..=limit].iter().any(last));

    // Another call: the run goes on as before.
    let (text, requests, _) =
        repeat_a_call(limit, false, [probe("{\"x\": 1}"), probe("{}"), answered()]).await;
    assert_eq!(
        (text.as_str(), requests.len()),
        ("Nothing was found.", limit + 3)
    );
    assert!(!requests.iter().any(last));

    for (calls, changes) in [(limit - 1, false), (limit + 5, true)] {
        let (_, requests, _) = repeat_a_call(calls, changes, [answered()]).await;
        assert!(
            !requests
                .iter()
                .any(|request| told(request) || last(request))
        );
    }
}

#[tokio::test]
async fn a_message_during_the_last_answer_of_a_repeating_run_gets_its_tools() {
    let limit = crate::runner::stop::SAME_CALL_LIMIT;
    let mut provider = ReplyScriptProvider::new(
        (0..=limit).map(|_| probe("{}")).chain([
            reply(vec![answer("Nothing was found.")], StopReason::EndTurn),
            probe("{\"x\": 1}"),
            reply(vec![answer("Found it.")], StopReason::EndTurn),
        ]),
    );
    let hold = Arc::new(tokio::sync::Notify::new());
    provider.hold_answer = Some(Arc::clone(&hold));
    let captured = provider.clone();
    let runs = Arc::new(AtomicUsize::new(0));
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .tool(ProbeTool {
                changes: false,
                runs: Arc::clone(&runs),
            })
            .build()
            .unwrap(),
    );
    let mut stream = agent.run_stream(RunInput::new("Look it up"));
    wait_for_stream_event(&mut stream, "the last answer", |event| {
        matches!(event, SessionEvent::Run(RunEvent::Status(text)) if text == super::SAME_CALL_REASON)
    })
    .await;
    assert!(stream.control().steer(RunInput::new("Try x = 1")));
    hold.notify_one();

    let output = wait_for_stream_completion(&mut stream, "the second answer").await;
    assert_eq!(output.text(), "Found it.");
    assert_eq!(runs.load(Ordering::SeqCst), limit + 2);
    assert_eq!(captured.requests().len(), limit + 4);
}

#[tokio::test]
async fn after_a_call_the_window_cut_short_the_history_is_compressed() {
    let long = || reply(vec![call(0, "long", "{}")], StopReason::ToolUse);
    let cut = || {
        reply(
            vec![call(
                0,
                "write_file",
                "{\"path\": \"a.txt\", \"content\": \"one two",
            )],
            StopReason::MaxTokens,
        )
    };
    let mut provider = ReplyScriptProvider::new([
        long(),
        long(),
        cut(),
        cut(),
        reply(vec![answer("Done.")], StopReason::EndTurn),
    ]);
    provider.window = 16_384;
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .memory(mimir_memory::JsonlSessionStore::temporary())
        .max_tokens(12_000)
        .tool(LongTool)
        .tool(mimir_tools::file_write::WriteFileTool)
        .build()
        .unwrap();

    run_agent(&agent, RunInput::new("Write it down"))
        .await
        .unwrap();

    let requests = captured.requests();
    let rooms = requests
        .iter()
        .map(|request| request.max_tokens)
        .collect::<Vec<_>>();
    assert!(
        rooms[2] < 12_000,
        "the window leaves less than asked for: {rooms:?}"
    );
    assert_eq!(rooms[3], 12_000, "{rooms:?}");
    let folded = |index: usize| {
        requests[index]
            .messages
            .iter()
            .any(|message| message.model_text().starts_with("History processor:"))
    };
    assert!(folded(3) && !folded(2));
}
