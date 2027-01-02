// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::super::*;

use super::support::*;

#[tokio::test]
async fn escape_still_confirms_the_stop_when_the_controller_has_already_settled() {
    use crate::runtime::controller::{PromptOutcome, SessionUpdate};

    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.begin_stream();
    app.state.cancel_stream();
    // The terminal can read both queued events after the controller becomes idle.
    let mut output = empty_agent_output();
    output.stop_reason = StopReason::Cancelled;
    app.handle_agent_event(Some(SessionEvent::Run(RunEvent::Complete(Box::new(
        output,
    )))));
    let finished = SessionUpdate::Finished(Ok(PromptOutcome {
        stop_reason: StopReason::Cancelled,
        interaction: None,
    }));
    app.apply_session_update(Ok((None, finished))).await;

    assert!(!app.state.view.is_streaming);
    assert!(
        app.state
            .transcript
            .ends_with_system("Interrupted. The next message goes on from here.")
    );
}

#[tokio::test]
async fn answered_user_request_becomes_tool_transcript_and_resumes_agent() {
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_ask_user_agent(&mut app, calls.clone());
    app.submit_prompt(prompt_submission("ask me")).await;

    for _ in 0..32 {
        if app.state.transcript.active_user_request().is_some() {
            break;
        }
        handle_next_session_event(&mut app, "ask_user should emit a start event").await;
    }
    assert!(app.state.transcript.active_user_request().is_some());
    let user_turns_before = app
        .state
        .transcript
        .turns
        .iter()
        .filter(|turn| turn.role == crate::state::TurnRole::User)
        .count();

    app.handle_key_events(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
        .await
        .unwrap();
    let note = "  Keep commas, exactly,\nand trailing text  ";
    app.state.insert_str(note);
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(app.state.transcript.active_user_request().is_none());
    assert_eq!(
        app.state.input_surface(),
        crate::state::InputSurface::Prompt
    );
    assert!(app.state.input_is_empty());
    assert_eq!(
        app.state
            .transcript
            .turns
            .iter()
            .filter(|turn| turn.role == crate::state::TurnRole::User)
            .count(),
        user_turns_before
    );
    let answered = app
        .state
        .transcript
        .progressing_parts()
        .iter()
        .find_map(|part| match part {
            TurnPart::Tool(tool) => tool.ask_user_response.as_ref(),
            _ => None,
        })
        .expect("answered request should remain as a tool transcript row");
    assert_eq!(answered.answers[0].selected_options, ["Both"]);
    assert_eq!(answered.answers[0].freeform_text.as_deref(), Some(note));

    tokio::time::timeout(Duration::from_secs(1), async {
        while calls.load(std::sync::atomic::Ordering::SeqCst) < 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("agent should resume after the answer");
    assert!(app.controller().is_busy());
    assert!(app.state.view.is_streaming);

    app.handle_app_event(AppEvent::Cancel).await.unwrap();
    drain_until_stream_cancelled(&mut app).await;
}

#[tokio::test]
async fn a_question_answered_before_its_start_event_keeps_its_row() {
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_ask_user_agent(&mut app, calls.clone());
    let runtime = app.session.runtime_state.clone().unwrap();
    app.submit_prompt(prompt_submission("ask me")).await;
    tokio::time::timeout(Duration::from_secs(2), async {
        while runtime.user_requests().pending().is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    // The list of open questions is read while the events of the tool still wait.
    app.reconcile_live_session();
    assert!(app.state.transcript.active_user_request().is_some());

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    assert!(runtime.user_requests().pending().is_empty());

    let answered = |app: &App| {
        app.state
            .transcript
            .progressing_parts()
            .iter()
            .filter(|part| matches!(part, TurnPart::Tool(tool) if tool.ask_user_response.is_some()))
            .count()
    };
    for _ in 0..32 {
        if answered(&app) > 0 {
            break;
        }
        handle_next_session_event(&mut app, "the answered question should get its row").await;
    }
    assert_eq!(answered(&app), 1);
    assert!(app.state.transcript.active_user_request().is_none());

    app.handle_app_event(AppEvent::Cancel).await.unwrap();
    drain_until_stream_cancelled(&mut app).await;
}

#[tokio::test]
async fn an_approval_answered_elsewhere_leaves_each_shown_request_with_its_own_prompt() {
    use mimir_tools::ask_user::{
        AskUserAnswer, AskUserOption, AskUserQuestion, AskUserResponse, ToolApprovalDetails,
    };
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_ask_user_agent(&mut app, Arc::new(std::sync::atomic::AtomicUsize::new(0)));
    let runtime = app.session.runtime_state.clone().unwrap();
    let approval = |path: &str| {
        let prompt = format!("Allow `edit_file` on {path}?");
        let wait = runtime.begin_tool_approval(
            vec![AskUserQuestion {
                id: "approve_tool_execution".into(),
                prompt: prompt.clone(),
                allow_multiple: false,
                options: ["Approve", "Deny"]
                    .map(|label| AskUserOption {
                        label: label.into(),
                        description: String::new(),
                    })
                    .into(),
            }],
            ToolApprovalDetails {
                tool: "edit_file".into(),
                cwd: "/project".into(),
                reason: "Edits a file".into(),
                input_json: None,
            },
        );
        let id = runtime.user_requests().pending().pop().unwrap().id;
        (id, prompt, wait)
    };
    let (first, first_prompt, _first_wait) = approval("a.rs");
    let (second, second_prompt, _second_wait) = approval("b.rs");
    app.submit_prompt(prompt_submission("ask me")).await;
    tokio::time::timeout(Duration::from_secs(2), async {
        while runtime.user_requests().pending().len() < 3 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    app.updates = app.controller().subscribe();
    for (id, prompt) in [(&first, &first_prompt), (&second, &second_prompt)] {
        app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::ApprovalRequested {
            id: id.clone(),
            name: "edit_file".into(),
            questions: vec![AskUserQuestion {
                id: "approve_tool_execution".into(),
                prompt: prompt.clone(),
                allow_multiple: false,
                options: Vec::new(),
            }],
        })));
    }

    assert!(runtime.user_requests().answer(
        &first,
        None,
        AskUserResponse {
            answers: vec![AskUserAnswer {
                question_id: "approve_tool_execution".into(),
                selected_options: vec!["Approve".into()],
                freeform_text: None,
                none_of_above: false,
            }],
        }
    ));
    app.reconcile_live_session();

    let pending = runtime.user_requests().pending();
    for shown in app.state.transcript.active_requests() {
        let request = pending
            .iter()
            .find(|request| shown.request_id() == Some(request.id.as_str()))
            .expect("every shown request is still pending");
        assert_eq!(
            shown.current_question_prompt(),
            Some(request.questions[0].prompt.as_str()),
            "a shown request shows the prompt of the request its answer goes to"
        );
    }
    let current = app.state.transcript.active_user_request().unwrap();
    assert_eq!(current.request_id(), Some(second.as_str()));
    assert_eq!(
        current.current_question_prompt(),
        Some(second_prompt.as_str())
    );

    app.handle_app_event(AppEvent::Cancel).await.unwrap();
    drain_until_idle(&mut app).await;
}

#[tokio::test]
async fn conflicting_goal_and_plan_commands_are_rejected_while_streaming() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    app.submit_prompt(prompt_submission("/goal keep working"))
        .await;
    wait_for_active_session_entry(&mut app).await;

    for command in ["/goal another objective", "/plan replace the goal"] {
        app.state.insert_str(command);
        app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
            .await
            .unwrap();
        assert!(app.has_active_goal());
        assert!(app.controller().is_busy());
    }
    assert!(app.state.input_is_empty());
}

#[tokio::test]
async fn failed_goal_start_does_not_commit_active_state() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.submit_prompt(prompt_submission("/goal 30t work without an agent"))
        .await;

    assert!(!app.controller().host_for_test().session.has_active_goal());
}

#[tokio::test]
async fn active_goal_guidance_is_durable_and_queued_without_cancellation() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    app.submit_prompt(prompt_submission("/goal 30t finish cleanly"))
        .await;
    wait_for_active_session_entry(&mut app).await;
    assert!(
        app.controller()
            .presentation()
            .goal
            .as_ref()
            .is_some_and(|goal| goal
                .controller
                .snapshot()
                .is_some_and(|record| record.phase == mimir_types::GoalPhase::Active))
    );

    enqueue_realtime_follow_up(&mut app, prompt_submission("also check the edge case")).await;

    assert_eq!(app.controller().follow_ups.pending_count(), 1);
    assert!(app.controller().is_busy());
    assert!(
        app.controller()
            .presentation()
            .goal
            .as_ref()
            .is_some_and(|goal| goal
                .controller
                .snapshot()
                .is_some_and(|record| record.phase == mimir_types::GoalPhase::Active))
    );
    assert!(!app.state.view.is_cancelling_stream());
    app.controller().cancel();
    drain_until_idle(&mut app).await;
}

#[tokio::test]
async fn rejected_goal_steering_queues_an_ordinary_follow_up() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent(&mut app);
    let crate::goal::GoalAction::Start(goal) = app
        .controller()
        .host_for_test()
        .session
        .lower_goal(
            crate::commands::GoalCommand::Start {
                objective: "finish cleanly".to_string(),
                done_when: Vec::new(),
                max_rounds: None,
            },
            Some(mimir_agent::RunInput::new("finish cleanly")),
            None,
            None,
        )
        .expect("goal should prepare")
    else {
        panic!("goal should start");
    };
    app.controller().host_for_test().session.commit_goal(goal);
    assert!(app.controller().host_for_test().session.has_active_goal());
    assert!(!app.controller().is_busy());

    let _admission = app.controller().acquire_prompt().unwrap();
    enqueue_realtime_follow_up(&mut app, prompt_submission("start the next request")).await;

    let queued = app
        .controller()
        .follow_ups
        .front()
        .expect("rejected steering should queue the prompt");
    assert!(!matches!(
        queued.input().task_intent(),
        mimir_types::TaskIntent::Goal { .. }
    ));
    assert_eq!(app.controller().follow_ups.pending_count(), 1);
    assert_eq!(
        app.controller()
            .follow_ups
            .front()
            .unwrap()
            .input()
            .visible_text(),
        "start the next request"
    );
}

#[tokio::test]
async fn goal_controls_leave_an_unrelated_root_running() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    app.start_agent_input(mimir_agent::RunInput::new("ordinary work"));
    wait_for_active_session_entry(&mut app).await;
    let controller = app.controller().clone();
    let crate::goal::GoalAction::Start(goal) = controller
        .host_for_test_async()
        .await
        .session
        .lower_goal(
            crate::commands::GoalCommand::Start {
                objective: "separate goal".into(),
                done_when: Vec::new(),
                max_rounds: None,
            },
            Some(mimir_agent::RunInput::new("separate goal")),
            None,
            None,
        )
        .unwrap()
    else {
        panic!("goal should prepare");
    };
    controller
        .host_for_test_async()
        .await
        .session
        .commit_goal(goal);
    for command in [
        crate::commands::GoalCommand::Start {
            objective: "conflict".into(),
            done_when: Vec::new(),
            max_rounds: None,
        },
        crate::commands::GoalCommand::Resume { guidance: None },
    ] {
        assert!(
            controller
                .execute_goal(command, Some(mimir_agent::RunInput::new("conflict")), None)
                .await
                .is_err(),
            "start/resume keep busy refusal"
        );
    }
    for command in [
        crate::commands::GoalCommand::Edit {
            objective: Some("separate edited goal".into()),
            max_rounds: None,
        },
        crate::commands::GoalCommand::Pause,
        crate::commands::GoalCommand::Edit {
            objective: Some("separate paused goal".into()),
            max_rounds: None,
        },
        crate::commands::GoalCommand::Clear,
    ] {
        controller.execute_goal(command, None, None).await.unwrap();
        assert!(controller.is_busy());
        assert!(
            !controller
                .host_for_test_async()
                .await
                .session
                .is_cancelling_stream()
        );
    }
    controller.cancel();
    drain_until_idle(&mut app).await;
}

#[tokio::test]
async fn goal_edit_steers_and_pause_cancels_the_matching_root() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    app.submit_prompt(prompt_submission("/goal old objective"))
        .await;
    wait_for_active_session_entry(&mut app).await;
    let controller = app.controller().clone();
    let record = controller
        .host_for_test_async()
        .await
        .session
        .goal_record()
        .unwrap();
    assert_eq!(
        controller.presentation().stream_goal.as_ref(),
        Some(&record.id)
    );
    controller
        .execute_goal(
            crate::commands::GoalCommand::Edit {
                objective: Some("new objective".into()),
                max_rounds: None,
            },
            None,
            None,
        )
        .await
        .unwrap();
    let guidance_id = controller
        .follow_ups
        .front()
        .expect("goal edit admits guidance")
        .command_id()
        .to_string();
    let mut guidance = controller.observe_request_completion(&guidance_id);
    loop {
        let update = app.updates.recv().await.unwrap();
        let accepted = matches!(&update.1, crate::runtime::controller::SessionUpdate::FollowUpAccepted { input } if input.prompt_command_id() == Some(guidance_id.as_str()));
        app.apply_session_update(Ok(update)).await;
        if accepted {
            break;
        }
    }
    assert_eq!(app.state.transcript.pending_inputs().len(), 1);
    assert_eq!(
        controller
            .host_for_test_async()
            .await
            .session
            .goal_record()
            .unwrap()
            .objective,
        "new objective"
    );
    assert!(
        !controller
            .host_for_test_async()
            .await
            .session
            .is_cancelling_stream()
    );
    controller
        .execute_goal(crate::commands::GoalCommand::Pause, None, None)
        .await
        .unwrap();
    app.apply_session_update(Ok((None, crate::runtime::controller::SessionUpdate::State)))
        .await;
    assert!(app.state.transcript.pending_inputs().is_empty());
    drain_until_idle(&mut app).await;
    assert_eq!(
        guidance.outcome().await.unwrap().unwrap().stop_reason,
        mimir_types::StopReason::Cancelled
    );
    assert!(!controller.has_queued_inputs());
    assert_eq!(
        controller
            .host_for_test_async()
            .await
            .session
            .goal_record()
            .unwrap()
            .phase,
        mimir_types::GoalPhase::Paused
    );
}

#[tokio::test]
async fn ctrl_c_arms_quit_after_an_answered_user_request() {
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_ask_user_agent(&mut app, calls.clone());
    app.submit_prompt(prompt_submission("ask me")).await;
    for _ in 0..32 {
        if app.state.transcript.active_user_request().is_some() {
            break;
        }
        handle_next_session_event(&mut app, "ask_user should emit a start event").await;
    }
    app.handle_key_events(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
        .await
        .unwrap();
    app.state.insert_str("note");
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    assert!(app.state.transcript.active_user_request().is_none());
    app.handle_app_event(AppEvent::Cancel).await.unwrap();
    drain_until_stream_cancelled(&mut app).await;
    assert!(!app.state.view.is_streaming);

    app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    assert!(app.state.view.quit_armed);
}

#[tokio::test]
async fn blocked_submission_does_not_overwrite_newer_draft() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.insert_image(test_image_source("abc123"));
    let submitted = app
        .state
        .prepare_input_submission()
        .expect("image prompt should prepare");
    app.state.commit_input_submission(&submitted);
    app.state.insert_str("newer draft");
    let session_id = app.session.config.id.clone();
    app.pending_compression = Some(PendingCompression {
        completion: app.controller().observe_request_completion("42"),
        session_id,
        cancellation: CancellationToken::new(),
        started_at: Instant::now(),
    });

    app.submit_prompt(submitted).await;

    assert_eq!(app.state.prompt.text(), "newer draft");
    assert_eq!(app.state.prompt.image_count(), 0);
    app.state.clear_input();
    app.state.history_previous();
    let recovered = app
        .state
        .prepare_input_submission()
        .unwrap()
        .into_agent_input();
    assert_eq!(recovered.images().len(), 1);
    assert_eq!(recovered.images()[0].source(), &test_image_source("abc123"));
}
