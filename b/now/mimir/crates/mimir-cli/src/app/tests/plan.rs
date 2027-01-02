// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::super::*;

use super::support::*;

// Plan state in history may be stale.
fn current_runtime_context(messages: &[Message]) -> String {
    let texts = messages
        .iter()
        .filter(|message| matches!(message, Message::System(_)))
        .map(Message::model_text)
        .collect::<Vec<_>>();
    let sections = mimir_test_support::current_runtime_context(texts.iter().map(String::as_str));
    assert!(
        !sections.is_empty(),
        "request must contain retained runtime context"
    );
    sections.into_values().collect::<Vec<_>>().join("\n")
}

fn timestamped_plan_path(root: &std::path::Path, plan_slug: &str) -> Option<std::path::PathBuf> {
    let suffix = format!("-{plan_slug}.md");
    std::fs::read_dir(root.join(".mimir").join("plans"))
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with(&suffix))
        })
}

#[tokio::test]
async fn completed_plan_lifecycle_clears_the_current_plan_for_fresh_planning() {
    let tmp = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    attach_noop_agent(&mut app);

    let document = app
        .plan_store
        .save_proposed("session-a", &sample_plan_markdown("Completed plan"))
        .expect("saved plan should write");
    restore_plan_for_document(
        &mut app,
        &document,
        mimir_memory::PlanLifecycleStatus::Accepted,
    )
    .expect("accepted lifecycle should restore");
    assert!(app.state.plan.has_document());

    let completed = document.lifecycle(mimir_memory::PlanLifecycleStatus::Completed);
    app.apply_session_update(Ok((
        None,
        crate::runtime::controller::SessionUpdate::PlanChanged(completed),
    )))
    .await;

    assert!(!app.state.plan.has_document());
    assert!(app.state.plan.lifecycle().is_none());
    assert!(!app.state.plan.review_is_pending());

    app.toggle_plan_mode();
    assert!(app.state.is_plan_mode());
    assert!(!app.state.plan.review_is_pending());
}

fn assert_proposed_transcript_contract(app: &App) {
    let parts = app
        .state
        .transcript
        .turns
        .last()
        .expect("proposed turn should commit")
        .parts
        .as_slice();
    let card = parts
        .iter()
        .find_map(|part| match part {
            crate::state::TurnPart::Plan(card) => Some(card),
            _ => None,
        })
        .expect("the proposed plan should commit as a card");
    assert!(card.complete);
    assert_eq!(
        card.markdown,
        sample_plan_markdown("Structured plan").trim()
    );
    assert!(parts.iter().any(|part| matches!(
        part,
        crate::state::TurnPart::Text(text)
            if text.content() == "draft text that stays transcript text"
    )));
    assert!(parts.iter().any(|part| matches!(
        part,
        crate::state::TurnPart::Tool(tool)
            if tool.id == "tool-1" && tool.status == crate::state::ToolStatus::Done
    )));
}

#[tokio::test]
async fn plan_proposal_thin_app_flow_persists_and_opens_review() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.set_input_mode(crate::state::InputMode::Plan).await;
    attach_noop_agent(&mut app);
    app.state
        .set_status_items(vec![in_progress_status("Draft plan")]);
    app.handle_agent_event(Some(SessionEvent::Stream(StreamEvent::TextDelta {
        index: 0,
        text: "draft text that stays transcript text".to_string(),
    })));
    app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Started {
        target_path: None,
        invocation_id: "read-invocation-1".into(),
        name: "read_file".to_string(),
        id: "tool-1".to_string(),
        input: json!({ "path": "crates/mimir-cli/src/app/plan_flow.rs" }),
        presentation: ToolPresentation::new(ToolDisplayKind::FileRead, "Read file"),
    })));
    app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Finished(
        crate::state::finished_tool_for_test(
            "tool-1",
            "read_file",
            "plan flow contents",
            false,
            ToolOutputProfile::default(),
            ToolPresentation::new(ToolDisplayKind::FileRead, "Read file"),
            Some(Duration::from_millis(12)),
        ),
    ))));

    app.handle_agent_event(Some(SessionEvent::Stream(StreamEvent::TextDelta {
        index: 1,
        text: format!(
            "<proposed_plan>\n{}</proposed_plan>\n",
            sample_plan_markdown("Structured plan")
        ),
    })));
    handle_observed_agent_event(
        &mut app,
        SessionEvent::Plan(crate::plan::tests::proposed(
            "plan-1".to_string(),
            "session-a".to_string(),
            &sample_plan("Structured plan"),
        )),
    )
    .await;

    let document = app
        .state
        .plan
        .document()
        .expect("reducer must expose the persisted plan");
    assert!(document.slug.ends_with("-structured-plan"));
    assert!(
        document.path.exists(),
        "event must cross the PlanStore seam"
    );
    assert!(app.state.plan.review_finalization_pending());
    assert!(app.state.status.is_empty());
    assert!(app.state.view.is_streaming);

    app.state.insert_str("keep this draft");
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(app.state.prompt.text(), "keep this draft");

    complete_agent_turn(&mut app);
    assert!(app.state.plan.review_is_pending());
    assert_proposed_transcript_contract(&app);
    assert_eq!(
        app.state.input_surface(),
        crate::state::InputSurface::PlanReview {
            plan_view_open: false,
            prompt_empty: false,
            focus: crate::state::PlanControlFocus::Actions,
        }
    );

    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    assert!(app.state.plan.is_view_open());
    assert_eq!(
        app.state.input_surface(),
        crate::state::InputSurface::PlanReview {
            plan_view_open: true,
            prompt_empty: false,
            focus: crate::state::PlanControlFocus::Actions,
        }
    );
}

#[tokio::test]
async fn persisted_plan_resume_replays_the_answer_plan_card() {
    let tmp = tempfile::tempdir().unwrap();
    let mut session_config = SessionConfig::with_id(tmp.path().join("workspace"), "session-a");
    session_config.agent_dir = tmp.path().join("agent");
    session_config.dir = tmp.path().join("sessions");
    session_config.trace = crate::observability::AgentTraceSettings::disabled();
    let memory =
        mimir_memory::JsonlSessionStore::with_cwd(session_config.dir.clone(), &session_config.cwd);
    let document = crate::plan::PlanStore::for_cwd(&session_config.cwd)
        .save_proposed("session-a", &sample_plan_markdown("Structured plan"))
        .expect("proposed plan should save");

    memory
        .checkpoint(
            "session-a",
            &[
                Message::user("make a plan"),
                Message::assistant(format!(
                    "Here is the plan.\n<proposed_plan>\n{}</proposed_plan>",
                    sample_plan_markdown("Structured plan")
                )),
            ],
            &[],
        )
        .await
        .expect("session should checkpoint");
    memory
        .append_entries(
            "session-a",
            mimir_memory::SessionAppendParent::Active,
            &[mimir_memory::SessionAppendItem::PlanLifecycle(
                document.lifecycle(mimir_memory::PlanLifecycleStatus::ReviewPending),
            )],
        )
        .await
        .expect("plan lifecycle should store");

    let projection = memory
        .project_session("session-a", mimir_memory::SessionLeafTarget::Default)
        .await
        .expect("session should project");

    let durable_lifecycle = projection
        .latest_plan_lifecycle
        .as_ref()
        .expect("projection owner must retain review lifecycle");
    assert_eq!(
        durable_lifecycle.status,
        mimir_memory::PlanLifecycleStatus::ReviewPending
    );
    assert_eq!(durable_lifecycle.artifact, document.identity());
    let snapshot = crate::plan::PlanStore::for_cwd(&session_config.cwd)
        .artifact_snapshot("session-a", &durable_lifecycle.artifact);
    let cold_document = crate::plan::PlanStore::load_artifact(&snapshot)
        .expect("cold artifact read should succeed")
        .expect("durable lifecycle must address a plan");
    assert_eq!(cold_document.sections, document.sections);
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.apply_session_projection(&projection);

    let card = app
        .state
        .transcript
        .turns
        .iter()
        .flat_map(|turn| turn.parts.iter())
        .find_map(|part| match part {
            crate::state::TurnPart::Plan(card) => Some(card),
            _ => None,
        })
        .expect("the proposed plan should replay as a card");
    assert!(card.markdown.starts_with("# Structured plan"));
    assert_eq!(
        mimir_types::PlanProposal::from_markdown(&card.markdown)
            .unwrap()
            .delivery_steps
            .iter()
            .map(|step| step.title.as_str())
            .collect::<Vec<_>>(),
        ["Tool metadata", "Mimir save"]
    );
}

#[tokio::test]
async fn plan_proposed_event_is_ignored_outside_plan_mode() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);

    app.handle_agent_event(Some(SessionEvent::Plan(crate::plan::tests::proposed(
        "plan-1".to_string(),
        "session-a".to_string(),
        &sample_plan("Structured plan"),
    ))));

    assert!(app.state.plan.document().is_none());
    assert!(!app.state.plan.is_view_open());
    assert!(timestamped_plan_path(tmp.path(), "structured-plan").is_none());
}

#[tokio::test]
async fn restore_plan_for_session_uses_lifecycle_plan_artifact() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    attach_noop_agent(&mut app);

    let old = app
        .plan_store
        .save_proposed("session-a", &sample_plan_markdown("Old plan"))
        .expect("old plan should save");
    app.plan_store
        .save_proposed(
            "session-a",
            &sample_plan_markdown("Unrelated restored plan"),
        )
        .expect("saved plan should save");

    restore_plan_for_document(
        &mut app,
        &old,
        mimir_memory::PlanLifecycleStatus::ReviewPending,
    )
    .expect("lifecycle plan should restore");

    let document = app
        .state
        .plan
        .document()
        .expect("lifecycle plan should restore");
    assert!(document.slug.ends_with("-old-plan"));
    assert!(document.markdown.contains("Ship the structured plan."));
    assert!(!app.state.plan.is_view_open());
    assert!(app.state.plan.review_is_pending());
}

#[tokio::test]
async fn invalid_plan_edit_blocks_decisions_and_recovers_without_stale_review() {
    let temp = tempfile::tempdir().unwrap();
    let mut app = App::new_with_session_config(
        EventHandler::new_for_test(),
        SessionConfig::with_id(temp.path(), "session-a"),
    );
    attach_noop_agent(&mut app);
    let saved = app
        .plan_store
        .save_proposed("session-a", &sample_plan_markdown("Exact Display Name"))
        .unwrap();
    let identity =
        mimir_types::PlanArtifactIdentity::new("durable-id", &saved.slug, "Exact Display Name");
    let artifact = app.plan_store.artifact_snapshot("session-a", &identity);
    let document = crate::plan::PlanStore::load_artifact(&artifact)
        .unwrap()
        .unwrap();
    restore_plan_for_document(
        &mut app,
        &document,
        mimir_memory::PlanLifecycleStatus::ReviewPending,
    )
    .unwrap();
    let lifecycle = app.state.plan.lifecycle().cloned().unwrap();
    let generation = app.plan_watcher.generation();
    app.state.plan.open_view();
    std::fs::write(
        &document.path,
        "---\nsessionId: session-a\n---\n## Summary\n---",
    )
    .unwrap();
    app.handle_plan_artifact_changed(generation, &document.path);
    assert!(!app.state.plan.has_document());
    assert!(!app.state.plan.is_view_open());
    assert_eq!(app.state.plan.tracked_artifact(), Some(&artifact));
    assert_eq!(app.state.plan.lifecycle(), Some(&lifecycle));
    assert!(app.plan_watcher.accepts_event(generation, &document.path));
    let count = app.state.transcript.turns.len();
    assert!(!app.reload_current_plan());
    assert!(!app.reload_current_plan());
    assert_eq!(
        app.state.transcript.turns.len(),
        count,
        "unchanged invalid content must not repeat diagnostics"
    );
    app.handle_plan_action(crate::state::PlanAction::Implement);
    app.handle_plan_action(crate::state::PlanAction::SaveAndStop);
    assert!(!app.transition_pending());
    assert_eq!(app.state.plan.lifecycle(), Some(&lifecycle));
    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    assert!(!app.state.plan.is_view_open());

    std::fs::write(&document.path, &document.markdown).unwrap();
    app.handle_plan_artifact_changed(generation, &document.path);
    assert_eq!(app.state.plan.document().unwrap().identity(), identity);
    assert_eq!(
        app.state.transcript.turns.len(),
        count,
        "revalidation must not announce another plan"
    );

    std::fs::write(
        &document.path,
        document
            .markdown
            .replace("sessionId: session-a", "sessionId: other"),
    )
    .unwrap();
    assert!(!app.reload_current_plan());
    assert_eq!(app.state.plan.tracked_artifact(), Some(&artifact));
    std::fs::write(&document.path, &document.markdown).unwrap();
    assert!(app.reload_current_plan());
    assert_eq!(app.state.plan.document().unwrap().identity(), identity);
}

#[tokio::test]
async fn plan_feedback_revises_the_artifact_under_review_with_the_same_tools() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    let recorded = Arc::new(std::sync::Mutex::new(None));
    attach_recording_agent(&mut app, Arc::clone(&recorded));
    app.set_input_mode(crate::state::InputMode::Plan).await;
    handle_observed_agent_event(
        &mut app,
        SessionEvent::Plan(crate::plan::tests::proposed(
            "plan-1".to_string(),
            "session-a".to_string(),
            &sample_plan("Ship feature"),
        )),
    )
    .await;
    complete_agent_turn(&mut app);
    let document = app
        .state
        .plan
        .document()
        .expect("plan event should save document")
        .clone();
    let reloaded_markdown = document
        .markdown
        .replace("Ship the structured plan.", "Reloaded plan body from disk.");
    std::fs::write(&document.path, reloaded_markdown)
        .expect("test should update saved plan artifact");
    assert!(
        app.reload_current_plan(),
        "PlanStore owner should reload disk edits"
    );
    app.state.insert_str("tighten the saved plan");

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    let prompt = match app.events.next().await.unwrap() {
        Event::App(AppEvent::SubmitInput(prompt)) => prompt,
        event => panic!("expected submit app event, got {event:?}"),
    };
    app.submit_prompt(prompt).await;
    assert!(app.controller().is_busy(), "revision stream should start");
    drain_until_idle(&mut app).await;
    assert!(app.state.plan.review_is_pending());

    let recorded = recorded
        .lock()
        .expect("recorded request mutex should not be poisoned")
        .take()
        .unwrap_or_else(|| {
            panic!(
                "provider should capture request; transcript={:?}",
                app.state.transcript.turns
            )
        });
    let context = current_runtime_context(&recorded.messages);
    assert!(context.contains(&document.path.display().to_string()));
    assert!(context.contains("Status: review_pending"));
    assert!(context.contains("[PLAN] mode"));
    let model_text = recorded
        .messages
        .iter()
        .map(Message::model_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        model_text.contains(
            "<issue_description mode=\"plan\">\ntighten the saved plan\n</issue_description>"
        ),
        "{model_text}"
    );
    assert!(
        recorded
            .tool_names
            .iter()
            .any(|name| name == mimir_tools::tool_names::EDIT_FILE)
    );
}
