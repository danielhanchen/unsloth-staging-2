// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::*;
use crate::runtime::{
    RuntimeHost, SessionFrontend, SessionHostOpen, controller::InputDelivery,
    studio_local::StudioLocal,
};
use serde_json::{Value, json};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[derive(Default)]
struct Evidence {
    resident_model: Option<Value>,
    operations: std::collections::HashMap<String, Value>,
    acquires: Vec<Value>,
    releases: Vec<Value>,
    inference: Vec<Value>,
}
struct Server {
    studio: StudioLocal,
    evidence: Arc<Mutex<Evidence>>,
    admission: Arc<tokio::sync::Semaphore>,
    inference: Arc<tokio::sync::Semaphore>,
    entered: tokio::sync::mpsc::UnboundedReceiver<String>,
    fail_release: Arc<AtomicBool>,
    busy: Arc<AtomicBool>,
    lost_acquire: Arc<AtomicBool>,
    lost_inspects: Arc<std::sync::atomic::AtomicUsize>,
    question: Arc<AtomicBool>,
    changed: Arc<AtomicBool>,
    task: tokio::task::JoinHandle<()>,
}
impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}
impl Server {
    #[expect(
        clippy::too_many_lines,
        reason = "the fake Studio server keeps every route and its recorded evidence in one fixture"
    )]
    async fn new() -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let studio = StudioLocal::new(
            &origin,
            "private-fixture-key".into(),
            uuid::Uuid::new_v4().to_string(),
        )
        .unwrap();
        let evidence = Arc::new(Mutex::new(Evidence::default()));
        let admission = Arc::new(tokio::sync::Semaphore::new(100));
        let inference = Arc::new(tokio::sync::Semaphore::new(0));
        let fail_release = Arc::new(AtomicBool::new(false));
        let busy = Arc::new(AtomicBool::new(false));
        let lost_acquire = Arc::new(AtomicBool::new(false));
        let lost_inspects = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let question = Arc::new(AtomicBool::new(false));
        let changed = Arc::new(AtomicBool::new(false));
        let (sender, entered) = tokio::sync::mpsc::unbounded_channel();
        let (ev, ad, inf, fail, busy2, lost, unanswered, ask, change) = (
            evidence.clone(),
            admission.clone(),
            inference.clone(),
            fail_release.clone(),
            busy.clone(),
            lost_acquire.clone(),
            lost_inspects.clone(),
            question.clone(),
            changed.clone(),
        );
        let task = tokio::spawn(async move {
            let mut connections = tokio::task::JoinSet::new();
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let (ev, ad, inf, fail, busy, lost, unanswered, ask, change, sender) = (
                    ev.clone(),
                    ad.clone(),
                    inf.clone(),
                    fail.clone(),
                    busy2.clone(),
                    lost.clone(),
                    unanswered.clone(),
                    ask.clone(),
                    change.clone(),
                    sender.clone(),
                );
                connections.spawn(async move {
                    let mut bytes = Vec::new();
                    let (header_end, length) = loop {
                        let mut part = [0; 8192];
                        let count = socket.read(&mut part).await.unwrap();
                        if count == 0 { return; }
                        bytes.extend_from_slice(&part[..count]);
                        if let Some(end) = bytes.windows(4).position(|window| window == b"\r\n\r\n") {
                            let headers = String::from_utf8_lossy(&bytes[..end]);
                            let length = headers.lines().find_map(|line| line.to_ascii_lowercase().strip_prefix("content-length: ").map(|value| value.parse::<usize>().unwrap())).unwrap_or(0);
                            if bytes.len() >= end + 4 + length { break (end + 4, length); }
                        }
                    };
                    let headers = String::from_utf8_lossy(&bytes[..header_end]).to_ascii_lowercase();
                    let path = headers.lines().next().unwrap().split_whitespace().nth(1).unwrap();
                    if path != "/" {
                        assert!(headers.contains("authorization: bearer private-fixture-key"));
                    }
                    let body: Value = if length == 0 { Value::Null } else { serde_json::from_slice(&bytes[header_end..header_end + length]).unwrap() };
                    let mut status = 200;
                    let mut sse = false;
                    let payload = match path {
                        "/" => { status = 404; "{}".into() }
                        "/api/coding/local-models/catalog" => {
                            let ids: &[&str] = if change.load(Ordering::SeqCst) { &["second"] } else { &["first", "second"] };
                            let resident = ev.lock().unwrap().resident_model.clone();
                            json!({"id":"studio-local","name":"Studio local","models":ids.iter().map(|id| {
                                if *id == "first" && let Some(resident) = &resident { return resident.clone(); }
                                json!({"id":id,"name":"Same local label","api_model":format!("studio/{id}"),"supports_vision":false,"reasoning":{"thinking":false,"toggle":false,"levels":[],"preserve":true}})
                            }).collect::<Vec<_>>()}).to_string()
                        }
                        "/api/coding/local-models/acquire" => {
                            ev.lock().unwrap().acquires.push(body.clone());
                            let operation = body["operation_id"].as_str().unwrap().to_string();
                            ev.lock().unwrap().operations.insert(operation.clone(), json!({"state":"pending"}));
                            sender.send("acquire".into()).unwrap();
                            ad.acquire().await.unwrap().forget();
                            let state = if busy.load(Ordering::SeqCst) { "failed" } else { "protected" };
                            ev.lock().unwrap().operations.insert(operation.clone(), json!({"state":state,"token":operation,"model_id":body["model_id"],"api_model":body["api_model"]}));
                            if lost.load(Ordering::SeqCst) { return; }
                            if state == "failed" { status = 409; json!({"detail":{"error":"coding_model_busy","message":"Studio is loading another model. Retry when it finishes."}}).to_string() }
                            else { json!({"token":operation,"model_id":body["model_id"],"api_model":body["api_model"]}).to_string() }
                        }
                        "/api/coding/local-models/release" => {
                            ev.lock().unwrap().releases.push(body.clone());
                            sender.send("release".into()).unwrap();
                            if fail.load(Ordering::SeqCst) { status = 503; json!({"detail":"private server detail"}).to_string() }
                            else { ev.lock().unwrap().operations.insert(body["operation_id"].as_str().unwrap().into(), json!({"state":"released"})); "{}".into() }
                        }
                        "/api/coding/local-models/inspect" if unanswered.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |left| left.checked_sub(1)).is_ok() => return,
                        "/api/coding/local-models/inspect" => ev.lock().unwrap().operations.get(body["operation_id"].as_str().unwrap()).cloned().unwrap_or(json!({"state":"missing"})).to_string(),
                        "/v1/chat/completions" => {
                            let call = { let mut ev = ev.lock().unwrap(); ev.inference.push(body.clone()); ev.inference.len() };
                            sender.send("inference".into()).unwrap();
                            inf.acquire().await.unwrap().forget();
                            sse = true;
                            let event = if call == 1 && ask.load(Ordering::SeqCst) {
                                json!({"id":"completion","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"question-tool","type":"function","function":{"name":"ask_user","arguments":json!({"questions":[{"id":"path","prompt":"Which path?","allow_multiple":false,"options":[{"label":"src","description":"source"},{"label":"tests","description":"tests"}]}]}).to_string()}}]},"finish_reason":"tool_calls"}]})
                            } else { json!({"id":"completion","choices":[{"index":0,"delta":{"role":"assistant","content":"Done"},"finish_reason":"stop"}]}) };
                            format!("data: {event}\n\ndata: [DONE]\n\n")
                        }
                        _ => panic!("unexpected test endpoint"),
                    };
                    let content = if sse { "text/event-stream" } else { "application/json" };
                    let response = format!("HTTP/1.1 {status} OK\r\nContent-Type: {content}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}", payload.len());
                    let _ = socket.write_all(response.as_bytes()).await;
                });
            }
        });
        Self {
            studio,
            evidence,
            admission,
            inference,
            entered,
            fail_release,
            busy,
            lost_acquire,
            lost_inspects,
            question,
            changed,
            task,
        }
    }

    async fn event(&mut self, expected: &str) {
        loop {
            if self.entered.recv().await.unwrap() == expected {
                return;
            }
        }
    }
    async fn controller(
        &self,
        directory: &std::path::Path,
    ) -> (
        RuntimeHost,
        Arc<crate::runtime::session_registry::SessionAttachment>,
    ) {
        let mut config = crate::session::SessionConfig::with_id(directory, "local-boundary");
        config.dir = directory.join("sessions");
        config.agent_dir = directory.join("agent");
        config.default_provider = Some("studio-local".into());
        config.default_model = Some("first".into());
        config.project_trusted = true;
        config.subagents.enabled = true;
        let store = crate::config::ConfigStore::from_agent_dir(&config.agent_dir);
        let mut runtime = RuntimeHost::new(store, SessionFrontend::Headless);
        runtime.studio_local = Some(self.studio.clone());
        let (attachment, _) = runtime
            .open_controller(
                SessionHostOpen {
                    session_config: config,
                    mode: SessionMode::Build,
                    frontend: SessionFrontend::Headless,
                    interactive: true,
                    connection: None,
                    resolve_default: true,
                    mcp_servers: vec![],
                    require_trace: false,
                    tool_extensions: mimir_tools::Extensions::default(),
                },
                false,
            )
            .await
            .unwrap();
        (runtime, attachment)
    }
}

#[tokio::test]
async fn studio_local_frontend_create_resolves_only_host_owned_credentials() {
    use mimir_plugin::session_control::{ConfigurationChange, SessionControl};
    let server = Server::new().await;
    let directory = tempfile::tempdir().unwrap();
    let store = crate::config::ConfigStore::from_agent_dir(directory.path().join("agent"));
    let mut runtime = RuntimeHost::new(store, SessionFrontend::Headless);
    runtime.studio_local = Some(server.studio.clone());
    let session = runtime
        .create(
            directory.path().display().to_string(),
            ConfigurationChange {
                preserve_thinking: None,
                provider: Some("studio-local".into()),
                model: Some("first".into()),
                reasoning: None,
                mode: None,
            },
            Some(true),
        )
        .await
        .unwrap();
    let state = session.state().await.unwrap();
    assert_eq!(
        state.configuration.provider.as_deref(),
        Some("studio-local")
    );
    assert_eq!(state.configuration.model.as_deref(), Some("first"));
    assert!(server.evidence.lock().unwrap().acquires.is_empty());
    assert!(server.evidence.lock().unwrap().inference.is_empty());
    drop(session);
    runtime.shutdown().await.unwrap();
}

async fn seed_summary_history(
    controller: &crate::runtime::controller::SessionController,
) -> String {
    use mimir_memory::{SessionAppendItem as Item, SessionAppendParent as Parent};
    let mut entries = Vec::new();
    for index in 0..6 {
        entries.push(Item::Message(mimir_types::Message::user(format!(
            "completed task {index}"
        ))));
        entries.push(Item::Message(mimir_types::Message::assistant(
            "observed implementation evidence ".repeat(2000),
        )));
        entries.push(Item::RunLifecycle(mimir_memory::SessionRunLifecycle {
            run_id: format!("completed-{index}"),
            status: mimir_memory::RunLifecycleStatus::Completed,
            prompt_command_id: format!("prior-{index}"),
            budget_source: mimir_types::ExecutionBudgetSource::InteractiveUnbounded,
            budget_limit_ms: None,
            started_at: "2026-07-11T00:00:00Z".into(),
            deadline_at: None,
            finished_at: Some("2026-07-11T00:00:01Z".into()),
            terminal_cause: Some(mimir_types::ExecutionTerminalCause::Completed),
            consumed_ms: 1000,
            model_calls: 1,
            tool_calls: 0,
            auxiliary_usage: mimir_types::Usage::default(),
        }));
    }
    controller
        .memory
        .append_entries("local-boundary", Parent::Active, &entries)
        .await
        .unwrap()
        .entry_ids[0]
        .clone()
}

#[tokio::test]
async fn studio_local_compress_prompt_admits_and_releases_summary_inference() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let server = Server::new().await;
        server.inference.add_permits(100);
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        seed_summary_history(&attachment.controller).await;
        let mut request = attachment
            .controller
            .submit(
                mimir_agent::RunInput::new("/compress"),
                InputDelivery::Start,
            )
            .await
            .unwrap();
        assert!(request.completion.outcome().await.unwrap().is_ok());
        {
            let evidence = server.evidence.lock().unwrap();
            assert_eq!(
                evidence.acquires.len(),
                1,
                "compression must admit exact local configuration"
            );
            assert!(
                !evidence.inference.is_empty(),
                "compression must actually call the summary model"
            );
            assert_eq!(evidence.acquires[0]["model_id"], "first");
            assert_eq!(
                evidence.releases[0]["operation_id"],
                evidence.acquires[0]["operation_id"]
            );
        }
        assert!(server.studio.protection("local-boundary").is_none());
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_compression_api_admits_and_releases_summary_inference() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let server = Server::new().await;
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        seed_summary_history(controller).await;
        // Local model preparation emits its own State updates, unlike a remote
        // provider. Block it until the admission update has arrived on its own.
        let preparation = controller.host_operation.lock().await;
        let mut updates = controller.subscribe();
        let lease = controller.acquire_prompt().unwrap();
        let request_id = lease.id().to_owned();
        lease.spawn_compression(CancellationToken::new());
        // Existing viewers must learn the persisted request ID even while the
        // summary model is blocked. No inference has permission to finish yet.
        let (id, update) = updates.recv().await.unwrap();
        assert_eq!(id.as_deref(), Some(request_id.as_str()));
        assert!(matches!(update, super::super::SessionUpdate::State));
        let state = controller.view_state().await.unwrap();
        assert_eq!(state.active_request.as_deref(), Some(request_id.as_str()));
        assert!(state.requests.iter().any(|request| {
            request.id == request_id
                && request.status == mimir_plugin::session_control::RequestStatus::Running
        }));
        drop(preparation);
        server.inference.add_permits(100);
        while attachment.controller.is_busy() {
            tokio::task::yield_now().await;
        }
        {
            let evidence = server.evidence.lock().unwrap();
            assert_eq!(
                evidence.acquires.len(),
                1,
                "compression API must admit local configuration"
            );
            assert!(!evidence.inference.is_empty());
            assert_eq!(
                evidence.releases[0]["operation_id"],
                evidence.acquires[0]["operation_id"]
            );
        }
        assert!(server.studio.protection("local-boundary").is_none());
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_compression_release_failure_publishes_failed_terminal() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let server = Server::new().await;
        server.fail_release.store(true, Ordering::SeqCst);
        server.inference.add_permits(100);
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        seed_summary_history(controller).await;
        let mut updates = controller.subscribe();
        let lease = controller.acquire_prompt().unwrap();
        let request_id = lease.id().to_string();
        let mut completion = controller.observe_request_completion(&request_id);
        lease.spawn_compression(CancellationToken::new());
        let terminal = loop {
            let (id, update) = updates.recv().await.unwrap();
            if let super::super::SessionUpdate::CompressionFinished(result) = update {
                assert_eq!(id.as_deref(), Some(request_id.as_str()));
                break result;
            }
        };
        let state = controller.view_state().await.unwrap();
        assert!(state.requests.iter().any(|request| {
            request.id == request_id
                && request.status == mimir_plugin::session_control::RequestStatus::Failed
        }));
        assert_eq!(
            controller
                .projection()
                .await
                .unwrap()
                .prompt_commands
                .iter()
                .rev()
                .find(|receipt| receipt.command_id == request_id)
                .unwrap()
                .status,
            mimir_memory::PromptCommandStatus::Errored,
        );
        assert!(server.studio.protection("local-boundary").is_some());
        assert_eq!(
            state.execution_preparation.unwrap().phase,
            mimir_plugin::session_control::ExecutionPreparationPhase::CleanupPending,
        );
        assert!(!server.evidence.lock().unwrap().inference.is_empty());
        server.fail_release.store(false, Ordering::SeqCst);
        controller
            .configure(crate::runtime::config::SessionConfigChange::default())
            .await
            .unwrap();
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
        assert!(
            terminal.is_err(),
            "failed release must fail the compression terminal"
        );
        let error = terminal.unwrap_err();
        assert!(error.contains("could not release the local model"));
        assert_eq!(
            completion.outcome().await.unwrap().unwrap_err().to_string(),
            error
        );
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_summary_navigation_admits_and_releases_inference() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let server = Server::new().await;
        server.inference.add_permits(100);
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let target = seed_summary_history(&attachment.controller).await;
        let mut updates = attachment.controller.subscribe();
        attachment
            .controller
            .navigate_tree(mimir_agent::TreeNavigationRequest {
                target: mimir_agent::TreeNavigationTarget::Selection(target),
                from: None,
                summary: mimir_agent::TreeSummaryMode::Summarize {
                    custom_instructions: None,
                },
            })
            .unwrap();
        loop {
            if let super::super::SessionUpdate::Event { event, .. } =
                updates.recv().await.unwrap().1
                && let mimir_agent::SessionEvent::Tree(mimir_agent::TreeEvent::NavigationFinished(
                    outcome,
                )) = event.as_ref()
            {
                assert!(
                    matches!(
                        outcome,
                        mimir_agent::TreeNavigationOutcome::Succeeded { .. }
                    ),
                    "{outcome:?}"
                );
                break;
            }
        }
        while attachment.controller.is_busy() {
            tokio::task::yield_now().await;
        }
        {
            let evidence = server.evidence.lock().unwrap();
            assert_eq!(evidence.acquires.len(), 1);
            assert!(!evidence.inference.is_empty());
            assert_eq!(
                evidence.releases[0]["operation_id"],
                evidence.acquires[0]["operation_id"]
            );
        }
        assert!(server.studio.protection("local-boundary").is_none());
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_native_dequeue_and_no_idle_protection() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let mut server = Server::new().await;
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        assert!(server.evidence.lock().unwrap().acquires.is_empty());
        let mut first = controller
            .submit(mimir_agent::RunInput::new("first"), InputDelivery::Start)
            .await
            .unwrap();
        server.event("inference").await;
        assert!(
            server
                .studio
                .protection("local-boundary")
                .unwrap()
                .protected
        );
        assert!(matches!(
            runtime.sessions.drain(true).await,
            Err(mimir_plugin::session_control::SessionError::Busy(_))
        ));
        assert_eq!(
            controller
                .view_state()
                .await
                .unwrap()
                .active_request
                .as_deref(),
            Some(first.id.as_str())
        );
        assert!(server.evidence.lock().unwrap().releases.is_empty());
        let mut second = controller
            .submit(
                mimir_agent::RunInput::new("queued"),
                InputDelivery::FollowUp,
            )
            .await
            .unwrap();
        controller
            .configure(crate::runtime::config::SessionConfigChange {
                model: Some("second".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(
            controller
                .view_state()
                .await
                .unwrap()
                .running_configuration
                .unwrap()
                .model
                .as_deref(),
            Some("first")
        );
        server.inference.add_permits(1);
        assert!(first.completion.outcome().await.unwrap().is_ok());
        server.event("inference").await;
        {
            let ev = server.evidence.lock().unwrap();
            assert_eq!(ev.acquires.len(), 2);
            assert_eq!(ev.acquires[1]["model_id"], "second");
            assert_eq!(ev.acquires[1]["api_model"], "studio/second");
            assert_eq!(ev.inference[0]["model"], "studio/first");
            assert_eq!(ev.inference[1]["model"], "studio/second");
            assert_eq!(
                ev.releases[0]["operation_id"],
                ev.acquires[0]["operation_id"]
            );
        }
        server.inference.add_permits(1);
        assert!(second.completion.outcome().await.unwrap().is_ok());
        assert!(server.studio.protection("local-boundary").is_none());
        assert_eq!(server.evidence.lock().unwrap().releases.len(), 2);
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_preparation_serializes_selection_and_cancel_never_infers() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let mut server = Server::new().await;
        let admission = server.admission.clone();
        let permit = admission.acquire_many(100).await.unwrap();
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = attachment.controller.clone();
        let mut request = controller
            .submit(
                mimir_agent::RunInput::new("cancel preparing"),
                InputDelivery::Start,
            )
            .await
            .unwrap();
        server.event("acquire").await;
        let state = controller.view_state().await.unwrap();
        assert!(state.running_configuration.is_none());
        assert_eq!(
            state.execution_preparation.unwrap().phase,
            mimir_plugin::session_control::ExecutionPreparationPhase::Loading
        );
        assert!(matches!(
            runtime.sessions.drain(true).await,
            Err(mimir_plugin::session_control::SessionError::Busy(_))
        ));
        assert!(!controller.is_retiring());
        let configure_controller = controller.clone();
        let configure = tokio::spawn(async move {
            configure_controller
                .configure(crate::runtime::config::SessionConfigChange {
                    model: Some("second".into()),
                    ..Default::default()
                })
                .await
        });
        tokio::task::yield_now().await;
        assert!(
            !configure.is_finished(),
            "configuration cannot change during admission"
        );
        assert!(controller.cancel_request(&request.id).await.unwrap());
        assert_eq!(
            request
                .completion
                .outcome()
                .await
                .unwrap()
                .unwrap()
                .stop_reason,
            mimir_types::StopReason::Cancelled,
            "Stop never waits for the load"
        );
        configure.await.unwrap().unwrap();
        assert!(server.evidence.lock().unwrap().inference.is_empty());
        assert!(server.studio.protection("local-boundary").is_none());
        assert!(
            controller
                .view_state()
                .await
                .unwrap()
                .execution_preparation
                .is_none()
        );
        let lease = controller.acquire_prompt().unwrap();
        let compression = lease.id().to_owned();
        lease.spawn_compression(CancellationToken::new());
        server.event("acquire").await;
        assert!(controller.cancel_request(&compression).await.unwrap());
        while controller.is_busy() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let state = controller.view_state().await.unwrap();
        assert!(state.requests.iter().any(|request| {
            request.id == compression
                && request.status == mimir_plugin::session_control::RequestStatus::Cancelled
        }));
        assert_eq!(server.evidence.lock().unwrap().releases.len(), 2);
        drop(permit);
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_release_failure_blocks_successor_and_explicit_retry_only_cleans_up() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let mut server = Server::new().await;
        server.fail_release.store(true, Ordering::SeqCst);
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        let mut request = controller
            .submit(mimir_agent::RunInput::new("done"), InputDelivery::Start)
            .await
            .unwrap();
        server.event("inference").await;
        server.inference.add_permits(1);
        assert!(request.completion.outcome().await.unwrap().is_err());
        assert!(server.studio.protection("local-boundary").is_some());
        let state = controller.view_state().await.unwrap();
        assert_eq!(
            state.execution_preparation.unwrap().phase,
            mimir_plugin::session_control::ExecutionPreparationPhase::CleanupPending
        );
        assert!(
            !controller.is_busy(),
            "the root settled but protection cleanup remains owned"
        );
        assert!(matches!(
            runtime.sessions.drain(true).await,
            Err(mimir_plugin::session_control::SessionError::Busy(_))
        ));
        assert!(!controller.is_retiring());
        let mut successor = controller
            .submit(
                mimir_agent::RunInput::new("must not start"),
                InputDelivery::Start,
            )
            .await
            .unwrap();
        assert!(successor.completion.outcome().await.unwrap().is_err());
        assert_eq!(server.evidence.lock().unwrap().acquires.len(), 1);
        server.fail_release.store(false, Ordering::SeqCst);
        controller
            .configure(crate::runtime::config::SessionConfigChange::default())
            .await
            .unwrap();
        assert!(
            controller
                .view_state()
                .await
                .unwrap()
                .execution_preparation
                .is_none()
        );
        assert!(server.studio.protection("local-boundary").is_none());
        assert_eq!(
            server.evidence.lock().unwrap().acquires.len(),
            1,
            "retry never loads or replays"
        );
        assert_eq!(
            runtime.sessions.drain(true).await.unwrap(),
            ["local-boundary"]
        );
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_busy_retry_refresh_and_lost_admission_reply() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let mut server = Server::new().await;
        server.busy.store(true, Ordering::SeqCst);
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        let mut request = controller
            .submit(mimir_agent::RunInput::new("busy"), InputDelivery::Start)
            .await
            .unwrap();
        assert!(request.completion.outcome().await.unwrap().is_err());
        let preparation = controller
            .view_state()
            .await
            .unwrap()
            .execution_preparation
            .unwrap();
        assert_eq!(
            preparation.phase,
            mimir_plugin::session_control::ExecutionPreparationPhase::Busy
        );
        // Studio's own reason reaches the user, not a fixed "busy, retry".
        assert_eq!(
            preparation.message.as_deref(),
            Some("Studio is loading another model. Retry when it finishes.")
        );
        assert!(server.studio.protection("local-boundary").is_none());
        server.changed.store(true, Ordering::SeqCst);
        let choices = controller.refresh_models().await.unwrap();
        let local = choices
            .into_iter()
            .find(|provider| provider.id == "studio-local")
            .unwrap();
        assert_eq!(local.models.len(), 1);
        assert_eq!(local.models[0].api_model, "studio/second");
        assert!(controller.configuration().unavailable.is_some());
        assert_eq!(
            controller.configuration().selected.model.as_deref(),
            Some("first")
        );
        controller
            .configure(crate::runtime::config::SessionConfigChange {
                model: Some("second".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        server.busy.store(false, Ordering::SeqCst);
        server.lost_acquire.store(true, Ordering::SeqCst);
        let mut retried = controller
            .submit(
                mimir_agent::RunInput::new("reconciled"),
                InputDelivery::Start,
            )
            .await
            .unwrap();
        server.event("inference").await;
        server.inference.add_permits(1);
        assert!(retried.completion.outcome().await.unwrap().is_ok());
        assert!(server.studio.protection("local-boundary").is_none());
        assert_eq!(
            server.evidence.lock().unwrap().acquires.len(),
            2,
            "lost reply reconciles without replay"
        );
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

/// Lets a load run for five minutes of paused time, then ends it.
async fn slow_load(server: &Server, controller: &SessionController) {
    // A blocking task that still runs keeps the paused clock from jumping ahead of real replies.
    let (finish, hold) = std::sync::mpsc::channel::<()>();
    let blocking = tokio::task::spawn_blocking(move || hold.recv());
    tokio::time::pause();
    server.lost_inspects.store(2, Ordering::SeqCst);
    for _ in 0..30 {
        tokio::time::advance(Duration::from_secs(10)).await;
        tokio::task::spawn_blocking(|| std::thread::sleep(Duration::from_millis(20)))
            .await
            .unwrap();
    }
    assert_eq!(
        controller
            .view_state()
            .await
            .unwrap()
            .execution_preparation
            .unwrap()
            .phase,
        mimir_plugin::session_control::ExecutionPreparationPhase::Loading
    );
    tokio::time::resume();
    drop(finish);
    let _ = blocking.await.unwrap();
    server.admission.add_permits(100);
}

#[tokio::test]
async fn studio_local_waits_as_long_as_studio_is_loading_the_model() {
    let mut server = Server::new().await;
    let temp = tempfile::tempdir().unwrap();
    let (runtime, attachment) = server.controller(temp.path()).await;
    let controller = &attachment.controller;
    for (busy, text) in [(false, "slow load"), (true, "slow load that fails")] {
        server.busy.store(busy, Ordering::SeqCst);
        server.admission.forget_permits(100);
        let mut request = controller
            .submit(mimir_agent::RunInput::new(text), InputDelivery::Start)
            .await
            .unwrap();
        server.event("acquire").await;
        slow_load(&server, controller).await;
        if !busy {
            server.event("inference").await;
            server.inference.add_permits(1);
        }
        assert_eq!(request.completion.outcome().await.unwrap().is_ok(), !busy);
        assert!(server.studio.protection("local-boundary").is_none());
    }
    let preparation = controller.view_state().await.unwrap();
    assert_eq!(
        preparation
            .execution_preparation
            .unwrap()
            .message
            .as_deref(),
        Some("Studio is loading another model. Retry when it finishes."),
        "a late failure keeps Studio's reason"
    );
    attachment.release().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn studio_local_cleanup_finishes_by_itself() {
    tokio::time::timeout(Duration::from_secs(20), async {
        let server = Server::new().await;
        server.fail_release.store(true, Ordering::SeqCst);
        server.inference.add_permits(2);
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        for (text, released) in [("first", false), ("second", true)] {
            let mut request = controller
                .submit(mimir_agent::RunInput::new(text), InputDelivery::Start)
                .await
                .unwrap();
            assert_eq!(
                request.completion.outcome().await.unwrap().is_ok(),
                released
            );
            drop(request);
            server.fail_release.store(false, Ordering::SeqCst);
            while controller
                .view_state()
                .await
                .unwrap()
                .execution_preparation
                .is_some()
            {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
        assert_eq!(server.evidence.lock().unwrap().inference.len(), 2);
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_message_does_not_wait_for_the_model_list_download() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let mut server = Server::new().await;
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        let (started, downloading) = tokio::sync::oneshot::channel();
        let (finish, finished) = tokio::sync::oneshot::channel::<()>();
        let refresh = controller.refresh_models_from(async move {
            started.send(()).unwrap();
            finished.await.unwrap();
            Ok(None)
        });
        let message = async {
            downloading.await.unwrap();
            let mut request = controller
                .submit(mimir_agent::RunInput::new("hello"), InputDelivery::Start)
                .await
                .unwrap();
            server.event("inference").await;
            server.inference.add_permits(1);
            assert!(request.completion.outcome().await.unwrap().is_ok());
            finish.send(()).unwrap();
        };
        let (refreshed, ()) = tokio::join!(refresh, message);
        assert!(
            refreshed
                .unwrap()
                .iter()
                .any(|provider| provider.id == "studio-local")
        );
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_child_inference_and_cleanup_retains_root_protection() {
    use crate::subagents::runs::CleanupBarrier;
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let mut server = Server::new().await;
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        let mut request = controller
            .submit(mimir_agent::RunInput::new("parent"), InputDelivery::Start)
            .await
            .unwrap();
        server.event("inference").await;
        let runs = controller.subagents();
        let catalog = controller
            .host
            .lock()
            .await
            .as_ref()
            .unwrap()
            .config()
            .model_catalog
            .0
            .clone();
        runs.set_builder(move |request| {
            let catalog = catalog.clone();
            async move {
                mimir_agent::Agent::builder()
                    .model_catalog(catalog)
                    .model("studio-local/first")
                    .session_id(request.run_id)
                    .root_session_id("local-boundary")
                    .build()
                    .map(Arc::new)
                    .map_err(|error| error.to_string())
            }
        });
        let barrier = CleanupBarrier::default();
        let _release_on_failure = barrier.release.clone().drop_guard();
        let child = runs.launch_with_cleanup_barrier(barrier.clone());
        server.event("inference").await;
        assert_eq!(
            server.evidence.lock().unwrap().acquires.len(),
            1,
            "child uses exactly root protection"
        );
        assert!(controller.cancel_request(&request.id).await.unwrap());
        barrier.entered.cancelled().await;
        assert!(server.studio.protection("local-boundary").is_some());
        assert!(server.evidence.lock().unwrap().releases.is_empty());
        assert!(!runs.snapshot(&child).unwrap().status.is_terminal());
        let mut drain = Box::pin(runtime.sessions.drain(false));
        assert!(futures::poll!(drain.as_mut()).is_pending());
        assert!(server.studio.protection("local-boundary").is_some());
        assert!(server.evidence.lock().unwrap().releases.is_empty());
        barrier.release.cancel();
        assert!(request.completion.outcome().await.unwrap().is_ok());
        assert_eq!(drain.await.unwrap(), ["local-boundary"]);
        assert!(server.studio.protection("local-boundary").is_none());
        assert_eq!(server.evidence.lock().unwrap().releases.len(), 1);
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_question_gap_keeps_protection_until_cancellation_cleanup() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let mut server = Server::new().await;
        server.question.store(true, Ordering::SeqCst);
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        let mut request = controller
            .submit(
                mimir_agent::RunInput::new("ask a question"),
                InputDelivery::Start,
            )
            .await
            .unwrap();
        server.event("inference").await;
        server.inference.add_permits(1);
        loop {
            if !controller
                .view_state()
                .await
                .unwrap()
                .user_requests
                .is_empty()
            {
                break;
            }
            tokio::task::yield_now().await;
        }
        assert!(
            server
                .studio
                .protection("local-boundary")
                .unwrap()
                .protected
        );
        assert!(server.evidence.lock().unwrap().releases.is_empty());
        assert!(controller.cancel_request(&request.id).await.unwrap());
        assert!(request.completion.outcome().await.unwrap().is_ok());
        assert!(
            controller
                .view_state()
                .await
                .unwrap()
                .user_requests
                .is_empty()
        );
        assert!(server.studio.protection("local-boundary").is_none());
        assert_eq!(server.evidence.lock().unwrap().releases.len(), 1);
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_preserve_thinking_changes_only_the_next_request_generation() {
    let mut server = Server::new().await;
    let directory = tempfile::tempdir().unwrap();
    let (runtime, attachment) = server.controller(directory.path()).await;
    let controller = &attachment.controller;
    let mut first = controller
        .submit(mimir_agent::RunInput::new("first"), InputDelivery::Start)
        .await
        .unwrap();
    server.event("inference").await;
    let before = controller.view_state().await.unwrap();
    assert_eq!(
        before.running_configuration.unwrap().preserve_thinking,
        Some(true)
    );
    controller
        .configure(crate::runtime::config::SessionConfigChange {
            preserve_thinking: Some(false),
            ..Default::default()
        })
        .await
        .unwrap();
    let state = controller.view_state().await.unwrap();
    assert_eq!(state.configuration.preserve_thinking, Some(false));
    assert_eq!(
        state.running_configuration.unwrap().preserve_thinking,
        Some(true)
    );
    let mut next = controller
        .submit(mimir_agent::RunInput::new("next"), InputDelivery::FollowUp)
        .await
        .unwrap();
    server.inference.add_permits(1);
    assert!(first.completion.outcome().await.unwrap().is_ok());
    server.event("inference").await;
    {
        let evidence = server.evidence.lock().unwrap();
        assert_eq!(evidence.inference[0]["preserve_thinking"], true);
        assert_eq!(evidence.inference[1]["preserve_thinking"], false);
    }
    server.inference.add_permits(1);
    assert!(next.completion.outcome().await.unwrap().is_ok());
    drop(attachment);
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn studio_local_first_inference_uses_protected_resident_capabilities() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let mut server = Server::new().await;
        let admission = server.admission.clone();
        let permit = admission.acquire_many(100).await.unwrap();
        let directory = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(directory.path()).await;
        let controller = &attachment.controller;
        controller
            .configure(crate::runtime::config::SessionConfigChange {
                preserve_thinking: Some(false),
                ..Default::default()
            })
            .await
            .unwrap();
        let mut request = controller
            .submit(
                mimir_agent::RunInput::new("during load"),
                InputDelivery::Start,
            )
            .await
            .unwrap();
        server.event("acquire").await;
        server.evidence.lock().unwrap().resident_model = Some(json!({
            "id":"first", "name":"Same local label", "api_model":"studio/first",
            "supports_vision":true, "context_length":65536,
            "reasoning":{"thinking":true,"toggle":true,"levels":[],"preserve":true}
        }));
        drop(permit);
        tokio::select! {
            () = server.event("inference") => {},
            outcome = request.completion.outcome() => panic!("request ended before inference: {outcome:?}"),
        }
        assert_eq!(controller.context_window(), 65536);
        assert!(
            controller
                .configuration()
                .current_model()
                .unwrap()
                .supports_images
        );
        assert_eq!(
            controller.configuration().selected.preserve_thinking,
            Some(false)
        );
        assert_eq!(
            server.evidence.lock().unwrap().inference[0]["preserve_thinking"],
            false
        );
        assert_eq!(
            server.evidence.lock().unwrap().inference[0]["enable_thinking"],
            true
        );
        let agent = controller
            .host
            .lock()
            .await
            .as_ref()
            .unwrap()
            .session()
            .agent()
            .unwrap();
        server.inference.add_permits(1);
        assert!(request.completion.outcome().await.unwrap().is_ok());

        let mut next = controller
            .submit(
                mimir_agent::RunInput::new("same resident"),
                InputDelivery::Start,
            )
            .await
            .unwrap();
        server.event("inference").await;
        assert!(Arc::ptr_eq(
            &agent,
            &controller
                .host
                .lock()
                .await
                .as_ref()
                .unwrap()
                .session()
                .agent()
                .unwrap()
        ));
        server.inference.add_permits(1);
        assert!(next.completion.outcome().await.unwrap().is_ok());
        assert!(server.studio.protection("local-boundary").is_none());

        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_older_thinking_controls_survive_a_newer_catalog() {
    let server = Server::new().await;
    let mut auth = mimir_provider::registry::AuthStore::default();
    let older = server.studio.catalog().await.unwrap();
    server.evidence.lock().unwrap().resident_model = Some(json!({
        "id":"first", "name":"Same local label", "api_model":"studio/first",
        "supports_vision":false,
        "reasoning":{"thinking":true,"toggle":true,"levels":[],"preserve":true}
    }));
    // Another chat reads the catalog once the model has loaded.
    let newer = server.studio.catalog().await.unwrap();
    assert_ne!(older.models, newer.models);
    server
        .studio
        .authenticate_native(&older, &mut auth)
        .unwrap();
    server
        .studio
        .authenticate_native(&newer, &mut auth)
        .unwrap();

    let mut models = older.models.to_vec();
    models[0].thinking_toggle = true;
    models[0].preserve_thinking_default = None;
    let edited = mimir_provider::registry::ProviderSpec {
        models: models.into(),
        ..older
    };
    assert!(
        server
            .studio
            .authenticate_native(&edited, &mut auth)
            .is_err()
    );
}

#[tokio::test]
async fn studio_local_invalid_resident_catalog_releases_without_inference() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let mut server = Server::new().await;
        let admission = server.admission.clone();
        let permit = admission.acquire_many(100).await.unwrap();
        let directory = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(directory.path()).await;
        let controller = &attachment.controller;
        let mut request = controller
            .submit(
                mimir_agent::RunInput::new("invalid loaded context"),
                InputDelivery::Start,
            )
            .await
            .unwrap();
        server.event("acquire").await;
        server.evidence.lock().unwrap().resident_model = Some(json!({
            "id":"first", "name":"Same local label", "api_model":"studio/first",
            "supports_vision":false, "context_length":0,
            "reasoning":{"thinking":false,"toggle":false,"levels":[]}
        }));
        drop(permit);
        assert!(request.completion.outcome().await.unwrap().is_err());
        assert!(server.evidence.lock().unwrap().inference.is_empty());
        assert_eq!(server.evidence.lock().unwrap().releases.len(), 1);
        assert!(server.studio.protection("local-boundary").is_none());
        assert_eq!(
            controller.configuration().selected.model.as_deref(),
            Some("first")
        );
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_image_submission_uses_protected_vision_after_loading() {
    use mimir_plugin::session_control::{self as api, SessionControl};

    tokio::time::timeout(std::time::Duration::from_secs(30), async {
        for loaded_vision in [true, false] {
            let mut server = Server::new().await;
            let resident = |vision| {
                json!({
                    "id":"first", "name":"Local", "api_model":"studio/first",
                    "supports_vision":vision, "context_length":65536,
                    "reasoning":{"thinking":false,"toggle":false,"levels":[]}
                })
            };
            server.evidence.lock().unwrap().resident_model = Some(resident(!loaded_vision));
            let admission = server.admission.clone();
            let permit = admission.acquire_many(100).await.unwrap();
            let directory = tempfile::tempdir().unwrap();
            let (runtime, attachment) = server.controller(directory.path()).await;
            let controller = &attachment.controller;
            let session = runtime.current("local-boundary").unwrap();
            let mut view = controller.open_view(api::ViewDetail::Full).unwrap();
            view.next().await.unwrap();
            assert_eq!(controller.input_context().unwrap().1, !loaded_vision);
            let mut png = std::io::Cursor::new(Vec::new());
            image::DynamicImage::new_rgb8(1, 1)
                .write_to(&mut png, image::ImageFormat::Png)
                .unwrap();
            let request = session
                .prompt(
                    api::Input {
                        text: "Describe this image".into(),
                        references: Vec::new(),
                        subagent_mentions: Vec::new(),
                        skills: Vec::new(),
                        images: vec![api::Image {
                            media_type: "image/png".into(),
                            data: png.into_inner(),
                        }],
                    },
                    api::Delivery::Start,
                    None,
                )
                .await
                .unwrap();
            let mut completion = controller.observe_request_completion(&request);
            server.event("acquire").await;
            server.evidence.lock().unwrap().resident_model = Some(resident(loaded_vision));
            drop(permit);
            if loaded_vision {
                server.event("inference").await;
                let contains_image = server.evidence.lock().unwrap().inference[0]["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter_map(|message| message["content"].as_array())
                    .flatten()
                    .any(|block| block["type"] == "image_url");
                assert!(contains_image);
                server.inference.add_permits(1);
                completion.outcome().await.unwrap().unwrap();
            } else {
                let error = completion.outcome().await.unwrap().unwrap_err();
                assert!(error.to_string().contains("does not accept image input"));
                assert!(server.evidence.lock().unwrap().inference.is_empty());
                let completed = loop {
                    if let api::ViewItem::Completed(value) = view.next().await.unwrap().item {
                        break value;
                    }
                };
                assert_eq!(completed.request_id, request);
                assert_eq!(completed.stop_reason, "image_unsupported");
            }
            assert_eq!(controller.input_context().unwrap().1, loaded_vision);
            assert!(server.studio.protection("local-boundary").is_none());
            assert_eq!(server.evidence.lock().unwrap().releases.len(), 1);
            drop(view);
            drop(session);
            attachment.release().await.unwrap();
            runtime.shutdown().await.unwrap();
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn plugin_subagent_mentions_follow_session_settings_without_dropping_profiles() {
    use crate::runtime::config::SessionConfigChange;
    use mimir_plugin::session_control::{self as api, SessionControl};

    let server = Server::new().await;
    let directory = tempfile::tempdir().unwrap();
    let (runtime, attachment) = server.controller(directory.path()).await;
    let controller = &attachment.controller;
    let session = runtime.current("local-boundary").unwrap();
    let mention = |name: &str| api::Input {
        text: format!("@{name}"),
        references: vec![],
        skills: vec![],
        images: vec![],
        subagent_mentions: vec![api::SubagentSelection {
            name: name.into(),
            text_range: api::TextRange {
                start: 0,
                end: 1 + name.len() as u64,
            },
        }],
    };
    let mut settings = controller.configuration().settings;
    settings.subagents.enabled = false;
    controller
        .configure(SessionConfigChange {
            settings: Some(settings.clone()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(session.subagents().unwrap().is_empty());
    assert!(
        controller
            .subagents()
            .types()
            .iter()
            .any(|profile| profile.name == "explore")
    );
    assert!(matches!(
        session.prompt(mention("explore"), api::Delivery::Start, None).await,
        Err(api::SessionError::Invalid(message)) if message.contains("unavailable subagent")
    ));

    settings.subagents.enabled = true;
    controller
        .configure(SessionConfigChange {
            settings: Some(settings),
            mode: Some(SessionMode::Plan),
            ..Default::default()
        })
        .await
        .unwrap();
    let profiles = session.subagents().unwrap();
    assert!(
        profiles
            .iter()
            .any(|p| p.name == "explore" && p.plan_eligible)
    );
    assert!(
        profiles
            .iter()
            .any(|p| p.name == "general-purpose" && !p.plan_eligible)
    );
    assert!(matches!(
        session.prompt(mention("general-purpose"), api::Delivery::Start, None).await,
        Err(api::SessionError::Invalid(message)) if message.contains("not Plan-eligible")
    ));
    assert!(server.evidence.lock().unwrap().inference.is_empty());
    attachment.release().await.unwrap();
    runtime.shutdown().await.unwrap();
}
