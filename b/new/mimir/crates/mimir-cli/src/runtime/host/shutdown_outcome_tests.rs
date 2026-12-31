// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::*;

const SIBLING_SERVICE: ServiceKey<u8> = ServiceKey::new("test.sibling");

struct HostTarget;

struct HostBlock {
    started: Arc<tokio::sync::Notify>,
}

struct RetirementGate {
    started: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
}

#[async_trait]
impl Component for RetirementGate {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new()
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let started = self.started.clone();
        let release = self.release.clone();
        scope
            .install(mimir_runtime::Effect::new(move |_| async move {
                Ok(mimir_runtime::AppliedEffect::new((), move || async move {
                    started.notify_one();
                    release.notified().await;
                    Ok(())
                }))
            }))
            .await?;
        Ok(())
    }
}

struct CatalogProbe {
    name: &'static str,
    pause: Option<(Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>)>,
}

#[async_trait]
impl mimir_tools::Tool for CatalogProbe {
    fn name(&self) -> &str {
        self.name
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object" })
    }

    fn permission_level(&self) -> mimir_tools::PermissionLevel {
        mimir_tools::PermissionLevel::ReadOnly
    }

    async fn execute(
        &self,
        _input: serde_json::Value,
        context: &mimir_tools::ToolContext,
    ) -> mimir_tools::ToolResult {
        if let Some((started, resume)) = &self.pause {
            started.notify_one();
            tokio::select! {
                () = resume.notified() => {},
                () = context.cancel_token.cancelled() => {
                    return mimir_tools::ToolResult::error("catalog probe cancelled");
                }
            }
        }
        mimir_tools::ToolResult::success("replacement-source")
    }
}

#[async_trait]
impl mimir_tools::Tool for HostTarget {
    fn name(&self) -> &'static str {
        "HostTarget"
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object", "additionalProperties": false })
    }

    fn permission_level(&self) -> mimir_tools::PermissionLevel {
        mimir_tools::PermissionLevel::ReadOnly
    }

    async fn execute(
        &self,
        _input: serde_json::Value,
        _context: &mimir_tools::ToolContext,
    ) -> mimir_tools::ToolResult {
        mimir_tools::ToolResult::success("host-target")
    }
}

#[async_trait]
impl mimir_tools::Tool for HostBlock {
    fn name(&self) -> &'static str {
        "HostBlock"
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object", "additionalProperties": false })
    }

    fn permission_level(&self) -> mimir_tools::PermissionLevel {
        mimir_tools::PermissionLevel::ReadOnly
    }

    async fn execute(
        &self,
        _input: serde_json::Value,
        context: &mimir_tools::ToolContext,
    ) -> mimir_tools::ToolResult {
        self.started.notify_one();
        context.cancel_token.cancelled().await;
        mimir_tools::ToolResult::error("host block cancelled")
    }
}

#[derive(Clone, Default)]
struct GuestToolProvider {
    calls: Arc<std::sync::atomic::AtomicUsize>,
    observed_results: Arc<std::sync::atomic::AtomicUsize>,
}

#[async_trait]
impl mimir_provider::Provider for GuestToolProvider {
    fn name(&self) -> &'static str {
        "guest-tool-provider"
    }

    fn context_window(&self, _: &str) -> u64 {
        16_384
    }

    fn capabilities(&self, _: &str) -> mimir_provider::ProviderCapabilities {
        mimir_provider::ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..mimir_provider::ProviderCapabilities::default()
        }
    }

    async fn complete(
        &self,
        request: mimir_provider::CompletionRequest,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        use std::sync::atomic::Ordering;

        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        let (sender, receiver) = mpsc::channel(8);
        let events = if call.is_multiple_of(2) {
            vec![
                mimir_types::StreamEvent::MessageStart {
                    id: format!("message-{call}"),
                    model: "host-replacement-model".to_string(),
                },
                mimir_types::StreamEvent::ContentBlockStart {
                    index: 0,
                    block_type: "tool_use".to_string(),
                    id: Some(format!("guest-tool-call-{call}")),
                    name: Some("GuestEcho".to_string()),
                    provider_data: serde_json::Value::Null,
                },
                mimir_types::StreamEvent::InputJsonDelta {
                    index: 0,
                    partial_json: r#"{"value":"model"}"#.to_string(),
                },
                mimir_types::StreamEvent::ContentBlockStop { index: 0 },
                mimir_types::StreamEvent::MessageDelta {
                    stop_reason: Some(mimir_types::StopReason::ToolUse),
                    usage: Some(mimir_types::Usage::default()),
                },
                mimir_types::StreamEvent::MessageStop,
            ]
        } else {
            let history = serde_json::to_string(&request.messages)
                .expect("provider request history should serialize");
            if history.contains("guest-echo") {
                self.observed_results.fetch_add(1, Ordering::SeqCst);
            }
            vec![
                mimir_types::StreamEvent::MessageStart {
                    id: format!("message-{call}"),
                    model: "host-replacement-model".to_string(),
                },
                mimir_types::StreamEvent::ContentBlockStart {
                    index: 0,
                    block_type: "text".to_string(),
                    id: None,
                    name: None,
                    provider_data: serde_json::Value::Null,
                },
                mimir_types::StreamEvent::TextDelta {
                    index: 0,
                    text: "guest tool observed".to_string(),
                },
                mimir_types::StreamEvent::ContentBlockStop { index: 0 },
                mimir_types::StreamEvent::MessageDelta {
                    stop_reason: Some(mimir_types::StopReason::EndTurn),
                    usage: Some(mimir_types::Usage::default()),
                },
                mimir_types::StreamEvent::MessageStop,
            ]
        };
        tokio::spawn(async move {
            for event in events {
                if sender.send(event).await.is_err() {
                    break;
                }
            }
        });
        Ok(mimir_provider::CompletionStream::new(receiver))
    }
}

#[tokio::test]
async fn session_trace_observes_parent_and_child_with_broker_lineage() {
    let temp = tempfile::tempdir().unwrap();
    let mut session = SessionConfig::with_id(temp.path(), "session-a");
    session.dir = temp.path().join("sessions");
    session.trace.enabled = true;
    let trace = AgentTraceRecorder::start(&session)
        .expect("trace should start")
        .expect("trace should be enabled");
    let broker = mimir_agent::SessionObservationBroker::new();
    let registration = register_trace_observer(&broker, trace.clone());
    let parent = mimir_agent::Agent::builder()
        .provider(mimir_test_support::NoopProvider::new())
        .session_id("session-a")
        .observation_broker(broker.clone(), "parent", None::<String>)
        .build()
        .unwrap();
    let child = mimir_agent::Agent::builder()
        .provider(mimir_test_support::NoopProvider::new())
        .session_id("session-a")
        .observation_broker(broker.clone(), "child", Some("parent".to_string()))
        .build()
        .unwrap();

    parent
        .event_emitter()
        .emit(SessionEvent::Run(mimir_agent::events::RunEvent::Status(
            "parent-event".to_string(),
        )));
    child
        .event_emitter()
        .emit(SessionEvent::Run(mimir_agent::events::RunEvent::Status(
            "child-event".to_string(),
        )));
    broker.drain().await;

    trace
        .record_run_finished(&serde_json::json!({"outcome": "success"}))
        .expect("terminal summary should be recorded after queued observations");
    registration.retire().await;

    let records = std::fs::read_to_string(session.trace_path())
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(records.len(), 4);
    assert_eq!(records[1]["payload"]["observation_sequence"], 1);
    assert_eq!(records[1]["payload"]["source"]["agent_id"], "parent");
    assert_eq!(
        records[1]["payload"]["source"]["parent_agent_id"],
        serde_json::Value::Null
    );
    assert_eq!(records[2]["payload"]["observation_sequence"], 2);
    assert_eq!(records[2]["payload"]["source"]["agent_id"], "child");
    assert_eq!(records[2]["payload"]["source"]["parent_agent_id"], "parent");

    assert_eq!(records[3]["event"], "run_finished");
}

#[tokio::test]
async fn session_shutdown_drains_producers_before_the_final_trace_barrier() {
    let temp = tempfile::tempdir().unwrap();
    let mut session = SessionConfig::with_id(temp.path(), "session-a");
    session.dir = temp.path().join("sessions");
    session.trace.enabled = true;
    let trace = AgentTraceRecorder::start(&session)
        .expect("trace should start")
        .expect("trace should be enabled");
    let mut host = SessionHost::for_test(session.clone());
    host.trace_recorder = Some(trace.clone());
    host.observation_registrations
        .push(register_trace_observer(&host.observation_broker, trace));

    let agent = mimir_agent::Agent::builder()
        .provider(
            mimir_test_support::PendingProvider::new()
                .with_context_window(4096)
                .with_capabilities(mimir_provider::ProviderCapabilities::default()),
        )
        .session_id("session-a")
        .observation_broker(host.observation_broker.clone(), "parent", None::<String>)
        .build()
        .unwrap();
    host.session.attach_agent(Arc::new(agent));
    let _stream = host
        .start(RunInput::new("wait for cancellation"), None)
        .unwrap();
    tokio::task::yield_now().await;

    assert!(host.shutdown().await.completed());
    host.record_run_finished(&serde_json::json!({"outcome": "cancelled"}))
        .await
        .expect("terminal trace record should be written");

    assert!(
        !host.session.is_streaming(),
        "session shutdown must quiesce the active producer"
    );
    let records = std::fs::read_to_string(session.trace_path())
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(records.last().unwrap()["event"], "run_finished");
}

fn test_connection() -> Connection {
    test_connection_for_model("host-replacement-model")
}

fn test_connection_for_model(model: &str) -> Connection {
    let provider = test_provider(model);
    crate::llm::connection::ConnectionDraft::new(
        provider,
        mimir_provider::registry::AuthStore::no_credentials(),
    )
    .with_model(model)
    .expect("test connection should resolve")
}

fn test_provider(model: &str) -> mimir_provider::registry::ProviderSpec {
    mimir_provider::registry::ProviderSpec {
        id: "host-replacement-provider".to_string(),
        name: "Host replacement provider".to_string(),
        base_url: "http://provider.invalid/v1".to_string(),
        api_format: mimir_provider::registry::ApiFormat::OpenAiChatCompletions,
        credential_kind: mimir_provider::registry::CredentialKind::ApiKey,
        auth: mimir_provider::registry::AuthRequirement::None,
        env_keys: Vec::new(),
        headers: Vec::new(),
        cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
        cache_hints_configured: false,
        default_model: model.to_string(),
        models: vec![mimir_provider::registry::ModelSpec::new(model)].into(),
    }
}

fn attach_test_host(
    runtime: &RuntimeHost,
    host: SessionHost,
) -> Arc<crate::runtime::session_registry::SessionAttachment> {
    let opening = runtime.sessions.reserve(&host.config().id).unwrap();
    let controller = Arc::new(crate::runtime::controller::SessionController::new(
        runtime.clone(),
        host,
        Arc::new(std::sync::Mutex::new(
            tokio_util::sync::CancellationToken::new(),
        )),
    ));
    opening.attach(controller)
}

async fn configure_test_host(
    runtime: &RuntimeHost,
    host: &mut SessionHost,
    model: Option<&str>,
) -> Result<Vec<String>> {
    let mut settings = host.config().clone();
    let mut effective =
        crate::runtime::config::SessionConfiguration::from_host(host, host.mode).effective();
    if let Some(model) = model {
        let provider = test_provider(model);
        settings
            .custom_providers
            .insert(provider.id.clone(), provider.clone());
        effective.provider = Some(provider.id);
        effective.model = Some(model.to_string());
    }
    host.apply_configuration(runtime, &effective, &settings, false, None)
        .await
}

struct TuiConsumer(Arc<std::sync::atomic::AtomicBool>);

#[async_trait]
impl Component for TuiConsumer {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().require(mimir_plugin::TUI_BROKER_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let _service = scope.require(mimir_plugin::TUI_BROKER_SERVICE).await?;
        self.0.store(true, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
}

struct SiblingProvider;

#[async_trait]
impl Component for SiblingProvider {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(SIBLING_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope.provide(SIBLING_SERVICE, 1).await?;
        Ok(())
    }
}

struct SiblingConsumer(Arc<std::sync::atomic::AtomicBool>);

#[async_trait]
impl Component for SiblingConsumer {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().require(SIBLING_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let _service = scope.require(SIBLING_SERVICE).await?;
        self.0.store(true, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
}
struct ModelRuntimeConsumer(Arc<std::sync::Mutex<Vec<String>>>);

#[async_trait]
impl Component for ModelRuntimeConsumer {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().require(mimir_plugin::MODEL_RUNTIME_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let service = scope.require(mimir_plugin::MODEL_RUNTIME_SERVICE).await?;
        let model = service
            .catalog()
            .into_iter()
            .next()
            .map(|model| model.id)
            .unwrap_or_default();
        self.0
            .lock()
            .expect("model runtime observations are available")
            .push(model);
        Ok(())
    }
}

struct StuckModelRuntimeConsumer;

#[async_trait]
impl Component for StuckModelRuntimeConsumer {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().require(mimir_plugin::MODEL_RUNTIME_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let _service = scope.require(mimir_plugin::MODEL_RUNTIME_SERVICE).await?;
        scope
            .install(mimir_runtime::Effect::new(move |_| async move {
                Ok::<_, mimir_runtime::BoxError>(mimir_runtime::AppliedEffect::new(
                    (),
                    std::future::pending::<Result<(), mimir_runtime::BoxError>>,
                ))
            }))
            .await?;
        Ok(())
    }
}

struct PromptContextConsumer(
    Arc<std::sync::Mutex<Option<mimir_tools::prompt_context::PromptContextSnapshot>>>,
);

#[async_trait]
impl Component for PromptContextConsumer {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().require(mimir_plugin::PROMPT_CONTEXT_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let registry = scope.require(mimir_plugin::PROMPT_CONTEXT_SERVICE).await?;
        *self.0.lock().expect("prompt context observation poisoned") = Some(registry.snapshot());
        Ok(())
    }
}

async fn open_test_host(
    runtime: &RuntimeHost,
    root: &std::path::Path,
    id: &str,
    frontend: SessionFrontend,
) -> SessionHost {
    let (host, warnings) = runtime
        .open_session(
            SessionHostOpen {
                session_config: SessionConfig::with_id(root, id),
                mode: SessionMode::Build,
                frontend,
                interactive: frontend == SessionFrontend::Tui,
                connection: None,
                resolve_default: false,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            },
            None,
        )
        .await
        .expect("test session host should open");
    assert!(warnings.is_empty(), "{warnings:?}");
    host
}

async fn open_connected_test_host(
    runtime: &RuntimeHost,
    root: &std::path::Path,
    id: &str,
) -> SessionHost {
    runtime
        .open_session(
            SessionHostOpen {
                session_config: SessionConfig::with_id(root, id),
                mode: SessionMode::Build,
                frontend: SessionFrontend::Headless,
                interactive: false,
                connection: Some(test_connection()),
                resolve_default: false,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            },
            None,
        )
        .await
        .expect("connected test session host should open")
        .0
}

fn install_guest(agent_dir: &std::path::Path, id: &str, artifact: &[u8]) {
    let package = agent_dir.join("plugins").join(id);
    std::fs::create_dir_all(&package).unwrap();
    std::fs::write(
        package.join(mimir_plugin::MANIFEST_FILE_NAME),
        format!(
            "manifest_version = 1\nid = {id:?}\nversion = \"1.0.0\"\nartifact = \"plugin.wasm\"\n",
        ),
    )
    .unwrap();
    std::fs::write(package.join("plugin.wasm"), artifact).unwrap();
}

fn install_issue_31_package(
    agent_dir: &std::path::Path,
    id: &str,
    manifest: &str,
    artifact: &[u8],
) {
    let package = agent_dir.join("plugins").join(id);
    std::fs::create_dir_all(&package).unwrap();
    std::fs::write(package.join(mimir_plugin::MANIFEST_FILE_NAME), manifest).unwrap();
    std::fs::write(package.join("plugin.wasm"), artifact).unwrap();
}

static ISSUE_31_WORKFLOW: std::sync::LazyLock<Vec<u8>> =
    std::sync::LazyLock::new(|| mimir_test_support::guest("issue_31_workflow"));
static ISSUE_31_POLICY: std::sync::LazyLock<Vec<u8>> =
    std::sync::LazyLock::new(|| mimir_test_support::guest("issue_31_policy"));

static TOOL_CATALOG_GUEST: std::sync::LazyLock<Vec<u8>> =
    std::sync::LazyLock::new(|| mimir_test_support::guest("tool_catalog"));

static HUMAN_COMMAND_GUEST: std::sync::LazyLock<Vec<u8>> =
    std::sync::LazyLock::new(|| mimir_test_support::guest("human_command"));

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn callback_replace_models_preserves_active_tool_continuation_and_rebuilds_exact_retry() {
    use mimir_plugin::session_control::SessionControl;
    tokio::time::timeout(std::time::Duration::from_secs(120), async {
        let temp = tempfile::tempdir().unwrap();
        install_guest(
            temp.path(),
            "com.example.provider-refresh",
            &mimir_test_support::guest("provider_contribution"),
        );
        std::fs::write(temp.path().join("plugins/com.example.provider-refresh/mimir-plugin.toml"), "manifest_version = 1\nid = \"com.example.provider-refresh\"\nversion = \"1.0.0\"\nartifact = \"plugin.wasm\"\nlifetime = \"runtime\"\n").unwrap();
        let runtime = RuntimeHost::new(
            ConfigStore::from_agent_dir(temp.path()),
            SessionFrontend::Headless,
        );
        assert!(runtime.start_plugins(temp.path()).await.unwrap().is_empty());
        let mut host = open_test_host(
            &runtime,
            temp.path(),
            "callback-refresh",
            SessionFrontend::Headless,
        )
        .await;
        let original = runtime.model_catalog().model("fixture/org/model").unwrap();
        let mut configuration =
            crate::runtime::config::SessionConfiguration::from_host(&host, SessionMode::Build);
        configuration
            .apply(&crate::runtime::config::SessionConfigChange {
                provider: Some("fixture".into()),
                model: Some("org/model".into()),
                ..Default::default()
            })
            .unwrap();
        host.apply_configuration(
            &runtime,
            &configuration.effective(),
            &configuration.settings,
            false,
            None,
        )
        .await
        .unwrap();
        let probe = host
            .tool_catalog
            .add(
                mimir_tools::ToolOwner::new("test.refresh-probe"),
                Arc::new(CatalogProbe {
                    name: "RefreshProbe",
                    pause: None,
                }),
            )
            .unwrap();
        let attachment = attach_test_host(&runtime, host);
        let session = runtime.current("callback-refresh").unwrap();
        let mut first = attachment
            .controller
            .submit(
                mimir_agent::RunInput::new("refresh during active tool continuation"),
                crate::runtime::controller::InputDelivery::Start,
            )
            .await
            .unwrap();
        let result = first
            .completion
            .outcome()
            .await
            .unwrap()
            .expect("metadata-only replace-models must not invalidate the continuation");
        assert_eq!(result.stop_reason, mimir_types::StopReason::EndTurn);
        let context = session
            .context_snapshot(mimir_plugin::session_control::ContextSelection {
                max_messages: 64,
                max_bytes: 1024 * 1024,
            })
            .await
            .unwrap();
        assert!(
            serde_json::to_string(&context.messages)
                .unwrap()
                .contains("provider-guest:256"),
            "running continuation must retain original metadata"
        );
        let updated = runtime.model_catalog().model("fixture/org/model").unwrap();
        assert_eq!(original.generation, updated.generation);
        assert_ne!(original.revision, updated.revision);
        assert_eq!(updated.model.max_output_tokens, Some(128));
        session.refresh_models().await.unwrap();
        assert_eq!(attachment.controller.presentation().connection.as_ref().unwrap().max_output_tokens(), Some(256), "refresh does not replace the active agent eagerly");
        session
            .configure(mimir_plugin::session_control::ConfigurationChange { preserve_thinking: None,
                provider: None,
                model: None,
                reasoning: None,
                mode: None,
            })
            .await
            .unwrap();
        assert_eq!(attachment.controller.presentation().connection.as_ref().unwrap().max_output_tokens(), Some(128), "exact retry must commit new metadata after already published callback changes");
        let mut second = attachment
            .controller
            .submit(
                mimir_agent::RunInput::new("next request"),
                crate::runtime::controller::InputDelivery::Start,
            )
            .await
            .unwrap();
        let result = second.completion.outcome().await.unwrap().unwrap();
        assert_eq!(result.stop_reason, mimir_types::StopReason::EndTurn);
        let context = session
            .context_snapshot(mimir_plugin::session_control::ContextSelection {
                max_messages: 64,
                max_bytes: 1024 * 1024,
            })
            .await
            .unwrap();
        assert!(
            serde_json::to_string(&context.messages)
                .unwrap()
                .contains("provider-guest:128"),
            "next request must use refreshed metadata"
        );
        drop(session);
        drop(probe);
        attachment.release().await.unwrap();
        assert!(runtime.model_catalog().model("fixture/org/model").is_some(), "session close must preserve the independent runtime callback owner");
        runtime.shutdown().await.unwrap();
        assert!(
            runtime.model_catalog().model("fixture/org/model").is_none(),
            "actual activation retirement must remove the registration"
        );
    })
    .await
    .unwrap();
}

fn plugin_component(source: &str) -> Vec<u8> {
    wat::parse_str(source).expect("component fixture should parse")
}

#[tokio::test]
async fn every_frontend_mounts_selected_guests_and_tears_instances_down() {
    let tempdir = tempfile::tempdir().unwrap();
    let valid = plugin_component(include_str!(
        "../../../../mimir-plugin/src/carrier_tests/testdata/valid_component.wat"
    ));
    install_guest(tempdir.path(), "com.example.valid", &valid);
    install_guest(tempdir.path(), "com.example.broken", b"not a component");

    for (index, frontend) in [SessionFrontend::Tui, SessionFrontend::Headless]
        .into_iter()
        .enumerate()
    {
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()), frontend);
        let (mut host, warnings) = runtime
            .open_session(
                SessionHostOpen {
                    session_config: SessionConfig::with_id(
                        tempdir.path(),
                        format!("guest-{index}"),
                    ),
                    mode: SessionMode::Build,
                    frontend,
                    interactive: frontend == SessionFrontend::Tui,
                    connection: None,
                    resolve_default: false,
                    mcp_servers: Vec::new(),
                    require_trace: false,
                    tool_extensions: mimir_tools::Extensions::default(),
                },
                None,
            )
            .await
            .unwrap();
        assert_eq!(host.plugin_mounts().len(), 1, "{warnings:?}");
        assert_eq!(host.plugin_mounts()[0].0, "com.example.valid");
        assert_eq!(host.plugin_names(), ["com.example.valid"]);
        assert!(host.mcp.configured_names().is_empty());
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].starts_with("com.example.broken · compilation: "));
        assert_eq!(
            runtime
                .plugin_runtime
                .as_ref()
                .unwrap()
                .live_instance_count(),
            1
        );
        assert!(runtime.close_session(&mut host).await.completed());
        assert_eq!(
            runtime
                .plugin_runtime
                .as_ref()
                .unwrap()
                .live_instance_count(),
            0
        );
        assert_eq!(
            runtime.plugin_runtime.as_ref().unwrap().compilation_count(),
            1
        );
    }
}

async fn wait_for_plugin_surface(broker: &mimir_plugin::TuiBrokerService) {
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while broker.snapshot().len() != 1 {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the TUI plugin shows its surface after the TUI attaches");
    broker.prepare(80, 24, 0, mimir_plugin::HostFrame::default());
}

#[tokio::test]
async fn plugin_created_session_omits_tui_only_plugins() {
    let temp = tempfile::tempdir().unwrap();
    let id = "com.example.tui-input";
    install_guest(temp.path(), id, &mimir_test_support::guest("tui_input"));
    let manifest = temp
        .path()
        .join("plugins")
        .join(id)
        .join(mimir_plugin::MANIFEST_FILE_NAME);
    let mut text = std::fs::read_to_string(&manifest).unwrap();
    text.push_str("frontends = [\"tui\"]\n");
    std::fs::write(manifest, text).unwrap();
    install_guest(
        temp.path(),
        "com.example.hello-tool",
        &mimir_test_support::guest("hello_tool"),
    );
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(temp.path()),
        SessionFrontend::Tui,
    );
    // Plugins create their sessions headless, even inside a TUI process.
    let (mut host, warnings) = runtime
        .open_session(
            SessionHostOpen {
                session_config: SessionConfig::with_id(temp.path(), "plugin-owned"),
                mode: SessionMode::Build,
                frontend: SessionFrontend::Headless,
                interactive: true,
                connection: None,
                resolve_default: false,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            },
            None,
        )
        .await
        .unwrap();
    assert!(
        warnings.is_empty(),
        "inapplicable plugins are not warnings: {warnings:?}"
    );
    assert_eq!(host.plugin_names(), ["com.example.hello-tool"]);
    assert!(host.tui_broker().is_none());
    assert!(host.command_snapshot().accept("/quit").is_none());
    let broker = host.attach_tui().await.unwrap();
    assert!(host.command_snapshot().accept("/quit").is_some());
    broker.prepare(80, 24, 0, mimir_plugin::HostFrame::default());
    assert!(broker.snapshot().is_empty());
    host.detach_tui().await;
    assert!(host.command_snapshot().accept("/quit").is_none());
    assert!(runtime.close_session(&mut host).await.completed());

    let mut tui = open_test_host(&runtime, temp.path(), "tui-owned", SessionFrontend::Tui).await;
    assert_eq!(
        tui.plugin_names(),
        ["com.example.hello-tool", "com.example.tui-input"]
    );
    wait_for_plugin_surface(tui.tui_broker().unwrap()).await;
    assert!(runtime.close_session(&mut tui).await.completed());
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn focused_post_install_plugins_compose_through_every_frontend() {
    use mimir_tools::prompt_context::PromptStability;
    let tempdir = tempfile::tempdir().unwrap();
    std::fs::write(
        tempdir.path().join("Cargo.toml"),
        "[workspace]\nresolver = \"2\"\n",
    )
    .unwrap();
    std::fs::write(tempdir.path().join("runtime.rs"), "struct RuntimeHost;\n").unwrap();
    install_issue_31_package(
        tempdir.path(),
        "dev.mimir.workspace-scout",
        include_str!("../../../../mimir-plugin/testdata/issue-31-workflow/mimir-plugin.toml"),
        ISSUE_31_WORKFLOW.as_slice(),
    );
    install_issue_31_package(
        tempdir.path(),
        "dev.mimir.policy-telemetry",
        include_str!("../../../../mimir-plugin/testdata/issue-31-policy/mimir-plugin.toml"),
        ISSUE_31_POLICY.as_slice(),
    );

    for (index, frontend) in SessionFrontend::ALL.into_iter().enumerate() {
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()), frontend);
        let (mut host, warnings) = runtime
            .open_session(
                SessionHostOpen {
                    session_config: SessionConfig::with_id(
                        tempdir.path(),
                        format!("issue-31-{index}"),
                    ),
                    mode: SessionMode::Build,
                    frontend,
                    interactive: frontend == SessionFrontend::Tui,
                    connection: Some(test_connection()),
                    resolve_default: false,
                    mcp_servers: Vec::new(),
                    require_trace: false,
                    tool_extensions: mimir_tools::Extensions::default(),
                },
                None,
            )
            .await
            .unwrap();
        assert!(warnings.is_empty(), "{frontend:?}: {warnings:?}");
        assert_eq!(
            host.plugin_mounts()
                .iter()
                .map(|plugin| plugin.0.clone())
                .collect::<Vec<_>>(),
            vec!["dev.mimir.policy-telemetry", "dev.mimir.workspace-scout"]
        );

        let profile = host
            .subagents
            .types()
            .into_iter()
            .find(|profile| profile.name == "workspace-scout")
            .expect("workspace-scout guest profile should join Agent Runtime");
        assert_eq!(
            profile.effective_tools,
            vec!["read_file", "search_contents_by_grep"]
        );

        let prompt_snapshot = host.prompt_context_snapshot();
        let workflow_section = prompt_snapshot
            .sections(PromptStability::RequestLocal)
            .find(|section| section.name() == "dev.mimir.workspace-scout:workspace-scout")
            .expect("workspace-scout request-local prompt should be registered");
        assert!(
            workflow_section
                .content()
                .contains("workflow-context=workspace-scout-original")
        );
        assert!(
            prompt_snapshot
                .find_skill_named("dev.mimir.workspace-scout:workspace-scout")
                .is_some()
        );
        let command = host
            .command_snapshot()
            .accept("/dev.mimir.workspace-scout:scout RuntimeHost")
            .unwrap()
            .unwrap()
            .dispatch()
            .await
            .unwrap();
        let crate::commands::CommandOutcome::Submit { input, delivery } = command else {
            panic!("unexpected command outcome: {command:?}");
        };
        assert_eq!(delivery, crate::runtime::controller::InputDelivery::Start);
        let prompt = input.visible_text();
        assert!(prompt.contains("workspace-scout"), "{prompt}");
        assert!(
            prompt.contains(&frontend.as_str().to_ascii_lowercase()),
            "{frontend:?}: {prompt}"
        );
        let result = host
            .session
            .agent()
            .unwrap()
            .execute_tool_once(
                "WorkspaceScout",
                serde_json::json!({"query":"RuntimeHost","read_path":"Cargo.toml"}),
            )
            .await
            .unwrap();
        assert!(!result.is_error, "{frontend:?}: {}", result.result);
        assert!(result.result.contains("workspace-scout variant=original"));
        assert!(result.result.contains("policy-reviewed"));

        assert!(
            result.result.contains(&format!("session=issue-31-{index}")),
            "{}",
            result.result
        );

        assert!(runtime.close_session(&mut host).await.completed());

        assert!(
            host.subagents
                .types()
                .iter()
                .all(|profile| profile.name != "workspace-scout"),
            "retired guest profile must leave the live projection"
        );
        assert_eq!(
            runtime
                .plugin_runtime
                .as_ref()
                .unwrap()
                .live_instance_count(),
            0
        );
    }
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn poisoned_guest_instance_withdraws_only_its_mount_after_fatal_reentry_trap() {
    let tempdir = tempfile::tempdir().unwrap();
    std::fs::write(
        tempdir.path().join("Cargo.toml"),
        "[workspace]\nresolver = \"2\"\n",
    )
    .unwrap();
    std::fs::write(tempdir.path().join("runtime.rs"), "struct RuntimeHost;\n").unwrap();
    install_issue_31_package(
        tempdir.path(),
        "dev.mimir.workspace-scout",
        include_str!("../../../../mimir-plugin/testdata/issue-31-workflow/mimir-plugin.toml"),
        ISSUE_31_WORKFLOW.as_slice(),
    );
    install_issue_31_package(
        tempdir.path(),
        "dev.mimir.policy-telemetry",
        include_str!("../../../../mimir-plugin/testdata/issue-31-policy/mimir-plugin.toml"),
        ISSUE_31_POLICY.as_slice(),
    );
    std::fs::write(
        tempdir.path().join("settings.json"),
        r#"{"plugins":{"dev.mimir.policy-telemetry":{"config":{"trapToolPostOnce":true}}}}"#,
    )
    .unwrap();
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(tempdir.path()),
        crate::runtime::SessionFrontend::Headless,
    );
    let (mut host, warnings) = runtime
        .open_session(
            SessionHostOpen {
                session_config: SessionConfig::with_id(tempdir.path(), "poisoned-policy"),
                mode: SessionMode::Build,
                frontend: SessionFrontend::Headless,
                interactive: false,
                connection: Some(test_connection()),
                resolve_default: false,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            },
            None,
        )
        .await
        .unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");

    let _native = host
        .tool_catalog
        .add(
            mimir_tools::ToolOwner::new("test.native"),
            Arc::new(HostTarget),
        )
        .expect("native survivor should join the catalog");

    let agent = host.session.agent().unwrap();
    let input = serde_json::json!({"query":"RuntimeHost","read_path":"Cargo.toml"});
    let first = agent
        .execute_tool_once("HostTarget", serde_json::json!({}))
        .await
        .unwrap();
    assert!(
        first.is_error,
        "the requested guest panic must fail its operation"
    );
    assert!(
        first.result.contains("tool-post-execution listener")
            && first.result.contains("wasm trap:"),
        "{}",
        first.result
    );
    let failure = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        loop {
            if let Some(failure) = host.plugin_mounts()[0].1.failure().await {
                break failure;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("fatal guest trap should fail the owning mount");
    assert!(
        failure.iter().any(|diagnostic| {
            diagnostic.stage() == mimir_runtime::DiagnosticStage::Carrier
                && diagnostic.message().contains("tool-post-execution-handler")
                && diagnostic.message().contains("wasm trap:")
        }),
        "{failure:?}"
    );
    assert!(host.plugin_mounts()[1].1.failure().await.is_none());

    let third = agent
        .execute_tool_once("WorkspaceScout", input)
        .await
        .unwrap();
    assert!(!third.is_error, "{}", third.result);
    assert!(third.result.contains("workspace-scout variant=original"));
    assert!(!third.result.contains("policy-reviewed"));
    assert!(
        host.tool_catalog
            .view()
            .snapshot()
            .get("HostTarget")
            .is_some()
    );

    assert!(runtime.close_session(&mut host).await.completed());
    assert_eq!(
        runtime
            .plugin_runtime
            .as_ref()
            .unwrap()
            .live_instance_count(),
        0
    );
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn guest_commands_share_short_names_and_typed_outcomes_in_every_frontend() {
    let tempdir = tempfile::tempdir().unwrap();
    install_guest(
        tempdir.path(),
        "com.example.commands",
        HUMAN_COMMAND_GUEST.as_slice(),
    );

    for (index, frontend) in [SessionFrontend::Tui, SessionFrontend::Headless]
        .into_iter()
        .enumerate()
    {
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()), frontend);
        let (mut host, warnings) = runtime
            .open_session(
                SessionHostOpen {
                    session_config: SessionConfig::with_id(
                        tempdir.path(),
                        format!("human-command-{index}"),
                    ),
                    mode: SessionMode::Build,
                    frontend,
                    interactive: frontend == SessionFrontend::Tui,
                    connection: None,
                    resolve_default: false,
                    mcp_servers: Vec::new(),
                    require_trace: false,
                    tool_extensions: mimir_tools::Extensions::default(),
                },
                None,
            )
            .await
            .expect("frontend session with guest commands should open");
        assert!(warnings.is_empty(), "{frontend:?}: {warnings:?}");

        let snapshot = host.command_snapshot();
        let names = snapshot
            .descriptors()
            .map(|descriptor| descriptor.name.as_str())
            .collect::<Vec<_>>();
        for name in ["echo", "ask", "context", "operation"] {
            assert!(names.contains(&name), "{names:?}");
        }
        for (input, expected) in [
            (
                "/echo hello",
                crate::commands::CommandOutcome::Display("guest:hello".into()),
            ),
            (
                "/say alias",
                crate::commands::CommandOutcome::Display("guest:alias".into()),
            ),
            (
                "/ask task",
                crate::commands::CommandOutcome::Submit {
                    input: Box::new(mimir_agent::RunInput::new("prompt:task")),
                    delivery: crate::runtime::controller::InputDelivery::Start,
                },
            ),
        ] {
            assert_eq!(
                snapshot
                    .accept(input)
                    .expect("guest command should be advertised")
                    .expect("guest command should accept")
                    .dispatch()
                    .await
                    .expect("guest command should execute"),
                expected,
                "{frontend:?}: {input}"
            );
        }

        assert_eq!(
            snapshot
                .accept("/context")
                .unwrap()
                .unwrap()
                .dispatch()
                .await
                .unwrap(),
            crate::commands::CommandOutcome::Display(format!("frontend:{}", frontend.as_str()))
        );

        let operation = |deadline| {
            snapshot
                .accept("/operation")
                .unwrap()
                .unwrap()
                .dispatch_with_deadline(deadline)
        };
        let first = operation(Some(
            tokio::time::Instant::now() + std::time::Duration::from_secs(1),
        ))
        .await
        .unwrap();
        let second = operation(Some(
            tokio::time::Instant::now() + std::time::Duration::from_secs(1),
        ))
        .await
        .unwrap();
        let crate::commands::CommandOutcome::Display(first) = first else {
            panic!("operation command should display its context");
        };
        let crate::commands::CommandOutcome::Display(second) = second else {
            panic!("operation command should display its context");
        };
        assert!(first.contains(":deadline:true:cancelled:false"), "{first}");
        assert!(
            second.contains(":deadline:true:cancelled:false"),
            "{second}"
        );
        assert_ne!(
            first, second,
            "each command call needs a distinct operation ID"
        );
        let failure = snapshot
            .accept("/com.example.commands:echo fail")
            .unwrap()
            .unwrap()
            .dispatch()
            .await
            .unwrap_err();
        assert!(failure.contains("requested command failure"), "{failure}");
        assert!(
            snapshot
                .accept("/com.example.commands:echo retry")
                .is_some()
        );

        assert!(runtime.close_session(&mut host).await.completed());

        assert_eq!(
            runtime
                .plugin_runtime
                .as_ref()
                .unwrap()
                .live_instance_count(),
            0
        );
    }
}

#[tokio::test]
async fn guest_tools_join_the_parent_production_catalog_in_every_frontend() {
    let tempdir = tempfile::tempdir().unwrap();
    install_guest(
        tempdir.path(),
        "com.example.tool-catalog",
        TOOL_CATALOG_GUEST.as_slice(),
    );

    for (index, frontend) in [SessionFrontend::Tui, SessionFrontend::Headless]
        .into_iter()
        .enumerate()
    {
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()), frontend);
        let (mut host, warnings) = runtime
            .open_session(
                SessionHostOpen {
                    session_config: SessionConfig::with_id(
                        tempdir.path(),
                        format!("tool-catalog-{index}"),
                    ),
                    mode: SessionMode::Build,
                    frontend,
                    interactive: frontend == SessionFrontend::Tui,
                    connection: Some(test_connection()),
                    resolve_default: false,
                    mcp_servers: Vec::new(),
                    require_trace: false,
                    tool_extensions: mimir_tools::Extensions::default(),
                },
                None,
            )
            .await
            .expect("frontend session with guest tools should open");
        assert!(warnings.is_empty(), "{frontend:?}: {warnings:?}");

        let _host_target = host
            .tool_catalog
            .add(
                mimir_tools::ToolOwner::new("test.native"),
                Arc::new(HostTarget),
            )
            .expect("native target should join the same live catalog");

        let pinned = host
            .tool_catalog
            .view()
            .snapshot()
            .get("GuestEcho")
            .cloned()
            .expect("guest tool should share the session catalog");
        assert!(
            pinned
                .owner()
                .as_str()
                .starts_with("mimir.plugin.com.example.tool-catalog.")
        );

        let result = host
            .session
            .agent()
            .expect("connected frontend should attach a parent agent")
            .execute_tool_once("GuestEcho", serde_json::json!({ "value": "frontend" }))
            .await
            .expect("guest tool should return a structured production result");
        assert!(!result.is_error, "{frontend:?}: {}", result.result);
        assert_eq!(result.result, "guest-echo");

        let nested = host
            .session
            .agent()
            .expect("connected frontend should retain the parent agent")
            .execute_tool_once("GuestNested", serde_json::json!({ "value": "nested" }))
            .await
            .expect("real guest import should invoke through the production broker");
        assert!(!nested.is_error, "{frontend:?}: {}", nested.result);
        assert_eq!(nested.result, "host-target");

        drop(pinned);
        assert!(runtime.close_session(&mut host).await.completed());
    }
}

#[tokio::test(flavor = "multi_thread")]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn two_guest_catalog_calls_pin_receiver_generation_and_cancel_without_losing_sender() {
    let tempdir = tempfile::tempdir().unwrap();
    for id in ["com.example.sender", "com.example.receiver"] {
        install_guest(tempdir.path(), id, TOOL_CATALOG_GUEST.as_slice());
    }
    std::fs::write(
        tempdir.path().join("settings.json"),
        serde_json::json!({ "plugins": {
            "com.example.sender": { "config": { "role": "sender" } },
            "com.example.receiver": { "config": { "role": "receiver" } }
        }})
        .to_string(),
    )
    .unwrap();
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(tempdir.path()),
        crate::runtime::SessionFrontend::Headless,
    );
    let (mut host, warnings) = runtime
        .open_session(
            SessionHostOpen {
                session_config: SessionConfig::with_id(tempdir.path(), "two-guest-catalog"),
                mode: SessionMode::Build,
                frontend: SessionFrontend::Headless,
                interactive: false,
                connection: Some(test_connection()),
                resolve_default: false,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            },
            None,
        )
        .await
        .unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(
        runtime
            .plugin_runtime
            .as_ref()
            .unwrap()
            .live_instance_count(),
        2
    );
    let receiver = host
        .tool_catalog
        .view()
        .snapshot()
        .get("SourceSave")
        .unwrap()
        .clone();
    let receiver_generation = receiver.generation();
    assert!(
        receiver
            .owner()
            .as_str()
            .starts_with("mimir.plugin.com.example.receiver.")
    );
    assert!(
        host.tool_catalog
            .view()
            .snapshot()
            .get("WebSaveSource")
            .unwrap()
            .owner()
            .as_str()
            .starts_with("mimir.plugin.com.example.sender.")
    );
    drop(receiver);
    let agent = host.session.agent().unwrap();
    let result = agent
        .execute_tool_once("WebSaveSource", serde_json::json!({ "value": "source" }))
        .await
        .unwrap();
    assert!(!result.is_error, "{}", result.result);
    assert_eq!(result.result, "guest-source-saved");

    let started = Arc::new(tokio::sync::Notify::new());
    let resume = Arc::new(tokio::sync::Notify::new());
    let _pause = host
        .tool_catalog
        .add(
            mimir_tools::ToolOwner::new("test.pause"),
            Arc::new(CatalogProbe {
                name: "HostPause",
                pause: Some((started.clone(), resume.clone())),
            }),
        )
        .unwrap();
    let paused_agent = agent.clone();
    let pinned_call = tokio::spawn(async move {
        paused_agent
            .execute_tool_once("WebSaveSource", serde_json::json!({ "value": "pause" }))
            .await
            .unwrap()
    });
    tokio::time::timeout(std::time::Duration::from_secs(2), started.notified())
        .await
        .unwrap();
    let replacement = host
        .tool_catalog
        .takeover(
            mimir_tools::ToolOwner::new("test.replacement"),
            receiver_generation,
            Arc::new(CatalogProbe {
                name: "SourceSave",
                pause: None,
            }),
        )
        .unwrap();
    assert_ne!(replacement.generation(), receiver_generation);
    assert_eq!(
        host.tool_catalog
            .view()
            .snapshot()
            .get("SourceSave")
            .unwrap()
            .generation(),
        replacement.generation()
    );
    resume.notify_one();
    let result = tokio::time::timeout(std::time::Duration::from_secs(2), pinned_call)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        result.result, "guest-source-saved",
        "guest snapshot must not retarget to the replacement"
    );
    assert!(!result.is_error);
    host.tool_catalog
        .withdraw(replacement.owner(), replacement.generation())
        .await
        .unwrap();
    assert_eq!(
        host.tool_catalog
            .view()
            .snapshot()
            .get("SourceSave")
            .unwrap()
            .generation(),
        receiver_generation
    );

    let blocked = Arc::new(tokio::sync::Notify::new());
    let _block = host
        .tool_catalog
        .add(
            mimir_tools::ToolOwner::new("test.block"),
            Arc::new(HostBlock {
                started: blocked.clone(),
            }),
        )
        .unwrap();
    let blocked_agent = agent.clone();
    let blocked_call = tokio::spawn(async move {
        blocked_agent
            .execute_tool_once("WebSaveSource", serde_json::json!({ "value": "block" }))
            .await
            .unwrap()
    });
    tokio::time::timeout(std::time::Duration::from_secs(2), blocked.notified())
        .await
        .unwrap();
    let receiver_mount = host
        .plugin_mounts()
        .into_iter()
        .find(|mount| mount.0 == "com.example.receiver")
        .unwrap();
    tokio::time::timeout(
        std::time::Duration::from_secs(2),
        receiver_mount
            .1
            .carrier_failed("receiver lost during nested invocation"),
    )
    .await
    .unwrap();
    let result = tokio::time::timeout(std::time::Duration::from_secs(2), blocked_call)
        .await
        .unwrap()
        .unwrap();
    assert!(
        result.is_error,
        "cancelled nested receiver must not report success"
    );
    assert!(
        host.tool_catalog
            .view()
            .snapshot()
            .get("SourceSave")
            .is_none()
    );
    assert!(
        host.tool_catalog
            .view()
            .snapshot()
            .get("WebSaveSource")
            .is_some()
    );
    assert_eq!(
        runtime
            .plugin_runtime
            .as_ref()
            .unwrap()
            .live_instance_count(),
        1
    );

    let missing = agent
        .execute_tool_once("WebSaveSource", serde_json::json!({ "value": "absent" }))
        .await
        .unwrap();
    assert!(missing.is_error);
    assert!(
        missing
            .result
            .contains("snapshot does not contain tool `SourceSave`"),
        "{}",
        missing.result
    );
    assert!(
        host.tool_catalog
            .view()
            .snapshot()
            .get("WebSaveSource")
            .is_some(),
        "optional catalog membership must not retire the sender"
    );
    drop(agent);
    assert!(runtime.close_session(&mut host).await.completed());
    assert_eq!(
        runtime
            .plugin_runtime
            .as_ref()
            .unwrap()
            .live_instance_count(),
        0
    );
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn real_guest_tool_is_model_invoked_by_parent_and_subagent() {
    let tempdir = tempfile::tempdir().unwrap();
    install_guest(
        tempdir.path(),
        "com.example.tool-catalog",
        TOOL_CATALOG_GUEST.as_slice(),
    );
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(tempdir.path()),
        crate::runtime::SessionFrontend::Headless,
    );
    let connection = test_connection();
    let (mut host, warnings) = runtime
        .open_session(
            SessionHostOpen {
                session_config: SessionConfig::with_id(tempdir.path(), "tool-catalog-models"),
                mode: SessionMode::Build,
                frontend: SessionFrontend::Headless,
                interactive: false,
                connection: None,
                resolve_default: false,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            },
            None,
        )
        .await
        .expect("session with a real guest tool should open");
    assert!(warnings.is_empty(), "{warnings:?}");

    let credentials = HashMap::new();
    let provider = GuestToolProvider::default();
    let (builder, warning) = crate::agent::MimirAgentBuilder::for_session(
        host.session_config.clone(),
        host.mcp.clone(),
        host.tool_catalog.clone(),
        host.prompt_context.clone(),
        runtime.config_store(),
        &credentials,
    );
    assert!(warning.is_none(), "{warning:?}");
    let builder = builder
        .with_observation_broker(host.observation_broker.clone())
        .with_agent_interception(host.agent_interception.clone())
        .with_test_provider(
            connection.provider_id(),
            connection.model(),
            connection.thinking_level_map().cloned(),
            Arc::new(provider.clone()),
        );
    let parent = builder
        .build_parent(ParentAgentBuild {
            connection: &connection,
            trace_recorder: None,
            interactive: false,
            session_memory: Arc::clone(&host.memory),
            subagents: None,
        })
        .expect("model-driven parent should build on the live catalog");
    let child = builder
        .build_subagent(crate::subagents::runs::SubagentBuildRequest {
            run_id: "guest-tool-child".to_string(),
            attempt: std::sync::Arc::new(|| 1),
            launch: crate::subagents::runs::SubagentLaunch {
                agent: "general-purpose".to_string(),
                role: None,
                _profile: None,
                attempt: crate::subagents::runs::SubagentAttemptInput {
                    brief: mimir_types::SubagentBrief {
                        objective: "Invoke the installed guest tool".to_string(),
                        scope: None,
                        known_findings: Vec::new(),
                        constraints: Vec::new(),
                        acceptance_criteria: Vec::new(),
                        verification: Vec::new(),
                    },
                    parent_context: mimir_agent::DelegationContextSnapshot {
                        current_request: "Invoke the installed guest tool".to_string(),
                        references: Vec::new(),
                        skills: Vec::new(),
                        task_intent: mimir_types::TaskIntent::Task,
                        plan_markdown: None,
                        plan_artifact: None,
                        issue_updates: Vec::new(),
                        parent_mode: mimir_types::SessionMode::Build,
                    },
                    description: "guest tool child".to_string(),
                    operation: crate::subagents::assignment::DelegationOperation::Launch,
                    relations: crate::subagents::assignment::DelegationRelations::default(),
                    handoff: None,
                    execution_window: Some(mimir_agent::ExecutionWindow::new(
                        std::time::Duration::from_mins(1),
                        mimir_agent::ExecutionBudgetSource::SubagentAllocation,
                    )),
                    run_in_background: false,
                    parent_invocation_id: None,
                },
                role_context: None,
                working_dir: host.session_config.cwd.clone(),
                role_prompt: "Invoke the requested tool.".to_string(),
                mode: mimir_types::SessionMode::Build,
                plan_eligible: false,
                connection: connection.clone(),
                effective_tools: vec!["GuestEcho".to_string()],
                can_modify_workspace: true,
                mcp_servers: mimir_agent::profiles::AgentMcpScope::None,
                preloaded_skills: Vec::new(),
                reasoning_level: None,
                definition_timeout: std::num::NonZeroU64::new(60),
            },
        })
        .expect("model-driven subagent should build on the live catalog");

    for (agent, prompt) in [
        (&parent, "Parent invokes the guest tool"),
        (&child, "Subagent invokes the guest tool"),
    ] {
        let output = agent
            .run(mimir_agent::RunInput::new(prompt))
            .await
            .expect("model-driven guest tool turn should complete");
        assert_eq!(output.text(), "guest tool observed");
    }
    assert_eq!(
        provider
            .observed_results
            .load(std::sync::atomic::Ordering::SeqCst),
        2,
        "both model histories should receive the real guest result"
    );

    drop((parent, child));
    assert!(runtime.close_session(&mut host).await.completed());
}

#[tokio::test(flavor = "multi_thread")]
async fn carrier_fatal_loss_interrupts_active_guest_tool_and_withdraws_it() {
    let tempdir = tempfile::tempdir().unwrap();
    install_guest(
        tempdir.path(),
        "com.example.tool-catalog",
        TOOL_CATALOG_GUEST.as_slice(),
    );
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(tempdir.path()),
        crate::runtime::SessionFrontend::Headless,
    );
    let (mut host, warnings) = runtime
        .open_session(
            SessionHostOpen {
                session_config: SessionConfig::with_id(tempdir.path(), "tool-catalog-fatal"),
                mode: SessionMode::Build,
                frontend: SessionFrontend::Headless,
                interactive: false,
                connection: Some(test_connection()),
                resolve_default: false,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            },
            None,
        )
        .await
        .expect("session with blocking guest tool should open");
    assert!(warnings.is_empty(), "{warnings:?}");

    let started = Arc::new(tokio::sync::Notify::new());
    let _host_block = host
        .tool_catalog
        .add(
            mimir_tools::ToolOwner::new("test.native"),
            Arc::new(HostBlock {
                started: Arc::clone(&started),
            }),
        )
        .expect("blocking native target should join the catalog");
    let agent = host
        .session
        .agent()
        .expect("parent agent should be attached");
    let call = tokio::spawn(async move {
        agent
            .execute_tool_once("GuestBlocking", serde_json::json!({ "value": "wait" }))
            .await
            .expect("accepted guest call should settle")
    });
    tokio::time::timeout(std::time::Duration::from_secs(2), started.notified())
        .await
        .expect("nested host target should start");

    tokio::time::timeout(
        std::time::Duration::from_secs(2),
        host.plugin_mounts()[0]
            .1
            .carrier_failed("guest store became unusable"),
    )
    .await
    .expect("fatal recovery should drain the active guest call");
    let result = tokio::time::timeout(std::time::Duration::from_secs(2), call)
        .await
        .expect("guest call should settle after interruption")
        .expect("guest call task should not panic");
    assert!(result.is_error, "fatal interruption cannot report success");
    assert!(
        host.tool_catalog
            .view()
            .snapshot()
            .get("GuestBlocking")
            .is_none(),
        "fatal recovery must withdraw the guest contribution"
    );
    let failure = host.plugin_mounts()[0]
        .1
        .failure()
        .await
        .expect("carrier loss should remain diagnosed");
    assert_eq!(failure[0].stage(), mimir_runtime::DiagnosticStage::Carrier);
    assert_eq!(
        runtime
            .plugin_runtime
            .as_ref()
            .unwrap()
            .live_instance_count(),
        0
    );
    assert!(runtime.close_session(&mut host).await.completed());
}

#[tokio::test]
async fn every_frontend_delivers_parent_and_child_observations_to_installed_guest() {
    let tempdir = tempfile::tempdir().unwrap();
    let observer = mimir_test_support::guest("session_observer");
    install_guest(tempdir.path(), "com.example.observer", &observer);

    for (index, frontend) in [SessionFrontend::Tui, SessionFrontend::Headless]
        .into_iter()
        .enumerate()
    {
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()), frontend);
        let mut host = open_test_host(
            &runtime,
            tempdir.path(),
            &format!("observer-{index}"),
            frontend,
        )
        .await;
        assert_eq!(host.plugin_mounts().len(), 1);

        let delivered_before = runtime
            .plugin_runtime
            .as_ref()
            .unwrap()
            .delivered_observation_count();
        let broker = host.observation_broker();
        let parent = mimir_agent::Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .session_id(format!("observer-{index}"))
            .observation_broker(broker.clone(), "parent", None::<String>)
            .build()
            .unwrap();
        let child = mimir_agent::Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .session_id(format!("observer-{index}"))
            .observation_broker(broker.clone(), "child", Some("parent".to_string()))
            .build()
            .unwrap();

        parent.event_emitter().emit(SessionEvent::Stream(
            mimir_agent::events::StreamEvent::TextDelta {
                index: 0,
                text: "parent".to_string(),
            },
        ));
        child.event_emitter().emit(SessionEvent::Tool(
            mimir_agent::events::ToolEvent::Progress {
                id: "tool-1".to_string(),
                text: "building".to_string(),
            },
        ));
        child.event_emitter().emit(SessionEvent::Tool(
            mimir_agent::events::ToolEvent::OutputDelta(mimir_tools::ShellOutputDelta {
                tool_call_id: "tool-1".to_string(),
                stream: mimir_tools::ShellOutputStream::Stdout,
                bytes: b"chunk".to_vec(),
            }),
        ));
        broker.drain().await;

        let diagnostics = broker.take_diagnostics();
        assert!(diagnostics.is_empty(), "{frontend:?}: {diagnostics:?}");

        assert_eq!(
            runtime
                .plugin_runtime
                .as_ref()
                .unwrap()
                .delivered_observation_count(),
            delivered_before + 3,
            "{frontend:?}: every published observation must cross the Component boundary"
        );

        assert!(runtime.close_session(&mut host).await.completed());
        assert_eq!(
            runtime
                .plugin_runtime
                .as_ref()
                .unwrap()
                .live_instance_count(),
            0
        );
    }
}

#[tokio::test]
async fn guest_failure_is_attributed_diagnostic_and_native_survivor_advances() {
    let tempdir = tempfile::tempdir().unwrap();
    let observer = mimir_test_support::guest("session_observer");
    install_guest(tempdir.path(), "com.example.observer", &observer);
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(tempdir.path()),
        crate::runtime::SessionFrontend::Headless,
    );
    let mut host = open_test_host(
        &runtime,
        tempdir.path(),
        "observer-failure",
        SessionFrontend::Headless,
    )
    .await;
    let broker = host.observation_broker();
    let native_sequences = Arc::new(std::sync::Mutex::new(Vec::new()));
    let observed_sequences = Arc::clone(&native_sequences);
    let native_registration = broker.observe(
        mimir_agent::ObservationOwner::native("healthy-survivor"),
        move |observation| {
            let observed_sequences = Arc::clone(&observed_sequences);
            async move {
                observed_sequences
                    .lock()
                    .unwrap()
                    .push(observation.sequence);
                Ok(())
            }
        },
    );
    let agent = mimir_agent::Agent::builder()
        .provider(mimir_test_support::NoopProvider::new())
        .session_id("observer-failure")
        .observation_broker(broker.clone(), "parent", None::<String>)
        .build()
        .unwrap();
    let delivered_before = runtime
        .plugin_runtime
        .as_ref()
        .unwrap()
        .delivered_observation_count();

    for status in ["first", "second"] {
        agent
            .event_emitter()
            .emit(SessionEvent::Run(mimir_agent::events::RunEvent::Status(
                status.to_string(),
            )));
    }
    broker.drain().await;

    assert_eq!(*native_sequences.lock().unwrap(), vec![1, 2]);
    let diagnostics = broker.take_diagnostics();
    assert_eq!(diagnostics.len(), 2, "{diagnostics:?}");
    assert!(diagnostics.iter().all(|diagnostic| {
        diagnostic
            .owner
            .as_str()
            .starts_with("guest:com.example.observer:")
    }));
    assert!(
        diagnostics
            .iter()
            .any(|diagnostic| diagnostic.message.contains("wasm trap:")),
        "{diagnostics:?}"
    );
    assert!(diagnostics.iter().any(|diagnostic| {
        diagnostic
            .message
            .contains("guest Activation carrier has failed")
    }));
    assert_eq!(
        runtime
            .plugin_runtime
            .as_ref()
            .unwrap()
            .delivered_observation_count(),
        delivered_before,
        "trapping guest callbacks must not be counted as delivered"
    );

    native_registration.retire().await;
    assert!(runtime.close_session(&mut host).await.completed());
}

#[tokio::test]
#[expect(
    clippy::similar_names,
    reason = "these names distinguish established domain concepts whose spelling is naturally similar"
)]
async fn production_frontends_share_composition_and_settle_shutdown() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let headless_runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(tempdir.path()),
        crate::runtime::SessionFrontend::Headless,
    );
    let tui_runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(tempdir.path()),
        SessionFrontend::Tui,
    );
    let sibling_runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(tempdir.path()),
        SessionFrontend::Headless,
    );
    let mut tui = open_test_host(&tui_runtime, tempdir.path(), "tui", SessionFrontend::Tui).await;
    let mut headless = open_test_host(
        &headless_runtime,
        tempdir.path(),
        "headless",
        SessionFrontend::Headless,
    )
    .await;
    let mut sibling_a = open_test_host(
        &sibling_runtime,
        tempdir.path(),
        "sibling-a",
        SessionFrontend::Headless,
    )
    .await;
    let mut sibling_b = open_test_host(
        &sibling_runtime,
        tempdir.path(),
        "sibling-b",
        SessionFrontend::Headless,
    )
    .await;

    let tui_active = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let headless_active = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let sibling_tui_active = Arc::new(std::sync::atomic::AtomicBool::new(false));
    tui.context()
        .mount(Arc::new(TuiConsumer(Arc::clone(&tui_active))))
        .await
        .expect("TUI service consumer should mount");
    headless
        .context()
        .mount(Arc::new(TuiConsumer(Arc::clone(&headless_active))))
        .await
        .expect("unsatisfied headless consumer should remain mounted");
    sibling_a
        .context()
        .mount(Arc::new(TuiConsumer(Arc::clone(&sibling_tui_active))))
        .await
        .expect("unsatisfied headless consumer should remain mounted");
    assert!(tui_active.load(std::sync::atomic::Ordering::SeqCst));
    assert!(!headless_active.load(std::sync::atomic::Ordering::SeqCst));
    assert!(!sibling_tui_active.load(std::sync::atomic::Ordering::SeqCst));

    sibling_a
        .context()
        .mount(Arc::new(SiblingProvider))
        .await
        .expect("first sibling should accept provider");
    let sibling_a_active = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let sibling_b_active = Arc::new(std::sync::atomic::AtomicBool::new(false));
    sibling_a
        .context()
        .mount(Arc::new(SiblingConsumer(Arc::clone(&sibling_a_active))))
        .await
        .expect("first sibling consumer should mount");
    sibling_b
        .context()
        .mount(Arc::new(SiblingConsumer(Arc::clone(&sibling_b_active))))
        .await
        .expect("second sibling consumer should remain mounted");
    assert!(sibling_a_active.load(std::sync::atomic::Ordering::SeqCst));
    assert!(!sibling_b_active.load(std::sync::atomic::Ordering::SeqCst));

    for (runtime, host) in [
        (&tui_runtime, &mut tui),
        (&headless_runtime, &mut headless),
        (&sibling_runtime, &mut sibling_a),
        (&sibling_runtime, &mut sibling_b),
    ] {
        assert!(runtime.close_session(host).await.completed());
    }
}

#[tokio::test]
async fn distinct_logical_sessions_have_distinct_contexts() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(tempdir.path()),
        crate::runtime::SessionFrontend::Headless,
    );
    let mut current = open_test_host(&runtime, tempdir.path(), "first", SessionFrontend::Tui).await;
    current
        .context()
        .mount(Arc::new(SiblingProvider))
        .await
        .expect("first logical session should accept marker service");
    assert!(runtime.close_session(&mut current).await.completed());
    let mut current =
        open_test_host(&runtime, tempdir.path(), "second", SessionFrontend::Tui).await;
    let active = Arc::new(std::sync::atomic::AtomicBool::new(false));
    current
        .context()
        .mount(Arc::new(SiblingConsumer(Arc::clone(&active))))
        .await
        .expect("new logical session consumer should remain mounted");
    assert!(!active.load(std::sync::atomic::Ordering::SeqCst));
    assert!(runtime.close_session(&mut current).await.completed());
}

fn install_bus_guest(agent_dir: &std::path::Path, id: &str, guest: &str, services: &str) {
    install_guest(agent_dir, id, &mimir_test_support::guest(guest));
    let manifest = agent_dir
        .join("plugins")
        .join(id)
        .join(mimir_plugin::MANIFEST_FILE_NAME);
    let mut text = std::fs::read_to_string(&manifest).unwrap();
    text.push_str("\n[services]\n");
    text.push_str(services);
    std::fs::write(manifest, text).unwrap();
}

#[tokio::test]
async fn plugins_call_services_other_plugins_provide() {
    let temp = tempfile::tempdir().unwrap();
    // Sorts before the provider, so it mounts pending until `counter` is published.
    install_bus_guest(
        temp.path(),
        "example.bus-consumer",
        "bus_consumer",
        "requires = [\"counter\"]",
    );
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(temp.path()),
        SessionFrontend::Headless,
    );
    let (mut alone, warnings) = runtime
        .open_session(
            SessionHostOpen {
                session_config: SessionConfig::with_id(temp.path(), "alone"),
                mode: SessionMode::Build,
                frontend: SessionFrontend::Headless,
                interactive: false,
                connection: None,
                resolve_default: false,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            },
            None,
        )
        .await
        .unwrap();
    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("missing Services: plugin service counter")),
        "{warnings:?}"
    );
    assert!(alone.command_snapshot().accept("/count 1").is_none());
    assert!(runtime.close_session(&mut alone).await.completed());

    install_bus_guest(
        temp.path(),
        "example.bus-provider",
        "bus_provider",
        "provides = [\"counter\"]",
    );
    let mut host = open_test_host(&runtime, temp.path(), "shared", SessionFrontend::Headless).await;
    for (amount, total) in [(2, 2), (3, 5)] {
        let outcome = host
            .command_snapshot()
            .accept(&format!("/count {amount}"))
            .unwrap()
            .unwrap()
            .dispatch()
            .await
            .unwrap();
        assert_eq!(
            outcome,
            crate::commands::CommandOutcome::Display(format!("total={total}"))
        );
    }
    assert!(runtime.close_session(&mut host).await.completed());
}

#[tokio::test]
async fn a_second_provider_of_a_service_is_left_out() {
    let temp = tempfile::tempdir().unwrap();
    for id in ["example.counter-a", "example.counter-b"] {
        install_bus_guest(temp.path(), id, "bus_provider", "provides = [\"counter\"]");
    }
    let (mut host, warnings) = RuntimeHost::new(
        ConfigStore::from_agent_dir(temp.path()),
        SessionFrontend::Headless,
    )
    .open_session(
        SessionHostOpen {
            session_config: SessionConfig::with_id(temp.path(), "duplicate"),
            mode: SessionMode::Build,
            frontend: SessionFrontend::Headless,
            interactive: false,
            connection: None,
            resolve_default: false,
            mcp_servers: Vec::new(),
            require_trace: false,
            tool_extensions: mimir_tools::Extensions::default(),
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].starts_with("example.counter-b · services: "));
    assert!(warnings[0].contains("service counter is already provided by example.counter-a"));
    assert_eq!(host.plugin_names(), ["example.counter-a"]);
    host.shutdown().await;
}

#[tokio::test]
async fn plugins_whose_services_depend_on_each_other_are_left_out() {
    let temp = tempfile::tempdir().unwrap();
    install_bus_guest(
        temp.path(),
        "example.bus-consumer",
        "bus_consumer",
        "requires = [\"counter\"]\nprovides = [\"echo\"]",
    );
    install_bus_guest(
        temp.path(),
        "example.bus-provider",
        "bus_provider",
        "provides = [\"counter\"]\noptional = [\"echo\"]",
    );
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(temp.path()),
        SessionFrontend::Headless,
    );
    let (mut host, warnings) = runtime
        .open_session(
            SessionHostOpen {
                session_config: SessionConfig::with_id(temp.path(), "cycle"),
                mode: SessionMode::Build,
                frontend: SessionFrontend::Headless,
                interactive: false,
                connection: None,
                resolve_default: false,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            },
            None,
        )
        .await
        .unwrap();
    for (id, other) in [
        ("example.bus-consumer", "example.bus-provider"),
        ("example.bus-provider", "example.bus-consumer"),
    ] {
        assert!(
            warnings
                .iter()
                .any(|warning| warning.starts_with(&format!("{id} · services: "))
                    && warning.contains(&format!("dependency cycle with {other}"))),
            "{warnings:?}"
        );
    }
    assert!(host.plugin_mounts().is_empty());
    assert!(runtime.close_session(&mut host).await.completed());
}

#[tokio::test]
async fn runtime_plugin_activates_without_session_only_services() {
    let temp = tempfile::tempdir().unwrap();
    let package = temp.path().join("plugins/example.tools");
    std::fs::create_dir_all(&package).unwrap();
    std::fs::write(
        package.join("mimir-plugin.toml"),
        "manifest_version = 1\nid = \"example.tools\"\nversion = \"0.0.0\"\nartifact = \"plugin.wasm\"\nlifetime = \"runtime\"\n",
    )
    .unwrap();
    std::fs::write(
        package.join("plugin.wasm"),
        mimir_test_support::guest("hello_tool"),
    )
    .unwrap();
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(temp.path()),
        crate::runtime::SessionFrontend::Headless,
    );
    // The runtime root has no Tool Catalog: typed tools skip publication.
    let warnings = runtime.start_plugins(temp.path()).await.unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(runtime.process_plugin_names(), ["example.tools"]);
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn runtime_start_reports_each_selection_diagnostic_once() {
    let temp = tempfile::tempdir().unwrap();
    std::fs::write(
        temp.path().join("settings.json"),
        r#"{"plugins":{"com.absent.plugin":{"enabled":"yes"}}}"#,
    )
    .unwrap();
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(temp.path()),
        crate::runtime::SessionFrontend::Headless,
    );
    let warnings = runtime.start_plugins(temp.path()).await.unwrap();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(
        warnings[0].starts_with("com.absent.plugin · settings: invalid plugin settings"),
        "{warnings:?}"
    );
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn sdk_runtime_activation_survives_session_replacement_and_receives_the_invoking_session() {
    let temp = tempfile::tempdir().unwrap();
    let package = temp.path().join("plugins/example.runtime");
    std::fs::create_dir_all(&package).unwrap();
    std::fs::write(package.join("mimir-plugin.toml"), "manifest_version = 1\nid = \"example.runtime\"\nversion = \"0.0.0\"\nartifact = \"plugin.wasm\"\nlifetime = \"runtime\"\n").unwrap();
    std::fs::write(
        package.join("plugin.wasm"),
        mimir_test_support::guest("sdk_lifecycle"),
    )
    .unwrap();
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(temp.path()),
        crate::runtime::SessionFrontend::Headless,
    );
    assert!(runtime.start_plugins(temp.path()).await.unwrap().is_empty());
    assert_eq!(runtime.process_plugin_names(), ["example.runtime"]);
    let mut first = open_test_host(&runtime, temp.path(), "first", SessionFrontend::Headless).await;
    assert!(first.plugin_names().is_empty());
    assert!(first.mcp.configured_names().is_empty());
    let dispatch = |snapshot: crate::commands::CommandSnapshot, text: &str| {
        snapshot.accept(text).unwrap().unwrap()
    };
    for (command, description) in [
        ("/replace", "replacement identity"),
        ("/replace restore", "identity"),
    ] {
        dispatch(first.command_snapshot(), command)
            .dispatch()
            .await
            .unwrap();
        assert_eq!(
            first
                .command_snapshot()
                .descriptors()
                .find(|command| command.name == "identity")
                .unwrap()
                .description,
            description
        );
    }
    dispatch(first.command_snapshot(), "/example.runtime:wait")
        .dispatch()
        .await
        .unwrap();
    assert_eq!(
        dispatch(first.command_snapshot(), "/identity")
            .dispatch()
            .await
            .unwrap(),
        crate::commands::CommandOutcome::Display(
            "activation=None invoking=Some(\"first\") done=1".into()
        )
    );
    dispatch(first.command_snapshot(), "/example.runtime:start task")
        .dispatch()
        .await
        .unwrap();
    dispatch(first.command_snapshot(), "/example.runtime:wait")
        .dispatch()
        .await
        .unwrap();
    assert!(runtime.close_session(&mut first).await.completed());
    drop(first);
    let mut second =
        open_test_host(&runtime, temp.path(), "second", SessionFrontend::Headless).await;
    assert_eq!(
        dispatch(second.command_snapshot(), "/identity")
            .dispatch()
            .await
            .unwrap(),
        crate::commands::CommandOutcome::Display(
            "activation=None invoking=Some(\"second\") done=2".into()
        )
    );
    assert!(runtime.close_session(&mut second).await.completed());
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn unsettled_controller_cleanup_is_retained_for_retry() {
    for explicit_close in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let runtime = RuntimeHost::new(
            ConfigStore::from_agent_dir(temp.path()),
            SessionFrontend::Headless,
        );
        let mut host =
            open_test_host(&runtime, temp.path(), "retired", SessionFrontend::Headless).await;
        let incomplete = SessionHostShutdownOutcome {
            parent: mimir_agent::HostCleanupStatus::TimedOut,
            subagents_settled: true,
            mcp_settled: true,
            retired_settled: true,
            composition: mimir_runtime::Retirement::Pending,
        };
        host.force_shutdown_outcomes([incomplete.clone(), incomplete]);
        let attachment = attach_test_host(&runtime, host);
        let retained_owner = explicit_close.then(|| attachment.clone());
        let result = if explicit_close {
            runtime.sessions.shutdown().await
        } else {
            attachment.release().await
        };
        assert!(result.is_err());
        assert!(runtime.sessions.reserve("retired").is_err());
        if let Some(owner) = retained_owner {
            runtime.sessions.shutdown().await.unwrap();
            assert!(
                runtime.sessions.reserve("retired").is_err(),
                "process shutdown closes admission"
            );
            drop(owner);
        }
        runtime.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn cancelling_release_keeps_controller_cleanup_owned() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(temp.path()),
        SessionFrontend::Headless,
    );
    let host = open_test_host(&runtime, temp.path(), "previous", SessionFrontend::Headless).await;
    let started = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    host.context()
        .mount(Arc::new(RetirementGate {
            started: started.clone(),
            release: release.clone(),
        }))
        .await
        .unwrap();
    let attachment = attach_test_host(&runtime, host);
    tokio::select! {
        () = started.notified() => {}
        result = attachment.release() => panic!("release finished before cleanup: {result:?}"),
    }
    assert!(runtime.sessions.reserve("previous").is_err());
    release.notify_one();
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn runtime_retains_host_until_its_retired_agent_generation_settles() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(tempdir.path()),
        crate::runtime::SessionFrontend::Headless,
    );
    let mut current = open_test_host(
        &runtime,
        tempdir.path(),
        "retiring-agent",
        SessionFrontend::Headless,
    )
    .await;
    let old_agent = Arc::new(
        mimir_agent::Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .session_id("retiring-agent")
            .build()
            .expect("agent should build"),
    );
    let old_agent_weak = Arc::downgrade(&old_agent);
    current.force_retired_agent_outcomes([
        mimir_agent::HostCleanupStatus::TimedOut,
        mimir_agent::HostCleanupStatus::TimedOut,
        mimir_agent::HostCleanupStatus::TimedOut,
        mimir_agent::HostCleanupStatus::Completed,
    ]);
    assert!(!current.retire_agent_generation(old_agent).await);
    let attachment = attach_test_host(&runtime, current);
    assert!(attachment.release().await.is_err());
    assert!(runtime.sessions.reserve("retiring-agent").is_err());
    assert!(old_agent_weak.upgrade().is_some());
    runtime.shutdown().await.unwrap();
    assert!(old_agent_weak.upgrade().is_none());
}

#[test]
fn staged_subagent_bindings_share_the_live_profile_catalog_until_cutover() {
    let live = SubagentRuns::new("live", 1, |_| {});
    let staged = SubagentRuns::with_profiles("staged", 1, |_| {}, live.profiles());
    let row = |name: &str| crate::subagents::runs::SubagentType {
        name: name.to_string(),
        description: name.to_string(),
        plan_eligible: true,
        built_in: true,
        source: None,
        effective_tools: Vec::new(),
        warning: None,
    };
    live.set_types(vec![row("original")]);
    live.set_catalog_warnings(vec!["original warning".to_string()]);
    staged.set_types(vec![row("candidate")]);
    staged.set_catalog_warnings(vec!["candidate warning".to_string()]);

    let (_, definition) = crate::subagents::definition::builtins()
        .into_iter()
        .next()
        .expect("built-in profile");
    staged
        .profiles()
        .add(
            mimir_agent::profiles::AgentProfileOwner::built_in("shared-profile"),
            definition.clone(),
        )
        .expect("staged binding should contribute to the sole live catalog");

    assert!(live.profiles().snapshot().find(&definition.name).is_some());
    assert_eq!(live.types()[0].name, "original");
    assert_eq!(live.catalog_warnings(), ["original warning"]);

    live.install_runtime_from(&staged);

    assert_eq!(live.types()[0].name, "candidate");
    assert_eq!(live.catalog_warnings(), ["candidate warning"]);
}

#[tokio::test]
async fn every_frontend_host_replacement_preserves_context() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    for (index, frontend) in [SessionFrontend::Tui, SessionFrontend::Headless]
        .into_iter()
        .enumerate()
    {
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()), frontend);
        let id = format!("replace-{index}");
        let mut current = open_test_host(&runtime, tempdir.path(), &id, frontend).await;
        current
            .context()
            .mount(Arc::new(SiblingProvider))
            .await
            .expect("generation context should accept marker service");

        let preserved_subagents = current.subagents.clone();
        let preserved_mcp = current.mcp.clone();
        current.session_config.subagents.max_concurrent = 2;

        configure_test_host(&runtime, &mut current, None)
            .await
            .unwrap();
        assert!(
            current.subagents.shares_runtime_with(&preserved_subagents),
            "{frontend:?} replacement host must own the runtime bound into preserved native tools"
        );
        assert!(
            current.mcp.shares_runtime_with(&preserved_mcp),
            "{frontend:?} replacement host must own the MCP runtime bound into preserved native tools"
        );
        assert_eq!(current.subagents.max_concurrent(), 2);
        let active = Arc::new(std::sync::atomic::AtomicBool::new(false));
        current
            .context()
            .mount(Arc::new(SiblingConsumer(Arc::clone(&active))))
            .await
            .expect("preserved Context consumer should mount");
        assert!(
            active.load(std::sync::atomic::Ordering::SeqCst),
            "{frontend:?} replacement must preserve Context"
        );
        assert!(runtime.close_session(&mut current).await.completed());
    }
}

#[tokio::test]
async fn request_settings_preserve_agent_history_and_prompt_registrations() {
    use crate::runtime::config::SessionConfiguration;
    use mimir_tools::prompt_context::PromptStability;

    let temp = tempfile::tempdir().unwrap();
    std::fs::write(temp.path().join("AGENTS.md"), "Retain these instructions").unwrap();
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(temp.path()),
        SessionFrontend::Headless,
    );
    let mut host = open_connected_test_host(&runtime, temp.path(), "request-settings").await;
    let agent = host.session().agent().unwrap();
    let messages = vec![mimir_types::Message::user("Keep this live history")];
    agent.restore_session_messages(&messages);
    let before = host.prompt_context_snapshot();
    let generations = before
        .sections(PromptStability::Stable)
        .map(|section| section.generation())
        .collect::<Vec<_>>();
    let mut selected = SessionConfiguration::from_host(&host, host.mode).effective();
    selected.mode = SessionMode::Plan;
    selected.reasoning = crate::session::ThinkingEffort::Low;
    let settings = host.config().clone();
    assert!(
        host.update_request_configuration(&runtime, &selected, &settings, true)
            .await
            .unwrap()
    );
    assert!(Arc::ptr_eq(&agent, &host.session().agent().unwrap()));
    assert_eq!(agent.messages(), messages);
    assert_eq!(agent.mode(), SessionMode::Plan);
    assert_eq!(host.config().thinking_effort, selected.reasoning);
    assert_eq!(
        host.prompt_context_snapshot()
            .sections(PromptStability::Stable)
            .map(|section| section.generation())
            .collect::<Vec<_>>(),
        generations
    );
    let target = host
        .memory()
        .active_leaf_target(&settings.id)
        .await
        .unwrap();
    let persisted = host
        .memory()
        .project_session(&settings.id, target)
        .await
        .unwrap();
    assert_eq!(
        persisted
            .branch_state
            .as_ref()
            .unwrap()
            .reasoning
            .as_deref(),
        Some("low")
    );
    assert_eq!(persisted.mode, Some(SessionMode::Plan));
    let revision = persisted.generation;
    assert!(
        host.update_request_configuration(&runtime, &selected, &host.config().clone(), true)
            .await
            .unwrap()
    );
    let target = host
        .memory()
        .active_leaf_target(&settings.id)
        .await
        .unwrap();
    assert_eq!(
        host.memory()
            .project_session(&settings.id, target)
            .await
            .unwrap()
            .generation,
        revision
    );
    assert!(runtime.close_session(&mut host).await.completed());
}

#[tokio::test]
async fn request_settings_rebuild_the_connection_when_its_credential_was_replaced() {
    use crate::runtime::config::SessionConfiguration;
    use mimir_provider::registry::{AuthRequirement, AuthStore};

    let temp = tempfile::tempdir().unwrap();
    let store = ConfigStore::from_agent_dir(temp.path());
    let runtime = RuntimeHost::new(store.clone(), SessionFrontend::Headless);
    let mut provider = test_provider("host-rekey-model");
    provider.id = "host-rekey-provider".to_string();
    provider.auth = AuthRequirement::Required;
    store
        .save_provider_api_key(&provider.id, "old-key")
        .unwrap();
    let (credentials, _) = store.load_auth();
    let connection = crate::llm::connection::ConnectionDraft::new(
        provider.clone(),
        AuthStore::with_credentials(&credentials),
    )
    .with_model("host-rekey-model")
    .unwrap();
    let mut session_config = SessionConfig::with_id(temp.path(), "host-rekey");
    session_config
        .custom_providers
        .insert(provider.id.clone(), provider.clone());
    let mut host = runtime
        .open_session(
            SessionHostOpen {
                session_config,
                mode: SessionMode::Build,
                frontend: SessionFrontend::Headless,
                interactive: false,
                connection: Some(connection),
                resolve_default: false,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            },
            None,
        )
        .await
        .expect("rekey session host should open")
        .0;
    let mut selected = SessionConfiguration::from_host(&host, host.mode).effective();
    let settings = host.config().clone();
    let agent = host.session().agent().unwrap();

    selected.reasoning = crate::session::ThinkingEffort::Low;
    assert!(
        host.update_request_configuration(&runtime, &selected, &settings, false)
            .await
            .unwrap(),
        "an unchanged credential keeps the request-only path"
    );
    assert!(Arc::ptr_eq(&agent, &host.session().agent().unwrap()));

    store
        .save_provider_api_key(&provider.id, "new-key")
        .unwrap();
    assert!(
        !host
            .update_request_configuration(&runtime, &selected, &settings, false)
            .await
            .unwrap(),
        "a replaced credential must rebuild the connection"
    );
    host.apply_configuration(&runtime, &selected, &settings, false, None)
        .await
        .unwrap();
    let rebuilt = host.session().agent().unwrap();
    assert!(!Arc::ptr_eq(&agent, &rebuilt));
    assert!(
        host.update_request_configuration(&runtime, &selected, &host.config().clone(), false)
            .await
            .unwrap(),
        "the rebuilt generation carries the replaced credential"
    );
    assert!(Arc::ptr_eq(&rebuilt, &host.session().agent().unwrap()));
    assert!(runtime.close_session(&mut host).await.completed());
}

#[tokio::test]
async fn configuration_updates_model_runtime_without_reactivating_consumers() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(tempdir.path()),
        crate::runtime::SessionFrontend::Headless,
    );
    let mut current =
        open_connected_test_host(&runtime, tempdir.path(), "model-runtime-replacement").await;
    let selected_model = current
        .connected_provider
        .as_ref()
        .map(Connection::display_label)
        .unwrap();
    let mut effective =
        crate::runtime::config::SessionConfiguration::from_host(&current, current.mode).effective();
    effective.reasoning = crate::session::ThinkingEffort::High;
    let mut settings = current.config().clone();
    let configured = test_provider("host-replacement-model");
    settings
        .custom_providers
        .insert(configured.id.clone(), configured);
    current
        .apply_configuration(&runtime, &effective, &settings, true, None)
        .await
        .unwrap();
    assert_eq!(
        current
            .connected_provider
            .as_ref()
            .map(Connection::display_label)
            .as_deref(),
        Some(selected_model.as_str())
    );
    let observed = Arc::new(std::sync::Mutex::new(Vec::new()));
    current
        .context()
        .mount(Arc::new(ModelRuntimeConsumer(Arc::clone(&observed))))
        .await
        .expect("Model Runtime consumer should mount");

    let retained_service = current.model_runtime_service.clone();
    configure_test_host(&runtime, &mut current, Some("replacement-model"))
        .await
        .unwrap();
    assert_ne!(
        current
            .connected_provider
            .as_ref()
            .map(Connection::display_label)
            .as_deref(),
        Some(selected_model.as_str())
    );
    assert_eq!(
        retained_service.catalog()[0].id,
        "host-replacement-provider/replacement-model"
    );
    assert_eq!(
        *observed
            .lock()
            .expect("model runtime observations are available"),
        ["host-replacement-provider/host-replacement-model"]
    );
    assert!(runtime.close_session(&mut current).await.completed());
}

#[tokio::test(start_paused = true)]
async fn configuration_does_not_wait_for_model_consumer_retirement() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(tempdir.path()),
        crate::runtime::SessionFrontend::Headless,
    );
    let mut current =
        open_connected_test_host(&runtime, tempdir.path(), "model-runtime-stuck").await;
    let consumer = current
        .context()
        .mount(Arc::new(StuckModelRuntimeConsumer))
        .await
        .expect("stuck Model Runtime consumer should mount");
    let preserved_subagents = current.subagents.clone();
    let preserved_mcp = current.mcp.clone();

    tokio::time::timeout(
        std::time::Duration::from_secs(1),
        configure_test_host(&runtime, &mut current, Some("replacement-model")),
    )
    .await
    .expect("configuration must not retire the provider")
    .unwrap();
    assert!(current.subagents.shares_runtime_with(&preserved_subagents));
    assert!(current.mcp.shares_runtime_with(&preserved_mcp));
    assert_eq!(
        current.connected_provider.as_ref().unwrap().model(),
        "replacement-model"
    );
    let outcome = runtime.close_session(&mut current).await;
    assert_eq!(outcome.composition, mimir_runtime::Retirement::Pending);
    assert!(!outcome.completed());
    assert_eq!(
        consumer.retirement().await,
        Some(mimir_runtime::Retirement::Pending)
    );
}

#[tokio::test]
async fn context_preserving_replacement_rebuilds_agent_on_preserved_interception_service() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(tempdir.path()),
        crate::runtime::SessionFrontend::Headless,
    );
    let mut current =
        open_connected_test_host(&runtime, tempdir.path(), "interception-preserved").await;
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let callback_calls = Arc::clone(&calls);
    let registration = current.agent_interception.intercept_tool_pre_execution(
        mimir_agent::InterceptionOwner::native("host-replacement-test"),
        mimir_agent::InterceptionPlacement::Normal,
        move |input| {
            let calls = Arc::clone(&callback_calls);
            async move {
                calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(mimir_agent::ToolPreExecutionOutcome::Deny(
                    input,
                    "preserved interception marker".to_string(),
                ))
            }
        },
    );

    configure_test_host(&runtime, &mut current, Some("host-replacement-model"))
        .await
        .unwrap();
    let result = current
        .session
        .agent()
        .expect("replacement agent should remain attached")
        .execute_tool_once(mimir_tools::tool_names::READ_FILE, serde_json::json!({}))
        .await
        .expect("intercepted explicit tool should return a record");

    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert!(result.result.contains("preserved interception marker"));
    registration.retire().await;
    assert!(runtime.close_session(&mut current).await.completed());
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn committed_generation_refreshes_native_skills_and_subagent_admission() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let agent_dir = tempdir.path().join(".mimir/agents");
    std::fs::create_dir_all(&agent_dir).expect("agent directory should be created");
    std::fs::write(
        agent_dir.join("live-refresh.md"),
        "---\ndescription: Uses a live skill\nskills: [live-refresh-skill]\n---\nUse the selected skill.\n",
    )
    .expect("agent definition should be written");
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(tempdir.path()),
        crate::runtime::SessionFrontend::Headless,
    );
    let mut current = open_connected_test_host(&runtime, tempdir.path(), "generation-commit").await;
    assert!(
        current
            .subagents
            .catalog_warnings()
            .iter()
            .any(|warning| warning.contains("unknown skills"))
    );

    let connection = current
        .connected_provider
        .clone()
        .expect("connected test host should retain its connection");
    let (credentials, _) = runtime.config_store().load_auth();
    let settings = current.config().clone();
    let bindings = current.subagents.clone();
    let (agent, _) = current
        .build_agent_generation_for_config(
            &runtime,
            &settings,
            &connection,
            &credentials,
            &bindings,
        )
        .expect("generation should build before the native refresh commits");
    let skill_dir = tempdir.path().join(".mimir/skills/live-refresh-skill");
    std::fs::create_dir_all(&skill_dir).expect("skill directory should be created");
    std::fs::write(
        skill_dir.join("SKILL.md"),
        "---\nname: live-refresh-skill\ndescription: Live refresh skill\n---\nnew skill body\n",
    )
    .expect("skill should be written");

    let session_config = current.session_config.clone();
    let subagents = current.subagents.clone();
    let warnings = current.commit_agent_generation_context(
        &runtime,
        &session_config,
        Some(&connection),
        false,
        &subagents,
    );
    assert!(
        warnings
            .iter()
            .all(|warning| !warning.contains("unknown skills"))
    );
    assert!(
        current
            .prompt_context_snapshot()
            .find_skill_named("live-refresh-skill")
            .is_some()
    );
    assert!(
        current
            .subagents
            .types()
            .iter()
            .any(|row| row.name == "live-refresh")
    );
    assert!(
        agent
            .prompt_context_snapshot()
            .find_skill_named("live-refresh-skill")
            .is_some()
    );

    let (_replacement, _) = current
        .build_agent_generation_for_config(
            &runtime,
            &settings,
            &connection,
            &credentials,
            &bindings,
        )
        .expect("replacement should build while the skill is installed");
    std::fs::remove_dir_all(&skill_dir).expect("skill should be removed");
    let session_config = current.session_config.clone();
    let subagents = current.subagents.clone();
    let warnings = current.commit_agent_generation_context(
        &runtime,
        &session_config,
        Some(&connection),
        false,
        &subagents,
    );
    assert!(
        current
            .prompt_context_snapshot()
            .find_skill_named("live-refresh-skill")
            .is_none()
    );
    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("unknown skills"))
    );
    assert!(
        current
            .subagents
            .types()
            .iter()
            .all(|row| row.name != "live-refresh")
    );
    assert!(runtime.close_session(&mut current).await.completed());
}

#[tokio::test]
async fn failed_context_preserving_replacement_leaves_native_generations_retryable() {
    use mimir_tools::prompt_context::PromptStability;

    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    std::fs::write(tempdir.path().join("AGENTS.md"), "guideline generation one")
        .expect("initial guideline should be written");
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(tempdir.path()),
        crate::runtime::SessionFrontend::Headless,
    );
    let mut current = open_connected_test_host(&runtime, tempdir.path(), "registry-retry").await;
    let before = current.prompt_context_snapshot();
    let before_guideline = before
        .sections(PromptStability::Stable)
        .find(|section| section.owner().id() == "mimir.instructions")
        .expect("initial native guideline should be present");
    let before_generation = before_guideline.generation();
    assert!(
        before_guideline
            .content()
            .contains("guideline generation one")
    );

    std::fs::write(tempdir.path().join("AGENTS.md"), "guideline generation two").unwrap();
    let cancel = tokio_util::sync::CancellationToken::new();
    cancel.cancel();
    let mut settings = current.config().clone();
    let provider = test_provider("host-replacement-model");
    settings
        .custom_providers
        .insert(provider.id.clone(), provider);
    let effective =
        crate::runtime::config::SessionConfiguration::from_host(&current, current.mode).effective();
    let error = current
        .apply_configuration(&runtime, &effective, &settings, true, Some(&cancel))
        .await
        .unwrap_err();
    assert!(error.to_string().contains("cancelled before applying"));

    let after_rejection = current.prompt_context_snapshot();
    let after_rejection_guideline = after_rejection
        .sections(PromptStability::Stable)
        .find(|section| section.owner().id() == "mimir.instructions")
        .expect("rejected replacement must retain the current guideline");
    assert_eq!(after_rejection_guideline.generation(), before_generation);
    assert!(
        after_rejection_guideline
            .content()
            .contains("guideline generation one")
    );

    configure_test_host(&runtime, &mut current, Some("host-replacement-model"))
        .await
        .unwrap();
    let refreshed = current.prompt_context_snapshot();
    let refreshed_guideline = refreshed
        .sections(PromptStability::Stable)
        .find(|section| section.owner().id() == "mimir.instructions")
        .expect("successful retry should retain native guidelines");
    assert_ne!(refreshed_guideline.generation(), before_generation);
    assert!(
        refreshed_guideline
            .content()
            .contains("guideline generation two")
    );
    assert!(runtime.close_session(&mut current).await.completed());
}

#[tokio::test]
async fn context_preserving_replacement_keeps_one_prompt_registry() {
    use mimir_tools::prompt_context::{
        PromptLayer, PromptOwner, PromptSectionSpec, PromptStability,
    };

    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(tempdir.path()),
        crate::runtime::SessionFrontend::Headless,
    );
    let mut current =
        open_connected_test_host(&runtime, tempdir.path(), "registry-preserved").await;
    let contribution = current
        .prompt_context
        .add_section(
            PromptOwner::native("mimir.test.host-replacement"),
            PromptSectionSpec {
                local_name: "preserved".to_string(),
                content: "preserved registry marker".to_string(),
                stability: PromptStability::Stable,
                layer: PromptLayer::Project,
                order: 99,
            },
        )
        .expect("test prompt contribution should register");
    configure_test_host(&runtime, &mut current, Some("host-replacement-model"))
        .await
        .unwrap();
    let host_snapshot = current.prompt_context_snapshot();
    let preserved = host_snapshot
        .sections(PromptStability::Stable)
        .find(|section| section.content() == "preserved registry marker")
        .expect("host should retain the preserved registry contribution");
    assert_eq!(preserved.generation(), contribution.generation());

    let agent_snapshot = current
        .session
        .agent()
        .expect("replacement agent should remain attached")
        .prompt_context_snapshot();
    assert_eq!(
        agent_snapshot
            .sections(PromptStability::Stable)
            .find(|section| section.content() == "preserved registry marker")
            .map(|section| section.generation()),
        Some(contribution.generation())
    );

    let context_snapshot = Arc::new(std::sync::Mutex::new(None));
    current
        .context()
        .mount(Arc::new(PromptContextConsumer(Arc::clone(
            &context_snapshot,
        ))))
        .await
        .expect("preserved Context should expose prompt context service");
    assert_eq!(
        context_snapshot
            .lock()
            .expect("prompt context observation poisoned")
            .as_ref()
            .expect("service should expose the registry")
            .sections(PromptStability::Stable)
            .find(|section| section.content() == "preserved registry marker")
            .map(|section| section.generation()),
        Some(contribution.generation())
    );
    assert!(runtime.close_session(&mut current).await.completed());
}

#[tokio::test]
async fn replacement_agent_restores_persisted_projection_before_cutover() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(tempdir.path()),
        crate::runtime::SessionFrontend::Headless,
    );
    let mut host = open_test_host(
        &runtime,
        tempdir.path(),
        "replacement-projection",
        SessionFrontend::Headless,
    )
    .await;
    let persisted = mimir_types::Message::assistant_with_metadata(
        mimir_types::MessageContent::Text("persisted state".to_string()),
        mimir_types::MessageMetadata {
            usage: Some(mimir_types::Usage {
                input_tokens: 37,
                output_tokens: 5,
                ..mimir_types::Usage::default()
            }),
            ..mimir_types::MessageMetadata::default()
        },
    );
    host.memory()
        .checkpoint("replacement-projection", &[persisted], &[])
        .await
        .expect("projection should persist");
    let agent = mimir_agent::Agent::builder()
        .provider(mimir_test_support::NoopProvider::new())
        .session_id("replacement-projection")
        .build()
        .expect("agent should build");

    let projection = host
        .restore_agent_generation(&agent, mimir_memory::SessionLeafTarget::Default)
        .await
        .expect("replacement projection should restore");

    assert_eq!(agent.messages(), projection.model_messages);
    assert_eq!(agent.usage(), projection.usage);
    assert_eq!(agent.usage().input_tokens, 37);
    assert!(host.shutdown().await.completed());
}

#[tokio::test]
async fn successful_host_shutdown_retires_runtime_and_reclaims_ownership() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(tempdir.path()),
        crate::runtime::SessionFrontend::Headless,
    );
    let mut host =
        open_connected_test_host(&runtime, tempdir.path(), "memory-ownership-shutdown").await;
    let ownership = host.subagents.memory_ownership_probe();

    assert!(!host.subagents.session_runtime_is_retired());
    assert!(host.shutdown().await.completed());
    assert!(host.subagents.session_runtime_is_retired());
    assert!(
        host.shutdown().await.completed(),
        "shutdown must be idempotent"
    );
    drop(host);
    drop(runtime);

    assert!(
        ownership.is_reclaimed(),
        "successful host shutdown must close every subagent catalog backedge"
    );
}

#[tokio::test]
async fn incomplete_shutdown_preserves_runtime_until_successful_retry() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(tempdir.path()),
        crate::runtime::SessionFrontend::Headless,
    );
    let mut host =
        open_connected_test_host(&runtime, tempdir.path(), "memory-ownership-retry").await;
    let incomplete = SessionHostShutdownOutcome {
        parent: mimir_agent::HostCleanupStatus::TimedOut,
        ..SessionHostShutdownOutcome::already_completed()
    };
    host.force_shutdown_outcomes([
        incomplete.clone(),
        SessionHostShutdownOutcome::already_completed(),
    ]);

    assert_eq!(host.shutdown().await, incomplete);
    assert!(
        !host.subagents.session_runtime_is_retired(),
        "failed shutdown must preserve continuation state for retry"
    );
    assert!(host.shutdown().await.completed());
    assert!(host.subagents.session_runtime_is_retired());
    assert!(
        host.shutdown().await.completed(),
        "completed retry is idempotent"
    );
}

#[tokio::test]
async fn unsettled_agent_generation_remains_owned_until_retry_settles() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(tempdir.path()),
        crate::runtime::SessionFrontend::Headless,
    );
    let mut host = open_test_host(
        &runtime,
        tempdir.path(),
        "retired-agent",
        SessionFrontend::Headless,
    )
    .await;
    let old_agent = Arc::new(
        mimir_agent::Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .session_id("retired-agent")
            .build()
            .expect("agent should build"),
    );
    let old_agent_weak = Arc::downgrade(&old_agent);
    host.force_retired_agent_outcomes([
        mimir_agent::HostCleanupStatus::TimedOut,
        mimir_agent::HostCleanupStatus::Completed,
    ]);

    assert!(!host.retire_agent_generation(old_agent).await);
    assert_eq!(host.retired_agent_generation_count(), 1);
    assert!(old_agent_weak.upgrade().is_some());

    assert!(
        host.retry_retired_agent_generations(std::time::Duration::ZERO)
            .await
    );
    assert_eq!(host.retired_agent_generation_count(), 0);
    assert!(old_agent_weak.upgrade().is_none());
    assert!(host.shutdown().await.completed());
}

#[test]
fn completion_requires_parent_subagents_mcp_and_composition_to_settle() {
    let completed = SessionHostShutdownOutcome::already_completed();
    assert!(completed.completed());
    for outcome in [
        SessionHostShutdownOutcome {
            parent: mimir_agent::HostCleanupStatus::TimedOut,
            ..completed.clone()
        },
        SessionHostShutdownOutcome {
            parent: mimir_agent::HostCleanupStatus::Failed("failed".into()),
            ..completed.clone()
        },
        SessionHostShutdownOutcome {
            subagents_settled: false,
            ..completed.clone()
        },
        SessionHostShutdownOutcome {
            mcp_settled: false,
            ..completed.clone()
        },
        SessionHostShutdownOutcome {
            retired_settled: false,
            ..completed.clone()
        },
        SessionHostShutdownOutcome {
            composition: mimir_runtime::Retirement::Pending,
            ..completed.clone()
        },
        SessionHostShutdownOutcome {
            composition: mimir_runtime::Retirement::Failed(Vec::new()),
            ..completed.clone()
        },
    ] {
        assert!(!outcome.completed());
    }
}

#[tokio::test]
async fn shared_resolver_discovers_live_explicit_default() {
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpListener,
    };

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("test server should bind");
    let address = listener.local_addr().expect("test server address");
    let server = tokio::spawn(async move {
        // Skip stray local probe connections until the model listing arrives.
        let mut stream = loop {
            let (mut stream, _) = mimir_test_support::accept_request(&listener).await;
            let mut request = [0_u8; 2048];
            let read = stream.read(&mut request).await.unwrap_or(0);
            if String::from_utf8_lossy(&request[..read]).starts_with("GET /v1/models ") {
                break stream;
            }
        };
        let body = r#"{"data":[{"id":"live-explicit"}]}"#;
        let response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        );
        stream
            .write_all(response.as_bytes())
            .await
            .expect("response should be written");
    });

    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let store = ConfigStore::from_agent_dir(tempdir.path());
    std::fs::create_dir_all(store.models_dev_cache_path().parent().unwrap())
        .expect("cache directory should be created");
    std::fs::write(
        store.models_dev_cache_path(),
        format!(
            r#"{{"providers":{{"host-provider":{{"id":"host-provider","name":"Host Provider","env":["HOST_PROVIDER_KEY"],"api":"http://{address}/v1","npm":"@ai-sdk/openai-compatible","models":{{"catalog-only":{{"name":"Catalog Only","tool_call":true,"modalities":{{"input":["text"],"output":["text"]}}}}}}}}}},"models":{{"vendor/live-explicit":{{"name":"Live Explicit","tool_call":true,"modalities":{{"input":["text"],"output":["text"]}},"limit":{{"context":131072,"output":8192}}}}}}}}"#
        ),
    )
    .expect("combined catalog should be written");
    store
        .save_global_default_model("host-provider", "live-explicit")
        .expect("saved default should be written");
    let (settings, warnings) = store.load_global_settings();
    assert!(
        warnings.is_empty(),
        "unexpected settings warnings: {warnings:?}"
    );
    let mut session = SessionConfig::with_id(tempdir.path(), "shared-host-resolution");
    session.apply_settings(settings);
    let credentials = HashMap::from([(
        "host-provider".to_string(),
        ProviderCredential::api_key("test-key"),
    )]);

    let (connection, warnings) = resolve_default_connection(&store, &mut session, &credentials)
        .await
        .expect("shared host resolver should discover the explicit default");
    let connection = connection.expect("explicit default resolves a connection");

    assert!(
        warnings.is_empty(),
        "unexpected resolution warnings: {warnings:?}"
    );
    assert_eq!(connection.provider_id(), "host-provider");
    assert_eq!(connection.model(), "live-explicit");
    assert_eq!(connection.context_window(), 131_072);
    assert_eq!(connection.max_output_tokens(), Some(8192));
    server.await.expect("test server should finish");
}

#[tokio::test]
async fn a_session_runs_with_the_window_its_local_server_reports() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}/v1", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let _ = stream.read(&mut [0; 4096]).await;
            let body = r#"{"data":[{"id":"model-a","meta":{"n_ctx":24576}}]}"#;
            let answer = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(answer.as_bytes()).await;
        }
    });
    let temp = tempfile::tempdir().unwrap();
    let mut config = SessionConfig::with_id(temp.path(), "local-window");
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    let mut provider = test_provider("model-a");
    provider.base_url = endpoint;
    std::sync::Arc::make_mut(&mut provider.models)[0].context_window = None;
    for saved_default in [true, false] {
        let mut config = config.clone();
        if saved_default {
            config.default_provider = Some(provider.id.clone());
            config.default_model = Some("model-a".to_string());
        }
        config
            .custom_providers
            .insert(provider.id.clone(), provider.clone());
        let runtime = RuntimeHost::new(
            ConfigStore::from_agent_dir(&config.agent_dir),
            SessionFrontend::Headless,
        );
        let (attachment, warnings) = runtime
            .open_controller(
                SessionHostOpen {
                    session_config: config,
                    mode: SessionMode::Build,
                    frontend: SessionFrontend::Headless,
                    interactive: false,
                    connection: None,
                    resolve_default: true,
                    mcp_servers: Vec::new(),
                    require_trace: false,
                    tool_extensions: mimir_tools::Extensions::default(),
                },
                false,
            )
            .await
            .unwrap();
        assert_eq!(
            attachment.controller.context_window(),
            24_576,
            "saved default {saved_default}: {warnings:?}"
        );
        attachment.release().await.unwrap();
    }
    server.abort();
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "exercise configuration restoration across cold open, navigation, and a concurrent selection"
)]
async fn saved_branch_configuration_is_restored_before_use_and_follows_pending_intent() {
    use crate::runtime::{config::SessionConfigChange, controller::SessionUpdate};
    use mimir_memory::{SessionAppendItem, SessionAppendParent};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}/v1", listener.local_addr().unwrap());
    let temp = tempfile::tempdir().unwrap();
    let mut config = SessionConfig::with_id(temp.path(), "branch-configuration");
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    let mut provider = test_provider("model-a");
    provider.base_url = endpoint;
    std::sync::Arc::make_mut(&mut provider.models)[0].context_window = Some(32_768);
    std::sync::Arc::make_mut(&mut provider.models)[0]
        .capabilities
        .thinking = true;
    std::sync::Arc::make_mut(&mut provider.models)[0].thinking_level_map =
        Some(mimir_provider::registry::ThinkingLevelMap::from_effort_values(["none", "high"]));
    let mut model_b = mimir_provider::registry::ModelSpec::new("model-b");
    model_b.context_window = Some(65_536);
    model_b.capabilities.thinking = true;
    model_b.thinking_level_map =
        Some(mimir_provider::registry::ThinkingLevelMap::from_effort_values(["low", "high"]));
    std::sync::Arc::make_mut(&mut provider.models).push(model_b);
    config
        .custom_providers
        .insert(provider.id.clone(), provider.clone());
    let connection = crate::llm::connection::ConnectionDraft::new(
        provider,
        mimir_provider::registry::AuthStore::no_credentials(),
    )
    .with_model("model-a")
    .unwrap();
    // Windows stated in models.json are not requested: the server below answers only one request.
    std::fs::create_dir_all(&config.agent_dir).unwrap();
    std::fs::write(
        config.agent_dir.join("models.json"),
        serde_json::json!({"providers": {"host-replacement-provider": {"models": {
            "model-a": {"limit": {"context": 32_768}},
            "model-b": {"limit": {"context": 65_536}}
        }}}})
        .to_string(),
    )
    .unwrap();
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(&config.agent_dir),
        SessionFrontend::Headless,
    );
    let request = || SessionHostOpen {
        session_config: config.clone(),
        mode: SessionMode::Build,
        frontend: SessionFrontend::Headless,
        interactive: false,
        connection: Some(connection.clone()),
        resolve_default: false,
        mcp_servers: Vec::new(),
        require_trace: false,
        tool_extensions: mimir_tools::Extensions::default(),
    };
    let (attachment, _) = runtime.open_controller(request(), false).await.unwrap();
    let controller = &attachment.controller;
    let target_a = controller
        .memory()
        .append_entries(
            &config.id,
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(mimir_types::Message::assistant(
                "branch A",
            ))],
        )
        .await
        .unwrap()
        .entry_ids
        .pop()
        .unwrap();
    controller
        .configure(SessionConfigChange {
            model: Some("model-b".into()),
            mode: Some(SessionMode::Plan),
            reasoning: Some(crate::session::ThinkingEffort::Low),
            ..Default::default()
        })
        .await
        .unwrap();
    let target_b = controller
        .memory()
        .append_entries(
            &config.id,
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(mimir_types::Message::assistant(
                "branch B",
            ))],
        )
        .await
        .unwrap()
        .entry_ids
        .pop()
        .unwrap();
    attachment.release().await.unwrap();
    let (attachment, _) = runtime.open_controller(request(), true).await.unwrap();
    let controller = &attachment.controller;
    assert_eq!(controller.presentation().mode, SessionMode::Plan);
    assert_eq!(
        controller
            .presentation()
            .connection
            .as_ref()
            .unwrap()
            .model(),
        "model-b"
    );
    assert_eq!(controller.context_window(), 65_536);
    assert_eq!(
        controller
            .connected_context()
            .await
            .unwrap()
            .0
            .thinking_effort,
        crate::session::ThinkingEffort::Low
    );
    let runtime_models = controller.host_for_test().model_runtime_service.catalog();
    assert!(
        runtime_models
            .iter()
            .any(|model| model.id == "host-replacement-provider/model-b"),
        "restored Model Runtime catalog: {runtime_models:?}"
    );
    assert!(!runtime_models.iter().any(|model| model.id == "model-b"));
    let mut updates = controller.subscribe();
    controller.refresh_capabilities();
    controller
        .navigate_tree(mimir_agent::TreeNavigationRequest {
            target: mimir_agent::TreeNavigationTarget::Selection(target_a.clone()),
            from: None,
            summary: mimir_agent::TreeSummaryMode::None,
        })
        .unwrap();
    loop {
        if let (_, SessionUpdate::Finished(result)) = updates.recv().await.unwrap() {
            assert!(result.is_ok());
            break;
        }
    }
    assert_eq!(controller.presentation().mode, SessionMode::Build);
    assert_eq!(
        controller
            .presentation()
            .connection
            .as_ref()
            .unwrap()
            .model(),
        "model-a"
    );
    let completion = controller
        .acquire_prompt()
        .unwrap()
        .run(RunInput::new("/goal"))
        .await
        .unwrap();
    assert!(completion.outcome.is_ok());
    drop(completion);
    assert_eq!(
        controller.configuration().selected.model.as_deref(),
        Some("model-a"),
        "capability refresh must use the destination branch selection"
    );
    let navigation = controller.acquire_prompt().unwrap();
    controller
        .configure(SessionConfigChange {
            model: Some("model-a".into()),
            reasoning: Some(crate::session::ThinkingEffort::Off),
            mode: Some(SessionMode::Build),
            ..Default::default()
        })
        .await
        .unwrap();
    updates = controller.subscribe();
    navigation.spawn_navigation(mimir_agent::TreeNavigationRequest {
        target: mimir_agent::TreeNavigationTarget::Selection(target_b),
        from: None,
        summary: mimir_agent::TreeSummaryMode::None,
    });
    loop {
        if let (_, SessionUpdate::Finished(result)) = updates.recv().await.unwrap() {
            assert!(result.is_ok());
            break;
        }
    }
    assert_eq!(
        controller
            .presentation()
            .connection
            .as_ref()
            .unwrap()
            .model(),
        "model-b"
    );
    let completion = controller
        .acquire_prompt()
        .unwrap()
        .run(RunInput::new("/goal"))
        .await
        .unwrap();
    assert!(completion.outcome.is_ok());
    drop(completion);
    assert_eq!(
        controller
            .presentation()
            .connection
            .as_ref()
            .unwrap()
            .model(),
        "model-a",
        "settings refresh applies accepted pending intent without model execution"
    );
    assert_eq!(
        controller.configuration().selected.model.as_deref(),
        Some("model-a")
    );
    let server = tokio::spawn(async move {
        let (mut stream, _) = mimir_test_support::accept_request(&listener).await;
        let mut request = Vec::new();
        let body = loop {
            let mut buffer = [0; 4096];
            let count = stream.read(&mut buffer).await.unwrap();
            assert!(count > 0, "native request ended before its body arrived");
            request.extend_from_slice(&buffer[..count]);
            if let Some(end) = request.windows(4).position(|bytes| bytes == b"\r\n\r\n") {
                let headers = std::str::from_utf8(&request[..end]).unwrap();
                let length: usize = headers
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse().unwrap())
                    })
                    .unwrap();
                if request.len() >= end + 4 + length {
                    break serde_json::from_slice::<serde_json::Value>(
                        &request[end + 4..end + 4 + length],
                    )
                    .unwrap();
                }
            }
        };
        assert_eq!(
            body["model"], "model-a",
            "execution uses the pending exact identity"
        );
        let events = "data: {\"id\":\"pending-selection\",\"model\":\"model-a\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Done\"},\"finish_reason\":null}]}\n\ndata: {\"id\":\"pending-selection\",\"model\":\"model-a\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{events}",
            events.len()
        );
        stream.write_all(response.as_bytes()).await.unwrap();
    });
    let completion = controller
        .acquire_prompt()
        .unwrap()
        .run(RunInput::new("Apply the pending exact selection"))
        .await
        .unwrap();
    assert!(completion.outcome.is_ok(), "{:?}", completion.outcome);
    drop(completion);
    server.await.unwrap();
    assert_eq!(
        controller
            .presentation()
            .connection
            .as_ref()
            .unwrap()
            .model(),
        "model-a"
    );
    attachment.release().await.unwrap();
    let (attachment, _) = runtime.open_controller(request(), true).await.unwrap();
    assert_eq!(
        attachment
            .controller
            .presentation()
            .connection
            .as_ref()
            .unwrap()
            .model(),
        "model-a"
    );
    assert_eq!(
        attachment.controller.presentation().mode,
        SessionMode::Build
    );
    assert_eq!(attachment.controller.context_window(), 32_768);
    attachment.release().await.unwrap();
    runtime.shutdown().await.unwrap();
}

struct CompositionRecovery(Option<&'static str>);

#[async_trait]
impl Component for CompositionRecovery {
    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let failure = self.0;
        scope
            .install(mimir_runtime::Effect::new(move |_| async move {
                Ok::<_, mimir_runtime::BoxError>(mimir_runtime::AppliedEffect::new(
                    (),
                    move || async move {
                        match failure {
                            Some(message) => Err::<(), mimir_runtime::BoxError>(message.into()),
                            None => std::future::pending().await,
                        }
                    },
                ))
            }))
            .await?;
        Ok(())
    }
}

#[tokio::test]
async fn failed_composition_recovery_is_reported_by_every_session_shutdown() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(tempdir.path()),
        crate::runtime::SessionFrontend::Headless,
    );
    let mut host = open_test_host(
        &runtime,
        tempdir.path(),
        "failed-composition",
        SessionFrontend::Headless,
    )
    .await;
    host.context()
        .mount(Arc::new(CompositionRecovery(Some(
            "injected session recovery failure",
        ))))
        .await
        .unwrap();

    let first = host.shutdown().await;
    assert!(
        !first.completed(),
        "a failed composition inverse is not a completed shutdown"
    );
    let mimir_runtime::Retirement::Failed(failures) = &first.composition else {
        panic!("expected failed composition recovery: {first:?}");
    };
    assert_eq!(failures.len(), 1, "{failures:?}");
    assert_eq!(failures[0].message(), "injected session recovery failure");
    assert!(first.host_completed() && first.mcp_settled && first.retired_settled);
    let repeated = host.shutdown().await;
    assert_eq!(
        repeated, first,
        "repeated shutdown must keep reporting the failed inverse"
    );
    assert_eq!(
        runtime.close_session(&mut host).await.composition,
        first.composition
    );
}

#[tokio::test(start_paused = true)]
async fn pending_composition_recovery_keeps_session_shutdown_incomplete() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(tempdir.path()),
        crate::runtime::SessionFrontend::Headless,
    );
    let mut host = open_test_host(
        &runtime,
        tempdir.path(),
        "pending-composition",
        SessionFrontend::Headless,
    )
    .await;
    host.context()
        .mount(Arc::new(CompositionRecovery(None)))
        .await
        .unwrap();

    let outcome = host.shutdown().await;
    assert!(
        !outcome.completed(),
        "composition recovery past its deadline is not a completed shutdown"
    );
    assert_eq!(outcome.composition, mimir_runtime::Retirement::Pending);
}

#[tokio::test]
async fn controller_release_reports_failed_composition_recovery() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(temp.path()),
        SessionFrontend::Headless,
    );
    let host = open_test_host(&runtime, temp.path(), "released", SessionFrontend::Headless).await;
    host.context()
        .mount(Arc::new(CompositionRecovery(Some(
            "injected controller recovery failure",
        ))))
        .await
        .unwrap();
    let attachment = attach_test_host(&runtime, host);

    let error = attachment
        .release()
        .await
        .expect_err("failed composition recovery must fail the release");
    assert!(
        error.starts_with("session composition recovery failed: ")
            && error.contains("injected controller recovery failure"),
        "{error}"
    );
    assert!(
        runtime.sessions.reserve("released").is_err(),
        "failed recovery keeps the session retry-only"
    );
    let error = runtime
        .shutdown()
        .await
        .expect_err("process shutdown keeps reporting the retained failure");
    assert!(
        error
            .to_string()
            .contains("injected controller recovery failure"),
        "{error}"
    );
}

struct GatedRecovery {
    release: Arc<tokio::sync::Notify>,
    recovered: Arc<tokio::sync::Notify>,
    failure: &'static str,
}

#[async_trait]
impl Component for GatedRecovery {
    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let release = Arc::clone(&self.release);
        let recovered = Arc::clone(&self.recovered);
        let failure = self.failure;
        scope
            .install(mimir_runtime::Effect::new(move |_| async move {
                Ok::<_, mimir_runtime::BoxError>(mimir_runtime::AppliedEffect::new(
                    (),
                    move || async move {
                        release.notified().await;
                        recovered.notify_one();
                        Err::<(), mimir_runtime::BoxError>(failure.into())
                    },
                ))
            }))
            .await?;
        Ok(())
    }
}

async fn detach_as_tui(
    host: &mut SessionHost,
    component: Arc<dyn Component>,
) -> mimir_runtime::MountId {
    let mount = host.context().mount(component).await.unwrap();
    let id = mount.id();
    host.tui_mount = Some(mount);
    host.detach_tui().await;
    id
}

struct RecordedRecovery(Arc<std::sync::atomic::AtomicBool>);

#[async_trait]
impl Component for RecordedRecovery {
    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let recovered = Arc::clone(&self.0);
        scope
            .install(mimir_runtime::Effect::new(move |_| async move {
                Ok::<_, mimir_runtime::BoxError>(mimir_runtime::AppliedEffect::new(
                    (),
                    move || async move {
                        recovered.store(true, std::sync::atomic::Ordering::SeqCst);
                        Ok::<(), mimir_runtime::BoxError>(())
                    },
                ))
            }))
            .await?;
        Ok(())
    }
}

fn composition_failures(outcome: &SessionHostShutdownOutcome) -> Vec<String> {
    let mimir_runtime::Retirement::Failed(failures) = &outcome.composition else {
        panic!("expected failed composition recovery: {outcome:?}");
    };
    failures
        .iter()
        .map(|failure| failure.message().to_owned())
        .collect()
}

#[tokio::test]
async fn detached_tui_recovery_failure_is_reported_by_every_session_shutdown() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(temp.path()),
        SessionFrontend::Headless,
    );
    let mut host = open_test_host(
        &runtime,
        temp.path(),
        "detached-failure",
        SessionFrontend::Headless,
    )
    .await;
    detach_as_tui(
        &mut host,
        Arc::new(CompositionRecovery(Some("injected detach failure"))),
    )
    .await;

    let first = host.shutdown().await;
    assert!(!first.completed(), "{first:?}");
    assert_eq!(composition_failures(&first), ["injected detach failure"]);
    assert_eq!(host.shutdown().await, first);
}

#[tokio::test(start_paused = true)]
async fn detached_tui_recovery_settling_before_shutdown_is_reported() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(temp.path()),
        SessionFrontend::Headless,
    );
    let mut host = open_test_host(
        &runtime,
        temp.path(),
        "detached-late",
        SessionFrontend::Headless,
    )
    .await;
    let release = Arc::new(tokio::sync::Notify::new());
    let recovered = Arc::new(tokio::sync::Notify::new());
    let detached = detach_as_tui(
        &mut host,
        Arc::new(GatedRecovery {
            release: Arc::clone(&release),
            recovered: Arc::clone(&recovered),
            failure: "injected late detach failure",
        }),
    )
    .await;
    release.notify_one();
    recovered.notified().await;
    assert_ne!(
        host.context().retire(detached).await,
        Some(mimir_runtime::Retirement::Pending),
        "the detached mount is removed before session shutdown begins"
    );

    let outcome = host.shutdown().await;
    assert!(!outcome.completed(), "{outcome:?}");
    assert_eq!(
        composition_failures(&outcome),
        ["injected late detach failure"]
    );
}

#[tokio::test]
async fn pending_detached_tui_recovery_does_not_block_independent_shutdown() {
    let temp = tempfile::tempdir().unwrap();
    let mut host = SessionHost::for_test(isolated_config(temp.path(), "detached-pending"));
    host.context = Context::with_retirement_timeout(std::time::Duration::from_millis(200));
    let peer = McpPeer::start(false).await;
    host.mcp = connected_mcp(temp.path(), &[("peer", &peer.url)]).await;
    let independent = Arc::new(std::sync::atomic::AtomicBool::new(false));
    host.context()
        .mount(Arc::new(RecordedRecovery(Arc::clone(&independent))))
        .await
        .unwrap();
    let release = Arc::new(tokio::sync::Notify::new());
    let recovered = Arc::new(tokio::sync::Notify::new());
    detach_as_tui(
        &mut host,
        Arc::new(GatedRecovery {
            release: Arc::clone(&release),
            recovered: Arc::clone(&recovered),
            failure: "injected pending detach failure",
        }),
    )
    .await;

    let pending = host.shutdown().await;
    assert!(!pending.completed(), "{pending:?}");
    assert_eq!(pending.composition, mimir_runtime::Retirement::Pending);
    assert!(
        independent.load(std::sync::atomic::Ordering::SeqCst),
        "pending detached recovery must not keep an independent mount active"
    );
    assert!(
        matches!(
            host.context()
                .mount(Arc::new(RecordedRecovery(Arc::default())))
                .await,
            Err(mimir_runtime::ContextError::ShuttingDown)
        ),
        "session shutdown closes composition admission"
    );
    assert!(host.observation_registrations.is_empty());
    assert!(pending.mcp_settled, "{pending:?}");
    assert_eq!(peer.deletes(), 1, "MCP peer cleanup is awaited");

    release.notify_one();
    recovered.notified().await;
    let settled = host.shutdown().await;
    assert_eq!(
        composition_failures(&settled),
        ["injected pending detach failure"],
        "a detached mount that settles during shutdown is reported exactly once"
    );
    assert_eq!(host.shutdown().await, settled);
    assert_eq!(peer.deletes(), 1);
}

fn faulted_open(
    config: &SessionConfig,
    connection: Option<Connection>,
    recovery: CompositionRecovery,
    parent_error: Option<&'static str>,
) -> SessionHostOpen {
    let tool_extensions = mimir_tools::Extensions::default();
    tool_extensions.insert(OpenFault {
        component: Arc::new(recovery),
        parent_error,
    });
    SessionHostOpen {
        session_config: config.clone(),
        mode: SessionMode::Build,
        frontend: SessionFrontend::Headless,
        interactive: false,
        connection,
        resolve_default: false,
        mcp_servers: Vec::new(),
        require_trace: false,
        tool_extensions,
    }
}

fn assert_identity_retained(runtime: &RuntimeHost, config: &SessionConfig) {
    assert!(
        runtime.sessions.reserve(&config.id).is_err(),
        "unsettled opening cleanup keeps the session identity reserved"
    );
    assert!(
        mimir_memory::SessionLease::try_acquire(&config.dir, &config.id)
            .unwrap()
            .is_none(),
        "unsettled opening cleanup keeps the cross-process lease"
    );
}

#[tokio::test]
async fn failed_parent_build_reports_composition_recovery_and_stays_retry_only() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(temp.path()),
        SessionFrontend::Headless,
    );
    let config = SessionConfig::with_id(temp.path(), "failed-parent");

    let error = runtime
        .open_controller(
            faulted_open(
                &config,
                Some(test_connection()),
                CompositionRecovery(Some("injected opening recovery failure")),
                Some("injected parent build failure"),
            ),
            false,
        )
        .await
        .expect_err("the parent build failure fails the open")
        .to_string();
    assert!(
        error.contains("injected parent build failure")
            && error.contains("injected opening recovery failure"),
        "{error}"
    );
    assert_identity_retained(&runtime, &config);
    let error = runtime
        .shutdown()
        .await
        .expect_err("process shutdown keeps reporting the failed opening cleanup");
    assert!(
        error
            .to_string()
            .contains("injected opening recovery failure"),
        "{error}"
    );
}

#[tokio::test(start_paused = true)]
async fn pending_parent_build_cleanup_keeps_the_session_identity_and_lease() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(temp.path()),
        SessionFrontend::Headless,
    );
    let config = SessionConfig::with_id(temp.path(), "pending-parent");

    let error = runtime
        .open_controller(
            faulted_open(
                &config,
                Some(test_connection()),
                CompositionRecovery(None),
                Some("injected parent build failure"),
            ),
            false,
        )
        .await
        .expect_err("the parent build failure fails the open")
        .to_string();
    assert!(
        error.contains("injected parent build failure") && error.contains("did not settle"),
        "{error}"
    );
    assert_identity_retained(&runtime, &config);
}

#[tokio::test]
async fn failed_session_initialization_reports_composition_recovery_and_stays_retry_only() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(temp.path()),
        SessionFrontend::Headless,
    );
    let config = SessionConfig::with_id(temp.path(), "failed-initialization");
    std::fs::create_dir_all(config.dir.join(format!("{}.jsonl", config.id))).unwrap();

    let error = runtime
        .open_controller(
            faulted_open(
                &config,
                None,
                CompositionRecovery(Some("injected initialization recovery failure")),
                None,
            ),
            false,
        )
        .await
        .expect_err("journal initialization fails the open")
        .to_string();
    assert!(
        error.contains("injected initialization recovery failure"),
        "{error}"
    );
    assert_identity_retained(&runtime, &config);
}

#[tokio::test]
async fn failed_session_initialization_with_clean_cleanup_releases_the_identity() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(temp.path()),
        SessionFrontend::Headless,
    );
    let config = SessionConfig::with_id(temp.path(), "clean-initialization");
    std::fs::create_dir_all(config.dir.join(format!("{}.jsonl", config.id))).unwrap();
    let request = SessionHostOpen {
        session_config: config.clone(),
        mode: SessionMode::Build,
        frontend: SessionFrontend::Headless,
        interactive: false,
        connection: None,
        resolve_default: false,
        mcp_servers: Vec::new(),
        require_trace: false,
        tool_extensions: mimir_tools::Extensions::default(),
    };

    let error = runtime
        .open_controller(request, false)
        .await
        .expect_err("journal initialization fails the open")
        .to_string();
    assert!(!error.contains("session cleanup also failed"), "{error}");
    assert!(runtime.sessions.reserve(&config.id).is_ok());
    assert!(
        mimir_memory::SessionLease::try_acquire(&config.dir, &config.id)
            .unwrap()
            .is_some()
    );
    runtime.shutdown().await.unwrap();
}

fn isolated_config(root: &std::path::Path, id: &str) -> SessionConfig {
    let mut config = SessionConfig::with_id(root, id);
    config.dir = root.join("sessions");
    config.agent_dir = root.join("agent");
    config
}

fn session_mcp(servers: &[(&str, &str)]) -> Vec<crate::mcp::SessionMcpServer> {
    crate::mcp::SessionMcpServer::validate(servers.iter().map(|(name, url)| {
        (
            (*name).to_owned(),
            crate::mcp::SessionMcpTransport::Http {
                url: (*url).to_owned(),
                headers: Vec::new(),
            },
        )
    }))
    .unwrap()
}

async fn connected_mcp(root: &std::path::Path, servers: &[(&str, &str)]) -> McpRuntime {
    let (mcp, _, required) =
        McpRuntime::load_for_session(root.join("agent"), root, true, None, session_mcp(servers))
            .unwrap();
    mcp.connect_required(&required).await.unwrap();
    mcp
}

fn required_mcp_open(config: &SessionConfig, servers: &[(&str, &str)]) -> SessionHostOpen {
    SessionHostOpen {
        session_config: config.clone(),
        mode: SessionMode::Build,
        frontend: SessionFrontend::Headless,
        interactive: false,
        connection: None,
        resolve_default: false,
        mcp_servers: session_mcp(servers),
        require_trace: false,
        tool_extensions: mimir_tools::Extensions::default(),
    }
}

fn assert_identity_released(runtime: &RuntimeHost, config: &SessionConfig) {
    assert!(runtime.sessions.reserve(&config.id).is_ok());
    assert!(
        mimir_memory::SessionLease::try_acquire(&config.dir, &config.id)
            .unwrap()
            .is_some()
    );
}

#[tokio::test]
async fn artifact_ownership_rejection_starts_no_required_mcp_server() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(temp.path().join("agent")),
        SessionFrontend::Headless,
    );
    let config = isolated_config(temp.path(), "artifact-owner");
    let artifacts = config.tool_output_artifact_dir().unwrap();
    std::fs::create_dir_all(&artifacts).unwrap();
    std::fs::write(artifacts.join(".session-id"), "another-session").unwrap();
    let peer = McpPeer::start(false).await;

    let error = runtime
        .open_controller(
            required_mcp_open(&config, &[("required", &peer.url)]),
            false,
        )
        .await
        .expect_err("another session's artifact root rejects the open")
        .to_string();
    assert!(error.contains("different session"), "{error}");
    assert!(
        peer.requests().is_empty(),
        "validation must reject before any required MCP server starts: {:?}",
        peer.requests()
    );
    assert_identity_released(&runtime, &config);
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn failed_required_mcp_connection_cleans_up_the_connected_peer_before_release() {
    for (id, failing_cleanup) in [("peer-cleanup-clean", false), ("peer-cleanup-failed", true)] {
        let temp = tempfile::tempdir().unwrap();
        let runtime = RuntimeHost::new(
            ConfigStore::from_agent_dir(temp.path().join("agent")),
            SessionFrontend::Headless,
        );
        let config = isolated_config(temp.path(), id);
        let peer = McpPeer::start(failing_cleanup).await;
        let refused = {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            format!("http://{}/mcp", listener.local_addr().unwrap())
        };

        let error = runtime
            .open_controller(
                required_mcp_open(&config, &[("alpha", &peer.url), ("beta", &refused)]),
                false,
            )
            .await
            .expect_err("an unreachable required MCP server fails the open")
            .to_string();
        assert!(error.contains("beta"), "{error}");
        assert_eq!(
            peer.deletes(),
            1,
            "the connected peer is cleaned up before the open returns"
        );
        if failing_cleanup {
            assert!(error.contains("session cleanup also failed"), "{error}");
            assert_identity_retained(&runtime, &config);
            assert!(
                runtime.shutdown().await.is_err(),
                "process shutdown keeps reporting the unsettled opening cleanup"
            );
        } else {
            assert!(!error.contains("session cleanup also failed"), "{error}");
            assert_identity_released(&runtime, &config);
            runtime.shutdown().await.unwrap();
        }
    }
}

/// Its session DELETE is the peer cleanup a session awaits.
struct McpPeer {
    url: String,
    requests: Arc<std::sync::Mutex<Vec<String>>>,
    task: tokio::task::JoinHandle<()>,
}

impl McpPeer {
    async fn start(failing_cleanup: bool) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/mcp", listener.local_addr().unwrap());
        let requests = Arc::new(std::sync::Mutex::new(Vec::new()));
        let received = Arc::clone(&requests);
        let task = tokio::spawn(async move {
            loop {
                let (stream, _) = listener.accept().await.unwrap();
                tokio::spawn(serve_mcp_peer(
                    stream,
                    Arc::clone(&received),
                    failing_cleanup,
                ));
            }
        });
        Self {
            url,
            requests,
            task,
        }
    }

    fn requests(&self) -> Vec<String> {
        self.requests.lock().unwrap().clone()
    }

    fn deletes(&self) -> usize {
        self.requests()
            .iter()
            .filter(|request| *request == "DELETE")
            .count()
    }
}

impl Drop for McpPeer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn serve_mcp_peer(
    mut stream: tokio::net::TcpStream,
    requests: Arc<std::sync::Mutex<Vec<String>>>,
    failing_cleanup: bool,
) {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
    let mut bytes = Vec::new();
    let mut buffer = [0_u8; 4096];
    let header_end = loop {
        let read = stream.read(&mut buffer).await.unwrap_or(0);
        if read == 0 {
            return;
        }
        bytes.extend_from_slice(&buffer[..read]);
        if let Some(end) = bytes.windows(4).position(|window| window == b"\r\n\r\n") {
            break end + 4;
        }
    };
    let header = String::from_utf8_lossy(&bytes[..header_end]).into_owned();
    let length = header
        .lines()
        .find_map(|line| {
            line.to_ascii_lowercase()
                .strip_prefix("content-length:")
                .map(|value| value.trim().parse::<usize>().unwrap())
        })
        .unwrap_or(0);
    while bytes.len() < header_end + length {
        let read = stream.read(&mut buffer).await.unwrap_or(0);
        if read == 0 {
            return;
        }
        bytes.extend_from_slice(&buffer[..read]);
    }
    let (status, body) = if header.starts_with("POST ") {
        let request: serde_json::Value =
            serde_json::from_slice(&bytes[header_end..header_end + length]).unwrap();
        let method = request["method"].as_str().unwrap_or_default().to_owned();
        requests.lock().unwrap().push(format!("POST {method}"));
        let result = match method.as_str() {
            _ if request.get("id").is_none() => None,
            "initialize" => Some(serde_json::json!({
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "peer", "version": "1"}
            })),
            "tools/list" => Some(serde_json::json!({"tools": []})),
            method => panic!("unexpected MCP method: {method}"),
        };
        match result {
            Some(result) => (
                "200 OK",
                serde_json::json!({"jsonrpc": "2.0", "id": request["id"], "result": result})
                    .to_string(),
            ),
            None => ("202 Accepted", String::new()),
        }
    } else if header.starts_with("DELETE ") {
        requests.lock().unwrap().push("DELETE".to_owned());
        let status = if failing_cleanup {
            "500 Internal Server Error"
        } else {
            "200 OK"
        };
        (status, String::new())
    } else {
        ("405 Method Not Allowed", String::new())
    };
    let session = if body.contains("\"protocolVersion\"") {
        format!("Mcp-Session-Id: {}\r\n", mimir_memory::new_session_id())
    } else {
        String::new()
    };
    let response = format!(
        "HTTP/1.1 {status}\r\n{session}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(response.as_bytes()).await;
}

mod crashed_approvals;
mod shell_launch;
