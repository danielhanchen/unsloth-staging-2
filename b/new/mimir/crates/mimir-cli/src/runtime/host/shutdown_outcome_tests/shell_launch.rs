// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::*;

static SHELL_LAUNCH_GUEST: std::sync::LazyLock<Vec<u8>> =
    std::sync::LazyLock::new(|| mimir_test_support::guest("shell_launch"));

async fn open_host(agent_dir: &std::path::Path, id: &str) -> (RuntimeHost, SessionHost) {
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(agent_dir),
        crate::runtime::SessionFrontend::Headless,
    );
    let host = open_test_host(&runtime, agent_dir, id, SessionFrontend::Headless).await;
    (runtime, host)
}

pub(super) fn builder(
    runtime: &RuntimeHost,
    host: &SessionHost,
) -> crate::agent::MimirAgentBuilder {
    let connection = test_connection();
    let (builder, warning) = crate::agent::MimirAgentBuilder::for_session(
        host.session_config.clone(),
        host.mcp.clone(),
        host.tool_catalog.clone(),
        host.prompt_context.clone(),
        runtime.config_store(),
        &HashMap::new(),
    );
    assert!(warning.is_none(), "{warning:?}");
    builder
        .with_observation_broker(host.observation_broker.clone())
        .with_agent_interception(host.agent_interception.clone())
        .with_test_provider(
            connection.provider_id(),
            connection.model(),
            connection.thinking_level_map().cloned(),
            Arc::new(GuestToolProvider::default()),
        )
}

pub(super) fn parent(
    builder: &crate::agent::MimirAgentBuilder,
    host: &SessionHost,
) -> mimir_agent::Agent {
    builder
        .build_parent(ParentAgentBuild {
            connection: &test_connection(),
            trace_recorder: None,
            interactive: false,
            session_memory: Arc::clone(&host.memory),
            subagents: None,
        })
        .expect("parent should build")
}

async fn shell(agent: &mimir_agent::Agent, command: &str) -> mimir_agent::FinishedTool {
    agent
        .execute_tool_once(
            mimir_tools::tool_names::SHELL,
            serde_json::json!({"command": command}),
        )
        .await
        .expect("shell call should finish")
}

#[tokio::test]
async fn required_session_plugin_must_be_enabled_and_activate_before_open() {
    let dir = tempfile::tempdir().unwrap();
    let mut runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(dir.path()),
        SessionFrontend::Headless,
    );
    let id = "com.example.required";
    runtime.required_session_plugins = Arc::from([id.to_owned()]);
    let source =
        include_str!("../../../../../mimir-plugin/src/carrier_tests/testdata/valid_component.wat");
    let settings = dir.path().join(".mimir/settings.json");
    std::fs::create_dir(settings.parent().unwrap()).unwrap();
    for enabled in [false, true] {
        let guest = if enabled {
            plugin_component(
                &source.replace("call $drop-context", "call $drop-context unreachable"),
            )
        } else {
            plugin_component(source)
        };
        install_guest(dir.path(), id, &guest);
        std::fs::write(
            &settings,
            serde_json::json!({"plugins": {(id): {"enabled": enabled}}}).to_string(),
        )
        .unwrap();
        let config = SessionConfig::with_id(dir.path(), format!("required-{enabled}"));
        let error = runtime
            .open_session(required_mcp_open(&config, &[]), None)
            .await
            .unwrap_err();
        let SessionOpenError::Composed { mut host, error } = error else {
            panic!("expected a session composition error");
        };
        assert!(error.to_string().contains(id), "{error}");
        assert_eq!(!host.plugin_mounts().is_empty(), enabled);
        assert!(runtime.close_session(&mut host).await.completed());
    }
}

#[tokio::test]
async fn an_sdk_plugin_wraps_refuses_or_passes_parent_and_subagent_shell_launches() {
    let tempdir = tempfile::tempdir().unwrap();
    install_guest(
        tempdir.path(),
        "com.example.shell-launch",
        SHELL_LAUNCH_GUEST.as_slice(),
    );
    let (runtime, mut host) = open_host(tempdir.path(), "shell-launch").await;
    let builder = builder(&runtime, &host);
    let parent = parent(&builder, &host);

    let direct = shell(&parent, "printf direct").await;
    assert!(!direct.is_error, "{}", direct.result);
    assert_eq!(direct.result, "Process completed, exit code 0\ndirect");

    let wrapped = shell(&parent, "printf wrapped").await;
    assert!(!wrapped.is_error, "{}", wrapped.result);
    assert!(
        wrapped.result.contains("launched by guest: build user-"),
        "{}",
        wrapped.result
    );
    assert!(wrapped.result.ends_with("wrapped"), "{}", wrapped.result);

    let refused = shell(&parent, "echo refuse").await;
    assert!(refused.is_error);
    assert_eq!(
        refused.result,
        "Shell launch refused: the fixture refuses `echo refuse`"
    );

    let child = child(&builder, &host);
    let from_child = shell(&child, "printf child").await;
    assert!(
        from_child.result.contains("launched by guest: build user-"),
        "{}",
        from_child.result
    );

    drop((parent, child));
    assert!(runtime.close_session(&mut host).await.completed());
}

fn child(builder: &crate::agent::MimirAgentBuilder, host: &SessionHost) -> mimir_agent::Agent {
    let connection = test_connection();
    builder
        .build_subagent(crate::subagents::runs::SubagentBuildRequest {
            run_id: "shell-launch-child".to_string(),
            launch: crate::subagents::runs::SubagentLaunch {
                agent: "general-purpose".to_string(),
                role: None,
                _profile: None,
                attempt: crate::subagents::runs::SubagentAttemptInput {
                    brief: mimir_types::SubagentBrief {
                        objective: "Run a shell command".to_string(),
                        scope: None,
                        known_findings: Vec::new(),
                        constraints: Vec::new(),
                        acceptance_criteria: Vec::new(),
                        verification: Vec::new(),
                    },
                    parent_context: mimir_agent::DelegationContextSnapshot {
                        current_request: "Run a shell command".to_string(),
                        references: Vec::new(),
                        skills: Vec::new(),
                        task_intent: mimir_types::TaskIntent::Task,
                        plan_markdown: None,
                        plan_artifact: None,
                        issue_updates: Vec::new(),
                        parent_mode: mimir_types::SessionMode::Build,
                    },
                    description: "shell launch child".to_string(),
                    operation: crate::subagents::assignment::DelegationOperation::Launch,
                    relations: crate::subagents::assignment::DelegationRelations::default(),
                    handoff: None,
                    execution_window: None,
                    run_in_background: false,
                    parent_invocation_id: None,
                },
                role_context: None,
                working_dir: host.session_config.cwd.clone(),
                role_prompt: "Run the requested command.".to_string(),
                mode: mimir_types::SessionMode::Build,
                plan_eligible: false,
                connection,
                effective_tools: vec![mimir_tools::tool_names::SHELL.to_string()],
                can_modify_workspace: true,
                mcp_servers: mimir_agent::profiles::AgentMcpScope::None,
                preloaded_skills: Vec::new(),
                reasoning_level: None,
                definition_timeout: std::num::NonZeroU64::new(60),
            },
            attempt: std::sync::Arc::new(|| 1),
        })
        .expect("subagent should build")
}

#[tokio::test]
async fn required_session_plugin_guards_existing_agents_through_reload() {
    let tempdir = tempfile::tempdir().unwrap();
    install_guest(
        tempdir.path(),
        "com.example.shell-launch",
        SHELL_LAUNCH_GUEST.as_slice(),
    );
    let mut runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(tempdir.path()),
        SessionFrontend::Headless,
    );
    runtime.required_session_plugins = Arc::from(["com.example.shell-launch".to_owned()]);
    let mut host = open_test_host(
        &runtime,
        tempdir.path(),
        "shell-launch",
        SessionFrontend::Headless,
    )
    .await;
    let builder = builder(&runtime, &host);
    let parent = parent(&builder, &host);

    let child = child(&builder, &host);
    let settings = tempdir.path().join(".mimir/settings.json");
    std::fs::create_dir(settings.parent().unwrap()).unwrap();
    std::fs::write(
        &settings,
        r#"{"plugins":{"com.example.shell-launch":{"enabled":false}}}"#,
    )
    .unwrap();
    assert!(host.reconcile_plugins(&runtime).await.is_err());
    for agent in [&parent, &child] {
        let blocked = shell(agent, "touch not-admitted").await;
        assert!(
            blocked.is_error && blocked.result.contains("com.example.shell-launch"),
            "{}",
            blocked.result
        );
        assert!(!tempdir.path().join("not-admitted").exists());
    }
    let write = parent
        .execute_tool_once(
            mimir_tools::tool_names::WRITE_FILE,
            serde_json::json!({"path":"not-admitted", "content":"held"}),
        )
        .await
        .unwrap();
    assert!(
        write.is_error && !tempdir.path().join("not-admitted").exists(),
        "{}",
        write.result
    );
    std::fs::remove_file(settings).unwrap();
    host.reconcile_plugins(&runtime).await.unwrap();
    assert!(
        shell(&child, "printf recovered")
            .await
            .result
            .contains("launched by guest")
    );
    drop((parent, child));
    assert!(runtime.close_session(&mut host).await.completed());
}

pub(super) async fn plugin_mount_until(
    host: &SessionHost,
    active: bool,
) -> Arc<mimir_runtime::MountHandle> {
    let mount = Arc::clone(&host.plugin_mounts()[0].1);
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while mount.active_generation().await.is_some() != active {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the plugin mount should reach the expected state");
    mount
}

#[tokio::test]
async fn a_crashed_launcher_refuses_launches_until_it_restarts_or_is_disabled() {
    const DOWN: &str = "Shell launch refused: the plugin `com.example.shell-launch`, which starts shell commands, stopped working; commands cannot run until it restarts or the user disables it";
    let tempdir = tempfile::tempdir().unwrap();
    install_guest(
        tempdir.path(),
        "com.example.shell-launch",
        SHELL_LAUNCH_GUEST.as_slice(),
    );
    let (runtime, mut host) = open_host(tempdir.path(), "crashed-launcher").await;
    let parent = parent(&builder(&runtime, &host), &host);

    let crashed = shell(&parent, "touch crash").await;
    assert_eq!(crashed.result, DOWN);
    plugin_mount_until(&host, false).await;

    let refused = shell(&parent, "touch while-down").await;
    assert_eq!(refused.result, DOWN);
    assert!(matches!(
        refused.outcome,
        mimir_types::ToolOutcome::Refused { .. }
    ));
    assert!(
        !refused.model_result.contains("unavailable"),
        "{}",
        refused.model_result
    );
    assert!(!host.session_config.cwd.join("while-down").exists());

    plugin_mount_until(&host, true).await;
    let restarted = shell(&parent, "printf restarted").await;
    assert!(
        restarted.result.contains("launched by guest: build"),
        "{}",
        restarted.result
    );

    shell(&parent, "touch crash").await;
    plugin_mount_until(&host, false).await;
    assert_eq!(shell(&parent, "touch still-down").await.result, DOWN);
    std::fs::write(
        tempdir.path().join("settings.json"),
        r#"{"plugins":{"com.example.shell-launch":{"enabled":false}}}"#,
    )
    .unwrap();
    host.reconcile_plugins(&runtime).await.unwrap();
    let disabled = shell(&parent, "printf disabled").await;
    assert_eq!(disabled.result, "Process completed, exit code 0\ndisabled");

    drop(parent);
    assert!(runtime.close_session(&mut host).await.completed());
}

#[tokio::test]
async fn two_installed_launchers_refuse_instead_of_nesting() {
    let tempdir = tempfile::tempdir().unwrap();
    for id in ["com.example.first-launcher", "com.example.second-launcher"] {
        install_guest(tempdir.path(), id, SHELL_LAUNCH_GUEST.as_slice());
    }
    let (runtime, mut host) = open_host(tempdir.path(), "two-launchers").await;
    let parent = parent(&builder(&runtime, &host), &host);

    let nested = shell(&parent, "touch started").await;
    assert!(nested.is_error);
    assert_eq!(
        nested.result,
        "Shell launch refused: another plugin already wraps this shell launch, and launchers do not nest"
    );
    assert!(!host.session_config.cwd.join("started").exists());

    let direct = shell(&parent, "printf direct").await;
    assert_eq!(direct.result, "Process completed, exit code 0\ndirect");

    drop(parent);
    assert!(runtime.close_session(&mut host).await.completed());
}
