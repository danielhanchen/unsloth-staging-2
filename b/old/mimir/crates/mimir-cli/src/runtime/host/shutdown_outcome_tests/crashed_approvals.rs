// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::shell_launch::{builder, parent, plugin_mount_until};
use super::*;
use mimir_tools::ask_user::{AskUserAnswer, AskUserResponse};
use mimir_tools::tool_names::{SHELL, WRITE_FILE};

static AGENT_INTERCEPTOR_GUEST: std::sync::LazyLock<Vec<u8>> =
    std::sync::LazyLock::new(|| mimir_test_support::guest("agent_interceptor"));

const PLUGIN: &str = "com.example.approvals";
const DOWN: &str = "The plugin `com.example.approvals`, which decides approvals, stopped working, so this call needs your approval";

async fn open_host(
    agent_dir: &std::path::Path,
    id: &str,
    interactive: bool,
    plugins: &[&str],
) -> (RuntimeHost, SessionHost) {
    let mut settings = serde_json::Map::new();
    for plugin in plugins {
        install_guest(agent_dir, plugin, AGENT_INTERCEPTOR_GUEST.as_slice());
        settings.insert(
            (*plugin).to_string(),
            serde_json::json!({ "config": { "askBeforeWrites": true } }),
        );
    }
    std::fs::write(
        agent_dir.join("settings.json"),
        serde_json::json!({ "plugins": settings }).to_string(),
    )
    .unwrap();
    let runtime = RuntimeHost::new(
        ConfigStore::from_agent_dir(agent_dir),
        crate::runtime::SessionFrontend::Headless,
    );
    let (host, warnings) = runtime
        .open_session(
            SessionHostOpen {
                session_config: SessionConfig::with_id(agent_dir, id),
                mode: SessionMode::Build,
                frontend: SessionFrontend::Headless,
                interactive,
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
    (runtime, host)
}

/// Returns the result and the reason the person was asked with.
async fn call(
    agent: &mimir_agent::Agent,
    tool: &str,
    input: serde_json::Value,
    choice: &str,
) -> (mimir_agent::FinishedTool, Option<String>) {
    let requests = agent.tool_runtime_state().user_requests().clone();
    let call = agent.execute_tool_once(tool, input);
    tokio::pin!(call);
    let mut asked = None;
    loop {
        tokio::select! {
            finished = &mut call => return (finished.expect("tool call should finish"), asked),
            () = tokio::time::sleep(std::time::Duration::from_millis(10)) => {
                let Some(request) = requests.pending().into_iter().next() else {
                    continue;
                };
                assert!(asked.is_none(), "the call asked twice");
                asked = request.approval.map(|approval| approval.reason);
                assert!(requests.answer(
                    &request.id,
                    None,
                    AskUserResponse {
                        answers: vec![AskUserAnswer {
                            question_id: "approve_tool_execution".into(),
                            selected_options: vec![choice.into()],
                            freeform_text: None,
                            none_of_above: false,
                        }],
                    },
                ));
            }
        }
    }
}

fn shell(command: &str) -> serde_json::Value {
    serde_json::json!({ "command": command })
}

#[tokio::test]
async fn a_crashed_approval_plugin_sends_its_calls_to_the_person_until_it_restarts_or_is_disabled()
{
    let tempdir = tempfile::tempdir().unwrap();
    let (runtime, mut host) = open_host(tempdir.path(), "crashed-approvals", true, &[PLUGIN]).await;
    let parent = parent(&builder(&runtime, &host), &host);
    let cwd = host.session_config.cwd.clone();

    let (crashed, asked) = call(&parent, SHELL, shell("touch crash"), "Deny").await;
    assert_eq!(asked.as_deref(), Some(DOWN), "{}", crashed.result);
    assert_eq!(crashed.result, "The user denied this tool call.");
    assert!(!cwd.join("crash").exists());
    plugin_mount_until(&host, false).await;

    let (approved, asked) = call(&parent, SHELL, shell("touch approved"), "Approve").await;
    assert_eq!(asked.as_deref(), Some(DOWN), "{}", approved.result);
    assert!(!approved.is_error, "{}", approved.result);
    assert!(cwd.join("approved").exists());

    let edit = serde_json::json!({ "path": "denied.txt", "content": "denied" });
    let (denied, asked) = call(&parent, WRITE_FILE, edit, "Deny").await;
    assert_eq!(asked.as_deref(), Some(DOWN), "{}", denied.result);
    assert_eq!(denied.result, "The user denied this tool call.");
    assert!(matches!(
        denied.outcome,
        mimir_types::ToolOutcome::Denied { reason: None }
    ));
    assert!(!cwd.join("denied.txt").exists());

    plugin_mount_until(&host, true).await;
    let (unasked, asked) = call(&parent, SHELL, shell("printf restarted"), "Deny").await;
    assert_eq!(asked, None);
    assert_eq!(unasked.result, "Process completed, exit code 0\nrestarted");
    let edit = serde_json::json!({ "path": "restarted.txt", "content": "restarted" });
    let (own, asked) = call(&parent, WRITE_FILE, edit, "Approve").await;
    assert_eq!(asked.as_deref(), Some("guest asks"), "{}", own.result);
    assert!(cwd.join("restarted.txt").exists());

    call(&parent, SHELL, shell("touch crash"), "Deny").await;
    plugin_mount_until(&host, false).await;
    std::fs::write(
        tempdir.path().join("settings.json"),
        format!(r#"{{"plugins":{{"{PLUGIN}":{{"enabled":false}}}}}}"#),
    )
    .unwrap();
    host.reconcile_plugins(&runtime).await.unwrap();
    let (disabled, asked) = call(&parent, SHELL, shell("printf disabled"), "Deny").await;
    assert_eq!(asked, None);
    assert_eq!(disabled.result, "Process completed, exit code 0\ndisabled");

    drop(parent);
    assert!(runtime.close_session(&mut host).await.completed());
}

#[tokio::test]
async fn a_crashed_approval_plugin_refuses_calls_when_nobody_can_answer() {
    let refused = format!("Tool execution denied: {DOWN}");
    let tempdir = tempfile::tempdir().unwrap();
    let (runtime, mut host) =
        open_host(tempdir.path(), "headless-approvals", false, &[PLUGIN]).await;
    let parent = parent(&builder(&runtime, &host), &host);
    let cwd = host.session_config.cwd.clone();

    let (crashed, asked) = call(&parent, SHELL, shell("touch crash"), "Approve").await;
    assert_eq!(asked, None);
    assert_eq!(crashed.result, refused);
    plugin_mount_until(&host, false).await;

    let (headless, asked) = call(&parent, SHELL, shell("touch headless"), "Approve").await;
    assert_eq!(asked, None);
    assert_eq!(headless.result, refused);
    assert_eq!(headless.model_result, refused);
    assert!(matches!(
        headless.outcome,
        mimir_types::ToolOutcome::Refused { .. }
    ));
    assert!(!cwd.join("headless").exists());

    drop(parent);
    assert!(runtime.close_session(&mut host).await.completed());
}

#[tokio::test]
async fn running_approval_plugins_decide_before_a_crashed_one_is_stood_in_for() {
    let tempdir = tempfile::tempdir().unwrap();
    let plugins = [PLUGIN, "com.example.second-approvals"];
    let (runtime, mut host) = open_host(tempdir.path(), "two-approvals", true, &plugins).await;
    let parent = parent(&builder(&runtime, &host), &host);

    call(&parent, SHELL, shell("touch crash"), "Deny").await;
    plugin_mount_until(&host, false).await;
    let (_, asked) = call(&parent, SHELL, shell("printf down"), "Approve").await;
    assert_eq!(asked.as_deref(), Some(DOWN));
    let edit = serde_json::json!({ "path": "second.txt", "content": "second" });
    let (_, asked) = call(&parent, WRITE_FILE, edit, "Approve").await;
    assert_eq!(asked.as_deref(), Some("guest asks"));

    drop(parent);
    assert!(runtime.close_session(&mut host).await.completed());
}

#[tokio::test]
async fn a_crashed_launcher_that_decides_approvals_refuses_shell_runs_without_asking() {
    const LAUNCHER: &str = "com.example.shell-launch";
    const REFUSED: &str = "Shell launch refused: the plugin `com.example.shell-launch`, which starts shell commands, stopped working; commands cannot run until it restarts or the user disables it";
    const ASKED: &str = "The plugin `com.example.shell-launch`, which decides approvals, stopped working, so this call needs your approval";
    let tempdir = tempfile::tempdir().unwrap();
    install_guest(
        tempdir.path(),
        LAUNCHER,
        &mimir_test_support::guest("shell_launch"),
    );
    let (runtime, mut host) = open_host(tempdir.path(), "crashed-launcher", true, &[]).await;
    let parent = parent(&builder(&runtime, &host), &host);
    let cwd = host.session_config.cwd.clone();

    let (crashed, asked) = call(&parent, SHELL, shell("touch pre-crash"), "Approve").await;
    assert_eq!(asked, None);
    assert_eq!(crashed.result, REFUSED);
    assert!(!cwd.join("pre-crash").exists());
    plugin_mount_until(&host, false).await;

    let (refused, asked) = call(&parent, SHELL, shell("touch down"), "Approve").await;
    assert_eq!(asked, None);
    assert_eq!(refused.result, REFUSED);
    assert!(!cwd.join("down").exists());

    let inspect = serde_json::json!({ "action": "inspect", "session_id": 1 });
    let (_, asked) = call(&parent, SHELL, inspect, "Deny").await;
    assert_eq!(asked.as_deref(), Some(ASKED));
    let edit = serde_json::json!({ "path": "edit.txt", "content": "edit" });
    let (edited, asked) = call(&parent, WRITE_FILE, edit, "Approve").await;
    assert_eq!(asked.as_deref(), Some(ASKED));
    assert!(!edited.is_error, "{}", edited.result);

    drop(parent);
    assert!(runtime.close_session(&mut host).await.completed());
}
