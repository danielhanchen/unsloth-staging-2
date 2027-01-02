// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::path::Path;
use std::sync::{Arc, Mutex};

use super::{ShellLaunch, ShellLaunchPolicy, ShellLauncher, ShellTool};
use crate::tool_primitives::shell::{
    DetectedShell, STATE_FILE_ENV, ShellKind, wrap_launched_state_command,
};
use crate::{Tool, ToolContext, ToolResult, ToolRetryPolicy};

struct Policy {
    answer: Result<Option<ShellLauncher>, String>,
    offered: Mutex<Vec<(String, std::path::PathBuf)>>,
}

#[async_trait::async_trait]
impl ShellLaunchPolicy for Policy {
    async fn launcher(&self, launch: ShellLaunch) -> Result<Option<ShellLauncher>, String> {
        self.offered
            .lock()
            .unwrap()
            .push((launch.command, launch.working_directory));
        self.answer.clone()
    }
}

fn sh_launcher(script: &str, extra: &[&str]) -> ShellLauncher {
    ShellLauncher {
        program: "sh".into(),
        arguments: ["-c", script, "launcher"]
            .into_iter()
            .chain(extra.iter().copied())
            .map(String::from)
            .collect(),
    }
}

fn launched_ctx(
    workspace: &Path,
    answer: Result<Option<ShellLauncher>, String>,
) -> (ToolContext, Arc<Policy>) {
    let policy = Arc::new(Policy {
        answer,
        offered: Mutex::default(),
    });
    let ctx = crate::test_support::tool_context_with_session(workspace, "launched-shell");
    ctx.extensions
        .insert::<Arc<dyn ShellLaunchPolicy>>(Arc::clone(&policy) as Arc<dyn ShellLaunchPolicy>);
    (ctx, policy)
}

async fn run(ctx: &ToolContext, input: serde_json::Value) -> (ToolResult, serde_json::Value) {
    let result = ShellTool.execute(input, ctx).await;
    let metadata = result
        .metadata
        .clone()
        .unwrap_or_else(|| panic!("{}", result.content));
    (result, metadata)
}

#[cfg(target_os = "linux")]
fn running(pid: &str) -> bool {
    std::fs::read_to_string(format!("/proc/{}/stat", pid.trim())).is_ok_and(|stat| {
        stat.rsplit(") ")
            .next()
            .is_some_and(|rest| !rest.starts_with('Z'))
    })
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn a_launched_server_yields_streams_and_dies_on_terminate() {
    let workspace = tempfile::tempdir().unwrap();
    let request = workspace.path().join("request.json");
    let (ctx, _) = launched_ctx(
        workspace.path(),
        Ok(Some(sh_launcher(
            r#"cat > "$1"; shift; exec "$@""#,
            &[request.to_str().unwrap()],
        ))),
    );

    let (started, metadata) = run(
        &ctx,
        serde_json::json!({
            "command": "echo $$ > server.pid; echo listening; exec sleep 60",
            "timeout_seconds": 3600,
            "yield_time_ms": 500,
        }),
    )
    .await;
    assert_eq!(metadata["status"], "running", "{}", started.content);
    assert!(started.content.contains("listening"), "{}", started.content);

    let request: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&request).unwrap()).unwrap();
    let state_file = request["env"][STATE_FILE_ENV].as_str().unwrap();
    assert_eq!(request["env"]["NO_COLOR"], "1");
    assert_eq!(
        request["writable"],
        serde_json::json!([Path::new(state_file).parent().unwrap()])
    );

    let session_id = metadata["sessionId"].clone();
    let (inspected, inspected_metadata) = run(
        &ctx,
        serde_json::json!({"action": "inspect", "session_id": session_id, "yield_time_ms": 5000}),
    )
    .await;
    assert_eq!(
        inspected_metadata["status"], "running",
        "{}",
        inspected.content
    );

    let pid = std::fs::read_to_string(workspace.path().join("server.pid")).unwrap();
    assert!(running(&pid));
    let (stopped, stopped_metadata) = run(
        &ctx,
        serde_json::json!({"action": "terminate", "session_id": session_id}),
    )
    .await;
    assert_eq!(
        stopped_metadata["status"], "terminated",
        "{}",
        stopped.content
    );
    ctx.tool_runtime.settle_shell().await;
    assert!(!running(&pid), "terminate must kill the launched command");
    assert!(
        !Path::new(state_file).parent().unwrap().exists(),
        "the private state directory ends with the launch"
    );
}

#[test]
fn every_launched_shell_drops_removed_variables() {
    let removed = ["PATH", "GONE", "1BAD", "BAD;NAME"].map(String::from);
    for (kind, command, unset) in [
        (ShellKind::Sh, "echo \"[$GONE]\"", "unset GONE\n"),
        (
            ShellKind::PowerShell,
            "\"[$env:GONE]\"",
            "Remove-Item Env:GONE -ErrorAction SilentlyContinue\n",
        ),
        (ShellKind::Cmd, "echo [%GONE%]", "set \"GONE=\"\n"),
    ] {
        let script = wrap_launched_state_command(kind, command, &removed);
        assert_eq!(script.matches(unset).count(), 1, "{script}");
        assert!(script.starts_with(unset), "{script}");
        assert!(!script.contains("BAD"), "{script}");
        assert!(!script.contains("PATH"), "the wrapper needs it: {script}");
        let program = match kind {
            ShellKind::Sh => "sh",
            ShellKind::PowerShell => "pwsh",
            _ => continue,
        };
        let state = tempfile::tempdir().unwrap();
        let Ok(output) = std::process::Command::new(program)
            .args(DetectedShell::new(kind, program).command_args(&script))
            .env(STATE_FILE_ENV, state.path().join("state"))
            .env("GONE", "still here")
            .output()
        else {
            continue; // PowerShell 7 is optional locally.
        };
        let shown = String::from_utf8_lossy(&output.stdout);
        assert_eq!(shown.trim(), "[]", "{output:?}");
    }
}

#[tokio::test]
async fn launched_commands_keep_cd_and_exports_across_commands() {
    let workspace = tempfile::tempdir().unwrap();
    std::fs::create_dir(workspace.path().join("sub")).unwrap();
    let seen = workspace.path().join("seen");
    let launcher = ShellLauncher {
        program: "python3".into(),
        arguments: vec![
            "-c".into(),
            r#"
import json, os, sys
with open(sys.argv[1], "w") as seen:
    seen.write(os.environ.get("LAUNCH_EXPORT", "not exported to the launcher"))
    seen.write(", HOME kept" if "HOME" in os.environ else ", HOME lost")
os.environ.update(json.load(sys.stdin)["env"])
os.execvp(sys.argv[2], sys.argv[2:])
"#
            .into(),
            seen.to_str().unwrap().into(),
        ],
    };
    let (ctx, policy) = launched_ctx(workspace.path(), Ok(Some(launcher)));

    let (first, _) = run(
        &ctx,
        serde_json::json!({"command": "cd sub && export LAUNCH_EXPORT=kept"}),
    )
    .await;
    assert!(!first.is_error, "{}", first.content);
    let (second, _) = run(
        &ctx,
        serde_json::json!({"command": "pwd; echo \"export=$LAUNCH_EXPORT\"; unset HOME"}),
    )
    .await;
    assert!(second.content.contains("/sub\n"), "{}", second.content);
    assert!(second.content.contains("export=kept"), "{}", second.content);
    let (third, _) = run(
        &ctx,
        serde_json::json!({"command": "echo \"home=${HOME-unset}\""}),
    )
    .await;
    assert!(third.content.contains("home=unset"), "{}", third.content);
    assert_eq!(
        std::fs::read_to_string(&seen).unwrap(),
        "not exported to the launcher, HOME kept"
    );

    let offered = policy.offered.lock().unwrap().clone();
    assert_eq!(
        offered[0],
        (
            "cd sub && export LAUNCH_EXPORT=kept".into(),
            workspace.path().to_path_buf()
        )
    );
    assert!(offered[1].1.ends_with("sub"), "{offered:?}");
}

#[cfg(unix)]
#[tokio::test]
async fn a_launch_names_the_folder_a_link_leads_to() {
    use std::os::unix::fs::symlink;

    let (root, outside) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    std::fs::create_dir_all(root.path().join("real/sub")).unwrap();
    symlink(outside.path(), root.path().join("real/link")).unwrap();
    let project = root.path().join("project");
    symlink(root.path().join("real"), &project).unwrap();
    let (ctx, policy) = launched_ctx(&project, Ok(None));
    for command in ["cd sub", "cd ../link", "true"] {
        run(&ctx, serde_json::json!({"command": command})).await;
    }
    let folders = policy.offered.lock().unwrap().clone();
    assert_eq!(folders[0].1, project);
    assert_eq!(folders[1].1, project.join("sub"));
    assert_eq!(folders[2].1, outside.path().canonicalize().unwrap());
}

#[tokio::test]
async fn a_refused_launch_reports_the_reason_and_starts_nothing() {
    let workspace = tempfile::tempdir().unwrap();
    let (ctx, _) = launched_ctx(workspace.path(), Err("commands need approval first".into()));

    let result = ShellTool
        .execute(serde_json::json!({"command": "touch started"}), &ctx)
        .await;

    assert!(result.is_error);
    assert_eq!(
        result.content,
        "Shell launch refused: commands need approval first"
    );
    assert_eq!(result.retry_policy, ToolRetryPolicy::Refused);
    assert!(!workspace.path().join("started").exists());
    assert!(ctx.tool_runtime.retained_terminals().is_empty());
}
