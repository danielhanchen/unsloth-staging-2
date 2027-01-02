// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

use super::ShellTool;
use crate::Tool;
use std::{
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};

const HELPER: &str = "shell::owner_loss_macos_tests::owner";
const ROOT_ENV: &str = "MIMIR_OWNER_LOSS_MACOS";

/// Stands in for Mimir in its own process, so the tests can kill it.
#[test]
fn owner() {
    let Some(root) = std::env::var_os(ROOT_ENV).map(PathBuf::from) else {
        return;
    };
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let ctx = crate::test_support::tool_context(root.clone());
        let command = std::fs::read_to_string(root.join("command")).unwrap();
        let result = ShellTool
            .execute(
                serde_json::json!({"command": command, "timeout_seconds": 100, "yield_time_ms": 500}),
                &ctx,
            )
            .await;
        std::fs::write(root.join("status"), result.metadata.unwrap()["status"].to_string()).unwrap();
        std::future::pending::<()>().await;
    });
}

struct Owner(Child);

impl Drop for Owner {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The folder is also an argument, which `ps` shows for the owner and for each watcher it forked.
fn start(root: &Path, command: &str) -> Owner {
    std::fs::write(root.join("command"), command).unwrap();
    let owner = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", HELPER, "--nocapture", root.to_str().unwrap()])
        .env(ROOT_ENV, root)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let owner = Owner(owner);
    eventually(
        || root.join("status").is_file(),
        "the command did not start",
    );
    owner
}

fn eventually(mut done: impl FnMut() -> bool, problem: &str) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < Duration::from_secs(10), "{problem}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn alive(root: &Path, name: &str) -> bool {
    let pid = std::fs::read_to_string(root.join(name)).unwrap();
    let pid = nix::unistd::Pid::from_raw(pid.trim().parse().unwrap());
    nix::sys::signal::kill(pid, None).is_ok()
}

fn watchers(root: &Path) -> usize {
    let listed = Command::new("ps")
        .args(["-axww", "-o", "command="])
        .output()
        .unwrap();
    String::from_utf8_lossy(&listed.stdout)
        .lines()
        .filter(|line| line.contains(HELPER) && line.contains(root.to_str().unwrap()))
        .count()
        - 1
}

#[test]
fn a_running_command_ends_when_mimir_is_killed() {
    let root = tempfile::tempdir().unwrap();
    let mut owner = start(
        root.path(),
        "echo $$ > shell.pid; sleep 90 & echo $! > child.pid; wait",
    );
    assert!(alive(root.path(), "shell.pid") && alive(root.path(), "child.pid"));
    assert_eq!(watchers(root.path()), 1);
    owner.0.kill().unwrap();
    owner.0.wait().unwrap();
    eventually(
        || !alive(root.path(), "shell.pid") && !alive(root.path(), "child.pid"),
        "the command kept running after Mimir was killed",
    );
}

#[test]
fn a_finished_command_leaves_no_watcher() {
    let root = tempfile::tempdir().unwrap();
    let _owner = start(root.path(), "echo done");
    let status = std::fs::read_to_string(root.path().join("status")).unwrap();
    assert_eq!(status, "\"completed\"");
    eventually(
        || watchers(root.path()) == 0,
        "the watcher outlived its command",
    );
}
