// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::ShellTool;
use crate::{Tool, ToolContext, ToolRuntimeState};
use nix::libc;
use std::{
    path::PathBuf,
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};

const HELPER: &str = "shell::owner_loss_tests::owner_loss_helper";
const ROOT_ENV: &str = "MIMIR_OWNER_LOSS_FIXTURE";

// The subreaper flag is process-wide: a concurrent fixture restoring it can orphan another's stopped group.
static SUBREAPER_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

#[test]
fn owner_loss_helper() {
    let Some(root) = std::env::var_os(ROOT_ENV) else {
        return;
    };
    let root = PathBuf::from(root);
    let command = std::fs::read_to_string(root.join("command")).unwrap();
    std::fs::write(root.join("owner.pid"), std::process::id().to_string()).unwrap();
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let context = ToolContext {
            working_dir: root.clone(),
            session_id: "owner-loss-fixture".into(),
            cancel_token: tokio_util::sync::CancellationToken::new(),
            tool_call_id: None,
            invocation_id: None,
            session_mode: mimir_types::SessionMode::Build,
            invocation_deadline: None,
            tool_runtime: ToolRuntimeState::new(),
            extensions: crate::Extensions::default(),
        };
        let result = ShellTool
            .execute(
                serde_json::json!({
                    "command": command, "timeout_seconds": std::fs::read_to_string(root.join("timeout-seconds"))
                        .ok().and_then(|value| value.parse::<u64>().ok()).unwrap_or(180),
                    "yield_time_ms": std::fs::read_to_string(root.join("yield-ms"))
                        .ok().and_then(|value| value.parse::<u64>().ok()).unwrap_or(250)
                }),
                &context,
            )
            .await;
        assert!(!result.is_error, "{}", result.content);
        std::fs::write(root.join("ready"), "ready").unwrap();
        if root.join("terminate-mode").exists() {
            while !root.join("terminate").exists() {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            context.tool_runtime.terminate_shell_processes().await;
            std::fs::write(root.join("settled"), "terminated").unwrap();
        } else if root.join("settlement-mode").exists() || root.join("stopped-timeout-mode").exists() {
            let session = result.metadata.as_ref().unwrap()["sessionId"]
                .as_u64()
                .unwrap();
            let result = ShellTool
                .execute(
                    serde_json::json!({
                        "action": "inspect", "session_id": session, "yield_time_ms": 5_000
                    }),
                    &context,
                )
                .await;
            if root.join("stopped-timeout-mode").exists() {
                let metadata = result.metadata.as_ref().unwrap();
                let outcome = format!(
                    "{} timedOut={}",
                    metadata["status"].as_str().unwrap(),
                    metadata["timedOut"]
                );
                std::fs::write(root.join("settled"), outcome).unwrap();
            } else {
                assert_eq!(result.metadata.as_ref().unwrap()["status"], "completed");
                std::fs::write(root.join("settled"), "completed").unwrap();
            }
        }
        std::future::pending::<()>().await;
    });
}

#[derive(Clone, Debug)]
struct Identity {
    pid: i32,
    start: u64,
    group: i32,
    state: char,
}
fn identity(pid: i32) -> Option<Identity> {
    let text = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let fields: Vec<_> = text.rsplit_once(") ")?.1.split_whitespace().collect();
    Some(Identity {
        pid,
        start: fields.get(19)?.parse().ok()?,
        group: fields.get(2)?.parse().ok()?,
        state: fields.first()?.chars().next()?,
    })
}
fn running(original: &Identity) -> bool {
    identity(original.pid)
        .is_some_and(|now| now.start == original.start && !matches!(now.state, 'Z' | 'X'))
}
fn wait_for(mut predicate: impl FnMut() -> bool, timeout: Duration) -> bool {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if predicate() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    predicate()
}
struct Fixture {
    owner: Child,
    unrelated: Child,
    identities: Vec<Identity>,
    old_subreaper: i32,
    _subreaper_guard: parking_lot::MutexGuard<'static, ()>,
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = self.owner.kill();
        let _ = self.owner.wait();
        for original in &self.identities {
            // Open the pidfd before revalidating identity: kill(pid) can race with PID reuse.
            unsafe {
                let fd = libc::syscall(libc::SYS_pidfd_open, original.pid, 0);
                if let Ok(fd) = libc::c_int::try_from(fd)
                    && fd >= 0
                {
                    if running(original) {
                        libc::syscall(
                            libc::SYS_pidfd_send_signal,
                            fd,
                            libc::SIGKILL,
                            std::ptr::null::<libc::siginfo_t>(),
                            0,
                        );
                    }
                    libc::close(fd);
                }
            }
        }
        let _ = self.unrelated.kill();
        let _ = self.unrelated.wait();
        for original in &self.identities {
            let _ = wait_for(
                || {
                    let mut status = 0;
                    unsafe { libc::waitpid(original.pid, &raw mut status, libc::WNOHANG) != 0 }
                },
                Duration::from_secs(2),
            );
        }
        unsafe {
            libc::prctl(libc::PR_SET_CHILD_SUBREAPER, self.old_subreaper, 0, 0, 0);
        }
    }
}
fn reproduce(command: &str, pid_files: &[&str]) {
    let root = tempfile::tempdir().unwrap();
    std::fs::write(root.path().join("command"), command).unwrap();
    let subreaper_guard = SUBREAPER_LOCK.lock();
    let mut old_subreaper = 0;
    unsafe {
        assert_eq!(
            libc::prctl(
                libc::PR_GET_CHILD_SUBREAPER,
                &raw mut old_subreaper,
                0,
                0,
                0
            ),
            0
        );
        assert_eq!(libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0), 0);
    }
    let owner = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", HELPER, "--nocapture"])
        .env(ROOT_ENV, root.path())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let unrelated = Command::new("sleep").arg("120").spawn().unwrap();
    let mut fixture = Fixture {
        owner,
        unrelated,
        identities: vec![],
        old_subreaper,
        _subreaper_guard: subreaper_guard,
    };
    assert!(
        wait_for(
            || root.path().join("ready").is_file()
                && pid_files
                    .iter()
                    .all(|name| root.path().join(name).is_file()),
            Duration::from_secs(10)
        ),
        "production shell did not acknowledge startup"
    );
    for name in pid_files {
        let pid = std::fs::read_to_string(root.path().join(name))
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        fixture
            .identities
            .push(identity(pid).expect("actual tool process identity"));
    }
    let group = fixture.identities[0].group;
    let leader: i32 = std::fs::read_to_string(root.path().join("root.pid"))
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert_eq!(group, leader, "shell owns a private group");
    if !pid_files.contains(&"root.pid") {
        assert!(
            wait_for(|| identity(leader).is_none(), Duration::from_secs(3)),
            "leader must already be reaped while inherited output remains live"
        );
    }
    assert!(
        fixture
            .identities
            .iter()
            .all(|one| one.group == group && running(one))
    );
    // Only inspect children of the exact fixture tree, never the host process table.
    collect_owned_children(&mut fixture, group);
    let unrelated = identity(i32::try_from(fixture.unrelated.id()).unwrap()).unwrap();
    assert_ne!(unrelated.group, group);
    fixture.owner.kill().unwrap();
    assert!(!fixture.owner.wait().unwrap().success());
    let settled = wait_for(
        || fixture.identities.iter().all(|one| !running(one)),
        Duration::from_secs(3),
    );
    assert!(
        running(&unrelated),
        "owner loss disturbed an unrelated exact process"
    );
    assert!(
        settled,
        "native owner SIGKILL left root/descendant processes running: {:?}",
        fixture
            .identities
            .iter()
            .filter(|one| running(one))
            .collect::<Vec<_>>()
    );
}

#[test]
fn owner_loss_kills_exact_exec_shell_and_spares_unrelated_process() {
    reproduce("echo $$ > root.pid; exec sleep 120", &["root.pid"]);
}
#[test]
fn owner_loss_kills_nested_forked_descendants_and_spares_unrelated_process() {
    reproduce(
        "echo $$ > root.pid; sh -c 'echo $$ > branch.pid; sleep 120 & echo $! > leaf.pid; wait' & wait",
        &["root.pid", "branch.pid", "leaf.pid"],
    );
}

#[test]
fn owner_loss_kills_inherited_pipe_descendant_after_leader_exit() {
    reproduce(
        "echo $$ > root.pid; sleep 120 & echo $! > leaf.pid",
        &["leaf.pid"],
    );
}

fn children(pid: i32, tid: i32) -> Vec<i32> {
    std::fs::read_to_string(format!("/proc/{pid}/task/{tid}/children"))
        .unwrap_or_default()
        .split_whitespace()
        .filter_map(|one| one.parse().ok())
        .collect()
}
fn collect_owned_children(fixture: &mut Fixture, group: i32) {
    let own = unsafe { libc::getpid() };
    let tid = i32::try_from(unsafe { libc::syscall(libc::SYS_gettid) }).unwrap();
    let mut candidates = children(own, own);
    candidates.extend(children(own, tid));
    candidates.extend(
        fixture
            .identities
            .iter()
            .flat_map(|one| children(one.pid, one.pid)),
    );
    for pid in candidates {
        if let Some(one) = identity(pid)
            && one.group == group
            && !fixture.identities.iter().any(|old| old.pid == pid)
        {
            fixture.identities.push(one);
        }
    }
}
fn review_fixture(root: &std::path::Path, command: &str, mode: &str, yield_ms: u64) -> Fixture {
    std::fs::write(root.join("command"), command).unwrap();
    std::fs::write(root.join(mode), "").unwrap();
    std::fs::write(root.join("yield-ms"), yield_ms.to_string()).unwrap();
    let subreaper_guard = SUBREAPER_LOCK.lock();
    let mut old_subreaper = 0;
    unsafe {
        assert_eq!(
            libc::prctl(
                libc::PR_GET_CHILD_SUBREAPER,
                &raw mut old_subreaper,
                0,
                0,
                0
            ),
            0
        );
        assert_eq!(libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0), 0);
    }
    let owner = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", HELPER, "--nocapture"])
        .env(ROOT_ENV, root)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let unrelated = Command::new("sleep").arg("120").spawn().unwrap();
    let mut fixture = Fixture {
        owner,
        unrelated,
        identities: vec![],
        old_subreaper,
        _subreaper_guard: subreaper_guard,
    };
    assert!(
        wait_for(
            || root.join("ready").is_file() && root.join("leaf.pid").is_file(),
            Duration::from_millis(yield_ms + 10_000)
        ),
        "native retained shell startup"
    );
    for name in ["root.pid", "leaf.pid"] {
        let pid = std::fs::read_to_string(root.join(name))
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        fixture.identities.push(identity(pid).unwrap());
    }
    let group = fixture.identities[0].group;
    assert_eq!(group, fixture.identities[0].pid);
    collect_owned_children(&mut fixture, group);
    fixture
}

#[test]
fn review_owner_loss_during_soft_termination_kills_term_resistant_child() {
    let root = tempfile::tempdir().unwrap();
    let script = "echo $$ > root.pid; python3 -c 'import os,signal,time; from pathlib import Path; signal.signal(signal.SIGTERM, lambda *_: Path(\"term.seen\").write_text(\"term\")); Path(\"leaf.pid\").write_text(str(os.getpid())); time.sleep(120)' & wait";
    let mut fixture = review_fixture(root.path(), script, "terminate-mode", 250);
    let unrelated = identity(i32::try_from(fixture.unrelated.id()).unwrap()).unwrap();
    std::fs::write(root.path().join("terminate"), "").unwrap();
    assert!(
        wait_for(
            || root.path().join("term.seen").exists(),
            Duration::from_secs(3)
        ),
        "child must acknowledge the actual soft group signal"
    );
    assert!(
        !root.path().join("settled").exists(),
        "must kill owner within production grace period"
    );
    fixture.owner.kill().unwrap();
    fixture.owner.wait().unwrap();
    let retired = wait_for(
        || fixture.identities.iter().all(|one| !running(one)),
        Duration::from_secs(3),
    );
    assert!(running(&unrelated), "unrelated process must survive");
    assert!(
        retired,
        "owner SIGKILL during soft termination leaked exact identities: {:?}",
        fixture
            .identities
            .iter()
            .filter(|one| running(one))
            .collect::<Vec<_>>()
    );
}

#[test]
fn review_settlement_waits_for_guardian_and_redirected_descendant() {
    let root = tempfile::tempdir().unwrap();
    let fifo = std::ffi::CString::new(
        root.path()
            .join("release.fifo")
            .as_os_str()
            .as_encoded_bytes(),
    )
    .unwrap();
    assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
    let fixture = review_fixture(
        root.path(),
        "echo $$ > root.pid; sleep 120 </dev/null >/dev/null 2>&1 & echo $! > leaf.pid; read -r release < release.fifo",
        "settlement-mode",
        250,
    );
    let guardian = fixture
        .identities
        .iter()
        .find(|one| one.pid != fixture.identities[0].pid && one.pid != fixture.identities[1].pid)
        .expect("exact guardian child")
        .clone();
    assert_eq!(unsafe { libc::kill(guardian.pid, libc::SIGSTOP) }, 0);
    assert!(wait_for(
        || identity(guardian.pid).is_some_and(|one| one.state == 'T'),
        Duration::from_secs(3)
    ));
    std::fs::write(root.path().join("release.fifo"), "release\n").unwrap();
    assert!(
        wait_for(|| !running(&fixture.identities[0]), Duration::from_secs(3)),
        "shell leader must exit before checking guardian-gated settlement"
    );
    let published_early = wait_for(
        || root.path().join("settled").exists(),
        Duration::from_millis(200),
    );
    assert!(
        !published_early,
        "completed was published while exact guardian was stopped and redirected descendant remained alive"
    );
    assert!(
        identity(guardian.pid).is_some_and(|one| one.start == guardian.start && one.state == 'T'),
        "exact guardian must remain stopped until explicitly released"
    );
    assert!(
        running(&fixture.identities[1]),
        "redirected descendant must remain alive until guardian release"
    );
    assert_eq!(unsafe { libc::kill(guardian.pid, libc::SIGCONT) }, 0);
    assert!(
        wait_for(
            || root.path().join("settled").exists(),
            Duration::from_secs(3)
        ),
        "guardian retirement must unblock settlement"
    );
    assert!(
        fixture.identities.iter().all(|one| !running(one)),
        "redirected descendants must be dead at settlement"
    );
    let unrelated = identity(i32::try_from(fixture.unrelated.id()).unwrap()).unwrap();
    assert!(running(&unrelated));
}

#[test]
fn review_cancellation_retires_shell_after_actual_thirty_second_yield() {
    let root = tempfile::tempdir().unwrap();
    let fixture = review_fixture(
        root.path(),
        "echo $$ > root.pid; sleep 120 & echo $! > leaf.pid; wait",
        "terminate-mode",
        30_000,
    );
    assert!(
        fixture.identities.iter().all(running),
        "retained shell must still be running after yield"
    );
    std::fs::write(root.path().join("terminate"), "").unwrap();
    assert!(wait_for(
        || root.path().join("settled").exists(),
        Duration::from_secs(5)
    ));
    assert!(
        fixture.identities.iter().all(|one| !running(one)),
        "retained cancellation published before process retirement"
    );
    let unrelated = identity(i32::try_from(fixture.unrelated.id()).unwrap()).unwrap();
    assert!(running(&unrelated));
}

#[test]
fn review2_stopped_guardian_cannot_outlive_total_timeout() {
    stopped_guardian_retires_within_bound(2, false, "terminated timedOut=true");
}

#[test]
fn stopped_guardian_retirement_is_bounded_under_long_command_lifetime() {
    stopped_guardian_retires_within_bound(86_400, true, "completed timedOut=false");
}

fn stopped_guardian_retires_within_bound(timeout_seconds: u64, release: bool, expected: &str) {
    let root = tempfile::tempdir().unwrap();
    std::fs::write(
        root.path().join("timeout-seconds"),
        timeout_seconds.to_string(),
    )
    .unwrap();
    let fifo = std::ffi::CString::new(
        root.path()
            .join("release.fifo")
            .as_os_str()
            .as_encoded_bytes(),
    )
    .unwrap();
    assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
    let fixture = review_fixture(
        root.path(),
        "echo $$ > root.pid; sleep 120 </dev/null >/dev/null 2>&1 & echo $! > leaf.pid; read -r release < release.fifo",
        "stopped-timeout-mode",
        250,
    );
    let guardian = fixture
        .identities
        .iter()
        .find(|one| one.pid != fixture.identities[0].pid && one.pid != fixture.identities[1].pid)
        .expect("exact guardian")
        .clone();
    assert_eq!(unsafe { libc::kill(guardian.pid, libc::SIGSTOP) }, 0);
    assert!(wait_for(
        || identity(guardian.pid).is_some_and(|one| one.state == 'T'),
        Duration::from_secs(2)
    ));
    if release {
        std::fs::write(root.path().join("release.fifo"), "release\n").unwrap();
    }
    assert!(
        wait_for(
            || root.path().join("settled").exists(),
            Duration::from_secs(4)
        ),
        "total timeout did not cover stopped guardian retirement"
    );
    assert_eq!(
        std::fs::read_to_string(root.path().join("settled")).unwrap(),
        expected
    );
    assert!(
        fixture.identities.iter().all(|one| !running(one)),
        "retirement must retire exact owned group"
    );
    let unrelated = identity(i32::try_from(fixture.unrelated.id()).unwrap()).unwrap();
    assert!(running(&unrelated));
}

#[test]
fn review2_concurrent_settlement_keeps_anchor_until_final_signal() {
    let root = tempfile::tempdir().unwrap();
    std::fs::write(root.path().join("pause-force"), "").unwrap();
    let fixture = review_fixture(
        root.path(),
        "echo $$ > root.pid; sleep 120 & echo $! > leaf.pid; wait",
        "terminate-mode",
        250,
    );
    let guardian = fixture
        .identities
        .iter()
        .find(|one| one.pid != fixture.identities[0].pid && one.pid != fixture.identities[1].pid)
        .expect("exact guardian")
        .clone();
    std::fs::write(root.path().join("terminate"), "").unwrap();
    assert!(wait_for(
        || root.path().join("force-ready").exists(),
        Duration::from_secs(3)
    ));
    assert!(wait_for(
        || !running(&fixture.identities[0]) && !running(&fixture.identities[1]),
        Duration::from_secs(2)
    ));
    let anchor_survived = running(&guardian);
    std::fs::write(root.path().join("allow-force"), "").unwrap();
    assert!(wait_for(
        || root.path().join("settled").exists(),
        Duration::from_secs(3)
    ));
    assert!(fixture.identities.iter().all(|one| !running(one)));
    let unrelated = identity(i32::try_from(fixture.unrelated.id()).unwrap()).unwrap();
    assert!(running(&unrelated));
    assert!(
        anchor_survived,
        "supervisor retired the group anchor while numeric final termination was still pending"
    );
}
