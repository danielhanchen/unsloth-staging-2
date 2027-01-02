// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{path::PathBuf, process::Command, time::Duration};

use mimir_memory::SessionLease;

const HOLD: &str = "MIMIR_TEST_HOLD_SESSION_LEASE";

#[test]
fn hold_lease_until_killed() {
    let Some(dir) = std::env::var_os(HOLD).map(PathBuf::from) else {
        return;
    };
    let _lease = SessionLease::try_acquire(&dir, "session-a")
        .unwrap()
        .expect("the parent left the lease free");
    std::fs::write(dir.join("held"), "").unwrap();
    std::thread::sleep(Duration::from_secs(120));
}

#[test]
fn another_process_excludes_this_one_until_it_crashes() {
    let temp = tempfile::tempdir().unwrap();
    let journal = temp.path().join("session-a.jsonl");
    std::fs::write(&journal, "saved\n").unwrap();
    let mut holder = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "hold_lease_until_killed", "--nocapture"])
        .env(HOLD, temp.path())
        .stdout(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while !temp.path().join("held").exists() {
        assert!(
            std::time::Instant::now() < deadline,
            "the holder never started"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        SessionLease::try_acquire(temp.path(), "session-a")
            .unwrap()
            .is_none(),
        "another process owns the conversation"
    );
    holder.kill().unwrap();
    holder.wait().unwrap();
    assert!(
        SessionLease::try_acquire(temp.path(), "session-a")
            .unwrap()
            .is_some(),
        "the OS releases a crashed owner's lease"
    );
    assert_eq!(std::fs::read_to_string(&journal).unwrap(), "saved\n");
}
