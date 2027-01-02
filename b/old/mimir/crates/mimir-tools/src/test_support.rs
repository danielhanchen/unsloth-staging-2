// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::{Extensions, ToolContext, ToolRuntimeState};
use std::path::PathBuf;

pub(crate) fn tool_context(working_dir: impl Into<PathBuf>) -> ToolContext {
    tool_context_with_session(working_dir, "test")
}

pub(crate) fn tool_context_with_session(
    working_dir: impl Into<PathBuf>,
    session_id: impl Into<String>,
) -> ToolContext {
    ToolContext {
        working_dir: working_dir.into(),
        session_id: session_id.into(),
        cancel_token: tokio_util::sync::CancellationToken::new(),
        tool_call_id: None,
        invocation_id: None,

        session_mode: mimir_types::SessionMode::Build,
        invocation_deadline: None,
        tool_runtime: ToolRuntimeState::new(),
        extensions: Extensions::default(),
    }
}

#[cfg(unix)]
pub(crate) async fn gated_shell() -> (
    tokio::process::Child,
    crate::tool_primitives::process_control::ShellOwnership,
) {
    use tokio::io::{AsyncBufReadExt, BufReader};

    let mut command = tokio::process::Command::new("/bin/sh");
    command
        .args(["-c", "printf 'ready\\n'; read -r release"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true);
    let mut ownership =
        crate::tool_primitives::process_control::configure_shell_command(&mut command)
            .expect("configure gated native shell ownership");
    let mut child = command.spawn().expect("gated native shell");
    drop(command);
    ownership
        .watch(child.id().expect("gated shell PID"))
        .expect("attach gated native shell guardian");
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let mut ready = String::new();
    tokio::time::timeout(
        std::time::Duration::from_secs(5),
        stdout.read_line(&mut ready),
    )
    .await
    .expect("native shell startup deadline")
    .expect("native shell acknowledgement");
    assert_eq!(ready, "ready\n");
    assert!(child.try_wait().unwrap().is_none());
    (child, ownership)
}

/// Pauses the actual force step without replacing any signal.
pub(crate) async fn before_shell_force() {
    let Some(root) = std::env::var_os("MIMIR_OWNER_LOSS_FIXTURE") else {
        return;
    };
    let root = PathBuf::from(root);
    if !root.join("pause-force").exists() {
        return;
    }
    std::fs::write(root.join("force-ready"), "ready").unwrap();
    while !root.join("allow-force").exists() {
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
    }
}
