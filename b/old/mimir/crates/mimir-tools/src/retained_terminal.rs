// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::runtime_observation::{RuntimeObservation, RuntimeObservationKind};

use crate::runtime_state::{ToolRuntimeState, unix_time_millis};
use crate::tool_primitives::process_control;

const MAX_RETAINED_TERMINALS: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetainedTerminalStatus {
    Running,
    Completed,
    Failed,
    Terminated,
}

impl RetainedTerminalStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Terminated => "terminated",
        }
    }

    #[must_use]
    #[expect(
        clippy::should_implement_trait,
        reason = "this existing parsing API returns Option for unrecognized wire values; preserve its public contract"
    )]
    pub fn from_str(value: &str) -> Option<Self> {
        match value {
            "running" => Some(Self::Running),
            "completed" => Some(Self::Completed),
            "failed" => Some(Self::Failed),
            "terminated" => Some(Self::Terminated),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminationReason {
    Completed,
    Failed,
    WaitFailed,
    Timeout,
    CleanupFailed,
    /// The shell call that launched it was cancelled before it returned.
    Cancelled,
    SessionTerminated,
    StoppedByAgent,
    StoppedByUser,
}

impl TerminationReason {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::WaitFailed => "wait_failed",
            Self::Timeout => "timeout",
            Self::CleanupFailed => "cleanup_failed",
            Self::Cancelled => "cancelled",
            Self::SessionTerminated => "session_terminated",
            Self::StoppedByAgent => "stopped_by_agent",
            Self::StoppedByUser => "stopped_by_user",
        }
    }

    pub(crate) const fn for_model(self) -> &'static str {
        match self {
            Self::Completed => "the process exited successfully",
            Self::Failed => "the process exited with a failure status",
            Self::WaitFailed => "its exit status could not be read",
            Self::Timeout => "it ran out of time",
            Self::CleanupFailed => "its processes could not be stopped",
            Self::Cancelled => "the shell call that started it was cancelled",
            Self::SessionTerminated => "its request was cancelled or the session closed",
            Self::StoppedByAgent => "you terminated it",
            Self::StoppedByUser => "the user stopped it",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RetainedShellState {
    pub new_cwd: Option<String>,
    pub env_changed_keys: Vec<String>,
    pub env_removed: Vec<String>,
    /// Background processes of the command were still up and ended with it.
    #[serde(default)]
    pub stopped_background: bool,
}

#[derive(Clone)]
pub(crate) struct RetainedTerminal {
    pub session_id: u32,
    pub launch_id: uuid::Uuid,
    pub started_at_ms: u64,
    #[cfg_attr(
        all(target_os = "linux", not(test)),
        expect(
            dead_code,
            reason = "Linux retires the shell through `retirement`; only unix test fixtures touch `pid` there"
        )
    )]
    pub pid: u32,
    #[cfg_attr(
        not(target_os = "linux"),
        expect(dead_code, reason = "other platforms end the process tree by `pid`")
    )]
    pub retirement: Option<process_control::ShellRetirement>,
    /// Also identifies this launch when session IDs are reused.
    pub drain_lock: Arc<tokio::sync::Mutex<()>>,
    /// Cancelled when stop is requested, to bound output collection if an escaped process still holds the pipes.
    pub stop: tokio_util::sync::CancellationToken,
    /// Accepted request that was current at launch; `None` outside a request.
    pub owner: Option<Arc<str>>,
    pub cwd: String,
    pub command: String,
    pub log_path: PathBuf,
    pub read_offset: u64,
    pub status: RetainedTerminalStatus,
    pub exit_code: Option<i32>,
    pub duration_ms: Option<u64>,
    pub shell_state: RetainedShellState,
    pub termination_reason: Option<TerminationReason>,
    /// The exit a requested stop causes reports this reason, whichever task records the outcome first.
    pub requested_stop: Option<TerminationReason>,
    pub timeout: RetainedTerminalTimeout,
}

impl RetainedTerminal {
    fn same_launch(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.drain_lock, &other.drain_lock)
    }

    pub(crate) async fn terminate(&self) -> std::io::Result<()> {
        self.stop.cancel();
        #[cfg(target_os = "linux")]
        {
            self.retirement
                .as_ref()
                .ok_or_else(|| std::io::Error::other("shell ownership missing"))?
                .terminate()
                .await
        }
        #[cfg(not(target_os = "linux"))]
        {
            process_control::terminate_process_tree(self.pid).await;
            Ok(())
        }
    }

    pub(crate) fn retire(&self) {
        if self.status == RetainedTerminalStatus::Running {
            #[cfg(target_os = "linux")]
            if let Some(retirement) = &self.retirement {
                let _ = retirement.force();
            }
            #[cfg(not(target_os = "linux"))]
            process_control::terminate_process_tree_blocking(self.pid);
        }
        let _ = std::fs::remove_file(&self.log_path);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RetainedTerminalTimeout {
    pub requested_seconds: u64,
    pub granted_ms: u64,
    pub deadline_limited: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetainedTerminalSnapshot {
    pub session_id: u32,
    pub launch_id: uuid::Uuid,
    pub started_at_ms: u64,
    pub cwd: String,
    pub command: String,
    pub status: RetainedTerminalStatus,
    pub exit_code: Option<i32>,
    pub duration_ms: u64,
    pub termination_reason: Option<TerminationReason>,
    /// Presentation (`/ps`, tails) never consumes unread output.
    pub has_unread_output: bool,
}

struct RetainedTerminalEntry {
    terminal: RetainedTerminal,
    output_changed: Arc<tokio::sync::Notify>,
    supervisor: Option<tokio::task::JoinHandle<()>>,
}

#[derive(Default)]
struct RetainedTerminalRegistry {
    entries: Vec<RetainedTerminalEntry>,
    reserved_ids: HashSet<u32>,
    /// Accepted request whose cancellation stops the launches it makes.
    request: Option<Arc<str>>,
    /// Supervisors of removed records that have not finished settling.
    settling: Vec<tokio::task::JoinHandle<()>>,
}

impl RetainedTerminalRegistry {
    fn remove(&mut self, index: usize) -> RetainedTerminal {
        let entry = self.entries.remove(index);
        self.settling.retain(|task| !task.is_finished());
        self.settling
            .extend(entry.supervisor.filter(|task| !task.is_finished()));
        entry.terminal
    }
}

#[derive(Default)]
pub(crate) struct RetainedTerminalStore {
    registry: parking_lot::Mutex<RetainedTerminalRegistry>,
}

impl Drop for RetainedTerminalStore {
    fn drop(&mut self) {
        let registry = self.registry.get_mut();
        for entry in registry.entries.drain(..) {
            entry.terminal.retire();
            if let Some(supervisor) = entry.supervisor {
                supervisor.abort();
            }
        }
        for supervisor in registry.settling.drain(..) {
            supervisor.abort();
        }
    }
}

impl ToolRuntimeState {
    #[must_use]
    pub fn has_unsettled_shell(&self) -> bool {
        let registry = self.retained_terminals.registry.lock();
        !registry.reserved_ids.is_empty()
            || registry.settling.iter().any(|task| !task.is_finished())
            || registry.entries.iter().any(|entry| {
                entry.terminal.status == RetainedTerminalStatus::Running
                    || entry
                        .supervisor
                        .as_ref()
                        .is_some_and(|task| !task.is_finished())
            })
    }
    pub(crate) fn allocate_terminal_session_id(&self) -> Option<u32> {
        use rand::Rng as _;

        let (candidate, removed) = {
            let mut registry = self.retained_terminals.registry.lock();
            let mut removed = Vec::new();
            while registry.entries.len() + registry.reserved_ids.len() >= MAX_RETAINED_TERMINALS {
                let index = registry
                    .entries
                    .iter()
                    .position(|entry| entry.terminal.status != RetainedTerminalStatus::Running)?;
                removed.push(registry.remove(index));
            }
            let candidate = loop {
                let candidate = rand::rng().random_range(1_000..100_000);
                let in_use = registry
                    .entries
                    .iter()
                    .any(|entry| entry.terminal.session_id == candidate);
                if !in_use && registry.reserved_ids.insert(candidate) {
                    break candidate;
                }
            };
            (candidate, removed)
        };
        for terminal in removed {
            terminal.retire();
        }
        Some(candidate)
    }

    pub(crate) fn release_terminal_session_id(&self, session_id: u32) {
        self.retained_terminals
            .registry
            .lock()
            .reserved_ids
            .remove(&session_id);
    }

    /// The tracked record, not the caller's handle, is attributed to the current accepted request.
    pub(crate) fn track_retained_terminal(&self, mut terminal: RetainedTerminal) -> bool {
        let mut registry = self.retained_terminals.registry.lock();
        if !registry.reserved_ids.remove(&terminal.session_id)
            || registry
                .entries
                .iter()
                .any(|entry| entry.terminal.session_id == terminal.session_id)
        {
            return false;
        }
        terminal.owner.clone_from(&registry.request);
        registry.entries.push(RetainedTerminalEntry {
            terminal,
            output_changed: Arc::new(tokio::sync::Notify::new()),
            supervisor: None,
        });
        true
    }

    /// The store settles the supervisor with the launch; an already cleared launch gets it stopped at once.
    pub(crate) fn attach_retained_supervisor(
        &self,
        terminal: &RetainedTerminal,
        supervisor: tokio::task::JoinHandle<()>,
    ) {
        let mut registry = self.retained_terminals.registry.lock();
        match registry
            .entries
            .iter_mut()
            .find(|entry| entry.terminal.same_launch(terminal))
        {
            Some(entry) => entry.supervisor = Some(supervisor),
            None => supervisor.abort(),
        }
    }

    pub(crate) fn terminal_output_signal(
        &self,
        session_id: u32,
    ) -> Option<Arc<tokio::sync::Notify>> {
        self.retained_terminals
            .registry
            .lock()
            .entries
            .iter()
            .find(|entry| entry.terminal.session_id == session_id)
            .map(|entry| Arc::clone(&entry.output_changed))
    }

    /// Refreshes only the launch first admitted, never a reused numeric ID.
    pub(crate) fn retained_terminal_state(
        &self,
        terminal: &RetainedTerminal,
    ) -> Option<RetainedTerminal> {
        self.retained_terminals
            .registry
            .lock()
            .entries
            .iter()
            .find(|entry| entry.terminal.same_launch(terminal))
            .map(|entry| entry.terminal.clone())
    }

    pub(crate) fn notify_terminal_output(&self, session_id: u32) {
        if let Some(signal) = self.terminal_output_signal(session_id) {
            signal.notify_one();
        }
    }

    pub(crate) fn update_retained_terminal_shell_state(
        &self,
        terminal: &RetainedTerminal,
        shell_state: RetainedShellState,
    ) {
        let mut registry = self.retained_terminals.registry.lock();
        let Some(entry) = registry
            .entries
            .iter_mut()
            .find(|entry| entry.terminal.same_launch(terminal))
        else {
            return;
        };
        entry.terminal.shell_state = shell_state;
    }

    /// The first outcome wins; after a requested stop it is that stop's, unless cleanup failed.
    pub(crate) fn finish_retained_terminal(
        &self,
        terminal: &RetainedTerminal,
        status: RetainedTerminalStatus,
        exit_code: Option<i32>,
        duration_ms: u64,
        reason: TerminationReason,
    ) {
        let (signal, command, status) = {
            let mut registry = self.retained_terminals.registry.lock();
            let Some(entry) = registry
                .entries
                .iter_mut()
                .find(|entry| entry.terminal.same_launch(terminal))
            else {
                return;
            };
            if entry.terminal.status != RetainedTerminalStatus::Running {
                return;
            }
            let (status, exit_code, reason) = match entry.terminal.requested_stop {
                Some(requested) if reason != TerminationReason::CleanupFailed => {
                    (RetainedTerminalStatus::Terminated, None, requested)
                }
                _ => (status, exit_code, reason),
            };
            entry.terminal.status = status;
            entry.terminal.exit_code = exit_code;
            entry.terminal.duration_ms = Some(duration_ms);
            entry.terminal.termination_reason = Some(reason);
            (
                Arc::clone(&entry.output_changed),
                entry.terminal.command.clone(),
                status,
            )
        };
        signal.notify_one();

        self.record_runtime_observation(
            RuntimeObservation::new(
                RuntimeObservationKind::Shell,
                "shell",
                format!("shell {}: {command}", status.as_str()),
            )
            .with_error(status != RetainedTerminalStatus::Completed || exit_code != Some(0))
            .with_duration_millis(duration_ms)
            .with_shell_session_id(terminal.session_id),
        );
    }

    pub(crate) fn terminal_output_window(
        &self,
        terminal: &RetainedTerminal,
        log_len: u64,
        max_bytes: u64,
    ) -> Option<(RetainedTerminal, u64, u64)> {
        let registry = self.retained_terminals.registry.lock();
        let terminal = &registry
            .entries
            .iter()
            .find(|entry| entry.terminal.same_launch(terminal))?
            .terminal;
        let start = terminal.read_offset.min(log_len);
        let len = log_len.saturating_sub(start).min(max_bytes);
        Some((terminal.clone(), start, len))
    }

    /// Call exactly once, after a successful drain.
    pub(crate) fn advance_terminal_output(
        &self,
        terminal: &RetainedTerminal,
        expected_start: u64,
        consumed: u64,
    ) -> bool {
        let mut registry = self.retained_terminals.registry.lock();
        let Some(entry) = registry
            .entries
            .iter_mut()
            .find(|entry| entry.terminal.same_launch(terminal))
        else {
            return false;
        };
        if entry.terminal.read_offset != expected_start {
            return false;
        }
        entry.terminal.read_offset = expected_start.saturating_add(consumed);
        true
    }

    pub(crate) fn remove_retained_terminal(
        &self,
        terminal: &RetainedTerminal,
    ) -> Option<RetainedTerminal> {
        let terminal = {
            let mut registry = self.retained_terminals.registry.lock();
            let index = registry
                .entries
                .iter()
                .position(|entry| entry.terminal.same_launch(terminal))?;
            registry.remove(index)
        };
        terminal.retire();
        Some(terminal)
    }

    /// Later launches belong to `request_id` until it settles; those outside any request to the conversation.
    pub fn begin_request_shells(&self, request_id: &str) {
        self.retained_terminals.registry.lock().request = Some(Arc::from(request_id));
    }

    /// A completed request leaves its processes running, and no later request's cancellation selects them.
    pub async fn settle_request_shells(&self, request_id: &str, cancelled: bool) {
        {
            let mut registry = self.retained_terminals.registry.lock();
            if registry.request.as_deref() == Some(request_id) {
                registry.request = None;
            }
        }
        if cancelled {
            self.terminate_matching(|owner| owner == Some(request_id))
                .await;
        }
    }

    /// Outside a request scope, as in a child's own runtime, this stops every unattributed launch.
    pub async fn terminate_request_shells(&self) {
        let request = self.retained_terminals.registry.lock().request.clone();
        self.terminate_matching(|owner| owner == request.as_deref())
            .await;
    }

    pub async fn terminate_shell_processes(&self) {
        self.terminate_matching(|_| true).await;
    }

    async fn terminate_matching(&self, owned: impl Fn(Option<&str>) -> bool) {
        let running = self
            .retained_terminals()
            .into_iter()
            .filter(|terminal| {
                terminal.status == RetainedTerminalStatus::Running
                    && owned(terminal.owner.as_deref())
            })
            .collect::<Vec<_>>();
        let mut terminations = tokio::task::JoinSet::new();
        for terminal in running {
            self.request_stop(&terminal, TerminationReason::SessionTerminated);
            terminations.spawn(async move {
                let cleanup_failed = terminal.terminate().await.is_err();
                (terminal, cleanup_failed)
            });
        }
        while let Some(result) = terminations.join_next().await {
            let Ok((terminal, cleanup_failed)) = result else {
                continue;
            };
            self.finish_retained_terminal(
                &terminal,
                if cleanup_failed {
                    RetainedTerminalStatus::Failed
                } else {
                    RetainedTerminalStatus::Terminated
                },
                None,
                unix_time_millis().saturating_sub(terminal.started_at_ms),
                if cleanup_failed {
                    TerminationReason::CleanupFailed
                } else {
                    TerminationReason::SessionTerminated
                },
            );
        }
    }

    #[must_use]
    pub(crate) fn retained_terminals(&self) -> Vec<RetainedTerminal> {
        self.retained_terminals
            .registry
            .lock()
            .entries
            .iter()
            .map(|entry| entry.terminal.clone())
            .collect()
    }

    #[must_use]
    pub fn retained_terminal_snapshots(&self, limit: usize) -> Vec<RetainedTerminalSnapshot> {
        let now = unix_time_millis();
        let registry = self.retained_terminals.registry.lock();
        registry
            .entries
            .iter()
            .rev()
            .filter(|entry| entry.terminal.status == RetainedTerminalStatus::Running)
            .chain(
                registry
                    .entries
                    .iter()
                    .rev()
                    .filter(|entry| entry.terminal.status != RetainedTerminalStatus::Running),
            )
            .take(limit)
            .map(|entry| {
                let terminal = &entry.terminal;
                let log_len = std::fs::metadata(&terminal.log_path)
                    .map(|metadata| metadata.len())
                    .unwrap_or(0);
                RetainedTerminalSnapshot {
                    session_id: terminal.session_id,
                    launch_id: terminal.launch_id,
                    started_at_ms: terminal.started_at_ms,
                    cwd: terminal.cwd.clone(),
                    command: terminal.command.clone(),
                    status: terminal.status,
                    exit_code: terminal.exit_code,
                    duration_ms: terminal
                        .duration_ms
                        .unwrap_or_else(|| now.saturating_sub(terminal.started_at_ms)),
                    termination_reason: terminal.termination_reason,
                    has_unread_output: log_len > terminal.read_offset,
                }
            })
            .collect()
    }

    /// Opening under the registry lock binds the file to this exact launch, even if its ID or log path is reused.
    pub fn retained_terminal_tail(
        &self,
        launch_id: uuid::Uuid,
        max_bytes: usize,
    ) -> std::io::Result<Option<String>> {
        use std::io::{Read, Seek, SeekFrom};
        let file = {
            let registry = self.retained_terminals.registry.lock();
            let Some(entry) = registry
                .entries
                .iter()
                .find(|entry| entry.terminal.launch_id == launch_id)
            else {
                return Ok(None);
            };
            std::fs::File::open(&entry.terminal.log_path)?
        };
        let mut file = file;
        let end = file.metadata()?.len();
        let start = end.saturating_sub(max_bytes.min(4096) as u64);
        file.seek(SeekFrom::Start(start))?;
        let mut bytes = Vec::new();
        file.take(end - start).read_to_end(&mut bytes)?;
        // A byte-boundary cut may start inside a UTF-8 codepoint.
        let first = bytes
            .iter()
            .position(|byte| byte & 0xc0 != 0x80)
            .unwrap_or(bytes.len());
        let text = String::from_utf8_lossy(&bytes[first..]);
        let mut first = text.len().saturating_sub(max_bytes.min(4096));
        while !text.is_char_boundary(first) {
            first += 1;
        }
        Ok(Some(text[first..].to_string()))
    }

    /// `Some(false)` when it had already ended; `None` when it is not retained.
    pub async fn stop_retained_terminal(
        &self,
        launch_id: uuid::Uuid,
        reason: TerminationReason,
    ) -> std::io::Result<Option<bool>> {
        let Some(terminal) = self
            .retained_terminals
            .registry
            .lock()
            .entries
            .iter()
            .find(|entry| entry.terminal.launch_id == launch_id)
            .map(|entry| entry.terminal.clone())
        else {
            return Ok(None);
        };
        if !self.request_stop(&terminal, reason) {
            return Ok(Some(false));
        }
        terminal.terminate().await?;
        self.finish_retained_terminal(
            &terminal,
            RetainedTerminalStatus::Terminated,
            None,
            unix_time_millis().saturating_sub(terminal.started_at_ms),
            reason,
        );
        Ok(Some(true))
    }

    /// Keeps the first stop's `reason`; every caller that finds it running awaits or retries its termination.
    fn request_stop(&self, terminal: &RetainedTerminal, reason: TerminationReason) -> bool {
        let mut registry = self.retained_terminals.registry.lock();
        registry
            .entries
            .iter_mut()
            .find(|entry| entry.terminal.same_launch(terminal))
            .is_some_and(|entry| {
                let running = entry.terminal.status == RetainedTerminalStatus::Running;
                if running {
                    entry.terminal.requested_stop.get_or_insert(reason);
                }
                running
            })
    }

    #[must_use]
    pub(crate) fn retained_terminal(&self, session_id: u32) -> Option<RetainedTerminal> {
        self.retained_terminals
            .registry
            .lock()
            .entries
            .iter()
            .find(|entry| entry.terminal.session_id == session_id)
            .map(|entry| entry.terminal.clone())
    }

    /// Await the returned handles before reusing the runtime.
    pub(crate) fn clear_retained_terminals(&self) -> Vec<tokio::task::JoinHandle<()>> {
        let (entries, settling) = {
            let mut registry = self.retained_terminals.registry.lock();
            registry.reserved_ids.clear();
            (
                std::mem::take(&mut registry.entries),
                std::mem::take(&mut registry.settling),
            )
        };
        let mut supervisors = settling;
        for supervisor in &supervisors {
            supervisor.abort();
        }
        for entry in entries {
            entry.terminal.retire();
            if let Some(supervisor) = entry.supervisor {
                supervisor.abort();
                supervisors.push(supervisor);
            }
        }
        supervisors
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn completed_terminal(session_id: u32, log_path: PathBuf) -> RetainedTerminal {
        RetainedTerminal {
            session_id,
            launch_id: uuid::Uuid::new_v4(),
            started_at_ms: 0,
            pid: u32::MAX,
            retirement: None,
            drain_lock: Arc::default(),
            stop: tokio_util::sync::CancellationToken::new(),
            owner: None,
            cwd: "/repo".into(),
            command: "completed".into(),
            log_path,
            read_offset: 0,
            status: RetainedTerminalStatus::Completed,
            exit_code: Some(0),
            duration_ms: Some(1),
            shell_state: RetainedShellState::default(),
            termination_reason: Some(TerminationReason::Completed),
            requested_stop: None,
            timeout: RetainedTerminalTimeout {
                requested_seconds: 120,
                granted_ms: 120_000,
                deadline_limited: false,
            },
        }
    }

    #[test]
    fn a_stop_keeps_its_reason_whichever_task_records_the_exit_first() {
        let tempdir = tempfile::tempdir().expect("tempdir");
        for supervisor_first in [true, false] {
            let state = ToolRuntimeState::default();
            let session_id = state.allocate_terminal_session_id().expect("terminal ID");
            let log_path = tempdir.path().join(format!("{supervisor_first}.log"));
            std::fs::write(&log_path, b"").expect("log");
            let running = RetainedTerminal {
                status: RetainedTerminalStatus::Running,
                exit_code: None,
                duration_ms: None,
                termination_reason: None,
                ..completed_terminal(session_id, log_path)
            };
            assert!(state.track_retained_terminal(running.clone()));
            assert!(state.request_stop(&running, TerminationReason::StoppedByUser));
            assert!(state.request_stop(&running, TerminationReason::StoppedByAgent));

            let supervisor = || {
                state.finish_retained_terminal(
                    &running,
                    RetainedTerminalStatus::Failed,
                    Some(143),
                    5,
                    TerminationReason::Failed,
                );
            };
            let stop = || {
                state.finish_retained_terminal(
                    &running,
                    RetainedTerminalStatus::Terminated,
                    None,
                    6,
                    TerminationReason::StoppedByUser,
                );
            };
            if supervisor_first {
                supervisor();
                stop();
            } else {
                stop();
                supervisor();
            }

            let stopped = state
                .retained_terminal(session_id)
                .expect("stopped terminal");
            assert_eq!(stopped.status, RetainedTerminalStatus::Terminated);
            assert_eq!(stopped.exit_code, None);
            assert_eq!(
                stopped.termination_reason,
                Some(TerminationReason::StoppedByUser)
            );
        }
    }

    #[tokio::test]
    async fn presentation_tail_is_bounded_launch_scoped_and_does_not_drain() {
        use crate::Tool;
        let state = ToolRuntimeState::new();
        let logs = tempfile::tempdir().unwrap();
        let session_id = state.allocate_terminal_session_id().unwrap();
        let log = logs.path().join("tail");
        let output = format!("{}recent 🦀 output\n", "old\n".repeat(2000));
        std::fs::write(&log, &output).unwrap();
        let terminal = completed_terminal(session_id, log.clone());
        let launch = terminal.launch_id;
        assert!(state.track_retained_terminal(terminal.clone()));
        for limit in [0, 1, 2, 3, 4, 13, 4096, usize::MAX] {
            let tail = state
                .retained_terminal_tail(launch, limit)
                .unwrap()
                .unwrap();
            assert!(tail.len() <= limit.min(4096));
            assert!(output.ends_with(&tail));
            assert_eq!(state.retained_terminal(session_id).unwrap().read_offset, 0);
            assert!(state.retained_terminal_snapshots(1)[0].has_unread_output);
        }
        let mut ctx = crate::test_support::tool_context(logs.path());
        ctx.tool_runtime = state.clone();
        let inspected = crate::shell::ShellTool
            .execute(
                serde_json::json!({"action": "inspect", "session_id": session_id}),
                &ctx,
            )
            .await;
        assert!(!inspected.is_error);
        assert!(inspected.content.contains(&output));
        let offset = state.retained_terminal(session_id).unwrap().read_offset;
        assert_eq!(offset, output.len() as u64);
        assert!(
            state
                .retained_terminal_tail(launch, 4096)
                .unwrap()
                .unwrap()
                .ends_with("recent 🦀 output\n")
        );
        assert_eq!(
            state.retained_terminal(session_id).unwrap().read_offset,
            offset
        );
        state.remove_retained_terminal(&terminal).unwrap();
        state
            .retained_terminals
            .registry
            .lock()
            .reserved_ids
            .insert(session_id);
        std::fs::write(&log, "successor").unwrap();
        let successor = completed_terminal(session_id, log);
        assert_ne!(successor.launch_id, launch);
        assert!(state.track_retained_terminal(successor.clone()));
        assert_eq!(state.retained_terminal_tail(launch, 4096).unwrap(), None);
        assert_eq!(
            state
                .retained_terminal_tail(successor.launch_id, 4096)
                .unwrap()
                .as_deref(),
            Some("successor")
        );
        std::fs::write(&successor.log_path, [0xff; 8192]).unwrap();
        for limit in [1, 2, 3, 4096] {
            assert!(
                state
                    .retained_terminal_tail(successor.launch_id, limit)
                    .unwrap()
                    .unwrap()
                    .len()
                    <= limit
            );
            assert_eq!(state.retained_terminal(session_id).unwrap().read_offset, 0);
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn capacity_eviction_removal_and_store_drop_retire_original_launches() {
        let state = ToolRuntimeState::new();
        let logs = tempfile::tempdir().unwrap();
        let mut originals = Vec::new();
        for index in 0..MAX_RETAINED_TERMINALS {
            let id = state.allocate_terminal_session_id().unwrap();
            let log = logs.path().join(index.to_string());
            std::fs::write(&log, "output").unwrap();
            let terminal = completed_terminal(id, log);
            assert!(state.track_retained_terminal(terminal.clone()));
            originals.push(terminal);
        }
        let reserved = state.allocate_terminal_session_id().unwrap();
        assert!(!originals[0].log_path.exists());
        assert!(
            originals[1..]
                .iter()
                .all(|terminal| terminal.log_path.exists())
        );
        state.release_terminal_session_id(reserved);
        let id = originals[0].session_id;
        state
            .retained_terminals
            .registry
            .lock()
            .reserved_ids
            .insert(id);
        let (mut process, ownership) = crate::test_support::gated_shell().await;
        let log = logs.path().join("successor");
        std::fs::write(&log, "successor").unwrap();
        let mut successor = completed_terminal(id, log.clone());
        successor.pid = process.id().unwrap();
        successor.retirement = ownership.retirement();
        successor.status = RetainedTerminalStatus::Running;
        assert!(state.track_retained_terminal(successor.clone()));
        assert!(state.remove_retained_terminal(&originals[0]).is_none());
        assert!(process.try_wait().unwrap().is_none());
        assert!(log.exists());

        state.remove_retained_terminal(&successor).unwrap();
        let exit = tokio::time::timeout(std::time::Duration::from_secs(5), process.wait())
            .await
            .unwrap()
            .unwrap();
        assert!(!exit.success(), "removal must terminate the native launch");
        assert!(!log.exists());
        assert!(state.remove_retained_terminal(&successor).is_none());
        drop(state);
        assert!(originals.iter().all(|terminal| !terminal.log_path.exists()));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn session_cleanup_and_store_drop_terminate_native_processes() {
        let logs = tempfile::tempdir().unwrap();
        for explicit_cleanup in [false, true] {
            let state = ToolRuntimeState::new();
            let session_id = state.allocate_terminal_session_id().unwrap();
            let (mut process, ownership) = crate::test_support::gated_shell().await;
            let log = logs.path().join(session_id.to_string());
            std::fs::write(&log, "retained output").unwrap();
            let mut terminal = completed_terminal(session_id, log.clone());
            terminal.pid = process.id().unwrap();
            terminal.retirement = ownership.retirement();
            terminal.status = RetainedTerminalStatus::Running;
            assert!(state.track_retained_terminal(terminal));
            if explicit_cleanup {
                state.terminate_shell_processes().await;
                let terminal = state.retained_terminal(session_id).unwrap();
                assert_eq!(terminal.status, RetainedTerminalStatus::Terminated);
                assert_eq!(
                    terminal.termination_reason,
                    Some(TerminationReason::SessionTerminated)
                );
                assert!(log.exists(), "explicit cleanup preserves unread output");
            }
            drop(state);
            let exit = tokio::time::timeout(std::time::Duration::from_secs(5), process.wait())
                .await
                .unwrap()
                .unwrap();
            assert!(!exit.success(), "cleanup must terminate the native launch");
            assert!(!log.exists(), "dropping the store removes retained logs");
        }
    }

    #[test]
    fn terminal_ids_are_reserved_until_capacity_or_release() {
        let state = ToolRuntimeState::new();
        let ids = (0..MAX_RETAINED_TERMINALS)
            .map(|_| state.allocate_terminal_session_id().expect("reserved ID"))
            .collect::<HashSet<_>>();
        assert_eq!(ids.len(), MAX_RETAINED_TERMINALS);
        assert!(ids.iter().all(|id| (1_000..100_000).contains(id)));
        assert!(state.allocate_terminal_session_id().is_none());

        let released = *ids.iter().next().unwrap();
        state.release_terminal_session_id(released);
        assert!(state.allocate_terminal_session_id().is_some());
    }

    #[test]
    fn terminal_snapshots_prioritize_live_sessions() {
        let state = ToolRuntimeState::new();
        let tempdir = tempfile::tempdir().expect("terminal logs");
        for index in 0..6 {
            let session_id = state.allocate_terminal_session_id().expect("terminal ID");
            let log_path = tempdir.path().join(format!("completed-{index}.log"));
            std::fs::write(&log_path, []).expect("completed log");
            assert!(state.track_retained_terminal(RetainedTerminal {
                session_id,
                launch_id: uuid::Uuid::new_v4(),
                started_at_ms: index,
                pid: u32::MAX,
                retirement: None,
                drain_lock: Arc::default(),
                stop: tokio_util::sync::CancellationToken::new(),
                owner: None,
                cwd: "/repo".to_string(),
                command: format!("completed {index}"),
                log_path,
                read_offset: 0,
                status: RetainedTerminalStatus::Completed,
                exit_code: Some(0),
                duration_ms: Some(1),
                shell_state: RetainedShellState::default(),
                termination_reason: Some(TerminationReason::Completed),
                requested_stop: None,
                timeout: RetainedTerminalTimeout {
                    requested_seconds: 120,
                    granted_ms: 120_000,
                    deadline_limited: false,
                },
            }));
        }
        let live_id = state
            .allocate_terminal_session_id()
            .expect("live terminal ID");
        let live_log = tempdir.path().join("live.log");
        std::fs::write(&live_log, b"pending").expect("live log");
        assert!(state.track_retained_terminal(RetainedTerminal {
            session_id: live_id,
            launch_id: uuid::Uuid::new_v4(),
            started_at_ms: 99,
            pid: u32::MAX,
            retirement: None,
            drain_lock: Arc::default(),
            stop: tokio_util::sync::CancellationToken::new(),
            owner: None,
            cwd: "/repo".to_string(),
            command: "cargo test --workspace".to_string(),
            log_path: live_log,
            read_offset: 0,
            status: RetainedTerminalStatus::Running,
            exit_code: None,
            duration_ms: None,
            shell_state: RetainedShellState::default(),
            termination_reason: None,
            requested_stop: None,
            timeout: RetainedTerminalTimeout {
                requested_seconds: 120,
                granted_ms: 120_000,
                deadline_limited: false,
            },
        }));

        let snapshots = state.retained_terminal_snapshots(4);
        assert_eq!(snapshots.len(), 4);
        assert_eq!(snapshots[0].session_id, live_id);
        assert_eq!(snapshots[0].status, RetainedTerminalStatus::Running);

        state.finish_retained_terminal(
            &state.retained_terminal(live_id).unwrap(),
            RetainedTerminalStatus::Completed,
            Some(0),
            1,
            TerminationReason::Completed,
        );
    }
}
