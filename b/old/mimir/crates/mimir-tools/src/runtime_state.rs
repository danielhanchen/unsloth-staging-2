// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::file_context::{FileContextRecord, FileContextSource};

use crate::runtime_observation::{MAX_RUNTIME_OBSERVATIONS, RuntimeObservation};
use crate::{ask_user, file_access, file_context, status_update};
const WORKSPACE_TEXT_LIMIT: usize = 512;
const WORKSPACE_TOOL_NAME_LIMIT: usize = 160;

const WORKSPACE_MUTATION_PATH_LIMIT: usize = 16;
const WORKSPACE_TRUNCATION_MARKER: &str = " ... [truncated] ... ";

#[derive(Debug, Clone, Default)]
pub struct ShellState {
    pub cwd: Option<PathBuf>,
    pub env_vars: HashMap<String, String>,
    pub removed_env_vars: HashSet<String>,
}

#[derive(Clone, Default)]
pub struct ToolRuntimeState {
    pub(crate) web: Arc<crate::web::WebState>,
    status_update: Arc<parking_lot::Mutex<Option<status_update::StatusSnapshot>>>,
    shell_state: Arc<parking_lot::Mutex<ShellState>>,

    shell_execution_sequence: Arc<AtomicU64>,
    shell_state_sequence: Arc<AtomicU64>,
    pub(crate) retained_terminals: Arc<crate::retained_terminal::RetainedTerminalStore>,
    user_requests: ask_user::UserRequests,
    request_origin: RequestOrigin,
    question_epoch: Arc<AtomicU64>,
    file_access: file_access::FileAccess,
    file_context: file_context::FileContextStore,
    runtime_observations: Arc<parking_lot::Mutex<RuntimeObservations>>,
    workspace: Arc<parking_lot::Mutex<mimir_types::WorkspaceRuntimeState>>,
}

fn trim_workspace_facts<T>(facts: &mut Vec<T>) {
    let overflow = facts.len().saturating_sub(mimir_types::MAX_WORKSPACE_FACTS);
    if overflow > 0 {
        facts.drain(..overflow);
    }
}

#[derive(Default)]
struct RuntimeObservations {
    sequence: u64,
    values: Vec<RuntimeObservation>,
}

#[derive(Clone, Default)]
enum RequestOrigin {
    #[default]
    Main,
    Child {
        handle: String,
        attempt: Arc<dyn Fn() -> u32 + Send + Sync>,
    },
}

/// Never keeps the terminal store alive, so dropping the last owner still runs the store's retirement.
#[derive(Clone)]
pub(crate) struct WeakToolRuntimeState {
    retained_terminals: std::sync::Weak<crate::retained_terminal::RetainedTerminalStore>,
    /// Its own `retained_terminals` is an unused empty placeholder.
    rest: ToolRuntimeState,
}

impl WeakToolRuntimeState {
    pub(crate) fn upgrade(&self) -> Option<ToolRuntimeState> {
        Some(ToolRuntimeState {
            retained_terminals: self.retained_terminals.upgrade()?,
            ..self.rest.clone()
        })
    }
}

impl ToolRuntimeState {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn downgrade(&self) -> WeakToolRuntimeState {
        WeakToolRuntimeState {
            retained_terminals: Arc::downgrade(&self.retained_terminals),
            rest: Self {
                retained_terminals: Arc::default(),
                ..self.clone()
            },
        }
    }

    /// Sharing makes reads and writes exclude each other across a parent and its children.
    #[must_use]
    pub fn with_file_access(mut self, file_access: file_access::FileAccess) -> Self {
        self.file_access = file_access;
        self
    }

    #[must_use]
    pub fn with_child_requests(
        mut self,
        requests: ask_user::UserRequests,
        handle: String,
        attempt: Arc<dyn Fn() -> u32 + Send + Sync>,
    ) -> Self {
        self.user_requests = requests;
        self.request_origin = RequestOrigin::Child { handle, attempt };
        self
    }

    #[must_use]
    pub fn file_access(&self) -> &file_access::FileAccess {
        &self.file_access
    }

    #[must_use]
    pub fn workspace_revision(&self) -> u64 {
        self.workspace.lock().revision
    }

    #[must_use]
    pub fn workspace_runtime_state(&self) -> mimir_types::WorkspaceRuntimeState {
        self.workspace.lock().clone()
    }

    pub fn restore_workspace_runtime_state(&self, state: mimir_types::WorkspaceRuntimeState) {
        *self.workspace.lock() = state;
    }

    pub fn record_workspace_mutation(
        &self,
        tool_name: impl Into<String>,
        paths: impl IntoIterator<Item = String>,
    ) -> u64 {
        let paths = paths
            .into_iter()
            .filter(|path| !path.is_empty())
            .map(|path| {
                mimir_types::text::truncate_middle_with_marker(
                    &path,
                    WORKSPACE_TEXT_LIMIT,
                    WORKSPACE_TRUNCATION_MARKER,
                )
            })
            .take(WORKSPACE_MUTATION_PATH_LIMIT)
            .collect::<Vec<_>>();
        if paths.is_empty() {
            return self.workspace_revision();
        }
        let mut workspace = self.workspace.lock();
        workspace.revision = workspace.revision.saturating_add(1);
        let revision = workspace.revision;
        let tool_name = mimir_types::text::truncate_middle_with_marker(
            &tool_name.into(),
            WORKSPACE_TOOL_NAME_LIMIT,
            WORKSPACE_TRUNCATION_MARKER,
        );
        workspace.mutations.push(mimir_types::WorkspaceMutation {
            revision,
            tool_name,
            paths,
        });
        trim_workspace_facts(&mut workspace.mutations);
        revision
    }

    pub fn record_validation(&self, command: impl Into<String>, succeeded: bool) {
        let command = mimir_types::text::truncate_middle_with_marker(
            &command.into(),
            WORKSPACE_TEXT_LIMIT,
            WORKSPACE_TRUNCATION_MARKER,
        );
        let mut workspace = self.workspace.lock();
        let revision = workspace.revision;
        workspace.validations.push(mimir_types::ValidationOutcome {
            revision,
            command,
            succeeded,
        });
        trim_workspace_facts(&mut workspace.validations);
    }

    pub fn record_runtime_observation(&self, mut observation: RuntimeObservation) {
        observation.workspace_revision = self.workspace_revision();
        observation.normalize();
        let shell_session_id = observation.shell_session_id;
        let mut observations = self.runtime_observations.lock();
        if let Some(shell_session_id) = shell_session_id {
            observations
                .values
                .retain(|existing| existing.shell_session_id != Some(shell_session_id));
        }

        observations.sequence = observations.sequence.saturating_add(1);
        observation.sequence = observations.sequence;
        observations.values.push(observation);
        let overflow = observations
            .values
            .len()
            .saturating_sub(MAX_RUNTIME_OBSERVATIONS);
        if overflow > 0 {
            observations.values.drain(..overflow);
        }
    }

    #[must_use]
    pub fn runtime_observations(&self, limit: usize) -> Vec<RuntimeObservation> {
        if limit == 0 {
            return Vec::new();
        }
        let observations = self.runtime_observations.lock();
        let start = observations.values.len().saturating_sub(limit);
        observations.values[start..].to_vec()
    }

    #[must_use]
    pub fn latest_runtime_observation_sequence(&self) -> Option<u64> {
        let sequence = self.runtime_observations.lock().sequence;
        (sequence > 0).then_some(sequence)
    }

    pub fn clear_runtime_observations_through(&self, sequence: u64) {
        self.runtime_observations
            .lock()
            .values
            .retain(|observation| observation.sequence > sequence);
    }

    pub fn clear_runtime_observations(&self) {
        let mut observations = self.runtime_observations.lock();
        observations.values.clear();
        observations.sequence = 0;
    }

    pub fn begin_ask_user(
        &self,
        questions: Vec<ask_user::AskUserQuestion>,
    ) -> ask_user::AskUserWait {
        self.begin_user_request(questions, None)
    }

    pub fn begin_tool_approval(
        &self,
        questions: Vec<ask_user::AskUserQuestion>,
        approval: ask_user::ToolApprovalDetails,
    ) -> ask_user::AskUserWait {
        self.begin_user_request(questions, Some(approval))
    }

    fn begin_user_request(
        &self,
        questions: Vec<ask_user::AskUserQuestion>,
        approval: Option<ask_user::ToolApprovalDetails>,
    ) -> ask_user::AskUserWait {
        let source = match &self.request_origin {
            RequestOrigin::Main => ask_user::SessionAgent::Main,
            RequestOrigin::Child { handle, attempt } => ask_user::SessionAgent::Child {
                handle: handle.clone(),
                attempt: attempt(),
            },
        };
        self.question_epoch.fetch_add(1, Ordering::SeqCst);
        self.user_requests.begin(source, questions, approval)
    }

    /// A subagent's retained processes end when its attempt does.
    pub(crate) const fn is_child(&self) -> bool {
        matches!(self.request_origin, RequestOrigin::Child { .. })
    }

    #[must_use]
    pub fn user_requests(&self) -> &ask_user::UserRequests {
        &self.user_requests
    }

    #[must_use]
    pub fn has_pending_user_request(&self) -> bool {
        self.user_requests
            .any_from(|source| match (&self.request_origin, source) {
                (RequestOrigin::Main, ask_user::SessionAgent::Main) => true,
                (
                    RequestOrigin::Child { handle, .. },
                    ask_user::SessionAgent::Child { handle: asked, .. },
                ) => handle == asked,
                _ => false,
            })
    }

    #[must_use]
    pub fn question_epoch(&self) -> u64 {
        self.question_epoch.load(Ordering::SeqCst)
    }

    pub fn set_status_update(&self, snapshot: status_update::StatusSnapshot) {
        *self.status_update.lock() = Some(snapshot);
    }

    #[must_use]
    pub fn get_status_update(&self) -> Option<status_update::StatusSnapshot> {
        self.status_update.lock().clone()
    }

    pub fn clear_status_update(&self) {
        *self.status_update.lock() = None;
    }

    pub fn record_file_context(&self, path: &Path, content: &str, source: FileContextSource) {
        self.file_context.record_content(path, content, source);
    }

    /// Marks an in-flight file write as Mimir-owned for watcher reconciliation.
    #[must_use]
    pub fn begin_mimir_file_write(&self, path: &Path) -> file_context::MimirFileWriteGuard {
        self.file_context.begin_mimir_write(path)
    }

    pub(crate) fn observed_file_content(
        &self,
        path: &Path,
        content_fingerprint: &str,
    ) -> file_context::ObservedContent {
        self.file_context.observed(path, content_fingerprint)
    }

    pub fn record_file_context_fingerprint(
        &self,
        path: &Path,
        content_fingerprint: String,
        source: FileContextSource,
    ) {
        self.file_context
            .record_fingerprint(path, content_fingerprint, source, false);
    }

    pub fn restore_file_contexts(&self, records: impl IntoIterator<Item = FileContextRecord>) {
        self.file_context.restore(records);
    }

    pub fn refresh_file_context_staleness(&self) -> Vec<PathBuf> {
        self.file_context.refresh_stale_files()
    }

    #[must_use]
    pub fn file_context_snapshot(&self) -> Vec<FileContextRecord> {
        self.file_context.snapshot()
    }

    #[must_use]
    pub fn drain_file_context_records(&self) -> Vec<FileContextRecord> {
        self.file_context.drain_pending()
    }

    pub fn requeue_file_context_records(&self, records: Vec<FileContextRecord>) {
        self.file_context.requeue_pending_front(records);
    }

    #[must_use]
    pub fn stale_file_context_paths(&self) -> Vec<PathBuf> {
        self.file_context.stale_paths()
    }

    #[must_use]
    pub fn shell_state(&self) -> Arc<parking_lot::Mutex<ShellState>> {
        Arc::clone(&self.shell_state)
    }

    #[must_use]
    pub fn begin_shell_execution(&self) -> (u64, ShellState) {
        let sequence = self
            .shell_execution_sequence
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        (sequence, self.shell_state.lock().clone())
    }

    /// Applies a completed shell state unless a later-launched command already won.
    pub fn persist_shell_state_if_latest(&self, sequence: u64, state: ShellState) -> bool {
        let mut shell_state = self.shell_state.lock();
        if self.shell_state_sequence.load(Ordering::Acquire) > sequence {
            return false;
        }
        self.shell_state_sequence.store(sequence, Ordering::Release);
        *shell_state = state;
        true
    }

    #[must_use]
    pub fn shell_state_snapshot(&self) -> ShellState {
        self.shell_state.lock().clone()
    }

    /// Supervisors still running are stopped but not awaited; use `settle_shell` to await them.
    pub fn clear_shell_state(&self) {
        drop(self.reset_shell_state());
    }

    /// Awaits every launch's supervisor, so nothing a launch owns outlives settlement.
    pub async fn settle_shell(&self) {
        self.terminate_shell_processes().await;
        for supervisor in self.reset_shell_state() {
            let _ = supervisor.await;
        }
    }

    fn reset_shell_state(&self) -> Vec<tokio::task::JoinHandle<()>> {
        let mut shell_state = self.shell_state.lock();
        // Fences out older commands, so a late completion cannot persist its state.
        let fence = self
            .shell_execution_sequence
            .fetch_add(1, Ordering::AcqRel)
            .saturating_add(1);
        self.shell_state_sequence.store(fence, Ordering::Release);
        *shell_state = ShellState::default();
        drop(shell_state);
        self.clear_retained_terminals()
    }
}
pub(crate) fn unix_time_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| {
            u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
        })
}
