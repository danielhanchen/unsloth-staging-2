// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::{BTreeSet, HashMap, VecDeque},
    future::Future,
    num::NonZeroU64,
    pin::Pin,
    sync::{Arc, Mutex, RwLock},
    time::Duration,
};

use mimir_agent::{
    Agent, ExecutionBudgetSource, ExecutionWindow, PromptCommandSubagentCompletion, RunEvent,
    RunInput, RunSkill, SessionEvent,
};

use mimir_agent::profiles::AgentMcpScope;
pub(crate) use mimir_types::SubagentRunStatus;
use mimir_types::{
    DelegationAttemptRecord, DelegationAttemptRef, SessionMode, StopReason,
    SubagentRunPresentation, SubagentStopSource, TaskIntent,
};
use tokio::{
    sync::{mpsc, oneshot, watch},
    time::Instant,
};
use tokio_util::sync::CancellationToken;

use crate::llm::connection::Connection;

use super::assignment::{
    AssignmentLedger, AttemptHandoff, DelegationOperation, DelegationRelations,
};
pub(crate) const DEFAULT_MAX_CONCURRENT: usize = 4;

const MIN_WARM_AGENTS: usize = 8;
const MAX_WARM_AGENTS: usize = 16;

fn warm_agent_limit(max_concurrent: usize) -> usize {
    max_concurrent
        .saturating_mul(2)
        .clamp(MIN_WARM_AGENTS, MAX_WARM_AGENTS)
}

/// Maximum silence tolerated from an otherwise-unbounded child after admission.
pub(crate) const UNBOUNDED_WATCHDOG_TIMEOUT: Duration = Duration::from_mins(30);

pub(crate) const COMPLETION_PREVIEW_CHARS: usize = 4_000;
/// Bounds one hidden follow-up to 16,000 preview characters plus metadata.
pub(crate) const COMPLETION_FOLLOW_UP_MAX_ITEMS: usize = 4;
const CHANGED_FILE_LIMIT: usize = 32;
const COMPLETION_CHANGED_FILE_LIMIT: usize = 8;
const FAILED_OUTPUT_PREVIEW_CHARS: usize = 1_000;
/// Views see streamed text and tool progress changes at most this often.
const STREAMED_ACTIVITY_INTERVAL: Duration = Duration::from_secs(1);

fn resolve_execution_window(
    definition_timeout: Option<NonZeroU64>,
    parent_deadline: Option<mimir_tools::InvocationDeadline>,
) -> Result<Option<ExecutionWindow>, String> {
    let now = Instant::now();
    let parent_deadline = parent_deadline.map(mimir_tools::InvocationDeadline::instant);
    if parent_deadline.is_some_and(|deadline| deadline <= now) {
        return Err(
            "Not enough parent execution time remains to launch a useful subagent".to_string(),
        );
    }
    let definition_deadline =
        definition_timeout.map(|seconds| now + Duration::from_secs(seconds.get()));
    let deadline = match (parent_deadline, definition_deadline) {
        (None, None) => return Ok(None),
        (Some(parent), None) => parent,
        (None, Some(definition)) => definition,
        (Some(parent), Some(definition)) => parent.min(definition),
    };
    ExecutionWindow::ending_at(deadline, ExecutionBudgetSource::SubagentAllocation)
        .map(Some)
        .ok_or_else(|| {
            "Not enough parent execution time remains to launch a useful subagent".to_string()
        })
}

type AgentFuture = Pin<Box<dyn Future<Output = Result<Arc<Agent>, String>> + Send>>;
type AgentBuilder = dyn Fn(SubagentBuildRequest) -> AgentFuture + Send + Sync;
#[cfg(test)]
type LaunchResolver = dyn Fn(SubagentRequest) -> Result<SubagentLaunch, String> + Send + Sync;
type CompletionSink = dyn Fn(SubagentCompletion) + Send + Sync;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct SubagentLaunchOverrides {
    pub model: Option<String>,
    pub reasoning_level: Option<crate::session::ThinkingEffort>,
}

#[derive(Debug, Clone)]
pub(crate) struct SubagentRequest {
    pub agent: String,
    pub launch_overrides: SubagentLaunchOverrides,
    pub attempt: SubagentAttemptRequest,
    pub plan_mode: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct SubagentAttemptRequest {
    pub brief: mimir_types::SubagentBrief,
    pub parent_context: mimir_agent::DelegationContextSnapshot,
    pub description: String,

    pub operation: DelegationOperation,
    pub relations: DelegationRelations,
    pub run_in_background: bool,
    pub parent_invocation_deadline: Option<mimir_tools::InvocationDeadline>,
    pub parent_invocation_id: Option<String>,
}

impl SubagentAttemptRequest {
    pub(crate) fn resolve(
        self,
        definition_timeout: Option<NonZeroU64>,
    ) -> Result<SubagentAttemptInput, String> {
        Ok(SubagentAttemptInput {
            brief: self.brief,
            parent_context: self.parent_context,

            operation: self.operation,
            relations: self.relations,
            handoff: None,
            description: self.description,
            execution_window: resolve_execution_window(
                definition_timeout,
                self.parent_invocation_deadline,
            )?,
            run_in_background: self.run_in_background,
            parent_invocation_id: self.parent_invocation_id,
        })
    }
}

#[derive(Debug, Clone)]
pub(crate) struct SubagentAttemptInput {
    pub brief: mimir_types::SubagentBrief,
    pub parent_context: mimir_agent::DelegationContextSnapshot,
    pub description: String,

    pub operation: DelegationOperation,
    pub relations: DelegationRelations,
    pub handoff: Option<AttemptHandoff>,
    pub execution_window: Option<ExecutionWindow>,
    pub run_in_background: bool,
    pub parent_invocation_id: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct SubagentLaunch {
    pub agent: String,
    pub role: Option<mimir_types::SubagentRole>,
    pub _profile: Option<mimir_agent::profiles::PinnedAgentProfile>,

    pub attempt: SubagentAttemptInput,

    pub role_context: Option<String>,
    pub working_dir: std::path::PathBuf,
    pub role_prompt: String,
    pub mode: SessionMode,
    /// Admission policy pinned with the profile, independent of execution mode.
    pub plan_eligible: bool,
    pub connection: Connection,
    pub effective_tools: Vec<String>,
    pub can_modify_workspace: bool,
    pub mcp_servers: AgentMcpScope,
    pub preloaded_skills: Vec<RunSkill>,
    pub reasoning_level: Option<String>,

    pub definition_timeout: Option<NonZeroU64>,
}

pub(crate) struct SubagentBuildRequest {
    pub run_id: String,
    pub launch: SubagentLaunch,
    /// The run's current attempt; a built agent is kept across continuations.
    pub attempt: Arc<dyn Fn() -> u32 + Send + Sync>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AttemptRefusal {
    AttemptChanged,
    Terminal,
    Finalizing,
}

#[derive(Debug)]
pub(crate) struct AttemptDelivery {
    pub snapshot: SubagentSnapshot,
    pub refused: Option<AttemptRefusal>,
}

/// One child's current attempt, read without claiming its completion.
#[derive(Debug, Clone)]
pub(crate) struct ChildView {
    pub snapshot: SubagentSnapshot,
    pub completion_pending: bool,
    /// `None` for a child restored without its launch.
    pub can_modify_workspace: Option<bool>,
    pub ended_by: Option<ChildEnd>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ChildEnd {
    Stopped(SubagentStopSource),
    Failed(String),
    Deadline,
    Restart,
}

impl ChildEnd {
    /// `None` while the attempt runs, once it completed, and when who stopped it was not saved.
    fn of(attempt: &DelegationAttemptRecord) -> Option<Self> {
        match attempt.status {
            SubagentRunStatus::Queued
            | SubagentRunStatus::Running
            | SubagentRunStatus::Completed => None,
            SubagentRunStatus::Stopped => attempt.stop_requested_by.map(Self::Stopped),
            SubagentRunStatus::Failed => attempt.error.clone().map(Self::Failed),
            SubagentRunStatus::Deadline => Some(Self::Deadline),
            SubagentRunStatus::Interrupted => Some(Self::Restart),
        }
    }
}

/// Every cancellation of an attempt records who asked first.
fn request_stop(
    record: &RunRecord,
    attempt: &mut DelegationAttemptRecord,
    source: SubagentStopSource,
) {
    attempt.stop_requested_by.get_or_insert(source);
    record.cancel.cancel();
}

type ChangeObserver = Arc<dyn Fn(&SubagentRuns, &str) + Send + Sync>;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SubagentSnapshot {
    pub attempt: u32,
    pub id: String,
    pub agent: String,
    pub model: Option<String>,
    pub description: String,
    pub continued: bool,
    pub status: SubagentRunStatus,
    pub background: bool,
    pub parent_invocation_id: Option<String>,
    pub turns: u32,
    pub timeout: Option<Duration>,
    pub remaining: Option<Duration>,
    pub phase: String,
    pub tool_uses: u32,
    pub tokens: u64,
    pub context_percent: f64,
    pub compactions: u32,
    pub elapsed: Duration,
    pub activity: String,
}

impl SubagentSnapshot {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the finite context percentage is rounded and clamped to the u8 range"
    )]
    pub(crate) fn presentation(&self) -> SubagentRunPresentation {
        SubagentRunPresentation {
            attempt: Some(self.attempt),
            agent_id: self.id.clone(),
            agent: self.agent.clone(),
            model: self.model.clone(),
            description: self.description.clone(),
            status: self.status,
            continued: self.continued,
            background: self.background,
            turns: self.turns,
            timeout_ms: self
                .timeout
                .map(|timeout| u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX)),
            remaining_ms: self
                .remaining
                .map(|remaining| u64::try_from(remaining.as_millis()).unwrap_or(u64::MAX)),
            phase: self.phase.clone(),
            tool_uses: self.tool_uses,
            tokens: self.tokens,
            context_percent: (self.tokens > 0)
                .then(|| self.context_percent.round().clamp(0.0, 100.0) as u8),
            compactions: self.compactions,
            elapsed_ms: u64::try_from(self.elapsed.as_millis()).unwrap_or(u64::MAX),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct SubagentOutcome {
    pub snapshot: SubagentSnapshot,
    pub usage: mimir_types::Usage,
    pub result: Option<String>,
    pub error: Option<String>,
    pub changed_files: Vec<String>,
}

#[derive(Default)]
struct Admission {
    completions: Vec<SubagentCompletion>,
    terminalized: Vec<String>,
    started: Vec<(String, u32)>,
}

#[derive(Debug, Clone)]
pub(crate) struct SubagentCompletion {
    pub session_id: String,
    pub run_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SubagentType {
    pub name: String,
    pub description: String,
    pub plan_eligible: bool,
    pub built_in: bool,
    pub source: Option<String>,
    pub effective_tools: Vec<String>,
    pub warning: Option<String>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SubagentRunScope {
    All,
    Background,
}

impl SubagentRunScope {
    const fn includes(self, background: bool) -> bool {
        match self {
            Self::All => true,
            Self::Background => background,
        }
    }
}

#[derive(Clone)]
pub(crate) struct SubagentRuns {
    inner: Arc<SubagentRunsInner>,
}

/// Closes child admission until dropped; owns no mutex guard, so it may be held across awaits.
#[must_use = "keep the guard alive until configuration changes finish"]
#[derive(Debug)]
pub(crate) struct SubagentConfigurationGuard {
    runs: SubagentRuns,
}

impl Drop for SubagentConfigurationGuard {
    fn drop(&mut self) {
        self.runs
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .configuration_guard = false;
    }
}

impl std::fmt::Debug for SubagentRuns {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SubagentRuns")
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
#[derive(Clone, Default)]
pub(crate) struct CleanupBarrier {
    pub(crate) entered: CancellationToken,
    pub(crate) release: CancellationToken,
}

#[cfg(test)]
pub(crate) struct MemoryOwnershipProbe {
    inner: std::sync::Weak<SubagentRunsInner>,
}

#[cfg(test)]
impl MemoryOwnershipProbe {
    pub(crate) fn is_reclaimed(&self) -> bool {
        self.inner.upgrade().is_none()
    }
}

struct SubagentRunsInner {
    state: Mutex<RunsState>,
    #[cfg(test)]
    cleanup_barrier: Mutex<Option<CleanupBarrier>>,
    builder: RwLock<Option<Arc<AgentBuilder>>>,
    catalog: RwLock<CatalogBinding>,
    profiles: mimir_agent::profiles::AgentProfileCatalog,
    completion_sink: Arc<CompletionSink>,
    journal: RwLock<Option<mimir_memory::DelegationStore>>,
    observer: RwLock<Option<ChangeObserver>>,
}

#[derive(Clone)]
enum CatalogBinding {
    Live(Arc<super::runtime::CatalogRuntime>),
    Frozen {
        types: Vec<SubagentType>,
        warnings: Vec<String>,
        #[cfg(test)]
        resolver: Option<Arc<LaunchResolver>>,
    },
}

impl CatalogBinding {
    fn types(&self) -> Vec<SubagentType> {
        match self {
            Self::Live(runtime) => runtime.types(),
            Self::Frozen { types, .. } => types.clone(),
        }
    }

    fn warnings(&self) -> Vec<String> {
        match self {
            Self::Live(runtime) => runtime.warnings(),
            Self::Frozen { warnings, .. } => warnings.clone(),
        }
    }

    fn resolve(&self, request: SubagentRequest) -> Result<SubagentLaunch, String> {
        match self {
            Self::Live(runtime) => runtime.resolve(request),
            Self::Frozen {
                #[cfg(test)]
                resolver,
                ..
            } => {
                #[cfg(test)]
                if let Some(resolver) = resolver {
                    return resolver(request);
                }
                Err("No subagent catalog is connected".to_string())
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SubagentCapacity {
    pub(crate) max_concurrent: usize,
    pub(crate) running: usize,
    pub(crate) queued: usize,
}

struct RunsState {
    inherited_reasoning: Option<crate::session::ThinkingEffort>,
    session_id: String,
    configuration_guard: bool,
    admission_closed: bool,
    activity_epoch: u64,

    next_ordinal: u64,
    max_concurrent: usize,
    running: usize,
    queued: VecDeque<String>,
    pending_completions: BTreeSet<String>,
    user_actions: Vec<mimir_types::UserSubagentAction>,
    records: HashMap<String, RunRecord>,
    // Entries remain until awaited shutdown succeeds, including across timeout or cancellation.
    retiring_agents: Vec<(String, Arc<Agent>)>,

    assignments: AssignmentLedger,
}

struct RunRecord {
    snapshot: StoredSnapshot,

    dependency_results: Vec<super::prompt::DependencyResult>,

    prior_attempt: Option<super::assignment::DelegationAttemptSnapshot>,
    review_target: Option<super::assignment::DelegationAttemptSnapshot>,
    attempt_start_usage: mimir_types::Usage,
    carried_usage: mimir_types::Usage,

    completion_suppressed: bool,
    cache_retired: bool,

    retained: Option<RetainedChild>,
    changes: watch::Sender<()>,
    commands: mpsc::UnboundedSender<RunCommand>,
    cancel: CancellationToken,
    start: Option<oneshot::Sender<Instant>>,
}
struct RetainedChild {
    launch: SubagentLaunch,
    agent: Option<Arc<Agent>>,
}

impl RunRecord {
    fn can_modify_workspace(&self) -> Option<bool> {
        Some(self.retained.as_ref()?.launch.can_modify_workspace)
    }
}

struct StoredSnapshot {
    ordinal: u64,
    model: Option<String>,
    continued: bool,
    background: bool,
    parent_invocation_id: Option<String>,

    goal_owner: Option<mimir_types::GoalId>,
    turns: u32,
    execution_window: Option<ExecutionWindow>,
    remaining_after: Option<Duration>,
    phase: String,
    tool_uses: u32,
    context_percent: f64,
    compactions: u32,
    queued_at: Instant,
    started_at: Option<Instant>,
    finished_after: Option<Duration>,

    finished_at: Option<Instant>,
    activity: String,
    activity_published_at: Option<Instant>,
}

impl StoredSnapshot {
    fn announce_activity(&mut self, previous: &str, event: &SessionEvent) -> bool {
        let streamed = matches!(
            event,
            SessionEvent::Stream(mimir_agent::StreamEvent::TextDelta { .. })
                | SessionEvent::Tool(mimir_agent::ToolEvent::Progress { .. })
        );
        let now = Instant::now();
        let due = !streamed
            || self
                .activity_published_at
                .is_none_or(|at| now.duration_since(at) >= STREAMED_ACTIVITY_INTERVAL);
        let announce = self.activity != previous && due;
        if announce {
            self.activity_published_at = Some(now);
        }
        announce
    }
}

enum RunCommand {
    Steer {
        message: String,
        accepted_at: Instant,
        source: ControlSource,
    },
}

/// The parent learns of each user action at its next model boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ControlSource {
    Parent,
    User,
}

fn user_guidance(message: &str) -> String {
    format!(
        "<user_guidance>\nThe user, not your parent agent, sent you this message:\n{message}\n</user_guidance>"
    )
}

struct RunExecution {
    session_id: String,

    run_id: String,
    launch: SubagentLaunch,

    continuation: bool,
    builder: Arc<AgentBuilder>,
    commands: mpsc::UnboundedReceiver<RunCommand>,
    cancel: CancellationToken,
    start: oneshot::Receiver<Instant>,

    retained_agent: Option<Arc<Agent>>,
}

struct WaitRegistration {
    outcome: Option<SubagentOutcome>,
    changes: watch::Receiver<()>,
}

impl SubagentRuns {
    pub(crate) fn new(
        session_id: impl Into<String>,
        max_concurrent: usize,
        completion_sink: impl Fn(SubagentCompletion) + Send + Sync + 'static,
    ) -> Self {
        Self::with_profiles(
            session_id,
            max_concurrent,
            completion_sink,
            mimir_agent::profiles::AgentProfileCatalog::new(),
        )
    }

    pub(crate) fn with_profiles(
        session_id: impl Into<String>,
        max_concurrent: usize,
        completion_sink: impl Fn(SubagentCompletion) + Send + Sync + 'static,
        profiles: mimir_agent::profiles::AgentProfileCatalog,
    ) -> Self {
        Self {
            inner: Arc::new(SubagentRunsInner {
                state: Mutex::new(RunsState {
                    inherited_reasoning: None,
                    session_id: session_id.into(),
                    configuration_guard: false,
                    admission_closed: false,
                    activity_epoch: 0,

                    next_ordinal: 0,
                    max_concurrent: max_concurrent.max(1),
                    running: 0,
                    queued: VecDeque::new(),
                    pending_completions: BTreeSet::new(),
                    user_actions: Vec::new(),
                    records: HashMap::new(),
                    retiring_agents: Vec::new(),

                    assignments: AssignmentLedger::default(),
                }),
                #[cfg(test)]
                cleanup_barrier: Mutex::new(None),
                builder: RwLock::new(None),
                catalog: RwLock::new(CatalogBinding::Frozen {
                    types: Vec::new(),
                    warnings: Vec::new(),
                    #[cfg(test)]
                    resolver: None,
                }),

                profiles,
                journal: RwLock::new(None),
                observer: RwLock::new(None),

                completion_sink: Arc::new(completion_sink),
            }),
        }
    }

    pub(crate) fn set_inherited_reasoning(&self, effort: crate::session::ThinkingEffort) {
        self.inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .inherited_reasoning = Some(effort);
    }

    pub(crate) fn profiles(&self) -> mimir_agent::profiles::AgentProfileCatalog {
        self.inner.profiles.clone()
    }

    pub(crate) fn set_journal(&self, journal: mimir_memory::DelegationStore) {
        *self
            .inner
            .journal
            .write()
            .expect("subagent journal lock poisoned") = Some(journal);
    }

    pub(crate) fn restore(&self, records: Vec<mimir_types::DelegationAttemptRecord>) {
        let records = records
            .into_iter()
            .map(mimir_types::DelegationAttemptRecord::interrupt_after_restart)
            .collect::<Vec<_>>();
        let mut worker_order = Vec::new();
        let mut latest = HashMap::new();
        for record in &records {
            worker_order.retain(|worker| worker != &record.worker_id);
            worker_order.push(record.worker_id.clone());
            latest.insert(record.worker_id.clone(), record.clone());
        }
        let mut state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        state.assignments.restore(records);
        for worker in worker_order {
            let record = latest
                .remove(&worker)
                .expect("first-seen worker remains in latest recovery map");
            let (commands, _command_rx) = mpsc::unbounded_channel();
            let (changes, _changes_rx) = watch::channel(());
            debug_assert!(record.status.is_terminal());
            let status = record.status;
            let ordinal = state.next_ordinal;
            state.next_ordinal = state.next_ordinal.saturating_add(1);
            let now = Instant::now();
            state.records.insert(
                record.worker_id.clone(),
                RunRecord {
                    snapshot: StoredSnapshot {
                        ordinal,
                        model: None,
                        continued: record.attempt > 1,
                        background: false,
                        parent_invocation_id: None,
                        goal_owner: None,
                        turns: 0,
                        execution_window: None,
                        remaining_after: None,
                        phase: "recovered".to_string(),
                        tool_uses: 0,
                        context_percent: 0.0,
                        compactions: 0,
                        queued_at: now,
                        started_at: Some(now),
                        finished_after: Some(Duration::ZERO),
                        finished_at: Some(now),
                        activity: status.as_str().to_string(),
                        activity_published_at: None,
                    },
                    dependency_results: Vec::new(),
                    prior_attempt: None,
                    review_target: None,
                    attempt_start_usage: mimir_types::Usage::default(),
                    carried_usage: mimir_types::Usage::default(),
                    completion_suppressed: true,
                    cache_retired: true,
                    retained: None,
                    changes,
                    commands,
                    cancel: CancellationToken::new(),
                    start: None,
                },
            );
        }
    }

    fn persist_attempt(&self, run_id: &str) {
        let record = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .assignments
            .durable(run_id);
        if record.is_some() {
            self.notify_change(run_id);
        }
        let journal = self
            .inner
            .journal
            .read()
            .expect("subagent journal lock poisoned")
            .clone();
        if let (Some(record), Some(journal)) = (record, journal) {
            tokio::spawn(async move {
                if let Err(error) = journal.append(&record).await {
                    tracing::warn!(target: "mimir_cli", %error, "failed to persist delegation attempt");
                }
            });
        }
    }

    pub(crate) fn set_builder<F, Fut>(&self, builder: F)
    where
        F: Fn(SubagentBuildRequest) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Arc<Agent>, String>> + Send + 'static,
    {
        let builder = move |launch| -> AgentFuture { Box::pin(builder(launch)) };
        *self
            .inner
            .builder
            .write()
            .expect("subagent builder lock poisoned") = Some(Arc::new(builder));
    }

    /// Call after every accepted run has settled; durable run records remain until the session is dropped.
    pub(crate) async fn retire_session_runtime(&self) -> Result<(), String> {
        self.close_admission();
        let inner = Arc::clone(&self.inner);
        tokio::task::spawn_blocking(move || {
            let builder = inner
                .builder
                .write()
                .expect("subagent builder lock poisoned")
                .take();
            let catalog = {
                let mut binding = inner
                    .catalog
                    .write()
                    .expect("subagent catalog lock poisoned");
                // Do not freeze plugin profiles before their owners finish recovery.
                std::mem::replace(
                    &mut *binding,
                    CatalogBinding::Frozen {
                        types: Vec::new(),
                        warnings: Vec::new(),
                        #[cfg(test)]
                        resolver: None,
                    },
                )
            };
            {
                let mut state = inner.state.lock().expect("subagent state lock poisoned");
                let ids = state.records.keys().cloned().collect::<Vec<_>>();
                for id in ids {
                    state.retire_agent(&id);
                }
            }

            // Native catalogs point back to `inner`; release them outside locks.
            drop((builder, catalog));
        })
        .await
        .map_err(|error| format!("Subagent retirement worker failed: {error}"))?;
        self.settle_retired_agents().await
    }

    async fn settle_retired_agents(&self) -> Result<(), String> {
        // Clone, never take: timeout, panic or cancellation during the await must leave recovery retryable.
        let retiring = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .retiring_agents
            .clone();
        let mut failures = Vec::new();
        for (run_id, agent) in retiring {
            let cleanup = agent.shutdown_for_host(Duration::from_secs(5)).await;
            if cleanup.cleanup_completed() {
                self.inner
                    .state
                    .lock()
                    .expect("subagent state lock poisoned")
                    .retiring_agents
                    .retain(|(_, retained)| !Arc::ptr_eq(retained, &agent));
                // Potentially large histories are still destroyed off the scheduler.
                tokio::task::spawn_blocking(move || drop(agent))
                    .await
                    .map_err(|error| format!("Subagent destruction failed: {error}"))?;
            } else {
                failures.push(format!("{run_id}: {:?}", cleanup.cleanup));
            }
        }
        if failures.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "Subagent retirement incomplete: {}",
                failures.join("; ")
            ))
        }
    }

    #[cfg(test)]
    pub(crate) fn memory_ownership_probe(&self) -> MemoryOwnershipProbe {
        MemoryOwnershipProbe {
            inner: Arc::downgrade(&self.inner),
        }
    }

    #[cfg(test)]
    pub(crate) fn session_runtime_is_retired(&self) -> bool {
        self.inner
            .builder
            .read()
            .expect("subagent builder lock poisoned")
            .is_none()
            && matches!(
                &*self
                    .inner
                    .catalog
                    .read()
                    .expect("subagent catalog lock poisoned"),
                CatalogBinding::Frozen { .. }
            )
            && {
                let state = self
                    .inner
                    .state
                    .lock()
                    .expect("subagent state lock poisoned");
                state.retiring_agents.is_empty()
                    && state.records.values().all(|record| {
                        record
                            .retained
                            .as_ref()
                            .is_none_or(|retained| retained.agent.is_none())
                    })
            }
    }

    pub(super) fn bind_catalog(&self, runtime: Arc<super::runtime::CatalogRuntime>) {
        *self
            .inner
            .catalog
            .write()
            .expect("subagent catalog lock poisoned") = CatalogBinding::Live(runtime);
    }

    #[cfg(test)]
    pub(crate) fn set_types(&self, new_types: Vec<SubagentType>) {
        let mut catalog = self
            .inner
            .catalog
            .write()
            .expect("subagent catalog lock poisoned");
        let CatalogBinding::Frozen { types, .. } = &mut *catalog else {
            panic!("test catalog injection cannot replace a production catalog runtime");
        };
        *types = new_types;
    }

    pub(crate) fn types(&self) -> Vec<SubagentType> {
        self.inner
            .catalog
            .read()
            .expect("subagent catalog lock poisoned")
            .types()
    }

    #[cfg(test)]
    pub(crate) fn shares_runtime_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    pub(crate) fn capacity(&self) -> SubagentCapacity {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        SubagentCapacity {
            max_concurrent: state.max_concurrent,
            running: state.running,
            queued: state.queued.len(),
        }
    }

    pub(crate) fn max_concurrent(&self) -> usize {
        self.inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .max_concurrent
    }

    #[cfg(test)]
    pub(crate) fn set_catalog_warnings(&self, new_warnings: Vec<String>) {
        let mut catalog = self
            .inner
            .catalog
            .write()
            .expect("subagent catalog lock poisoned");
        let CatalogBinding::Frozen { warnings, .. } = &mut *catalog else {
            panic!("test catalog injection cannot replace a production catalog runtime");
        };
        *warnings = new_warnings;
    }

    pub(crate) fn catalog_warnings(&self) -> Vec<String> {
        self.inner
            .catalog
            .read()
            .expect("subagent catalog lock poisoned")
            .warnings()
    }

    /// Commits staged launch bindings without replacing run history.
    pub(crate) fn install_runtime_from(&self, staged: &Self) {
        let reasoning = staged
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .inherited_reasoning;
        if let Some(reasoning) = reasoning {
            self.set_inherited_reasoning(reasoning);
        }
        let builder = staged
            .inner
            .builder
            .read()
            .expect("staged subagent builder lock poisoned")
            .clone();
        let catalog = staged
            .inner
            .catalog
            .read()
            .expect("staged subagent catalog lock poisoned")
            .clone();

        *self
            .inner
            .builder
            .write()
            .expect("subagent builder lock poisoned") = builder;
        let previous = {
            let mut binding = self
                .inner
                .catalog
                .write()
                .expect("subagent catalog lock poisoned");
            std::mem::replace(&mut *binding, catalog)
        };
        drop(previous);
    }

    pub(crate) async fn set_max_concurrent(&self, max_concurrent: usize) -> Result<(), String> {
        if max_concurrent == 0 {
            return Err("Subagent concurrency must be greater than zero".to_string());
        }

        let admission = {
            let mut state = self
                .inner
                .state
                .lock()
                .expect("subagent state lock poisoned");
            state.max_concurrent = max_concurrent;
            state.prune_warm_agents();
            state.admit_queued()
        };
        self.complete_admission(admission);
        self.settle_retired_agents().await
    }

    pub(crate) fn launch_request(
        &self,
        request: SubagentRequest,
    ) -> Result<SubagentSnapshot, String> {
        let catalog = self
            .inner
            .catalog
            .read()
            .expect("subagent catalog lock poisoned")
            .clone();
        self.launch(catalog.resolve(request)?)
    }

    #[cfg(test)]
    pub(crate) fn launch_with_cleanup_barrier(&self, barrier: CleanupBarrier) -> String {
        *self.inner.cleanup_barrier.lock().unwrap() = Some(barrier);
        self.launch(tests::launch("controlled cleanup", true, 30))
            .unwrap()
            .id
    }

    #[expect(
        clippy::too_many_lines,
        reason = "subagent admission keeps allocation, persistence, and task launch in one lifecycle boundary"
    )]
    pub(crate) fn launch(&self, mut launch: SubagentLaunch) -> Result<SubagentSnapshot, String> {
        let builder = self
            .inner
            .builder
            .read()
            .expect("subagent builder lock poisoned")
            .clone()
            .ok_or_else(|| "No subagent runtime is connected".to_string())?;
        let run_id = format!("agent-{:016x}", rand::random::<u64>());
        let (commands, command_rx) = mpsc::unbounded_channel();
        let (start_tx, start_rx) = oneshot::channel();
        let cancel = CancellationToken::new();
        let (changes, _changes_rx) = watch::channel(());
        let (session_id, admission, admitted) = {
            let mut state = self
                .inner
                .state
                .lock()
                .expect("subagent state lock poisoned");
            state.ensure_admission_open()?;
            state.activity_epoch = state.activity_epoch.saturating_add(1);
            let session_id = state.session_id.clone();

            if launch.reasoning_level.is_none() {
                launch.reasoning_level = state
                    .inherited_reasoning
                    .map(|effort| effort.as_str().to_string());
            }
            let ordinal = state.next_ordinal;
            state.next_ordinal = state.next_ordinal.saturating_add(1);

            let handoff = state.assignments.begin(
                &run_id,
                &launch.agent,
                &launch.attempt.description,
                &launch.attempt.brief,
                launch.attempt.operation.clone(),
                launch.attempt.relations.clone(),
            )?;
            launch.attempt.handoff = Some(handoff);

            if let DelegationOperation::Replace { worker } = &launch.attempt.operation {
                state.retire_agent(worker);
            }

            let review_target = state.assignments.review_target(&run_id);
            state.records.insert(
                run_id.clone(),
                RunRecord {
                    snapshot: StoredSnapshot {
                        ordinal,
                        model: Some(launch.connection.display_label()),
                        continued: false,
                        background: launch.attempt.run_in_background,
                        parent_invocation_id: launch.attempt.parent_invocation_id.clone(),
                        goal_owner: goal_owner(&launch.attempt.parent_context.task_intent),
                        turns: 0,
                        execution_window: launch.attempt.execution_window.clone(),
                        remaining_after: None,
                        phase: "queued".to_string(),
                        tool_uses: 0,
                        context_percent: 0.0,
                        compactions: 0,
                        queued_at: Instant::now(),
                        started_at: None,
                        finished_after: None,
                        finished_at: None,
                        activity: "queued".to_string(),
                        activity_published_at: None,
                    },

                    dependency_results: Vec::new(),

                    prior_attempt: None,
                    review_target,
                    attempt_start_usage: mimir_types::Usage::default(),
                    carried_usage: mimir_types::Usage::default(),

                    completion_suppressed: false,
                    cache_retired: false,

                    retained: Some(RetainedChild {
                        launch: launch.clone(),
                        agent: None,
                    }),
                    changes,
                    commands,
                    cancel: cancel.clone(),
                    start: Some(start_tx),
                },
            );
            state.queued.push_back(run_id.clone());
            let admission = state.admit_queued();
            // Bind the receipt before another attempt can replace this record.
            let admitted = state
                .snapshot(&run_id)
                .expect("registered run has durable attempt");
            (session_id, admission, admitted)
        };
        self.persist_attempt(&run_id);
        self.complete_admission(admission);

        let runs = self.clone();
        let task_run_id = run_id.clone();
        tokio::spawn(async move {
            runs.run_one(RunExecution {
                session_id,

                run_id: task_run_id,

                continuation: false,
                launch,
                builder,
                commands: command_rx,
                cancel,
                start: start_rx,

                retained_agent: None,
            })
            .await;
            if let Err(error) = runs.settle_retired_agents().await {
                tracing::warn!(target: "mimir_cli", %error, "subagent retirement remains pending");
            }
        });
        Ok(admitted)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "continuation admission keeps immutable attempt identity and predecessor ownership together"
    )]
    pub(crate) fn continue_handle(
        &self,
        run_id: &str,
        attempt: SubagentAttemptRequest,
    ) -> Result<SubagentSnapshot, String> {
        let mut attempt = attempt;
        let plan_mode = attempt.parent_context.parent_mode == SessionMode::Plan;
        attempt.operation = DelegationOperation::Continue {
            worker: run_id.to_string(),
        };
        let builder = self
            .inner
            .builder
            .read()
            .expect("subagent builder lock poisoned")
            .clone()
            .ok_or_else(|| "No subagent runtime is connected".to_string())?;
        let catalog = self
            .inner
            .catalog
            .read()
            .expect("subagent catalog lock poisoned")
            .clone();
        let (commands, command_rx) = mpsc::unbounded_channel();
        let (start_tx, start_rx) = oneshot::channel();
        let cancel = CancellationToken::new();
        let (session_id, launch, agent, admission, admitted) = {
            let mut state = self
                .inner
                .state
                .lock()
                .expect("subagent state lock poisoned");
            state.ensure_admission_open()?;
            state.activity_epoch = state.activity_epoch.saturating_add(1);
            let session_id = state.session_id.clone();

            let (mut launch, agent, previous_usage) = {
                let (record, current) = state
                    .record(run_id)
                    .ok_or_else(|| format!("Unknown subagent '{run_id}'"))?;
                if !current.status.is_terminal() {
                    return Err(format!(
                        "Subagent '{run_id}' is queued or running; use send_subagent_message to steer it"
                    ));
                }
                let (launch, agent) = if let Some(retained) = record.retained.as_ref() {
                    if plan_mode && !retained.launch.plan_eligible {
                        return Err(format!(
                            "Subagent '{}' is not Plan-eligible and cannot run in Plan Mode",
                            current.agent
                        ));
                    }
                    (
                        retained.launch.clone(),
                        retained.agent.as_ref().map(Arc::clone),
                    )
                } else {
                    let request = SubagentRequest {
                        agent: current.agent.clone(),
                        launch_overrides: SubagentLaunchOverrides::default(),
                        attempt: attempt.clone(),
                        plan_mode,
                    };
                    (
                        catalog.resolve(request).map_err(|error| {
                            if error == "No subagent catalog is connected" {
                                "No subagent catalog is connected for cold continuation".to_string()
                            } else {
                                error
                            }
                        })?,
                        None,
                    )
                };
                (launch, agent, current.usage.clone())
            };
            if launch.reasoning_level.is_none() {
                launch.reasoning_level = state
                    .inherited_reasoning
                    .map(|effort| effort.as_str().to_string());
            }
            launch.mode = if plan_mode {
                SessionMode::Plan
            } else {
                SessionMode::Build
            };
            launch.attempt = attempt.resolve(launch.definition_timeout)?;
            let pending_completion = state.pending_completions.remove(run_id);

            let prior_attempt = agent
                .is_none()
                .then(|| state.assignments.current_snapshot(run_id))
                .flatten();

            let review_target = state.assignments.review_target(run_id);
            let handoff = state.assignments.begin(
                run_id,
                &launch.agent,
                &launch.attempt.description,
                &launch.attempt.brief,
                launch.attempt.operation.clone(),
                launch.attempt.relations.clone(),
            )?;
            launch.attempt.handoff = Some(handoff);
            let record = state
                .records
                .get_mut(run_id)
                .expect("validated subagent remains present while locked");
            record.attempt_start_usage = agent
                .as_ref()
                .map_or_else(mimir_types::Usage::default, |agent| agent.usage());
            if pending_completion {
                record.carried_usage.merge(&previous_usage);
            }
            record.snapshot.continued = true;
            record.snapshot.model = Some(launch.connection.display_label());
            record.snapshot.background = launch.attempt.run_in_background;
            record
                .snapshot
                .parent_invocation_id
                .clone_from(&launch.attempt.parent_invocation_id);
            record.snapshot.goal_owner = goal_owner(&launch.attempt.parent_context.task_intent);
            record.snapshot.turns = 0;
            record
                .snapshot
                .execution_window
                .clone_from(&launch.attempt.execution_window);
            record.snapshot.remaining_after = None;
            record.snapshot.phase = "queued".to_string();
            record.snapshot.tool_uses = 0;
            record.snapshot.context_percent = 0.0;
            record.snapshot.compactions = 0;
            record.snapshot.queued_at = Instant::now();
            record.snapshot.started_at = None;
            record.snapshot.finished_after = None;
            record.snapshot.finished_at = None;
            record.snapshot.activity = "queued".to_string();
            record.dependency_results.clear();
            record.prior_attempt = prior_attempt;
            record.review_target = review_target;
            record.completion_suppressed = false;
            record.cache_retired = false;
            record.changes.send_replace(());
            record.commands = commands;
            record.cancel = cancel.clone();
            record.start = Some(start_tx);
            record.retained = Some(RetainedChild {
                launch: launch.clone(),
                agent: agent.as_ref().map(Arc::clone),
            });
            state.queued.push_back(run_id.to_string());
            let admission = state.admit_queued();
            let admitted = state
                .snapshot(run_id)
                .expect("continued run has durable attempt");
            (session_id, launch, agent, admission, admitted)
        };
        self.persist_attempt(run_id);
        self.complete_admission(admission);

        let runs = self.clone();
        let continued_id = run_id.to_string();
        tokio::spawn(async move {
            runs.run_one(RunExecution {
                session_id,

                run_id: continued_id,
                continuation: true,
                launch,
                builder,
                commands: command_rx,
                cancel,
                start: start_rx,
                retained_agent: agent,
            })
            .await;
            if let Err(error) = runs.settle_retired_agents().await {
                tracing::warn!(target: "mimir_cli", %error, "subagent retirement remains pending");
            }
        });
        Ok(admitted)
    }

    pub(crate) async fn wait(&self, run_id: &str) -> Result<SubagentOutcome, String> {
        loop {
            let mut registration = self.register_wait(run_id)?;
            if let Some(outcome) = registration.outcome {
                return Ok(outcome);
            }
            let _changed = registration.changes.changed().await;
        }
    }

    /// Fences admission and awaits all child cleanup before a request-owned resource may be released.
    pub(crate) async fn settle_protected_request(
        &self,
    ) -> Result<SubagentConfigurationGuard, String> {
        self.stop_all();
        self.wait_for_stopped().await?;
        let guard = {
            let mut state = self
                .inner
                .state
                .lock()
                .expect("subagent state lock poisoned");
            if state.has_active_work() || state.configuration_guard {
                return Err("Native child work has not settled.".into());
            }
            // Recovery also runs after permanent session admission closure.
            state.configuration_guard = true;
            SubagentConfigurationGuard { runs: self.clone() }
        };
        self.settle_retired_agents().await?;
        Ok(guard)
    }

    /// Awaits children already cancelled, without stopping unrelated work.
    pub(crate) async fn wait_for_stopped(&self) -> Result<(), String> {
        let stopped = {
            let state = self
                .inner
                .state
                .lock()
                .expect("subagent state lock poisoned");
            state
                .records
                .iter()
                .filter(|(id, record)| {
                    record.cancel.is_cancelled()
                        && state
                            .assignments
                            .current_attempt(id)
                            .is_some_and(|attempt| !attempt.status.is_terminal())
                })
                .map(|(id, _)| id.clone())
                .collect::<Vec<_>>()
        };
        for id in stopped {
            self.wait(&id).await?;
        }
        Ok(())
    }

    fn register_wait(&self, run_id: &str) -> Result<WaitRegistration, String> {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let (record, attempt) = state
            .record(run_id)
            .ok_or_else(|| format!("Unknown subagent '{run_id}'"))?;
        Ok(WaitRegistration {
            outcome: attempt
                .status
                .is_terminal()
                .then(|| record.outcome(attempt)),
            changes: record.changes.subscribe(),
        })
    }

    pub(crate) fn outcome(&self, run_id: &str) -> Result<Option<SubagentOutcome>, String> {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let attempt = state
            .assignments
            .current_attempt(run_id)
            .ok_or_else(|| format!("Unknown subagent '{run_id}'"))?;
        Ok(attempt.status.is_terminal().then(|| {
            state
                .outcome(run_id)
                .expect("durable attempt has runtime record")
        }))
    }

    /// A terminal attempt never changes again; reading never claims the completion the parent is owed.
    pub(crate) fn attempt_outcome(
        &self,
        run_id: &str,
        attempt: u32,
    ) -> Result<Option<DelegationAttemptRecord>, String> {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let record = state
            .assignments
            .attempt_by_reference(&DelegationAttemptRef {
                worker_id: run_id.to_string(),
                attempt,
            })
            .ok_or_else(|| format!("Subagent '{run_id}' has no attempt {attempt}"))?;
        Ok(record
            .status
            .is_terminal()
            .then(|| DelegationAttemptRecord {
                changed_files: outcome_files(record),
                ..record.clone()
            }))
    }

    pub(crate) fn snapshot(&self, run_id: &str) -> Option<SubagentSnapshot> {
        self.inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .snapshot(run_id)
    }

    pub(crate) fn steer(
        &self,
        run_id: &str,
        attempt: u32,
        message: impl Into<String>,
        source: ControlSource,
    ) -> Result<AttemptDelivery, String> {
        let message = message.into();
        if message.trim().is_empty() {
            return Err("Subagent guidance must not be empty".to_string());
        }
        if attempt == 0 {
            return Err("Subagent attempt must be positive".to_string());
        }
        let mut state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let (record, current) = state
            .record_mut(run_id)
            .ok_or_else(|| format!("Unknown subagent '{run_id}'"))?;
        let action = (source == ControlSource::User).then(|| mimir_types::UserSubagentAction {
            agent_id: run_id.to_string(),
            attempt,
            kind: mimir_types::UserSubagentActionKind::Messaged(message.clone()),
        });
        // Comparing and enqueueing under one lock keeps delayed guidance out of a later attempt.
        let refused = if current.attempt != attempt {
            Some(AttemptRefusal::AttemptChanged)
        } else if current.status.is_terminal() {
            Some(AttemptRefusal::Terminal)
        } else if record
            .snapshot
            .execution_window
            .as_ref()
            .is_some_and(|window| window.remaining().is_zero())
            || record
                .commands
                .send(RunCommand::Steer {
                    message,
                    accepted_at: Instant::now(),
                    source,
                })
                .is_err()
        {
            Some(AttemptRefusal::Finalizing)
        } else {
            record.snapshot.activity = "guidance queued".to_string();
            None
        };
        let snapshot = record.snapshot.snapshot(current);
        if refused.is_none() {
            state.user_actions.extend(action);
        }
        Ok(AttemptDelivery { snapshot, refused })
    }

    /// Continuation replaces the cancel token under this lock, so a delayed stop cannot cancel a newer attempt.
    pub(crate) fn stop(
        &self,
        run_id: &str,
        attempt: u32,
        source: ControlSource,
    ) -> Result<AttemptDelivery, String> {
        if attempt == 0 {
            return Err("Subagent attempt must be positive".to_string());
        }
        let mut state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let (record, current) = state
            .record_mut(run_id)
            .ok_or_else(|| format!("Unknown subagent '{run_id}'"))?;
        let refused = if current.attempt != attempt {
            Some(AttemptRefusal::AttemptChanged)
        } else if current.status.is_terminal() {
            Some(AttemptRefusal::Terminal)
        } else {
            let source = match source {
                ControlSource::Parent => SubagentStopSource::Parent,
                ControlSource::User => SubagentStopSource::User,
            };
            request_stop(record, current, source);
            None
        };
        let snapshot = record.snapshot.snapshot(current);
        if refused.is_none() && source == ControlSource::User {
            state.user_actions.push(mimir_types::UserSubagentAction {
                agent_id: run_id.to_string(),
                attempt,
                kind: mimir_types::UserSubagentActionKind::Stopped,
            });
        }
        Ok(AttemptDelivery { snapshot, refused })
    }

    pub(crate) fn take_user_actions(&self) -> Vec<mimir_types::UserSubagentAction> {
        std::mem::take(
            &mut self
                .inner
                .state
                .lock()
                .expect("subagent state lock poisoned")
                .user_actions,
        )
    }

    /// Reading never claims a pending completion.
    pub(crate) fn children(&self) -> Vec<ChildView> {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let mut children = state
            .records
            .iter()
            .filter_map(|(run_id, record)| {
                let attempt = state.assignments.current_attempt(run_id)?;
                Some((
                    record.snapshot.ordinal,
                    ChildView {
                        snapshot: record.snapshot.snapshot(attempt),
                        completion_pending: state.pending_completions.contains(run_id),
                        can_modify_workspace: record.can_modify_workspace(),
                        ended_by: ChildEnd::of(attempt),
                    },
                ))
            })
            .collect::<Vec<_>>();
        children.sort_by_key(|(ordinal, _)| *ordinal);
        children.into_iter().map(|(_, child)| child).collect()
    }

    /// Each agent's tool runtime owns the child's background terminals.
    pub(crate) fn child_tool_runtimes(&self) -> Vec<(String, u32, mimir_tools::ToolRuntimeState)> {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        state
            .records
            .iter()
            .filter_map(|(run_id, record)| {
                let agent = record.retained.as_ref()?.agent.as_ref()?;
                let attempt = state.assignments.current_attempt(run_id)?.attempt;
                Some((run_id.clone(), attempt, agent.tool_runtime_state()))
            })
            .collect()
    }

    pub(crate) fn child(&self, run_id: &str) -> Option<ChildView> {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let (record, attempt) = state.record(run_id)?;
        Some(ChildView {
            snapshot: record.snapshot.snapshot(attempt),
            completion_pending: state.pending_completions.contains(run_id),
            can_modify_workspace: record.can_modify_workspace(),
            ended_by: ChildEnd::of(attempt),
        })
    }

    /// Calls the observer after the state lock is released; one observer per session.
    pub(crate) fn observe_changes(&self, observer: impl Fn(&Self, &str) + Send + Sync + 'static) {
        *self
            .inner
            .observer
            .write()
            .expect("subagent observer lock poisoned") = Some(Arc::new(observer));
    }

    fn notify_change(&self, run_id: &str) {
        let observer = self
            .inner
            .observer
            .read()
            .expect("subagent observer lock poisoned")
            .clone();
        if let Some(observer) = observer {
            observer(self, run_id);
        }
    }

    pub(crate) fn stop_all(&self) -> usize {
        let mut state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let RunsState {
            records,
            assignments,
            ..
        } = &mut *state;
        let mut stopped = 0;
        for (run_id, record) in records.iter() {
            if let Some(attempt) = assignments.current_attempt_mut(run_id)
                && !attempt.status.is_terminal()
            {
                request_stop(record, attempt, SubagentStopSource::Conversation);
                stopped += 1;
            }
        }
        stopped
    }

    pub(crate) fn incomplete_goal_runs(&self, goal_id: &mimir_types::GoalId) -> Vec<String> {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        state
            .records
            .iter()
            .filter(|(run_id, record)| {
                record.snapshot.goal_owner.as_ref() == Some(goal_id)
                    && state
                        .assignments
                        .current_attempt(run_id)
                        .is_some_and(|attempt| !attempt.status.is_terminal())
            })
            .map(|(run_id, _)| run_id.clone())
            .collect()
    }

    /// Active drivers stay responsible for agents that are still being built.
    pub(crate) async fn settle_goal(&self, goal_id: &mimir_types::GoalId) -> Result<usize, String> {
        let (stopped, withdrawn) = {
            let mut state = self
                .inner
                .state
                .lock()
                .expect("subagent state lock poisoned");
            let owned = state
                .records
                .iter()
                .filter(|(_, record)| record.snapshot.goal_owner.as_ref() == Some(goal_id))
                .map(|(run_id, _)| run_id.clone())
                .collect::<Vec<_>>();
            let mut stopped = 0;
            for run_id in &owned {
                state
                    .records
                    .get_mut(run_id)
                    .expect("goal-owned subagent remains present while locked")
                    .completion_suppressed = true;
                if let Some((record, attempt)) = state.record_mut(run_id)
                    && !attempt.status.is_terminal()
                {
                    request_stop(record, attempt, SubagentStopSource::Goal);
                    stopped += 1;
                }
            }
            for run_id in &owned {
                state.retire_agent(run_id);
            }
            let withdrawn = owned
                .into_iter()
                .filter(|run_id| state.pending_completions.remove(run_id))
                .collect::<Vec<_>>();
            (stopped, withdrawn)
        };
        for run_id in &withdrawn {
            self.notify_change(run_id);
        }
        // A completed child's driver may have exited before withdrawal, so drain here, outside the state lock.
        self.settle_retired_agents().await?;
        Ok(stopped)
    }

    pub(crate) fn live_snapshots(
        &self,
        scope: SubagentRunScope,
        terminal_retention: Duration,
    ) -> Vec<SubagentSnapshot> {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let now = Instant::now();
        let mut snapshots = Vec::new();
        for (run_id, record) in &state.records {
            let Some(attempt) = state.assignments.current_attempt(run_id) else {
                continue;
            };
            let is_terminal = attempt.status.is_terminal();
            let age = record
                .snapshot
                .finished_at
                .map(|finished_at| now.saturating_duration_since(finished_at));
            if scope.includes(record.snapshot.background)
                && (!is_terminal || age.is_some_and(|age| age < terminal_retention))
            {
                snapshots.push((record.snapshot.ordinal, record.snapshot.snapshot(attempt)));
            }
        }
        snapshots.sort_by_key(|(ordinal, _)| *ordinal);
        snapshots
            .into_iter()
            .map(|(_, snapshot)| snapshot)
            .collect()
    }

    pub(crate) fn snapshots(&self) -> Vec<SubagentSnapshot> {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let mut snapshots = state
            .records
            .iter()
            .filter_map(|(run_id, record)| {
                let attempt = state.assignments.current_attempt(run_id)?;
                Some((
                    status_rank(attempt.status),
                    record.snapshot.ordinal,
                    record.snapshot.snapshot(attempt),
                ))
            })
            .collect::<Vec<_>>();
        snapshots.sort_by_key(|(status, ordinal, _)| (*status, *ordinal));
        snapshots
            .into_iter()
            .map(|(_, _, snapshot)| snapshot)
            .collect()
    }

    pub(crate) fn session_worker_presentations(&self) -> Vec<SubagentRunPresentation> {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let mut records = state
            .records
            .iter()
            .filter_map(|(run_id, record)| {
                Some((record, state.assignments.current_attempt(run_id)?))
            })
            .collect::<Vec<_>>();
        records.sort_by_key(|(record, attempt)| {
            (
                attempt.status.is_terminal(),
                std::cmp::Reverse(record.snapshot.finished_at),
                std::cmp::Reverse(record.snapshot.ordinal),
            )
        });
        records
            .into_iter()
            .map(|(record, attempt)| record.snapshot.snapshot(attempt).presentation())
            .collect()
    }

    pub(crate) fn has_background_work(&self) -> bool {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        !state.pending_completions.is_empty()
            || state.records.iter().any(|(run_id, record)| {
                record.snapshot.background
                    && state
                        .assignments
                        .current_attempt(run_id)
                        .is_some_and(|attempt| {
                            matches!(
                                attempt.status,
                                SubagentRunStatus::Queued | SubagentRunStatus::Running
                            )
                        })
            })
    }

    /// Permanent; existing children still require cancellation and an awaited drain.
    pub(crate) fn close_admission(&self) {
        self.inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .admission_closed = true;
    }

    /// Never cancels active work; admission stays closed until the returned guard is dropped.
    pub(crate) fn try_configuration_guard(&self) -> Result<SubagentConfigurationGuard, String> {
        let mut state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        state.ensure_admission_open()?;
        if state.has_active_work() {
            return Err(
                "Subagents must finish before changing extension configuration".to_string(),
            );
        }
        state.configuration_guard = true;
        Ok(SubagentConfigurationGuard { runs: self.clone() })
    }

    pub(crate) fn is_quiescent(&self) -> bool {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        !state.admission_closed
            && !state.configuration_guard
            && !state.has_active_work()
            && state.pending_completions.is_empty()
            && state.retiring_agents.is_empty()
    }
    pub(crate) fn activity_epoch(&self) -> u64 {
        self.inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .activity_epoch
    }
    pub(crate) fn try_retirement_guard(&self) -> Result<SubagentConfigurationGuard, String> {
        let mut state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        state.ensure_admission_open()?;
        if state.has_active_work()
            || !state.pending_completions.is_empty()
            || !state.retiring_agents.is_empty()
        {
            return Err("children or owed completions have not settled".into());
        }
        state.configuration_guard = true;
        Ok(SubagentConfigurationGuard { runs: self.clone() })
    }

    pub(crate) fn has_active_work(&self) -> bool {
        self.inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .has_active_work()
    }

    /// Claim and outcome capture share the state lock, so continuation cannot substitute another attempt.
    pub(crate) fn take_pending_completions(&self) -> Vec<PromptCommandSubagentCompletion> {
        let mut state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let ids = state
            .pending_completions
            .iter()
            .take(COMPLETION_FOLLOW_UP_MAX_ITEMS)
            .cloned()
            .collect::<Vec<_>>();
        let mut completions = Vec::new();
        let mut claimed = Vec::new();
        for id in ids {
            if let Some(outcome) = state.outcome(&id)
                && let Some(completion) = completion_context(&outcome, COMPLETION_PREVIEW_CHARS)
            {
                state.pending_completions.remove(&id);
                state.log_completion_taken(&id, "model_boundary");
                completions.push(completion);
                claimed.push(id);
            }
        }
        drop(state);
        for id in &claimed {
            self.notify_change(id);
        }
        completions
    }

    /// Claims and captures under one lock, since a separate read could see a continued attempt.
    pub(crate) fn claim_completion_context(
        &self,
        run_id: &str,
    ) -> Option<PromptCommandSubagentCompletion> {
        let mut state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        if !state.pending_completions.contains(run_id) {
            return None;
        }
        let completion = completion_context(&state.outcome(run_id)?, COMPLETION_PREVIEW_CHARS)?;
        state.pending_completions.remove(run_id);
        state.log_completion_taken(run_id, "idle_follow_up");
        drop(state);
        self.notify_change(run_id);
        Some(completion)
    }

    pub(crate) fn claim_completion(&self, run_id: &str) -> bool {
        let mut state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let claimed = state.pending_completions.remove(run_id);
        if claimed {
            state.log_completion_taken(run_id, "result_tool");
            drop(state);
            self.notify_change(run_id);
        }
        claimed
    }

    pub(crate) fn pending_completion_count(&self) -> usize {
        self.inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .pending_completions
            .len()
    }

    pub(crate) fn completion_is_pending(&self, run_id: &str) -> bool {
        self.inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .pending_completions
            .contains(run_id)
    }

    #[cfg(test)]
    pub(crate) fn insert_snapshot_for_test(&self, snapshot: SubagentSnapshot) {
        self.insert_snapshot_with_commands_for_test(snapshot, mpsc::unbounded_channel().0);
    }

    #[cfg(test)]
    fn insert_snapshot_with_commands_for_test(
        &self,
        snapshot: SubagentSnapshot,
        commands: mpsc::UnboundedSender<RunCommand>,
    ) {
        let (changes, _changes_rx) = watch::channel(());
        let now = Instant::now();
        let queued_at = now.checked_sub(snapshot.elapsed).unwrap_or(now);
        let mut state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let ordinal = state.next_ordinal;
        state.next_ordinal = state.next_ordinal.saturating_add(1);
        let pending_completion = snapshot.background && snapshot.status.is_terminal();
        let run_id = snapshot.id.clone();
        state
            .assignments
            .insert_test_attempt(DelegationAttemptRecord {
                assignment_id: format!("test-assignment-{run_id}"),
                attempt: snapshot.attempt,
                worker_id: run_id.clone(),
                agent: snapshot.agent.clone(),
                description: snapshot.description.clone(),
                brief: mimir_types::SubagentBrief {
                    objective: snapshot.description.clone(),
                    scope: None,
                    known_findings: Vec::new(),
                    constraints: Vec::new(),
                    acceptance_criteria: Vec::new(),
                    verification: Vec::new(),
                },
                operation: mimir_types::DelegationOperationKind::Launch,
                predecessor: None,
                step: None,
                reviews: None,
                depends_on: Vec::new(),
                status: snapshot.status,
                result: None,
                changed_files: Vec::new(),
                usage: mimir_types::Usage {
                    output_tokens: snapshot.tokens,
                    ..mimir_types::Usage::default()
                },
                error: None,
                stop_requested_by: None,
            });
        state.records.insert(
            run_id.clone(),
            RunRecord {
                snapshot: StoredSnapshot {
                    ordinal,
                    model: snapshot.model,
                    continued: snapshot.continued,
                    background: snapshot.background,
                    parent_invocation_id: snapshot.parent_invocation_id,
                    goal_owner: None,
                    turns: snapshot.turns,
                    execution_window: snapshot.timeout.map(|timeout| {
                        ExecutionWindow::new(timeout, ExecutionBudgetSource::SubagentAllocation)
                    }),
                    remaining_after: snapshot.remaining,
                    phase: snapshot.phase,
                    tool_uses: snapshot.tool_uses,
                    context_percent: snapshot.context_percent,
                    compactions: snapshot.compactions,
                    queued_at,
                    started_at: Some(queued_at),
                    finished_after: snapshot.status.is_terminal().then_some(snapshot.elapsed),
                    finished_at: snapshot.status.is_terminal().then(Instant::now),
                    activity: snapshot.activity,
                    activity_published_at: None,
                },
                dependency_results: Vec::new(),
                prior_attempt: None,
                review_target: None,
                attempt_start_usage: mimir_types::Usage::default(),
                carried_usage: mimir_types::Usage::default(),
                completion_suppressed: false,
                cache_retired: false,
                retained: None,
                changes,
                commands,
                cancel: CancellationToken::new(),
                start: None,
            },
        );
        if pending_completion {
            state.pending_completions.insert(run_id);
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "subagent execution keeps setup, terminal publication, and resource settlement ordered"
    )]
    async fn run_one(&self, execution: RunExecution) {
        let RunExecution {
            session_id,

            run_id,
            mut launch,

            continuation,
            builder,
            mut commands,
            cancel,
            start,
            retained_agent,
        } = execution;
        let semantic_deadline = launch
            .attempt
            .execution_window
            .as_ref()
            .map(ExecutionWindow::deadline);
        let admitted_at = tokio::select! {
            biased;
            () = sleep_until(semantic_deadline) => None,
            result = start => result.ok(),
            () = cancel.cancelled() => None,
        };
        let Some(admitted_at) = admitted_at else {
            if semantic_deadline.is_some_and(|deadline| deadline <= Instant::now()) {
                self.finish_expired(
                    &run_id,
                    launch.attempt.run_in_background,
                    &session_id,
                    "while queued",
                );
            } else {
                self.finish_stopped(&run_id, launch.attempt.run_in_background, &session_id);
            }
            return;
        };

        let (mut supervision_deadline, watchdog) =
            supervision_deadline(semantic_deadline, admitted_at);
        let mut pending_steering = VecDeque::new();
        let role_context = super::roles::role_context(&launch.working_dir, launch.role);
        tokio::pin!(role_context);
        let role_context = loop {
            tokio::select! {
                biased;
                Some(command) = commands.recv() => {
                    self.queue_setup_steering(

                        &run_id,
                        command,
                        &mut pending_steering,
                        watchdog,
                        &mut supervision_deadline,
                    );
                }
                () = tokio::time::sleep_until(supervision_deadline) => {
                    self.finish_limit_reached(

                        &run_id,
                        launch.attempt.run_in_background,
                        &session_id,
                        watchdog,
                        "while loading role context",
                    );
                    return;
                }
                result = &mut role_context => break result,
                () = cancel.cancelled() => {
                    self.finish_stopped(

                        &run_id,
                        launch.attempt.run_in_background,
                        &session_id,
                    );
                    return;
                }
            }
        };
        launch.role_context = match role_context {
            Ok(context) => context,
            Err(error) => {
                self.finish_failed(
                    &run_id,
                    error,
                    launch.attempt.run_in_background,
                    &session_id,
                );
                return;
            }
        };

        self.update(&run_id, |record, _| {
            if let Some(retained) = &mut record.retained {
                retained.launch = launch.clone();
            }
        });

        let agent = if let Some(agent) = retained_agent {
            agent
        } else {
            let attempt = {
                let inner = Arc::downgrade(&self.inner);
                let run_id = run_id.clone();
                move || {
                    inner.upgrade().map_or(0, |inner| {
                        inner
                            .state
                            .lock()
                            .expect("subagent state lock poisoned")
                            .assignments
                            .current_attempt(&run_id)
                            .map_or(0, |attempt| attempt.attempt)
                    })
                }
            };
            let built = builder(SubagentBuildRequest {
                run_id: run_id.clone(),
                launch: launch.clone(),
                attempt: Arc::new(attempt),
            });
            tokio::pin!(built);
            let built = loop {
                tokio::select! {
                    biased;
                    Some(command) = commands.recv() => {
                        self.queue_setup_steering(

                            &run_id,
                            command,
                            &mut pending_steering,
                            watchdog,
                            &mut supervision_deadline,
                        );
                    }
                    () = tokio::time::sleep_until(supervision_deadline) => {
                        self.finish_limit_reached(

                            &run_id,
                            launch.attempt.run_in_background,
                            &session_id,
                            watchdog,
                            "while building",
                        );
                        return;
                    }
                    result = &mut built => break result,
                    () = cancel.cancelled() => {
                        self.finish_stopped(

                            &run_id,
                            launch.attempt.run_in_background,
                            &session_id,
                        );
                        return;
                    }
                }
            };
            match built {
                Ok(agent) => agent,
                Err(error) => {
                    self.finish_failed(
                        &run_id,
                        error,
                        launch.attempt.run_in_background,
                        &session_id,
                    );
                    return;
                }
            }
        };

        {
            let mut state = self
                .inner
                .state
                .lock()
                .expect("subagent state lock poisoned");
            if let Some(record) = state.records.get_mut(&run_id) {
                if let Some(retained) = &mut record.retained {
                    retained.launch = launch.clone();
                    retained.agent = Some(Arc::clone(&agent));
                }
                if record.cache_retired {
                    state.retire_agent(&run_id);
                }
            }
        }

        let result = self
            .drive_agent(
                &run_id,
                &agent,
                &launch,
                continuation,
                &mut commands,
                &cancel,
                supervision_deadline,
                watchdog,
                pending_steering,
            )
            .await;
        let driver_finished = Instant::now();
        // Closing the receiver rejects guidance during cleanup, while the run still has nonterminal status.
        commands.close();
        let attempt_start_usage = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .records
            .get(&run_id)
            .map_or_else(mimir_types::Usage::default, |record| {
                record.attempt_start_usage.clone()
            });
        let mut usage = agent.usage().saturating_difference(&attempt_start_usage);
        self.update(&run_id, |record, attempt| {
            usage.merge(&record.carried_usage);
            record.carried_usage = mimir_types::Usage::default();
            attempt.usage = usage;
        });
        #[cfg(test)]
        {
            let barrier = self.inner.cleanup_barrier.lock().unwrap().take();
            if let Some(barrier) = barrier {
                // Pause the real child driver before its resource cleanup, not after terminal publication.
                barrier.entered.cancel();
                barrier.release.cancelled().await;
            }
        }
        let mut cleanup_failure = None;
        for attempt in 1..=2 {
            let cleanup = agent
                .settle_for_host(std::time::Duration::from_secs(5))
                .await;
            match cleanup.cleanup {
                mimir_agent::HostCleanupStatus::Completed => {
                    cleanup_failure = None;
                    break;
                }
                mimir_agent::HostCleanupStatus::TimedOut if attempt < 2 => {
                    tokio::task::yield_now().await;
                }
                mimir_agent::HostCleanupStatus::TimedOut => {
                    cleanup_failure =
                        Some("Subagent runtime cleanup exceeded two bounded attempts".to_string());
                }
                mimir_agent::HostCleanupStatus::Failed(error) => {
                    cleanup_failure = Some(format!(
                        "Subagent runtime cleanup failed after attempt {attempt}: {error}"
                    ));
                }
            }
        }
        // The result is already final; a stuck cleanup only makes the agent unsafe to reuse.
        if let Some(error) = cleanup_failure {
            tracing::warn!(target: "mimir_cli", %run_id, %error, "subagent runtime cleanup failed");
            self.inner
                .state
                .lock()
                .expect("subagent state lock poisoned")
                .retire_agent(&run_id);
        }
        self.finish_run(&run_id, result, &launch, &session_id);
        tracing::debug!(
            target: "mimir::subagents",
            %session_id,
            %run_id,
            background = launch.attempt.run_in_background,
            settle_ms = driver_finished.elapsed().as_millis(),
            "subagent finished"
        );
    }

    fn finish_run(
        &self,

        run_id: &str,
        result: DriveResult,
        launch: &SubagentLaunch,
        session_id: &str,
    ) {
        match result {
            DriveResult::Completed { output } => {
                self.finish_completed(run_id, output, launch.attempt.run_in_background, session_id);
            }
            DriveResult::Failed(error) => {
                self.finish_failed(run_id, error, launch.attempt.run_in_background, session_id);
            }
            DriveResult::Deadline(error) => {
                self.finish_deadline(run_id, error, launch.attempt.run_in_background, session_id);
            }
            DriveResult::Stopped => {
                self.finish_stopped(run_id, launch.attempt.run_in_background, session_id);
            }
        }
    }

    fn queue_setup_steering(
        &self,

        run_id: &str,
        command: RunCommand,
        pending: &mut VecDeque<RunCommand>,
        watchdog: bool,
        supervision_deadline: &mut Instant,
    ) {
        let RunCommand::Steer { accepted_at, .. } = &command;
        refresh_inactivity_deadline(watchdog, supervision_deadline, *accepted_at);
        pending.push_back(command);
        self.update(run_id, |record, _| {
            record.snapshot.activity = "guidance queued".to_string();
        });
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the child event loop keeps command, cancellation, and completion transitions together"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the orchestration boundary names each service, policy input, and lifecycle authority explicitly"
    )]
    async fn drive_agent(
        &self,

        run_id: &str,
        agent: &Arc<Agent>,
        launch: &SubagentLaunch,

        continuation: bool,
        commands: &mut mpsc::UnboundedReceiver<RunCommand>,
        cancel: &CancellationToken,
        mut supervision_deadline: Instant,
        watchdog: bool,

        mut pending_steering: VecDeque<RunCommand>,
    ) -> DriveResult {
        let task_intent = TaskIntent::Mode { mode: launch.mode };
        let (dependency_results, prior_attempt, review_target) = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .records
            .get(run_id)
            .map(|record| {
                (
                    record.dependency_results.clone(),
                    record.prior_attempt.clone(),
                    record.review_target.clone(),
                )
            })
            .unwrap_or_default();
        let mut context = super::prompt::assemble(
            &launch.attempt.brief,
            &launch.attempt.parent_context,
            launch.attempt.handoff.as_ref(),
            prior_attempt.as_ref(),
            review_target.as_ref(),
            &dependency_results,
        );
        // Sending this guidance after `run_stream` spawns would race the first model call on multithread runtimes.
        while let Ok(command) = commands.try_recv() {
            pending_steering.push_back(command);
        }
        for RunCommand::Steer {
            message,
            accepted_at,
            source,
        } in pending_steering
        {
            refresh_inactivity_deadline(watchdog, &mut supervision_deadline, accepted_at);
            match source {
                ControlSource::Parent => {
                    context.visible_prompt.push_str("\n\n<parent_guidance>\n");
                    context.visible_prompt.push_str(&message);
                    context.visible_prompt.push_str("\n</parent_guidance>");
                }
                ControlSource::User => {
                    context.visible_prompt.push_str("\n\n");
                    context.visible_prompt.push_str(&user_guidance(&message));
                }
            }
        }
        let skills = super::roles::merge_skills(&context.skills, &launch.preloaded_skills);
        let input = if continuation {
            RunInput::continue_task(context.visible_prompt)
        } else {
            RunInput::new(context.visible_prompt)
        }
        .with_task_intent(task_intent)
        .with_references(context.references)
        .with_skills(skills);
        let input = if let Some(window) = &launch.attempt.execution_window {
            input.with_execution_window(window.clone())
        } else {
            input
        };
        let input = if let Some(role_context) = &launch.role_context {
            input.with_subagent_role_context(role_context.clone())
        } else {
            input
        };
        let mut stream = agent.run_stream(input);

        loop {
            tokio::select! {
                biased;
                () = cancel.cancelled() => {
                    stream.control().cancel();
                    return DriveResult::Stopped;
                }
                () = tokio::time::sleep_until(supervision_deadline) => {
                    stream.control().cancel();
                    return if watchdog {
                        DriveResult::Failed(
                            "Subagent stalled after 30 minutes without activity".to_string(),
                        )
                    } else {
                        DriveResult::Deadline(
                            "Subagent execution window reached its deadline".to_string(),
                        )
                    };
                }
                command = commands.recv() => {
                    if let Some(RunCommand::Steer {
                        message,
                        accepted_at,
                        source,
                    }) = command
                    {
                        let message = match source {
                            ControlSource::Parent => message,
                            ControlSource::User => user_guidance(&message),
                        };
                        let _accepted = stream.control().steer(mimir_agent::RunInput::new(message));
                        self.update(run_id, |record, _| {
                            record.snapshot.activity = "guidance queued".to_string();
                        });
                        refresh_inactivity_deadline(
                            watchdog,
                            &mut supervision_deadline,
                            accepted_at,
                        );
                    }
                }
                event = stream.next() => {
                    let Some(event) = event else {
                        return DriveResult::Failed("Subagent stream ended without a result".to_string());
                    };

                    if event_resets_watchdog(&event) {
                        refresh_inactivity_deadline(
                            watchdog,
                            &mut supervision_deadline,
                            Instant::now(),
                        );
                    }
                    self.observe_event(run_id, &event);
                    match event {
                        SessionEvent::Run(RunEvent::Complete(output)) => {

                            if output.stop_reason == StopReason::EndTurn {
                                let result = output.message.display_text();
                                if result.trim().is_empty() {
                                    return DriveResult::Failed(
                                        "Subagent returned an empty final answer".to_string(),
                                    );
                                }
                                if contains_textual_tool_call(&result) {
                                    return DriveResult::Failed(
                                        "Subagent returned textual tool-call markup instead of a final answer"
                                            .to_string(),
                                    );
                                }
                                return DriveResult::Completed { output: result };
                            }
                            if output.stop_reason == StopReason::Deadline {
                                return DriveResult::Deadline(
                                    "Subagent execution window reached its deadline".to_string(),
                                );
                            }

                            let partial = output.message.display_text();
                            let partial = if partial.trim().is_empty()
                                || contains_textual_tool_call(&partial)
                            {
                                String::new()
                            } else {
                                let partial = mimir_types::text::truncate_end_with_marker(
                                    &partial,
                                    FAILED_OUTPUT_PREVIEW_CHARS,
                                    "\n[partial output truncated]",
                                );
                                format!("\nPartial output:\n{partial}")
                            };
                            return DriveResult::Failed(format!(
                                "Subagent ended with {} before returning a final result.{partial}",
                                stop_reason_label(&output.stop_reason)
                            ));
                        }
                        SessionEvent::Run(RunEvent::Error { message: error, .. }) => {
                            return DriveResult::Failed(error);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    fn observe_event(&self, run_id: &str, event: &SessionEvent) {
        let mut publish = false;
        self.update(run_id, |record, attempt| {
            if attempt.status.is_terminal() {
                return;
            }
            let previous = record.snapshot.activity.clone();
            match event {
                SessionEvent::Turn(mimir_agent::TurnEvent::Started { .. }) => {
                    record.snapshot.turns = record.snapshot.turns.saturating_add(1);
                    record.snapshot.activity = "thinking".to_string();
                }
                SessionEvent::Turn(mimir_agent::TurnEvent::ModelRequestStarted { .. }) => {
                    record.snapshot.activity = "waiting for model".to_string();
                }
                SessionEvent::Turn(mimir_agent::TurnEvent::ModelResponseStarted { .. }) => {
                    record.snapshot.activity = "model responding".to_string();
                }
                SessionEvent::Stream(mimir_agent::StreamEvent::TextDelta { text, .. }) => {
                    let text = text.trim();
                    if !text.is_empty() {
                        record.snapshot.activity =
                            mimir_types::text::truncate_end_with_marker(text, 120, "…");
                    }
                }
                SessionEvent::Tool(mimir_agent::ToolEvent::Started { presentation, .. }) => {
                    record.snapshot.tool_uses = record.snapshot.tool_uses.saturating_add(1);
                    record.snapshot.activity.clone_from(&presentation.title);
                }
                SessionEvent::Tool(mimir_agent::ToolEvent::Finished(tool)) if tool.is_error => {
                    record.snapshot.activity = format!("failed: {}", tool.presentation.title);
                }
                SessionEvent::Tool(mimir_agent::ToolEvent::Finished(tool))
                    if !tool.is_error
                        && matches!(
                            &tool.output_profile,
                            mimir_tools::ToolOutputProfile::FileChange(_)
                        ) =>
                {
                    let mimir_tools::ToolOutputProfile::FileChange(profile) = &tool.output_profile
                    else {
                        unreachable!()
                    };
                    for file in &profile.files {
                        if attempt.changed_files.len() >= CHANGED_FILE_LIMIT
                            && !attempt.changed_files.contains(&file.path)
                        {
                            break;
                        }
                        attempt.changed_files.push(file.path.clone());
                        attempt.changed_files.sort();
                        attempt.changed_files.dedup();
                    }
                }
                SessionEvent::Tool(mimir_agent::ToolEvent::Progress { text, .. }) => {
                    record.snapshot.activity.clone_from(text);
                }
                SessionEvent::Usage(mimir_agent::UsageEvent::Cumulative { cumulative, .. }) => {
                    attempt.usage.clone_from(cumulative);
                }
                SessionEvent::Context(mimir_agent::ContextEvent::Snapshot(snapshot)) => {
                    record.snapshot.context_percent =
                        context_percent(snapshot.usage.used_prompt_tokens, snapshot.context_window);
                }
                SessionEvent::Context(mimir_agent::ContextEvent::Checkpoint(checkpoint)) => {
                    if checkpoint.phase == mimir_agent::HistoryCheckpointPhase::Applied {
                        record.snapshot.compactions = record.snapshot.compactions.saturating_add(1);
                    }
                    record.snapshot.activity = format!("{:?}", checkpoint.phase).to_lowercase();
                }
                SessionEvent::Run(RunEvent::ExecutionStarted(_)) => {
                    record.snapshot.remaining_after = None;
                    record.snapshot.activity = "execution started".to_string();
                }
                SessionEvent::Run(RunEvent::ExecutionFinished(summary)) => {
                    record.snapshot.remaining_after = summary.budget_limit_ms.map(|limit| {
                        Duration::from_millis(limit.saturating_sub(summary.consumed_ms))
                    });
                    record.snapshot.phase = "finished".to_string();
                    record.snapshot.activity =
                        format!("finished {:?}", summary.terminal_cause).to_lowercase();
                }
                SessionEvent::Run(RunEvent::Status(status)) => {
                    record.snapshot.activity.clone_from(status);
                }
                SessionEvent::Run(RunEvent::ModelAttemptReset(_)) => {
                    record.snapshot.activity = "reconnecting model stream".to_string();
                }
                SessionEvent::Run(RunEvent::ModelRetryScheduled(retry)) => {
                    record.snapshot.activity =
                        format!("model retry {}/{}", retry.attempt, retry.max_attempts);
                }
                _ => {}
            }
            publish = record.snapshot.announce_activity(&previous, event);
        });
        if publish {
            self.notify_change(run_id);
        }
    }

    fn update(
        &self,
        run_id: &str,
        update: impl FnOnce(&mut RunRecord, &mut DelegationAttemptRecord),
    ) -> bool {
        let mut state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let Some((record, attempt)) = state.record_mut(run_id) else {
            return false;
        };
        update(record, attempt);
        true
    }

    fn finish_completed(&self, run_id: &str, output: String, background: bool, session_id: &str) {
        self.finish(run_id, background, session_id, |record, attempt| {
            attempt.status = SubagentRunStatus::Completed;
            let summary = output
                .lines()
                .find(|line| !line.trim().is_empty())
                .unwrap_or("completed");
            record.snapshot.activity =
                mimir_types::text::truncate_end_with_marker(summary, 120, "…");
            attempt.result = Some(output);
        });
    }

    fn finish_failed(&self, run_id: &str, error: String, background: bool, session_id: &str) {
        self.finish(run_id, background, session_id, |record, attempt| {
            attempt.status = SubagentRunStatus::Failed;
            record.snapshot.activity =
                mimir_types::text::truncate_end_with_marker(&error, 120, "…");
            attempt.error = Some(error);
        });
    }

    fn finish_deadline(&self, run_id: &str, error: String, background: bool, session_id: &str) {
        self.finish(run_id, background, session_id, |record, attempt| {
            attempt.status = SubagentRunStatus::Deadline;
            if !record.snapshot.activity.contains("deadline") {
                record.snapshot.activity = "deadline".to_string();
            }
            attempt.error = Some(error);
        });
    }

    fn finish_stopped(&self, run_id: &str, background: bool, session_id: &str) {
        self.finish(run_id, background, session_id, |record, attempt| {
            attempt.status = SubagentRunStatus::Stopped;
            record.snapshot.activity = "stopped".to_string();
        });
    }
    fn finish_expired(&self, run_id: &str, background: bool, session_id: &str, stage: &str) {
        self.finish(run_id, background, session_id, |record, attempt| {
            mark_expired(record, attempt, stage);
        });
    }

    fn finish_limit_reached(
        &self,

        run_id: &str,
        background: bool,
        session_id: &str,
        watchdog: bool,
        stage: &str,
    ) {
        if watchdog {
            self.finish_failed(
                run_id,
                format!("Subagent stalled after 30 minutes without activity {stage}"),
                background,
                session_id,
            );
        } else {
            self.finish_expired(run_id, background, session_id, stage);
        }
    }

    fn finish(
        &self,
        run_id: &str,
        notify_parent: bool,
        session_id: &str,
        update: impl FnOnce(&mut RunRecord, &mut DelegationAttemptRecord),
    ) {
        let mut state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let Some((record, attempt)) = state.record_mut(run_id) else {
            return;
        };
        if attempt.status.is_terminal() {
            return;
        }
        let occupied_slot = attempt.status == SubagentRunStatus::Running;
        let elapsed = record
            .snapshot
            .started_at
            .unwrap_or(record.snapshot.queued_at)
            .elapsed();
        record.snapshot.remaining_after = record
            .snapshot
            .execution_window
            .as_ref()
            .map(ExecutionWindow::remaining);
        update(record, attempt);
        record.snapshot.finished_after = Some(elapsed);
        record.snapshot.finished_at = Some(Instant::now());
        record.start.take();
        record.changes.send_replace(());
        let notify_parent = notify_parent && !record.completion_suppressed;

        if occupied_slot {
            state.running = state.running.saturating_sub(1);
        }
        if notify_parent {
            state.pending_completions.insert(run_id.to_string());
        }
        state.queued.retain(|queued_id| queued_id != run_id);
        state.prune_warm_agents();

        let mut admission = state.admit_queued();
        if notify_parent {
            admission.completions.insert(
                0,
                SubagentCompletion {
                    session_id: session_id.to_string(),
                    run_id: run_id.to_string(),
                },
            );
        }
        drop(state);

        self.persist_attempt(run_id);
        self.complete_admission(admission);
    }

    fn complete_admission(&self, admission: Admission) {
        for (run_id, _) in admission.started {
            self.notify_change(&run_id);
        }
        for run_id in admission.terminalized {
            self.persist_attempt(&run_id);
        }
        self.notify_completions(admission.completions);
    }

    fn notify_completions(&self, completions: Vec<SubagentCompletion>) {
        for completion in completions {
            (self.inner.completion_sink)(completion);
        }
    }
}
fn supervision_deadline(
    semantic_deadline: Option<Instant>,
    admitted_at: Instant,
) -> (Instant, bool) {
    semantic_deadline.map_or_else(
        || (admitted_at + UNBOUNDED_WATCHDOG_TIMEOUT, true),
        |deadline| (deadline, false),
    )
}

fn refresh_inactivity_deadline(watchdog: bool, deadline: &mut Instant, activity_at: Instant) {
    if watchdog {
        *deadline = (*deadline).max(activity_at + UNBOUNDED_WATCHDOG_TIMEOUT);
    }
}

fn event_resets_watchdog(event: &SessionEvent) -> bool {
    !matches!(
        event,
        SessionEvent::Cache(_) | SessionEvent::Lifecycle(_) | SessionEvent::Usage(_)
    )
}

async fn sleep_until(deadline: Option<Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline).await,
        None => std::future::pending().await,
    }
}

fn goal_owner(task_intent: &TaskIntent) -> Option<mimir_types::GoalId> {
    match task_intent {
        TaskIntent::Goal { goal } => Some(goal.id.clone()),
        _ => None,
    }
}

impl RunsState {
    fn record(&self, run_id: &str) -> Option<(&RunRecord, &DelegationAttemptRecord)> {
        Some((
            self.records.get(run_id)?,
            self.assignments.current_attempt(run_id)?,
        ))
    }

    fn record_mut(
        &mut self,
        run_id: &str,
    ) -> Option<(&mut RunRecord, &mut DelegationAttemptRecord)> {
        let record = self.records.get_mut(run_id)?;
        let attempt = self.assignments.current_attempt_mut(run_id)?;
        Some((record, attempt))
    }

    fn snapshot(&self, run_id: &str) -> Option<SubagentSnapshot> {
        let (record, attempt) = self.record(run_id)?;
        Some(record.snapshot.snapshot(attempt))
    }

    fn outcome(&self, run_id: &str) -> Option<SubagentOutcome> {
        let (record, attempt) = self.record(run_id)?;
        Some(record.outcome(attempt))
    }
    fn retire_agent(&mut self, run_id: &str) {
        let Some(record) = self.records.get_mut(run_id) else {
            return;
        };
        record.cache_retired = true;
        if let Some(agent) = record
            .retained
            .as_mut()
            .and_then(|retained| retained.agent.take())
        {
            agent.request_retirement();
            if !self
                .retiring_agents
                .iter()
                .any(|(_, retained)| Arc::ptr_eq(retained, &agent))
            {
                self.retiring_agents.push((run_id.to_string(), agent));
            }
        }
    }

    fn prune_warm_agents(&mut self) {
        let limit = warm_agent_limit(self.max_concurrent);
        let mut warm = self
            .records
            .iter()
            .filter(|&(run_id, record)| {
                self.assignments
                    .current_attempt(run_id)
                    .is_some_and(|attempt| attempt.status.is_terminal())
                    && record
                        .retained
                        .as_ref()
                        .is_some_and(|retained| retained.agent.is_some())
            })
            .map(|(run_id, record)| {
                (
                    record
                        .snapshot
                        .finished_at
                        .unwrap_or(record.snapshot.queued_at),
                    run_id.clone(),
                )
            })
            .collect::<Vec<_>>();
        if warm.len() <= limit {
            return;
        }
        warm.sort_unstable();
        let evict = warm.len() - limit;
        for (_, run_id) in warm.into_iter().take(evict) {
            self.retire_agent(&run_id);
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "queued admission applies capacity and ownership policy in one scheduler transition"
    )]
    fn admit_queued(&mut self) -> Admission {
        let mut admission = Admission::default();
        let mut remaining = self.queued.len();
        while self.running < self.max_concurrent && remaining > 0 {
            remaining -= 1;
            let Some(run_id) = self.queued.pop_front() else {
                break;
            };
            let Some((record, attempt)) = self.record(&run_id) else {
                continue;
            };
            if attempt.status != SubagentRunStatus::Queued {
                continue;
            }
            if record
                .snapshot
                .execution_window
                .as_ref()
                .is_some_and(|window| window.remaining().is_zero())
            {
                let (record, attempt) = self
                    .record_mut(&run_id)
                    .expect("queued subagent remains present while locked");
                mark_expired(record, attempt, "while queued");
                self.terminalize_queued(run_id, &mut admission);
                continue;
            }

            let dependencies = self.assignments.dependencies(&run_id);
            let dependency_attempts = dependencies
                .iter()
                .filter_map(|dependency| self.assignments.relation(dependency))
                .collect::<Vec<_>>();
            let blocked = dependency_attempts.iter().find_map(|dependency| {
                (dependency.status.is_terminal()
                    && dependency.status != SubagentRunStatus::Completed)
                    .then(|| {
                        (
                            dependency.reference.worker_id.clone(),
                            format!("ended {}", dependency.status.as_str()),
                        )
                    })
            });
            if dependency_attempts.len() != dependencies.len() {
                let missing = dependencies
                    .iter()
                    .find(|dependency| self.assignments.relation(dependency).is_none())
                    .expect("dependency count differs only when one is unavailable");
                let error = format!(
                    "Subagent {run_id} was blocked because dependency '{} attempt {}' is unavailable",
                    missing.worker_id, missing.attempt
                );
                let (record, attempt) = self
                    .record_mut(&run_id)
                    .expect("queued subagent remains present while locked");
                attempt.status = SubagentRunStatus::Failed;
                record.snapshot.activity = "blocked by dependency".to_string();
                attempt.error = Some(error);
                self.terminalize_queued(run_id, &mut admission);
                continue;
            }
            if let Some((dependency, reason)) = blocked {
                let error = format!(
                    "Subagent {run_id} was blocked because dependency '{dependency}' {reason}"
                );
                let (record, attempt) = self
                    .record_mut(&run_id)
                    .expect("queued subagent remains present while locked");
                attempt.status = SubagentRunStatus::Failed;
                record.snapshot.activity = "blocked by dependency".to_string();
                record.snapshot.remaining_after = record
                    .snapshot
                    .execution_window
                    .as_ref()
                    .map(ExecutionWindow::remaining);
                attempt.error = Some(error);
                self.terminalize_queued(run_id, &mut admission);
                continue;
            }
            if dependency_attempts
                .iter()
                .any(|dependency| dependency.status != SubagentRunStatus::Completed)
            {
                self.queued.push_back(run_id);
                continue;
            }

            let dependency_results = dependency_attempts
                .into_iter()
                .map(|attempt| super::prompt::DependencyResult {
                    handle: attempt.reference.worker_id,
                    attempt: attempt.reference.attempt,
                    agent: attempt.agent,
                    description: attempt.description,
                    result: attempt.result,
                    changed_files: attempt.changed_files,
                })
                .collect();
            let (record, attempt) = self
                .record_mut(&run_id)
                .expect("queued subagent remains present while locked");
            let Some(start) = record.start.take() else {
                continue;
            };
            record.dependency_results = dependency_results;
            attempt.status = SubagentRunStatus::Running;
            admission.started.push((run_id.clone(), attempt.attempt));
            let admitted_at = Instant::now();
            record.snapshot.started_at = Some(admitted_at);
            record.snapshot.activity = "starting".to_string();
            self.running = self.running.saturating_add(1);
            let _ = start.send(admitted_at);
        }
        admission
    }
}

impl RunsState {
    fn log_completion_taken(&self, run_id: &str, parent: &str) {
        let waited = self
            .records
            .get(run_id)
            .and_then(|record| record.snapshot.finished_at)
            .map(|finished_at| finished_at.elapsed().as_millis());
        tracing::debug!(
            target: "mimir::subagents",
            session_id = %self.session_id,
            %run_id,
            %parent,
            queued_ms = waited,
            "subagent completion taken"
        );
    }

    fn ensure_admission_open(&self) -> Result<(), String> {
        if self.admission_closed {
            return Err("Subagent session is retiring; admission is closed".to_string());
        }
        if self.configuration_guard {
            return Err(
                "Subagent admission is closed while extension configuration changes".to_string(),
            );
        }
        Ok(())
    }

    fn has_active_work(&self) -> bool {
        self.records.keys().any(|run_id| {
            self.assignments
                .current_attempt(run_id)
                .is_some_and(|attempt| {
                    matches!(
                        attempt.status,
                        SubagentRunStatus::Queued | SubagentRunStatus::Running
                    )
                })
        })
    }

    fn terminalize_queued(&mut self, run_id: String, admission: &mut Admission) {
        let (background, completion_suppressed) = {
            let record = self
                .records
                .get_mut(&run_id)
                .expect("queued subagent remains present while terminalizing");
            record.snapshot.finished_after = Some(record.snapshot.queued_at.elapsed());
            record.snapshot.finished_at = Some(Instant::now());
            record.start.take();
            record.changes.send_replace(());
            (record.snapshot.background, record.completion_suppressed)
        };
        if background && !completion_suppressed && self.pending_completions.insert(run_id.clone()) {
            admission.completions.push(SubagentCompletion {
                session_id: self.session_id.clone(),
                run_id: run_id.clone(),
            });
        }
        admission.terminalized.push(run_id);
        self.prune_warm_agents();
    }
}

fn mark_expired(record: &mut RunRecord, attempt: &mut DelegationAttemptRecord, stage: &str) {
    attempt.status = SubagentRunStatus::Deadline;
    record.snapshot.remaining_after = Some(Duration::ZERO);
    record.snapshot.activity = format!("deadline expired {stage}");
    attempt.error = Some(format!("Subagent execution window expired {stage}"));
}

const fn status_rank(status: SubagentRunStatus) -> u8 {
    match status {
        SubagentRunStatus::Running => 0,
        SubagentRunStatus::Queued => 1,
        SubagentRunStatus::Completed
        | SubagentRunStatus::Failed
        | SubagentRunStatus::Deadline
        | SubagentRunStatus::Stopped
        | SubagentRunStatus::Interrupted => 2,
    }
}

fn context_percent(token_estimate: u64, context_window: u64) -> f64 {
    if context_window == 0 {
        return 0.0;
    }

    let basis_points =
        (u128::from(token_estimate) * 10_000 / u128::from(context_window)).min(10_000);
    let basis_points =
        u16::try_from(basis_points).expect("clamped context basis points fit in u16");
    f64::from(basis_points) / 100.0
}

pub(crate) fn completion_context(
    outcome: &SubagentOutcome,
    preview_chars: usize,
) -> Option<PromptCommandSubagentCompletion> {
    match outcome.snapshot.status {
        SubagentRunStatus::Completed
        | SubagentRunStatus::Failed
        | SubagentRunStatus::Deadline
        | SubagentRunStatus::Stopped
        | SubagentRunStatus::Interrupted => {}
        SubagentRunStatus::Queued | SubagentRunStatus::Running => return None,
    }
    let full = outcome
        .result
        .as_deref()
        .or(outcome.error.as_deref())
        .unwrap_or_default();
    let preview = mimir_types::text::take_chars(full, preview_chars);
    let truncated = preview.chars().count() < full.chars().count();
    let changed_files = outcome
        .changed_files
        .iter()
        .take(COMPLETION_CHANGED_FILE_LIMIT)
        .cloned()
        .collect::<Vec<_>>();
    let omitted_changed_files = outcome
        .changed_files
        .len()
        .saturating_sub(changed_files.len());

    let completion =
        PromptCommandSubagentCompletion::from_run(outcome.snapshot.presentation(), preview)
            .with_changed_files(changed_files, omitted_changed_files)
            .with_result_truncated(truncated)
            .with_usage(outcome.usage.clone());
    Some(completion)
}

fn outcome_files(attempt: &DelegationAttemptRecord) -> Vec<String> {
    let mut changed_files = attempt.changed_files.clone();
    changed_files.sort();
    changed_files.dedup();
    changed_files
}

impl RunRecord {
    fn outcome(&self, attempt: &DelegationAttemptRecord) -> SubagentOutcome {
        SubagentOutcome {
            snapshot: self.snapshot.snapshot(attempt),
            usage: attempt.usage.clone(),
            result: attempt.result.clone(),
            error: attempt.error.clone(),
            changed_files: outcome_files(attempt),
        }
    }
}

impl StoredSnapshot {
    fn snapshot(&self, attempt: &DelegationAttemptRecord) -> SubagentSnapshot {
        let elapsed = display_duration(
            self.finished_after
                .unwrap_or_else(|| self.started_at.unwrap_or(self.queued_at).elapsed()),
        );
        SubagentSnapshot {
            attempt: attempt.attempt,
            id: attempt.worker_id.clone(),
            agent: attempt.agent.clone(),
            model: self.model.clone(),
            continued: self.continued,
            description: attempt.description.clone(),
            status: attempt.status,
            background: self.background,
            parent_invocation_id: self.parent_invocation_id.clone(),
            turns: self.turns,
            timeout: self.execution_window.as_ref().map(ExecutionWindow::total),
            remaining: self
                .remaining_after
                .or_else(|| {
                    self.execution_window
                        .as_ref()
                        .map(ExecutionWindow::remaining)
                })
                .map(display_duration),
            phase: self.phase.clone(),
            tool_uses: self.tool_uses,
            tokens: attempt.usage.total(),
            context_percent: self.context_percent,
            compactions: self.compactions,
            elapsed,
            activity: self.activity.clone(),
        }
    }
}

fn display_duration(value: Duration) -> Duration {
    let milliseconds = u64::try_from(value.as_millis()).unwrap_or(u64::MAX);
    Duration::from_millis(milliseconds / 100 * 100)
}

enum DriveResult {
    Completed { output: String },
    Failed(String),
    Deadline(String),
    Stopped,
}

fn contains_textual_tool_call(text: &str) -> bool {
    let text = text.to_ascii_lowercase();
    [
        "]<]minimax[>[",
        "<tool_call",
        "<tool_use",
        "<tool-use",
        "<function_call",
        "<antml:function_calls",
        "<function=",
        "<function ",
        "<invoke",
    ]
    .iter()
    .any(|marker| text.contains(marker))
}

const fn stop_reason_label(reason: &StopReason) -> &'static str {
    match reason {
        StopReason::EndTurn => "end_turn",
        StopReason::MaxTokens => "max_tokens",
        StopReason::ToolUse => "tool_use",
        StopReason::StopSequence => "stop_sequence",
        StopReason::ContentFilter => "content_filter",
        StopReason::Cancelled => "cancelled",
        StopReason::Deadline => "deadline",
        StopReason::Error => "error",
    }
}

#[cfg(test)]
#[path = "runs_tests.rs"]
mod tests;
