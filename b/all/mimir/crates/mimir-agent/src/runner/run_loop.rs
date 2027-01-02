// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_memory::{RunLifecycleStatus, SessionAppendItem, SessionAppendParent};
use mimir_provider::CompletionResponse;
use mimir_types::{MimirError, Result, StopReason};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent, AgentOutput, ExecutionController, ExecutionTerminalCause, FinishedTool, RunInput,
    SessionMode,
    events::{AgentControl, RunEvent, SessionEvent},
};
use mimir_types::{PromptIntent, TaskIntent};

use super::{
    cancel::{self, ActiveRunGuard},
    context_events::{
        emit_agent_event, emit_projected_context_snapshot, emit_status, emit_turn_start,
        record_auxiliary_usage_event, record_model_turn,
    },
    guidance::GuidanceQueue,
    history,
    model_turn::stream_model_turn,
    output::finalize_output,
    reference_context,
    run_lifecycle::{
        RunLifecycleScope, complete_cancelled_before_turn, prepare_plan_input_for_run,
        reconcile_interrupted_run, record_cancelled_turn_if_needed, run_lifecycle_status,
        terminal_cause_for_error, terminal_cause_for_stop_reason,
    },
    stop::{StopDecision, StopPolicy},
    tool_pipeline,
    tool_state::ToolExecutionState,
};

const POST_RUN_HISTORY_PREPARATION_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);
/// Consecutive goal rounds without a tool call before the goal pauses.
const GOAL_IDLE_ROUND_LIMIT: u32 = 3;

pub async fn run_agent(agent: &Agent, input: RunInput) -> Result<AgentOutput> {
    let event_tx = agent.event_emitter().new_activity();
    let (_control_tx, control_rx) = mpsc::channel(64);
    let (_steering_tx, steering_rx) = mpsc::unbounded_channel();

    let result = Box::pin(run_agent_streaming(
        agent,
        input,
        event_tx.clone(),
        control_rx,
        steering_rx,
        crate::events::RunCancellation::default(),
    ))
    .await;

    match result {
        Ok(output) => {
            event_tx.emit(SessionEvent::Run(RunEvent::Complete(Box::new(
                output.clone(),
            ))));
            Ok(output)
        }
        Err(error) => {
            event_tx.emit(SessionEvent::Run(RunEvent::Error {
                message: error.to_string(),
                diagnostic: mimir_types::FailureDiagnostic::from(&error),
            }));
            Err(error)
        }
    }
}

struct GoalExtensionScope {
    extensions: mimir_tools::Extensions,
    installed: bool,
}

impl GoalExtensionScope {
    fn new(extensions: mimir_tools::Extensions, goal: Option<mimir_types::GoalContext>) -> Self {
        let installed = goal.is_some();
        if let Some(goal) = goal {
            extensions.insert(goal);
        }
        Self {
            extensions,
            installed,
        }
    }
}

impl Drop for GoalExtensionScope {
    fn drop(&mut self) {
        if self.installed {
            self.extensions.remove::<mimir_types::GoalContext>();
        }
    }
}

pub async fn run_agent_streaming(
    agent: &Agent,
    input: RunInput,
    event_tx: crate::SessionEventEmitter,
    mut control_rx: mpsc::Receiver<AgentControl>,
    mut steering_rx: mpsc::UnboundedReceiver<RunInput>,
    cancellation: crate::events::RunCancellation,
) -> Result<AgentOutput> {
    let crate::events::RunCancellation {
        graceful: graceful_cancel,
        by_owner,
    } = cancellation;
    let selected_mode = agent.recorded_mode();

    history::load_session_history(agent, &event_tx).await?;
    let requested_mode = selected_mode.unwrap_or_else(|| agent.mode());
    let input = prepare_plan_input_for_run(agent, input, requested_mode).await?;
    let input = effective_input_for_run(agent, input);
    let turn_input_deadline = input
        .execution_window()
        .map(crate::ExecutionWindow::deadline);
    let intercepted = agent
        .interception
        .turn_input(crate::TurnInput::new(input.visible_text()));
    let effective_turn_input = tokio::select! {
        biased;
        result = intercepted => result
            .map_err(|failure| MimirError::Other(anyhow::anyhow!(failure)))?,
        () = agent.runtime.cancel_token.cancelled() => return Err(MimirError::Cancelled),
        () = graceful_cancel.cancelled() => return Err(MimirError::Cancelled),
        () = async {
            match turn_input_deadline {
                Some(deadline) => tokio::time::sleep_until(deadline).await,
                None => std::future::pending().await,
            }
        } => return Err(MimirError::Cancelled),
    };
    let input = input.with_visible_text(effective_turn_input.visible_text().to_string());
    let mode = mode_for_input(&input, requested_mode);

    emit_agent_event(
        agent,
        &event_tx,
        SessionEvent::Turn(crate::TurnEvent::InputAccepted {
            visible_text: input.visible_text().to_string(),
        }),
    )
    .await;
    let _goal_scope = GoalExtensionScope::new(
        agent.runtime.tool_extensions.clone(),
        input.goal_context().cloned(),
    );

    agent.flush_goal_changes().await?;
    let execution = ExecutionController::new(input.execution_window()).cancelled_by_owner(by_owner);
    emit_agent_event(
        agent,
        &event_tx,
        SessionEvent::Run(RunEvent::ExecutionStarted(execution.snapshot())),
    )
    .await;

    let prepared =
        match prepare_streaming_run(agent, &event_tx, input, mode, &graceful_cancel, &execution)
            .await
        {
            Ok(prepared) => prepared,
            Err(error) => {
                let error = pause_goal_after_failure(agent, error).await;
                emit_execution_error(agent, &event_tx, &execution, &error).await;
                return Err(error);
            }
        };
    let PreparedStreamingRun {
        _active_run,
        run_cancel,
        tool_cancel,
        mode,
        input,

        prompt_context,
        status_boundary,
        lifecycle,
    } = prepared;

    let result = run_streaming_turns(
        agent,
        &event_tx,
        &mut control_rx,
        &mut steering_rx,
        &run_cancel,
        &graceful_cancel,
        tool_cancel,
        mode,
        &input,
        prompt_context,
        status_boundary,
        &execution,
    )
    .await;
    let result = match result {
        Err(error) => Err(pause_goal_after_failure(agent, error).await),
        output => output,
    };

    finish_streaming_run(agent, &event_tx, lifecycle, &execution, result).await
}

struct PreparedStreamingRun<'a> {
    _active_run: ActiveRunGuard<'a>,
    run_cancel: CancellationToken,
    tool_cancel: CancellationToken,
    mode: SessionMode,
    input: RunInput,

    prompt_context: mimir_tools::prompt_context::PromptContextSnapshot,
    status_boundary: bool,
    lifecycle: RunLifecycleScope,
}

async fn prepare_streaming_run<'a>(
    agent: &'a Agent,
    event_tx: &crate::SessionEventEmitter,
    input: RunInput,
    mode: SessionMode,

    graceful_cancel: &CancellationToken,
    execution: &ExecutionController,
) -> Result<PreparedStreamingRun<'a>> {
    if super::tool_output::recover_pending_artifact_deletion(agent).await? {
        return Err(MimirError::Config(
            "pending artifact deletion was recovered; rebuild the session runtime".to_string(),
        ));
    }
    let run_cancel = cancel::install_active_run_cancel(agent)?;
    let tool_cancel = cancel::combined_cancellation(
        agent.runtime.cancel_token.clone(),
        run_cancel.clone(),
        graceful_cancel.clone(),
    );
    let active_run = ActiveRunGuard::new(agent);
    let subagent_usage = input
        .subagent_completions()
        .iter()
        .map(|completion| completion.usage.clone())
        .collect::<Vec<_>>();
    let (input, status_boundary, starting_auxiliary_usage, prompt_context) = load_context_for_run(
        agent,
        event_tx,
        input,
        mode,
        &run_cancel,
        graceful_cancel,
        execution,
    )
    .await?;
    for usage in subagent_usage {
        record_auxiliary_usage_event(agent, event_tx, &usage).await;
    }
    let lifecycle =
        RunLifecycleScope::start(agent, &input, execution, starting_auxiliary_usage).await?;
    Ok(PreparedStreamingRun {
        _active_run: active_run,
        run_cancel,
        tool_cancel,
        mode,
        input,

        prompt_context,
        status_boundary,
        lifecycle,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "the turn loop receives the active run channels and immutable run boundaries"
)]
async fn run_streaming_turns(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    steering_rx: &mut mpsc::UnboundedReceiver<RunInput>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    tool_cancel: CancellationToken,
    mode: SessionMode,
    input: &RunInput,

    prompt_context: mimir_tools::prompt_context::PromptContextSnapshot,
    status_boundary: bool,
    execution: &ExecutionController,
) -> Result<AgentOutput> {
    if agent.runtime.cancel_token.is_cancelled() || run_cancel.is_cancelled() {
        return Err(MimirError::Cancelled);
    }
    if graceful_cancel.is_cancelled() {
        return complete_cancelled_before_turn(agent, event_tx, execution).await;
    }

    activate_mode_for_run(agent, event_tx, input, mode).await?;
    if status_boundary {
        agent.runtime.tools.tool_runtime.clear_status_update();
    }
    let state = StreamingRunState::new(agent, input, tool_cancel, mode, prompt_context);
    run_turn_loop(
        agent,
        event_tx,
        control_rx,
        steering_rx,
        run_cancel,
        graceful_cancel,
        state,
        execution,
    )
    .await
}

const SAME_CALL_REASON: &str =
    "The same tool calls kept returning the same results, so the run ends with this answer";

#[expect(
    clippy::too_many_arguments,
    reason = "turn progression needs the active control channels and execution boundary"
)]
async fn run_turn_loop(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    steering_rx: &mut mpsc::UnboundedReceiver<RunInput>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    mut state: StreamingRunState,
    execution: &ExecutionController,
) -> Result<AgentOutput> {
    loop {
        if apply_pending_steering(
            agent,
            event_tx,
            steering_rx,
            run_cancel,
            graceful_cancel,
            execution,
            state.mode,
        )
        .await?
        {
            state.user_wrote();
        }
        let Some(turn) = prepare_next_turn(
            agent,
            event_tx,
            control_rx,
            run_cancel,
            graceful_cancel,
            &mut state,
            execution,
        )
        .await?
        else {
            break;
        };
        if super::stop::brings_nothing_new(&state.tool_calls[state.first_repeatable_call..])
            && !agent.runtime.tools.tool_runtime.has_unsettled_shell()
        {
            if state.told_of_repeats {
                state.last_request = true;
                state.guidance.push_last_answer();
                emit_status(agent, event_tx, SAME_CALL_REASON).await;
            } else {
                state.told_of_repeats = true;
                state.guidance.push_repeated_call();
            }
        }

        let response = stream_model_turn(
            agent,
            event_tx,
            control_rx,
            run_cancel,
            turn,
            &mut state.guidance,
            &mut state.tool_state,
            &state.mode,
            execution,
            graceful_cancel,
        )
        .await?;

        record_model_turn(agent, event_tx, turn, &response).await?;
        if response.stop_reason == StopReason::ToolUse {
            state.plan_answer.reset();
        } else if state.mode == SessionMode::Plan {
            let id = format!("{}:{turn}", execution.provider_turn_id());
            state
                .plan_answer
                .observe(agent, event_tx, &response, id)
                .await;
        }
        if handle_stop_reason(agent, event_tx, &mut state, turn, &response, execution).await?
            == TurnAction::Break
        {
            if !execution.snapshot().hard_deadline_reached
                && apply_pending_steering(
                    agent,
                    event_tx,
                    steering_rx,
                    run_cancel,
                    graceful_cancel,
                    execution,
                    state.mode,
                )
                .await?
            {
                state.user_wrote();
                continue;
            }
            break;
        }
    }

    pause_goal_after_interruption(agent, &state.last_stop_reason).await?;

    let terminal_cause = terminal_cause_for_stop_reason(&state.last_stop_reason, execution);
    let output = finalize_output(
        agent,
        state.last_stop_reason,
        state.turn,
        state.tool_calls,
        execution.finish(terminal_cause),
    );
    history::emit_session_saved(agent, event_tx);
    Ok(output)
}

async fn pause_goal_after_interruption(agent: &Agent, stop_reason: &StopReason) -> Result<()> {
    let (cause, reason) = match stop_reason {
        StopReason::Deadline => (mimir_types::GoalCause::TimeLimit, None),
        StopReason::Cancelled => (mimir_types::GoalCause::Manual, None),
        other => (
            mimir_types::GoalCause::RuntimeFailure,
            Some(format!("Goal run stopped before completion: {other:?}")),
        ),
    };
    pause_running_goal(agent, cause, reason).await
}

async fn pause_goal_after_failure(agent: &Agent, error: MimirError) -> MimirError {
    let cause = if matches!(error, MimirError::Cancelled) {
        mimir_types::GoalCause::Manual
    } else {
        mimir_types::GoalCause::RuntimeFailure
    };
    match pause_running_goal(agent, cause, Some(error.to_string())).await {
        Ok(()) => error,
        Err(pause_error) => pause_error,
    }
}

async fn pause_running_goal(
    agent: &Agent,
    cause: mimir_types::GoalCause,
    reason: Option<String>,
) -> Result<()> {
    let Some(task) = agent
        .runtime
        .tool_extensions
        .get::<mimir_types::GoalContext>()
    else {
        return Ok(());
    };
    let Some(record) = task.controller.snapshot() else {
        return Ok(());
    };
    if record.phase != mimir_types::GoalPhase::Active {
        return Ok(());
    }
    task.controller
        .pause(record.revision, cause, reason)
        .map_err(MimirError::Config)?;
    agent.flush_goal_changes().await
}

async fn finish_streaming_run(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    lifecycle: RunLifecycleScope,
    execution: &ExecutionController,
    result: Result<AgentOutput>,
) -> Result<AgentOutput> {
    // On cancellation, stop only the retained processes this request launched, never those an earlier one left.
    let cancelled = match &result {
        Ok(output) => output.stop_reason == StopReason::Cancelled,
        Err(error) => matches!(error, MimirError::Cancelled),
    };
    if cancelled {
        agent
            .runtime
            .tools
            .tool_runtime
            .terminate_request_shells()
            .await;
    }
    let lifecycle_result = lifecycle.finish(agent, &result, execution).await;
    let terminal_summary = if lifecycle_result.is_err() {
        execution.finish(ExecutionTerminalCause::Error)
    } else {
        result.as_ref().map_or_else(
            |error| execution.finish(terminal_cause_for_error(error)),
            |output| output.execution.clone(),
        )
    };
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Run(RunEvent::ExecutionFinished(terminal_summary)),
    )
    .await;
    lifecycle_result?;
    if run_lifecycle_status(&result) == RunLifecycleStatus::Completed {
        // Best effort: the next run retries, so this must not delay the terminal event indefinitely.
        if tokio::time::timeout(
            POST_RUN_HISTORY_PREPARATION_TIMEOUT,
            agent.runtime.history_compression.prepare_after_run(agent),
        )
        .await
        .is_err()
        {
            tracing::warn!(session_id = ?agent.conversation.session_id, "post-run history preparation timed out");
        }
    }
    result
}

async fn emit_execution_error(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    execution: &ExecutionController,
    error: &MimirError,
) {
    let cause = terminal_cause_for_error(error);
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Run(RunEvent::ExecutionFinished(execution.finish(cause))),
    )
    .await;
}

/// Marks input with the running mode, not a mode the user switched to mid-run.
async fn apply_pending_steering(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    steering_rx: &mut mpsc::UnboundedReceiver<RunInput>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    execution: &ExecutionController,
    run_mode: SessionMode,
) -> Result<bool> {
    // Read before draining: a signal racing with the drain stays pending.
    let boundary = agent
        .runtime
        .tool_extensions
        .get::<mimir_tools::BoundarySignal>();
    let generation = boundary.as_ref().map(|signal| signal.generation());
    let consume = || {
        if let (Some(signal), Some(generation)) = (&boundary, generation) {
            signal.mark_consumed(generation);
        }
    };
    agent.flush_goal_changes().await?;
    // Check after awaits so an already-stopped run does not destructively claim work.
    if run_cancel.is_cancelled()
        || graceful_cancel.is_cancelled()
        || execution.snapshot().hard_deadline_reached
    {
        return Ok(false);
    }
    let mut inputs = Vec::new();
    while let Ok(input) = steering_rx.try_recv() {
        inputs.push(input.realtime_follow_up());
    }
    if let Some(source) = &agent.runtime.boundary_input_source {
        inputs.extend(source());
    }
    consume();
    if inputs.is_empty() {
        return Ok(false);
    }
    emit_status(agent, event_tx, "applying guidance").await;
    for input in inputs {
        append_boundary_input(agent, event_tx, &input, run_mode).await?;
        if input.prompt_intent() == PromptIntent::RealtimeFollowUp {
            emit_agent_event(
                agent,
                event_tx,
                SessionEvent::Turn(crate::TurnEvent::SteeringApplied {
                    command_id: input.prompt_command_id().map(str::to_string),
                    visible_text: input.visible_text().to_string(),
                }),
            )
            .await;
        }
    }
    Ok(true)
}

async fn append_boundary_input(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    input: &RunInput,
    run_mode: SessionMode,
) -> Result<()> {
    let mut message = reference_context::user_message_for_input_with_prompt_context(
        agent,
        input,
        run_mode,
        &agent.prompt_context.snapshot(),
        mimir_tools::prompt_context::SkillLoadContext::new(
            agent.runtime.cancel_token.clone(),
            input
                .execution_window()
                .map(crate::ExecutionWindow::deadline),
        ),
    )
    .await?;
    if let mimir_types::Message::User(user) = &mut message
        && !input.subagent_completions().is_empty()
    {
        // In-run deliveries have no prompt-command entry, so persist the typed completion record here.
        let mut details = user.details.as_object().cloned().unwrap_or_default();
        details.insert(
            mimir_types::USER_SUBAGENT_COMPLETIONS_KEY.into(),
            serde_json::json!(input.subagent_completions()),
        );
        user.details = serde_json::Value::Object(details);
    }
    history::append_messages_and_pending_file_contexts(agent, vec![message]).await?;
    for completion in input.subagent_completions() {
        record_auxiliary_usage_event(agent, event_tx, &completion.usage).await;
    }
    emit_plugin_notices(agent, event_tx, input).await;
    Ok(())
}

async fn emit_plugin_notices(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    input: &RunInput,
) {
    if input.plugin_notices().is_empty() {
        return;
    }
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Turn(crate::TurnEvent::PluginNoticesDelivered {
            notices: input.plugin_notices().to_vec(),
        }),
    )
    .await;
}

struct StreamingRunState {
    guidance: GuidanceQueue,
    status_reminder: StatusReminderCadence,
    tool_state: ToolExecutionState,
    stop_policy: StopPolicy,
    tool_calls: Vec<FinishedTool>,
    last_stop_reason: StopReason,
    goal_round_start_pending: bool,
    goal_idle_rounds: u32,
    /// `tool_calls` length when the current goal round began.
    goal_round_first_tool_call: usize,
    /// `tool_calls` length when the user last wrote during the run.
    first_repeatable_call: usize,
    /// The model was told once that its calls repeat; the next time ends the run.
    told_of_repeats: bool,
    last_request: bool,
    turn: u32,
    mode: SessionMode,
    plan_answer: super::plan_proposal::PlanAnswer,
}

impl StreamingRunState {
    /// New guidance is a new start: nothing the run repeated before it counts.
    fn user_wrote(&mut self) {
        self.goal_idle_rounds = 0;
        self.first_repeatable_call = self.tool_calls.len();
        self.told_of_repeats = false;
        self.last_request = false;
    }

    fn new(
        agent: &Agent,
        input: &RunInput,
        tool_cancel: CancellationToken,
        mode: SessionMode,
        prompt_context: mimir_tools::prompt_context::PromptContextSnapshot,
    ) -> Self {
        let mut guidance = GuidanceQueue::new();
        guidance.push_plan_intent(input, &agent.runtime.tools.working_dir);

        if mode == SessionMode::Build {
            guidance.push_acceptance_packs(input, &request_history_messages(agent, input));
        }

        let mut tool_state = ToolExecutionState::new(agent, tool_cancel);

        tool_state.pin_first_request_prompt_context(prompt_context);
        let history = request_history_messages(agent, input);
        tool_state
            .tool_ctx
            .extensions
            .insert(input.delegation_context(mode, &history));
        tool_state.tool_ctx.session_mode = mode;
        Self {
            guidance,
            status_reminder: StatusReminderCadence::default(),
            tool_state,
            stop_policy: StopPolicy::new(),
            tool_calls: Vec::new(),
            last_stop_reason: StopReason::EndTurn,
            goal_round_start_pending: false,
            goal_idle_rounds: 0,
            goal_round_first_tool_call: 0,
            first_repeatable_call: 0,
            told_of_repeats: false,
            last_request: false,
            turn: 0,
            mode,
            plan_answer: super::plan_proposal::PlanAnswer::default(),
        }
    }

    fn next_turn(&mut self) -> u32 {
        self.turn = self.turn.saturating_add(1);
        self.turn
    }
}

const STATUS_REMINDER_ABSENT_BATCHES: u8 = 2;
const STATUS_REMINDER_ACTIVE_BATCHES: u8 = 4;

#[derive(Debug, Default)]
struct StatusReminderCadence {
    substantive_batches: u8,
    reminded: bool,
}

impl StatusReminderCadence {
    fn record_tool_batch(
        &mut self,
        successful_status_update: bool,
        successful_substantive_tool: bool,
    ) {
        if successful_status_update {
            self.substantive_batches = 0;
            self.reminded = false;
            return;
        }

        if successful_substantive_tool {
            self.substantive_batches = self.substantive_batches.saturating_add(1);
        }
    }

    fn should_attach(&self, status: StatusSnapshotKind) -> bool {
        if self.reminded {
            return false;
        }
        let threshold = match status {
            StatusSnapshotKind::Absent => STATUS_REMINDER_ABSENT_BATCHES,
            StatusSnapshotKind::Active => STATUS_REMINDER_ACTIVE_BATCHES,
            StatusSnapshotKind::Terminal => return false,
        };
        self.substantive_batches >= threshold
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StatusSnapshotKind {
    Absent,
    Active,
    Terminal,
}

fn status_snapshot_kind(agent: &Agent) -> StatusSnapshotKind {
    let Some(snapshot) = agent.runtime.tools.tool_runtime.get_status_update() else {
        return StatusSnapshotKind::Absent;
    };
    if snapshot.items.iter().all(|item| item.status.is_terminal()) {
        StatusSnapshotKind::Terminal
    } else {
        StatusSnapshotKind::Active
    }
}

fn status_boundary_for_run(agent: &Agent, input: &RunInput, mode: SessionMode) -> bool {
    if let Some(goal) = input.goal_context() {
        return matches!(
            input.prompt_intent(),
            mimir_types::PromptIntent::Fresh | mimir_types::PromptIntent::Ask
        ) && goal
            .controller
            .snapshot()
            .is_some_and(|record| record.cause == mimir_types::GoalCause::Started);
    }
    !input.visible_text().trim().is_empty()
        && mode == SessionMode::Build
        && status_snapshot_kind(agent) == StatusSnapshotKind::Terminal
}

fn status_tool_available(agent: &Agent, mode: SessionMode) -> bool {
    mode == SessionMode::Build
        && agent
            .tools
            .snapshot_where(|tool| {
                tool.name() == mimir_tools::tool_names::UPDATE_STATUS && tool.is_available()
            })
            .get(mimir_tools::tool_names::UPDATE_STATUS)
            .is_some()
}

fn is_substantive_tool_name(name: &str) -> bool {
    !matches!(
        name,
        mimir_tools::tool_names::UPDATE_STATUS | mimir_tools::tool_names::ASK_USER
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TurnAction {
    ContinueImmediately,
    Break,
}

fn request_history_messages(agent: &Agent, input: &RunInput) -> Vec<mimir_types::Message> {
    let mut messages = agent.conversation.messages.lock().clone();
    if messages.last().is_some_and(|message| {
        matches!(message, mimir_types::Message::User(_))
            && message.display_text() == input.visible_text()
    }) {
        messages.pop();
    }
    messages
}

fn mode_for_input(input: &RunInput, requested_mode: SessionMode) -> SessionMode {
    match input.task_intent() {
        TaskIntent::Task => requested_mode,
        TaskIntent::Mode { mode } => *mode,
        TaskIntent::PlanDraft => SessionMode::Plan,
        TaskIntent::PlanImplement { .. } | TaskIntent::Goal { .. } => SessionMode::Build,
    }
}

async fn activate_mode_for_run(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    input: &RunInput,
    mode: SessionMode,
) -> Result<()> {
    // Hidden boundary updates continue the run without recording a redundant mode change.
    if input.prompt_intent() == PromptIntent::Continue
        && input.visible_text().is_empty()
        && input.has_boundary_updates()
        && agent.recorded_mode() == Some(mode)
    {
        return Ok(());
    }
    let previous_mode = agent.recorded_mode();
    agent.remember_mode(mode);
    persist_mode(agent, mode).await?;
    emit_mode_selected_event(agent, event_tx, mode, previous_mode).await;
    Ok(())
}

const CONTINUE_TASK_FALLBACK: &str = "Continue the previous task.";

fn effective_input_for_run(agent: &Agent, input: RunInput) -> RunInput {
    match input.prompt_intent() {
        PromptIntent::Continue
            if input.visible_text().trim().is_empty()
                && !input.has_boundary_updates()
                && !matches!(input.task_intent(), TaskIntent::Goal { .. }) =>
        {
            input.with_effective_visible_text(continuation_visible_text(agent))
        }
        _ => input,
    }
}

fn continuation_visible_text(agent: &Agent) -> String {
    agent
        .conversation
        .messages
        .lock()
        .iter()
        .rev()
        .find(|message| {
            matches!(message, mimir_types::Message::User(_))
                && !message.display_text().trim().is_empty()
        })
        .map_or_else(
            || CONTINUE_TASK_FALLBACK.to_string(),
            |message| message.display_text().clone(),
        )
}

async fn emit_mode_selected_event(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    mode: SessionMode,
    previous_mode: Option<SessionMode>,
) {
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Turn(crate::events::TurnEvent::ModeSelected {
            mode,
            previous_mode,
        }),
    )
    .await;
}

async fn persist_mode(agent: &Agent, mode: SessionMode) -> Result<()> {
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(());
    };
    memory
        .append_entries(
            session_id,
            SessionAppendParent::Active,
            &[SessionAppendItem::Mode(mode)],
        )
        .await
        .map_err(MimirError::from)?;
    Ok(())
}

async fn load_context_for_run(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    input: RunInput,
    mode: SessionMode,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    execution: &ExecutionController,
) -> Result<(
    RunInput,
    bool,
    mimir_types::Usage,
    mimir_tools::prompt_context::PromptContextSnapshot,
)> {
    let stage_status = input.plan_stage_status();
    let status_boundary = stage_status.is_none() && status_boundary_for_run(agent, &input, mode);
    reconcile_interrupted_run(agent).await?;
    let starting_auxiliary_usage = agent.auxiliary_usage();
    let prompt_context = agent.prompt_context.snapshot();
    let mut user_message = reference_context::user_message_for_input_with_prompt_context(
        agent,
        &input,
        mode,
        &prompt_context,
        mimir_tools::prompt_context::SkillLoadContext::new(
            run_cancel.clone(),
            input
                .execution_window()
                .map(crate::ExecutionWindow::deadline),
        ),
    )
    .await?;
    if let Some(snapshot) = stage_status {
        mimir_tools::status_update::attach_status_snapshot(&mut user_message, &snapshot);
        agent.runtime.tools.tool_runtime.set_status_update(snapshot);
    } else if status_boundary {
        mimir_tools::status_update::mark_status_boundary(&mut user_message);
    }
    agent
        .runtime
        .history_compression
        .process_before_run(
            agent,
            event_tx,
            run_cancel,
            graceful_cancel,
            execution,
            &user_message,
        )
        .await?;
    history::append_messages_and_pending_file_contexts(agent, vec![user_message]).await?;
    emit_plugin_notices(agent, event_tx, &input).await;

    emit_projected_context_snapshot(agent, event_tx, 0).await;
    Ok((
        input,
        status_boundary,
        starting_auxiliary_usage,
        prompt_context,
    ))
}

async fn prepare_next_turn(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    state: &mut StreamingRunState,
    execution: &ExecutionController,
) -> Result<Option<u32>> {
    match cancel::poll_cancellation(control_rx, run_cancel, graceful_cancel) {
        Some(cancel::CancellationKind::Graceful) => {
            agent
                .runtime
                .tools
                .tool_runtime
                .terminate_request_shells()
                .await;
            state.last_stop_reason = StopReason::Cancelled;
            let turn = state.next_turn();
            record_cancelled_turn_if_needed(agent, event_tx, turn).await?;
            return Ok(None);
        }
        Some(cancel::CancellationKind::Hard) => {
            agent
                .runtime
                .tools
                .tool_runtime
                .terminate_request_shells()
                .await;
            return Err(MimirError::Cancelled);
        }
        None => {}
    }
    if agent.runtime.cancel_token.is_cancelled() {
        agent
            .runtime
            .tools
            .tool_runtime
            .terminate_request_shells()
            .await;
        return Err(MimirError::Cancelled);
    }

    if execution.snapshot().hard_deadline_reached {
        state.last_stop_reason = StopReason::Deadline;
        return Ok(None);
    }

    if state.goal_round_start_pending {
        let Some(goal) = agent
            .runtime
            .tool_extensions
            .get::<mimir_types::GoalContext>()
        else {
            return Ok(None);
        };
        let Some(record) = goal.controller.snapshot() else {
            return Ok(None);
        };
        if record.phase != mimir_types::GoalPhase::Active {
            return Ok(None);
        }
        goal.controller
            .start_round(record.revision)
            .map_err(MimirError::Config)?;
        agent.flush_goal_changes().await?;
        state.goal_round_start_pending = false;
    }

    let turn = state.next_turn();
    emit_turn_start(agent, event_tx, turn).await;
    if status_tool_available(agent, state.mode)
        && state
            .status_reminder
            .should_attach(status_snapshot_kind(agent))
    {
        state.guidance.push_status_reminder();
        state.status_reminder.reminded = true;
    }
    Ok(Some(turn))
}

async fn handle_stop_reason(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    state: &mut StreamingRunState,
    turn: u32,
    response: &CompletionResponse,
    execution: &ExecutionController,
) -> Result<TurnAction> {
    let first_new_tool_call = state.tool_calls.len();
    let proposed =
        handle_stop_reason_base(agent, event_tx, state, turn, response, execution).await?;
    let stopping = agent.interception.turn_stopping(crate::TurnStopping {
        turn,
        message_count: super::context_events::current_message_count(agent),
        stop_reason: response.stop_reason.clone(),
        proposed_stop: proposed == TurnAction::Break,
        tool_calls: state.tool_calls[first_new_tool_call..].to_vec(),
    });
    let grant = execution.grant();
    let decision = tokio::select! {
        biased;
        result = stopping => result
            .map_err(|failure| MimirError::Other(anyhow::anyhow!(failure)))?,
        () = state.tool_state.tool_ctx.cancel_token.cancelled() => return Err(MimirError::Cancelled),
        () = async {
            match grant {
                Some(grant) => tokio::time::sleep_until(grant.deadline).await,
                None => std::future::pending().await,
            }
        } => return Err(MimirError::Cancelled),
    };
    for steering in decision.steering {
        state.guidance.push_steering(steering);
    }
    Ok(if decision.stop {
        TurnAction::Break
    } else {
        TurnAction::ContinueImmediately
    })
}

async fn handle_stop_reason_base(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    state: &mut StreamingRunState,
    turn: u32,
    response: &CompletionResponse,
    execution: &ExecutionController,
) -> Result<TurnAction> {
    state.last_stop_reason = response.stop_reason.clone();
    if state.last_request {
        if state.last_stop_reason == StopReason::ToolUse {
            state.last_stop_reason = StopReason::EndTurn;
        }
        pause_running_goal(
            agent,
            mimir_types::GoalCause::NoProgress,
            Some(SAME_CALL_REASON.to_string()),
        )
        .await?;
        return Ok(TurnAction::Break);
    }
    match response.stop_reason {
        StopReason::EndTurn => {
            if state.stop_policy.nudge_text_tool_call(
                &answer_text(&response.message),
                &state.tool_state.tool_snapshot.names(),
            ) {
                state.guidance.push_text_tool_call();
                return Ok(TurnAction::ContinueImmediately);
            }
            let terminals = agent
                .runtime
                .tools
                .tool_runtime
                .retained_terminal_snapshots(32);
            if let Some(terminal) = state
                .stop_policy
                .result_still_out(&terminals, &state.tool_calls)
            {
                state
                    .guidance
                    .push_running_command(terminal.session_id, &terminal.command, false);
                return Ok(TurnAction::ContinueImmediately);
            }
            if let Some((session_id, command)) =
                state.stop_policy.waited_in_vain(state.tool_calls.last())
            {
                state
                    .guidance
                    .push_running_command(session_id, &command, true);
                return Ok(TurnAction::ContinueImmediately);
            }
            let task = agent
                .runtime
                .tool_extensions
                .get::<mimir_types::GoalContext>();
            // An active goal starts another round by itself.
            let goal_active = task
                .as_ref()
                .and_then(|task| task.controller.snapshot())
                .is_some_and(|record| record.phase == mimir_types::GoalPhase::Active);
            if !goal_active
                && state
                    .stop_policy
                    .continue_after_bare_thought(&response.message)
            {
                state.guidance.push_bare_thought();
                return Ok(TurnAction::ContinueImmediately);
            }
            let Some(task) = task else {
                return Ok(stop_decision_action(StopPolicy::handle_end_turn()));
            };
            let Some(record) = task.controller.snapshot() else {
                return Ok(TurnAction::Break);
            };
            match record.phase {
                mimir_types::GoalPhase::Active => {
                    if execution.snapshot().hard_deadline_reached {
                        state.last_stop_reason = StopReason::Deadline;
                        return Ok(TurnAction::Break);
                    }
                    // Status updates and refused questions are not work.
                    let idle = !state.tool_calls[state.goal_round_first_tool_call..]
                        .iter()
                        .any(|call| is_substantive_tool_name(&call.name));
                    state.goal_idle_rounds = if idle { state.goal_idle_rounds + 1 } else { 0 };
                    state.goal_round_first_tool_call = state.tool_calls.len();
                    if record.rounds_exhausted() {
                        task.controller
                            .pause(record.revision, mimir_types::GoalCause::RoundLimit, None)
                            .map_err(MimirError::Config)?;
                        agent.flush_goal_changes().await?;
                        return Ok(TurnAction::Break);
                    }
                    if state.goal_idle_rounds >= GOAL_IDLE_ROUND_LIMIT {
                        task.controller
                            .pause(
                                record.revision,
                                mimir_types::GoalCause::NoProgress,
                                Some(format!(
                                    "{GOAL_IDLE_ROUND_LIMIT} rounds in a row ended without doing any work"
                                )),
                            )
                            .map_err(MimirError::Config)?;
                        agent.flush_goal_changes().await?;
                        return Ok(TurnAction::Break);
                    }
                    state.goal_round_start_pending = true;
                    state.guidance.push_goal_continuation(
                        &record,
                        state.goal_idle_rounds + 1 >= GOAL_IDLE_ROUND_LIMIT,
                    );
                    Ok(TurnAction::ContinueImmediately)
                }
                mimir_types::GoalPhase::Paused
                | mimir_types::GoalPhase::Blocked
                | mimir_types::GoalPhase::Complete
                | mimir_types::GoalPhase::Cleared => Ok(TurnAction::Break),
            }
        }
        StopReason::ToolUse => {
            handle_tool_use_stop(agent, event_tx, state, turn, response, execution).await
        }
        StopReason::MaxTokens if response.message.has_tool_call() => {
            // Calls before a cut call are complete and run.
            let cut_last_call = matches!(
                response.message.content_blocks().last(),
                Some(mimir_types::ContentBlock::ToolCall { .. })
            );
            let action = run_tool_calls(
                agent,
                event_tx,
                state,
                turn,
                response,
                execution,
                cut_last_call,
            )
            .await?;
            let only_a_cut_call =
                cut_last_call && response.message.get_tool_call_blocks().len() == 1;
            if !only_a_cut_call {
                state.stop_policy.reset_max_tokens();
            }
            Ok(
                if !only_a_cut_call || state.stop_policy.count_max_tokens() {
                    action
                } else {
                    TurnAction::Break
                },
            )
        }
        StopReason::MaxTokens => Ok(handle_max_tokens_stop(state)),
        StopReason::StopSequence | StopReason::ContentFilter | StopReason::Error => {
            Ok(handle_terminal_stop())
        }
        StopReason::Cancelled | StopReason::Deadline => Ok(TurnAction::Break),
    }
}

async fn handle_tool_use_stop(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    state: &mut StreamingRunState,
    turn: u32,
    response: &CompletionResponse,
    execution: &ExecutionController,
) -> Result<TurnAction> {
    state.stop_policy.reset_max_tokens();
    run_tool_calls(agent, event_tx, state, turn, response, execution, false).await
}

async fn run_tool_calls(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    state: &mut StreamingRunState,
    turn: u32,
    response: &CompletionResponse,
    execution: &ExecutionController,
    cut_last_call: bool,
) -> Result<TurnAction> {
    state.stop_policy.tools_called();

    let first_new_tool_call = state.tool_calls.len();
    tool_pipeline::execute_tool_calls(
        agent,
        &mut state.tool_state,
        &response.message,
        event_tx,
        &mut state.tool_calls,
        tool_pipeline::ToolExecutionRunContext {
            turn,
            mode: state.mode,
            execution,
            cut_last_call,
        },
    )
    .await?;
    record_tool_batch_status(state, first_new_tool_call);

    if agent
        .runtime
        .tool_extensions
        .get::<mimir_types::GoalContext>()
        .and_then(|goal| goal.controller.snapshot())
        .is_some_and(|record| {
            matches!(
                record.phase,
                mimir_types::GoalPhase::Paused
                    | mimir_types::GoalPhase::Blocked
                    | mimir_types::GoalPhase::Cleared
            )
        })
    {
        return Ok(TurnAction::Break);
    }

    if state.stop_policy.detect_doom_loop(&state.tool_calls) {
        state.guidance.push_doom_loop();
        emit_status(agent, event_tx, "Repeated failing tool pattern detected").await;
    }
    Ok(TurnAction::ContinueImmediately)
}

fn record_tool_batch_status(state: &mut StreamingRunState, first_new_tool_call: usize) {
    let new_tool_calls = &state.tool_calls[first_new_tool_call..];
    let successful_status_update = new_tool_calls
        .iter()
        .any(|call| call.name == mimir_tools::tool_names::UPDATE_STATUS && !call.is_error);
    let successful_substantive_tool = new_tool_calls
        .iter()
        .any(|call| !call.is_error && is_substantive_tool_name(&call.name));
    state
        .status_reminder
        .record_tool_batch(successful_status_update, successful_substantive_tool);
}

fn answer_text(message: &mimir_types::Message) -> String {
    message
        .content_blocks()
        .into_iter()
        .filter_map(|block| match block {
            mimir_types::ContentBlock::Text { text, .. } => Some(text),
            _ => None,
        })
        .collect()
}

fn handle_max_tokens_stop(state: &mut StreamingRunState) -> TurnAction {
    if state.stop_policy.handle_max_tokens(&mut state.guidance) == StopDecision::Break {
        return handle_terminal_stop();
    }
    TurnAction::ContinueImmediately
}

fn stop_decision_action(decision: StopDecision) -> TurnAction {
    match decision {
        StopDecision::Continue => TurnAction::ContinueImmediately,
        StopDecision::Break => TurnAction::Break,
    }
}

fn handle_terminal_stop() -> TurnAction {
    match StopPolicy::handle_terminal_stop() {
        StopDecision::Continue => TurnAction::ContinueImmediately,
        StopDecision::Break => TurnAction::Break,
    }
}

#[cfg(test)]
mod tests;
