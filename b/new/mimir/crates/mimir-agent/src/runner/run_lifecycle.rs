// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::{
    Agent, AgentOutput, ExecutionController, ExecutionSummary, ExecutionTerminalCause, RunInput,
};
use mimir_memory::{
    PromptCommandStatus, RunLifecycleStatus, SessionAppendItem, SessionAppendOutcome,
    SessionAppendParent, SessionPromptCommand, SessionRunLifecycle,
};
use mimir_types::{MimirError, Result, Role, StopReason, TaskIntent};

use super::{
    context_events::{emit_turn_start, record_cancelled_model_turn},
    history, request,
};
pub(super) struct RunLifecycleScope {
    prompt_command_id: String,
    run_id: String,
    prompt: SessionPromptCommand,
    starting_auxiliary_usage: mimir_types::Usage,
}

impl RunLifecycleScope {
    pub(super) async fn start(
        agent: &Agent,
        input: &RunInput,
        execution: &ExecutionController,
        starting_auxiliary_usage: mimir_types::Usage,
    ) -> Result<Self> {
        let command_id = input.prompt_command_id().map_or_else(
            || format!("prompt-{}", uuid::Uuid::new_v4()),
            ToOwned::to_owned,
        );
        let run_id = format!("run-{}", uuid::Uuid::new_v4());
        let prompt = input.prompt_command(command_id.clone(), PromptCommandStatus::Started);
        let plan = implementation_transition(
            agent,
            &prompt.task_intent,
            mimir_memory::PlanLifecycleStatus::Implementing,
        );
        let mut entries = vec![
            SessionAppendItem::PromptCommand(prompt.clone()),
            SessionAppendItem::RunLifecycle(run_lifecycle_record(
                run_id.clone(),
                RunLifecycleStatus::Started,
                command_id.clone(),
                &execution.finish(ExecutionTerminalCause::Completed),
                &mimir_types::Usage::default(),
            )),
        ];
        if let Some(plan) = &plan {
            entries.push(SessionAppendItem::PlanLifecycle(plan.clone()));
        }
        append_session_entries(agent, entries).await?;
        if let Some(plan) = plan {
            *agent.runtime.latest_plan_lifecycle.lock() = Some(plan);
        }
        Ok(Self {
            prompt_command_id: command_id,
            run_id,
            prompt,
            starting_auxiliary_usage,
        })
    }

    pub(super) async fn finish(
        &self,
        agent: &Agent,
        result: &Result<AgentOutput>,
        execution: &ExecutionController,
    ) -> Result<()> {
        let status = run_lifecycle_status(result);
        let mut prompt = self.prompt.clone();
        prompt.status = prompt_command_terminal_status(result);
        let summary = result.as_ref().map_or_else(
            |error| execution.finish(terminal_cause_for_error(error)),
            |output| output.execution.clone(),
        );
        let auxiliary_run_usage = agent
            .auxiliary_usage()
            .saturating_difference(&self.starting_auxiliary_usage);
        let plan = result
            .as_ref()
            .ok()
            .filter(|output| {
                matches!(
                    output.stop_reason,
                    StopReason::EndTurn | StopReason::StopSequence
                )
            })
            .and_then(|_| {
                implementation_transition(
                    agent,
                    &prompt.task_intent,
                    mimir_memory::PlanLifecycleStatus::Completed,
                )
            });
        let mut entries = vec![
            SessionAppendItem::RunLifecycle(run_lifecycle_record(
                self.run_id.clone(),
                status,
                self.prompt_command_id.clone(),
                &summary,
                &auxiliary_run_usage,
            )),
            SessionAppendItem::PromptCommand(prompt),
        ];
        if let Some(plan) = &plan {
            entries.push(SessionAppendItem::PlanLifecycle(plan.clone()));
        }
        append_session_entries(agent, entries).await?;
        if let Some(plan) = plan {
            *agent.runtime.latest_plan_lifecycle.lock() = Some(plan);
        }

        Ok(())
    }
}

fn implementation_transition(
    agent: &Agent,
    intent: &TaskIntent,
    status: mimir_memory::PlanLifecycleStatus,
) -> Option<mimir_memory::SessionPlanLifecycle> {
    let TaskIntent::PlanImplement { artifact, .. } = intent else {
        return None;
    };
    let mut lifecycle = agent.runtime.latest_plan_lifecycle.lock().clone()?;
    if lifecycle.artifact.plan_id != artifact.plan_id
        || !matches!(
            lifecycle.status,
            mimir_memory::PlanLifecycleStatus::Accepted
                | mimir_memory::PlanLifecycleStatus::Implementing
        )
    {
        return None;
    }
    lifecycle.status = status;
    Some(lifecycle)
}

async fn append_session_entries(
    agent: &Agent,
    entries: Vec<SessionAppendItem>,
) -> Result<SessionAppendOutcome> {
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(SessionAppendOutcome::default());
    };
    let outcome = memory
        .append_entries(session_id, SessionAppendParent::Active, &entries)
        .await
        .map_err(MimirError::from)?;
    Ok(outcome)
}

fn run_lifecycle_record(
    run_id: String,
    status: RunLifecycleStatus,
    prompt_command_id: String,
    summary: &ExecutionSummary,
    usage: &mimir_types::Usage,
) -> SessionRunLifecycle {
    let started = status == RunLifecycleStatus::Started;
    SessionRunLifecycle {
        run_id,
        status,
        prompt_command_id,
        budget_source: summary.budget_source,
        budget_limit_ms: summary.budget_limit_ms,
        started_at: summary.started_at.clone(),
        deadline_at: summary.deadline_at.clone(),
        finished_at: (!started).then(utc_now),

        terminal_cause: (!started).then_some(summary.terminal_cause),
        consumed_ms: if started { 0 } else { summary.consumed_ms },
        model_calls: if started { 0 } else { summary.model_calls },
        tool_calls: if started { 0 } else { summary.tool_calls },
        auxiliary_usage: if started {
            mimir_types::Usage::default()
        } else {
            usage.clone()
        },
    }
}

pub(super) async fn reconcile_interrupted_run(agent: &Agent) -> Result<()> {
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(());
    };
    let active_leaf = memory.active_leaf_target(session_id).await?;
    let projection = memory.project_session(session_id, active_leaf).await?;
    let Some(mut lifecycle) = projection
        .run_lifecycle
        .clone()
        .filter(|run| run.status == RunLifecycleStatus::Started)
    else {
        return Ok(());
    };
    lifecycle.status = RunLifecycleStatus::Interrupted;

    lifecycle.finished_at = Some(utc_now());
    lifecycle.terminal_cause = Some(ExecutionTerminalCause::ParentCancelled);
    let mut entries = vec![SessionAppendItem::RunLifecycle(lifecycle.clone())];
    if let Some(mut command) = projection
        .prompt_commands
        .iter()
        .find(|command| {
            command.command_id == lifecycle.prompt_command_id
                && command.status == PromptCommandStatus::Started
        })
        .cloned()
    {
        command.status = PromptCommandStatus::Cancelled;
        entries.push(SessionAppendItem::PromptCommand(command));
    }
    append_session_entries(agent, entries).await?;
    Ok(())
}

pub(super) fn terminal_cause_for_stop_reason(
    reason: &StopReason,
    execution: &ExecutionController,
) -> ExecutionTerminalCause {
    match reason {
        StopReason::Cancelled => execution.cancelled_cause(),
        StopReason::Deadline => ExecutionTerminalCause::Deadline,
        StopReason::Error | StopReason::ContentFilter => ExecutionTerminalCause::ProviderFailure,
        StopReason::EndTurn
        | StopReason::MaxTokens
        | StopReason::ToolUse
        | StopReason::StopSequence => ExecutionTerminalCause::Completed,
    }
}

pub(super) const fn terminal_cause_for_error(error: &MimirError) -> ExecutionTerminalCause {
    match error {
        MimirError::Cancelled => ExecutionTerminalCause::ParentCancelled,
        MimirError::Auth(_)
        | MimirError::Http(_)
        | MimirError::Provider(_)
        | MimirError::ProviderStatus { .. }
        | MimirError::ProviderStream { .. }
        | MimirError::RateLimit { .. }
        | MimirError::ContextOverflow { .. } => ExecutionTerminalCause::ProviderFailure,
        _ => ExecutionTerminalCause::Error,
    }
}

fn utc_now() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

pub(super) fn run_lifecycle_status(result: &Result<AgentOutput>) -> RunLifecycleStatus {
    match result {
        Ok(output)
            if output.stop_reason == StopReason::Cancelled
                && output.execution.terminal_cause == ExecutionTerminalCause::ParentCancelled =>
        {
            RunLifecycleStatus::Interrupted
        }
        Ok(output) if output.stop_reason == StopReason::Cancelled => RunLifecycleStatus::Cancelled,
        Ok(output) if output.stop_reason == StopReason::Deadline => RunLifecycleStatus::Deadline,
        Ok(_) => RunLifecycleStatus::Completed,
        Err(MimirError::Cancelled) => RunLifecycleStatus::Interrupted,
        Err(_) => RunLifecycleStatus::Errored,
    }
}

pub(super) fn prompt_command_terminal_status(result: &Result<AgentOutput>) -> PromptCommandStatus {
    match result {
        Ok(output) if output.stop_reason == StopReason::Cancelled => PromptCommandStatus::Cancelled,
        Ok(output) if output.stop_reason == StopReason::Deadline => PromptCommandStatus::Errored,
        Ok(_) => PromptCommandStatus::Completed,
        Err(MimirError::Cancelled) => PromptCommandStatus::Cancelled,
        Err(_) => PromptCommandStatus::Errored,
    }
}
/// Binds planning to the durable branch, even without TUI plan state, and follow-ups to the accepted plan.
pub(super) async fn prepare_plan_input_for_run(
    agent: &Agent,
    input: RunInput,
    requested_mode: crate::SessionMode,
) -> Result<RunInput> {
    let planning = input.targets_plan(requested_mode);
    let continuing_implementation = requested_mode == crate::SessionMode::Build
        && matches!(input.task_intent(), TaskIntent::Task);
    if !planning && !continuing_implementation {
        return Ok(input);
    }
    if let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    {
        let target = memory.active_leaf_target(session_id).await?;
        let projection = memory.project_session(session_id, target).await?;
        agent.restore_plan_lifecycle(&projection);
    }
    if planning {
        return Ok(input);
    }
    let lifecycle = agent.runtime.latest_plan_lifecycle.lock().clone();
    match lifecycle {
        Some(lifecycle) if lifecycle.status == mimir_memory::PlanLifecycleStatus::Implementing => {
            Ok(input.with_task_intent(TaskIntent::PlanImplement {
                artifact: lifecycle.artifact,
                context: mimir_types::AcceptedPlanContext::CurrentSession,
            }))
        }
        _ => Ok(input),
    }
}

pub(super) async fn record_cancelled_turn_if_needed(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    turn: u32,
) -> Result<()> {
    if latest_user_has_no_cancelled_assistant_after(agent) {
        emit_turn_start(agent, event_tx, turn).await;
        let model = agent.model.model.as_deref().unwrap_or("claude-sonnet-4-6");
        let response = request::cancelled_response(model);
        record_cancelled_model_turn(agent, event_tx, turn, &response).await?;
    }
    Ok(())
}

fn latest_user_has_no_cancelled_assistant_after(agent: &Agent) -> bool {
    let messages = agent.conversation.messages.lock();
    let Some(user_index) = messages
        .iter()
        .rposition(|message| message.role() == Role::User)
    else {
        return false;
    };
    !messages[user_index.saturating_add(1)..]
        .iter()
        .any(|message| {
            matches!(
                message,
                mimir_types::Message::Assistant(assistant)
                    if assistant.stop_reason == Some(StopReason::Cancelled)
            )
        })
}

pub(super) async fn complete_cancelled_before_turn(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    execution: &ExecutionController,
) -> Result<AgentOutput> {
    record_cancelled_turn_if_needed(agent, event_tx, 1).await?;
    history::emit_session_saved(agent, event_tx);
    let response =
        request::cancelled_response(agent.model.model.as_deref().unwrap_or("claude-sonnet-4-6"));
    Ok(AgentOutput {
        message: response.message,
        usage: response.usage,
        stop_reason: StopReason::Cancelled,
        turns: 1,
        tool_calls: Vec::new(),
        execution: execution.finish(execution.cancelled_cause()),
        goal_completion: None,
    })
}
