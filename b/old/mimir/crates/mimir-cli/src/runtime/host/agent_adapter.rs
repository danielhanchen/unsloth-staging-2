// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{Result, SessionMode, SubagentRunStatus, SubagentRuns};
use crate::subagents::runs::ControlSource::Parent;

pub(super) fn guest_agent_brief(
    brief: mimir_plugin::AgentRunBrief,
) -> Result<mimir_types::SubagentBrief, String> {
    mimir_types::SubagentBrief {
        objective: brief.objective,
        scope: brief.scope,
        known_findings: brief.known_findings,
        constraints: brief.constraints,
        acceptance_criteria: brief.acceptance_criteria,
        verification: brief.verification,
    }
    .normalize()
}

/// Contributions stay hidden until the activation's publication gate settles.
pub(super) fn guest_agent_profile_contribution(
    catalog: mimir_agent::profiles::AgentProfileCatalog,
) -> impl Fn(
    String,
    String,
    mimir_plugin::GuestAgentProfile,
    std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> Result<mimir_plugin::AgentProfileRegistration, String>
+ Send
+ Sync
+ 'static {
    move |plugin_id, activation, profile, publication| {
        let owner = mimir_agent::profiles::AgentProfileOwner::guest(plugin_id, activation);
        let descriptor = crate::subagents::runtime::guest_profile_descriptor(profile)?;
        let contribution = catalog
            .add_guest_batch(owner.clone(), vec![descriptor], publication)
            .map_err(|error| error.to_string())?
            .remove(0);
        let generation = contribution.generation().clone();
        let generation_label = generation.to_string();
        let withdraw = catalog.clone();
        Ok(mimir_plugin::AgentProfileRegistration::new(
            generation_label,
            move || async move {
                withdraw
                    .withdraw(&owner, &generation)
                    .map_err(|error| error.to_string())
            },
        ))
    }
}

pub(super) fn guest_agent_parent_context(
    brief: &mimir_types::SubagentBrief,
    mode: SessionMode,
) -> mimir_agent::DelegationContextSnapshot {
    let task_intent = match mode {
        SessionMode::Build => mimir_types::TaskIntent::Task,
        SessionMode::Plan => mimir_types::TaskIntent::Mode { mode },
    };
    mimir_agent::DelegationContextSnapshot {
        current_request: brief.objective.clone(),
        references: Vec::new(),
        skills: Vec::new(),
        task_intent,
        plan_markdown: None,
        plan_artifact: None,
        issue_updates: Vec::new(),
        parent_mode: mode,
    }
}

pub(super) fn guest_agent_status(status: SubagentRunStatus) -> mimir_plugin::AgentRunStatus {
    match status {
        SubagentRunStatus::Queued => mimir_plugin::AgentRunStatus::Queued,
        SubagentRunStatus::Running => mimir_plugin::AgentRunStatus::Running,
        SubagentRunStatus::Completed => mimir_plugin::AgentRunStatus::Completed,
        SubagentRunStatus::Failed => mimir_plugin::AgentRunStatus::Failed,
        SubagentRunStatus::Deadline => mimir_plugin::AgentRunStatus::Deadline,
        SubagentRunStatus::Stopped => mimir_plugin::AgentRunStatus::Cancelled,
        SubagentRunStatus::Interrupted => mimir_plugin::AgentRunStatus::Interrupted,
    }
}

pub(super) fn guest_agent_observation(
    snapshot: crate::subagents::runs::SubagentSnapshot,
) -> mimir_plugin::AgentRunObservation {
    mimir_plugin::AgentRunObservation {
        run_id: snapshot.id,
        attempt: snapshot.attempt,
        profile: snapshot.agent,
        description: snapshot.description,
        status: guest_agent_status(snapshot.status),
        background: snapshot.background,
        turns: snapshot.turns,
        tool_uses: snapshot.tool_uses,
        tokens: snapshot.tokens,
        activity: snapshot.activity,
    }
}

pub(super) fn guest_agent_outcome(
    outcome: crate::subagents::runs::SubagentOutcome,
) -> mimir_plugin::AgentRunOutcome {
    let usage = outcome.usage;
    mimir_plugin::AgentRunOutcome {
        run_id: outcome.snapshot.id,
        status: guest_agent_status(outcome.snapshot.status),
        output: outcome.result,
        error: outcome.error,
        changed_files: outcome.changed_files,
        usage: mimir_plugin::AgentRunUsage {
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
            reasoning_tokens: usage.reasoning_tokens,
            cache_read_tokens: usage.cache_read_tokens,
            cache_write_tokens: usage.cache_write_tokens,
            total_tokens: usage.total(),
        },
    }
}

fn guest_guidance_delivery(
    delivery: &crate::subagents::runs::AttemptDelivery,
) -> Result<(), String> {
    match delivery.refused {
        None => Ok(()),
        Some(reason) => Err(format!(
            "Guidance not delivered ({reason:?}); current attempt {} is {}. Reassess before sending further guidance.",
            delivery.snapshot.attempt,
            delivery.snapshot.status.as_str(),
        )),
    }
}

pub(super) fn guest_agent_attempt(
    brief: mimir_types::SubagentBrief,
    description: String,
    background: bool,
    operation: crate::subagents::assignment::DelegationOperation,
    context: &mimir_plugin::AgentRunCallContext,
    mode: SessionMode,
) -> crate::subagents::runs::SubagentAttemptRequest {
    crate::subagents::runs::SubagentAttemptRequest {
        parent_context: guest_agent_parent_context(&brief, mode),
        brief,
        description,
        operation,
        relations: crate::subagents::assignment::DelegationRelations::default(),
        run_in_background: background,
        parent_invocation_deadline: context.deadline.map(mimir_tools::InvocationDeadline::new),
        parent_invocation_id: Some(context.operation_id.clone()),
    }
}

pub(super) fn guest_agent_run_service(
    runs: SubagentRuns,
    session: std::sync::Arc<std::sync::RwLock<super::SessionPersistenceContext>>,
) -> impl Fn(
    mimir_plugin::AgentRunRequest,
    mimir_plugin::AgentRunCallContext,
) -> Result<mimir_plugin::AgentRun, String>
+ Send
+ Sync
+ 'static {
    move |request, context| {
        let mode = session
            .read()
            .expect("session persistence context lock poisoned")
            .mode;
        let brief = guest_agent_brief(request.brief)?;
        let reasoning_level = request
            .reasoning_level
            .as_deref()
            .map(|value| {
                crate::session::ThinkingEffort::parse(value)
                    .ok_or_else(|| format!("unsupported reasoning level `{value}`"))
            })
            .transpose()?;
        let run_id = runs.launch_request(crate::subagents::runs::SubagentRequest {
            agent: request.profile,
            launch_overrides: crate::subagents::runs::SubagentLaunchOverrides {
                model: request.model,
                reasoning_level,
            },
            attempt: guest_agent_attempt(
                brief,
                request.description,
                request.background,
                crate::subagents::assignment::DelegationOperation::Launch,
                &context,
                mode,
            ),
            plan_mode: mode == SessionMode::Plan,
        })?;
        let run_id = run_id.id;

        let owner = (context.plugin_id, context.activation_id);
        let observe_runs = runs.clone();
        let observe_id = run_id.clone();
        let continue_session = session.clone();
        let continue_runs = runs.clone();
        let continue_id = run_id.clone();
        let continue_owner = owner.clone();
        let steer_runs = runs.clone();
        let steer_id = run_id.clone();
        let cancel_runs = runs.clone();
        let cancel_id = run_id.clone();
        let collect_runs = runs.clone();
        let collect_id = run_id.clone();
        let wait_runs = runs.clone();
        let wait_id = run_id.clone();
        Ok(mimir_plugin::AgentRun::new(
            run_id,
            move || {
                observe_runs
                    .snapshot(&observe_id)
                    .map(guest_agent_observation)
                    .ok_or_else(|| format!("unknown Agent Runtime run `{observe_id}`"))
            },
            move |request, context| {
                if (context.plugin_id.as_str(), context.activation_id.as_str())
                    != (continue_owner.0.as_str(), continue_owner.1.as_str())
                {
                    return Err("Agent Runtime run belongs to another Activation".to_string());
                }
                let mode = continue_session
                    .read()
                    .expect("session persistence context lock poisoned")
                    .mode;
                let brief = guest_agent_brief(request.brief)?;
                continue_runs.continue_handle(
                    &continue_id,
                    guest_agent_attempt(
                        brief,
                        request.description,
                        request.background,
                        crate::subagents::assignment::DelegationOperation::Continue {
                            worker: continue_id.clone(),
                        },
                        &context,
                        mode,
                    ),
                )?;
                Ok(())
            },
            move |attempt, message| {
                let delivery = steer_runs.steer(&steer_id, attempt, message, Parent)?;
                guest_guidance_delivery(&delivery)
            },
            // A plugin's run handle stops whichever attempt it last admitted.
            move || {
                let run = cancel_runs.snapshot(&cancel_id).ok_or("unknown run")?;
                cancel_runs.stop(&cancel_id, run.attempt, Parent).map(drop)
            },
            move || {
                collect_runs
                    .outcome(&collect_id)
                    .map(|outcome| outcome.map(guest_agent_outcome))
            },
            move || {
                let runs = wait_runs.clone();
                let run_id = wait_id.clone();
                async move { runs.wait(&run_id).await.map(|_| ()) }
            },
        ))
    }
}
