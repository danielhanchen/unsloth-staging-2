// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::agent::guest_interception_codec::{message_to_wit, tool_outcome_to_wit, usage_to_wit};

pub(crate) fn guest_observation(
    observation: &mimir_agent::SessionObservation,
) -> Result<Option<mimir_plugin::GuestObservation>, String> {
    let Some(event) = guest_observation_event(&observation.event)? else {
        return Ok(None);
    };
    Ok(Some(mimir_plugin::GuestObservation {
        sequence: observation.sequence,
        source: mimir_plugin::GuestObservationSource {
            session_id: observation.source.session_id.clone(),
            run_id: observation.source.run_id.clone(),
            agent_id: observation.source.agent_id.clone(),
            parent_agent_id: observation.source.parent_agent_id.clone(),
            turn: observation.source.turn,
            model_attempt: observation.source.model_attempt,
            tool_call_id: observation.source.tool_call_id.clone(),
        },
        event,
    }))
}

#[expect(
    clippy::too_many_lines,
    reason = "the exhaustive event conversion keeps native and WIT payload parity reviewable in one match"
)]
pub(super) fn guest_observation_event(
    event: &mimir_agent::events::SessionEvent,
) -> Result<Option<mimir_plugin::session_observation::Event>, String> {
    use mimir_agent::events::{
        ContextEvent, LifecycleEvent, PlanEvent, RunEvent, SessionEvent, StreamEvent, ToolEvent,
        TreeEvent, TreeNavigationOutcome, TurnEvent, UsageEvent,
    };
    use mimir_plugin::session_observation as guest;

    Ok(Some(match event {
        SessionEvent::Stream(event) => match event {
            StreamEvent::ContentBlockStart {
                index,
                block_type,
                id,
                name,
                presentation,
                provider_data,
            } => guest::Event::ContentBlockStart(guest::ContentBlockStart {
                index: usize_to_u64(*index),
                block_type: block_type.clone(),
                id: id.clone(),
                name: name.clone(),
                presentation: presentation.as_ref().map(guest_tool_presentation),
                provider_data_json: json_value(provider_data),
            }),
            StreamEvent::TextDelta { index, text } => {
                guest::Event::TextDelta(guest::IndexedValue {
                    index: usize_to_u64(*index),
                    value: text.clone(),
                })
            }
            StreamEvent::ThinkingDelta {
                index,
                thinking,
                kind,
            } => guest::Event::ThinkingDelta(guest::ThinkingDelta {
                index: usize_to_u64(*index),
                value: thinking.clone(),
                kind: match kind {
                    mimir_types::ThinkingKind::Hidden => guest::ThinkingKind::Hidden,
                    mimir_types::ThinkingKind::Summary => guest::ThinkingKind::Summary,
                    mimir_types::ThinkingKind::Full => guest::ThinkingKind::Full,
                },
            }),
            StreamEvent::InputJsonDelta {
                index,
                partial_json,
            } => guest::Event::InputJsonDelta(guest::IndexedValue {
                index: usize_to_u64(*index),
                value: partial_json.clone(),
            }),
            StreamEvent::ContentBlockStop { index } => {
                guest::Event::ContentBlockStop(guest::Indexed {
                    index: usize_to_u64(*index),
                })
            }
        },
        SessionEvent::Tool(event) => match event {
            ToolEvent::UserRequestReady {
                tool_call_id,
                request,
            } => guest::Event::UserRequestReady(guest::UserRequestReady {
                tool_call_id: tool_call_id.clone(),
                request: guest_user_request(request),
            }),
            ToolEvent::ApprovalRequested {
                id,
                name,
                questions,
            } => guest::Event::ToolApprovalRequested(guest::ToolApproval {
                id: id.clone(),
                name: name.clone(),
                questions: questions
                    .iter()
                    .map(|question| guest::ApprovalQuestion {
                        id: question.id.clone(),
                        prompt: question.prompt.clone(),
                        choices: question
                            .options
                            .iter()
                            .map(|choice| guest::ApprovalChoice {
                                label: choice.label.clone(),
                                description: choice.description.clone(),
                            })
                            .collect(),
                    })
                    .collect(),
            }),
            ToolEvent::ApprovalSettled { id } => guest::Event::ToolApprovalSettled(id.clone()),
            ToolEvent::Started {
                name,
                id,
                invocation_id,
                input,
                presentation,
                target_path,
            } => guest::Event::ToolStarted(guest::ToolStarted {
                name: name.clone(),
                id: id.clone(),
                invocation_id: invocation_id.clone(),
                input_json: json_value(input),
                presentation: guest_tool_presentation(presentation),
                target_path: target_path.clone(),
            }),
            ToolEvent::Finished(finished) => {
                guest::Event::ToolFinished(guest_finished_tool(finished))
            }
            ToolEvent::CompletionStatus { id, is_error } => {
                guest::Event::ToolCompletionStatus(guest::ToolStatus {
                    id: id.clone(),
                    is_error: *is_error,
                })
            }
            ToolEvent::OutputDelta(delta) => guest::Event::ToolOutputDelta(guest::ToolOutput {
                tool_call_id: delta.tool_call_id.clone(),
                output_stream: match delta.stream {
                    mimir_tools::ShellOutputStream::Stdout => "stdout",
                    mimir_tools::ShellOutputStream::Stderr => "stderr",
                }
                .to_string(),
                bytes: delta.bytes.clone(),
            }),
            ToolEvent::Progress { id, text } => guest::Event::ToolProgress(guest::ToolProgress {
                id: id.clone(),
                text: text.clone(),
            }),
            ToolEvent::Styled { id, style } => guest::Event::ToolStyled(guest::ToolStyled {
                id: id.clone(),
                style: crate::agent::guest_presentation_codec::row_style_to_wit(style),
            }),
            ToolEvent::ResultCompacted(compaction) => {
                guest::Event::ToolResultCompacted(guest::ToolCompaction {
                    stage: compaction.stage.as_str().to_string(),
                    reduction_kind: match compaction.kind {
                        mimir_agent::OutputReductionKind::GenericExcerpt => "generic_excerpt",
                    }
                    .to_string(),
                    tool_call_id: compaction.tool_call_id.clone(),
                    tool_name: compaction.tool_name.clone(),
                    original_bytes: compaction.original_bytes,
                    compacted_bytes: compaction.compacted_bytes,
                    strategy: compaction.strategy.clone(),
                    detail: compaction.detail.clone(),
                    profile_kind: compaction.profile_kind.clone(),
                    artifact_path: compaction.artifact_path.clone(),
                    artifact_strategy: compaction.artifact_strategy.clone(),
                })
            }
        },
        SessionEvent::Plan(event) => match event {
            PlanEvent::Proposed {
                id,
                session_id,
                markdown,
            } => guest::Event::PlanProposed(guest_plan(id, session_id, markdown)),
        },
        SessionEvent::Turn(event) => match event {
            TurnEvent::ModeSelected {
                mode,
                previous_mode,
            } => guest::Event::ModeSelected(guest::ModeSelected {
                mode: guest_mode(*mode),
                previous_mode: previous_mode.map(guest_mode),
            }),

            TurnEvent::InputAccepted { visible_text }
            | TurnEvent::SteeringApplied { visible_text, .. } => {
                guest::Event::InputAccepted(guest::InputAccepted {
                    text: visible_text.clone(),
                })
            }
            // Notices are plugin input, not an observable turn event.
            TurnEvent::PluginNoticesDelivered { .. } => return Ok(None),
            TurnEvent::Started { turn } => {
                guest::Event::TurnStarted(guest::TurnStarted { turn: *turn })
            }
            TurnEvent::Completed {
                turn,
                stop_reason,
                usage,
            } => guest::Event::TurnCompleted(guest::TurnCompleted {
                turn: *turn,
                stop_reason: guest_stop_reason(stop_reason).to_string(),
                usage: usage_to_wit(usage)?,
            }),
            TurnEvent::ModelRequestStarted {
                turn,
                message_count,
                token_estimate,
                system_prompt_tokens,
                tool_definitions_tokens,
                conversation_history_tokens,
                tool_results_tokens,
                attachments_tokens,
                request_local_guidance,
                acceptance_pack_ids,
                workspace_revision,
                current_validation_count,
                stale_validation_count,
                stable_instructions_hash,
                tool_schema_hash,
                prompt_cache_key_hash,
                provider_session_id_hash,
                ..
            } => guest::Event::ModelRequestStarted(guest::ModelRequestStarted {
                turn: *turn,
                message_count: usize_to_u64(*message_count),
                token_estimate: *token_estimate,
                system_prompt_tokens: *system_prompt_tokens,
                tool_definitions_tokens: *tool_definitions_tokens,
                conversation_history_tokens: *conversation_history_tokens,
                tool_results_tokens: *tool_results_tokens,
                attachments_tokens: *attachments_tokens,
                request_local_guidance: request_local_guidance.clone(),
                acceptance_pack_ids: acceptance_pack_ids.clone(),
                workspace_revision: *workspace_revision,
                current_validation_count: usize_to_u64(*current_validation_count),
                stale_validation_count: usize_to_u64(*stale_validation_count),
                stable_instructions_hash: stable_instructions_hash.clone(),
                tool_schema_hash: tool_schema_hash.clone(),
                prompt_cache_key_hash: prompt_cache_key_hash.clone(),
                provider_session_id_hash: provider_session_id_hash.clone(),
            }),
            TurnEvent::ModelResponseStarted { turn, model } => {
                guest::Event::ModelResponseStarted(guest::ModelResponseStarted {
                    turn: *turn,
                    model: model.clone(),
                })
            }
        },
        SessionEvent::Context(event) => match event {
            ContextEvent::Snapshot(snapshot) => {
                guest::Event::ContextSnapshot(guest::ContextSnapshot {
                    turn: snapshot.turn,
                    message_count: usize_to_u64(snapshot.message_count),
                    used_prompt_tokens: snapshot.usage.used_prompt_tokens,
                    confirmed_prompt_tokens: snapshot.usage.confirmed_prompt_tokens,
                    estimated_tail_tokens: snapshot.usage.estimated_tail_tokens,
                    provider_confirmed: snapshot.usage.provider_confirmed,
                    system_prompt_tokens: snapshot.system_prompt_tokens,
                    tool_definitions_tokens: snapshot.tool_definitions_tokens,
                    conversation_history_tokens: snapshot.conversation_history_tokens,
                    tool_results_tokens: snapshot.tool_results_tokens,
                    attachments_tokens: snapshot.attachments_tokens,
                    context_window: snapshot.context_window,
                    tool_result_chars: usize_to_u64(snapshot.tool_result_chars),

                    tool_results_by_tool: snapshot
                        .tool_results_by_tool
                        .iter()
                        .map(|stats| guest::ToolResultStats {
                            tool_name: stats.tool_name.clone(),
                            count: usize_to_u64(stats.count),
                            chars: usize_to_u64(stats.chars),
                        })
                        .collect(),
                })
            }
            ContextEvent::Checkpoint(checkpoint) => {
                guest::Event::HistoryCheckpoint(guest::Checkpoint {
                    trigger: guest_compaction_trigger(checkpoint.trigger).to_string(),
                    phase: guest_checkpoint_phase(checkpoint.phase).to_string(),
                    reason: checkpoint.reason.clone(),
                    duration_ms: checkpoint.duration_ms,

                    execution: checkpoint.execution.as_ref().map(guest_execution_snapshot),
                })
            }
            ContextEvent::CheckpointMeasurement(measurement) => {
                guest::Event::HistoryCheckpointMeasurement(guest::CheckpointMeasurement {
                    trigger: guest_compaction_trigger(measurement.trigger).to_string(),
                    cause: measurement.cause.clone(),
                    before_request_tokens: measurement.before_request_tokens,
                    after_request_tokens: measurement.after_request_tokens,

                    execution: guest_execution_snapshot(&measurement.execution),
                })
            }
            ContextEvent::Projection {
                projection,
                usage,
                context_window,
            } => guest::Event::ContextProjection(guest::ContextProjection {
                projection: guest_projection_snapshot(projection)?,
                context_window: *context_window,
                prompt_usage: guest_prompt_usage(usage),
            }),
            ContextEvent::TokenWarning { pct_used, state } => {
                guest::Event::TokenWarning(guest::TokenWarning {
                    pct_used: *pct_used,
                    state: match state {
                        mimir_agent::events::WarningState::Normal => "normal",
                        mimir_agent::events::WarningState::Warning => "warning",
                        mimir_agent::events::WarningState::Critical => "critical",
                    }
                    .to_string(),
                })
            }
        },
        SessionEvent::Tree(TreeEvent::NavigationFinished(outcome)) => {
            guest::Event::TreeNavigationFinished(match outcome {
                TreeNavigationOutcome::Succeeded {
                    projection,
                    editor_text,
                } => guest::TreeNavigation {
                    outcome: "succeeded".to_string(),
                    projection: Some(guest_projection_snapshot(projection)?),
                    editor_text: editor_text.clone(),
                    error: None,
                },
                TreeNavigationOutcome::Cancelled => guest::TreeNavigation {
                    outcome: "cancelled".to_string(),
                    projection: None,
                    editor_text: None,
                    error: None,
                },
                TreeNavigationOutcome::Failed(error) => guest::TreeNavigation {
                    outcome: "failed".to_string(),
                    projection: None,
                    editor_text: None,
                    error: Some(error.clone()),
                },
            })
        }
        SessionEvent::Usage(UsageEvent::Cumulative {
            request,
            cumulative,
        }) => guest::Event::CumulativeUsage(guest::CumulativeUsage {
            request: usage_to_wit(request)?,
            cumulative: usage_to_wit(cumulative)?,
        }),
        SessionEvent::Cache(decision) => guest::Event::CacheDecision(guest::CacheDecision {
            decision: guest_cache_decision(decision),
        }),
        SessionEvent::Lifecycle(event) => match event {
            LifecycleEvent::Loaded {
                session_id,
                message_count,
            } => guest::Event::SessionLoaded(guest::SessionLoaded {
                session_id: session_id.clone(),
                message_count: usize_to_u64(*message_count),
            }),
            LifecycleEvent::Saved { session_id } => {
                guest::Event::SessionSaved(guest::SessionSaved {
                    session_id: session_id.clone(),
                })
            }
        },
        SessionEvent::Run(event) => match event {
            // Journal projection triggers are host-internal.
            RunEvent::MessageCommitted { .. } => return Ok(None),
            RunEvent::Status(text) => guest::Event::Status(guest::Status { text: text.clone() }),
            RunEvent::ModelAttemptReset(reset) => {
                guest::Event::ModelAttemptReset(guest::ModelAttemptReset { turn: reset.turn })
            }
            RunEvent::ModelRetryScheduled(retry) => {
                guest::Event::ModelRetryScheduled(guest::ModelRetry {
                    attempt: retry.attempt,
                    max_attempts: retry.max_attempts,
                    delay_ms: duration_ms(retry.delay),
                    retry_after_ms: retry.retry_after.map(duration_ms),
                    reason: retry.reason.clone(),
                })
            }
            RunEvent::ExecutionStarted(execution) => {
                guest::Event::ExecutionStarted(guest_execution_snapshot(execution))
            }
            RunEvent::ExecutionFinished(execution) => {
                guest::Event::ExecutionFinished(guest_execution_summary(execution))
            }
            RunEvent::Error { message, .. } => guest::Event::RunError(guest::RunError {
                message: message.clone(),
            }),
            RunEvent::Complete(output) => guest::Event::RunComplete(guest::RunComplete {
                stop_reason: guest_stop_reason(&output.stop_reason).to_string(),
                message: message_to_wit(&output.message)?,
                usage: usage_to_wit(&output.usage)?,
                turns: output.turns,
                tool_calls: output.tool_calls.iter().map(guest_finished_tool).collect(),
                execution: guest_execution_summary(&output.execution),
                goal_completion: output.goal_completion.as_ref().map(guest_goal_completion),
            }),
        },
    }))
}

pub(super) fn guest_plan(
    id: &str,
    session_id: &str,
    markdown: &str,
) -> mimir_plugin::session_observation::Plan {
    let plan = mimir_types::PlanProposal::from_markdown(markdown);
    let (sections, stages) = plan.as_ref().map(guest_plan_parts).unwrap_or_default();
    mimir_plugin::session_observation::Plan {
        id: id.to_string(),
        session_id: session_id.to_string(),
        name: plan.map(|plan| plan.name).unwrap_or_default(),
        markdown: markdown.to_string(),
        sections,
        stages,
    }
}

pub(crate) fn guest_plan_parts(
    plan: &mimir_types::PlanProposal,
) -> (
    Vec<mimir_plugin::session_observation::PlanSection>,
    Vec<mimir_plugin::session_observation::PlanSection>,
) {
    (
        guest_plan_sections(plan.tabs.iter().map(|tab| (&tab.title, &tab.body))),
        guest_plan_sections(
            plan.delivery_steps
                .iter()
                .map(|stage| (&stage.title, &stage.body)),
        ),
    )
}

fn guest_plan_sections<'a>(
    sections: impl Iterator<Item = (&'a String, &'a String)>,
) -> Vec<mimir_plugin::session_observation::PlanSection> {
    sections
        .map(
            |(title, body)| mimir_plugin::session_observation::PlanSection {
                title: title.clone(),
                body: body.clone(),
            },
        )
        .collect()
}

pub(crate) fn guest_goal_completion(
    completion: &mimir_types::GoalCompletion,
) -> mimir_plugin::session_observation::GoalCompletion {
    mimir_plugin::session_observation::GoalCompletion {
        checklist: completion
            .checklist
            .iter()
            .map(|entry| mimir_plugin::session_observation::GoalRequirement {
                requirement: entry.requirement.clone(),
                evidence: entry.evidence.clone(),
            })
            .collect(),
        limitations: completion.limitations.clone(),
        completed_at: completion.completed_at.clone(),
    }
}

pub(super) fn guest_prompt_usage(
    usage: &mimir_agent::context_analyzer::PromptTokenUsage,
) -> mimir_plugin::session_observation::PromptTokenUsage {
    mimir_plugin::session_observation::PromptTokenUsage {
        used_prompt_tokens: usage.used_prompt_tokens,
        confirmed_prompt_tokens: usage.confirmed_prompt_tokens,
        estimated_tail_tokens: usage.estimated_tail_tokens,
        provider_confirmed: usage.provider_confirmed,
    }
}

fn guest_mode(mode: mimir_types::SessionMode) -> mimir_plugin::session_observation::Mode {
    use mimir_plugin::session_observation::Mode;
    match mode {
        mimir_types::SessionMode::Build => Mode::Build,
        mimir_types::SessionMode::Plan => Mode::Plan,
    }
}

pub(super) fn guest_projection_snapshot(
    projection: &mimir_memory::SessionProjectionSnapshot,
) -> Result<mimir_plugin::session_observation::ProjectionSnapshot, String> {
    Ok(mimir_plugin::session_observation::ProjectionSnapshot {
        session_id: projection.session_id.clone(),
        generation: projection.generation,
        active_leaf: guest_leaf(&projection.active_leaf),
        projected_entry_count: usize_to_u64(projection.projected_entries.len()),
        model_messages: projection
            .model_messages
            .iter()
            .map(message_to_wit)
            .collect::<Result<_, _>>()?,
        display_item_count: usize_to_u64(projection.display_items.len()),
        mode: projection.mode.map(guest_mode),
        cumulative_usage: usage_to_wit(&projection.usage)?,
    })
}

pub(crate) fn guest_stop_reason(reason: &mimir_types::StopReason) -> &'static str {
    match reason {
        mimir_types::StopReason::EndTurn => "end_turn",
        mimir_types::StopReason::MaxTokens => "max_tokens",
        mimir_types::StopReason::ToolUse => "tool_use",
        mimir_types::StopReason::StopSequence => "stop_sequence",
        mimir_types::StopReason::ContentFilter => "content_filter",
        mimir_types::StopReason::Cancelled => "cancelled",
        mimir_types::StopReason::Deadline => "deadline",
        mimir_types::StopReason::Error => "error",
    }
}

pub(super) fn guest_terminal_cause(
    cause: mimir_types::ExecutionTerminalCause,
) -> mimir_plugin::session_observation::ExecutionTerminalCause {
    use mimir_plugin::session_observation::ExecutionTerminalCause as GuestCause;

    match cause {
        mimir_types::ExecutionTerminalCause::Completed => GuestCause::Completed,
        mimir_types::ExecutionTerminalCause::UserCancelled => GuestCause::UserCancelled,
        mimir_types::ExecutionTerminalCause::ParentCancelled => GuestCause::ParentCancelled,
        mimir_types::ExecutionTerminalCause::Deadline => GuestCause::Deadline,
        mimir_types::ExecutionTerminalCause::ProviderFailure => GuestCause::ProviderFailure,
        mimir_types::ExecutionTerminalCause::Error => GuestCause::Error,
    }
}

pub(super) fn guest_budget_source(
    source: mimir_types::ExecutionBudgetSource,
) -> mimir_plugin::session_observation::ExecutionBudgetSource {
    use mimir_plugin::session_observation::ExecutionBudgetSource as GuestSource;

    match source {
        mimir_types::ExecutionBudgetSource::InteractiveUnbounded => {
            GuestSource::InteractiveUnbounded
        }
        mimir_types::ExecutionBudgetSource::ConfiguredRoot => GuestSource::ConfiguredRoot,
        mimir_types::ExecutionBudgetSource::SubagentAllocation => GuestSource::SubagentAllocation,
    }
}

pub(super) fn guest_execution_snapshot(
    execution: &mimir_agent::ExecutionSnapshot,
) -> mimir_plugin::session_observation::ExecutionSnapshot {
    mimir_plugin::session_observation::ExecutionSnapshot {
        elapsed_ms: execution.elapsed_ms,
        remaining_ms: execution.remaining_ms,
        hard_deadline_reached: execution.hard_deadline_reached,
        model_calls: execution.model_calls,
        tool_calls: execution.tool_calls,
        budget_source: guest_budget_source(execution.budget_source),
        finalization_reserve_active: execution.finalization_reserve_active,
    }
}

pub(super) fn guest_execution_summary(
    execution: &mimir_agent::ExecutionSummary,
) -> mimir_plugin::session_observation::ExecutionSummary {
    mimir_plugin::session_observation::ExecutionSummary {
        budget_source: guest_budget_source(execution.budget_source),
        budget_limit_ms: execution.budget_limit_ms,
        started_at: execution.started_at.clone(),
        deadline_at: execution.deadline_at.clone(),
        consumed_ms: execution.consumed_ms,
        terminal_cause: guest_terminal_cause(execution.terminal_cause),
        model_calls: execution.model_calls,
        tool_calls: execution.tool_calls,
    }
}

pub(super) fn guest_compaction_trigger(
    trigger: mimir_memory::SessionCompactionTrigger,
) -> &'static str {
    match trigger {
        mimir_memory::SessionCompactionTrigger::Automatic => "automatic",
        mimir_memory::SessionCompactionTrigger::Manual => "manual",
        mimir_memory::SessionCompactionTrigger::PlanHandoff => "plan_handoff",
    }
}

pub(super) fn guest_checkpoint_phase(
    phase: mimir_agent::events::HistoryCheckpointPhase,
) -> &'static str {
    match phase {
        mimir_agent::events::HistoryCheckpointPhase::Running => "running",
        mimir_agent::events::HistoryCheckpointPhase::Applied => "applied",
        mimir_agent::events::HistoryCheckpointPhase::Skipped => "skipped",
        mimir_agent::events::HistoryCheckpointPhase::Failed => "failed",
    }
}

pub(super) fn guest_leaf(leaf: &mimir_memory::SessionLeafTarget) -> String {
    match leaf {
        mimir_memory::SessionLeafTarget::Default => "default".to_string(),
        mimir_memory::SessionLeafTarget::Root => "root".to_string(),
        mimir_memory::SessionLeafTarget::Entry(id) => format!("entry:{id}"),
    }
}

pub(super) fn guest_cache_decision(decision: &mimir_types::CacheDecision) -> String {
    let transport = match decision.transport {
        mimir_types::CacheTransport::Websocket => "websocket",
        mimir_types::CacheTransport::Sse => "sse",
    };
    let continuation = match decision.continuation {
        mimir_types::CacheContinuation::Full => "full",
        mimir_types::CacheContinuation::Delta => "delta",
    };
    let reset = decision.reset_reason.map(|reason| match reason {
        mimir_types::CacheResetReason::RequestChangedOrHistoryNotAppendOnly => {
            "request_changed_or_history_not_append_only"
        }
        mimir_types::CacheResetReason::PreviousResponseNotFound => "previous_response_not_found",
        mimir_types::CacheResetReason::WebsocketFallback => "websocket_fallback",
        mimir_types::CacheResetReason::WebsocketRetry => "websocket_retry",
        mimir_types::CacheResetReason::ConnectionExpired => "connection_expired",
        mimir_types::CacheResetReason::BusySessionFallback => "busy_session_fallback",
    });
    format!(
        "transport={transport};continuation={continuation};websocket_reused={};reset={}",
        decision.websocket_reused,
        reset.unwrap_or("none")
    )
}

pub(super) fn guest_tool_presentation(
    presentation: &mimir_tools::ToolPresentation,
) -> mimir_plugin::session_observation::ToolPresentation {
    crate::agent::guest_presentation_codec::presentation_to_wit(presentation)
}

pub(super) fn guest_finished_tool(
    finished: &mimir_agent::FinishedTool,
) -> mimir_plugin::session_observation::ToolFinished {
    mimir_plugin::session_observation::ToolFinished {
        name: finished.name.clone(),
        id: finished.id.clone(),
        input_json: json_value(&finished.input),
        output: finished.result.clone(),
        model_output: finished.model_result.clone(),
        outcome: tool_outcome_to_wit(&finished.outcome),
        details_json: json_value(&finished.details),
        output_profile: crate::agent::guest_presentation_codec::output_profile_to_wit(
            &finished.output_profile,
        ),
        presentation: guest_tool_presentation(&finished.presentation),
        invocation_id: finished.invocation_id.clone(),
        display_content: finished
            .display_content
            .iter()
            .map(crate::agent::guest_presentation_codec::display_to_wit)
            .collect(),
        duration_ms: finished.duration_ms(),
    }
}

pub(super) fn json_value(value: &serde_json::Value) -> String {
    serde_json::to_string(value).expect("JSON values are always serializable")
}

pub(super) fn duration_ms(duration: std::time::Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

pub(super) fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

pub(crate) fn guest_user_request(
    request: &mimir_tools::ask_user::UserRequest,
) -> mimir_plugin::session_observation::UserRequest {
    use mimir_plugin::session_observation as guest;
    guest::UserRequest {
        id: request.id.clone(),
        questions: request.questions.iter().map(guest_question).collect(),
    }
}

pub(crate) fn guest_question(
    question: &mimir_tools::ask_user::AskUserQuestion,
) -> mimir_plugin::session_observation::Question {
    use mimir_plugin::session_observation as guest;
    guest::Question {
        id: question.id.clone(),
        prompt: question.prompt.clone(),
        allow_multiple: question.allow_multiple,
        options: question
            .options
            .iter()
            .map(|option| guest::QuestionOption {
                label: option.label.clone(),
                description: option.description.clone(),
            })
            .collect(),
    }
}
