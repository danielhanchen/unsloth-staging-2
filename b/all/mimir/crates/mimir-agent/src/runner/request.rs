// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::time::Duration;

use mimir_provider::{
    CompletionInstructions, CompletionOutcome, CompletionRequest, CompletionResponse,
    CompletionStream, CompletionTerminal, StreamAccumulator,
};
use mimir_types::{
    Message, MessageContent, MessageMetadata, MimirError, ProviderFailure, Result, StopReason,
    StreamEvent as ProviderStreamEvent, Usage,
};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent, ExecutionController, SessionMode,
    contract::{AgentContractOptions, ContractBlock, RequestGuidance, render_agent_contract},
    events::{AgentControl, SessionEvent},
};

use super::{
    cancel,
    context_events::{emit_agent_event, emit_required_agent_event, record_auxiliary_usage_event},
    execution_state,
    tool_invocation::tool_presentation,
};

/// Primary requests share one lane: modes and goals append runtime context.
const PRIMARY_CACHE_LANE: &str = "primary";

pub(super) const ASSISTANT_RETRY_MAX_RETRIES: u32 = 3;
/// A failed stream attempt commits nothing, so replaying it repeats no tool side effects.
pub(super) const STREAM_ATTEMPT_MAX_RETRIES: u32 = 3;
const ASSISTANT_RETRY_BASE_DELAY: Duration = Duration::from_secs(2);
/// Transient stream breaks usually clear at once, so the first retry waits less.
const STREAM_RETRY_BASE_DELAY: Duration = Duration::from_secs(1);
const ASSISTANT_RETRY_MAX_DELAY: Duration = Duration::from_mins(1);
const PLAN_CONTEXT_NAME_CHARS: usize = 500;

/// Must exceed the built-in providers' five-minute idle timeout so their retryable failure wins first.
pub(super) const MODEL_PROGRESS_TIMEOUT: Duration = Duration::from_mins(10);

pub(super) struct CompletionRequestBundle {
    pub(super) request: CompletionRequest,
    pub(super) model: String,
    pub(super) message_count: usize,
    pub(super) model_selection: mimir_provider::catalog::CatalogModel,
    pub(super) pending_runtime_context: bool,

    pub(super) tool_snapshot: mimir_tools::ToolCatalogSnapshot,

    pub(super) prompt_context: mimir_tools::prompt_context::PromptContextSnapshot,
}

pub(super) struct StreamRequestContext<'a> {
    pub(super) event_tx: &'a crate::SessionEventEmitter,

    pub(super) tool_snapshot: &'a mimir_tools::ToolCatalogSnapshot,
    pub(super) control_rx: &'a mut mpsc::Receiver<AgentControl>,
    pub(super) grant: Option<crate::execution::RunnerGrant>,
    pub(super) turn: u32,

    pub(super) run_cancel: &'a CancellationToken,
    pub(super) graceful_cancel: &'a CancellationToken,
    pub(super) model: &'a str,
    pub(super) provider_id: &'a str,
    pub(super) usage_source: mimir_memory::UsageSource,
}

#[derive(Debug)]
pub(super) enum ModelAttemptError {
    Cancelled {
        graceful: bool,
        response: Option<CompletionResponse>,
    },

    Boundary {
        boundary: crate::execution::ExecutionBoundary,
        response: Option<CompletionResponse>,
    },
    Fatal(MimirError),
    Failed {
        error: MimirError,
        semantic_output: bool,
    },
}

pub(super) fn build_completion_request_with_prompt_context(
    agent: &Agent,
    messages: Vec<Message>,
    request_guidance: Vec<RequestGuidance>,
    mode: SessionMode,
    execution: &ExecutionController,
    prompt_context: mimir_tools::prompt_context::PromptContextSnapshot,
) -> Result<CompletionRequestBundle> {
    let model = super::resolved_model(agent);
    let last_answer = request_guidance.contains(&RequestGuidance::LastAnswer);

    // Mode is enforced at call time, not here, so switching modes never changes the prompt prefix.
    let goal_run = agent
        .runtime
        .tool_extensions
        .get::<mimir_types::GoalContext>()
        .is_some();
    let tool_snapshot = agent.tools.snapshot_where(|tool| {
        tool.is_available()
            && (goal_run
                || !matches!(
                    tool.name(),
                    mimir_tools::tool_names::UPDATE_GOAL | mimir_tools::tool_names::FINISH_GOAL
                ))
    });
    let tool_contracts = tool_snapshot
        .iter()
        .map(|tool| tool.descriptor().contract().clone())
        .collect::<Vec<_>>();
    let contract = render_agent_contract(
        &contract_options_for_turn(
            agent,
            &messages,
            request_guidance,
            mode,
            execution,
            prompt_context.clone(),
        ),
        tool_contracts,
    );
    let model_selection = agent.model_selection(&model)?;
    let cache_policy = model_selection.model.cache_hints;
    let cache_affinity = crate::cache_affinity::for_request(
        crate::cache_affinity::CacheIdentity {
            scope_id: agent.cache_scope_id(),
            session_id: agent.session_id(),
            provider_id: &model_selection.provider_id,
            model: &model_selection.model.id,
            lane: PRIMARY_CACHE_LANE,
            stable_prompt_hash: &contract.request_shape.stable_prompt_hash,
            tool_schema_hash: &contract.request_shape.tool_schema_hash,
        },
        cache_policy,
    );
    let reasoning = *agent.model.reasoning.lock();
    let runtime_context_update =
        super::retained_context::pending_update(&messages, contract.runtime_context);
    let mut messages = messages;
    messages.extend(runtime_context_update.iter().cloned());
    let message_count = messages.len();

    Ok(CompletionRequestBundle {
        request: CompletionRequest {
            model: model.clone(),
            messages,
            instructions: CompletionInstructions {
                stable: Some(contract.stable_instructions),
                request_local: None,
            },
            tools: contract.tools,
            max_tokens: agent.model.max_tokens,
            temperature: agent.model.temperature,
            stop_sequences: Vec::new(),
            options: mimir_provider::ProviderOptions {
                provider_turn_id: Some(execution.provider_turn_id().to_string()),
                thinking_budget: reasoning.thinking_budget,
                reasoning_effort: reasoning.effort,
                cache_affinity,
                prompt_cache_breakpoint: cache_policy.prompt_cache_breakpoint,
                local_cache_prompt: cache_policy.local_cache_prompt,
                tool_choice: if last_answer {
                    mimir_provider::ToolChoice::None
                } else {
                    mimir_provider::ToolChoice::Auto
                },
                openai: agent.model.openai.clone(),
            },
        },
        model,
        message_count,
        model_selection,
        pending_runtime_context: runtime_context_update.is_some(),
        tool_snapshot,
        prompt_context,
    })
}

pub(super) fn finalize_effective_model_request(
    agent: &Agent,
    bundle: &mut CompletionRequestBundle,
) {
    let descriptor = &bundle.model_selection.model;
    if let Some(max_output_tokens) = descriptor.max_output_tokens {
        bundle.request.max_tokens = bundle.request.max_tokens.min(max_output_tokens);
    }
    if !descriptor.capabilities.thinking {
        bundle.request.options.thinking_budget = None;
        bundle.request.options.reasoning_effort = None;
    }
    if agent.model.model.as_deref() != Some(bundle.model.as_str()) {
        bundle.request.options.openai = mimir_provider::OpenAiProviderOptions::default();
    }
    let stable_hash = crate::cache_affinity::shape_hash(
        bundle
            .request
            .instructions
            .stable
            .as_deref()
            .unwrap_or_default(),
    );
    let tool_hash = crate::cache_affinity::shape_hash(
        &serde_json::to_string(&bundle.request.tools).unwrap_or_default(),
    );
    let policy = descriptor.cache_hints;
    bundle.request.options.cache_affinity = crate::cache_affinity::for_request(
        crate::cache_affinity::CacheIdentity {
            scope_id: agent.cache_scope_id(),
            session_id: agent.session_id(),
            provider_id: &bundle.model_selection.provider_id,
            model: &descriptor.id,
            lane: PRIMARY_CACHE_LANE,
            stable_prompt_hash: &stable_hash,
            tool_schema_hash: &tool_hash,
        },
        policy,
    );
    bundle.request.options.prompt_cache_breakpoint = policy.prompt_cache_breakpoint;
    bundle.request.options.local_cache_prompt = policy.local_cache_prompt;
}

#[expect(
    clippy::result_large_err,
    reason = "attempt errors retain partial responses needed for cancellation and deadline recovery"
)]
pub(super) async fn open_stream(
    agent: &Agent,
    (request, model_selection): (CompletionRequest, &mimir_provider::catalog::CatalogModel),
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    execution: &crate::ExecutionController,
    grant: Option<crate::execution::RunnerGrant>,
) -> std::result::Result<(CompletionStream, StreamAccumulator), ModelAttemptError> {
    if cancel::hard_cancelled(agent, run_cancel) {
        return Err(ModelAttemptError::Cancelled {
            graceful: false,
            response: None,
        });
    }
    if graceful_cancel.is_cancelled() {
        return Err(ModelAttemptError::Cancelled {
            graceful: true,
            response: None,
        });
    }
    let provider_context = agent
        .provider_call_context(
            execution.provider_turn_id().to_string(),
            grant.map(|grant| grant.deadline),
            run_cancel.clone(),
        )
        .await;

    let complete_result = tokio::select! {
        biased;
        () = agent.runtime.cancel_token.cancelled() => {
            return Err(ModelAttemptError::Cancelled {
                graceful: false,
                response: None,
            });
        }
        () = run_cancel.cancelled() => {
            return Err(ModelAttemptError::Cancelled {
                graceful: false,
                response: None,
            });
        }
        () = graceful_cancel.cancelled() => {
            return Err(ModelAttemptError::Cancelled {
                graceful: !cancel::hard_cancelled(agent, run_cancel),

                response: None,
            });
        }
        control = control_rx.recv() => {
            if matches!(control, Some(AgentControl::Cancel)) {
                graceful_cancel.cancel();
            } else {
                run_cancel.cancel();
            }
            return Err(ModelAttemptError::Cancelled {
                graceful: matches!(control, Some(AgentControl::Cancel))
                    && !cancel::hard_cancelled(agent, run_cancel),

                response: None,
            });
        }
        () = tokio::time::sleep(MODEL_PROGRESS_TIMEOUT) => {
            return Err(model_stalled("provider setup", false));
        }
        result = admit_provider_call(
            execution,
            grant,
            agent.model_runtime.complete_exact(model_selection, request, provider_context),
        ) => {
            match result {
                Ok(result) => result,
                Err(boundary) => {
                    return Err(ModelAttemptError::Boundary {
                        boundary,
                        response: None,
                    });
                }
            }
        },
    };

    complete_result
        .map(|stream| {
            (
                intercept_model_stream(agent.interception.clone(), stream),
                StreamAccumulator::new(),
            )
        })
        .map_err(|error| ModelAttemptError::Failed {
            error,
            semantic_output: false,
        })
}

fn intercept_model_stream(
    interception: crate::AgentInterception,
    source: CompletionStream,
) -> CompletionStream {
    let (sender, receiver) = mpsc::channel(64);
    let cancel = CancellationToken::new();
    let (stream, completion) = CompletionStream::pending(receiver, cancel.clone());
    let dispatch_cancel = cancel.clone();
    tokio::spawn(async move {
        let opened = interception.model_response_stream(source, dispatch_cancel.clone());
        let mut effective = tokio::select! {
            biased;
            () = sender.closed() => {
                dispatch_cancel.cancel();
                return;
            }
            outcome = opened => match outcome {
                Ok(stream) => stream,
                Err(failure) => {
                    completion.finish(CompletionOutcome {
                        terminal: CompletionTerminal::Failed(ProviderFailure::fatal(
                            failure.to_string(),
                            None,
                        )),
                        usage: None,
                    });
                    return;
                }
            },
        };
        loop {
            let event = tokio::select! {
                biased;
                () = sender.closed() => {
                    dispatch_cancel.cancel();
                    return;
                }
                event = effective.recv() => event,
            };
            let Some(event) = event else {
                completion.finish(effective.finish().await);
                return;
            };
            if sender.send(event).await.is_err() {
                dispatch_cancel.cancel();
                return;
            }
        }
    });
    stream
}

pub(super) async fn admit_provider_call<T, F>(
    execution: &crate::ExecutionController,
    grant: Option<crate::execution::RunnerGrant>,
    call: F,
) -> std::result::Result<T, crate::execution::ExecutionBoundary>
where
    F: std::future::Future<Output = T>,
{
    tokio::select! {
        biased;
        boundary = wait_for_grant(grant) => Err(boundary),
        result = async {
            execution.record_model_call();
            call.await
        } => Ok(result),
    }
}

async fn wait_for_grant(
    grant: Option<crate::execution::RunnerGrant>,
) -> crate::execution::ExecutionBoundary {
    match grant {
        Some(grant) => {
            tokio::time::sleep_until(grant.deadline).await;
            crate::execution::ExecutionBoundary::HardDeadline
        }
        None => std::future::pending().await,
    }
}

fn response_with_stop_reason(
    mut response: CompletionResponse,
    stop_reason: StopReason,
) -> CompletionResponse {
    response.stop_reason = stop_reason.clone();
    if let Message::Assistant(message) = &mut response.message {
        message.stop_reason = Some(stop_reason);
    }
    response
}

pub(super) fn deadline_response(response: CompletionResponse) -> CompletionResponse {
    response_with_stop_reason(response, StopReason::Deadline)
}

fn display_model(model: &str) -> &str {
    model.split_once('/').map_or(model, |(_, local)| local)
}

pub(super) fn cancelled_response(model: &str) -> CompletionResponse {
    let model = display_model(model);
    let usage = Usage::default();
    CompletionResponse {
        message: Message::assistant_with_metadata(
            MessageContent::Blocks(Vec::new()),
            MessageMetadata {
                model: Some(model.to_string()),
                usage: Some(usage.clone()),
                stop_reason: Some(StopReason::Cancelled),
                ..MessageMetadata::default()
            },
        ),
        usage,
        stop_reason: StopReason::Cancelled,
    }
}

pub(super) fn provider_error_response(model: &str, error: &MimirError) -> CompletionResponse {
    let model = display_model(model);
    let usage = Usage::default();
    CompletionResponse {
        message: Message::assistant_with_metadata(
            MessageContent::Text(error.to_string()),
            MessageMetadata {
                model: Some(model.to_string()),
                usage: Some(usage.clone()),
                stop_reason: Some(StopReason::Error),
                ..MessageMetadata::default()
            },
        ),
        usage,
        stop_reason: StopReason::Error,
    }
}

#[expect(
    clippy::result_large_err,
    reason = "failure returns the complete owned outcome for diagnostics or rollback without an additional error-path allocation"
)]
fn hard_cancelled_stream_response(
    accumulator: StreamAccumulator,
    model: &str,
    semantic_output: bool,
) -> std::result::Result<CompletionResponse, ModelAttemptError> {
    if !accumulator.has_output() && accumulator.usage() == &Usage::default() {
        return Err(ModelAttemptError::Cancelled {
            graceful: false,
            response: None,
        });
    }
    accumulator
        .into_cancelled_response(model)
        .map_err(|error| ModelAttemptError::Failed {
            error,
            semantic_output,
        })
        .and_then(|response| {
            Err(ModelAttemptError::Cancelled {
                graceful: false,
                response: Some(response),
            })
        })
}

#[expect(
    clippy::result_large_err,
    reason = "attempt errors retain partial responses needed for cancellation and deadline recovery"
)]
pub(super) async fn collect_stream_response(
    agent: &Agent,
    rx: CompletionStream,
    accumulator: StreamAccumulator,
    context: StreamRequestContext<'_>,
) -> std::result::Result<CompletionResponse, ModelAttemptError> {
    let model = context.model;
    let provider_id = context.provider_id;
    let source = context.usage_source;
    let event_tx = context.event_tx;
    let mut observed_usage = None;
    let result =
        collect_stream_response_inner(agent, rx, accumulator, context, &mut observed_usage).await;

    let fact_usage = match &result {
        Ok(response) => Some(&response.usage),
        Err(_) => observed_usage.as_ref(),
    };
    if let (Err(error), Some(usage)) = (&result, observed_usage.as_ref())
        && !attempt_error_has_response(error)
    {
        record_auxiliary_usage_event(agent, event_tx, usage).await;
    }
    if let Some(usage) = fact_usage
        && let Err(journal) = agent
            .record_usage_fact(source, provider_id, display_model(model), usage)
            .await
    {
        return Err(match result {
            Ok(_) => ModelAttemptError::Fatal(journal),
            Err(original) => ModelAttemptError::Fatal(MimirError::Other(anyhow::anyhow!(
                "{original:?}; additionally failed to persist the usage fact: {journal}"
            ))),
        });
    }
    result
}

fn attempt_error_has_response(error: &ModelAttemptError) -> bool {
    matches!(
        error,
        ModelAttemptError::Cancelled {
            response: Some(_),
            ..
        } | ModelAttemptError::Boundary {
            response: Some(_),
            ..
        }
    )
}

struct StreamAttempt<'a> {
    agent: &'a Agent,
    event_tx: &'a crate::SessionEventEmitter,
    tool_snapshot: &'a mimir_tools::ToolCatalogSnapshot,
    turn: u32,
    model: &'a str,
    grant: Option<crate::execution::RunnerGrant>,
    run_cancel: &'a CancellationToken,
    graceful_cancel: &'a CancellationToken,
    accumulator: StreamAccumulator,
    response_started: bool,
    semantic_output: bool,
    progress_deadline: tokio::time::Instant,
}

impl StreamAttempt<'_> {
    fn take_accumulator(&mut self) -> StreamAccumulator {
        std::mem::replace(&mut self.accumulator, StreamAccumulator::new())
    }

    #[expect(
        clippy::result_large_err,
        reason = "attempt errors retain partial responses needed for cancellation and deadline recovery"
    )]
    fn cancelled_response(
        &mut self,
        graceful: bool,
    ) -> std::result::Result<CompletionResponse, ModelAttemptError> {
        let accumulator = self.take_accumulator();
        if graceful {
            accumulator
                .into_cancelled_response(self.model)
                .map_err(|error| ModelAttemptError::Failed {
                    error,
                    semantic_output: self.semantic_output,
                })
        } else {
            hard_cancelled_stream_response(accumulator, self.model, self.semantic_output)
        }
    }

    #[expect(
        clippy::result_large_err,
        reason = "attempt errors retain partial responses needed for cancellation and deadline recovery"
    )]
    async fn consume_event(
        &mut self,
        event: ProviderStreamEvent,
        observed_usage: &mut Option<Usage>,
        deadline_already_won: bool,
    ) -> std::result::Result<Option<CompletionResponse>, ModelAttemptError> {
        self.accumulator.process_event(event.clone());
        observe_attempt_event(&event, &self.accumulator, observed_usage);
        let response_start = response_start_for_event(
            &event,
            self.turn,
            self.model,
            &mut self.progress_deadline,
            self.response_started,
        );
        let event_is_semantic = self.semantic_output || event.commits_output();

        match process_stream_event_bounded(
            self.agent,
            self.event_tx,
            self.tool_snapshot,
            &event,
            response_start,
            self.grant,
            self.run_cancel,
            self.graceful_cancel,
            event_is_semantic,
        )
        .await
        {
            Ok(()) => {
                self.response_started |= response_start.is_some();
                self.semantic_output = event_is_semantic;
                Ok(None)
            }
            Err(ModelAttemptError::Boundary { .. }) if deadline_already_won => Ok(None),
            Err(ModelAttemptError::Boundary { boundary, .. }) => {
                let response = deadline_response(self.cancelled_response(true)?);
                Err(ModelAttemptError::Boundary {
                    boundary,
                    response: Some(response),
                })
            }
            Err(ModelAttemptError::Cancelled { graceful, .. }) => {
                self.cancelled_response(graceful).map(Some)
            }
            Err(error) => Err(error),
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "the stream event loop keeps terminal events and cancellation handling in one state machine"
)]
#[expect(
    clippy::result_large_err,
    reason = "attempt errors retain partial responses needed for cancellation and deadline recovery"
)]
async fn collect_stream_response_inner(
    agent: &Agent,
    mut rx: CompletionStream,
    accumulator: StreamAccumulator,
    context: StreamRequestContext<'_>,
    observed_usage: &mut Option<Usage>,
) -> std::result::Result<CompletionResponse, ModelAttemptError> {
    let StreamRequestContext {
        event_tx,

        tool_snapshot,
        control_rx,
        grant,
        turn,

        run_cancel,
        graceful_cancel,
        model,
        provider_id: _,
        usage_source: _,
    } = context;
    let mut attempt = StreamAttempt {
        agent,
        event_tx,
        tool_snapshot,
        turn,
        model,
        grant,
        run_cancel,
        graceful_cancel,
        accumulator,
        response_started: false,
        semantic_output: false,
        progress_deadline: tokio::time::Instant::now() + MODEL_PROGRESS_TIMEOUT,
    };

    loop {
        if cancel::hard_cancelled(agent, run_cancel) {
            return attempt.cancelled_response(false);
        }
        tokio::select! {
            biased;
            () = agent.runtime.cancel_token.cancelled() => {
                return attempt.cancelled_response(false);
            }
            () = run_cancel.cancelled() => {
                return attempt.cancelled_response(false);
            }
            () = graceful_cancel.cancelled() => {
                if cancel::hard_cancelled(agent, run_cancel) {
                    return attempt.cancelled_response(false);
                }
                return attempt.cancelled_response(true);
            }
            control = control_rx.recv() => {
                if matches!(control, Some(AgentControl::Cancel)) {
                    graceful_cancel.cancel();
                    if cancel::hard_cancelled(agent, run_cancel) {
                        return attempt.cancelled_response(false);
                    }
                    return attempt.cancelled_response(true);
                }
                run_cancel.cancel();
                return attempt.cancelled_response(false);
            }
            () = tokio::time::sleep_until(attempt.progress_deadline) => {
                return Err(model_stalled("response stream", attempt.semantic_output));
            }
            boundary = wait_for_grant(grant) => {
                let mut stream_finished = false;
                loop {
                    match rx.try_recv() {
                        Ok(event) => {
                            if let Some(response) = attempt.consume_event(
                                event,
                                observed_usage,
                                true,
                            ).await? {
                                return Ok(response);
                            }
                        }
                        Err(tokio::sync::mpsc::error::TryRecvError::Empty) => break,
                        Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                            stream_finished = true;
                            break;
                        }
                    }
                }
                if stream_finished {
                    return finish_provider_response(
                        &mut rx,
                        attempt.take_accumulator(),
                        observed_usage,
                        attempt.semantic_output,
                    )
                    .await;
                }
                let response = deadline_response(attempt.cancelled_response(true)?);
                return Err(ModelAttemptError::Boundary {
                    boundary,
                    response: Some(response),
                });
            }
            event = rx.recv() => {
                let Some(event) = event else {
                    break;
                };
                if let Some(response) = attempt.consume_event(
                    event,
                    observed_usage,
                    false,
                ).await? {
                    return Ok(response);
                }
            }
        }
    }

    finish_provider_response(
        &mut rx,
        attempt.take_accumulator(),
        observed_usage,
        attempt.semantic_output,
    )
    .await
}
#[expect(
    clippy::result_large_err,
    reason = "attempt errors retain partial responses needed for terminal recovery"
)]
async fn finish_provider_response(
    stream: &mut CompletionStream,
    accumulator: StreamAccumulator,
    observed_usage: &mut Option<Usage>,
    semantic_output: bool,
) -> std::result::Result<CompletionResponse, ModelAttemptError> {
    let mut outcome = stream.finish().await;
    if let Some(usage) = &outcome.usage {
        *observed_usage = Some(usage.clone());
    }
    if matches!(outcome.terminal, CompletionTerminal::Cancelled) {
        outcome = CompletionOutcome {
            terminal: CompletionTerminal::Failed(ProviderFailure::fatal(
                "provider request was cancelled",
                None,
            )),
            usage: outcome.usage,
        };
    }
    let response = accumulator
        .into_response()
        .and_then(|response| outcome.apply(response));
    response.map_err(|error| ModelAttemptError::Failed {
        error,
        semantic_output,
    })
}

fn observe_attempt_event(
    event: &ProviderStreamEvent,
    accumulator: &StreamAccumulator,
    observed_usage: &mut Option<Usage>,
) {
    if matches!(
        event,
        ProviderStreamEvent::MessageDelta { usage: Some(_), .. }
    ) {
        *observed_usage = Some(accumulator.usage().clone());
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "the orchestration boundary names each service, policy input, and lifecycle authority explicitly"
)]
#[expect(
    clippy::result_large_err,
    reason = "attempt errors retain partial responses needed for cancellation and deadline recovery"
)]
async fn process_stream_event_bounded(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,

    tool_snapshot: &mimir_tools::ToolCatalogSnapshot,
    event: &ProviderStreamEvent,
    response_start: Option<(u32, &str)>,
    grant: Option<crate::execution::RunnerGrant>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    semantic_output: bool,
) -> std::result::Result<(), ModelAttemptError> {
    tokio::select! {
        biased;
        () = agent.runtime.cancel_token.cancelled() => {
            Err(ModelAttemptError::Cancelled {
                graceful: false,
                response: None,
            })
        }
        () = run_cancel.cancelled() => {
            Err(ModelAttemptError::Cancelled {
                graceful: false,
                response: None,
            })
        }
        () = graceful_cancel.cancelled() => {
            Err(ModelAttemptError::Cancelled {
                graceful: !cancel::hard_cancelled(agent, run_cancel),

                response: None,
            })
        }
        boundary = wait_for_grant(grant) => {
            Err(ModelAttemptError::Boundary {
                boundary,
                response: None,
            })
        }
        result = async {
            if let Some((turn, model)) = response_start {
                emit_required_agent_event(
                    agent,
                    event_tx,
                    SessionEvent::Turn(crate::events::TurnEvent::ModelResponseStarted {
                        turn,
                        model: model.to_string(),
                    }),
                )
                .await?;
            }
            process_stream_event(agent, event_tx, tool_snapshot, event)
        } => {
            result.map_err(|error| ModelAttemptError::Failed {
                error,
                semantic_output,
            })
        }
    }
}

fn response_start_for_event<'a>(
    event: &ProviderStreamEvent,
    turn: u32,
    model: &'a str,
    progress_deadline: &mut tokio::time::Instant,
    response_started: bool,
) -> Option<(u32, &'a str)> {
    if matches!(
        event,
        ProviderStreamEvent::Ping
            | ProviderStreamEvent::CacheDecision(_)
            | ProviderStreamEvent::Error { .. }
    ) {
        return None;
    }

    if event.commits_output() {
        *progress_deadline = tokio::time::Instant::now() + MODEL_PROGRESS_TIMEOUT;
    }
    (!response_started).then_some((turn, model))
}

fn model_stalled(stage: &str, semantic_output: bool) -> ModelAttemptError {
    ModelAttemptError::Failed {
        error: MimirError::ProviderStream {
            failure: ProviderFailure::retryable(
                format!(
                    "Model {stage} made no progress for {} seconds",
                    MODEL_PROGRESS_TIMEOUT.as_secs()
                ),
                None,
            ),
        },
        semantic_output,
    }
}

fn process_stream_event(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,

    tool_snapshot: &mimir_tools::ToolCatalogSnapshot,
    event: &ProviderStreamEvent,
) -> Result<()> {
    match event {
        ProviderStreamEvent::CacheDecision(decision) => {
            event_tx.emit(SessionEvent::Cache(decision.clone()));
            Ok(())
        }
        ProviderStreamEvent::ContentBlockStart {
            index,
            block_type,
            id,
            name,
            provider_data,
        } => {
            let presentation =
                name.as_deref()
                    .filter(|_| block_type == "tool_use")
                    .map(|tool_name| {
                        tool_presentation(tool_snapshot, tool_name, &serde_json::Value::Null)
                    });
            emit_session_stream_event(
                agent,
                event_tx,
                crate::events::StreamEvent::ContentBlockStart {
                    index: *index,
                    block_type: block_type.clone(),
                    id: id.clone(),
                    name: name.clone(),
                    presentation,
                    provider_data: provider_data.clone(),
                },
            );
            Ok(())
        }
        ProviderStreamEvent::TextDelta { index, text } => {
            emit_session_stream_event(
                agent,
                event_tx,
                crate::events::StreamEvent::TextDelta {
                    index: *index,
                    text: text.clone(),
                },
            );
            Ok(())
        }
        ProviderStreamEvent::ThinkingDelta {
            index,
            thinking,
            kind,
        } => {
            emit_session_stream_event(
                agent,
                event_tx,
                crate::events::StreamEvent::ThinkingDelta {
                    index: *index,
                    thinking: thinking.clone(),
                    kind: *kind,
                },
            );
            Ok(())
        }
        ProviderStreamEvent::InputJsonDelta {
            index,
            partial_json,
        } => {
            emit_session_stream_event(
                agent,
                event_tx,
                crate::events::StreamEvent::InputJsonDelta {
                    index: *index,
                    partial_json: partial_json.clone(),
                },
            );
            Ok(())
        }
        ProviderStreamEvent::ContentBlockStop { index } => {
            emit_session_stream_event(
                agent,
                event_tx,
                crate::events::StreamEvent::ContentBlockStop { index: *index },
            );
            Ok(())
        }
        ProviderStreamEvent::Error { failure } => Err(MimirError::ProviderStream {
            failure: failure.clone(),
        }),
        ProviderStreamEvent::MessageStart { .. }
        | ProviderStreamEvent::ThinkingSignatureDelta { .. }
        | ProviderStreamEvent::MessageDelta { .. }
        | ProviderStreamEvent::MessageStop
        | ProviderStreamEvent::Ping => Ok(()),
    }
}

fn emit_session_stream_event(
    _agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    stream_event: crate::events::StreamEvent,
) {
    event_tx.emit(SessionEvent::Stream(stream_event));
}

fn contract_options_for_turn(
    agent: &Agent,
    messages: &[Message],
    request_guidance: Vec<RequestGuidance>,
    mode: SessionMode,
    execution: &ExecutionController,
    prompt_context: mimir_tools::prompt_context::PromptContextSnapshot,
) -> AgentContractOptions {
    let goal = agent
        .runtime
        .tool_extensions
        .get::<mimir_types::GoalContext>()
        .and_then(|goal| goal.controller.snapshot());
    AgentContractOptions {
        mode,
        provider: agent.model_provider_id(&super::resolved_model(agent)).ok(),
        model: agent.model.model.clone(),
        working_directory: Some(agent.runtime.tools.working_dir.display().to_string()),
        role_prompt: non_empty_prompt(agent.prompts.role_prompt.as_deref()).map(str::to_string),
        prompt_context,
        dynamic_context: {
            let mut context = plan_lifecycle_context(agent)
                .into_iter()
                .collect::<Vec<_>>();
            if let Some(record) = &goal {
                let mut state = serde_json::json!({
                    "objective": record.objective,
                    "phase": record.phase,
                    "cause": record.cause,
                    "reason": record.reason,
                    "round": record.work_rounds_started,
                    "reviewGap": record.review_gap,
                });
                if !record.done_when.is_empty() {
                    state["doneWhen"] = record
                        .done_when
                        .iter()
                        .map(|criterion| criterion.text.as_str())
                        .collect();
                }
                if let Some(max) = record.max_rounds {
                    state["maxRounds"] = max.get().into();
                }
                if !record.accepted_alternatives.is_empty() {
                    state["acceptedAlternatives"] = record.accepted_alternatives.clone().into();
                }
                context.push(ContractBlock::new("goal_state", state.to_string()));
            }
            if let Some(catalog) = agent
                .runtime
                .tool_extensions
                .get::<crate::DelegationCatalog>()
            {
                context.push(ContractBlock::new("delegation", catalog.render()));
            }
            context.extend(execution_state::assemble(agent, execution, messages));
            context
        },

        goal: goal.as_ref().map(crate::goal::prompt::execution),
        request_guidance,
    }
}

fn plan_lifecycle_context(agent: &Agent) -> Option<ContractBlock> {
    let lifecycle = agent.runtime.latest_plan_lifecycle.lock().clone()?;

    let display_name = lifecycle
        .artifact
        .display_name
        .trim()
        .chars()
        .take(PLAN_CONTEXT_NAME_CHARS)
        .collect::<String>();
    let path = lifecycle.artifact.path_in(&agent.runtime.tools.working_dir);
    let status = match lifecycle.status {
        mimir_memory::PlanLifecycleStatus::ReviewPending => "review_pending",
        mimir_memory::PlanLifecycleStatus::SavedStopped => "saved_stopped",
        mimir_memory::PlanLifecycleStatus::Accepted => "accepted",
        mimir_memory::PlanLifecycleStatus::Implementing => "implementing",
        mimir_memory::PlanLifecycleStatus::Completed => "completed",
        mimir_memory::PlanLifecycleStatus::Abandoned => "abandoned",
    };
    let mut text = format!(
        "Artifact: {}\nName: {display_name}\nStatus: {status}",
        path.display()
    );
    match std::fs::read(&path) {
        Ok(content) if mimir_tools::file_context::sha256_hex(&content) == lifecycle.fingerprint => {}
        Ok(_) => text.push_str(
            "\nEdited: the user changed this file after it was last recorded. Read it before revising and keep their changes.",
        ),
        Err(_) => text.push_str("\nThe plan file is missing or unreadable."),
    }
    Some(ContractBlock::new("plan_lifecycle", text))
}

pub(super) fn merge_request_guidance(
    agent: &Agent,
    mut guidance: Vec<RequestGuidance>,
) -> Vec<RequestGuidance> {
    if let Some(file_guidance) = file_context_changed_guidance(agent) {
        guidance.push(file_guidance);
    }
    guidance
}

fn file_context_changed_guidance(agent: &Agent) -> Option<RequestGuidance> {
    let paths = agent.runtime.tools.tool_runtime.stale_file_context_paths();
    if paths.is_empty() {
        return None;
    }
    Some(RequestGuidance::FileContextChanged(
        paths
            .into_iter()
            .map(|path| execution_state::display_path(&path, &agent.runtime.tools.working_dir))
            .collect(),
    ))
}

fn non_empty_prompt(prompt: Option<&str>) -> Option<&str> {
    prompt.map(str::trim).filter(|prompt| !prompt.is_empty())
}

pub(super) fn can_retry_assistant(retry_count: u32) -> bool {
    retry_count < ASSISTANT_RETRY_MAX_RETRIES
}

pub(super) fn can_retry_stream(retry_count: u32) -> bool {
    retry_count < STREAM_ATTEMPT_MAX_RETRIES
}

#[expect(
    clippy::too_many_arguments,
    reason = "retry wait needs explicit event, cancellation, and failure context"
)]
#[expect(
    clippy::result_large_err,
    reason = "attempt errors retain partial responses needed for cancellation recovery"
)]
pub(super) async fn wait_before_provider_retry(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    attempt: u32,
    max_attempts: u32,
    delay: Duration,
    error: &MimirError,
) -> std::result::Result<(), ModelAttemptError> {
    if cancel::hard_cancelled(agent, run_cancel) {
        return Err(ModelAttemptError::Cancelled {
            graceful: false,
            response: None,
        });
    }
    if graceful_cancel.is_cancelled() {
        return Err(ModelAttemptError::Cancelled {
            graceful: true,
            response: None,
        });
    }
    tracing::warn!(
        error = %error,
        attempt,
        max_attempts,
        retry_delay_ms = delay.as_millis(),
        "model attempt failed; retrying provider request"
    );
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Run(crate::events::RunEvent::ModelRetryScheduled(
            crate::events::ModelRetryScheduled {
                attempt,
                max_attempts,
                delay,
                retry_after: error.retry_after(),
                reason: error.to_string(),
            },
        )),
    )
    .await;
    tokio::select! {
        () = tokio::time::sleep(delay) => Ok(()),
        () = agent.runtime.cancel_token.cancelled() => {
            Err(ModelAttemptError::Cancelled {
                graceful: false,
                response: None,
            })
        }
        () = run_cancel.cancelled() => {
            Err(ModelAttemptError::Cancelled {
                graceful: false,
                response: None,
            })
        }
        () = graceful_cancel.cancelled() => {
            Err(ModelAttemptError::Cancelled {
                graceful: !cancel::hard_cancelled(agent, run_cancel),

                response: None,
            })
        }
        control = control_rx.recv() => {
            if matches!(control, Some(AgentControl::Cancel)) {
                graceful_cancel.cancel();
            } else {
                run_cancel.cancel();
            }
            Err(ModelAttemptError::Cancelled {
                graceful: matches!(control, Some(AgentControl::Cancel))
                    && !cancel::hard_cancelled(agent, run_cancel),

                response: None,
            })
        }
    }
}

fn assistant_retry_delay(retry_count: u32) -> Duration {
    let factor = 2u32.saturating_pow(retry_count.saturating_sub(1));
    ASSISTANT_RETRY_BASE_DELAY
        .saturating_mul(factor)
        .min(ASSISTANT_RETRY_MAX_DELAY)
}

pub(crate) fn assistant_retry_wait_duration(error: &MimirError, retry_count: u32) -> Duration {
    error.retry_after().map_or_else(
        || assistant_retry_delay(retry_count),
        |delay| delay.min(ASSISTANT_RETRY_MAX_DELAY),
    )
}

fn stream_retry_delay(retry_count: u32) -> Duration {
    let factor = 2u32.saturating_pow(retry_count.saturating_sub(1));
    STREAM_RETRY_BASE_DELAY
        .saturating_mul(factor)
        .min(ASSISTANT_RETRY_MAX_DELAY)
}

pub(super) fn stream_retry_wait_duration(error: &MimirError, retry_count: u32) -> Duration {
    error.retry_after().map_or_else(
        || stream_retry_delay(retry_count),
        |delay| delay.min(ASSISTANT_RETRY_MAX_DELAY),
    )
}
