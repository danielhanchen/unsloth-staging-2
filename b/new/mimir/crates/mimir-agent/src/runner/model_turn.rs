// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::sync::Arc;

use mimir_provider::{CompletionRequest, CompletionResponse, CompletionStream, StreamAccumulator};
use mimir_types::{MimirError, RequestTokenAnchor, Result};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent, ExecutionController, SessionMode,
    context_analyzer::{ContextAnalysis, ContextWindow, PromptTokenUsage, context_safety_tokens},
    contract::RequestGuidance,
    events::{AgentControl, SessionEvent},
    history_compression::ActiveCut,
};

use super::{
    cancel,
    context_events::{
        emit_agent_event, emit_context_snapshot, emit_model_request_start,
        emit_required_agent_event, emit_status, record_auxiliary_usage_event,
        record_completed_model_turn,
    },
    context_frame,
    guidance::{GuidanceQueue, guidance_trace_names},
    request,
    retry::{self, RetryRequest},
    tool_output,
    tool_state::ToolExecutionState,
};

pub(super) fn request_input_tokens(
    request_bundle: &request::CompletionRequestBundle,
    analysis: &ContextAnalysis,
) -> u64 {
    request_token_usage(request_bundle, analysis).used_prompt_tokens
}

fn request_token_usage(
    request_bundle: &request::CompletionRequestBundle,
    analysis: &ContextAnalysis,
) -> PromptTokenUsage {
    crate::context_analyzer::reconcile_prompt_tokens(
        &request_bundle.request.messages,
        analysis.total_tokens,
        &request_bundle.model_selection.provider_id,
        &request_bundle.model_selection.model.id,
        ContextWindow::of(&request_bundle.model_selection.model),
    )
}

/// Request size if its new part is as dense as what the provider counted. The plain estimate of a large window can be a third low.
fn dense_input_tokens(usage: PromptTokenUsage, local_tokens: u64) -> u64 {
    let new = u64::try_from(usage.estimated_tail_tokens).unwrap_or(0);
    let counted = usage.confirmed_prompt_tokens;
    let estimated = local_tokens.saturating_sub(new).max(1);
    let new = new.saturating_mul(counted.max(estimated)) / estimated;
    usage.used_prompt_tokens.max(counted.saturating_add(new))
}

fn window_of(
    request_bundle: &request::CompletionRequestBundle,
    context_window: u64,
) -> ContextWindow {
    ContextWindow {
        tokens: context_window,
        measured: request_bundle.model_selection.model.context_window_measured,
    }
}

pub(super) fn request_needs_checkpoint(
    request_bundle: &request::CompletionRequestBundle,
    analysis: &ContextAnalysis,
    context_window: u64,
) -> bool {
    crate::history_compression::checkpoint_input_pressure(
        request_input_tokens(request_bundle, analysis),
        window_of(request_bundle, context_window),
    )
}

fn fit_request_output_budget(
    request_bundle: &mut request::CompletionRequestBundle,
    input_tokens: u64,
    context_window: u64,
) -> bool {
    if context_window == 0 {
        return true;
    }

    let available =
        context_window
            .saturating_sub(input_tokens)
            .saturating_sub(context_safety_tokens(window_of(
                request_bundle,
                context_window,
            )));
    let Ok(available) = u32::try_from(available) else {
        return true;
    };
    if available == 0 {
        return false;
    }

    request_bundle.request.max_tokens = request_bundle.request.max_tokens.min(available);
    true
}

/// Tokens the input must give up so that the smallest useful reply fits.
fn missing_reply_tokens(input_tokens: u64, window: impl Into<ContextWindow>) -> u64 {
    let window = window.into();
    if window.tokens == 0 {
        return 0;
    }
    input_tokens
        .saturating_add(context_safety_tokens(window))
        .saturating_add(crate::history_compression::smallest_reply_tokens(window))
        .saturating_sub(window.tokens)
}

fn local_context_overflow_error(input_tokens: u64, window: ContextWindow) -> MimirError {
    let reserve = context_safety_tokens(window);
    let used = input_tokens.saturating_add(reserve);
    MimirError::ContextOverflow {
        used,
        limit: window.tokens,
        breakdown: mimir_types::ContextTokenBreakdown {
            total_tokens: used,
            output_reserve_tokens: reserve,
            ..mimir_types::ContextTokenBreakdown::default()
        },
    }
}

pub(super) fn fit_request_output_budget_or_error(
    request_bundle: &mut request::CompletionRequestBundle,
    input_tokens: u64,
    context_window: u64,
) -> Result<()> {
    if fit_request_output_budget(request_bundle, input_tokens, context_window) {
        Ok(())
    } else {
        Err(local_context_overflow_error(
            input_tokens,
            window_of(request_bundle, context_window),
        ))
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "request activation emits one consistent frame to hooks, events, and the context ledger"
)]
async fn activate_request_frame(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    tool_state: &mut ToolExecutionState,
    turn: u32,
    execution: &ExecutionController,
    request_bundle: &mut request::CompletionRequestBundle,
    analysis: &mut ContextAnalysis,
    guidance_names: Vec<String>,
) -> Result<()> {
    let advertised_tools = request_bundle.request.tools.clone();
    let runtime_messages = request_bundle.request.messages.clone();

    let interception = agent
        .interception
        .model_request(request_bundle.request.clone());
    let grant = execution.grant();
    request_bundle.request = tokio::select! {
        biased;
        result = interception => result
            .map_err(|failure| MimirError::Other(anyhow::anyhow!(failure)))?,
        () = tool_state.tool_ctx.cancel_token.cancelled() => return Err(MimirError::Cancelled),
        () = async {
            match grant {
                Some(grant) => tokio::time::sleep_until(grant.deadline).await,
                None => std::future::pending().await,
            }
        } => return Err(MimirError::Cancelled),
    };
    request_bundle.model_selection = agent.model_selection(&request_bundle.request.model)?;
    request_bundle
        .model
        .clone_from(&request_bundle.model_selection.id);
    request_bundle.message_count = request_bundle.request.messages.len();

    request_bundle.tool_snapshot = request_bundle
        .tool_snapshot
        .reconcile_definitions(&advertised_tools, &request_bundle.request.tools)
        .map_err(MimirError::Provider)?;

    request::finalize_effective_model_request(agent, request_bundle);
    let context_window = request_bundle
        .model_selection
        .model
        .context_window
        .unwrap_or_default();
    *analysis = super::context_events::request_context_analysis(
        &request_bundle.request,
        window_of(request_bundle, context_window),
    );

    let prompt = crate::context_analyzer::reconcile_prompt_tokens(
        &request_bundle.request.messages,
        analysis.total_tokens,
        &request_bundle.model_selection.provider_id,
        &request_bundle.model_selection.model.id,
        ContextWindow::of(&request_bundle.model_selection.model),
    );
    fit_request_output_budget_or_error(request_bundle, prompt.used_prompt_tokens, context_window)?;
    // Do not publish a new update when cancellation already won admission.
    if !tool_state.tool_ctx.cancel_token.is_cancelled()
        && let Some(update) = super::retained_context::effective_update(
            &runtime_messages,
            std::mem::take(&mut request_bundle.pending_runtime_context),
            &request_bundle.request.messages,
        )?
    {
        // Await the append even if cancellation arrives during I/O; retries rebuild from durable prefixes.
        super::history::append_messages_with_outcome(agent, vec![update], event_tx)
            .await
            .map_err(|failure| failure.source)?;
    }
    tool_state.tool_snapshot = request_bundle.tool_snapshot.clone();

    tool_state
        .tool_ctx
        .extensions
        .insert(request_bundle.prompt_context.clone());
    emit_context_snapshot(
        agent,
        event_tx,
        turn,
        &request_bundle.request.messages,
        analysis,
        prompt,
        &request_bundle.model,
    )
    .await;
    let mut request_event_analysis = analysis.clone();
    request_event_analysis.total_tokens = prompt.used_prompt_tokens;

    emit_model_request_start(
        agent,
        event_tx,
        turn,
        request_bundle.message_count,
        &request_event_analysis,
        guidance_names.clone(),
        acceptance_pack_ids(&guidance_names),
        &request_bundle.request,
    )
    .await;
    Ok(())
}

/// Without a known context window, only a smaller input can make an overflowed request fit.
fn overflow_repeats_unreduced(before_tokens: u64, after_tokens: u64, context_window: u64) -> bool {
    context_window == 0 && after_tokens >= before_tokens
}

fn unreduced_context_overflow(
    error: &MimirError,
    before_tokens: u64,
    after_tokens: u64,
) -> MimirError {
    MimirError::Provider(format!(
        "Provider context overflow; compression left the request at {after_tokens} tokens (was {before_tokens}), so it was not sent again: {error}"
    ))
}

fn context_overflow_without_checkpoint(error: &MimirError) -> MimirError {
    MimirError::Provider(format!(
        "Provider context overflow; no legal reducing active-run checkpoint is available: {error}"
    ))
}

pub(super) async fn process_active_checkpoint(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    execution: &ExecutionController,
    cause: &str,
    cut: ActiveCut,
) -> Result<Option<crate::HistoryCompressionOutcome>> {
    match agent
        .runtime
        .history_compression
        .process_active_run(
            agent,
            crate::history_compression::ActiveCheckpointContext {
                event_tx,
                run_cancel,
                graceful_cancel,
                execution,
                cause,
                cut,
            },
        )
        .await
    {
        Ok(outcome) => Ok(Some(outcome)),
        Err(MimirError::Cancelled)
            if graceful_cancel.is_cancelled() && !cancel::hard_cancelled(agent, run_cancel) =>
        {
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "overflow recovery needs the current request, cancellation, and event state"
)]
async fn checkpoint_and_rebuild_after_overflow(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    turn: u32,
    tool_state: &mut ToolExecutionState,
    mode: &SessionMode,
    execution: &ExecutionController,
    request_guidance: &mut [RequestGuidance],
    guidance_names: &mut [String],
    before_request_tokens: u64,

    prompt_context: &mimir_tools::prompt_context::PromptContextSnapshot,
    model: &str,
    error: &MimirError,
) -> Result<Option<(request::CompletionRequestBundle, ContextAnalysis, u64)>> {
    let Some(outcome) = process_active_checkpoint(
        agent,
        event_tx,
        run_cancel,
        graceful_cancel,
        execution,
        "provider context overflow",
        ActiveCut::Refused,
    )
    .await?
    else {
        return Ok(None);
    };
    let nothing_folded = !matches!(
        outcome,
        crate::HistoryCompressionOutcome::Applied { .. }
            | crate::HistoryCompressionOutcome::TimeUnavailable
    );
    let checkpoint_projection = match &outcome {
        crate::HistoryCompressionOutcome::Applied { projection, .. } => {
            Some(Arc::clone(projection))
        }
        _ => None,
    };
    let (mut request_bundle, mut analysis, context_window) =
        build_request_frame(agent, request_guidance, *mode, prompt_context, execution)?;
    // Nothing to fold, as when the first result alone is too large: show the part that fits.
    if nothing_folded
        && (context_window == 0
            || fit_assembled_request(
                agent,
                event_tx,
                &mut request_bundle,
                &mut analysis,
                context_window,
                true,
            )
            .await
            .is_err())
    {
        let error = context_overflow_without_checkpoint(error);
        let failed_response = request::provider_error_response(model, &error);
        record_completed_model_turn(agent, event_tx, turn, &failed_response).await?;
        return Err(error);
    }
    let input_tokens = request_input_tokens(&request_bundle, &analysis);

    if let Some(projection) = checkpoint_projection {
        crate::history_compression::HistoryProcessor::record_measurement(
            agent,
            event_tx,
            &projection,
            mimir_memory::SessionCompactionMeasurementBasis::AssembledRequest,
            "provider context overflow",
            (before_request_tokens, input_tokens),
            Some(execution),
        )
        .await?;
    }
    if overflow_repeats_unreduced(before_request_tokens, input_tokens, context_window) {
        let error = unreduced_context_overflow(error, before_request_tokens, input_tokens);
        let failed_response = request::provider_error_response(&request_bundle.model, &error);
        record_completed_model_turn(agent, event_tx, turn, &failed_response).await?;
        return Err(error);
    }
    if !fit_request_output_budget(&mut request_bundle, input_tokens, context_window) {
        let error = context_overflow_without_checkpoint(error);
        let failed_response = request::provider_error_response(&request_bundle.model, &error);
        record_completed_model_turn(agent, event_tx, turn, &failed_response).await?;
        return Err(error);
    }
    activate_request_frame(
        agent,
        event_tx,
        tool_state,
        turn,
        execution,
        &mut request_bundle,
        &mut analysis,
        guidance_names.to_owned(),
    )
    .await?;
    Ok(Some((request_bundle, analysis, context_window)))
}

fn build_request_frame(
    agent: &Agent,
    request_guidance: &[RequestGuidance],
    mode: SessionMode,
    prompt_context: &mimir_tools::prompt_context::PromptContextSnapshot,
    execution: &ExecutionController,
) -> Result<(request::CompletionRequestBundle, ContextAnalysis, u64)> {
    let (request_bundle, analysis) = context_frame::build_analyzed_request(
        agent,
        request_guidance,
        mode,
        Some(prompt_context),
        execution,
    )?;
    let context_window = request_bundle
        .model_selection
        .model
        .context_window
        .unwrap_or_default();
    Ok((request_bundle, analysis, context_window))
}

struct ModelTurnState {
    request_guidance: Vec<RequestGuidance>,
    guidance_names: Vec<String>,
    request_bundle: request::CompletionRequestBundle,
    analysis: ContextAnalysis,

    context_window: u64,
    /// Output tokens asked for before the window took its share.
    wanted_output: u32,
    retry_count: u32,
    stream_retry_count: u32,
    loading_since: Option<tokio::time::Instant>,
    overflow_checkpoint_attempted: bool,
    empty_replies: u32,
}

const EMPTY_REPLY_LIMIT: u32 = 2;

fn is_empty_reply(response: &CompletionResponse) -> bool {
    response.stop_reason == mimir_types::StopReason::EndTurn
        && response
            .message
            .content_blocks()
            .iter()
            .all(|block| match block {
                mimir_types::ContentBlock::Text { text, .. } => text.trim().is_empty(),
                mimir_types::ContentBlock::Thinking { thinking, .. } => thinking.trim().is_empty(),
                _ => false,
            })
}

impl ModelTurnState {
    fn rebuild_request(
        &mut self,
        agent: &Agent,
        mode: SessionMode,
        execution: &ExecutionController,
    ) -> Result<()> {
        let prompt_context = self.request_bundle.prompt_context.clone();
        (self.request_bundle, self.analysis, self.context_window) = build_request_frame(
            agent,
            &self.request_guidance,
            mode,
            &prompt_context,
            execution,
        )?;
        Ok(())
    }

    async fn activate(
        &mut self,
        agent: &Agent,
        event_tx: &crate::SessionEventEmitter,
        tool_state: &mut ToolExecutionState,
        turn: u32,
        execution: &ExecutionController,
    ) -> Result<()> {
        activate_request_frame(
            agent,
            event_tx,
            tool_state,
            turn,
            execution,
            &mut self.request_bundle,
            &mut self.analysis,
            self.guidance_names.clone(),
        )
        .await
    }
}

enum ModelTurnPreparation {
    Ready(Box<ModelTurnState>),
    Complete(Box<CompletionResponse>),
}

fn prepare_request_guidance(
    agent: &Agent,
    guidance: &mut GuidanceQueue,
) -> (Vec<RequestGuidance>, Vec<String>) {
    let request_guidance = request::merge_request_guidance(agent, guidance.drain());
    let guidance_names = guidance_trace_names(&request_guidance);
    (request_guidance, guidance_names)
}

fn initial_cancellation(
    agent: &Agent,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    model: &str,
) -> Result<Option<ModelTurnPreparation>> {
    if cancel::hard_cancelled(agent, run_cancel) {
        return Err(MimirError::Cancelled);
    }
    Ok(graceful_cancel
        .is_cancelled()
        .then(|| ModelTurnPreparation::Complete(Box::new(request::cancelled_response(model)))))
}

/// `refused`: the provider rejected this request, so it holds at least a whole window despite the estimate.
async fn fit_assembled_request(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    request_bundle: &mut request::CompletionRequestBundle,
    analysis: &mut ContextAnalysis,
    context_window: u64,
    refused: bool,
) -> Result<()> {
    let uncounted = if refused {
        // The excess over the window is unknown: a sixteenth, unless a reserve covers it.
        let more = match context_safety_tokens(window_of(request_bundle, context_window)) {
            0 => (context_window / 16).min(4_096),
            _ => 0,
        };
        context_window
            .saturating_sub(request_input_tokens(request_bundle, analysis))
            .saturating_add(more)
    } else {
        0
    };
    loop {
        let input_tokens = request_input_tokens(request_bundle, analysis).saturating_add(uncounted);
        let window = window_of(request_bundle, context_window);
        let required_tokens = missing_reply_tokens(input_tokens, window);
        if required_tokens == 0 {
            fit_request_output_budget(request_bundle, input_tokens, context_window);
            return Ok(());
        }
        let required_chars = usize::try_from(required_tokens.saturating_mul(4))
            .unwrap_or(usize::MAX)
            .saturating_add(16);
        // Without an oversized file read left, shorten the oldest tool outputs to avoid failing.
        let compaction = match tool_output::project_largest_file_read_for_pressure(
            &mut request_bundle.request.messages,
            agent.runtime.tools.artifact_filesystem.as_ref(),
            required_chars,
        ) {
            Ok(Some(compaction)) => Some(compaction),
            Ok(None) | Err(_) => tool_output::clear_oldest_tool_output_for_pressure(
                &mut request_bundle.request.messages,
                required_tokens.saturating_add(4),
                window,
            ),
        };
        let Some(compaction) = compaction else {
            if tool_output::shorten_oldest_reply_for_pressure(
                &mut request_bundle.request.messages,
                required_tokens.saturating_add(4),
                window,
            ) {
                *analysis = super::context_events::request_context_analysis(
                    &request_bundle.request,
                    window_of(request_bundle, context_window),
                );
                continue;
            }
            if fit_request_output_budget(request_bundle, input_tokens, context_window) {
                return Ok(());
            }
            return Err(local_context_overflow_error(input_tokens, window));
        };
        emit_agent_event(
            agent,
            event_tx,
            SessionEvent::Tool(crate::events::ToolEvent::ResultCompacted(compaction)),
        )
        .await;
        *analysis = super::context_events::request_context_analysis(
            &request_bundle.request,
            window_of(request_bundle, context_window),
        );
    }
}

/// With little room for the reply any reduction counts, or the reply is cut short, the turn fails, or old output is shortened each time.
fn checkpoint_cut(
    input_tokens: u64,
    dense_tokens: u64,
    window: impl Into<ContextWindow>,
) -> ActiveCut {
    let window = window.into();
    // A window counted by the plain estimate may refuse a request that fits it.
    let may_be_refused = !window.counts_closely()
        && dense_tokens.saturating_add(context_safety_tokens(window)) > window.tokens;
    if missing_reply_tokens(input_tokens, window) == 0
        && crate::history_compression::keeps_half_output_room(input_tokens, window)
        && !may_be_refused
    {
        ActiveCut::Proactive
    } else {
        ActiveCut::Pressed
    }
}

async fn apply_assembled_checkpoint_outcome(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    mode: SessionMode,
    execution: &ExecutionController,
    outcome: crate::HistoryCompressionOutcome,
    before_checkpoint_tokens: u64,
    state: &mut ModelTurnState,
) -> Result<()> {
    let projection = match outcome {
        crate::HistoryCompressionOutcome::Applied { projection, .. } => Some(projection),
        crate::HistoryCompressionOutcome::TimeUnavailable => None,
        _ => return Ok(()),
    };
    state.rebuild_request(agent, mode, execution)?;
    if let Some(projection) = projection {
        crate::history_compression::HistoryProcessor::record_measurement(
            agent,
            event_tx,
            &projection,
            mimir_memory::SessionCompactionMeasurementBasis::AssembledRequest,
            "assembled request pressure",
            (
                before_checkpoint_tokens,
                request_input_tokens(&state.request_bundle, &state.analysis),
            ),
            Some(execution),
        )
        .await?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "request preparation needs the active cancellation and execution context"
)]
async fn prepare_model_turn(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    turn: u32,
    guidance: &mut GuidanceQueue,
    tool_state: &mut ToolExecutionState,
    mode: &SessionMode,
    execution: &ExecutionController,
) -> Result<ModelTurnPreparation> {
    let (request_guidance, guidance_names) = prepare_request_guidance(agent, guidance);
    let prompt_context = tool_state.prompt_context_for_request(agent);
    let (request_bundle, analysis, context_window) =
        build_request_frame(agent, &request_guidance, *mode, &prompt_context, execution)?;
    if let Some(completion) =
        initial_cancellation(agent, run_cancel, graceful_cancel, &request_bundle.model)?
    {
        return Ok(completion);
    }
    let mut state = ModelTurnState {
        request_guidance,
        guidance_names,
        wanted_output: request_bundle
            .model_selection
            .model
            .max_output_tokens
            .map_or(request_bundle.request.max_tokens, |limit| {
                limit.min(request_bundle.request.max_tokens)
            }),
        request_bundle,
        analysis,
        context_window,
        retry_count: 0,
        stream_retry_count: 0,
        loading_since: None,
        overflow_checkpoint_attempted: false,
        empty_replies: 0,
    };

    let before_checkpoint_tokens = request_input_tokens(&state.request_bundle, &state.analysis);
    let window_cut_reply = std::mem::take(&mut tool_state.window_cut_reply);
    if window_cut_reply
        || request_needs_checkpoint(&state.request_bundle, &state.analysis, state.context_window)
    {
        let cut = if window_cut_reply {
            ActiveCut::Pressed
        } else {
            checkpoint_cut(
                before_checkpoint_tokens,
                dense_input_tokens(
                    request_token_usage(&state.request_bundle, &state.analysis),
                    state.analysis.total_tokens,
                ),
                window_of(&state.request_bundle, state.context_window),
            )
        };
        let Some(outcome) = process_active_checkpoint(
            agent,
            event_tx,
            run_cancel,
            graceful_cancel,
            execution,
            "assembled request pressure",
            cut,
        )
        .await?
        else {
            return Ok(ModelTurnPreparation::Complete(Box::new(
                request::cancelled_response(&state.request_bundle.model),
            )));
        };
        apply_assembled_checkpoint_outcome(
            agent,
            event_tx,
            *mode,
            execution,
            outcome,
            before_checkpoint_tokens,
            &mut state,
        )
        .await?;
    }
    fit_assembled_request(
        agent,
        event_tx,
        &mut state.request_bundle,
        &mut state.analysis,
        state.context_window,
        false,
    )
    .await?;
    state
        .activate(agent, event_tx, tool_state, turn, execution)
        .await?;
    Ok(ModelTurnPreparation::Ready(Box::new(state)))
}

#[expect(
    clippy::large_enum_variant,
    reason = "the owned response variant stays inline to avoid an allocation for each message or completion; the larger enum size is intentional"
)]
enum ModelAttemptOutcome {
    Complete(CompletionResponse),
    Failed {
        error: MimirError,
        semantic_output: bool,
    },
}

#[expect(
    clippy::large_enum_variant,
    reason = "the active stream stays inline on the hot path while transitions are boxed"
)]
enum OpenAttemptOutcome {
    Stream(CompletionStream, Box<StreamAccumulator>),
    Transition(Box<ModelAttemptOutcome>),
}

enum AttemptRecovery {
    Retry,
    Complete(Box<CompletionResponse>),
}

#[expect(
    clippy::too_many_arguments,
    reason = "the model-turn boundary receives the active run state explicitly"
)]
pub(super) async fn stream_model_turn(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    turn: u32,
    guidance: &mut GuidanceQueue,
    tool_state: &mut ToolExecutionState,
    mode: &SessionMode,
    execution: &ExecutionController,
    graceful_cancel: &CancellationToken,
) -> Result<CompletionResponse> {
    let mut state = match prepare_model_turn(
        agent,
        event_tx,
        run_cancel,
        graceful_cancel,
        turn,
        guidance,
        tool_state,
        mode,
        execution,
    )
    .await?
    {
        ModelTurnPreparation::Ready(state) => state,
        ModelTurnPreparation::Complete(response) => {
            return Ok(*response);
        }
    };

    loop {
        if execution.snapshot().hard_deadline_reached {
            return Ok(request::deadline_response(request::cancelled_response(
                &state.request_bundle.model,
            )));
        }
        if let Some(mut response) = advance_model_turn(
            agent,
            event_tx,
            control_rx,
            run_cancel,
            graceful_cancel,
            turn,
            tool_state,
            mode,
            execution,
            &mut state,
        )
        .await?
        {
            set_effective_response_model(
                &mut response,
                &state.request_bundle.model_selection.model.id,
            );
            tool_state.window_cut_reply = response.stop_reason
                == mimir_types::StopReason::MaxTokens
                && state.request_bundle.request.max_tokens < state.wanted_output;
            return Ok(response);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "an attempt transition updates the active request and retry state together"
)]
async fn advance_model_turn(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    turn: u32,
    tool_state: &mut ToolExecutionState,
    mode: &SessionMode,
    execution: &ExecutionController,
    state: &mut ModelTurnState,
) -> Result<Option<CompletionResponse>> {
    match run_model_attempt(
        agent,
        event_tx,
        control_rx,
        run_cancel,
        graceful_cancel,
        turn,
        execution,
        state,
    )
    .await?
    {
        ModelAttemptOutcome::Complete(response)
            if is_empty_reply(&response) && state.empty_replies < EMPTY_REPLY_LIMIT =>
        {
            // The identical request is still in the server's prompt cache.
            state.empty_replies += 1;
            record_auxiliary_usage_event(agent, event_tx, &response.usage).await;
            Ok(None)
        }
        ModelAttemptOutcome::Complete(mut response) => {
            attach_request_token_anchor(&mut response, &state.request_bundle, &state.analysis);
            attach_prompt_cache_key(&mut response, &state.request_bundle.request);
            Ok(Some(response))
        }
        ModelAttemptOutcome::Failed {
            error,
            semantic_output,
        } => match recover_failed_attempt(
            agent,
            event_tx,
            control_rx,
            run_cancel,
            graceful_cancel,
            turn,
            tool_state,
            mode,
            execution,
            state,
            error,
            semantic_output,
        )
        .await?
        {
            AttemptRecovery::Retry => Ok(None),
            AttemptRecovery::Complete(response) => Ok(Some(*response)),
        },
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "one attempt uses the active request and cancellation boundaries"
)]
async fn run_model_attempt(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    turn: u32,
    execution: &ExecutionController,
    state: &ModelTurnState,
) -> Result<ModelAttemptOutcome> {
    let (rx, accumulator) = match open_model_attempt(
        agent,
        control_rx,
        run_cancel,
        graceful_cancel,
        execution,
        state,
    )
    .await?
    {
        OpenAttemptOutcome::Stream(rx, accumulator) => (rx, *accumulator),
        OpenAttemptOutcome::Transition(transition) => return Ok(*transition),
    };

    collect_model_attempt(
        agent,
        event_tx,
        control_rx,
        run_cancel,
        graceful_cancel,
        turn,
        execution,
        state,
        rx,
        accumulator,
    )
    .await
}
fn attempt_usage_source(state: &ModelTurnState) -> mimir_memory::UsageSource {
    if state.retry_count == 0
        && state.stream_retry_count == 0
        && !state.overflow_checkpoint_attempted
    {
        mimir_memory::UsageSource::Main
    } else {
        mimir_memory::UsageSource::Retry
    }
}

async fn open_model_attempt(
    agent: &Agent,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    execution: &ExecutionController,
    state: &ModelTurnState,
) -> Result<OpenAttemptOutcome> {
    let result = request::open_stream(
        agent,
        (
            state.request_bundle.request.clone(),
            &state.request_bundle.model_selection,
        ),
        control_rx,
        run_cancel,
        graceful_cancel,
        execution,
        execution.grant(),
    )
    .await;
    match result {
        Ok((rx, accumulator)) => Ok(OpenAttemptOutcome::Stream(rx, Box::new(accumulator))),
        Err(error) => normalize_attempt_error(state, error, false)
            .map(|outcome| OpenAttemptOutcome::Transition(Box::new(outcome))),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "stream collection needs the active event and cancellation boundaries"
)]
async fn collect_model_attempt(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    turn: u32,
    execution: &ExecutionController,
    state: &ModelTurnState,
    rx: CompletionStream,
    accumulator: StreamAccumulator,
) -> Result<ModelAttemptOutcome> {
    let result = request::collect_stream_response(
        agent,
        rx,
        accumulator,
        request::StreamRequestContext {
            grant: execution.grant(),
            event_tx,

            tool_snapshot: &state.request_bundle.tool_snapshot,
            control_rx,
            turn,
            run_cancel,
            graceful_cancel,
            model: &state.request_bundle.model,
            provider_id: &state.request_bundle.model_selection.provider_id,
            usage_source: attempt_usage_source(state),
        },
    )
    .await;
    match result {
        Ok(response) => Ok(ModelAttemptOutcome::Complete(response)),
        Err(error) => normalize_attempt_error(state, error, true),
    }
}

fn normalize_attempt_error(
    state: &ModelTurnState,
    error: request::ModelAttemptError,

    preserve_semantic_output: bool,
) -> Result<ModelAttemptOutcome> {
    match error {
        request::ModelAttemptError::Cancelled {
            graceful: true,
            response,
        } => Ok(ModelAttemptOutcome::Complete(response.unwrap_or_else(
            || request::cancelled_response(&state.request_bundle.model),
        ))),
        request::ModelAttemptError::Cancelled {
            graceful: false,
            response: Some(response),
        } => Ok(ModelAttemptOutcome::Complete(response)),
        request::ModelAttemptError::Cancelled {
            graceful: false,
            response: None,
        } => Err(MimirError::Cancelled),
        request::ModelAttemptError::Boundary { boundary, response } => match boundary {
            crate::execution::ExecutionBoundary::HardDeadline => Ok(ModelAttemptOutcome::Complete(
                response.unwrap_or_else(|| {
                    request::deadline_response(request::cancelled_response(
                        &state.request_bundle.model,
                    ))
                }),
            )),
        },
        request::ModelAttemptError::Fatal(error) => Err(error),
        request::ModelAttemptError::Failed {
            error,
            semantic_output,
        } => Ok(ModelAttemptOutcome::Failed {
            error,
            semantic_output: preserve_semantic_output && semantic_output,
        }),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "failure recovery coordinates retry, overflow, and cancellation state"
)]
async fn recover_failed_attempt(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    turn: u32,
    tool_state: &mut ToolExecutionState,
    mode: &SessionMode,
    execution: &ExecutionController,
    state: &mut ModelTurnState,
    error: MimirError,
    semantic_output: bool,
) -> Result<AttemptRecovery> {
    if !semantic_output && error.is_context_limit() && !state.overflow_checkpoint_attempted {
        return recover_context_overflow(
            agent,
            event_tx,
            run_cancel,
            graceful_cancel,
            turn,
            tool_state,
            mode,
            execution,
            state,
            &error,
        )
        .await;
    }

    if semantic_output {
        emit_required_agent_event(
            agent,
            event_tx,
            SessionEvent::Run(crate::events::RunEvent::ModelAttemptReset(
                crate::events::ModelAttemptReset { turn },
            )),
        )
        .await?;
    }

    let loading = error.is_model_loading()
        && !semantic_output
        && state
            .loading_since
            .get_or_insert_with(tokio::time::Instant::now)
            .elapsed()
            < retry::LOADING_LIMIT;
    let retry_plan = retry::retry_plan(
        &error,
        semantic_output,
        state.retry_count,
        state.stream_retry_count,
        loading,
    );
    if let Some(reason) =
        retry_plan.and_then(|plan| retry::retry_refusal_reason(execution, &error, plan))
    {
        return handle_retry_refusal(agent, event_tx, state, error, reason).await;
    }

    perform_provider_retry(
        agent,
        event_tx,
        control_rx,
        run_cancel,
        graceful_cancel,
        turn,
        tool_state,
        mode,
        execution,
        state,
        retry_plan,
        error,
    )
    .await
}

#[expect(
    clippy::too_many_arguments,
    reason = "overflow recovery rebuilds the active model request in place"
)]
async fn recover_context_overflow(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    turn: u32,
    tool_state: &mut ToolExecutionState,
    mode: &SessionMode,
    execution: &ExecutionController,
    state: &mut ModelTurnState,
    error: &MimirError,
) -> Result<AttemptRecovery> {
    state.overflow_checkpoint_attempted = true;
    let before_request_tokens = request_input_tokens(&state.request_bundle, &state.analysis);
    let rebuilt_request = checkpoint_and_rebuild_after_overflow(
        agent,
        event_tx,
        run_cancel,
        graceful_cancel,
        turn,
        tool_state,
        mode,
        execution,
        &mut state.request_guidance,
        &mut state.guidance_names,
        before_request_tokens,
        &state.request_bundle.prompt_context,
        &state.request_bundle.model,
        error,
    )
    .await?;
    let Some((request_bundle, analysis, context_window)) = rebuilt_request else {
        return Ok(AttemptRecovery::Complete(Box::new(
            request::cancelled_response(&state.request_bundle.model),
        )));
    };
    state.request_bundle = request_bundle;
    state.analysis = analysis;
    state.context_window = context_window;
    Ok(AttemptRecovery::Retry)
}

async fn handle_retry_refusal(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    state: &ModelTurnState,
    error: MimirError,
    reason: String,
) -> Result<AttemptRecovery> {
    emit_status(agent, event_tx, &reason).await;
    Ok(AttemptRecovery::Complete(Box::new(
        request::provider_error_response(&state.request_bundle.model, &error),
    )))
}

#[expect(
    clippy::too_many_arguments,
    reason = "retry waiting needs explicit cancellation and attempt state"
)]
async fn perform_provider_retry(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    turn: u32,
    tool_state: &mut ToolExecutionState,
    mode: &SessionMode,
    execution: &ExecutionController,
    state: &mut ModelTurnState,
    retry_plan: Option<retry::RetryPlan>,
    error: MimirError,
) -> Result<AttemptRecovery> {
    let retry_request = match retry::handle_failed_provider_attempt(
        agent,
        event_tx,
        control_rx,
        run_cancel,
        graceful_cancel,
        turn,
        &state.request_bundle.model,
        &mut state.retry_count,
        &mut state.stream_retry_count,
        retry_plan,
        error,
    )
    .await
    {
        Ok(retry_request) => retry_request,
        Err(MimirError::Cancelled)
            if graceful_cancel.is_cancelled() && !cancel::hard_cancelled(agent, run_cancel) =>
        {
            return Ok(AttemptRecovery::Complete(Box::new(
                request::cancelled_response(&state.request_bundle.model),
            )));
        }
        Err(error) => return Err(error),
    };
    if matches!(retry_request, RetryRequest::Rebuild) {
        rebuild_retry_request(agent, event_tx, tool_state, turn, mode, execution, state).await?;
    }
    Ok(AttemptRecovery::Retry)
}

async fn rebuild_retry_request(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    tool_state: &mut ToolExecutionState,
    turn: u32,
    mode: &SessionMode,
    execution: &ExecutionController,
    state: &mut ModelTurnState,
) -> Result<()> {
    state.rebuild_request(agent, *mode, execution)?;
    let input_tokens = request_input_tokens(&state.request_bundle, &state.analysis);
    fit_request_output_budget_or_error(
        &mut state.request_bundle,
        input_tokens,
        state.context_window,
    )?;
    state
        .activate(agent, event_tx, tool_state, turn, execution)
        .await?;
    Ok(())
}

fn set_effective_response_model(response: &mut CompletionResponse, model: &str) {
    if let mimir_types::Message::Assistant(message) = &mut response.message {
        message.model = Some(model.to_string());
    }
}

fn attach_request_token_anchor(
    response: &mut CompletionResponse,
    request_bundle: &request::CompletionRequestBundle,
    analysis: &ContextAnalysis,
) {
    if response.usage.input_tokens == 0 {
        return;
    }
    let context_window = ContextWindow::of(&request_bundle.model_selection.model);
    if let mimir_types::Message::Assistant(message) = &mut response.message {
        message.request_token_anchor = Some(Box::new(RequestTokenAnchor {
            provider_id: Some(request_bundle.model_selection.provider_id.clone()),
            model_id: Some(request_bundle.model_selection.model.id.clone()),
            local_accounting: Some(
                crate::context_analyzer::local_token_accounting(context_window).to_string(),
            ),
            confirmed_prompt_tokens: response.usage.input_tokens,
            local_prompt_tokens: analysis.total_tokens,
            local_messages_tokens: crate::context_analyzer::analyze_context(
                None,
                None,
                &request_bundle.request.messages,
                context_window,
            )
            .total_tokens,
        }));
    }
}

/// Records the key Mimir requested; providers may clamp or omit it.
fn attach_prompt_cache_key(response: &mut CompletionResponse, request: &CompletionRequest) {
    let (Some(key), mimir_types::Message::Assistant(message)) = (
        request.options.cache_affinity.prompt_cache_key.as_deref(),
        &mut response.message,
    ) else {
        return;
    };
    if !message.provider_data.is_object() {
        message.provider_data = serde_json::Value::Object(serde_json::Map::new());
    }
    message.provider_data["promptCacheKey"] = key.into();
}

fn acceptance_pack_ids(guidance_names: &[String]) -> Vec<String> {
    guidance_names
        .iter()
        .filter_map(|name| name.strip_prefix("acceptance_pack:"))
        .map(ToString::to_string)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_overflow_is_not_resent_when_compression_did_not_shrink_it() {
        assert!(overflow_repeats_unreduced(17_477, 18_029, 0));
        assert!(overflow_repeats_unreduced(17_477, 17_477, 0));
        assert!(!overflow_repeats_unreduced(17_477, 9_000, 0));
        assert!(!overflow_repeats_unreduced(17_477, 18_029, 16_384));
        let error = unreduced_context_overflow(
            &MimirError::Provider("HTTP 400: exceed_context_size".into()),
            17_477,
            18_029,
        );
        let message = error.to_string();
        assert!(message.contains("18029 tokens (was 17477)"), "{message}");
        assert!(message.contains("exceed_context_size"), "{message}");
    }

    #[test]
    fn new_text_counts_as_dense_as_what_the_provider_counted() {
        let usage = |counted: u64, new: i64| PromptTokenUsage {
            used_prompt_tokens: counted + new.unsigned_abs(),
            confirmed_prompt_tokens: counted,
            estimated_tail_tokens: new,
            provider_confirmed: counted > 0,
        };
        // 57,500 estimated, 82,800 counted, then 36,000 estimated: 118,800 by the plain count, over 131,072 for the server.
        assert_eq!(dense_input_tokens(usage(82_800, 36_000), 93_500), 134_640);
        // Text with fewer tokens than estimated is not scaled down.
        assert_eq!(dense_input_tokens(usage(40_000, 10_000), 60_000), 50_000);
        assert_eq!(dense_input_tokens(usage(0, 10_000), 10_000), 10_000);
    }

    #[test]
    fn a_request_keeps_room_for_a_useful_reply() {
        assert_eq!(missing_reply_tokens(1_000_000, 0), 0);
        // 8,192 less a reply of 512.
        assert_eq!(missing_reply_tokens(7_680, 8_192), 0);
        assert_eq!(missing_reply_tokens(8_000, 8_192), 320);
        assert_eq!(missing_reply_tokens(32_256, 32_768), 0);
        assert_eq!(missing_reply_tokens(32_500, 32_768), 244);
        assert_eq!(missing_reply_tokens(125_952, 131_072), 0);
        // A small window has no room left when its checkpoint starts.
        assert!(matches!(
            checkpoint_cut(32_300, 32_300, 32_768),
            ActiveCut::Pressed
        ));
        // A large one waits for the savings floor until nothing fits.
        assert_eq!(missing_reply_tokens(126_975, 131_072), 0);
        for (input, proactive) in [(115_000, true), (126_975, true), (126_976, false)] {
            let cut = checkpoint_cut(input, input, 131_072);
            assert_eq!(cut == ActiveCut::Proactive, proactive);
        }
        // Nor when its text is denser than the plain estimate.
        for (dense, proactive) in [(126_976, true), (126_977, false)] {
            let cut = checkpoint_cut(115_000, dense, 131_072);
            assert_eq!(cut == ActiveCut::Proactive, proactive);
        }
        // A window read from the server and a small one count closely already.
        let measured = ContextWindow {
            tokens: 131_072,
            measured: true,
        };
        let cut = checkpoint_cut(115_000, 140_000, measured);
        assert_eq!(cut, ActiveCut::Proactive);
        let cut = checkpoint_cut(20_000, 40_000, 32_768);
        assert_eq!(cut, ActiveCut::Proactive);
        // A window nobody told starts no checkpoint before a refusal.
        assert!(!crate::history_compression::checkpoint_input_pressure(
            1_000_000, 0
        ));
    }
}
