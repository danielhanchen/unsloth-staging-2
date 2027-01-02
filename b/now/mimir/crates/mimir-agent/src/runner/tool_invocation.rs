// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    sync::{
        Arc,
        atomic::{AtomicU8, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use futures::{FutureExt, StreamExt, stream::FuturesUnordered};
use mimir_tools::{ToolContext, ToolDisplayKind, ToolPresentation, ToolResult, ToolRetryPolicy};

use super::{
    tool_interception::{Bounded, run_tool_post_execution, run_tool_pre_execution},
    tool_policy::{self, ToolInvocationOrigin},
};
use crate::{Agent, SessionMode};

pub(super) type ToolUseBlock = (String, String, serde_json::Value);

#[derive(Clone, Default)]
struct ToolInvocationLineage(Vec<(String, mimir_tools::ToolGeneration, String)>);

#[derive(Clone, Default)]
struct NestedArtifactPublications(Arc<parking_lot::Mutex<Vec<crate::RawOutputArtifact>>>);

impl NestedArtifactPublications {
    fn record(&self, artifact: Option<crate::RawOutputArtifact>) {
        if let Some(artifact) = artifact {
            self.0.lock().push(artifact);
        }
    }

    fn take(&self) -> Vec<crate::RawOutputArtifact> {
        std::mem::take(&mut *self.0.lock())
    }
}

struct ToolUpdateScope(Option<Arc<mimir_tools::ToolUpdateEmitter>>);

impl Drop for ToolUpdateScope {
    fn drop(&mut self) {
        if let Some(emitter) = &self.0 {
            emitter.close();
        }
    }
}

#[derive(Clone)]
pub struct ToolInvocationBroker {
    catalog: mimir_tools::ToolCatalogView,
    interception: crate::AgentInterception,
    runtime: Arc<crate::ToolExecutionRuntime>,
    metadata: ToolBatchMetadata,
    nested_call_count: Arc<AtomicUsize>,
}

impl std::fmt::Debug for ToolInvocationBroker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ToolInvocationBroker(..)")
    }
}

impl ToolInvocationBroker {
    #[must_use]
    pub fn for_session(
        catalog: mimir_tools::ToolCatalogView,
        interception: crate::AgentInterception,
        runtime: Arc<crate::ToolExecutionRuntime>,
        mode: SessionMode,
    ) -> Self {
        Self {
            catalog,
            interception,
            runtime,
            metadata: ToolBatchMetadata {
                turn: 0,
                message_count: 0,
                origin: ToolInvocationOrigin::Plugin,
                mode,
                cut_last_call: false,
                invocation_deadline: None,
            },
            nested_call_count: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Carries only invocation ancestry across a change of target conversation.
    pub fn inherit_lineage(context: &ToolContext, target: &ToolContext) {
        if let Some(lineage) = context.extensions.get::<ToolInvocationLineage>() {
            target.extensions.insert((*lineage).clone());
        }
    }
}

pub(super) struct ToolExecutionResult {
    pub(super) invocation_id: String,
    pub(super) presentation: ToolPresentation,
    pub(super) outcome: mimir_types::ToolOutcome,
    pub(super) persistence_error: Option<String>,
    pub(super) tool_id: String,
    pub(super) tool_name: String,
    pub(super) tool_input: serde_json::Value,
    pub(super) result: ToolResult,
    pub(super) duration: Duration,
}

#[derive(Debug, Clone)]
pub(super) struct ToolBatchMetadata {
    pub(super) turn: u32,
    pub(super) message_count: usize,
    pub(super) origin: ToolInvocationOrigin,
    pub(super) mode: SessionMode,
    /// The output limit ended the reply inside the batch's last call.
    pub(super) cut_last_call: bool,

    pub(super) invocation_deadline: Option<mimir_tools::InvocationDeadline>,
}

const CUT_CALL: &str = "This call was cut off before it was complete and did not run.";

fn batch_request(
    agent: &Agent,
    tool_ctx: &ToolContext,
    snapshot: &mimir_tools::ToolCatalogSnapshot,
    broker: &ToolInvocationBroker,
    (tool_id, tool_name, tool_input): &ToolUseBlock,
    metadata: &ToolBatchMetadata,
) -> (ToolRunRequest, NestedArtifactPublications) {
    let mut tool_ctx = tool_ctx.clone();
    tool_ctx.extensions = tool_ctx.extensions.fork();
    tool_ctx.extensions.insert(broker.clone());
    let nested_artifacts = NestedArtifactPublications::default();
    tool_ctx.extensions.insert(nested_artifacts.clone());
    tool_ctx.tool_call_id = Some(tool_id.clone());
    let invocation_id = uuid::Uuid::new_v4().to_string();
    tool_ctx.invocation_id = Some(invocation_id.clone());
    tool_ctx.invocation_deadline = metadata.invocation_deadline;
    tool_ctx.session_mode = metadata.mode;
    if let Some(events) = tool_ctx.extensions.get::<crate::SessionEventEmitter>() {
        events.attach(&tool_ctx);
    }
    let request = ToolRunRequest {
        invocation_id,
        runtime: agent.runtime.tools.clone(),
        started: Arc::new(tokio::sync::OnceCell::new()),
        tool_id: tool_id.clone(),
        tool_name: tool_name.clone(),
        tool_input: tool_input.clone(),
        input_repairs: Vec::new(),
        presentation: tool_presentation(snapshot, tool_name, tool_input),
        tool: snapshot.get(tool_name).cloned(),
        unknown_tool: snapshot
            .get(tool_name)
            .is_none()
            .then(|| mimir_tools::tool_names::unknown_tool_message(tool_name, &snapshot.names())),
        tool_ctx,
        turn: metadata.turn,
        message_count: metadata.message_count,
        origin: metadata.origin,
        mode: metadata.mode,
    };
    (request, nested_artifacts)
}

pub(super) async fn run_tools_parallel_pinned(
    agent: &Agent,
    tool_ctx: &ToolContext,
    snapshot: &mimir_tools::ToolCatalogSnapshot,
    tool_use_blocks: &[ToolUseBlock],
    metadata: ToolBatchMetadata,
) -> (Vec<ToolExecutionResult>, usize) {
    let nested_call_count = Arc::new(AtomicUsize::new(0));
    let broker = ToolInvocationBroker {
        catalog: agent.tools.clone(),
        interception: agent.interception.clone(),
        runtime: agent.runtime.tools.clone(),
        metadata: metadata.clone(),
        nested_call_count: nested_call_count.clone(),
    };

    let finish_goal_index = tool_use_blocks
        .iter()
        .position(|(_, name, _)| name == mimir_tools::tool_names::FINISH_GOAL);
    let cut_index = metadata
        .cut_last_call
        .then(|| tool_use_blocks.len().saturating_sub(1));
    let call_order = mimir_tools::file_access::CallOrder::new(tool_use_blocks.len());
    let mut pending = tool_use_blocks
        .iter()
        .enumerate()
        .map(|(index, block)| {
            let (request, nested_artifacts) =
                batch_request(agent, tool_ctx, snapshot, &broker, block, &metadata);
            // File tools hold their turn until done; shell waits for earlier file calls but releases its own at once.
            let call_turn = call_order.turn(index);
            let (orders, follows) = request.tool.as_ref().map_or((false, false), |tool| {
                (
                    tool.tool().orders_file_access(),
                    tool.tool().follows_earlier_file_access(),
                )
            });
            if orders || follows {
                request.tool_ctx.extensions.insert(call_turn.waiter());
            }
            let call_turn = orders.then_some(call_turn);
            let tool_input = &block.2;
            async move {
                let _call_turn = call_turn;
                let _call = match agent.runtime.tools.try_call_guard() {
                    Ok(call) => call,
                    Err(error) => {
                        return (
                            index,
                            finish_tool_execution(
                                request,
                                tool_input.clone(),
                                ToolResult::error(error),
                                Instant::now(),
                            ),
                        );
                    }
                };
                let result = if cut_index == Some(index) {
                    finish_tool_execution_observed(
                        request,
                        tool_input.clone(),
                        ToolResult::error(CUT_CALL).with_retry_policy(ToolRetryPolicy::Refused),
                        Instant::now(),
                    )
                    .await
                } else if finish_goal_index.is_some_and(|finish| finish != index) {
                    finish_tool_execution_observed(
                        request,
                        tool_input.clone(),
                        ToolResult::error(
                            "Skipped: finish_goal must be called alone, after the rest of the work",
                        )
                        .with_retry_policy(ToolRetryPolicy::ContractRejected),
                        Instant::now(),
                    )
                    .await
                } else {
                    run_single_tool(&agent.interception, request).await
                };
                super::tool_output::release_unpersisted_artifact_publications(
                    &agent.runtime.tools,
                    &nested_artifacts.take(),
                )
                .await;
                (index, result)
            }
        })
        .collect::<FuturesUnordered<_>>();
    let completion_events = tool_ctx.extensions.get::<crate::SessionEventEmitter>();
    let mut ordered = (0..tool_use_blocks.len()).map(|_| None).collect::<Vec<_>>();

    while let Some((index, result)) = pending.next().await {
        if let Some(events) = &completion_events {
            events.emit(crate::events::SessionEvent::Tool(
                crate::events::ToolEvent::CompletionStatus {
                    id: result.tool_id.clone(),
                    is_error: result.result.is_error,
                },
            ));
        }
        ordered[index] = Some(result);
    }

    let results = ordered
        .into_iter()
        .map(|result| result.expect("every tool future produced one result"))
        .collect();
    (results, nested_call_count.load(Ordering::Relaxed))
}
#[cfg(test)]
pub(super) async fn run_tools_parallel(
    agent: &Agent,
    tool_ctx: &ToolContext,
    tool_use_blocks: &[ToolUseBlock],
    metadata: ToolBatchMetadata,
) -> Vec<ToolExecutionResult> {
    let snapshot = agent.tools.snapshot();
    run_tools_parallel_pinned(agent, tool_ctx, &snapshot, tool_use_blocks, metadata)
        .await
        .0
}

impl ToolInvocationBroker {
    #[must_use]
    pub fn snapshot(&self) -> mimir_tools::ToolCatalogSnapshot {
        self.catalog.snapshot()
    }

    pub async fn invoke(
        &self,
        tool: mimir_tools::PinnedTool,
        input: serde_json::Value,
        context: ToolContext,
    ) -> ToolResult {
        let runtime = &self.runtime;
        let metadata = &self.metadata;
        // Only calls nested under a model or user tool call count as evidence of the conversation's work.
        let attributable = context.extensions.get::<ToolInvocationLineage>().is_some();
        let events = context.extensions.get::<crate::SessionEventEmitter>();
        let nested_artifacts = context.extensions.get::<NestedArtifactPublications>();
        let _call = match runtime.try_call_guard() {
            Ok(call) => call,
            Err(error) => return ToolResult::error(error),
        };
        // A cancelled attempt context must not start a call, even while its conversation accepts later attempts.
        if context.cancel_token.is_cancelled() {
            return ToolResult::error("Tool execution cancelled");
        }
        let name = tool.name().to_string();
        let tool_id = format!("plugin-{}", uuid::Uuid::new_v4());
        let mut context = context;
        context.extensions = context.extensions.fork();
        context.cancel_token = context.cancel_token.child_token();
        let cancel = context.cancel_token.clone();
        let _cancel_on_drop = cancel.clone().drop_guard();
        context.tool_call_id = Some(tool_id.clone());
        // Shell launchers must see the same captured mode as the invocation policy.
        context.session_mode = metadata.mode;
        let invocation_id = uuid::Uuid::new_v4().to_string();
        context.invocation_id = Some(invocation_id.clone());

        if let Some(events) = &events {
            events.attach(&context);
        }
        let request = ToolRunRequest {
            invocation_id,
            runtime: self.runtime.clone(),
            started: Arc::new(tokio::sync::OnceCell::new()),
            presentation: tool.tool().presentation(&input),
            tool: Some(tool),
            unknown_tool: None,
            tool_id,
            tool_name: name,
            tool_input: input,
            input_repairs: Vec::new(),
            tool_ctx: context,
            turn: metadata.turn,
            message_count: metadata.message_count,
            origin: ToolInvocationOrigin::Plugin,
            mode: metadata.mode,
        };
        let execution = if request.tool_name == mimir_tools::tool_names::FINISH_GOAL {
            let input = request.tool_input.clone();
            finish_tool_execution_observed(
                request,
                input,
                ToolResult::error("finish_goal cannot be invoked through another tool")
                    .with_retry_policy(ToolRetryPolicy::ContractRejected),
                Instant::now(),
            )
            .await
        } else {
            let execution = run_single_tool(&self.interception, request);
            tokio::pin!(execution);
            tokio::select! {
                result = &mut execution => result,
                () = runtime.cancellation.cancelled() => { cancel.cancel(); execution.await }
            }
        };
        self.nested_call_count.fetch_add(1, Ordering::Relaxed);
        if let Some(events) = &events {
            events.emit(crate::events::SessionEvent::Tool(
                crate::events::ToolEvent::CompletionStatus {
                    id: execution.tool_id.clone(),
                    is_error: execution.result.is_error,
                },
            ));
        }
        let result = finalize_nested_tool(
            execution,
            runtime,
            events.as_deref(),
            metadata.message_count,
            attributable,
        )
        .await;
        if let Some(publications) = nested_artifacts {
            publications.record(
                super::tool_output::ToolOutputProjection::from_details(
                    &result.details(),
                    &result.content,
                )
                .and_then(|projection| projection.raw_artifact),
            );
        }
        result
    }
}

async fn finalize_nested_tool(
    execution: ToolExecutionResult,
    runtime: &crate::ToolExecutionRuntime,
    events: Option<&crate::SessionEventEmitter>,
    message_count: usize,
    attributable: bool,
) -> ToolResult {
    if let Some(error) = execution.persistence_error {
        return ToolResult::error(error);
    }
    let (finished, reductions) = super::tool_results::finalize_tool_output(
        runtime,
        &execution,
        Some(&format!("tool-round-{message_count}")),
        attributable,
    )
    .await;
    if let Some(events) = events {
        for event in reductions {
            events.emit(event);
        }
    }
    let mut result = execution.result;
    result.metadata = (!finished.details.is_null()).then(|| finished.details.clone());
    result.presentation = Some(finished.presentation.clone().into());
    if let Err(error) = publish_public_tool_result(runtime, &finished, events).await {
        return ToolResult::error(error);
    }
    result
}

pub(super) async fn publish_public_tool_result(
    runtime: &crate::ToolExecutionRuntime,
    finished: &crate::FinishedTool,
    events: Option<&crate::SessionEventEmitter>,
) -> Result<(), String> {
    let _commit = match events {
        Some(events) => Some(events.projection_commit().await),
        None => None,
    };
    let target = if let Some(memory) = &runtime.memory {
        let result = mimir_types::ToolResultMessage {
            tool_call_id: finished.id.clone(),
            tool_name: finished.name.clone(),
            invocation_id: Some(finished.invocation_id.clone()),
            presentation: Some(finished.presentation.clone()),
            display_content: finished.display_content.clone(),
            content: mimir_types::ToolResultContent::Text(finished.result.clone()),
            is_error: finished.is_error,
            details: finished.details.clone(),
            outcome: Some(finished.outcome.clone()),
        };
        let outcome = memory
            .append_entries(
                &runtime.session_id,
                mimir_memory::SessionAppendParent::Active,
                &[mimir_memory::SessionAppendItem::ToolFinished(result)],
            )
            .await
            .map_err(|error| format!("Could not persist tool result: {error}"))?;
        outcome
            .entry_ids
            .last()
            .cloned()
            .map(mimir_memory::SessionLeafTarget::entry)
    } else {
        None
    };
    if let Some(events) = events {
        events.emit(crate::events::SessionEvent::Tool(
            crate::events::ToolEvent::Finished(finished.clone()),
        ));
        if let Some(target) = target {
            events.committed_projection(&runtime.session_id, target);
        }
    }
    Ok(())
}

pub(super) struct ToolRunRequest {
    invocation_id: String,
    runtime: Arc<crate::ToolExecutionRuntime>,
    started: Arc<tokio::sync::OnceCell<Result<ToolPresentation, String>>>,
    pub(super) tool_id: String,
    pub(super) tool_name: String,
    pub(super) tool_input: serde_json::Value,
    /// Consumed once by result finalization.
    input_repairs: Vec<String>,

    tool: Option<mimir_tools::PinnedTool>,
    unknown_tool: Option<String>,
    presentation: ToolPresentation,
    pub(super) tool_ctx: ToolContext,
    pub(super) turn: u32,
    pub(super) message_count: usize,
    pub(super) origin: ToolInvocationOrigin,
    pub(super) mode: SessionMode,
}

#[expect(
    clippy::too_many_lines,
    reason = "tool execution keeps approval, cancellation, and terminal outcome publication together"
)]
async fn run_single_tool(
    interception: &crate::AgentInterception,
    mut request: ToolRunRequest,
) -> ToolExecutionResult {
    let _update_scope = ToolUpdateScope(
        request
            .tool_ctx
            .extensions
            .get::<mimir_tools::ToolUpdateEmitter>(),
    );
    let start = Instant::now();
    let mut executed_input = request.tool_input.clone();

    let Some(pinned) = request.tool.clone() else {
        let reason = request
            .unknown_tool
            .take()
            .unwrap_or_else(|| format!("Unknown or suppressed tool: {}", request.tool_name));
        return finish_tool_execution_observed(
            request,
            executed_input,
            ToolResult::error(reason).with_retry_policy(ToolRetryPolicy::ContractRejected),
            start,
        )
        .await;
    };
    let mut lineage = request
        .tool_ctx
        .extensions
        .get::<ToolInvocationLineage>()
        .map_or_else(Vec::new, |lineage| lineage.0.clone());
    if lineage.iter().any(|(session, generation, _)| {
        session == &request.tool_ctx.session_id && *generation == pinned.generation()
    }) {
        let path = lineage
            .iter()
            .map(|(_, _, name)| name.as_str())
            .chain(std::iter::once(request.tool_name.as_str()))
            .collect::<Vec<_>>()
            .join(" -> ");
        let result = ToolResult::error(format!("Tool invocation cycle rejected: {path}"))
            .with_retry_policy(ToolRetryPolicy::ContractRejected);
        return finish_tool_execution_observed(request, executed_input, result, start).await;
    }
    lineage.push((
        request.tool_ctx.session_id.clone(),
        pinned.generation(),
        request.tool_name.clone(),
    ));
    request.tool_ctx.extensions = request.tool_ctx.extensions.fork();
    request
        .tool_ctx
        .extensions
        .insert(ToolInvocationLineage(lineage));
    request
        .tool_ctx
        .extensions
        .insert::<Arc<dyn mimir_tools::shell::ShellLaunchPolicy>>(Arc::new(interception.clone()));
    let tool = pinned.tool();

    let (tool_input, input_repairs) = pinned.descriptor().normalize_input(request.tool_input);
    request.tool_input = tool_input;
    request.input_repairs = input_repairs;
    executed_input = request.tool_input.clone();
    request.presentation = tool.presentation(&executed_input);

    if let Some(result) =
        tool_policy::availability_denial(request.mode, tool, request.origin, &request.tool_ctx)
    {
        return finish_tool_execution_observed(request, executed_input, result, start).await;
    }

    if let Some(result) = invocation_preflight_error(
        &request.tool_ctx,
        "Tool execution skipped because its run deadline was reached",
    ) {
        return finish_tool_execution_observed(request, executed_input, result, start).await;
    }
    let pre = match run_tool_pre_execution(interception, &request).await {
        Ok(outcome) => outcome,
        Err(failure) => {
            executed_input = failure.input;
            request.presentation = tool.presentation(&executed_input);
            return finish_tool_execution_observed(request, executed_input, failure.result, start)
                .await;
        }
    };
    executed_input = pre.input.clone();
    let approved_input = pre.approved.then(|| pre.input.clone());
    request.presentation = tool.presentation(&executed_input);
    let execution = crate::ToolExecution::new(
        request.tool_ctx.clone(),
        request.tool_name.clone(),
        pre.input,
    );
    let mode = request.mode;
    let origin = request.origin;
    let executable = pinned.clone();

    let started = ToolStartedEmitter::new(&request);

    let terminal_started = started.clone();
    let host_context = request.tool_ctx.clone();

    let guard_tool = executable.clone();
    let guard_context = host_context.clone();
    let execution_guard = Arc::new(move |effective: &crate::ToolExecution| {
        invocation_guard_error(
            mode,
            origin,
            &guard_tool,
            effective.input(),
            &guard_context,
            approved_input.as_ref(),
        )
    });
    let accepted_execution = Arc::new(std::sync::Mutex::new(execution.clone()));
    let accepted_execution_for_chain = Arc::clone(&accepted_execution);
    let terminal_phase = Arc::new(AtomicU8::new(0));
    let terminal_phase_for_call = Arc::clone(&terminal_phase);
    let terminal_settled = Arc::new(tokio::sync::Notify::new());
    let terminal_settled_for_call = Arc::clone(&terminal_settled);
    let dispatch_cancel = tokio_util::sync::CancellationToken::new();
    let dispatch_cancel_for_chain = dispatch_cancel.clone();

    let dispatch = interception.tool_execution_tracked(
        execution,
        dispatch_cancel_for_chain,
        accepted_execution_for_chain,
        execution_guard,
        move |effective| {
            let executable = executable.clone();
            let host_context = host_context.clone();

            let started = terminal_started.clone();
            let terminal_phase = Arc::clone(&terminal_phase_for_call);
            let terminal_settled = Arc::clone(&terminal_settled_for_call);
            async move {
                let input = effective.input().clone();

                terminal_phase.store(1, Ordering::Release);
                let result = match started
                    .emit(executable.tool().presentation(&input), &input)
                    .await
                {
                    Ok(()) => invoke_tool(executable, input, &host_context).await,
                    Err(error) => ToolResult::error(error),
                };
                terminal_phase.store(2, Ordering::Release);
                terminal_settled.notify_waiters();
                Ok(result)
            }
        },
    );
    let mut result = match run_tool_dispatch_bounded(
        dispatch,
        request.tool_ctx.invocation_deadline,
        &request.tool_ctx.cancel_token,
        &terminal_phase,
        &terminal_settled,
        &dispatch_cancel,
    )
    .await
    {
        Bounded::Completed(Ok(result)) => result,
        Bounded::Completed(Err(failure)) => {
            ToolResult::error(format!("Agent interception failed: {failure}"))
                .with_retry_policy(ToolRetryPolicy::ContractRejected)
        }
        Bounded::Cancelled => ToolResult::error("Tool execution cancelled"),
        Bounded::Deadline => ToolResult::error("Tool execution stopped at the run deadline"),
    };
    executed_input = accepted_execution
        .lock()
        .expect("tool-execution accepted value lock")
        .input()
        .clone();

    request.presentation = tool.presentation(&executed_input);
    if let Err(error) = started
        .emit(request.presentation.clone(), &executed_input)
        .await
    {
        result = ToolResult::error(error);
    }
    let shown = result.full_output.is_some().then(|| result.content.clone());
    (executed_input, result) =
        run_tool_post_execution(interception, &request, executed_input, result, pre.context).await;
    // An interceptor may have removed text on purpose, so the unedited output is not saved.
    if shown.is_some_and(|shown| shown != result.content) {
        result.full_output = None;
    }
    request.presentation = tool.presentation(&executed_input);
    finish_tool_execution(request, executed_input, result, start)
}

async fn run_tool_dispatch_bounded<T>(
    future: impl std::future::Future<Output = T>,
    deadline: Option<mimir_tools::InvocationDeadline>,
    cancel: &tokio_util::sync::CancellationToken,
    terminal_phase: &AtomicU8,
    terminal_settled: &tokio::sync::Notify,
    dispatch_cancel: &tokio_util::sync::CancellationToken,
) -> Bounded<T> {
    tokio::pin!(future);
    let boundary = tokio::select! {
        biased;
        result = &mut future => return Bounded::Completed(result),
        () = cancel.cancelled() => Bounded::Cancelled,
        () = wait_for_invocation_deadline(deadline) => Bounded::Deadline,
    };

    // Keep polling the canonical tool until it settles, so shell cleanup and child cancellation complete.
    while terminal_phase.load(Ordering::Acquire) == 1 {
        let settled = terminal_settled.notified();
        if terminal_phase.load(Ordering::Acquire) != 1 {
            break;
        }
        tokio::select! {
            biased;
            result = &mut future => return Bounded::Completed(result),
            () = settled => {}
        }
    }
    if let Some(result) = future.as_mut().now_or_never() {
        return Bounded::Completed(result);
    }

    // Drain the dispatch so an escaped `next` task cannot reach the tool after the host operation returned.
    dispatch_cancel.cancel();
    let _ = future.await;
    boundary
}

async fn wait_for_invocation_deadline(deadline: Option<mimir_tools::InvocationDeadline>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline.instant()).await,
        None => std::future::pending().await,
    }
}

fn invocation_preflight_error(
    tool_ctx: &ToolContext,
    deadline_message: &'static str,
) -> Option<ToolResult> {
    if tool_ctx
        .invocation_deadline
        .is_some_and(|deadline| deadline.remaining().is_zero())
    {
        return Some(ToolResult::error(deadline_message));
    }
    tool_ctx
        .cancel_token
        .is_cancelled()
        .then(|| ToolResult::error("Tool execution cancelled"))
}

pub(super) fn tool_presentation(
    snapshot: &mimir_tools::ToolCatalogSnapshot,
    tool_name: &str,
    input: &serde_json::Value,
) -> ToolPresentation {
    snapshot.get(tool_name).map_or_else(
        || ToolPresentation::new(ToolDisplayKind::Generic, tool_name.replace('_', " ")),
        |tool| tool.tool().presentation(input),
    )
}

fn invocation_guard_error(
    mode: SessionMode,
    origin: ToolInvocationOrigin,
    tool: &mimir_tools::PinnedTool,
    input: &serde_json::Value,
    context: &ToolContext,
    approved_input: Option<&serde_json::Value>,
) -> Option<ToolResult> {
    if let Err(error) = tool.descriptor().validate_input(input) {
        return Some(
            ToolResult::error(format!("Tool input does not match its schema: {error}"))
                .with_retry_policy(ToolRetryPolicy::ContractRejected),
        );
    }
    if let Some(result) = tool_policy::model_execution_denial(mode, tool.tool(), origin, context) {
        return Some(result);
    }
    if approved_input.is_some_and(|approved| approved != input) {
        return Some(ToolResult::refused(
            "Permission denied: tool input changed after approval",
            mimir_types::ToolOutcome::Refused {
                reason: "tool input changed after approval".into(),
            },
        ));
    }
    None
}

async fn invoke_tool(
    tool: mimir_tools::PinnedTool,
    input: serde_json::Value,
    context: &ToolContext,
) -> ToolResult {
    if let Some(result) = invocation_preflight_error(
        context,
        "Tool execution stopped at its run deadline before invocation",
    ) {
        return result;
    }

    execute_with_cancel(tool.tool(), input, context).await
}

#[derive(Clone)]
struct ToolStartedEmitter {
    events: Option<Arc<crate::SessionEventEmitter>>,
    runtime: Arc<crate::ToolExecutionRuntime>,
    tool_name: String,
    tool_id: String,
    invocation_id: String,
    tool: Option<mimir_tools::PinnedTool>,
    working_dir: std::path::PathBuf,
    started: Arc<tokio::sync::OnceCell<Result<ToolPresentation, String>>>,
}

impl ToolStartedEmitter {
    fn new(request: &ToolRunRequest) -> Self {
        Self {
            tool: request.tool.clone(),
            working_dir: request.tool_ctx.working_dir.clone(),
            events: request
                .tool_ctx
                .extensions
                .get::<crate::SessionEventEmitter>(),
            runtime: request.runtime.clone(),
            tool_name: request.tool_name.clone(),
            tool_id: request.tool_id.clone(),
            invocation_id: request.invocation_id.clone(),
            started: request.started.clone(),
        }
    }

    async fn emit(
        &self,
        presentation: ToolPresentation,
        input: &serde_json::Value,
    ) -> Result<(), String> {
        let outcome = self
            .started
            .get_or_init(|| async {
                let _commit = match &self.events {
                    Some(events) => Some(events.projection_commit().await),
                    None => None,
                };
                let start = mimir_types::ToolInvocationStart {
                    tool_call_id: self.tool_id.clone(),
                    tool_name: self.tool_name.clone(),
                    input: input.clone(),
                    invocation: mimir_types::ToolInvocation {
                        id: self.invocation_id.clone(),
                        start: presentation.clone(),
                    },
                };
                let target = if let Some(memory) = &self.runtime.memory {
                    let outcome = memory
                        .append_entries(
                            &self.runtime.session_id,
                            mimir_memory::SessionAppendParent::Active,
                            &[mimir_memory::SessionAppendItem::ToolStarted(start)],
                        )
                        .await
                        .map_err(|error| format!("Could not persist tool admission: {error}"))?;
                    outcome
                        .entry_ids
                        .last()
                        .cloned()
                        .map(mimir_memory::SessionLeafTarget::entry)
                } else {
                    None
                };
                if let Some(events) = &self.events {
                    events.emit(crate::events::SessionEvent::Tool(
                        crate::events::ToolEvent::Started {
                            name: self.tool_name.clone(),
                            id: self.tool_id.clone(),
                            invocation_id: self.invocation_id.clone(),
                            presentation: presentation.clone(),
                            target_path: self.tool.as_ref().and_then(|tool| {
                                tool.tool().written_file(input, &self.working_dir)
                            }),
                            input: super::tool_events::started_tool_input(
                                &self.runtime.tool_runtime,
                                &self.tool_name,
                                input,
                            ),
                        },
                    ));
                    if let Some(target) = target {
                        events.committed_projection(&self.runtime.session_id, target);
                    }
                }
                Ok(presentation)
            })
            .await;
        outcome.as_ref().map(|_| ()).map_err(Clone::clone)
    }
}

async fn finish_tool_execution_observed(
    request: ToolRunRequest,
    executed_input: serde_json::Value,
    mut result: ToolResult,
    start: Instant,
) -> ToolExecutionResult {
    if let Err(error) = ToolStartedEmitter::new(&request)
        .emit(request.presentation.clone(), &executed_input)
        .await
    {
        result = ToolResult::error(error);
    }
    finish_tool_execution(request, executed_input, result, start)
}

fn input_repair_notice(repairs: &[String]) -> Option<String> {
    const NOTICE_BUDGET: usize = 400;
    if repairs.is_empty() {
        return None;
    }
    let joined = repairs.join("; ");
    let bounded = if joined.chars().count() > NOTICE_BUDGET {
        let truncated: String = joined.chars().take(NOTICE_BUDGET - 3).collect();
        format!("{truncated}...")
    } else {
        joined
    };
    Some(format!("Input normalized: {bounded}"))
}

fn finish_tool_execution(
    request: ToolRunRequest,
    executed_input: serde_json::Value,
    mut result: ToolResult,
    start: Instant,
) -> ToolExecutionResult {
    let admitted = request
        .started
        .get()
        .and_then(|value| value.as_ref().ok())
        .unwrap_or(&request.presentation);
    let mut styled = admitted.clone();
    let style = request
        .tool_ctx
        .extensions
        .get::<mimir_tools::ToolUpdateEmitter>()
        .and_then(|updates| updates.style());
    if let Some(style) = &style {
        style.apply(&mut styled);
    }
    let mut presentation = result
        .presentation
        .as_ref()
        .map_or(styled.clone(), |overrides| overrides.resolve(styled));
    let refusal = result.outcome.take();
    let outcome = if !result.is_error {
        mimir_types::ToolOutcome::Completed
    } else if request.tool_ctx.cancel_token.is_cancelled() {
        // A failure after cancellation reports the interruption, not the tool.
        mimir_types::ToolOutcome::Cancelled
    } else {
        refusal.unwrap_or(mimir_types::ToolOutcome::Failed)
    };
    // A run the call reported settles with the call unless its result says otherwise.
    if style.is_some_and(|style| style.subagent.is_some())
        && result
            .presentation
            .as_ref()
            .is_none_or(|overrides| overrides.subagent.is_none())
        && let Some(run) = presentation
            .subagent
            .as_mut()
            .filter(|run| !run.status.is_terminal())
    {
        run.status = if outcome == mimir_types::ToolOutcome::Cancelled {
            mimir_types::SubagentRunStatus::Interrupted
        } else if result.is_error {
            mimir_types::SubagentRunStatus::Failed
        } else {
            mimir_types::SubagentRunStatus::Completed
        };
    }
    result.display_content = mimir_types::bounded_display_content(result.display_content);
    if let Some(notice) = input_repair_notice(&request.input_repairs) {
        result.content.push_str("\n\n");
        result.content.push_str(&notice);
    }
    let persistence_error = request
        .started
        .get()
        .and_then(|value| value.as_ref().err())
        .cloned();
    ToolExecutionResult {
        invocation_id: request.invocation_id,
        presentation,
        outcome,
        persistence_error,
        tool_id: request.tool_id,
        tool_name: request.tool_name,
        tool_input: executed_input,
        result,
        duration: start.elapsed(),
    }
}

async fn execute_with_cancel(
    tool: &dyn mimir_tools::Tool,
    input: serde_json::Value,
    ctx: &ToolContext,
) -> ToolResult {
    let invocation_cancel = ctx.cancel_token.child_token();
    let mut invocation_ctx = ctx.clone();
    invocation_ctx.cancel_token = invocation_cancel.clone();
    let execution = tool.execute(input, &invocation_ctx);
    tokio::pin!(execution);

    // A submitted user answer is durable input and wins over a simultaneous interrupt.
    let prefer_completed_result = tool.name() == mimir_tools::tool_names::ASK_USER;

    // Shell handles cancellation and deadlines itself, to drain partial output and persist terminal state.
    if tool.name() == mimir_tools::tool_names::SHELL {
        return execution.await;
    }

    if ctx.invocation_deadline.is_none() {
        return tokio::select! {
            biased;
            () = ctx.cancel_token.cancelled() => {
                if prefer_completed_result
                    && let Some(result) = execution.as_mut().now_or_never()
                {
                    return result;
                }
                invocation_cancel.cancel();
                ToolResult::error("Tool execution cancelled")
            }
            result = &mut execution => result,
        };
    }

    let deadline = ctx
        .invocation_deadline
        .expect("bounded invocation has a deadline");
    tokio::select! {
        biased;
        () = ctx.cancel_token.cancelled() => {
            if prefer_completed_result
                && let Some(result) = execution.as_mut().now_or_never()
            {
                return result;
            }
            invocation_cancel.cancel();
            ToolResult::error("Tool execution cancelled")
        }
        result = &mut execution => result,
        () = tokio::time::sleep_until(deadline.instant()) => {
            if prefer_completed_result
                && let Some(result) = execution.as_mut().now_or_never()
            {
                return result;
            }
            invocation_cancel.cancel();
            ToolResult::error("Tool execution stopped at the run deadline")
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use mimir_tools::{
        Extensions, ToolContext, ToolRuntimeState,
        ask_user::{AskUserAnswer, AskUserQuestionTool, AskUserResponse},
    };
    use tokio_util::sync::CancellationToken;

    use super::execute_with_cancel;

    #[tokio::test]
    async fn ready_ask_user_answer_wins_over_immediate_cancellation() {
        let cancel_token = CancellationToken::new();
        let ctx = ToolContext {
            working_dir: std::env::temp_dir(),
            session_id: "ask-user-cancel-test".to_string(),
            cancel_token: cancel_token.clone(),
            tool_call_id: Some("ask-1".to_string()),
            invocation_id: None,
            session_mode: mimir_types::SessionMode::Build,
            invocation_deadline: None,
            tool_runtime: ToolRuntimeState::default(),
            extensions: Extensions::default(),
        };
        let runtime = ctx.tool_runtime.clone();
        let task = tokio::spawn(async move {
            execute_with_cancel(
                &AskUserQuestionTool,
                serde_json::json!({
                    "questions": [{"id": "provider", "prompt": "Which provider?"}]
                }),
                &ctx,
            )
            .await
        });
        tokio::time::timeout(Duration::from_secs(1), async {
            while runtime.user_requests().is_empty() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("ask_user should become ready");
        let response = AskUserResponse {
            answers: vec![AskUserAnswer {
                question_id: "provider".to_string(),
                selected_options: Vec::new(),
                freeform_text: Some("Use both".to_string()),
                none_of_above: false,
            }],
        };

        assert!(runtime.user_requests().answer(
            &runtime.user_requests().pending()[0].id,
            None,
            response.clone()
        ));
        cancel_token.cancel();
        let result = task.await.expect("ask_user execution should finish");

        assert!(!result.is_error);
        assert_eq!(
            result
                .metadata
                .as_ref()
                .and_then(AskUserResponse::from_details),
            Some(response)
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn shell_cancellation_returns_partial_output_and_terminal_metadata() {
        let cancel_token = CancellationToken::new();
        let ctx = ToolContext {
            working_dir: std::env::temp_dir(),
            session_id: "shell-cancel-test".to_string(),
            cancel_token: cancel_token.clone(),
            tool_call_id: Some("shell-1".to_string()),
            invocation_id: None,
            session_mode: mimir_types::SessionMode::Build,
            invocation_deadline: None,
            tool_runtime: ToolRuntimeState::default(),
            extensions: Extensions::default(),
        };
        let task = tokio::spawn(async move {
            execute_with_cancel(
                &mimir_tools::shell::ShellTool,
                serde_json::json!({"command": "printf partial; sleep 10"}),
                &ctx,
            )
            .await
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        cancel_token.cancel();

        let result = tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .expect("cancelled shell should drain promptly")
            .expect("shell task");
        assert!(result.content.contains("partial"), "{}", result.content);
        assert_eq!(
            result
                .metadata
                .as_ref()
                .and_then(|details| details.get("terminationReason"))
                .and_then(serde_json::Value::as_str),
            Some("cancelled")
        );
    }
}
