// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::sync::{Arc, Mutex};

use mimir_tools::{
    InvocationDeadline, ToolResult, ToolRetryPolicy,
    ask_user::{AskUserOption, AskUserQuestion, AskUserResponse},
};
use mimir_types::{SessionMode, ToolOutcome};
use tokio_util::sync::CancellationToken;

use crate::{
    AgentInterception, ToolPostExecution, ToolPreExecution, ToolPreExecutionOutcome,
    interception::InterceptionFailure,
};

use super::{tool_invocation::ToolRunRequest, tool_policy::ToolInvocationOrigin};

pub(super) struct EffectiveToolPreExecution {
    pub(super) input: serde_json::Value,

    pub(super) approved: bool,
    pub(super) context: Vec<String>,
}

/// Plan mode cannot tell which commands are read-only, so every model command waits for the person's approval.
fn required_approval(
    request: &ToolRunRequest,
    effective: &ToolPreExecution,
) -> Option<(String, bool)> {
    use mimir_tools::ask_user::{ChangeApproval, NoApprover};

    let extensions = &request.tool_ctx.extensions;
    if request.mode == SessionMode::Plan
        && request.origin != ToolInvocationOrigin::User
        && ChangeApproval::covers_command(effective.tool_name(), &effective.input)
    {
        return Some((
            "plan mode asks before every command".to_string(),
            extensions.get::<NoApprover>().is_none(),
        ));
    }
    let policy = extensions.get::<ChangeApproval>()?;
    ChangeApproval::covers(effective.tool_name(), &effective.input).then(|| {
        (
            "approval is on for commands and file changes".to_string(),
            policy.can_ask,
        )
    })
}

pub(super) struct FailedToolPreExecution {
    pub(super) input: serde_json::Value,
    pub(super) result: ToolResult,
}

#[expect(
    clippy::result_large_err,
    reason = "pre-execution failures retain the effective input and owner-authored result"
)]
pub(super) async fn run_tool_pre_execution(
    interception: &AgentInterception,
    request: &ToolRunRequest,
) -> Result<EffectiveToolPreExecution, FailedToolPreExecution> {
    let candidate = ToolPreExecution::new(
        request.tool_ctx.clone(),
        request.tool_name.clone(),
        request.tool_input.clone(),
        request.turn,
        request.message_count,
    );
    let accepted = Arc::new(Mutex::new(candidate.clone()));
    let outcome = match run_bounded(
        interception.tool_pre_execution_tracked(candidate, Arc::clone(&accepted)),
        request.tool_ctx.invocation_deadline,
        &request.tool_ctx.cancel_token,
    )
    .await
    {
        Bounded::Completed(Ok(outcome)) => outcome,
        Bounded::Completed(Err(failure)) => {
            return Err(effective_pre_failure(
                failure.effective,
                interception_error(failure.failure),
            ));
        }
        Bounded::Cancelled => {
            let effective = accepted
                .lock()
                .expect("tool-pre accepted value lock")
                .clone();
            return Err(effective_pre_failure(
                effective,
                ToolResult::error("Tool execution cancelled"),
            ));
        }
        Bounded::Deadline => {
            let effective = accepted
                .lock()
                .expect("tool-pre accepted value lock")
                .clone();
            return Err(effective_pre_failure(
                effective,
                ToolResult::error("Tool execution stopped at its run deadline before invocation"),
            ));
        }
    };
    match outcome {
        ToolPreExecutionOutcome::Continue(effective) => {
            // After interceptors, so the person approves what runs.
            if let Some((reason, can_ask)) = required_approval(request, &effective) {
                if can_ask {
                    return request_tool_approval(request, effective, reason).await;
                }
                return Err(effective_pre_failure(
                    effective,
                    ToolResult::refused(
                        format!(
                            "Tool execution denied: {reason}, and nobody can approve in this session"
                        ),
                        ToolOutcome::Refused { reason },
                    ),
                ));
            }
            Ok(EffectiveToolPreExecution {
                input: effective.input,

                approved: false,
                context: effective.context,
            })
        }
        ToolPreExecutionOutcome::Ask(effective, reason) => {
            if request
                .tool_ctx
                .extensions
                .get::<mimir_tools::ask_user::NoApprover>()
                .is_some()
            {
                let reason = format!("{}; nobody can approve in this session", reason.trim());
                return Err(effective_pre_failure(
                    effective,
                    ToolResult::refused(
                        format!("Tool execution denied: {reason}"),
                        ToolOutcome::Refused { reason },
                    ),
                ));
            }
            request_tool_approval(request, effective, reason).await
        }
        ToolPreExecutionOutcome::Deny(effective, reason) => Err(effective_pre_failure(
            effective,
            ToolResult::refused(
                format!("Tool execution denied: {reason}"),
                ToolOutcome::Refused { reason },
            ),
        )),
    }
}

fn effective_pre_failure(
    effective: ToolPreExecution,
    mut result: ToolResult,
) -> FailedToolPreExecution {
    let presentation = result.presentation.get_or_insert_with(Default::default);
    presentation.title = Some("Blocked".into());
    FailedToolPreExecution {
        input: effective.input,
        result: with_model_context(result, effective.context),
    }
}

struct ToolApprovalGuard {
    events: Option<Arc<crate::SessionEventEmitter>>,
    id: String,
}

impl Drop for ToolApprovalGuard {
    fn drop(&mut self) {
        if let Some(events) = &self.events {
            events.emit(crate::SessionEvent::Tool(
                crate::ToolEvent::ApprovalSettled {
                    id: self.id.clone(),
                },
            ));
        }
    }
}

fn approval_text(text: &str, limit: usize) -> String {
    let mut characters = text.chars().flat_map(char::escape_debug);
    let mut preview: String = characters.by_ref().take(limit).collect();
    if characters.next().is_some() {
        preview.push('…');
    }
    preview
}

fn approval_input(input: &serde_json::Value) -> String {
    for key in ["command", "file_path", "path", "question"] {
        if let Some(value) = input.get(key).and_then(serde_json::Value::as_str) {
            return format!("{key}: {}", approval_text(value, 240));
        }
    }
    approval_text(&input.to_string(), 240)
}

#[expect(
    clippy::result_large_err,
    reason = "approval failures retain the effective input and owner-authored result"
)]
async fn request_tool_approval(
    request: &ToolRunRequest,
    effective: ToolPreExecution,
    reason: String,
) -> Result<EffectiveToolPreExecution, FailedToolPreExecution> {
    const APPROVE: &str = "Approve";
    let question = AskUserQuestion {
        id: "approve_tool_execution".to_string(),
        prompt: format!(
            "Allow `{}` to run? {} — {}",
            approval_text(effective.tool_name(), 80),
            approval_input(&effective.input),
            approval_text(reason.trim(), 160)
        ),
        allow_multiple: false,
        options: vec![
            AskUserOption {
                label: APPROVE.to_string(),
                description: "Run this tool call with the intercepted input.".to_string(),
            },
            AskUserOption {
                label: "Deny".to_string(),
                description: "Do not run this tool call.".to_string(),
            },
        ],
    };
    let questions = vec![question];
    let input_json = effective.input.to_string();
    let approval = mimir_tools::ask_user::ToolApprovalDetails {
        tool: effective.tool_name().to_owned(),
        cwd: request.tool_ctx.working_dir.display().to_string(),
        reason,
        input_json: (input_json.len() <= 64 * 1024).then_some(input_json),
    };
    if matches!(
        effective.tool_name(),
        mimir_tools::tool_names::EDIT_FILE | mimir_tools::tool_names::WRITE_FILE
    ) && let Some(path) = effective
        .input
        .get("path")
        .and_then(serde_json::Value::as_str)
    {
        let snapshot = mimir_tools::file_access::capture_approval_file(&request.tool_ctx, path);
        let failure = match run_bounded(
            snapshot,
            request.tool_ctx.invocation_deadline,
            &request.tool_ctx.cancel_token,
        )
        .await
        {
            Bounded::Completed(Ok(())) => None,
            Bounded::Completed(Err(error)) => {
                Some(format!("Could not prepare file approval: {error}"))
            }
            Bounded::Cancelled => Some("Tool approval was cancelled".into()),
            Bounded::Deadline => Some("Tool approval stopped at the run deadline".into()),
        };
        if let Some(reason) = failure {
            return Err(effective_pre_failure(
                effective,
                ToolResult::error(reason).with_retry_policy(ToolRetryPolicy::Refused),
            ));
        }
    }
    let response = request
        .tool_ctx
        .tool_runtime
        .begin_tool_approval(questions.clone(), approval);
    let events = request
        .tool_ctx
        .extensions
        .get::<crate::SessionEventEmitter>();
    let id = response.request().id.clone();
    let _guard = ToolApprovalGuard {
        events: events.clone(),
        id: id.clone(),
    };
    if let Some(events) = events {
        events.emit(crate::SessionEvent::Tool(
            crate::ToolEvent::ApprovalRequested {
                id,
                name: effective.tool_name().to_string(),
                questions,
            },
        ));
    }
    match run_bounded(
        response,
        request.tool_ctx.invocation_deadline,
        &request.tool_ctx.cancel_token,
    )
    .await
    {
        Bounded::Completed(Ok(AskUserResponse { answers }))
            if answers.iter().any(|answer| {
                answer.question_id == "approve_tool_execution"
                    && answer.selected_options.iter().any(|value| value == APPROVE)
            }) =>
        {
            Ok(EffectiveToolPreExecution {
                input: effective.input,

                approved: true,
                context: effective.context,
            })
        }
        Bounded::Completed(Ok(AskUserResponse { answers })) => {
            let said = answers
                .iter()
                .filter_map(|answer| answer.freeform_text.as_deref())
                .map(str::trim)
                .find(|text| !text.is_empty());
            let message = said.map_or_else(
                || "The user denied this tool call.".to_string(),
                |said| format!("The user denied this tool call and said: {said}"),
            );
            Err(effective_pre_failure(
                effective,
                ToolResult::refused(
                    message,
                    ToolOutcome::Denied {
                        reason: said.map(str::to_owned),
                    },
                ),
            ))
        }
        Bounded::Completed(Err(_)) | Bounded::Cancelled => Err(effective_pre_failure(
            effective,
            ToolResult::error("Tool approval was cancelled")
                .with_retry_policy(ToolRetryPolicy::Refused),
        )),
        Bounded::Deadline => Err(effective_pre_failure(
            effective,
            ToolResult::error("Tool approval stopped at the run deadline")
                .with_retry_policy(ToolRetryPolicy::Refused),
        )),
    }
}

pub(super) async fn run_tool_post_execution(
    interception: &AgentInterception,
    request: &ToolRunRequest,
    input: serde_json::Value,
    result: ToolResult,
    context: Vec<String>,
) -> (serde_json::Value, ToolResult) {
    let candidate = ToolPostExecution::new(
        request.tool_ctx.clone(),
        request.tool_name.clone(),
        input.clone(),
        result,
        context,
        request.turn,
        request.message_count,
    );
    let accepted = Arc::new(Mutex::new(candidate.clone()));
    match run_bounded(
        interception.tool_post_execution_tracked(candidate, Arc::clone(&accepted)),
        request.tool_ctx.invocation_deadline,
        &request.tool_ctx.cancel_token,
    )
    .await
    {
        Bounded::Completed(Ok(effective)) => {
            let result = with_model_context(effective.result, effective.context);
            (input, result)
        }
        Bounded::Completed(Err(failure)) => {
            let effective = failure.effective;
            let result = interception_error_with_base(failure.failure, effective.result);
            let result = with_model_context(result, effective.context);
            (input, result)
        }
        Bounded::Cancelled => {
            let effective = accepted
                .lock()
                .expect("tool-post accepted value lock")
                .clone();
            let result = post_processing_error_with_base(
                "Tool execution cancelled during post-processing",
                effective.result,
            );
            let result = with_model_context(result, effective.context);
            (input, result)
        }
        Bounded::Deadline => {
            let effective = accepted
                .lock()
                .expect("tool-post accepted value lock")
                .clone();
            let result = post_processing_error_with_base(
                "Tool execution stopped at its run deadline during post-processing",
                effective.result,
            );
            let result = with_model_context(result, effective.context);
            (input, result)
        }
    }
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "the error adapter consumes the failed operation outcome and is used at owned error conversion boundaries"
)]
fn interception_error(failure: InterceptionFailure) -> ToolResult {
    ToolResult::error(format!("Agent interception failed: {failure}"))
        .with_retry_policy(ToolRetryPolicy::ContractRejected)
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "the error adapter consumes the failed operation outcome and is used at owned error conversion boundaries"
)]
fn interception_error_with_base(
    failure: InterceptionFailure,
    mut result: ToolResult,
) -> ToolResult {
    result.content = format!("Agent interception failed: {failure}");
    result.model_content = None;
    result.is_error = true;
    result.retry_policy = ToolRetryPolicy::ContractRejected;
    result
}

fn post_processing_error_with_base(message: &str, mut result: ToolResult) -> ToolResult {
    result.content = message.to_string();
    result.model_content = None;
    result.is_error = true;
    result.retry_policy = ToolRetryPolicy::Retryable;
    result
}

fn with_model_context(mut result: ToolResult, context: Vec<String>) -> ToolResult {
    let context = context
        .into_iter()
        .map(|item| item.trim().to_string())
        .filter(|item| !item.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    if !context.is_empty() {
        result = result.with_model_guidance(context);
    }
    result
}

pub(super) enum Bounded<T> {
    Completed(T),
    Cancelled,
    Deadline,
}

pub(super) async fn run_bounded<T>(
    future: impl std::future::Future<Output = T>,
    deadline: Option<InvocationDeadline>,
    cancel: &CancellationToken,
) -> Bounded<T> {
    tokio::select! {
        biased;
        result = future => Bounded::Completed(result),
        () = cancel.cancelled() => Bounded::Cancelled,
        () = wait_for_deadline(deadline) => Bounded::Deadline,
    }
}

async fn wait_for_deadline(deadline: Option<InvocationDeadline>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline.instant()).await,
        None => std::future::pending().await,
    }
}
