// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_memory::{SessionBranchSummary, SessionLeafTarget, SessionProjectionSnapshot};
use mimir_types::{MimirError, Result};
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent, TreeNavigationRequest, TreeNavigationTarget, TreeSummaryMode, branch_summary,
    events::{AgentControl, RunEvent, SessionEvent, TreeNavigationOutcome},
};

use super::{
    cancel::{self, ActiveRunGuard},
    history,
};

const BRANCH_SUMMARY_INPUT_CHAR_BUDGET: usize = 80_000;
const BRANCH_SUMMARY_MAX_TOKENS: u32 = 4_096;

#[expect(
    clippy::too_many_lines,
    reason = "tree navigation keeps cancellation gates adjacent to branch state changes"
)]
pub(crate) async fn navigate_tree_streaming(
    agent: &Agent,
    event_tx: crate::SessionEventEmitter,
    mut control_rx: mpsc::Receiver<AgentControl>,
    graceful_cancel: CancellationToken,
    request: TreeNavigationRequest,
) -> Result<TreeNavigationOutcome> {
    let run_cancel = cancel::install_active_run_cancel(agent)?;
    let _active_run = ActiveRunGuard::new(agent);
    match poll_navigation_cancellation(agent, &mut control_rx, &run_cancel, &graceful_cancel) {
        Some(cancel::CancellationKind::Graceful) => return Ok(TreeNavigationOutcome::Cancelled),
        Some(cancel::CancellationKind::Hard) => return Err(MimirError::Cancelled),
        None => {}
    }

    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Err(MimirError::Config(
            "Tree navigation requires an ordered session store".to_string(),
        ));
    };

    let from_target = if let Some(target) = request.from.clone() {
        target
    } else {
        tokio::select! {
            result = memory.active_leaf_target(session_id) => result?,
            () = graceful_cancel.cancelled() => {
                if cancel::hard_cancelled(agent, &run_cancel) {
                    return Err(MimirError::Cancelled);
                }
                return Ok(TreeNavigationOutcome::Cancelled);
            }
            () = agent.runtime.cancel_token.cancelled() => return Err(MimirError::Cancelled),
            () = run_cancel.cancelled() => return Err(MimirError::Cancelled),
        }
    };
    let projection = tokio::select! {
        result = memory.project_session(session_id, from_target.clone()) => result?,
        () = graceful_cancel.cancelled() => {
            if cancel::hard_cancelled(agent, &run_cancel) {
                return Err(MimirError::Cancelled);
            }
            return Ok(TreeNavigationOutcome::Cancelled);
        }
        () = agent.runtime.cancel_token.cancelled() => return Err(MimirError::Cancelled),
        () = run_cancel.cancelled() => return Err(MimirError::Cancelled),
    };
    let selection = tokio::select! {
        result = async {
            match &request.target {
                TreeNavigationTarget::Selection(entry_id) => {
                    memory.resolve_session_selection(session_id, entry_id).await
                }
                TreeNavigationTarget::ActiveRun(entry_id) => {
                    memory.resolve_stream_rewind_selection(session_id, entry_id).await
                }
            }
        } => result?,
        () = graceful_cancel.cancelled() => {
            if cancel::hard_cancelled(agent, &run_cancel) {
                return Err(MimirError::Cancelled);
            }
            return Ok(TreeNavigationOutcome::Cancelled);
        }
        () = agent.runtime.cancel_token.cancelled() => return Err(MimirError::Cancelled),
        () = run_cancel.cancelled() => return Err(MimirError::Cancelled),
    };
    let summary_boundary = if selection.editor_text.is_some() {
        SessionLeafTarget::Entry(selection.selected_entry_id)
    } else {
        selection.target_leaf.clone()
    };
    let target = selection.target_leaf;
    let editor_text = selection.editor_text;
    match poll_navigation_cancellation(agent, &mut control_rx, &run_cancel, &graceful_cancel) {
        Some(cancel::CancellationKind::Graceful) => return Ok(TreeNavigationOutcome::Cancelled),
        Some(cancel::CancellationKind::Hard) => return Err(MimirError::Cancelled),
        None => {}
    }

    let from_leaf_id = match &projection.active_leaf {
        SessionLeafTarget::Entry(id) => Some(id.clone()),
        SessionLeafTarget::Default | SessionLeafTarget::Root => None,
    };

    let projection = match request.summary {
        TreeSummaryMode::None => {
            let result = set_projection_without_summary(
                agent,
                session_id,
                &target,
                &run_cancel,
                &graceful_cancel,
            )
            .await;
            match result {
                Ok(projection) => projection,
                Err(MimirError::Cancelled)
                    if graceful_cancel.is_cancelled()
                        && !cancel::hard_cancelled(agent, &run_cancel) =>
                {
                    return Ok(TreeNavigationOutcome::Cancelled);
                }
                Err(error) => return Err(error),
            }
        }
        TreeSummaryMode::Summarize {
            custom_instructions,
        } => {
            let result = navigate_with_summary(SummaryNavigation {
                agent,
                event_tx: &event_tx,
                control_rx: &mut control_rx,
                run_cancel: &run_cancel,
                graceful_cancel: &graceful_cancel,
                session_id,
                target,
                summary_boundary,
                from_leaf_id,
                custom_instructions,
            })
            .await;
            match result {
                Ok(projection) => projection,
                Err(MimirError::Cancelled)
                    if graceful_cancel.is_cancelled()
                        && !cancel::hard_cancelled(agent, &run_cancel) =>
                {
                    return Ok(TreeNavigationOutcome::Cancelled);
                }
                Err(error) => return Err(error),
            }
        }
    };

    Ok(TreeNavigationOutcome::Succeeded {
        projection,
        editor_text,
    })
}

struct SummaryNavigation<'a> {
    agent: &'a Agent,
    event_tx: &'a crate::SessionEventEmitter,
    control_rx: &'a mut mpsc::Receiver<AgentControl>,
    run_cancel: &'a tokio_util::sync::CancellationToken,
    graceful_cancel: &'a CancellationToken,
    session_id: &'a str,
    target: SessionLeafTarget,
    summary_boundary: SessionLeafTarget,
    from_leaf_id: Option<String>,
    custom_instructions: Option<String>,
}

fn concrete_entry_id(target: &SessionLeafTarget) -> Option<&str> {
    match target {
        SessionLeafTarget::Entry(id) => Some(id),
        SessionLeafTarget::Default | SessionLeafTarget::Root => None,
    }
}

async fn navigate_with_summary(
    input: SummaryNavigation<'_>,
) -> Result<Arc<SessionProjectionSnapshot>> {
    let SummaryNavigation {
        agent,
        event_tx,
        control_rx,
        run_cancel,
        graceful_cancel,
        session_id,
        target,
        summary_boundary,
        from_leaf_id,
        custom_instructions,
    } = input;

    let (Some(memory), Some(from_leaf_id)) = (&agent.integrations.memory, from_leaf_id.as_deref())
    else {
        return set_projection_without_summary(
            agent,
            session_id,
            &target,
            run_cancel,
            graceful_cancel,
        )
        .await;
    };
    let target_leaf_id = concrete_entry_id(&target).map(ToString::to_string);
    if concrete_entry_id(&summary_boundary) == Some(from_leaf_id) {
        return set_projection_without_summary(
            agent,
            session_id,
            &target,
            run_cancel,
            graceful_cancel,
        )
        .await;
    }

    let abandoned = memory
        .abandoned_branch_messages(session_id, from_leaf_id, summary_boundary)
        .await?;
    if abandoned.is_empty() {
        return set_projection_without_summary(
            agent,
            session_id,
            &target,
            run_cancel,
            graceful_cancel,
        )
        .await;
    }

    emit_status(event_tx, "Summarizing branch");
    let result = tokio::select! {
        result = branch_summary::summarize_branch(
            &agent.runtime.summary,
            &abandoned,
            BRANCH_SUMMARY_INPUT_CHAR_BUDGET,
            BRANCH_SUMMARY_MAX_TOKENS,
            custom_instructions.as_deref(),
        ) => result?,
        () = graceful_cancel.cancelled() => return Err(MimirError::Cancelled),
        () = agent.runtime.cancel_token.cancelled() => return Err(MimirError::Cancelled),
        () = run_cancel.cancelled() => return Err(MimirError::Cancelled),
    };

    cancel::handle_control_messages(control_rx, run_cancel, graceful_cancel)?;
    if cancel::hard_cancelled(agent, run_cancel) {
        return Err(MimirError::Cancelled);
    }

    let branch_summary = SessionBranchSummary {
        summary: format_branch_summary(&result),
        source_leaf_id: from_leaf_id.to_string(),
        target_leaf_id,
        message_count: result.message_count,
        custom_prompt: custom_instructions,
        usage: result.usage.clone(),
    };
    // Once the commit starts, let it finish: cancellation must not report failure after durable state moved.
    let outcome = memory
        .move_active_leaf(session_id, target, Some(branch_summary))
        .await?;
    let projection = outcome.projection;
    replace_agent_projection(agent, &projection).await?;
    emit_status(event_tx, "Tree branch selected");
    Ok(projection)
}

async fn set_projection_without_summary(
    agent: &Agent,
    session_id: &str,
    target: &SessionLeafTarget,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
) -> Result<Arc<SessionProjectionSnapshot>> {
    let Some(memory) = &agent.integrations.memory else {
        return Err(MimirError::Config(
            "Tree navigation requires an ordered session store".to_string(),
        ));
    };
    if cancel::hard_cancelled(agent, run_cancel) || graceful_cancel.is_cancelled() {
        return Err(MimirError::Cancelled);
    }
    // Do not drop the durable move after its commit has started.
    let projection = memory
        .move_active_leaf(session_id, target.clone(), None)
        .await?
        .projection;
    replace_agent_projection(agent, &projection).await?;
    Ok(projection)
}

fn poll_navigation_cancellation(
    agent: &Agent,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
) -> Option<cancel::CancellationKind> {
    if cancel::hard_cancelled(agent, run_cancel) {
        return Some(cancel::CancellationKind::Hard);
    }
    let cancellation = cancel::poll_cancellation(control_rx, run_cancel, graceful_cancel);
    if cancel::hard_cancelled(agent, run_cancel) {
        Some(cancel::CancellationKind::Hard)
    } else {
        cancellation
    }
}

async fn replace_agent_projection(
    agent: &Agent,
    projection: &SessionProjectionSnapshot,
) -> Result<()> {
    agent.restore_session_projection(projection);
    history::restore_session_projection(agent, projection).await
}

fn format_branch_summary(result: &branch_summary::BranchSummaryResult) -> String {
    let mut summary = String::from("[BRANCH_SUMMARY]\n");
    summary.push_str(
        "The user left another branch of this session. Treat this as context from that abandoned \
         branch, not as a new request.\n\n",
    );
    summary.push_str(result.summary.trim());
    let file_operations = result.file_operations.render();
    if !file_operations.trim().is_empty() {
        summary.push_str("\n\nRecorded file operations from the abandoned branch:\n");
        summary.push_str(&file_operations);
    }
    summary.push_str("\n\nAbandoned branch input estimate: ");
    summary.push_str(&result.token_estimate.to_string());
    summary.push_str(" tokens.");
    summary
}

fn emit_status(event_tx: &crate::SessionEventEmitter, status: &'static str) {
    event_tx.emit(SessionEvent::Run(RunEvent::Status(status.to_string())));
}
