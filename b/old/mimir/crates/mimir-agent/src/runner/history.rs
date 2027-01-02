// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::{
    Agent,
    events::{LifecycleEvent, SessionEvent},
};
use mimir_memory::{
    SessionAppendItem, SessionAppendParent, SessionFileContextRecord, SessionFileContextSource,
    SessionProjectionSnapshot,
};
use mimir_tools::{FileContextRecord, FileContextSource};
use mimir_types::{Message, MimirError, Result};
use std::path::PathBuf;

pub(super) async fn load_session_history(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
) -> Result<()> {
    let Some((session_id, count)) = load_persisted_session_history(agent).await? else {
        return Ok(());
    };
    let event = SessionEvent::Lifecycle(LifecycleEvent::Loaded {
        session_id,
        message_count: count,
    });
    event_tx.emit(event);
    Ok(())
}

async fn load_persisted_session_history(agent: &Agent) -> Result<Option<(String, usize)>> {
    if !agent.conversation.messages.lock().is_empty() {
        return Ok(None);
    }

    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(None);
    };

    let mut history = memory.load(session_id).await?;

    if let Err(error) = agent.cleanup_tool_output_artifacts().await {
        tracing::warn!(
            target: "mimir_agent",
            session_id,
            error = %error,
            "raw tool-output artifact cleanup failed"
        );
    }
    if history.is_empty() {
        restore_persisted_mode(agent).await?;
        return Ok(None);
    }

    crate::conversation::normalize_cancelled_tool_call_artifacts(&mut history);
    let count = history.len();
    agent.restore_status_state(&history);
    agent.conversation.messages.lock().extend(history);
    restore_persisted_mode(agent).await?;
    Ok(Some((session_id.clone(), count)))
}

pub(super) fn emit_session_saved(agent: &Agent, event_tx: &crate::SessionEventEmitter) {
    let Some(session_id) = &agent.conversation.session_id else {
        return;
    };

    let event = SessionEvent::Lifecycle(LifecycleEvent::Saved {
        session_id: session_id.clone(),
    });
    event_tx.emit(event);
}

pub(super) async fn append_messages_with_outcome(
    agent: &Agent,
    messages: Vec<Message>,
    event_tx: &crate::SessionEventEmitter,
) -> MessageAppendResult {
    append_messages_recorded(agent, messages, false, Some(event_tx))
        .await
        .map(|outcome| outcome.messages)
}

pub(super) async fn append_messages_and_pending_file_contexts(
    agent: &Agent,
    messages: Vec<Message>,
) -> Result<Option<mimir_memory::SessionLeafTarget>> {
    append_messages_recorded(agent, messages, true, None)
        .await
        .map(|outcome| outcome.target)
        .map_err(|error| error.source)
}

async fn append_pending_file_contexts(agent: &Agent) -> Result<()> {
    persist_messages_with_file_contexts(agent, &[], true, None)
        .await
        .map(|_| ())
        .map_err(|error| error.source)
}

pub(super) type MessageAppendResult = std::result::Result<usize, MessageAppendFailure>;

#[derive(Debug)]
pub(super) struct MessageAppendFailure {
    pub appended_messages: usize,
    pub source: MimirError,
}

/// Rereading the active leaf later could publish another invocation's write.
struct PersistedMessages {
    messages: usize,
    target: Option<mimir_memory::SessionLeafTarget>,
}

async fn append_messages_recorded(
    agent: &Agent,
    messages: Vec<Message>,
    persist_file_contexts: bool,
    event_tx: Option<&crate::SessionEventEmitter>,
) -> std::result::Result<PersistedMessages, MessageAppendFailure> {
    match persist_messages_with_file_contexts(agent, &messages, persist_file_contexts, event_tx)
        .await
    {
        Ok(outcome) => {
            let appended_messages = outcome.messages.min(messages.len());
            crate::runner::tool_output::mark_artifacts_durable(
                agent,
                &messages[..appended_messages],
            )
            .await;
            crate::runner::tool_output::release_unpersisted_artifacts(
                agent,
                &messages[appended_messages..],
            )
            .await;
            record_message_prefix(agent, messages, appended_messages);
            Ok(outcome)
        }
        Err(error) => {
            let appended_messages = error.appended_messages.min(messages.len());
            crate::runner::tool_output::mark_artifacts_durable(
                agent,
                &messages[..appended_messages],
            )
            .await;
            crate::runner::tool_output::release_unpersisted_artifacts(
                agent,
                &messages[appended_messages..],
            )
            .await;
            record_message_prefix(agent, messages, error.appended_messages);
            Err(error)
        }
    }
}

fn record_message_prefix(agent: &Agent, messages: Vec<Message>, appended_messages: usize) {
    agent
        .conversation
        .messages
        .lock()
        .extend(messages.into_iter().take(appended_messages));
}

async fn persist_messages_with_file_contexts(
    agent: &Agent,
    messages: &[Message],
    persist_file_contexts: bool,
    event_tx: Option<&crate::SessionEventEmitter>,
) -> std::result::Result<PersistedMessages, MessageAppendFailure> {
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(PersistedMessages {
            messages: messages.len(),
            target: None,
        });
    };

    let records = if persist_file_contexts {
        agent
            .runtime
            .tools
            .tool_runtime
            .drain_file_context_records()
    } else {
        Vec::new()
    };
    if records.is_empty() && messages.is_empty() {
        return Ok(PersistedMessages {
            messages: 0,
            target: None,
        });
    }

    let message_count = messages.len();
    let mut entries = Vec::with_capacity(message_count.saturating_add(records.len()));
    entries.extend(messages.iter().cloned().map(SessionAppendItem::Message));
    entries.extend(
        records
            .iter()
            .cloned()
            .map(session_file_context_record)
            .map(SessionAppendItem::FileContext),
    );

    match memory
        .append_entries(session_id, SessionAppendParent::Active, &entries)
        .await
    {
        Ok(outcome) => {
            emit_committed_messages(event_tx, &outcome.entry_ids, message_count);
            Ok(PersistedMessages {
                messages: message_count,
                target: outcome
                    .entry_ids
                    .last()
                    .cloned()
                    .map(mimir_memory::SessionLeafTarget::entry),
            })
        }
        Err(error) => {
            let appended_messages = error.appended_entries.min(message_count);
            emit_committed_messages(event_tx, &error.entry_ids, appended_messages);
            let suffix_start = error
                .appended_entries
                .saturating_sub(message_count)
                .min(records.len());
            agent
                .runtime
                .tools
                .tool_runtime
                .requeue_file_context_records(records[suffix_start..].to_vec());
            Err(MessageAppendFailure {
                appended_messages,
                source: error.source,
            })
        }
    }
}

// Tool-result batches must pass no emitter: they wait for their Finished events.
fn emit_committed_messages(
    event_tx: Option<&crate::SessionEventEmitter>,
    entry_ids: &[String],
    message_count: usize,
) {
    if let Some(event_tx) = event_tx {
        for entry_id in entry_ids.iter().take(message_count) {
            event_tx.emit(SessionEvent::Run(crate::RunEvent::MessageCommitted {
                entry_id: entry_id.clone(),
            }));
        }
    }
}

pub(super) async fn restore_persisted_mode(agent: &Agent) -> Result<()> {
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(());
    };

    let target = memory.active_leaf_target(session_id).await?;
    let projection = memory.project_session(session_id, target).await?;
    restore_session_projection(agent, &projection).await?;
    Ok(())
}

pub(crate) async fn restore_session_projection(
    agent: &Agent,
    projection: &SessionProjectionSnapshot,
) -> Result<()> {
    *agent.conversation.cumulative_usage.lock() = projection.usage.clone();
    if let Some(mode) = projection.mode {
        agent.remember_mode(mode);
    } else {
        agent.set_mode(crate::SessionMode::Build);
        agent.clear_mode();
    }
    agent.restore_plan_lifecycle(projection);

    let records = projection
        .file_context_records
        .iter()
        .cloned()
        .map(runtime_file_context_record);
    agent
        .runtime
        .tools
        .tool_runtime
        .restore_workspace_runtime_state(projection.workspace_runtime_state.clone());
    agent
        .runtime
        .tools
        .tool_runtime
        .restore_file_contexts(records);
    for path in agent
        .runtime
        .tools
        .tool_runtime
        .refresh_file_context_staleness()
    {
        agent.runtime.tools.tool_runtime.record_workspace_mutation(
            "external_change",
            [path.to_string_lossy().replace('\\', "/")],
        );
    }
    append_pending_file_contexts(agent).await?;
    Ok(())
}

pub(super) fn session_file_context_record(record: FileContextRecord) -> SessionFileContextRecord {
    SessionFileContextRecord {
        path: record.path.to_string_lossy().replace('\\', "/"),
        content_fingerprint: record.content_fingerprint,
        source: session_file_context_source(record.source),
        observed_at: record.observed_at,
        requires_reread: record.requires_reread,
    }
}

pub(super) fn runtime_file_context_record(record: SessionFileContextRecord) -> FileContextRecord {
    FileContextRecord {
        path: PathBuf::from(record.path),
        content_fingerprint: record.content_fingerprint,
        source: runtime_file_context_source(record.source),
        observed_at: record.observed_at,
        requires_reread: record.requires_reread,
    }
}

fn session_file_context_source(source: FileContextSource) -> SessionFileContextSource {
    match source {
        FileContextSource::ReadTool => SessionFileContextSource::ReadTool,
        FileContextSource::MimirEdited => SessionFileContextSource::MimirEdited,
        FileContextSource::UserEdited => SessionFileContextSource::UserEdited,
        FileContextSource::FileMentioned => SessionFileContextSource::FileMentioned,
    }
}

fn runtime_file_context_source(source: SessionFileContextSource) -> FileContextSource {
    match source {
        SessionFileContextSource::ReadTool => FileContextSource::ReadTool,
        SessionFileContextSource::MimirEdited => FileContextSource::MimirEdited,
        SessionFileContextSource::UserEdited => FileContextSource::UserEdited,
        SessionFileContextSource::FileMentioned => FileContextSource::FileMentioned,
    }
}
