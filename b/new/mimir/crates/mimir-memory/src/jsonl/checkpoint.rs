// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{
    JsonlSessionStore, Message, MimirError, SessionCheckpointError, SessionCheckpointOutcome,
    SessionCheckpointResult, SessionEntry, SessionFileContextRecord, SessionHeader,
    checkpoint_error, common_prefix_len, timestamp, validate_file_context_record,
};

struct CheckpointPlan {
    header_present: bool,
    parent_id: Option<String>,
    common_len: usize,
}

impl CheckpointPlan {
    fn is_noop(&self, message_count: usize, file_contexts: &[SessionFileContextRecord]) -> bool {
        self.header_present && self.common_len == message_count && file_contexts.is_empty()
    }
}

struct CheckpointWrites {
    parent_id: Option<String>,
    entries: Vec<SessionEntry>,
    appended_messages: usize,
    appended_file_contexts: usize,
}

impl CheckpointWrites {
    fn new(parent_id: Option<String>, capacity: usize) -> Self {
        Self {
            parent_id,
            entries: Vec::with_capacity(capacity),
            appended_messages: 0,
            appended_file_contexts: 0,
        }
    }

    fn push_message(&mut self, id: String, entry: SessionEntry) {
        self.parent_id = Some(id);
        self.entries.push(entry);
        self.appended_messages = self.appended_messages.saturating_add(1);
    }

    fn push_file_context(&mut self, id: String, entry: SessionEntry) {
        self.parent_id = Some(id);
        self.entries.push(entry);
        self.appended_file_contexts = self.appended_file_contexts.saturating_add(1);
    }

    fn outcome(&self) -> SessionCheckpointOutcome {
        SessionCheckpointOutcome {
            appended_messages: self.appended_messages,
            appended_file_contexts: self.appended_file_contexts,
        }
    }

    fn error(&self, source: MimirError) -> SessionCheckpointError {
        checkpoint_error(self.appended_messages, self.appended_file_contexts, source)
    }

    fn finish(self, header: Option<SessionHeader>) -> PersistedCheckpoint {
        let outcome = self.outcome();
        PersistedCheckpoint {
            header,
            entries: self.entries,
            outcome,
        }
    }
}

struct PersistedCheckpoint {
    header: Option<SessionHeader>,
    entries: Vec<SessionEntry>,
    outcome: SessionCheckpointOutcome,
}

fn empty_checkpoint_error(source: MimirError) -> SessionCheckpointError {
    checkpoint_error(0, 0, source)
}

fn missing_checkpoint_session(session_id: &str) -> SessionCheckpointError {
    empty_checkpoint_error(MimirError::Config(format!(
        "Session '{session_id}' is not loaded"
    )))
}

fn session_root_checkpoint_error() -> SessionCheckpointError {
    empty_checkpoint_error(MimirError::Config(
        "Session root could not be created".to_string(),
    ))
}

fn checkpoint_rewrite_error() -> SessionCheckpointError {
    empty_checkpoint_error(MimirError::Config(
        "Session checkpoint cannot rewrite the active projected transcript".to_string(),
    ))
}

impl JsonlSessionStore {
    pub async fn checkpoint(
        &self,
        session_id: &str,
        messages: &[Message],
        file_contexts: &[SessionFileContextRecord],
    ) -> SessionCheckpointResult {
        crate::validate_session_id(session_id).map_err(|source| checkpoint_error(0, 0, source))?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;

        let _write_guard = self
            .lock_session_write(session_id)
            .await
            .map_err(|source| checkpoint_error(0, 0, source))?;
        self.refresh_cached_from_durable(session_id)
            .await
            .map_err(|source| checkpoint_error(0, 0, source))?;
        let (path_existed, original_len) = self
            .append_rollback_point(session_id)
            .await
            .map_err(|source| checkpoint_error(0, 0, source))?;
        match self
            .checkpoint_locked(session_id, messages, file_contexts)
            .await
        {
            Ok(outcome) => Ok(outcome),
            Err(error) => {
                if let Err(rollback) = self
                    .rollback_append(session_id, path_existed, original_len)
                    .await
                {
                    return Err(checkpoint_error(
                        error.appended_messages,
                        error.appended_file_contexts,
                        MimirError::Config(format!(
                            "Session checkpoint failed: {}; rollback failed: {rollback}",
                            error.source
                        )),
                    ));
                }
                Err(checkpoint_error(0, 0, error.source))
            }
        }
    }

    async fn checkpoint_locked(
        &self,
        session_id: &str,
        messages: &[Message],
        file_contexts: &[SessionFileContextRecord],
    ) -> SessionCheckpointResult {
        let plan = self.prepare_checkpoint(session_id, messages).await?;
        if plan.is_noop(messages.len(), file_contexts) {
            return Ok(SessionCheckpointOutcome::default());
        }

        let persisted = self
            .persist_checkpoint(session_id, &plan, messages, file_contexts)
            .await?;
        self.apply_checkpoint_to_cache(session_id, persisted.header, persisted.entries);
        self.publish_summary_index(session_id, None);
        Ok(persisted.outcome)
    }

    async fn prepare_checkpoint(
        &self,
        session_id: &str,
        messages: &[Message],
    ) -> std::result::Result<CheckpointPlan, SessionCheckpointError> {
        self.ensure_cached(session_id)
            .await
            .map_err(empty_checkpoint_error)?;
        let cached = self.cached.lock();
        let session = cached
            .get(session_id)
            .ok_or_else(|| missing_checkpoint_session(session_id))?;
        let active_target = session
            .normalize_target(&session.active_leaf)
            .map_err(empty_checkpoint_error)?;
        let existing_messages = session
            .active_projection(&active_target)
            .map_err(empty_checkpoint_error)?;
        let common_len = common_prefix_len(&existing_messages, messages);
        if common_len < existing_messages.len() {
            return Err(checkpoint_rewrite_error());
        }
        Ok(CheckpointPlan {
            header_present: session.header.is_some(),
            parent_id: session.resolved_entry_id(&active_target),
            common_len,
        })
    }

    async fn persist_checkpoint(
        &self,
        session_id: &str,
        plan: &CheckpointPlan,
        messages: &[Message],
        file_contexts: &[SessionFileContextRecord],
    ) -> std::result::Result<PersistedCheckpoint, SessionCheckpointError> {
        let root = self
            .root(true)
            .map_err(empty_checkpoint_error)?
            .ok_or_else(session_root_checkpoint_error)?;
        let mut file = self
            .open_append_file(session_id)
            .await
            .map_err(empty_checkpoint_error)?;
        let header = self
            .write_checkpoint_header(session_id, plan.header_present, &mut file)
            .await?;
        let mut writes = CheckpointWrites::new(
            plan.parent_id.clone(),
            messages.len() - plan.common_len + file_contexts.len(),
        );
        Self::write_checkpoint_messages(&mut file, &messages[plan.common_len..], &mut writes)
            .await?;
        Self::write_checkpoint_contexts(&mut file, file_contexts, &mut writes).await?;
        self.finalize_mutation(&root, file)
            .await
            .map_err(|source| writes.error(source))?;
        Ok(writes.finish(header))
    }

    async fn write_checkpoint_header(
        &self,
        session_id: &str,
        header_present: bool,
        file: &mut tokio::fs::File,
    ) -> std::result::Result<Option<SessionHeader>, SessionCheckpointError> {
        if header_present {
            return Ok(None);
        }
        let header = self.new_header(session_id, None);
        Self::write_json_line(file, &header)
            .await
            .map_err(empty_checkpoint_error)?;
        Ok(Some(header))
    }

    async fn write_checkpoint_messages(
        file: &mut tokio::fs::File,
        messages: &[Message],
        writes: &mut CheckpointWrites,
    ) -> SessionCheckpointResult {
        for message in messages {
            let id = uuid::Uuid::new_v4().to_string();
            let entry = SessionEntry::new_message(
                id.clone(),
                writes.parent_id.clone(),
                timestamp(),
                message.clone(),
            );
            Self::write_json_line(file, &entry)
                .await
                .map_err(|source| writes.error(source))?;
            writes.push_message(id, entry);
        }
        Ok(writes.outcome())
    }

    async fn write_checkpoint_contexts(
        file: &mut tokio::fs::File,
        contexts: &[SessionFileContextRecord],
        writes: &mut CheckpointWrites,
    ) -> SessionCheckpointResult {
        for context in contexts {
            validate_file_context_record(context).map_err(|source| writes.error(source))?;
            let id = uuid::Uuid::new_v4().to_string();
            let entry = SessionEntry::new_file_context(
                id.clone(),
                writes.parent_id.clone(),
                timestamp(),
                context.clone(),
            );
            Self::write_json_line(file, &entry)
                .await
                .map_err(|source| writes.error(source))?;
            writes.push_file_context(id, entry);
        }
        Ok(writes.outcome())
    }

    fn apply_checkpoint_to_cache(
        &self,
        session_id: &str,
        header: Option<SessionHeader>,
        entries: Vec<SessionEntry>,
    ) {
        if let Some(header) = header {
            self.cache_header(session_id, header);
        }
        for entry in entries {
            self.cache_entry(session_id, entry);
        }
    }
}
