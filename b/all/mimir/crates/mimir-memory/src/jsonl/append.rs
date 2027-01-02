// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{
    JsonlSessionStore, MimirError, Result, SessionAppendItem, SessionAppendOutcome,
    SessionAppendParent, SessionAppendResult, SessionEntry, SessionHeader, SessionPathIndex,
    SessionRevision, SessionRevisionAppendOutcome, SessionSummary, SessionSummaryAppendContext,
    active_summary_target, append_error, build_append_entries, timestamp,
    validate_summary_header_session_id,
};

struct PreparedAppend {
    header_present: bool,
    entries: Vec<SessionEntry>,
    cache_writes: bool,
    summary: Option<SessionSummary>,
}

struct PersistedAppend {
    header: Option<SessionHeader>,
    entry_ids: Vec<String>,
}

fn empty_append_error(source: MimirError) -> crate::SessionAppendError {
    append_error(0, Vec::new(), source)
}

fn missing_cached_session(session_id: &str) -> crate::SessionAppendError {
    empty_append_error(MimirError::Config(format!(
        "Session '{session_id}' is not loaded"
    )))
}

fn session_root_append_error() -> crate::SessionAppendError {
    empty_append_error(MimirError::Config(
        "Session root could not be created".to_string(),
    ))
}

fn new_entry_id() -> String {
    uuid::Uuid::new_v4().to_string()
}

impl JsonlSessionStore {
    /// Persists pending goal changes, then acknowledges them.
    pub async fn append_goal_changes(
        &self,
        session_id: &str,
        context: &mimir_types::GoalContext,
    ) -> std::result::Result<(), crate::SessionAppendError> {
        crate::validate_session_id(session_id)
            .map_err(|source| append_error(0, Vec::new(), source))?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;
        let changes = context.controller.pending_changes();
        let Some(last_revision) = changes.last().map(|change| change.goal.revision) else {
            return Ok(());
        };
        let items = changes
            .into_iter()
            .map(SessionAppendItem::GoalChange)
            .collect::<Vec<_>>();
        self.append_entries_for_locked_session(session_id, SessionAppendParent::Active, &items)
            .await?;
        context.controller.acknowledge_through(last_revision);
        Ok(())
    }

    pub async fn append_entries(
        &self,
        session_id: &str,
        parent: SessionAppendParent,
        items: &[SessionAppendItem],
    ) -> SessionAppendResult {
        crate::validate_session_id(session_id)
            .map_err(|source| append_error(0, Vec::new(), source))?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;
        self.append_entries_for_locked_session(session_id, parent, items)
            .await
    }

    async fn append_entries_for_locked_session(
        &self,
        session_id: &str,
        parent: SessionAppendParent,
        items: &[SessionAppendItem],
    ) -> SessionAppendResult {
        let _write_guard = self
            .lock_session_write(session_id)
            .await
            .map_err(|source| append_error(0, Vec::new(), source))?;
        self.refresh_cached_from_durable(session_id)
            .await
            .map_err(|source| append_error(0, Vec::new(), source))?;
        let (path_existed, original_len) = self
            .append_rollback_point(session_id)
            .await
            .map_err(|source| append_error(0, Vec::new(), source))?;
        match self.append_entries_locked(session_id, parent, items).await {
            Ok(outcome) => Ok(outcome),
            Err(error) => {
                if let Err(rollback) = self
                    .rollback_append(session_id, path_existed, original_len)
                    .await
                {
                    return Err(append_error(
                        error.appended_entries,
                        error.entry_ids,
                        MimirError::Config(format!(
                            "Session append failed: {}; rollback failed: {rollback}",
                            error.source
                        )),
                    ));
                }
                Err(append_error(0, Vec::new(), error.source))
            }
        }
    }
    pub async fn append_entries_if_revision(
        &self,
        session_id: &str,
        expected: &SessionRevision,
        items: &[SessionAppendItem],
    ) -> std::result::Result<SessionRevisionAppendOutcome, crate::SessionAppendError> {
        self.append_entries_if(session_id, items, |_, current| current == expected)
            .await
    }

    /// Only newly queued prompts may follow the source revision; a plan handoff requires the exact source.
    pub async fn append_compaction(
        &self,
        session_id: &str,
        compaction: crate::SessionCompaction,
    ) -> std::result::Result<SessionRevisionAppendOutcome, crate::SessionAppendError> {
        let source = compaction.source_revision.clone();
        let admits_queued_input =
            compaction.trigger != crate::SessionCompactionTrigger::PlanHandoff;
        self.append_entries_if(
            session_id,
            &[SessionAppendItem::Compaction(compaction)],
            |store, current| {
                current == &source
                    || (admits_queued_input
                        && store.only_queued_input_since(session_id, &source, current))
            },
        )
        .await
    }

    /// Pending input never enters the model projection, so a checkpoint after it neither hides nor reorders it.
    pub fn only_queued_input_since(
        &self,
        session_id: &str,
        source: &SessionRevision,
        current: &SessionRevision,
    ) -> bool {
        let cached = self.cached.lock();
        let Some(session) = cached.get(session_id) else {
            return false;
        };
        // Generations count every persisted entry, so this suffix is exactly what was appended since the source.
        let Some(appended) = usize::try_from(source.generation)
            .ok()
            .and_then(|start| session.entries.get(start..))
            .filter(|appended| !appended.is_empty())
        else {
            return false;
        };
        let Ok(source_path) = session.active_path_entries(&source.active_leaf.to_target()) else {
            return false;
        };
        // A reused command id would rewrite an existing request's status rather than add pending input.
        let mut command_ids = source_path
            .iter()
            .filter_map(|entry| entry.prompt_command())
            .map(|command| command.command_id.as_str())
            .collect::<std::collections::HashSet<_>>();
        let mut parent = source.active_leaf.entry_id();
        for entry in appended {
            let Some(command) = entry.prompt_command() else {
                return false;
            };
            if entry.parent_id() != parent
                || command.status != crate::PromptCommandStatus::Queued
                || !command_ids.insert(command.command_id.as_str())
            {
                return false;
            }
            parent = Some(entry.id());
        }
        current.active_leaf.entry_id() == parent
    }

    async fn append_entries_if(
        &self,
        session_id: &str,
        items: &[SessionAppendItem],
        admits: impl FnOnce(&Self, &SessionRevision) -> bool,
    ) -> std::result::Result<SessionRevisionAppendOutcome, crate::SessionAppendError> {
        crate::validate_session_id(session_id)
            .map_err(|source| append_error(0, Vec::new(), source))?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;

        let _write_guard = self
            .lock_session_write(session_id)
            .await
            .map_err(|source| append_error(0, Vec::new(), source))?;
        self.refresh_cached_from_durable(session_id)
            .await
            .map_err(|source| append_error(0, Vec::new(), source))?;
        let current = self
            .session_revision_locked(session_id)
            .await
            .map_err(|source| append_error(0, Vec::new(), source))?;
        if !admits(self, &current) {
            return Ok(SessionRevisionAppendOutcome::Stale { current });
        }

        let (path_existed, original_len) = self
            .append_rollback_point(session_id)
            .await
            .map_err(|source| append_error(0, Vec::new(), source))?;
        match self
            .append_entries_locked(session_id, SessionAppendParent::Active, items)
            .await
        {
            Ok(outcome) => Ok(SessionRevisionAppendOutcome::Appended(outcome)),
            Err(error) => {
                if let Err(source) = self
                    .rollback_append(session_id, path_existed, original_len)
                    .await
                {
                    return Err(append_error(
                        error.appended_entries,
                        error.entry_ids,
                        MimirError::Config(format!(
                            "Conditional session append rollback failed: {source}"
                        )),
                    ));
                }
                Err(append_error(0, Vec::new(), error.source))
            }
        }
    }

    pub async fn session_revision(&self, session_id: &str) -> Result<SessionRevision> {
        crate::validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;

        let _read_guard = self.lock_session_read(session_id).await?;
        self.session_revision_locked(session_id).await
    }

    async fn append_entries_locked(
        &self,
        session_id: &str,
        parent: SessionAppendParent,
        items: &[SessionAppendItem],
    ) -> SessionAppendResult {
        let mut prepared = self.prepare_append(session_id, parent, items).await?;
        if prepared.entries.is_empty() {
            return Ok(SessionAppendOutcome::default());
        }

        let persisted = self.persist_append(session_id, &prepared).await?;
        let durable_stamp = self
            .durable_file_stamp(session_id)
            .await
            .map_err(empty_append_error)?;
        let summary = prepared.summary.take().map(|mut summary| {
            summary.extend(&prepared.entries);
            summary
        });
        self.apply_append_to_cache(session_id, prepared, persisted.header);
        if let Some(session) = self.cached.lock().get_mut(session_id) {
            session.durable_stamp = durable_stamp;
        }
        self.publish_summary_index(session_id, summary.as_ref());
        Ok(SessionAppendOutcome {
            entry_ids: persisted.entry_ids,
        })
    }

    async fn prepare_append(
        &self,
        session_id: &str,
        parent: SessionAppendParent,
        items: &[SessionAppendItem],
    ) -> std::result::Result<PreparedAppend, crate::SessionAppendError> {
        if self.cached.lock().contains_key(session_id) {
            return self.prepare_cached_append(session_id, parent, items);
        }
        if self
            .session_metadata(session_id)
            .await
            .map_err(empty_append_error)?
            .is_some()
        {
            return self.prepare_cold_append(session_id, parent, items).await;
        }

        self.ensure_cached(session_id)
            .await
            .map_err(empty_append_error)?;
        self.prepare_cached_append(session_id, parent, items)
    }

    fn prepare_cached_append(
        &self,
        session_id: &str,
        parent: SessionAppendParent,
        items: &[SessionAppendItem],
    ) -> std::result::Result<PreparedAppend, crate::SessionAppendError> {
        let cached = self.cached.lock();
        let session = cached
            .get(session_id)
            .ok_or_else(|| missing_cached_session(session_id))?;
        let entries = build_append_entries(
            session,
            session.active_leaf.clone(),
            parent,
            items,
            new_entry_id,
            timestamp,
        )
        .map_err(empty_append_error)?;
        Ok(PreparedAppend {
            header_present: session.header.is_some(),
            entries,
            cache_writes: true,
            summary: None,
        })
    }

    async fn prepare_cold_append(
        &self,
        session_id: &str,
        parent: SessionAppendParent,
        items: &[SessionAppendItem],
    ) -> std::result::Result<PreparedAppend, crate::SessionAppendError> {
        let summary = self
            .read_session_summary(session_id)
            .await
            .map_err(empty_append_error)?;
        validate_summary_header_session_id(&summary.header, session_id)
            .map_err(empty_append_error)?;
        let active_leaf = active_summary_target(&summary.entries, summary.active_leaf.as_ref())
            .map_err(empty_append_error)?;
        let path_index = SessionPathIndex::new(&summary.entries).map_err(empty_append_error)?;
        let context = SessionSummaryAppendContext {
            entries: &summary.entries,
            path_index: &path_index,
        };
        let entries = build_append_entries(
            &context,
            active_leaf,
            parent,
            items,
            new_entry_id,
            timestamp,
        )
        .map_err(empty_append_error)?;
        Ok(PreparedAppend {
            header_present: true,
            entries,
            cache_writes: false,
            summary: Some(summary),
        })
    }

    async fn persist_append(
        &self,
        session_id: &str,
        prepared: &PreparedAppend,
    ) -> std::result::Result<PersistedAppend, crate::SessionAppendError> {
        let root = self
            .root(true)
            .map_err(empty_append_error)?
            .ok_or_else(session_root_append_error)?;
        let mut file = self
            .open_append_file(session_id)
            .await
            .map_err(empty_append_error)?;
        let header = self
            .write_append_header(session_id, prepared.header_present, &mut file)
            .await?;
        let entry_ids = Self::write_append_entries(&mut file, &prepared.entries).await?;
        self.finalize_mutation(&root, file)
            .await
            .map_err(|source| append_error(entry_ids.len(), entry_ids.clone(), source))?;
        Ok(PersistedAppend { header, entry_ids })
    }

    async fn write_append_header(
        &self,
        session_id: &str,
        header_present: bool,
        file: &mut tokio::fs::File,
    ) -> std::result::Result<Option<SessionHeader>, crate::SessionAppendError> {
        if header_present {
            return Ok(None);
        }
        let header = self.new_header(session_id, None);
        Self::write_json_line(file, &header)
            .await
            .map_err(empty_append_error)?;
        Ok(Some(header))
    }

    async fn write_append_entries(
        file: &mut tokio::fs::File,
        entries: &[SessionEntry],
    ) -> std::result::Result<Vec<String>, crate::SessionAppendError> {
        let mut entry_ids = Vec::with_capacity(entries.len());
        for entry in entries {
            if let Err(source) = Self::write_json_line(file, entry).await {
                return Err(append_error(entry_ids.len(), entry_ids, source));
            }
            entry_ids.push(entry.id().to_string());
        }
        Ok(entry_ids)
    }

    fn apply_append_to_cache(
        &self,
        session_id: &str,
        prepared: PreparedAppend,
        header: Option<SessionHeader>,
    ) {
        if let Some(header) = header {
            self.cache_header(session_id, header);
        }
        if prepared.cache_writes {
            for entry in prepared.entries {
                self.cache_entry(session_id, entry);
            }
        }
    }
}
