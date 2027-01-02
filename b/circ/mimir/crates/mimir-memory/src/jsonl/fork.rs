// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{
    CachedSession, JsonlSessionStore, MimirError, PathBuf, Result, SessionEntry, SessionForkOrigin,
    SessionHeader, SessionLeafTarget,
};

struct ForkPlan {
    target_path: PathBuf,
    header: SessionHeader,
    entries: Vec<SessionEntry>,
    active_leaf: SessionLeafTarget,
}

impl JsonlSessionStore {
    /// The new session contains only the selected active path.
    pub async fn fork(
        &self,
        source_session_id: &str,
        source_entry_id: &str,
        target_session_id: &str,
        target: SessionLeafTarget,
    ) -> Result<()> {
        crate::validate_session_id(source_session_id)?;
        crate::validate_session_id(target_session_id)?;
        let (first_id, second_id) = ordered_session_ids(source_session_id, target_session_id);
        let first_lock = self.session_lock(first_id);
        let second_lock = (first_id != second_id).then(|| self.session_lock(second_id));
        let _first_guard = first_lock.lock().await;
        let _second_guard = match &second_lock {
            Some(lock) => Some(lock.lock().await),
            None => None,
        };

        let _first_write_guard = self.lock_session_write(first_id).await?;
        let _second_write_guard = if first_id == second_id {
            None
        } else {
            Some(self.lock_session_write(second_id).await?)
        };
        self.refresh_fork_sessions(source_session_id, target_session_id)
            .await?;
        self.fork_locked(
            source_session_id,
            source_entry_id,
            target_session_id,
            target,
        )
        .await
    }

    async fn refresh_fork_sessions(
        &self,
        source_session_id: &str,
        target_session_id: &str,
    ) -> Result<()> {
        self.refresh_cached_from_durable(source_session_id).await?;
        if source_session_id != target_session_id {
            self.refresh_cached_from_durable(target_session_id).await?;
        }
        Ok(())
    }

    async fn fork_locked(
        &self,
        source_session_id: &str,
        source_entry_id: &str,
        target_session_id: &str,
        target: SessionLeafTarget,
    ) -> Result<()> {
        self.validate_fork_sessions(source_session_id, target_session_id)
            .await?;
        let plan = self
            .prepare_fork(
                source_session_id,
                source_entry_id,
                target_session_id,
                target,
            )
            .await?;
        let (path_existed, original_len) = self.append_rollback_point(target_session_id).await?;
        let result = async {
            self.persist_fork(target_session_id, &plan).await?;
            self.cache_fork(target_session_id, plan).await
        }
        .await;
        if let Err(source) = result {
            self.rollback_append(target_session_id, path_existed, original_len)
                .await
                .map_err(|rollback| {
                    MimirError::Config(format!(
                        "Session fork failed: {source}; rollback failed: {rollback}"
                    ))
                })?;
            return Err(source);
        }
        self.publish_summary_index(target_session_id, None);
        Ok(())
    }

    async fn validate_fork_sessions(
        &self,
        source_session_id: &str,
        target_session_id: &str,
    ) -> Result<()> {
        if self.session_metadata(source_session_id).await?.is_none() {
            return Err(MimirError::Config(format!(
                "Source session '{source_session_id}' does not exist"
            )));
        }
        if self.session_metadata(target_session_id).await?.is_some() {
            return Err(MimirError::Config(format!(
                "Target session '{target_session_id}' already exists"
            )));
        }
        Ok(())
    }

    async fn prepare_fork(
        &self,
        source_session_id: &str,
        source_entry_id: &str,
        target_session_id: &str,
        target: SessionLeafTarget,
    ) -> Result<ForkPlan> {
        self.ensure_cached(source_session_id).await?;
        let (active_leaf, entries) =
            self.selected_fork_entries(source_session_id, source_entry_id, &target)?;
        let header = self.new_header(
            target_session_id,
            Some(SessionForkOrigin {
                session_id: source_session_id.to_string(),
                entry_id: source_entry_id.to_string(),
            }),
        );
        Ok(ForkPlan {
            target_path: self.checked_session_path(target_session_id)?,
            header,
            entries,
            active_leaf,
        })
    }

    fn selected_fork_entries(
        &self,
        source_session_id: &str,
        source_entry_id: &str,
        target: &SessionLeafTarget,
    ) -> Result<(SessionLeafTarget, Vec<SessionEntry>)> {
        let cached = self.cached.lock();
        let session = cached.get(source_session_id).ok_or_else(|| {
            MimirError::Config(format!("Session '{source_session_id}' is not loaded"))
        })?;
        if session.entry(source_entry_id).is_none() {
            return Err(MimirError::Config(format!(
                "Fork source entry '{source_entry_id}' does not exist"
            )));
        }
        let path = session.active_path_entries(target)?;
        let active_leaf = SessionLeafTarget::from_path(path.last().map(|entry| entry.id()));
        Ok((active_leaf, path.into_iter().cloned().collect()))
    }

    async fn persist_fork(&self, target_session_id: &str, plan: &ForkPlan) -> Result<()> {
        let root = self
            .root(true)?
            .ok_or_else(|| MimirError::Config("Session root could not be created".to_string()))?;
        let mut file = self.open_append_file(target_session_id).await?;
        Self::write_json_line(&mut file, &plan.header).await?;
        for entry in &plan.entries {
            Self::write_json_line(&mut file, entry).await?;
        }
        self.finalize_mutation(&root, file).await
    }

    async fn cache_fork(&self, target_session_id: &str, plan: ForkPlan) -> Result<()> {
        let generation = u64::try_from(plan.entries.len()).unwrap_or(u64::MAX);
        let durable_stamp = self.durable_file_stamp(target_session_id).await?;
        self.cached.lock().insert(
            target_session_id.to_string(),
            CachedSession::new(
                Some(plan.header),
                plan.entries,
                Some(plan.target_path),
                plan.active_leaf,
                generation,
                durable_stamp,
            )?,
        );
        Ok(())
    }
}

fn ordered_session_ids<'a>(
    source_session_id: &'a str,
    target_session_id: &'a str,
) -> (&'a str, &'a str) {
    if source_session_id <= target_session_id {
        (source_session_id, target_session_id)
    } else {
        (target_session_id, source_session_id)
    }
}
