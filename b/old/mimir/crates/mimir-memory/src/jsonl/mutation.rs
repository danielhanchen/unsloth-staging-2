// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#[cfg(test)]
use super::{
    INJECTED_FINALIZE_ERROR, INJECTED_ROLLBACK_SYNC_ERROR, INJECTED_WRITE_ERROR, TestMutationFault,
};
use super::{JsonlSessionStore, active_summary_target, validate_summary_header_session_id};
use crate::{SessionRevision, SessionRevisionLeaf, contained_fs::ContainedDir};
use mimir_types::{MimirError, Result, metrics};

use serde::Serialize;
use tokio::io::AsyncWriteExt;

#[expect(
    clippy::needless_pass_by_value,
    reason = "the error adapter consumes the failed operation outcome and is used at owned error conversion boundaries"
)]
fn rollback_task_error(error: tokio::task::JoinError) -> MimirError {
    MimirError::Config(format!("Session rollback task failed: {error}"))
}

impl JsonlSessionStore {
    pub(super) async fn session_revision_locked(
        &self,
        session_id: &str,
    ) -> Result<SessionRevision> {
        if let Some(session) = self.cached.lock().get(session_id) {
            return Ok(SessionRevision::new(
                session.generation,
                SessionRevisionLeaf::from_normalized_target(session.active_leaf.clone()),
            ));
        }

        if self.session_metadata(session_id).await?.is_none() {
            return Ok(SessionRevision::new(0, SessionRevisionLeaf::Root));
        }
        let summary = self.read_session_summary(session_id).await?;
        validate_summary_header_session_id(&summary.header, session_id)?;
        let active_leaf = active_summary_target(&summary.entries, summary.active_leaf.as_ref())?;
        Ok(SessionRevision::new(
            summary.generation,
            SessionRevisionLeaf::from_normalized_target(active_leaf),
        ))
    }

    pub(super) async fn append_rollback_point(&self, session_id: &str) -> Result<(bool, u64)> {
        let Some(metadata) = self.session_metadata(session_id).await? else {
            return Ok((false, 0));
        };
        if metadata.len() == 0 {
            return Ok((true, 0));
        }
        let root = self
            .root(true)?
            .ok_or_else(|| MimirError::Config("Session root could not be created".to_string()))?;
        let name = Self::session_file_name(session_id)?;
        let len = metadata.len();
        let repaired = tokio::task::spawn_blocking(move || finish_torn_tail(&root, &name, len))
            .await
            .map_err(|error| {
                MimirError::Config(format!("Session append task failed: {error}"))
            })??;
        Ok((true, repaired))
    }

    pub(super) async fn rollback_append(
        &self,
        session_id: &str,
        path_existed: bool,
        original_len: u64,
    ) -> Result<()> {
        let root = self
            .root(true)?
            .ok_or_else(|| MimirError::Config("Session root could not be created".to_string()))?;
        let name = Self::session_file_name(session_id)?;
        if path_existed {
            self.truncate_rollback_file(&root, name, original_len)
                .await?;
        } else {
            Self::remove_rollback_file(&root, name).await?;
        }
        root.ensure_still_named()?;
        Ok(())
    }

    async fn truncate_rollback_file(
        &self,
        root: &ContainedDir,
        name: String,
        original_len: u64,
    ) -> Result<()> {
        let open_root = root.clone();
        let file = tokio::task::spawn_blocking(move || open_root.open_write(name))
            .await
            .map_err(rollback_task_error)??;
        let file = tokio::fs::File::from_std(file);
        file.set_len(original_len).await?;
        #[cfg(test)]
        self.fail_injected_mutation(TestMutationFault::RollbackSync)?;
        file.sync_data().await?;
        let file = file.into_std().await;
        root.validate_mutable_file(&file)?;
        Ok(())
    }

    async fn remove_rollback_file(root: &ContainedDir, name: String) -> Result<()> {
        let removal_root = root.clone();
        let removal = tokio::task::spawn_blocking(move || removal_root.remove_file(name))
            .await
            .map_err(rollback_task_error)?;
        match removal {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error.into()),
        }
    }

    pub(super) async fn open_append_file(&self, session_id: &str) -> Result<tokio::fs::File> {
        let root = self
            .root(true)?
            .ok_or_else(|| MimirError::Config("Session root could not be created".to_string()))?;
        let name = Self::session_file_name(session_id)?;
        let file = tokio::task::spawn_blocking(move || root.open_append(name))
            .await
            .map_err(|error| {
                MimirError::Config(format!("Session append task failed: {error}"))
            })??;
        #[cfg(test)]
        self.fail_injected_mutation(TestMutationFault::Write)?;

        Ok(tokio::fs::File::from_std(file))
    }

    pub(super) async fn write_json_line<T>(file: &mut tokio::fs::File, entry: &T) -> Result<()>
    where
        T: Serialize + Sync,
    {
        let mut line = serde_json::to_string(entry)?;
        line.push('\n');
        file.write_all(line.as_bytes()).await?;
        metrics::JSONL_APPENDED_BYTES.add(line.len());
        Ok(())
    }

    pub(super) async fn finalize_mutation(
        &self,
        root: &ContainedDir,
        mut file: tokio::fs::File,
    ) -> Result<()> {
        file.flush().await?;
        let fsync_started = std::time::Instant::now();
        file.sync_data().await?;
        metrics::JSONL_FSYNCS.increment();
        metrics::JSONL_FSYNC_MICROS.add_duration(fsync_started.elapsed());
        let file = file.into_std().await;
        root.validate_mutable_file(&file)?;
        #[cfg(test)]
        self.fail_injected_mutation(TestMutationFault::Finalize)?;
        Ok(())
    }

    #[cfg(test)]
    fn fail_injected_mutation(&self, expected: TestMutationFault) -> Result<()> {
        let mut faults = self.mutation_faults.lock();
        if faults.first() != Some(&expected) {
            return Ok(());
        }
        faults.remove(0);
        let message = match expected {
            TestMutationFault::Write => INJECTED_WRITE_ERROR,
            TestMutationFault::Finalize => INJECTED_FINALIZE_ERROR,
            TestMutationFault::RollbackSync => INJECTED_ROLLBACK_SYNC_ERROR,
        };
        Err(MimirError::Config(message.to_string()))
    }

    #[cfg(test)]
    pub(super) fn inject_mutation_fault(&self, fault: TestMutationFault) {
        self.mutation_faults.lock().push(fault);
    }

    pub(super) async fn append_json_values(
        &self,
        session_id: &str,
        values: &[serde_json::Value],
    ) -> Result<()> {
        let (path_existed, original_len) = self.append_rollback_point(session_id).await?;
        let result = async {
            let root = self.root(true)?.ok_or_else(|| {
                MimirError::Config("Session root could not be created".to_string())
            })?;
            let mut file = self.open_append_file(session_id).await?;
            for value in values {
                Self::write_json_line(&mut file, value).await?;
            }
            self.finalize_mutation(&root, file).await
        }
        .await;
        if let Err(source) = result {
            if let Err(rollback) = self
                .rollback_append(session_id, path_existed, original_len)
                .await
            {
                return Err(MimirError::Config(format!(
                    "Session append failed: {source}; rollback failed: {rollback}"
                )));
            }
            return Err(source);
        }
        Ok(())
    }
}

/// Ends a whole last entry with its newline or cuts a torn one, so the next append cannot fuse onto it.
fn finish_torn_tail(root: &ContainedDir, name: &str, len: u64) -> std::io::Result<u64> {
    use std::io::{Read as _, Seek as _, SeekFrom, Write as _};

    const CHUNK: u64 = 64 * 1024;
    let mut file = root.open_read(name)?;
    let mut tail = Vec::new();
    let mut start = len;
    let line_start = loop {
        let next = start.saturating_sub(CHUNK);
        let mut chunk = vec![0; usize::try_from(start - next).unwrap_or(0)];
        file.seek(SeekFrom::Start(next))?;
        file.read_exact(&mut chunk)?;
        if start == len && chunk.last() == Some(&b'\n') {
            return Ok(len);
        }
        chunk.extend_from_slice(&tail);
        tail = chunk;
        start = next;
        if let Some(index) = tail.iter().rposition(|byte| *byte == b'\n') {
            break start + u64::try_from(index).unwrap_or(0) + 1;
        }
        if start == 0 {
            break 0;
        }
    };
    let torn = &tail[usize::try_from(line_start - start).unwrap_or(0)..];
    if serde_json::from_slice::<serde_json::Value>(torn).is_ok() {
        let mut file = root.open_append(name)?;
        file.write_all(b"\n")?;
        file.sync_data()?;
        return Ok(len + 1);
    }
    if line_start == 0 {
        // A torn header leaves nothing to keep; the session reports it as invalid.
        return Ok(len);
    }
    tracing::warn!(
        file = name,
        bytes = len - line_start,
        "cutting a torn last line off a session transcript"
    );
    let file = root.open_write(name)?;
    file.set_len(line_start)?;
    file.sync_data()?;
    Ok(line_start)
}
