// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod append;
mod checkpoint;
mod discovery;
mod fork;
mod mutation;
mod submissions;
mod summary_index;

#[cfg(test)]
mod tests;

use crate::session_tree::{
    CanonicalEntryValidator, ProjectedMessage, PromptCommandStatus, SessionBranchSummary,
    SessionDisplayCut, SessionEntry, SessionEntryPayload, SessionFileContextRecord,
    SessionForkOrigin, SessionHeader, SessionLeafTarget, SessionMoveOutcome, SessionPathEntry,
    SessionPathIndex, SessionProjectionSnapshot, SessionRevision, SessionSelection, SessionTotals,
    SessionTranscript, SessionTreeSnapshot, TREE_SESSION_VERSION,
    branch_messages_after_common_ancestor, latest_descendant,
    parse_entry_line as parse_session_entry_line, parse_tree, resolved_entry_id,
    summary::parse_header_line as parse_session_header_line,
};
use crate::{
    SessionAppendItem, SessionAppendOutcome, SessionAppendParent, SessionAppendResult,
    SessionRevisionAppendOutcome,
    append::{SessionAppendContext, append_error, build_append_entries},
    contained_fs::ContainedDir,
    is_valid_session_id,
};
use futures::{StreamExt as _, stream};
use mimir_types::{ContentBlock, Message, MimirError, Result, Role, SessionInfo, metrics};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fmt::{Display, Formatter};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::Mutex as AsyncMutex;
use tokio_util::sync::CancellationToken;

const SESSION_LIST_CONCURRENCY: usize = 8;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SessionListing {
    pub sessions: Vec<SessionInfo>,
    pub diagnostics: Vec<SessionFileDiagnostic>,
    pub next_cursor: Option<String>,
}
pub use discovery::{SessionDiscovery, SessionListRequest};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionFileDiagnostic {
    pub path: PathBuf,
    pub message: String,
}

pub type SessionCheckpointResult =
    std::result::Result<SessionCheckpointOutcome, SessionCheckpointError>;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SessionCheckpointOutcome {
    pub appended_messages: usize,
    pub appended_file_contexts: usize,
}

#[derive(Debug)]
pub struct SessionCheckpointError {
    pub appended_messages: usize,
    pub appended_file_contexts: usize,
    pub source: MimirError,
}

impl Display for SessionCheckpointError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "session checkpoint failed after appending {} messages and {} file contexts: {}",
            self.appended_messages, self.appended_file_contexts, self.source
        )
    }
}

impl std::error::Error for SessionCheckpointError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

impl From<SessionCheckpointError> for MimirError {
    fn from(error: SessionCheckpointError) -> Self {
        error.source
    }
}

/// Each session is a `.jsonl` file: a header, then append-only typed entries linked through `parentId`.
#[derive(Clone)]
pub struct JsonlSessionStore {
    dir: PathBuf,
    temporary_root: Option<Arc<tempfile::TempDir>>,
    root: Arc<Mutex<Option<ContainedDir>>>,
    cwd: String,
    cached: Arc<Mutex<HashMap<String, CachedSession>>>,
    session_locks: Arc<Mutex<HashMap<String, Arc<AsyncMutex<()>>>>>,
    #[cfg(test)]
    mutation_faults: Arc<Mutex<Vec<TestMutationFault>>>,
    #[cfg(test)]
    query_lock_contended: Arc<tokio::sync::Notify>,
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TestMutationFault {
    Write,
    Finalize,
    RollbackSync,
}

#[cfg(test)]
const INJECTED_WRITE_ERROR: &str = "injected session mutation write failure";
#[cfg(test)]
const INJECTED_FINALIZE_ERROR: &str = "injected session mutation finalize failure";
#[cfg(test)]
const INJECTED_ROLLBACK_SYNC_ERROR: &str = "injected session mutation rollback sync failure";

impl std::fmt::Debug for JsonlSessionStore {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("JsonlSessionStore")
            .field("dir", &self.dir)
            .field("cwd", &self.cwd)
            .finish_non_exhaustive()
    }
}

impl JsonlSessionStore {
    /// Records the current process directory in new session headers.
    #[must_use]
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        let cwd = std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .display()
            .to_string();
        Self {
            dir: dir.into(),
            temporary_root: None,
            root: Arc::new(Mutex::new(None)),
            cwd,
            cached: Arc::new(Mutex::new(HashMap::new())),
            session_locks: Arc::new(Mutex::new(HashMap::new())),
            #[cfg(test)]
            mutation_faults: Arc::new(Mutex::new(Vec::new())),
            #[cfg(test)]
            query_lock_contended: Arc::default(),
        }
    }

    /// New session headers record `cwd`; session files are still stored directly in `dir`.
    #[must_use]
    pub fn with_cwd(dir: impl Into<PathBuf>, cwd: impl AsRef<Path>) -> Self {
        Self {
            dir: dir.into(),
            temporary_root: None,
            root: Arc::new(Mutex::new(None)),
            cwd: cwd.as_ref().display().to_string(),
            cached: Arc::new(Mutex::new(HashMap::new())),
            session_locks: Arc::new(Mutex::new(HashMap::new())),
            #[cfg(test)]
            mutation_faults: Arc::new(Mutex::new(Vec::new())),
            #[cfg(test)]
            query_lock_contended: Arc::default(),
        }
    }

    /// The temporary directory lives for as long as the store's clones.
    #[doc(hidden)]
    #[must_use]
    pub fn temporary() -> Self {
        let root = Arc::new(tempfile::tempdir().expect("temporary session root should be created"));
        let mut store = Self::new(root.path());
        store.temporary_root = Some(root);
        store
    }

    #[must_use]
    pub fn session_path(&self, session_id: &str) -> PathBuf {
        self.dir.join(format!("{session_id}.jsonl"))
    }

    fn session_file_name(session_id: &str) -> Result<String> {
        crate::validate_session_id(session_id)?;
        Ok(format!("{session_id}.jsonl"))
    }

    fn session_write_lock_name(session_id: &str) -> Result<String> {
        crate::validate_session_id(session_id)?;
        Ok(format!("{session_id}.jsonl.lock"))
    }

    #[cfg(test)]
    fn session_write_lock_path(&self, session_id: &str) -> Result<PathBuf> {
        Ok(self.dir.join(Self::session_write_lock_name(session_id)?))
    }

    fn root(&self, create: bool) -> Result<Option<ContainedDir>> {
        if let Some(root) = self.root.lock().as_ref() {
            root.ensure_still_named()?;
            return Ok(Some(root.clone()));
        }
        let opened = ContainedDir::open(&self.dir, create)?;
        if let Some(root) = opened.as_ref() {
            root.ensure_still_named()?;
            *self.root.lock() = Some(root.clone());
        }
        Ok(opened)
    }

    fn checked_session_path(&self, session_id: &str) -> Result<PathBuf> {
        Self::session_file_name(session_id)?;
        Ok(self.session_path(session_id))
    }

    async fn lock_session_write(&self, session_id: &str) -> Result<SessionWriteGuard> {
        let root = self
            .root(true)?
            .ok_or_else(|| MimirError::Config("Session root could not be created".to_string()))?;
        let name = Self::session_write_lock_name(session_id)?;
        tokio::task::spawn_blocking(move || {
            let file = root.open_lock(name)?;
            fs2::FileExt::lock_exclusive(&file)?;
            Ok(SessionWriteGuard { file })
        })
        .await
        .map_err(|error| MimirError::Config(format!("Session write lock task failed: {error}")))?
    }

    /// Listing reads must not monopolize a blocking worker while another process holds the writer lock.
    async fn lock_session_query(
        &self,
        session_id: &str,
        cancellation: &CancellationToken,
    ) -> Result<SessionWriteGuard> {
        let root = self
            .root(true)?
            .ok_or_else(|| MimirError::Config("Session root could not be created".to_string()))?;
        let name = Self::session_write_lock_name(session_id)?;
        let file = tokio::task::spawn_blocking(move || root.open_lock(name))
            .await
            .map_err(|error| {
                MimirError::Config(format!("Session query lock task failed: {error}"))
            })??;
        loop {
            if cancellation.is_cancelled() {
                return Err(MimirError::Cancelled);
            }
            match fs2::FileExt::try_lock_shared(&file) {
                Ok(()) => return Ok(SessionWriteGuard { file }),
                Err(error)
                    if error.raw_os_error() == fs2::lock_contended_error().raw_os_error() =>
                {
                    #[cfg(test)]
                    self.query_lock_contended.notify_one();
                }
                Err(error) => return Err(error.into()),
            }
            tokio::select! {
                () = cancellation.cancelled() => return Err(MimirError::Cancelled),
                () = tokio::time::sleep(std::time::Duration::from_millis(10)) => {}
            }
        }
    }

    fn session_lock(&self, session_id: &str) -> Arc<AsyncMutex<()>> {
        self.session_locks
            .lock()
            .entry(session_id.to_string())
            .or_insert_with(|| Arc::new(AsyncMutex::new(())))
            .clone()
    }

    async fn open_session_read(&self, session_id: &str) -> Result<Option<tokio::fs::File>> {
        let Some(root) = self.root(false)? else {
            return Ok(None);
        };
        let name = Self::session_file_name(session_id)?;
        let file = tokio::task::spawn_blocking(move || root.open_read(name))
            .await
            .map_err(|error| MimirError::Config(format!("Session read task failed: {error}")))?;
        match file {
            Ok(file) => Ok(Some(tokio::fs::File::from_std(file))),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    async fn session_metadata(&self, session_id: &str) -> Result<Option<std::fs::Metadata>> {
        let Some(root) = self.root(false)? else {
            return Ok(None);
        };
        let name = Self::session_file_name(session_id)?;
        let metadata = tokio::task::spawn_blocking(move || root.open_read(name)?.metadata())
            .await
            .map_err(|error| {
                MimirError::Config(format!("Session metadata task failed: {error}"))
            })?;
        match metadata {
            Ok(metadata) => Ok(Some(metadata)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    /// Reads listing metadata for one known session without scanning the session root.
    pub async fn session_info(&self, session_id: &str) -> Result<Option<SessionInfo>> {
        let facts = self
            .indexed_session(session_id, &CancellationToken::new())
            .await?;
        let Some(facts) = facts else { return Ok(None) };
        validate_session_info_cwd(&facts.info, &self.cwd)?;
        Ok(Some(facts.info))
    }

    async fn read_session_summary(&self, session_id: &str) -> Result<SessionSummary> {
        let file = self
            .open_session_read(session_id)
            .await?
            .ok_or_else(|| MimirError::Config(format!("Session '{session_id}' does not exist")))?;
        let summary = read_session_summary_file(file).await?;
        validate_header_identity(&summary.header, session_id, &self.cwd)?;
        Ok(summary)
    }

    async fn durable_file_stamp(&self, session_id: &str) -> Result<Option<DurableFileStamp>> {
        Ok(self
            .session_metadata(session_id)
            .await?
            .map(|metadata| DurableFileStamp::from_metadata(&metadata)))
    }

    async fn load_tree(&self, session_id: &str) -> Result<SessionTranscript> {
        let path = self.checked_session_path(session_id)?;
        let Some(mut file) = self.open_session_read(session_id).await? else {
            return Ok(SessionTranscript::default());
        };
        let mut content = String::new();
        tokio::io::AsyncReadExt::read_to_string(&mut file, &mut content).await?;
        metrics::JSONL_FILE_LOADS.increment();
        metrics::JSONL_FILE_LOAD_BYTES.add(content.len());
        let mut transcript = tokio::task::spawn_blocking(move || parse_tree(&content))
            .await
            .map_err(|error| {
                MimirError::Config(format!("Session parsing task failed: {error}"))
            })??;
        validate_transcript_header_identity(&transcript, session_id, &self.cwd)?;
        transcript.path = Some(path);
        Ok(transcript)
    }

    async fn ensure_cached(&self, session_id: &str) -> Result<()> {
        if self.cached.lock().contains_key(session_id) {
            return Ok(());
        }

        let durable_stamp = self.durable_file_stamp(session_id).await?;
        let transcript = self.load_tree(session_id).await?;
        let generation = u64::try_from(transcript.entries.len()).unwrap_or(u64::MAX);
        let active_leaf = transcript.active_leaf_target();
        self.cached.lock().insert(
            session_id.to_string(),
            CachedSession::from_transcript(transcript, active_leaf, generation, durable_stamp)?,
        );
        Ok(())
    }

    async fn refresh_cached_from_durable(&self, session_id: &str) -> Result<()> {
        let cached_stamp = self
            .cached
            .lock()
            .get(session_id)
            .map(|session| session.durable_stamp.clone());
        let Some(cached_stamp) = cached_stamp else {
            return Ok(());
        };

        let durable_stamp = self.durable_file_stamp(session_id).await?;
        if cached_stamp == durable_stamp {
            return Ok(());
        }
        let Some(durable_stamp) = durable_stamp else {
            self.cached.lock().remove(session_id);
            return Ok(());
        };

        metrics::JSONL_RELOADS.increment();
        let transcript = self.load_tree(session_id).await?;
        let generation = u64::try_from(transcript.entries.len()).unwrap_or(u64::MAX);
        let active_leaf = transcript.active_leaf_target();
        self.cached.lock().insert(
            session_id.to_string(),
            CachedSession::from_transcript(
                transcript,
                active_leaf,
                generation,
                Some(durable_stamp),
            )?,
        );
        Ok(())
    }

    async fn lock_session_read(&self, session_id: &str) -> Result<SessionWriteGuard> {
        let guard = self.lock_session_write(session_id).await?;
        self.refresh_cached_from_durable(session_id).await?;
        Ok(guard)
    }

    fn cached_active_leaf(&self, session_id: &str) -> Result<SessionLeafTarget> {
        self.cached
            .lock()
            .get(session_id)
            .map(|session| session.active_leaf.clone())
            .ok_or_else(|| MimirError::Config(format!("Session '{session_id}' is not loaded")))
    }

    fn cache_header(&self, session_id: &str, header: SessionHeader) {
        if let Some(session) = self.cached.lock().get_mut(session_id) {
            session.set_header(header, self.session_path(session_id));
        }
    }

    fn cache_entry(&self, session_id: &str, entry: SessionEntry) {
        let active_leaf = entry
            .active_leaf_target()
            .unwrap_or_else(|| SessionLeafTarget::Entry(entry.id().to_string()));
        if let Some(session) = self.cached.lock().get_mut(session_id) {
            session.push_entry(entry, active_leaf);
        }
    }

    async fn append_leaf_move(
        &self,
        session_id: &str,
        header_present: bool,
        parent_id: Option<String>,
        summary: Option<SessionBranchSummary>,
    ) -> Result<()> {
        let header = (!header_present).then(|| self.new_header(session_id, None));
        let active_entry = SessionEntry::new_active_leaf(
            uuid::Uuid::new_v4().to_string(),
            timestamp(),
            parent_id.clone(),
        );
        let summary_entry = summary.map(|summary| {
            SessionEntry::new_branch_summary(
                uuid::Uuid::new_v4().to_string(),
                parent_id,
                timestamp(),
                summary,
            )
        });
        let mut values = Vec::with_capacity(
            1 + usize::from(header.is_some()) + usize::from(summary_entry.is_some()),
        );
        if let Some(header) = &header {
            values.push(serde_json::to_value(header)?);
        }
        values.push(serde_json::to_value(&active_entry)?);
        if let Some(summary_entry) = &summary_entry {
            values.push(serde_json::to_value(summary_entry)?);
        }
        self.append_json_values(session_id, &values).await?;

        if let Some(header) = header {
            self.cache_header(session_id, header);
        }
        self.cache_entry(session_id, active_entry);
        if let Some(summary_entry) = summary_entry {
            self.cache_entry(session_id, summary_entry);
        }
        Ok(())
    }

    fn cached_projection(
        &self,
        session_id: &str,
        active_leaf: SessionLeafTarget,
    ) -> Result<Arc<SessionProjectionSnapshot>> {
        let cached = self.cached.lock();
        let session = cached
            .get(session_id)
            .ok_or_else(|| MimirError::Config(format!("Session '{session_id}' is not loaded")))?;
        session.projection(session_id, active_leaf)
    }

    fn normalize_cached_target(
        &self,
        session_id: &str,
        target: &SessionLeafTarget,
    ) -> Result<SessionLeafTarget> {
        let cached = self.cached.lock();
        let session = cached
            .get(session_id)
            .ok_or_else(|| MimirError::Config(format!("Session '{session_id}' is not loaded")))?;
        session.normalize_target(target)
    }

    fn new_header(&self, session_id: &str, origin: Option<SessionForkOrigin>) -> SessionHeader {
        SessionHeader {
            entry_type: "session".to_string(),
            version: TREE_SESSION_VERSION,
            id: session_id.to_string(),
            timestamp: timestamp(),
            cwd: self.cwd.clone(),
            origin,
        }
    }

    pub async fn load_transcript(&self, session_id: &str) -> Result<SessionTranscript> {
        crate::validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;

        let _read_guard = self.lock_session_read(session_id).await?;
        if let Some(transcript) = self
            .cached
            .lock()
            .get(session_id)
            .map(CachedSession::to_transcript)
        {
            return Ok(transcript);
        }
        self.load_tree(session_id).await
    }

    /// Loads only the active root-to-leaf path for a session.
    pub async fn load_active_path(&self, session_id: &str) -> Result<Vec<Message>> {
        crate::validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;

        let _read_guard = self.lock_session_read(session_id).await?;
        self.load_active_path_locked(session_id).await
    }

    async fn load_active_path_locked(&self, session_id: &str) -> Result<Vec<Message>> {
        if !self.cached.lock().contains_key(session_id) {
            if self.session_metadata(session_id).await?.is_none() {
                return Ok(Vec::new());
            }
            let summary = self.read_session_summary(session_id).await?;
            validate_summary_header_session_id(&summary.header, session_id)?;
            let active_leaf =
                active_summary_target(&summary.entries, summary.active_leaf.as_ref())?;
            let hydration_file = self.open_session_read(session_id).await?.ok_or_else(|| {
                MimirError::Config(format!(
                    "Session '{session_id}' disappeared during projection"
                ))
            })?;
            return project_session_from_summary_file(
                session_id,
                hydration_file,
                active_leaf,
                summary,
            )
            .await
            .map(|projection| projection.model_messages.clone());
        }
        self.ensure_cached(session_id).await?;
        let mut cached = self.cached.lock();
        let session = cached
            .get_mut(session_id)
            .ok_or_else(|| MimirError::Config(format!("Session '{session_id}' is not loaded")))?;
        let active_leaf = session.active_leaf.clone();
        let (messages, active_leaf) = if matches!(active_leaf, SessionLeafTarget::Root) {
            (Vec::new(), SessionLeafTarget::Root)
        } else {
            let active_leaf = session.normalize_target(&active_leaf)?;
            let messages = session
                .active_projection(&active_leaf)?
                .into_iter()
                .map(|projected| projected.message)
                .collect();
            (messages, active_leaf)
        };
        if session.active_leaf != active_leaf {
            session.control = None;
        }
        session.active_leaf = active_leaf;
        Ok(messages)
    }

    pub async fn active_leaf_target(&self, session_id: &str) -> Result<SessionLeafTarget> {
        crate::validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;

        let _read_guard = self.lock_session_read(session_id).await?;
        self.active_leaf_target_locked(session_id).await
    }

    async fn active_leaf_target_locked(&self, session_id: &str) -> Result<SessionLeafTarget> {
        if let Some(active_leaf) = self
            .cached
            .lock()
            .get(session_id)
            .map(|session| session.active_leaf.clone())
        {
            return Ok(active_leaf);
        }
        if self.session_metadata(session_id).await?.is_none() {
            return Ok(SessionLeafTarget::Root);
        }
        let summary = self.read_session_summary(session_id).await?;
        validate_summary_header_session_id(&summary.header, session_id)?;
        active_summary_target(&summary.entries, summary.active_leaf.as_ref())
    }

    /// Opens the durable active branch for live use, retaining its tree for subsequent appends.
    pub async fn resume_session(&self, session_id: &str) -> Result<Arc<SessionProjectionSnapshot>> {
        crate::validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;
        let _read_guard = self.lock_session_read(session_id).await?;
        self.ensure_cached(session_id).await?;
        let target = self.cached_active_leaf(session_id)?;
        self.cached_projection(session_id, target)
    }

    /// Reads saved request status, plan and goal without materializing history.
    pub async fn control_state(&self, session_id: &str) -> Result<crate::SessionControlSnapshot> {
        crate::validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;
        let _read_guard = self.lock_session_read(session_id).await?;
        self.ensure_cached(session_id).await?;
        let mut cached = self.cached.lock();
        let session = cached
            .get_mut(session_id)
            .ok_or_else(|| MimirError::Config(format!("Session '{session_id}' is not loaded")))?;
        if let Some(control) = &session.control {
            return Ok(control.snapshot.clone());
        }
        let path = session.active_path_entries(&session.active_leaf)?;
        let control = ControlState::from_path(&path);
        let snapshot = control.snapshot.clone();
        session.control = Some(control);
        Ok(snapshot)
    }

    pub async fn tree_snapshot(&self, session_id: &str) -> Result<Arc<SessionTreeSnapshot>> {
        crate::validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;

        let _read_guard = self.lock_session_read(session_id).await?;
        self.ensure_cached(session_id).await?;
        let cached = self.cached.lock();
        let session = cached
            .get(session_id)
            .ok_or_else(|| MimirError::Config(format!("Session '{session_id}' is not loaded")))?;
        let active_leaf = session.normalize_target(&session.active_leaf)?;
        session.tree_snapshot(session_id, active_leaf)
    }

    /// Builds the model-visible active projection for a live session.
    pub async fn project_session(
        &self,
        session_id: &str,
        active_leaf: SessionLeafTarget,
    ) -> Result<Arc<SessionProjectionSnapshot>> {
        crate::validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;

        let _read_guard = self.lock_session_read(session_id).await?;
        if self.cached.lock().contains_key(session_id) {
            let active_leaf = self.normalize_cached_target(session_id, &active_leaf)?;
            return self.cached_projection(session_id, active_leaf);
        }
        if self.session_metadata(session_id).await?.is_none() {
            return Ok(Arc::new(SessionProjectionSnapshot::from_active_path(
                session_id.to_string(),
                0,
                SessionLeafTarget::Root,
                &[],
                SessionTotals::default(),
            )));
        }
        let summary = self.read_session_summary(session_id).await?;
        validate_summary_header_session_id(&summary.header, session_id)?;
        let hydration_file = self.open_session_read(session_id).await?.ok_or_else(|| {
            MimirError::Config(format!(
                "Session '{session_id}' disappeared during projection"
            ))
        })?;
        project_session_from_summary_file(session_id, hydration_file, active_leaf, summary).await
    }

    /// `read` runs under the journal's read guards: select before materializing. `None`: cut not in this journal.
    pub async fn read_display_cut<T>(
        &self,
        session_id: &str,
        target: SessionLeafTarget,
        read: impl FnOnce(SessionDisplayCut<'_>) -> T,
    ) -> Result<Option<T>> {
        crate::validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;

        let _read_guard = self.lock_session_read(session_id).await?;
        self.ensure_cached(session_id).await?;
        let cached = self.cached.lock();
        let session = cached
            .get(session_id)
            .ok_or_else(|| MimirError::Config(format!("Session '{session_id}' is not loaded")))?;
        if let SessionLeafTarget::Entry(id) = &target
            && session.entry(id).is_none()
        {
            return Ok(None);
        }
        let leaf = session.normalize_target(&target)?;
        let path = session.active_path_entries(&leaf)?;
        Ok(Some(read(SessionDisplayCut {
            entries: crate::session_tree::display_entries_from_path(&path),
            path: path.iter().map(|entry| entry.id()).collect(),
            leaf,
        })))
    }

    pub async fn move_active_leaf(
        &self,
        session_id: &str,
        new_leaf: SessionLeafTarget,
        summary: Option<SessionBranchSummary>,
    ) -> Result<SessionMoveOutcome> {
        crate::validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;

        let _write_guard = self.lock_session_write(session_id).await?;
        self.refresh_cached_from_durable(session_id).await?;
        self.ensure_cached(session_id).await?;
        self.move_active_leaf_locked(session_id, new_leaf, summary)
            .await
    }

    async fn move_active_leaf_locked(
        &self,
        session_id: &str,
        new_leaf: SessionLeafTarget,
        summary: Option<SessionBranchSummary>,
    ) -> Result<SessionMoveOutcome> {
        let (active_leaf, current_leaf, header_present, parent_id) = {
            let cached = self.cached.lock();
            let session = cached.get(session_id).ok_or_else(|| {
                MimirError::Config(format!("Session '{session_id}' is not loaded"))
            })?;
            let active_leaf = session.normalize_target(&new_leaf)?;
            (
                active_leaf.clone(),
                session.active_leaf.clone(),
                session.header.is_some(),
                session.resolved_entry_id(&active_leaf),
            )
        };
        let summary = summary.filter(|summary| !summary.summary.trim().is_empty());
        let changed = current_leaf != active_leaf || summary.is_some();
        if changed {
            self.append_leaf_move(session_id, header_present, parent_id, summary)
                .await?;
        }
        if changed {
            self.publish_summary_index(session_id, None);
        }
        let active_leaf = self.cached_active_leaf(session_id)?;
        let projection = self.cached_projection(session_id, active_leaf)?;
        Ok(SessionMoveOutcome {
            changed,
            projection,
        })
    }

    /// Rewinds through persisted assistant and tool entries to the prompt command that started the run.
    pub async fn resolve_stream_rewind_selection(
        &self,
        session_id: &str,
        active_entry_id: &str,
    ) -> Result<SessionSelection> {
        crate::validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;

        let _read_guard = self.lock_session_read(session_id).await?;
        self.ensure_cached(session_id).await?;
        let cached = self.cached.lock();
        let session = cached
            .get(session_id)
            .ok_or_else(|| MimirError::Config(format!("Session '{session_id}' is not loaded")))?;
        session.resolve_stream_rewind(active_entry_id)
    }

    pub async fn resolve_session_selection(
        &self,
        session_id: &str,
        selected_entry_id: &str,
    ) -> Result<SessionSelection> {
        crate::validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;

        let _read_guard = self.lock_session_read(session_id).await?;
        self.ensure_cached(session_id).await?;
        let cached = self.cached.lock();
        let session = cached
            .get(session_id)
            .ok_or_else(|| MimirError::Config(format!("Session '{session_id}' is not loaded")))?;
        session.resolve_selection(selected_entry_id)
    }

    pub async fn abandoned_branch_messages(
        &self,
        session_id: &str,
        from_leaf_id: &str,
        to_target: SessionLeafTarget,
    ) -> Result<Vec<Message>> {
        crate::validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;

        let _read_guard = self.lock_session_read(session_id).await?;
        self.ensure_cached(session_id).await?;
        let cached = self.cached.lock();
        let session = cached
            .get(session_id)
            .ok_or_else(|| MimirError::Config(format!("Session '{session_id}' is not loaded")))?;
        session.abandoned_branch_messages(from_leaf_id, &to_target)
    }
}

impl JsonlSessionStore {
    pub async fn load(&self, session_id: &str) -> Result<Vec<Message>> {
        self.load_active_path(session_id).await
    }

    /// Loads every persisted entry, including those on inactive branches.
    pub async fn session_entries(&self, session_id: &str) -> Result<Vec<SessionEntry>> {
        Ok(self.load_transcript(session_id).await?.entries)
    }

    pub async fn delete_session(&self, session_id: &str) -> Result<()> {
        crate::validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;
        let _write_guard = self.lock_session_write(session_id).await?;
        let root = self
            .root(true)?
            .ok_or_else(|| MimirError::Config("Session root could not be created".to_string()))?;
        let name = Self::session_file_name(session_id)?;
        let index_name = summary_index::index_name(session_id);
        let removal = tokio::task::spawn_blocking(move || {
            let removal = root.remove_file(name);
            if removal.is_ok()
                || removal
                    .as_ref()
                    .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound)
            {
                let _ = root.remove_file(index_name);
            }
            removal
        })
        .await
        .map_err(|error| MimirError::Config(format!("Session delete task failed: {error}")))?;
        match removal {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        self.cached.lock().remove(session_id);
        Ok(())
    }

    /// Cancellation is cooperative; awaiting the result also settles the active scan.
    pub async fn sessions(&self, cancellation: CancellationToken) -> Result<SessionListing> {
        if cancellation.is_cancelled() {
            return Err(MimirError::Cancelled);
        }
        let Some(root) = self.root(false)? else {
            return Ok(SessionListing::default());
        };
        let names = tokio::task::spawn_blocking(move || root.entry_names(""))
            .await
            .map_err(|error| {
                MimirError::Config(format!("Session listing task failed: {error}"))
            })??;
        let candidates = names.into_iter().enumerate().filter_map(|(order, name)| {
            let path = PathBuf::from(&name);
            if path.extension().and_then(|extension| extension.to_str()) != Some("jsonl") {
                return None;
            }
            let id = path.file_stem()?.to_str()?.to_string();
            is_valid_session_id(&id).then(|| (order, id, self.dir.join(name)))
        });
        let mut queries = stream::iter(candidates)
            .map(|(order, id, diagnostic_path)| {
                let cancellation = &cancellation;
                async move {
                    let result = async {
                        let facts =
                            self.indexed_session(&id, cancellation)
                                .await?
                                .ok_or_else(|| {
                                    MimirError::Config(format!(
                                        "Session '{id}' disappeared during listing"
                                    ))
                                })?;
                        validate_session_info_cwd(&facts.info, &self.cwd)?;
                        Ok(facts.has_history.then_some(facts.info))
                    }
                    .await;
                    (order, diagnostic_path, result)
                }
            })
            .buffer_unordered(SESSION_LIST_CONCURRENCY);
        let mut sessions = Vec::new();
        let mut diagnostics = Vec::new();
        // Drain admitted reads on cancellation so blocking work settles under its guards.
        while let Some((order, diagnostic_path, result)) = queries.next().await {
            match result {
                Ok(Some(session)) => sessions.push((order, session)),
                Ok(None) | Err(MimirError::Cancelled) => {}
                Err(error) => diagnostics.push((
                    order,
                    SessionFileDiagnostic {
                        path: diagnostic_path,
                        message: error.to_string(),
                    },
                )),
            }
        }
        if cancellation.is_cancelled() {
            return Err(MimirError::Cancelled);
        }
        sessions.sort_unstable_by_key(|(order, session)| {
            (std::cmp::Reverse(session.updated_at), *order)
        });
        diagnostics.sort_unstable_by_key(|(order, _)| *order);
        Ok(SessionListing {
            sessions: sessions.into_iter().map(|(_, session)| session).collect(),
            diagnostics: diagnostics
                .into_iter()
                .map(|(_, diagnostic)| diagnostic)
                .collect(),
            next_cursor: None,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct DurableFileStamp {
    len: u64,
    modified: Option<std::time::SystemTime>,
    created: Option<std::time::SystemTime>,
    #[cfg(unix)]
    identity: (u64, u64),
    #[cfg(unix)]
    changed: (i64, i64),
}

impl DurableFileStamp {
    fn from_metadata(metadata: &std::fs::Metadata) -> Self {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt as _;
        Self {
            len: metadata.len(),
            modified: metadata.modified().ok(),
            created: metadata.created().ok(),
            #[cfg(unix)]
            identity: (metadata.dev(), metadata.ino()),
            #[cfg(unix)]
            changed: (metadata.ctime(), metadata.ctime_nsec()),
        }
    }
}

#[derive(Debug)]
struct SessionWriteGuard {
    file: std::fs::File,
}

impl Drop for SessionWriteGuard {
    fn drop(&mut self) {
        let _ = fs2::FileExt::unlock(&self.file);
    }
}

#[derive(Debug)]
struct ControlState {
    snapshot: crate::SessionControlSnapshot,
    requests: HashMap<String, usize>,
}

impl ControlState {
    fn from_path(path: &[&SessionEntry]) -> Self {
        let snapshot = crate::SessionControlSnapshot::from_active_path(path);
        let requests = snapshot
            .prompt_commands
            .iter()
            .enumerate()
            .map(|(index, request)| (request.command_id.clone(), index))
            .collect();
        Self { snapshot, requests }
    }

    fn append(&mut self, entry: &SessionEntry) {
        metrics::JSONL_CONTROL_ENTRIES.increment();
        self.snapshot.saw(entry);
        if let Some(command) = entry.prompt_command() {
            let state = crate::SessionRequestState {
                command_id: command.command_id.clone(),
                status: command.status,
                submission_key: command.submission_key.clone(),
            };
            if let Some(&index) = self.requests.get(&command.command_id) {
                self.snapshot.prompt_commands[index] = state;
            } else {
                self.requests.insert(
                    command.command_id.clone(),
                    self.snapshot.prompt_commands.len(),
                );
                self.snapshot.prompt_commands.push(state);
            }
        }
        if let Some(plan) = entry.plan_lifecycle() {
            self.snapshot.latest_plan_version = crate::session_tree::next_plan_version(
                self.snapshot.latest_plan_version,
                self.snapshot.latest_plan_lifecycle.as_ref(),
                plan,
            );
            self.snapshot.latest_plan_lifecycle = Some(plan.clone());
        }
        if let Some(change) = entry.goal_change() {
            self.snapshot.goal = Some(change.goal.clone());
        }
    }
}

#[derive(Debug)]
struct CachedSession {
    header: Option<SessionHeader>,
    entries: Vec<SessionEntry>,
    summary: Option<SessionSummary>,
    control: Option<ControlState>,
    path: Option<PathBuf>,
    path_index: SessionPathIndex,
    active_leaf: SessionLeafTarget,
    generation: u64,
    durable_stamp: Option<DurableFileStamp>,
    residency: CacheResidency,
}

#[derive(Debug)]
struct CacheResidency {
    entries: usize,
}

impl CacheResidency {
    fn new(entries: usize) -> Self {
        metrics::JSONL_CACHED_SESSIONS.increment();
        metrics::JSONL_CACHED_ENTRIES.add(entries);
        Self { entries }
    }

    fn push_entry(&mut self) {
        self.entries += 1;
        metrics::JSONL_CACHED_ENTRIES.increment();
    }
}

impl Drop for CacheResidency {
    fn drop(&mut self) {
        metrics::JSONL_CACHED_SESSIONS.subtract(1);
        metrics::JSONL_CACHED_ENTRIES.subtract(self.entries);
    }
}

impl CachedSession {
    fn new(
        header: Option<SessionHeader>,
        entries: Vec<SessionEntry>,
        path: Option<PathBuf>,
        active_leaf: SessionLeafTarget,
        generation: u64,
        durable_stamp: Option<DurableFileStamp>,
    ) -> Result<Self> {
        let path_index = SessionPathIndex::new_owned(&entries)?;
        let summary = header
            .as_ref()
            .map(|header| SessionSummary::from_entries(header.clone(), &entries));
        Ok(Self {
            residency: CacheResidency::new(entries.len()),
            summary,
            control: None,
            header,
            entries,
            path,
            path_index,
            active_leaf,
            generation,
            durable_stamp,
        })
    }

    fn from_transcript(
        transcript: SessionTranscript,
        active_leaf: SessionLeafTarget,
        generation: u64,
        durable_stamp: Option<DurableFileStamp>,
    ) -> Result<Self> {
        Self::new(
            transcript.header,
            transcript.entries,
            transcript.path,
            active_leaf,
            generation,
            durable_stamp,
        )
    }

    fn to_transcript(&self) -> SessionTranscript {
        metrics::JSONL_TRANSCRIPT_CLONES.increment();
        metrics::JSONL_TRANSCRIPT_CLONED_ENTRIES.add(self.entries.len());
        SessionTranscript {
            header: self.header.clone(),
            entries: self.entries.clone(),
            path: self.path.clone(),
        }
    }

    fn set_header(&mut self, header: SessionHeader, path: PathBuf) {
        if let Some(summary) = &mut self.summary {
            summary.header = header.clone();
        } else {
            self.summary = Some(SessionSummary::from_entries(header.clone(), &self.entries));
        }
        self.header = Some(header);
        if self.path.is_none() {
            self.path = Some(path);
        }
    }

    fn push_entry(&mut self, entry: SessionEntry, active_leaf: SessionLeafTarget) {
        if self.control.is_some() {
            if entry.active_leaf_target().is_some() {
                if self.active_leaf != active_leaf {
                    self.control = None;
                }
            } else if entry.parent_id() == self.resolved_entry_id(&self.active_leaf).as_deref() {
                self.control
                    .as_mut()
                    .expect("control state exists")
                    .append(&entry);
            } else {
                self.control = None;
            }
        }
        if let Some(summary) = &mut self.summary {
            summary.extend(std::slice::from_ref(&entry));
        }
        self.path_index.insert(&entry, self.entries.len());
        self.entries.push(entry);
        self.residency.push_entry();
        self.active_leaf = active_leaf;
        self.generation = self.generation.saturating_add(1);
    }

    fn default_leaf_id(&self) -> Option<String> {
        resolved_entry_id(&self.entries, &SessionLeafTarget::Default)
    }

    fn resolved_entry_id(&self, target: &SessionLeafTarget) -> Option<String> {
        resolved_entry_id(&self.entries, target)
    }

    fn active_path_entries(&self, target: &SessionLeafTarget) -> Result<Vec<&SessionEntry>> {
        self.path_index.active_path_entries(&self.entries, target)
    }

    fn normalize_target(&self, target: &SessionLeafTarget) -> Result<SessionLeafTarget> {
        self.path_index.normalize_target(&self.entries, target)
    }

    fn tree_snapshot(
        &self,
        session_id: &str,
        active_leaf: SessionLeafTarget,
    ) -> Result<Arc<SessionTreeSnapshot>> {
        let active_path = self.active_path_entries(&active_leaf)?;
        Ok(Arc::new(SessionTreeSnapshot::from_active_path(
            session_id.to_string(),
            &self.entries,
            active_leaf,
            &active_path,
        )))
    }

    fn projection(
        &self,
        session_id: &str,
        active_leaf: SessionLeafTarget,
    ) -> Result<Arc<SessionProjectionSnapshot>> {
        let active_path = self.active_path_entries(&active_leaf)?;
        Ok(Arc::new(SessionProjectionSnapshot::from_active_path(
            session_id.to_string(),
            self.generation,
            active_leaf,
            &active_path,
            SessionTotals::from_entries(&self.entries),
        )))
    }

    fn active_projection(&self, target: &SessionLeafTarget) -> Result<Vec<ProjectedMessage>> {
        let active_path = self.active_path_entries(target)?;
        Ok(crate::session_tree::project_entries(&active_path)
            .into_iter()
            .map(|entry| ProjectedMessage {
                entry_id: entry.entry_id().to_string(),
                message: entry.message(),
            })
            .collect())
    }

    fn resolve_selection(&self, selected_entry_id: &str) -> Result<SessionSelection> {
        let entry = self.entry(selected_entry_id).ok_or_else(|| {
            MimirError::Config(format!(
                "Session tree selection references missing entry '{selected_entry_id}'"
            ))
        })?;
        if entry.is_tree_selectable() {
            let editor_text = entry.user_prompt_text();
            let target_leaf = if let Some(text) = editor_text.as_ref() {
                self.editable_user_target(entry, text)
            } else {
                SessionLeafTarget::Entry(
                    self.completed_tool_round_leaf(entry)
                        .unwrap_or_else(|| entry.id().to_string()),
                )
            };
            return Ok(SessionSelection {
                selected_entry_id: entry.id().to_string(),
                target_leaf,
                editor_text,
            });
        }
        if (entry.prompt_command().is_some() || entry.run_lifecycle().is_some())
            && let Some(selection) = self.prompt_command_ancestor_selection(entry)
        {
            return Ok(selection);
        }

        Ok(SessionSelection {
            selected_entry_id: entry.id().to_string(),
            target_leaf: SessionLeafTarget::Entry(entry.id().to_string()),
            editor_text: None,
        })
    }
    fn completed_tool_round_leaf(&self, selected: &SessionEntry) -> Option<String> {
        let selected_result = selected.message()?.as_tool_result()?;
        let selected_path = self
            .active_path_entries(&SessionLeafTarget::Entry(selected.id().to_string()))
            .ok()?;
        let assistant = selected_path.iter().rev().find(|entry| {
            entry.message().is_some_and(|message| {
                message.get_tool_call_blocks().iter().any(|block| {
                    matches!(
                        block,
                        ContentBlock::ToolCall { id, .. }
                            if id == &selected_result.tool_call_id
                    )
                })
            })
        })?;
        let mut pending = HashSet::new();
        for block in assistant.message()?.get_tool_call_blocks() {
            let ContentBlock::ToolCall { id, .. } = block else {
                continue;
            };
            if id.is_empty() || !pending.insert(id.as_str()) {
                return None;
            }
        }

        let mut leaf_id = assistant.id();
        let mut includes_selected = false;
        while !pending.is_empty() {
            let mut children = self.entries.iter().filter(|entry| {
                entry.parent_id() == Some(leaf_id)
                    && entry
                        .message()
                        .and_then(Message::as_tool_result)
                        .is_some_and(|result| pending.contains(result.tool_call_id.as_str()))
            });
            let child = children.next()?;
            if children.next().is_some() {
                return None;
            }
            let result = child.message()?.as_tool_result()?;
            pending.remove(result.tool_call_id.as_str());
            includes_selected |= child.id() == selected.id();
            leaf_id = child.id();
        }
        includes_selected.then(|| leaf_id.to_string())
    }

    fn editable_user_target(&self, entry: &SessionEntry, text: &str) -> SessionLeafTarget {
        let direct_parent = entry.parent_id().map(ToString::to_string);
        let mut current = entry
            .parent_id()
            .and_then(|parent_id| self.entry(parent_id));

        while let Some(ancestor) = current {
            if ancestor.user_prompt_text().is_some() {
                break;
            }
            if let Some(command) = ancestor.prompt_command()
                && command.text == text
            {
                return SessionLeafTarget::from_entry_id(
                    ancestor.parent_id().map(ToString::to_string),
                );
            }
            current = ancestor
                .parent_id()
                .and_then(|parent_id| self.entry(parent_id));
        }

        SessionLeafTarget::from_entry_id(direct_parent)
    }

    fn resolve_stream_rewind(&self, active_entry_id: &str) -> Result<SessionSelection> {
        let entry = self.entry(active_entry_id).ok_or_else(|| {
            MimirError::Config(format!(
                "Stream rewind references missing active entry '{active_entry_id}'"
            ))
        })?;
        Ok(self
            .prompt_command_ancestor_selection(entry)
            .unwrap_or(self.resolve_selection(active_entry_id)?))
    }

    fn prompt_command_ancestor_selection(
        &self,
        selected_entry: &SessionEntry,
    ) -> Option<SessionSelection> {
        let mut current = Some(selected_entry);
        while let Some(entry) = current {
            if let Some(command) = entry.prompt_command()
                && matches!(
                    command.status,
                    PromptCommandStatus::Queued | PromptCommandStatus::Started
                )
            {
                let target_parent_id = entry.parent_id().and_then(|parent_id| {
                    let parent = self.entry(parent_id)?;
                    if parent.user_prompt_text().is_some() {
                        parent.parent_id()
                    } else {
                        Some(parent_id)
                    }
                });

                return Some(SessionSelection {
                    selected_entry_id: selected_entry.id().to_string(),
                    target_leaf: SessionLeafTarget::from_entry_id(
                        target_parent_id.map(ToString::to_string),
                    ),
                    editor_text: Some(command.text.clone()),
                });
            }
            current = entry
                .parent_id()
                .and_then(|parent_id| self.entry(parent_id));
        }
        None
    }

    fn abandoned_branch_messages(
        &self,
        from_leaf_id: &str,
        to_target: &SessionLeafTarget,
    ) -> Result<Vec<Message>> {
        let from_path =
            self.active_path_entries(&SessionLeafTarget::Entry(from_leaf_id.to_string()))?;
        let to_path = self.active_path_entries(to_target)?;
        Ok(branch_messages_after_common_ancestor(&from_path, &to_path))
    }

    fn entry(&self, id: &str) -> Option<&SessionEntry> {
        self.path_index.entry(&self.entries, id)
    }
}

impl SessionAppendContext for CachedSession {
    fn default_leaf_id(&self) -> Option<String> {
        Self::default_leaf_id(self)
    }

    fn resolved_entry_id(&self, target: &SessionLeafTarget) -> Option<String> {
        Self::resolved_entry_id(self, target)
    }

    fn compaction_boundary_ids(&self, target: &SessionLeafTarget) -> Result<HashSet<String>> {
        Ok(Self::active_path_entries(self, target)?
            .into_iter()
            .filter(|entry| entry.can_start_compaction_boundary())
            .map(|entry| entry.id().to_string())
            .collect())
    }

    fn compaction_ids(&self, target: &SessionLeafTarget) -> Result<HashSet<String>> {
        Ok(Self::active_path_entries(self, target)?
            .into_iter()
            .filter(|entry| entry.compaction().is_some())
            .map(|entry| entry.id().to_string())
            .collect())
    }

    fn validate_leaf_target(&self, target: &SessionLeafTarget) -> Result<()> {
        Self::active_path_entries(self, target).map(|_| ())
    }
}

fn common_prefix_len(existing: &[ProjectedMessage], messages: &[Message]) -> usize {
    existing
        .iter()
        .zip(messages.iter())
        .take_while(|(entry, message)| messages_match(&entry.message, message))
        .count()
}

fn messages_match(left: &Message, right: &Message) -> bool {
    left == right
}

fn timestamp() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

fn parse_timestamp(timestamp: &str) -> Option<chrono::DateTime<chrono::Utc>> {
    chrono::DateTime::parse_from_rfc3339(timestamp)
        .ok()
        .map(|value| value.with_timezone(&chrono::Utc))
}

fn system_time_to_utc(time: std::time::SystemTime) -> Option<chrono::DateTime<chrono::Utc>> {
    let duration = time.duration_since(std::time::UNIX_EPOCH).ok()?;
    chrono::DateTime::from_timestamp(i64::try_from(duration.as_secs()).ok()?, 0)
}

#[derive(Debug)]
struct SessionSummary {
    header: SessionHeader,
    entries: Vec<SessionSummaryEntry>,
    active_leaf: Option<SessionSummaryActiveLeaf>,
    generation: u64,
    totals: SessionTotals,
}

async fn read_session_summary_file(file: tokio::fs::File) -> Result<SessionSummary> {
    let file = file.into_std().await;
    tokio::task::spawn_blocking(move || scan_session_summary_file(file, None))
        .await
        .map_err(|error| MimirError::Config(format!("Session summary task failed: {error}")))?
}

fn scan_session_summary_file(
    file: std::fs::File,
    cancellation: Option<&CancellationToken>,
) -> Result<SessionSummary> {
    use std::io::BufRead as _;
    metrics::JSONL_SUMMARY_SCANS.increment();
    let mut parser = SessionSummaryParser::default();
    let mut reader = std::io::BufReader::new(file);
    let mut line = String::new();
    let mut line_number = 0;
    loop {
        if cancellation.is_some_and(CancellationToken::is_cancelled) {
            return Err(MimirError::Cancelled);
        }
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        metrics::JSONL_SUMMARY_BYTES.add(line.len());
        line_number += 1;
        // Only the last line can lack its newline: a crash mid-append tore it.
        if !line.ends_with('\n') && parser.header.is_some() && crate::session_tree::is_torn(&line) {
            tracing::warn!(line_number, "skipping a torn last session transcript line");
        } else {
            parser.push_line(line_number, &line)?;
        }
        line.clear();
    }
    let (header, entries, active_leaf, generation, totals) = parser.finish()?;
    Ok(SessionSummary {
        header,
        entries,
        active_leaf,
        generation,
        totals,
    })
}

#[derive(Debug)]
struct SessionSummaryEntry {
    id: String,
    parent_id: Option<String>,
    timestamp: String,
    kind: SessionSummaryEntryKind,
    projection: Option<SessionSummaryProjection>,
}

impl SessionPathEntry for SessionSummaryEntry {
    fn id(&self) -> &str {
        &self.id
    }

    fn parent_id(&self) -> Option<&str> {
        self.parent_id.as_deref()
    }

    fn is_branch_entry(&self) -> bool {
        true
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionSummaryEntryKind {
    ToolActivity,
    Message,
    Compaction,

    CompactionMeasurement,
    BranchSummary,
    FileContext,
    BranchState,

    Mode,
    PromptCommand,
    RunLifecycle,
    PlanLifecycle,

    GoalChange,

    PluginSnapshot,
}

#[derive(Debug)]
struct SessionSummaryActiveLeaf {
    entry_count: usize,
    target: SessionLeafTarget,
}

#[derive(Debug)]
enum SessionSummaryProjection {
    Message(SessionSummaryMessage),
    UserSummary,
    Compaction,
}

#[derive(Debug)]
struct SessionSummaryMessage {
    role: Role,
    title: Option<String>,
    model: Option<String>,
    last_request_tokens: Option<u64>,
}

impl SessionSummary {
    fn from_entries(header: SessionHeader, entries: &[SessionEntry]) -> Self {
        metrics::JSONL_SUMMARY_ENTRIES.add(entries.len());
        let mut parser = SessionSummaryParser::default();
        for entry in entries {
            parser.push_entry(entry);
        }
        Self {
            header,
            entries: parser.entries,
            active_leaf: parser.active_leaf,
            generation: u64::try_from(entries.len()).unwrap_or(u64::MAX),
            totals: parser.totals,
        }
    }

    fn extend(&mut self, entries: &[SessionEntry]) {
        metrics::JSONL_SUMMARY_ENTRIES.add(entries.len());
        let mut parser = SessionSummaryParser {
            entries: std::mem::take(&mut self.entries),
            active_leaf: self.active_leaf.take(),
            totals: std::mem::take(&mut self.totals),
            ..SessionSummaryParser::default()
        };
        for entry in entries {
            parser.push_entry(entry);
        }
        self.entries = parser.entries;
        self.active_leaf = parser.active_leaf;
        self.totals = parser.totals;
        self.generation = self
            .generation
            .saturating_add(u64::try_from(entries.len()).unwrap_or(u64::MAX));
    }
}
fn session_info_from_summary(
    id: &str,
    path: &Path,
    summary: &SessionSummary,
    file_created_at: Option<chrono::DateTime<chrono::Utc>>,
    file_updated_at: Option<chrono::DateTime<chrono::Utc>>,
) -> Result<SessionInfo> {
    let header = &summary.header;
    if header.id != id {
        return Err(MimirError::Config(format!(
            "Session transcript header id '{}' does not match session id '{id}'",
            header.id
        )));
    }

    let active_path = active_summary_path(summary)?;
    let projected = projected_summary_entries(&active_path);
    let header_created_at = parse_timestamp(&header.timestamp);
    let created_at = header_created_at
        .or(file_created_at)
        .unwrap_or_else(chrono::Utc::now);
    let latest_entry_at = active_path
        .iter()
        .filter_map(|entry| parse_timestamp(&entry.timestamp))
        .max();
    let updated_at = latest_entry_at
        .or(header_created_at)
        .or(file_updated_at)
        .unwrap_or(created_at);
    let title = projected
        .iter()
        .find_map(|projection| projection.user_title())
        .or_else(|| {
            active_path
                .iter()
                .rev()
                .filter_map(|entry| entry.projection.as_ref())
                .find_map(SessionSummaryProjection::user_title)
        })
        .unwrap_or_else(|| "Untitled session".to_string());
    let model = projected
        .iter()
        .filter_map(|projection| projection.model())
        .next_back();
    let last_request_tokens =
        active_path
            .iter()
            .rev()
            .find_map(|entry| match entry.projection.as_ref()? {
                SessionSummaryProjection::Message(message) => message.last_request_tokens,
                _ => None,
            });
    let cwd = (!header.cwd.trim().is_empty()).then(|| PathBuf::from(header.cwd.trim()));

    Ok(SessionInfo {
        id: id.to_string(),
        path: Some(path.to_path_buf()),
        cwd,
        created_at,
        updated_at,
        title,
        message_count: projected.len(),
        model,
        last_request_tokens,
    })
}

async fn project_session_from_summary_file(
    session_id: &str,
    file: tokio::fs::File,
    requested_leaf: SessionLeafTarget,
    summary: SessionSummary,
) -> Result<Arc<SessionProjectionSnapshot>> {
    let path_index = SessionPathIndex::new(&summary.entries)?;
    let active_path = path_index.active_path_entries(&summary.entries, &requested_leaf)?;
    let active_leaf =
        SessionLeafTarget::from_path(active_path.last().map(|entry| entry.id.as_str()));
    let needed_ids = projection_hydration_ids(&active_path);
    let hydrated_entries = hydrate_summary_entries(file, &needed_ids).await?;
    let hydrated_path = hydrated_entries.iter().collect::<Vec<_>>();
    Ok(Arc::new(SessionProjectionSnapshot::from_active_path(
        session_id.to_string(),
        summary.generation,
        active_leaf,
        &hydrated_path,
        summary.totals,
    )))
}

#[derive(Default)]
struct SessionSummaryParser {
    header: Option<SessionHeader>,
    entries: Vec<SessionSummaryEntry>,
    active_leaf: Option<SessionSummaryActiveLeaf>,
    validator: CanonicalEntryValidator,
    non_empty_line_count: usize,
    generation: u64,
    totals: SessionTotals,
}

type SessionSummaryParts = (
    SessionHeader,
    Vec<SessionSummaryEntry>,
    Option<SessionSummaryActiveLeaf>,
    u64,
    SessionTotals,
);

impl SessionSummaryParser {
    fn push_line(&mut self, line_number: usize, line: &str) -> Result<()> {
        if line.trim().is_empty() {
            return Ok(());
        }
        self.non_empty_line_count = self.non_empty_line_count.saturating_add(1);
        if self.non_empty_line_count == 1 {
            self.header = Some(parse_session_header_line(line, line_number)?);
            return Ok(());
        }

        let entry = parse_session_entry_line(line, line_number)?;
        self.validator.push(&entry)?;
        self.generation = self.generation.saturating_add(1);
        self.push_entry(&entry);
        Ok(())
    }

    fn push_entry(&mut self, entry: &SessionEntry) {
        self.totals.push(entry);
        let id = entry.id().to_string();
        let parent_id = entry.parent_id().map(ToString::to_string);
        let timestamp = entry.timestamp().to_string();
        match entry.payload() {
            SessionEntryPayload::ActiveLeaf(target_leaf_id) => {
                self.push_active_leaf(target_leaf_id.clone());
            }
            SessionEntryPayload::Message(message) => {
                self.push_message(id, parent_id, timestamp, message);
            }
            SessionEntryPayload::Compaction(_) => self.entries.push(SessionSummaryEntry {
                id,
                parent_id,
                timestamp,
                kind: SessionSummaryEntryKind::Compaction,
                projection: Some(SessionSummaryProjection::Compaction),
            }),

            SessionEntryPayload::CompactionMeasurement(_) => self.push_non_projected(
                id,
                parent_id,
                timestamp,
                SessionSummaryEntryKind::CompactionMeasurement,
            ),
            SessionEntryPayload::BranchState(_) => self.push_non_projected(
                id,
                parent_id,
                timestamp,
                SessionSummaryEntryKind::BranchState,
            ),

            SessionEntryPayload::BranchSummary(_) => self.entries.push(SessionSummaryEntry {
                id,
                parent_id,
                timestamp,
                kind: SessionSummaryEntryKind::BranchSummary,
                projection: Some(SessionSummaryProjection::UserSummary),
            }),
            SessionEntryPayload::PromptCommand(_) => self.push_non_projected(
                id,
                parent_id,
                timestamp,
                SessionSummaryEntryKind::PromptCommand,
            ),
            SessionEntryPayload::FileContext(_) => self.push_non_projected(
                id,
                parent_id,
                timestamp,
                SessionSummaryEntryKind::FileContext,
            ),
            SessionEntryPayload::Mode(_) => {
                self.push_non_projected(id, parent_id, timestamp, SessionSummaryEntryKind::Mode);
            }
            SessionEntryPayload::ToolStarted(_) | SessionEntryPayload::ToolFinished(_) => self
                .push_non_projected(
                    id,
                    parent_id,
                    timestamp,
                    SessionSummaryEntryKind::ToolActivity,
                ),
            SessionEntryPayload::RunLifecycle(_) => self.push_non_projected(
                id,
                parent_id,
                timestamp,
                SessionSummaryEntryKind::RunLifecycle,
            ),
            SessionEntryPayload::PlanLifecycle(_) => self.push_non_projected(
                id,
                parent_id,
                timestamp,
                SessionSummaryEntryKind::PlanLifecycle,
            ),

            SessionEntryPayload::GoalChange(_) => self.push_non_projected(
                id,
                parent_id,
                timestamp,
                SessionSummaryEntryKind::GoalChange,
            ),

            SessionEntryPayload::PluginSnapshot(_) => self.push_non_projected(
                id,
                parent_id,
                timestamp,
                SessionSummaryEntryKind::PluginSnapshot,
            ),
        }
    }
    fn push_active_leaf(&mut self, target_leaf_id: Option<String>) {
        self.active_leaf = Some(SessionSummaryActiveLeaf {
            entry_count: self.entries.len(),
            target: SessionLeafTarget::from_owned(target_leaf_id),
        });
    }

    fn push_message(
        &mut self,
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        message: &Message,
    ) {
        let role = message.role();
        let title = (role == Role::User)
            .then(|| crate::session_tree::summary::session_title(message))
            .flatten();
        let model = match message {
            Message::Assistant(message) => summary_optional_string(message.model.as_deref()),
            _ => None,
        };
        let last_request_tokens = match message {
            Message::Assistant(message) => message
                .request_token_anchor
                .as_ref()
                .map(|anchor| anchor.confirmed_prompt_tokens),
            _ => None,
        };
        self.entries.push(SessionSummaryEntry {
            id,
            parent_id,
            timestamp,
            kind: SessionSummaryEntryKind::Message,
            projection: Some(SessionSummaryProjection::Message(SessionSummaryMessage {
                role,
                title,
                model,
                last_request_tokens,
            })),
        });
    }

    fn push_non_projected(
        &mut self,
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        kind: SessionSummaryEntryKind,
    ) {
        self.entries.push(SessionSummaryEntry {
            id,
            parent_id,
            timestamp,
            kind,
            projection: None,
        });
    }

    fn finish(self) -> Result<SessionSummaryParts> {
        if self.non_empty_line_count == 0 {
            return Err(MimirError::Config(
                "Session transcript is empty".to_string(),
            ));
        }
        let header = self.header.ok_or_else(|| {
            MimirError::Config("Session transcript entries require a session header".to_string())
        })?;
        Ok((
            header,
            self.entries,
            self.active_leaf,
            self.generation,
            self.totals,
        ))
    }
}

fn summary_optional_string(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(ToString::to_string)
}

fn active_summary_path(summary: &SessionSummary) -> Result<Vec<&SessionSummaryEntry>> {
    let target = active_summary_target(&summary.entries, summary.active_leaf.as_ref())?;
    SessionPathIndex::new(&summary.entries)?.active_path_entries(&summary.entries, &target)
}

fn active_summary_target(
    entries: &[SessionSummaryEntry],
    active_leaf: Option<&SessionSummaryActiveLeaf>,
) -> Result<SessionLeafTarget> {
    let Some(active_leaf) = active_leaf else {
        return Ok(SessionLeafTarget::from_owned(resolved_entry_id(
            entries,
            &SessionLeafTarget::Default,
        )));
    };
    let prefix = entries.get(..active_leaf.entry_count).unwrap_or(entries);
    let selected_leaf = resolved_entry_id(prefix, &active_leaf.target);
    if let Some(id) = &selected_leaf
        && !prefix.iter().any(|entry| entry.id == *id)
    {
        return Err(MimirError::Config(format!(
            "Active leaf references unknown or later targetLeafId '{id}'"
        )));
    }
    let selected_target = SessionLeafTarget::from_owned(selected_leaf);
    Ok(
        latest_descendant(entries, active_leaf.entry_count, &selected_target)
            .map(SessionLeafTarget::Entry)
            .unwrap_or(selected_target),
    )
}

fn summary_path_for_target<'a>(
    entries: &'a [SessionSummaryEntry],
    path_index: &SessionPathIndex<&str>,
    target: &SessionLeafTarget,
) -> Result<Vec<&'a SessionSummaryEntry>> {
    path_index.active_path_entries(entries, target)
}

struct SessionSummaryAppendContext<'a> {
    entries: &'a [SessionSummaryEntry],
    path_index: &'a SessionPathIndex<&'a str>,
}

impl SessionAppendContext for SessionSummaryAppendContext<'_> {
    fn default_leaf_id(&self) -> Option<String> {
        resolved_entry_id(self.entries, &SessionLeafTarget::Default)
    }

    fn resolved_entry_id(&self, target: &SessionLeafTarget) -> Option<String> {
        resolved_entry_id(self.entries, target)
    }

    fn compaction_boundary_ids(&self, target: &SessionLeafTarget) -> Result<HashSet<String>> {
        Ok(
            summary_path_for_target(self.entries, self.path_index, target)?
                .into_iter()
                .filter(|entry| summary_entry_can_start_compaction_boundary(entry))
                .map(|entry| entry.id.clone())
                .collect(),
        )
    }

    fn compaction_ids(&self, target: &SessionLeafTarget) -> Result<HashSet<String>> {
        Ok(
            summary_path_for_target(self.entries, self.path_index, target)?
                .into_iter()
                .filter(|entry| entry.kind == SessionSummaryEntryKind::Compaction)
                .map(|entry| entry.id.clone())
                .collect(),
        )
    }

    fn validate_leaf_target(&self, target: &SessionLeafTarget) -> Result<()> {
        summary_path_for_target(self.entries, self.path_index, target).map(|_| ())
    }
}

fn summary_entry_can_start_compaction_boundary(entry: &SessionSummaryEntry) -> bool {
    matches!(
        entry.kind,
        SessionSummaryEntryKind::Message | SessionSummaryEntryKind::BranchSummary
    )
}

fn projection_hydration_ids(path: &[&SessionSummaryEntry]) -> HashSet<String> {
    path.iter().map(|entry| entry.id.clone()).collect()
}

fn projected_summary_entries<'a>(
    path: &'a [&'a SessionSummaryEntry],
) -> Vec<&'a SessionSummaryProjection> {
    let Some((compaction_index, compaction)) =
        path.iter().enumerate().rev().find_map(|(index, entry)| {
            match entry.projection.as_ref()? {
                projection @ SessionSummaryProjection::Compaction => Some((index, projection)),
                SessionSummaryProjection::Message(_) | SessionSummaryProjection::UserSummary => {
                    None
                }
            }
        })
    else {
        return path
            .iter()
            .filter_map(|entry| entry.projection.as_ref())
            .collect();
    };

    let mut projected = vec![compaction];
    projected.extend(
        path[compaction_index.saturating_add(1)..]
            .iter()
            .filter_map(|entry| entry.projection.as_ref())
            .filter(|projection| !matches!(projection, SessionSummaryProjection::Compaction)),
    );
    projected
}

impl SessionSummaryProjection {
    fn user_title(&self) -> Option<String> {
        match self {
            Self::Message(message) => (message.role == Role::User)
                .then(|| message.title.clone())
                .flatten(),
            Self::UserSummary | Self::Compaction { .. } => None,
        }
    }

    fn model(&self) -> Option<String> {
        match self {
            Self::Message(message) => message.model.clone(),
            Self::UserSummary | Self::Compaction { .. } => None,
        }
    }
}

#[derive(Deserialize)]
struct SessionEntryEnvelope<'a> {
    #[serde(rename = "type", borrow)]
    entry_type: &'a str,
    #[serde(default, borrow)]
    id: Option<&'a str>,
}

async fn hydrate_summary_entries(
    file: tokio::fs::File,
    needed_ids: &HashSet<String>,
) -> Result<Vec<SessionEntry>> {
    if needed_ids.is_empty() {
        return Ok(Vec::new());
    }

    let file = file.into_std().await;
    let needed_ids = needed_ids.clone();
    tokio::task::spawn_blocking(move || {
        use std::io::BufRead as _;
        let mut entries = Vec::with_capacity(needed_ids.len());
        let mut seen = HashSet::with_capacity(needed_ids.len());
        let mut lines = std::io::BufReader::new(file).lines().enumerate().peekable();
        while let Some((index, line)) = lines.next() {
            let line_number = index + 1;
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let envelope: SessionEntryEnvelope<'_> = match serde_json::from_str(&line) {
                Ok(envelope) => envelope,
                // The summary scan already skipped a torn last line.
                Err(_) if lines.peek().is_none() && crate::session_tree::is_torn(&line) => break,
                Err(source) => {
                    return Err(MimirError::Config(format!(
                        "Session transcript line {line_number} has an invalid entry envelope: {source}"
                    )));
                }
            };
            if envelope.entry_type == "session" {
                continue;
            }
            let Some(id) = envelope.id else {
                continue;
            };
            if !needed_ids.contains(id) {
                continue;
            }
            entries.push(parse_session_entry_line(&line, line_number)?);
            seen.insert(id.to_string());
        }

        if seen.len() != needed_ids.len() {
            let missing = needed_ids
                .iter()
                .find(|id| !seen.contains(*id))
                .map_or("<unknown>", String::as_str);
            return Err(MimirError::Config(format!(
                "Session projection references missing entry '{missing}'"
            )));
        }
        Ok(entries)
    })
    .await
    .map_err(|error| MimirError::Config(format!("Session hydration task failed: {error}")))?
}

fn validate_header_identity(header: &SessionHeader, session_id: &str, cwd: &str) -> Result<()> {
    validate_summary_header_session_id(header, session_id)?;
    if Path::new(&header.cwd) != Path::new(cwd) {
        return Err(MimirError::Config(format!(
            "Session '{session_id}' header cwd '{}' does not match requested cwd '{}'",
            header.cwd, cwd
        )));
    }
    Ok(())
}

fn validate_session_info_cwd(info: &SessionInfo, cwd: &str) -> Result<()> {
    if info.cwd.as_deref() == Some(Path::new(cwd)) {
        return Ok(());
    }
    Err(MimirError::Config(format!(
        "Session '{}' header cwd does not match requested cwd '{}'",
        info.id, cwd
    )))
}

fn validate_summary_header_session_id(header: &SessionHeader, session_id: &str) -> Result<()> {
    if header.id == session_id {
        return Ok(());
    }

    Err(MimirError::Config(format!(
        "Session transcript header id '{}' does not match session id '{session_id}'",
        header.id
    )))
}

fn validate_transcript_header_identity(
    transcript: &SessionTranscript,
    session_id: &str,
    cwd: &str,
) -> Result<()> {
    let Some(header) = transcript.header.as_ref() else {
        return Ok(());
    };
    validate_header_identity(header, session_id, cwd)
}

fn checkpoint_error(
    appended_messages: usize,
    appended_file_contexts: usize,
    source: MimirError,
) -> SessionCheckpointError {
    SessionCheckpointError {
        appended_messages,
        appended_file_contexts,
        source,
    }
}

fn validate_file_context_record(context: &SessionFileContextRecord) -> Result<()> {
    if context.path.trim().is_empty() {
        return Err(MimirError::Config(
            "File context path cannot be empty".to_string(),
        ));
    }
    if context.content_fingerprint.trim().is_empty() {
        return Err(MimirError::Config(
            "File context content fingerprint cannot be empty".to_string(),
        ));
    }
    if context.observed_at.trim().is_empty() {
        return Err(MimirError::Config(
            "File context observed timestamp cannot be empty".to_string(),
        ));
    }
    Ok(())
}
