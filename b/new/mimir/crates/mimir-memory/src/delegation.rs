// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::HashMap,
    fs::{File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{Arc, OnceLock, Weak},
};

use mimir_types::{DelegationAttemptRecord, MimirError, Result, SubagentRunStatus};
use parking_lot::Mutex;

use fs2::FileExt;

const MIN_SUPERSEDED_ROWS: usize = 64;
const COMPACTION_REDUNDANCY_DIVISOR: usize = 4;

type AttemptKey = (String, u32);

type SharedJournalState = Arc<Mutex<JournalState>>;

static JOURNAL_STATES: OnceLock<Mutex<HashMap<PathBuf, Weak<Mutex<JournalState>>>>> =
    OnceLock::new();

#[derive(Debug, Clone)]
pub struct DelegationStore {
    path: PathBuf,
    state: Arc<Mutex<JournalState>>,

    #[cfg(test)]
    compaction_fault: Arc<Mutex<Option<TestCompactionFault>>>,
}

#[derive(Debug, Default)]
struct JournalState {
    loaded: bool,
    deleted: bool,
    revision: u64,
    physical_rows: usize,
    order: Vec<AttemptKey>,
    latest: HashMap<AttemptKey, DelegationAttemptRecord>,
}

struct JournalFileLock {
    file: File,
    revision: u64,
}

impl JournalFileLock {
    fn acquire(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(lock_path(path))?;
        FileExt::lock_exclusive(&file)?;
        let mut contents = String::new();
        file.read_to_string(&mut contents)?;
        let revision = if contents.trim().is_empty() {
            0
        } else {
            contents.trim().parse::<u64>().map_err(|error| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid delegation lock revision: {error}"),
                )
            })?
        };
        Ok(Self { file, revision })
    }

    const fn revision(&self) -> u64 {
        self.revision
    }

    fn advance(&mut self) -> Result<u64> {
        let revision = self
            .revision
            .checked_add(1)
            .ok_or_else(|| io::Error::other("delegation lock revision exhausted"))?;
        self.file.set_len(0)?;
        self.file.seek(SeekFrom::Start(0))?;
        writeln!(self.file, "{revision}")?;
        self.file.flush()?;
        self.file.sync_all()?;
        self.revision = revision;
        Ok(revision)
    }
}

#[cfg(test)]
#[derive(Debug, Clone, Copy)]
enum TestCompactionFault {
    Replace,
    ParentSync,
}

impl DelegationStore {
    pub fn new(root: impl AsRef<Path>, parent_session_id: &str) -> Result<Self> {
        crate::validate_session_id(parent_session_id)?;
        let path = root.as_ref().join(format!("{parent_session_id}.jsonl"));
        Ok(Self {
            state: shared_journal_state(&path),

            #[cfg(test)]
            compaction_fault: Arc::new(Mutex::new(None)),
            path,
        })
    }

    /// Appends a monotonic complete snapshot for one immutable attempt.
    pub async fn append(&self, record: &DelegationAttemptRecord) -> Result<()> {
        let store = self.clone();
        let record = record.clone();
        tokio::task::spawn_blocking(move || store.append_blocking(record))
            .await
            .map_err(|error| {
                MimirError::Config(format!("Delegation journal task failed: {error}"))
            })?
    }

    /// Loads the latest monotonic snapshot for each attempt in first-seen order.
    pub fn load(&self) -> Result<Vec<DelegationAttemptRecord>> {
        let mut state = self.state.lock();
        if state.deleted {
            return Ok(Vec::new());
        }
        let mut file_lock = JournalFileLock::acquire(&self.path)?;
        self.synchronize(&mut state, file_lock.revision())?;
        if should_compact(&state)
            && let Ok(revision) = file_lock.advance()
            && self.compact(&mut state).is_ok()
        {
            state.revision = revision;
        }
        Ok(state
            .order
            .iter()
            .filter_map(|key| state.latest.get(key).cloned())
            .collect())
    }

    pub async fn delete(&self) -> Result<bool> {
        let store = self.clone();
        tokio::task::spawn_blocking(move || store.delete_blocking())
            .await
            .map_err(|error| {
                MimirError::Config(format!("Delegation journal task failed: {error}"))
            })?
    }

    fn append_blocking(&self, record: DelegationAttemptRecord) -> Result<()> {
        let mut state = self.state.lock();
        if state.deleted {
            return Ok(());
        }
        let mut file_lock = JournalFileLock::acquire(&self.path)?;
        self.synchronize(&mut state, file_lock.revision())?;
        let key = attempt_key(&record);
        if state
            .latest
            .get(&key)
            .is_some_and(|current| !accepts_update(current.status, record.status))
        {
            return Ok(());
        }

        let revision = file_lock.advance()?;
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        let mut line = serde_json::to_vec(&record)?;
        line.push(b'\n');
        file.write_all(&line)?;

        state.revision = revision;
        state.physical_rows = state.physical_rows.saturating_add(1);
        if !state.latest.contains_key(&key) {
            state.order.push(key.clone());
        }
        let terminal = record.status.is_terminal();
        state.latest.insert(key, record);
        if terminal && should_compact(&state) {
            let _ = self.compact(&mut state);
        }
        Ok(())
    }

    fn delete_blocking(&self) -> Result<bool> {
        let mut state = self.state.lock();
        if state.deleted {
            return Ok(false);
        }
        let mut file_lock = JournalFileLock::acquire(&self.path)?;
        let revision = file_lock.advance()?;
        let journal_deleted = remove_file_if_present(&self.path)?;
        let temporary_deleted = remove_file_if_present(&self.compaction_path())?;
        *state = JournalState {
            loaded: true,
            deleted: true,
            revision,
            ..JournalState::default()
        };
        Ok(journal_deleted || temporary_deleted)
    }

    fn synchronize(&self, state: &mut JournalState, revision: u64) -> Result<()> {
        if state.deleted || state.loaded && state.revision == revision {
            return Ok(());
        }
        let mut loaded = JournalState {
            loaded: true,
            revision,
            ..JournalState::default()
        };
        let contents = match std::fs::read_to_string(&self.path) {
            Ok(contents) => contents,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                *state = loaded;
                return Ok(());
            }
            Err(error) => return Err(error.into()),
        };
        for line in contents.lines().filter(|line| !line.trim().is_empty()) {
            loaded.physical_rows = loaded.physical_rows.saturating_add(1);
            let record = serde_json::from_str::<DelegationAttemptRecord>(line)?;
            let key = attempt_key(&record);
            if !loaded.latest.contains_key(&key) {
                loaded.order.push(key.clone());
            }
            if loaded
                .latest
                .get(&key)
                .is_none_or(|current| accepts_update(current.status, record.status))
            {
                loaded.latest.insert(key, record);
            }
        }
        *state = loaded;
        Ok(())
    }

    fn compact(&self, state: &mut JournalState) -> Result<()> {
        let parent = self.path.parent().unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent)?;
        let temp_path = self.compaction_path();
        match std::fs::remove_file(&temp_path) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }

        let commit = (|| -> Result<()> {
            let mut temp = io::BufWriter::new(
                OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&temp_path)?,
            );
            for key in &state.order {
                if let Some(record) = state.latest.get(key) {
                    serde_json::to_writer(&mut temp, record)?;
                    temp.write_all(b"\n")?;
                }
            }
            temp.into_inner()
                .map_err(io::IntoInnerError::into_error)?
                .sync_all()?;
            #[cfg(test)]
            self.fail_compaction_if_requested(TestCompactionFault::Replace)?;
            crate::atomic_file::replace(&temp_path, &self.path)?;
            #[cfg(test)]
            self.fail_compaction_if_requested(TestCompactionFault::ParentSync)?;
            crate::atomic_file::sync_parent(parent)?;
            state.physical_rows = state.latest.len();
            Ok(())
        })();
        if commit.is_err() {
            let _ = std::fs::remove_file(temp_path);
        }
        commit
    }

    fn compaction_path(&self) -> PathBuf {
        let file_name = self
            .path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("delegation.jsonl");
        self.path
            .with_file_name(format!(".{file_name}.compact.tmp"))
    }

    #[cfg(test)]
    fn fail_compaction_if_requested(&self, fault: TestCompactionFault) -> Result<()> {
        let mut requested = self.compaction_fault.lock();
        if requested.is_some_and(|requested| {
            std::mem::discriminant(&requested) == std::mem::discriminant(&fault)
        }) {
            *requested = None;
            return Err(io::Error::other(format!("injected {fault:?} compaction failure")).into());
        }
        Ok(())
    }
}

fn lock_path(path: &Path) -> PathBuf {
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("delegation.jsonl");
    path.with_file_name(format!(".{file_name}.lock"))
}

fn shared_journal_state(path: &Path) -> SharedJournalState {
    let registry = JOURNAL_STATES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut registry = registry.lock();
    registry.retain(|_, state| state.strong_count() > 0);
    if let Some(state) = registry.get(path).and_then(Weak::upgrade) {
        return state;
    }
    let state = Arc::new(Mutex::new(JournalState::default()));
    registry.insert(path.to_path_buf(), Arc::downgrade(&state));
    state
}

fn remove_file_if_present(path: &Path) -> Result<bool> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

fn attempt_key(record: &DelegationAttemptRecord) -> AttemptKey {
    (record.assignment_id.clone(), record.attempt)
}

fn accepts_update(current: SubagentRunStatus, incoming: SubagentRunStatus) -> bool {
    !current.is_terminal() && status_rank(incoming) >= status_rank(current)
}

const fn status_rank(status: SubagentRunStatus) -> u8 {
    match status {
        SubagentRunStatus::Queued => 0,
        SubagentRunStatus::Running => 1,
        SubagentRunStatus::Completed
        | SubagentRunStatus::Failed
        | SubagentRunStatus::Deadline
        | SubagentRunStatus::Stopped
        | SubagentRunStatus::Interrupted => 2,
    }
}

fn should_compact(state: &JournalState) -> bool {
    let redundant = state.physical_rows.saturating_sub(state.latest.len());
    redundant >= MIN_SUPERSEDED_ROWS
        && redundant.saturating_mul(COMPACTION_REDUNDANCY_DIVISOR) >= state.physical_rows
}
