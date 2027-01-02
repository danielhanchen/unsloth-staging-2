// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileContextRecord {
    pub path: PathBuf,
    pub content_fingerprint: String,
    pub source: FileContextSource,
    pub observed_at: String,
    pub requires_reread: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileContextSource {
    ReadTool,
    MimirEdited,
    UserEdited,
    FileMentioned,
}

/// An observation fingerprints the whole file, not the lines the agent was shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ObservedContent {
    Unseen,
    Stale,
    Current,
}

#[derive(Clone, Default)]
pub struct FileContextStore {
    inner: Arc<FileContextStoreInner>,
}

#[derive(Default)]
struct FileContextStoreInner {
    contexts: dashmap::DashMap<String, FileContextRecord>,
    pending: parking_lot::Mutex<Vec<FileContextRecord>>,
    mimir_writes: parking_lot::Mutex<HashMap<String, usize>>,
}

pub struct MimirFileWriteGuard {
    inner: Arc<FileContextStoreInner>,
    key: String,
}

impl FileContextStore {
    /// Marks an in-flight Mimir write so watcher events do not stale the editing session.
    #[must_use]
    pub fn begin_mimir_write(&self, path: &Path) -> MimirFileWriteGuard {
        let path = canonical_runtime_path(path);
        let key = file_context_key(&path);
        *self
            .inner
            .mimir_writes
            .lock()
            .entry(key.clone())
            .or_default() += 1;
        MimirFileWriteGuard {
            inner: Arc::clone(&self.inner),
            key,
        }
    }

    pub fn record_content(&self, path: &Path, content: &str, source: FileContextSource) {
        self.record_fingerprint(path, sha256_hex(content.as_bytes()), source, false);
    }

    pub fn record_fingerprint(
        &self,
        path: &Path,
        content_fingerprint: String,
        source: FileContextSource,
        requires_reread: bool,
    ) {
        if content_fingerprint.trim().is_empty() {
            return;
        }
        let path = canonical_runtime_path(path);
        let record = FileContextRecord {
            path,
            content_fingerprint,
            source,
            observed_at: timestamp(),
            requires_reread,
        };
        self.record(record, true);
    }

    pub(crate) fn observed(&self, path: &Path, content_fingerprint: &str) -> ObservedContent {
        let key = file_context_key(&canonical_runtime_path(path));
        match self.inner.contexts.get(&key) {
            None => ObservedContent::Unseen,
            Some(record)
                if !record.requires_reread && record.content_fingerprint == content_fingerprint =>
            {
                ObservedContent::Current
            }
            Some(_) => ObservedContent::Stale,
        }
    }

    /// Replaces restored file context without marking it pending.
    pub fn restore(&self, records: impl IntoIterator<Item = FileContextRecord>) {
        self.inner.contexts.clear();
        self.inner.pending.lock().clear();

        for mut record in records {
            record.path = canonical_runtime_path(&record.path);
            self.record(record, false);
        }
    }

    pub fn refresh_stale_files(&self) -> Vec<PathBuf> {
        let keys = self
            .inner
            .contexts
            .iter()
            .map(|entry| entry.key().clone())
            .collect::<Vec<_>>();
        keys.into_iter()
            .filter_map(|key| self.inner.mark_stale_if_changed(&key))
            .collect()
    }

    /// Leaves out files that are gone: they can't be read again. One that comes back counts again.
    #[must_use]
    pub fn stale_paths(&self) -> Vec<PathBuf> {
        let _ = self.refresh_stale_files();
        let mut paths = self
            .inner
            .contexts
            .iter()
            .filter(|entry| entry.value().requires_reread && !is_gone(&entry.value().path))
            .map(|entry| entry.value().path.clone())
            .collect::<Vec<_>>();
        paths.sort();
        paths.dedup();
        paths
    }

    #[must_use]
    pub fn snapshot(&self) -> Vec<FileContextRecord> {
        let mut records = self
            .inner
            .contexts
            .iter()
            .map(|entry| entry.value().clone())
            .collect::<Vec<_>>();
        records.sort_by(|left, right| left.path.cmp(&right.path));
        records
    }

    #[must_use]
    pub fn drain_pending(&self) -> Vec<FileContextRecord> {
        std::mem::take(&mut *self.inner.pending.lock())
    }

    /// Requeues records that were drained but not persisted.
    pub fn requeue_pending_front(&self, mut records: Vec<FileContextRecord>) {
        if records.is_empty() {
            return;
        }
        let mut pending = self.inner.pending.lock();
        records.append(&mut pending);
        *pending = records;
    }

    fn record(&self, record: FileContextRecord, pending: bool) {
        let key = file_context_key(&record.path);
        if pending
            && self
                .inner
                .contexts
                .get(&key)
                .is_some_and(|current| same_observation(current.value(), &record))
        {
            return;
        }

        if pending {
            self.inner.pending.lock().push(record.clone());
        }
        self.inner.contexts.insert(key, record);
    }
}

impl FileContextStoreInner {
    fn mark_stale_if_changed(&self, key: &str) -> Option<PathBuf> {
        let mut tracked = self.contexts.get_mut(key)?;
        if tracked.requires_reread || self.mimir_writes.lock().contains_key(key) {
            return None;
        }

        let current_fingerprint = match std::fs::read(&tracked.path) {
            Ok(current) => sha256_hex(&current),
            Err(_) => unreadable_fingerprint(&tracked.path),
        };
        if current_fingerprint == tracked.content_fingerprint {
            return None;
        }

        tracked.content_fingerprint = current_fingerprint;
        tracked.source = FileContextSource::UserEdited;
        tracked.observed_at = timestamp();
        tracked.requires_reread = true;
        let record = tracked.clone();
        let path = record.path.clone();
        self.pending.lock().push(record);
        Some(path)
    }
}

impl Drop for MimirFileWriteGuard {
    fn drop(&mut self) {
        let mut writes = self.inner.mimir_writes.lock();
        if let Some(count) = writes.get_mut(&self.key) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                writes.remove(&self.key);
            }
        }
    }
}

fn is_gone(path: &Path) -> bool {
    use std::io::ErrorKind::{NotADirectory, NotFound};
    match std::fs::metadata(path) {
        Ok(metadata) => metadata.is_dir(),
        Err(error) => matches!(error.kind(), NotFound | NotADirectory),
    }
}

fn canonical_runtime_path(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
}

fn file_context_key(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

fn same_observation(left: &FileContextRecord, right: &FileContextRecord) -> bool {
    left.path == right.path
        && left.content_fingerprint == right.content_fingerprint
        && left.source == right.source
        && left.requires_reread == right.requires_reread
}

#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut text = String::with_capacity(64);
    for byte in digest {
        let _ = write!(text, "{byte:02x}");
    }
    text
}

fn unreadable_fingerprint(path: &Path) -> String {
    sha256_hex(format!("unreadable:{}", path.display()).as_bytes())
}

fn timestamp() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_deleted_file_is_stale_only_once_it_is_back() {
        let temp = tempfile::tempdir().unwrap();
        let folder = temp.path().join("folder");
        let path = folder.join("tmp_test.py");
        std::fs::create_dir(&folder).unwrap();
        std::fs::write(&path, "one").unwrap();
        let store = FileContextStore::default();
        store.record_content(&path, "one", FileContextSource::ReadTool);
        assert!(store.stale_paths().is_empty());

        std::fs::write(&path, "two").unwrap();
        assert_eq!(store.stale_paths().len(), 1);

        std::fs::remove_dir_all(&folder).unwrap();
        assert!(store.stale_paths().is_empty());
        let resumed = FileContextStore::default();
        resumed.restore(store.snapshot());
        assert!(resumed.stale_paths().is_empty());
        std::fs::write(&folder, "a file in place of the folder").unwrap();
        assert!(store.stale_paths().is_empty());

        std::fs::remove_file(&folder).unwrap();
        std::fs::create_dir(&folder).unwrap();
        std::fs::write(&path, "three").unwrap();
        assert_eq!(store.stale_paths().len(), 1);
        assert_eq!(resumed.stale_paths().len(), 1);
    }
}
