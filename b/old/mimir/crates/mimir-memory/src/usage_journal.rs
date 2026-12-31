// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    fs::{File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use chrono::{DateTime, NaiveDate, TimeZone, Utc};
use fs2::FileExt;
use mimir_types::{MimirError, Result, Usage, metrics};
use serde::{Deserialize, Serialize};

use tokio_util::sync::CancellationToken;

mod aggregation;
mod projection;

pub use aggregation::aggregate_usage;
use aggregation::{QueryAccumulator, SnapshotAccumulator};

#[derive(Debug, Clone)]
pub struct UsageJournal {
    path: PathBuf,
    #[cfg(test)]
    query_lock_contended: std::sync::Arc<tokio::sync::Notify>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct UsageRecord {
    pub id: String,
    pub completed_at: DateTime<Utc>,
    pub root_session_id: String,
    pub session_id: String,
    pub provider: String,
    pub model: String,
    pub source: UsageSource,
    pub usage: Usage,
}

impl UsageRecord {
    #[must_use]
    pub fn new(
        completed_at: DateTime<Utc>,
        root_session_id: impl Into<String>,
        session_id: impl Into<String>,
        provider: impl Into<String>,
        model: impl Into<String>,
        source: UsageSource,
        usage: Usage,
    ) -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            completed_at,
            root_session_id: root_session_id.into(),
            session_id: session_id.into(),
            provider: provider.into(),
            model: model.into(),
            source,
            usage,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum UsageSource {
    Main,
    Retry,
    /// Keeps journal rows written under the review's former name readable.
    #[serde(alias = "verifier")]
    GoalReview,
    Compaction,
    BranchSummary,
}

impl UsageSource {
    #[must_use]
    pub const fn is_conversation(self) -> bool {
        matches!(self, Self::Main | Self::Retry)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UsageSnapshot {
    pub overview: UsagePeriods,
    pub models: Vec<ModelUsage>,

    pub activity: Vec<DailyUsage>,
    pub session_activity: Vec<DailyUsage>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UsagePeriods {
    pub overall: UsageTotals,
    pub session: UsageTotals,
    pub week: UsageTotals,
    pub month: UsageTotals,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UsageTotals {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_read_reported_requests: u64,
    pub cache_reported_input_tokens: u64,
    pub cache_write_tokens: u64,
    pub requests: u64,
    pub sessions: u64,
    pub active_days: u64,
    /// Main and retry turns; auxiliary calls rarely hit the cache and would dilute its ratio.
    pub conversation: CacheTotals,
}

impl UsageTotals {
    #[must_use]
    pub const fn cache(&self) -> CacheTotals {
        CacheTotals {
            requests: self.requests,
            cache_read_tokens: self.cache_read_tokens,
            cache_read_reported_requests: self.cache_read_reported_requests,
            cache_reported_input_tokens: self.cache_reported_input_tokens,
        }
    }

    #[must_use]
    pub const fn auxiliary(&self) -> CacheTotals {
        CacheTotals {
            requests: self.requests.saturating_sub(self.conversation.requests),
            cache_read_tokens: self
                .cache_read_tokens
                .saturating_sub(self.conversation.cache_read_tokens),
            cache_read_reported_requests: self
                .cache_read_reported_requests
                .saturating_sub(self.conversation.cache_read_reported_requests),
            cache_reported_input_tokens: self
                .cache_reported_input_tokens
                .saturating_sub(self.conversation.cache_reported_input_tokens),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheTotals {
    pub requests: u64,
    pub cache_read_tokens: u64,
    pub cache_read_reported_requests: u64,
    pub cache_reported_input_tokens: u64,
}

impl CacheTotals {
    fn add(&mut self, other: Self) {
        self.requests = self.requests.saturating_add(other.requests);
        self.cache_read_tokens = self
            .cache_read_tokens
            .saturating_add(other.cache_read_tokens);
        self.cache_read_reported_requests = self
            .cache_read_reported_requests
            .saturating_add(other.cache_read_reported_requests);
        self.cache_reported_input_tokens = self
            .cache_reported_input_tokens
            .saturating_add(other.cache_reported_input_tokens);
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DailyUsage {
    pub date: NaiveDate,
    pub tokens: u64,
    pub requests: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelUsage {
    pub provider: String,
    pub model: String,
    pub periods: UsagePeriods,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UsageQueryScope {
    CurrentRoot,
    Global,
}

/// `start_date = None` requests all-time totals and no daily buckets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsageQuery {
    pub scope: UsageQueryScope,
    pub root_session_id: String,
    pub start_date: Option<NaiveDate>,
    pub end_date: NaiveDate,
    pub as_of: DateTime<Utc>,
    pub timezone_offset_minutes: i16,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UsageQueryModel {
    pub provider: String,
    pub model: String,
    pub totals: UsageTotals,
}

/// Never includes request IDs, paths, prompts or session IDs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UsageQueryResult {
    pub totals: UsageTotals,
    pub models: Vec<UsageQueryModel>,
    pub daily: Vec<DailyUsage>,
}

impl UsageJournal {
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            #[cfg(test)]
            query_lock_contended: std::sync::Arc::default(),
        }
    }

    #[must_use]
    pub fn global() -> Self {
        Self::new(global_usage_journal_path())
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub async fn append(&self, record: &UsageRecord) -> Result<()> {
        self.append_all(std::slice::from_ref(record)).await
    }

    pub async fn append_all(&self, records: &[UsageRecord]) -> Result<()> {
        if records.is_empty() {
            return Ok(());
        }
        let journal = self.clone();
        let records = records.to_vec();
        tokio::task::spawn_blocking(move || journal.append_blocking(&records))
            .await
            .map_err(|error| MimirError::Config(format!("Usage journal task failed: {error}")))?
    }

    /// A truncated final row is treated as an interrupted append; a malformed complete row is an error.
    pub async fn load(&self) -> Result<Vec<UsageRecord>> {
        let journal = self.clone();
        let cancellation = CancellationToken::new();
        let guard = cancellation.clone().drop_guard();
        let result = tokio::task::spawn_blocking(move || journal.load_blocking(&cancellation))
            .await
            .map_err(|error| MimirError::Config(format!("Usage journal task failed: {error}")));
        guard.disarm();
        result?
    }

    fn append_blocking(&self, records: &[UsageRecord]) -> Result<()> {
        let mut lines = Vec::new();
        for record in records {
            serde_json::to_writer(&mut lines, record)?;
            lines.push(b'\n');
        }

        let _lock = JournalLock::exclusive(&self.path)?;
        let existed = self.path.exists();
        let mut file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&self.path)?;
        let (append_offset, needs_separator) = inspect_journal_tail(&mut file, &self.path)?;

        if append_offset < file.metadata()?.len() {
            recover_interrupted_tail(
                &mut file,
                &self.path,
                append_offset,
                publish_interrupted_archive,
            )?;
        }
        file.seek(SeekFrom::Start(append_offset))?;
        if needs_separator {
            file.write_all(b"\n")?;
        }
        file.write_all(&lines)?;
        file.flush()?;
        let fsync_started = std::time::Instant::now();
        file.sync_all()?;
        metrics::USAGE_JOURNAL_FSYNCS.increment();
        metrics::USAGE_JOURNAL_FSYNC_MICROS.add_duration(fsync_started.elapsed());
        metrics::USAGE_JOURNAL_APPENDED_BYTES.add(lines.len());
        if !existed
            && let Some(parent) = self
                .path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
        {
            crate::atomic_file::sync_parent(parent)?;
        }
        Ok(())
    }

    fn load_blocking(&self, cancellation: &CancellationToken) -> Result<Vec<UsageRecord>> {
        let mut records = Vec::new();
        self.scan_blocking(cancellation, |row| {
            records.push(row.into_record()?);
            Ok(())
        })?;
        Ok(records)
    }

    fn scan_blocking(
        &self,
        cancellation: &CancellationToken,
        visit: impl FnMut(projection::Row<'_>) -> Result<()>,
    ) -> Result<()> {
        let _lock = JournalLock::shared(
            &self.path,
            cancellation,
            #[cfg(test)]
            &self.query_lock_contended,
        )?;
        projection::scan(&self.path, cancellation, visit)
    }
}
fn inspect_journal_tail(file: &mut File, path: &Path) -> Result<(u64, bool)> {
    const CHUNK_SIZE: u64 = 8 * 1024;

    let len = file.metadata()?.len();
    if len == 0 {
        return Ok((0, false));
    }

    file.seek(SeekFrom::Start(len - 1))?;
    let mut last = [0_u8; 1];
    file.read_exact(&mut last)?;
    if last[0] == b'\n' {
        return Ok((len, false));
    }

    let mut cursor = len;
    let tail_start = loop {
        let start = cursor.saturating_sub(CHUNK_SIZE);
        let size = usize::try_from(cursor - start).unwrap_or(usize::MAX);
        let mut chunk = vec![0_u8; size];
        file.seek(SeekFrom::Start(start))?;
        file.read_exact(&mut chunk)?;
        if let Some(index) = chunk.iter().rposition(|byte| *byte == b'\n') {
            break start + index as u64 + 1;
        }
        if start == 0 {
            break 0;
        }
        cursor = start;
    };

    file.seek(SeekFrom::Start(tail_start))?;
    let mut tail = Vec::new();
    file.read_to_end(&mut tail)?;
    match serde_json::from_slice::<UsageRecord>(&tail) {
        Ok(_) => Ok((len, true)),
        Err(error) if error.is_eof() => Ok((tail_start, false)),
        Err(error) => Err(MimirError::Config(format!(
            "Usage journal '{}' final row is invalid: {error}",
            path.display()
        ))),
    }
}

/// `publish` must make the archive name durable before returning, since truncation follows.
fn recover_interrupted_tail(
    file: &mut File,
    path: &Path,
    offset: u64,
    publish: impl FnOnce(tempfile::NamedTempFile, &Path) -> std::io::Result<()>,
) -> Result<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut archive_path = path.as_os_str().to_os_string();
    archive_path.push(format!(".interrupted-{}", uuid::Uuid::new_v4()));
    let archive_path = PathBuf::from(archive_path);
    let mut archive = tempfile::NamedTempFile::new_in(parent)?;
    file.seek(SeekFrom::Start(offset))?;
    let bytes = std::io::copy(file, &mut archive)?;
    archive.as_file().sync_all()?;
    publish(archive, &archive_path)?;
    file.set_len(offset)?;
    tracing::warn!(bytes, archive = %archive_path.display(),
        "Preserved interrupted usage append before recovery");
    Ok(())
}

#[cfg(unix)]
fn publish_interrupted_archive(
    archive: tempfile::NamedTempFile,
    destination: &Path,
) -> std::io::Result<()> {
    archive
        .persist_noclobber(destination)
        .map_err(|error| error.error)?;
    let parent = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    crate::atomic_file::sync_parent(parent)
}

#[cfg(windows)]
fn publish_interrupted_archive(
    archive: tempfile::NamedTempFile,
    destination: &Path,
) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_ATTRIBUTE_NORMAL, MOVEFILE_WRITE_THROUGH, MoveFileExW, SetFileAttributesW,
    };

    // Avoid tempfile's `persist_noclobber`: it uses MoveFileExW without WRITE_THROUGH.
    let source = archive.into_temp_path();
    let source_wide: Vec<_> = source.as_os_str().encode_wide().chain(Some(0)).collect();
    let destination_wide: Vec<_> = destination
        .as_os_str()
        .encode_wide()
        .chain(Some(0))
        .collect();
    // SAFETY: paths are NUL-terminated UTF-16. No REPLACE_EXISTING flag: a name
    // collision must fail, never overwrite another recovery archive.
    let published = unsafe {
        SetFileAttributesW(source_wide.as_ptr(), FILE_ATTRIBUTE_NORMAL) != 0
            && MoveFileExW(
                source_wide.as_ptr(),
                destination_wide.as_ptr(),
                MOVEFILE_WRITE_THROUGH,
            ) != 0
    };
    if published {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(not(any(unix, windows)))]
fn publish_interrupted_archive(
    _archive: tempfile::NamedTempFile,
    _destination: &Path,
) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "Durable interrupted usage archive publication is unsupported on this platform",
    ))
}

#[must_use]
pub fn global_usage_journal_path() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("USERPROFILE").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".mimir")
        .join("agent")
        .join("usage.jsonl")
}

#[derive(Debug, Clone)]
pub struct UsageService {
    journal: UsageJournal,
}

impl UsageService {
    pub const MAX_DAILY_BUCKETS: usize = 365;

    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            journal: UsageJournal::new(path),
        }
    }

    /// Owners must cancel and await this operation before reporting settled recovery.
    pub async fn snapshot<Tz>(
        &self,
        root_session_id: &str,
        now: DateTime<Utc>,
        timezone: &Tz,
        cancellation: CancellationToken,
    ) -> Result<UsageSnapshot>
    where
        Tz: TimeZone + Clone + Send + 'static,
    {
        let journal = self.journal.clone();
        let root = root_session_id.to_owned();
        let timezone = timezone.clone();
        let guard = cancellation.clone().drop_guard();
        let result = tokio::task::spawn_blocking(move || {
            let mut aggregate = SnapshotAccumulator::new(&root, now, &timezone);
            journal.scan_blocking(&cancellation, |row| {
                aggregate.record(&row.fact());
                Ok(())
            })?;
            projection::check_cancelled(&cancellation)?;
            Ok(aggregate.finish())
        })
        .await
        .map_err(|error| MimirError::Config(format!("Usage snapshot task failed: {error}")));
        guard.disarm();
        result?
    }

    pub async fn query(
        &self,
        query: &UsageQuery,
        cancellation: CancellationToken,
    ) -> Result<UsageQueryResult> {
        let journal = self.journal.clone();
        let mut aggregate = QueryAccumulator::new(query.clone())?;
        let guard = cancellation.clone().drop_guard();
        let result = tokio::task::spawn_blocking(move || {
            journal.scan_blocking(&cancellation, |row| {
                aggregate.record(&row.fact());
                Ok(())
            })?;
            projection::check_cancelled(&cancellation)?;
            Ok(aggregate.finish())
        })
        .await
        .map_err(|error| MimirError::Config(format!("Usage query task failed: {error}")));
        guard.disarm();
        result?
    }
}

struct JournalLock {
    file: File,
}

impl JournalLock {
    fn exclusive(path: &Path) -> Result<Self> {
        let file = Self::open(path)?;
        FileExt::lock_exclusive(&file)?;
        Ok(Self { file })
    }

    fn shared(
        path: &Path,
        cancellation: &CancellationToken,
        #[cfg(test)] contended: &tokio::sync::Notify,
    ) -> Result<Self> {
        projection::check_cancelled(cancellation)?;
        let file = Self::open(path)?;
        loop {
            projection::check_cancelled(cancellation)?;
            match FileExt::try_lock_shared(&file) {
                Ok(()) => return Ok(Self { file }),
                Err(error)
                    if error.raw_os_error() == fs2::lock_contended_error().raw_os_error() =>
                {
                    #[cfg(test)]
                    contended.notify_one();
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Err(error) => return Err(error.into()),
            }
        }
    }

    fn open(path: &Path) -> Result<File> {
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            std::fs::create_dir_all(parent)?;
        }
        Ok(OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(lock_path(path))?)
    }
}

impl Drop for JournalLock {
    fn drop(&mut self) {
        let _ = FileExt::unlock(&self.file);
    }
}

fn lock_path(path: &Path) -> PathBuf {
    let mut value = path.as_os_str().to_os_string();
    value.push(".lock");
    value.into()
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "the error adapter consumes the failed operation outcome and is used at owned error conversion boundaries"
)]
fn invalid_line(path: &Path, line_number: usize, error: serde_json::Error) -> MimirError {
    MimirError::Config(format!(
        "Usage journal '{}' line {line_number} is invalid: {error}",
        path.display()
    ))
}
