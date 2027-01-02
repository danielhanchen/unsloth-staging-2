// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{
    ContainedDir, DurableFileStamp, JsonlSessionStore, MimirError, Path, Result, SessionInfo,
    SessionSummary, SessionSummaryEntryKind, TREE_SESSION_VERSION, scan_session_summary_file,
    session_info_from_summary, system_time_to_utc,
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use tokio_util::sync::CancellationToken;

const INDEX_VERSION: u32 = 1;

#[derive(Debug, Serialize, Deserialize)]
struct SummaryRecord {
    version: u32,
    session_version: u8,
    stamp: DurableFileStamp,
    facts: std::result::Result<ListingFacts, String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct ListingFacts {
    pub info: SessionInfo,
    pub has_history: bool,
}

pub(super) fn index_name(id: &str) -> String {
    format!("{id}.summary.json")
}

fn facts(
    id: &str,
    path: &Path,
    summary: &SessionSummary,
    metadata: &std::fs::Metadata,
) -> Result<ListingFacts> {
    Ok(ListingFacts {
        info: session_info_from_summary(
            id,
            path,
            summary,
            metadata.created().ok().and_then(system_time_to_utc),
            metadata.modified().ok().and_then(system_time_to_utc),
        )?,
        has_history: summary.entries.iter().any(|entry| {
            !matches!(
                entry.kind,
                SessionSummaryEntryKind::BranchState | SessionSummaryEntryKind::Mode
            )
        }),
    })
}

fn publish(root: &ContainedDir, id: &str, mut record: SummaryRecord) -> std::io::Result<()> {
    if let Ok(facts) = &mut record.facts {
        facts.info.path = None;
    }
    root.write_cache(index_name(id), &serde_json::to_vec(&record)?)
}

struct IndexSnapshot {
    file: std::fs::File,
    metadata: std::fs::Metadata,
    stamp: DurableFileStamp,
    cached: Option<SummaryRecord>,
}

fn read_snapshot(root: &ContainedDir, id: &str) -> Result<Option<IndexSnapshot>> {
    let file = match root.open_read(JsonlSessionStore::session_file_name(id)?) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let metadata = file.metadata()?;
    let stamp = DurableFileStamp::from_metadata(&metadata);
    let cached = root
        .open_read(index_name(id))
        .ok()
        .filter(|file| {
            file.metadata()
                .is_ok_and(|metadata| metadata.len() <= 65_536)
        })
        .and_then(|file| {
            serde_json::from_reader::<_, SummaryRecord>(std::io::BufReader::new(file)).ok()
        })
        .filter(|record| {
            record.version == INDEX_VERSION
                && record.session_version == TREE_SESSION_VERSION
                && record.stamp == stamp
                && match &record.facts {
                    Ok(facts) => facts.info.id == id,
                    Err(_) => true,
                }
        });
    Ok(Some(IndexSnapshot {
        file,
        metadata,
        stamp,
        cached,
    }))
}
impl JsonlSessionStore {
    pub(super) async fn indexed_session(
        &self,
        id: &str,
        cancellation: &CancellationToken,
    ) -> Result<Option<ListingFacts>> {
        crate::validate_session_id(id)?;
        if cancellation.is_cancelled() {
            return Err(MimirError::Cancelled);
        }
        let Some(root) = self.root(false)? else {
            return Ok(None);
        };
        let read_root = root.clone();
        let expected_id = id.to_string();
        let indexed = tokio::task::spawn_blocking(move || -> Result<_> {
            let Some(snapshot) = read_snapshot(&read_root, &expected_id)? else {
                return Ok(None);
            };
            let Some(record) = snapshot.cached else {
                return Ok(None);
            };
            let name = Self::session_file_name(&expected_id)?;
            if DurableFileStamp::from_metadata(&snapshot.file.metadata()?) != snapshot.stamp
                || DurableFileStamp::from_metadata(&read_root.open_read(name)?.metadata()?)
                    != snapshot.stamp
            {
                return Ok(None);
            }
            Ok(Some(record.facts))
        })
        .await
        .map_err(|error| {
            MimirError::Config(format!("Session index read task failed: {error}"))
        })??;
        if cancellation.is_cancelled() {
            return Err(MimirError::Cancelled);
        }
        if let Some(facts) = indexed {
            let mut facts = facts.map_err(MimirError::Config)?;
            facts.info.path = Some(self.session_path(id));
            return Ok(Some(facts));
        }
        let session_lock = self.session_lock(id);
        let _guard = tokio::select! {
            () = cancellation.cancelled() => return Err(MimirError::Cancelled),
            guard = session_lock.lock() => guard,
        };
        let _read_guard = self.lock_session_query(id, cancellation).await?;
        let path = self.session_path(id);
        let id = id.to_string();
        let cancellation = cancellation.clone();
        tokio::task::spawn_blocking(move || {
            Self::repair_listing_facts(&root, &id, path, &cancellation)
        })
        .await
        .map_err(|error| MimirError::Config(format!("Session index repair task failed: {error}")))?
    }

    /// Republishes the missing or stale summary index only when the file stayed unchanged during the scan.
    fn repair_listing_facts(
        root: &ContainedDir,
        id: &str,
        path: PathBuf,
        cancellation: &CancellationToken,
    ) -> Result<Option<ListingFacts>> {
        let Some(IndexSnapshot {
            file,
            metadata,
            stamp,
            cached,
        }) = read_snapshot(root, id)?
        else {
            return Ok(None);
        };
        if cancellation.is_cancelled() {
            return Err(MimirError::Cancelled);
        }
        let (outcome, stored) = if let Some(record) = cached {
            (record.facts.map_err(MimirError::Config), None)
        } else {
            let summary = scan_session_summary_file(file.try_clone()?, Some(cancellation));
            let outcome = summary.and_then(|summary| facts(id, &path, &summary, &metadata));
            let stored = match &outcome {
                Ok(facts) => Some(Ok(ListingFacts {
                    info: facts.info.clone(),
                    has_history: facts.has_history,
                })),
                Err(MimirError::Config(message)) => Some(Err(message.clone())),
                Err(_) => None,
            };
            (outcome, stored)
        };
        let name = Self::session_file_name(id)?;
        let stable = DurableFileStamp::from_metadata(&file.metadata()?) == stamp
            && DurableFileStamp::from_metadata(&root.open_read(name)?.metadata()?) == stamp;
        if cancellation.is_cancelled() {
            return Err(MimirError::Cancelled);
        }
        if !stable {
            return Err(MimirError::Config(format!(
                "Session '{id}' changed during listing"
            )));
        }
        if let Some(stored) = stored
            && let Err(error) = publish(
                root,
                id,
                SummaryRecord {
                    version: INDEX_VERSION,
                    session_version: TREE_SESSION_VERSION,
                    stamp,
                    facts: stored,
                },
            )
        {
            tracing::debug!(%error, "Could not publish session summary index");
        }
        if cancellation.is_cancelled() {
            return Err(MimirError::Cancelled);
        }
        let mut facts = outcome?;
        facts.info.path = Some(path);
        Ok(Some(facts))
    }

    // Publish synchronously under the writer lock so cancellation cannot leave a stale publisher running.
    pub(super) fn publish_summary_index(&self, id: &str, summary: Option<&SessionSummary>) {
        let result = (|| -> Result<()> {
            let Some(root) = self.root(false)? else {
                return Ok(());
            };
            let file = root.open_read(Self::session_file_name(id)?)?;
            let metadata = file.metadata()?;
            let stamp = DurableFileStamp::from_metadata(&metadata);
            let facts = {
                let cached = self.cached.lock();
                let Some(summary) = summary.or_else(|| cached.get(id)?.summary.as_ref()) else {
                    return Ok(());
                };
                facts(id, &self.session_path(id), summary, &metadata)?
            };
            publish(
                &root,
                id,
                SummaryRecord {
                    version: INDEX_VERSION,
                    session_version: TREE_SESSION_VERSION,
                    stamp,
                    facts: Ok(facts),
                },
            )?;
            Ok(())
        })();
        if let Err(error) = result {
            tracing::debug!(%error, "Could not publish committed session summary index");
        }
    }
}
