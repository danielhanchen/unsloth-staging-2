// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.
// Mimir adapted file search under Apache-2.0. See crates/mimir-cli/NOTICE.

use std::{
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
    time::Duration,
};

use crossbeam_channel::{Receiver, Sender, after, never, select};
use nucleo::{
    Config, Injector, Matcher, Nucleo, Utf32String,
    pattern::{CaseMatching, Normalization},
};

use super::{
    FileReferenceMatch, FileReferenceSnapshot, is_hidden_directory_path, path_kind,
    relative_utf8_path,
};

pub(super) const SEARCH_THREADS: usize = 2;
const SEARCH_LIMIT: usize = 20;
const TICK_TIMEOUT_MS: u64 = 10;
// Debounce against flicker.
const QUERY_UPDATE_DELAY_MS: u64 = 40;

pub(super) struct SearchInner {
    pub(super) root: PathBuf,
    pub(super) work_tx: Sender<WorkSignal>,
    pub(super) updates_tx: Sender<FileReferenceSnapshot>,
    pub(super) shutdown: Arc<AtomicBool>,

    pub(super) notify: Arc<dyn Fn() + Send + Sync>,
}

impl SearchInner {
    pub(super) fn publish_snapshot(&self, snapshot: FileReferenceSnapshot) {
        if self.updates_tx.send(snapshot).is_ok() {
            (self.notify)();
        }
    }
}

pub(super) enum WorkSignal {
    DirectoryQuery(String),
    QueryUpdated(String),
    NucleoNotify,
    WalkComplete,
    Shutdown,
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "thread entrypoint owns shared search handles for the worker lifetime"
)]
pub(super) fn walker_worker(inner: Arc<SearchInner>, injector: Injector<Arc<str>>) {
    let mut walk_builder = super::project::walker(&inner.root);
    walk_builder.threads(SEARCH_THREADS);

    let walker = walk_builder.build_parallel();
    walker.run(|| {
        const CHECK_INTERVAL: usize = 1_024;
        let root = inner.root.clone();
        let injector = injector.clone();
        let shutdown = Arc::clone(&inner.shutdown);
        let mut checked = 0usize;

        Box::new(move |entry| {
            let Ok(entry) = entry else {
                return ignore::WalkState::Continue;
            };
            let path = entry.path();
            if is_hidden_directory_path(path, &root) {
                return ignore::WalkState::Skip;
            }
            if let Some(relative_path) = relative_utf8_path(path, &root)
                && let Some(full_path) = path.to_str()
            {
                injector.push(Arc::from(full_path), |_, cols| {
                    cols[0] = Utf32String::from(relative_path);
                });
            }

            checked = checked.saturating_add(1);
            if checked >= CHECK_INTERVAL {
                if shutdown.load(std::sync::atomic::Ordering::Relaxed) {
                    return ignore::WalkState::Quit;
                }
                checked = 0;
            }
            ignore::WalkState::Continue
        })
    });
    let _ = inner.work_tx.send(WorkSignal::WalkComplete);
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "thread entrypoint owns channels and matcher state for the worker lifetime"
)]
pub(super) fn matcher_worker(
    inner: Arc<SearchInner>,
    work_rx: Receiver<WorkSignal>,
    mut nucleo: Nucleo<Arc<str>>,
) {
    let config = Config::DEFAULT.match_paths();
    let mut indices_matcher = Matcher::new(config);
    let mut last_query = String::new();
    let mut next_notify = never();
    let mut will_notify = false;
    let mut walk_complete = false;
    let mut directory_mode = false;

    loop {
        select! {
            recv(work_rx) -> signal => {
                let Ok(signal) = signal else {
                    break;
                };
                match signal {
                    WorkSignal::DirectoryQuery(query) => {
                        last_query = query;
                        directory_mode = true;
                        will_notify = false;
                        next_notify = never();
                    }
                    WorkSignal::QueryUpdated(query) => {
                        directory_mode = false;
                        let append = query.starts_with(&last_query);
                        nucleo.pattern.reparse(
                            0,
                            &query,
                            CaseMatching::Smart,
                            Normalization::Smart,
                            append,
                        );
                        last_query = query;
                        will_notify = true;
                        next_notify = after(Duration::from_millis(QUERY_UPDATE_DELAY_MS));
                    }
                    WorkSignal::NucleoNotify => {
                        if !directory_mode && !will_notify {
                            will_notify = true;
                            next_notify = after(Duration::from_millis(TICK_TIMEOUT_MS));
                        }
                    }
                    WorkSignal::WalkComplete => {
                        walk_complete = true;
                        if !directory_mode && !will_notify {
                            will_notify = true;
                            next_notify = after(Duration::from_millis(0));
                        }
                    }
                    WorkSignal::Shutdown => break,
                }
            }
            recv(next_notify) -> _ => {
                will_notify = false;
                if directory_mode {
                    continue;
                }
                let status = nucleo.tick(TICK_TIMEOUT_MS);
                if status.changed {
                    let snapshot = nucleo.snapshot();
                    let pattern = snapshot.pattern().column_pattern(0);
                    let limit = SEARCH_LIMIT.min(snapshot.matched_item_count() as usize);
                    let matches = snapshot
                        .matches()
                        .iter()
                        .take(limit)
                        .filter_map(|match_| {
                            let item = snapshot.get_item(match_.idx)?;
                            let full_path = Path::new(item.data.as_ref());
                            let relative_path = relative_utf8_path(full_path, &inner.root)?;
                            let mut indices = Vec::new();
                            let haystack = item.matcher_columns[0].slice(..);
                            let _ = pattern.indices(haystack, &mut indices_matcher, &mut indices);
                            indices.sort_unstable();
                            indices.dedup();
                            Some(FileReferenceMatch {
                                score: match_.score,
                                path: PathBuf::from(relative_path),
                                kind: path_kind(full_path),
                                root: inner.root.clone(),
                                indices,
                            })
                        })
                        .collect::<Vec<_>>();
                    inner.publish_snapshot(FileReferenceSnapshot {
                        query: last_query.clone(),
                        matches,
                        total_match_count: snapshot.matched_item_count() as usize,
                        scanned_file_count: snapshot.item_count() as usize,
                        walk_complete,
                        directory: false,
                    });
                }
            }
            default(Duration::from_millis(100)) => {}
        }

        if inner.shutdown.load(std::sync::atomic::Ordering::Relaxed) {
            break;
        }
    }
}
