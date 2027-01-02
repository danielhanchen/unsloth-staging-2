// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use tokio_util::sync::CancellationToken;

use crate::{
    app::events::{AppEvent, Event},
    state::{Overlay, StatsOverlay},
};

use super::App;

pub(super) struct StatsTask {
    pub(super) session_id: String,
    pub(super) cancellation: CancellationToken,
    pub(super) handle: tokio::task::JoinHandle<()>,
}

impl App {
    pub(super) fn open_stats(&mut self) {
        self.cancel_sessions();
        self.cancel_stats();
        self.state.view.overlay = Overlay::Stats(Box::new(StatsOverlay::loading()));
        self.refresh_open_stats();
    }

    pub(super) fn refresh_open_stats(&mut self) {
        if !matches!(self.state.view.overlay, Overlay::Stats(_)) {
            self.cancel_stats();
            return;
        }
        if let Some(pending) = self.pending_stats_request {
            if self
                .stats_tasks
                .get(&pending)
                .is_some_and(|task| task.session_id == self.session_id())
            {
                self.stats_refresh_dirty = true;
                return;
            }
            self.cancel_stats();
        }
        self.stats_refresh_dirty = false;
        let request_id = self.next_background_request_id();
        self.pending_stats_request = Some(request_id);
        let sender = self.events.sender();
        let usage =
            mimir_memory::UsageService::new(self.config_store.config_store().usage_journal_path());
        let session_id = self.session_id().to_string();
        let source_session_id = session_id.clone();
        let cancellation = CancellationToken::new();
        let task_cancellation = cancellation.clone();
        let handle = tokio::spawn(async move {
            let result = usage
                .snapshot(
                    &source_session_id,
                    chrono::Utc::now(),
                    &chrono::Local,
                    task_cancellation,
                )
                .await
                .map_err(|error| error.to_string());
            let _ = sender.send(Event::App(AppEvent::StatsLoaded {
                request_id,
                session_id: source_session_id,
                result: Box::new(result),
            }));
        });
        self.stats_tasks.insert(
            request_id,
            StatsTask {
                session_id,
                cancellation,
                handle,
            },
        );
    }

    /// The retained task must still settle.
    pub(super) fn cancel_stats(&mut self) {
        if let Some(request_id) = self.pending_stats_request.take()
            && let Some(task) = self.stats_tasks.get(&request_id)
        {
            task.cancellation.cancel();
        }
        self.stats_refresh_dirty = false;
    }

    pub(super) async fn drain_stats_tasks(&mut self) {
        self.cancel_stats();
        for task in self.stats_tasks.values() {
            task.cancellation.cancel();
        }
        for (_, task) in self.stats_tasks.drain() {
            let _ = task.handle.await;
        }
    }

    pub(super) async fn handle_stats_loaded(
        &mut self,
        request_id: u64,
        session_id: &str,
        result: Result<mimir_memory::UsageSnapshot, String>,
    ) {
        if let Some(task) = self.stats_tasks.remove(&request_id) {
            let _ = task.handle.await;
        }
        if self.pending_stats_request != Some(request_id) {
            return;
        }
        self.pending_stats_request = None;
        let refresh = std::mem::take(&mut self.stats_refresh_dirty);
        if session_id != self.session_id() {
            self.refresh_open_stats();
            return;
        }
        let Overlay::Stats(stats) = &mut self.state.view.overlay else {
            return;
        };
        match result {
            Ok(snapshot) => {
                stats.snapshot = Some(snapshot);
                stats.error = None;
            }
            Err(error) => {
                stats.snapshot = None;
                stats.error = Some(error);
            }
        }
        self.state.request_redraw();
        if refresh {
            self.refresh_open_stats();
        }
    }
}
