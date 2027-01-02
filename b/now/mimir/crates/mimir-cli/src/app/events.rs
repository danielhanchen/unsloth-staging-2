// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use color_eyre::eyre::OptionExt;
use ratatui::termina::{Event as TerminalEvent, EventReader};
use std::{
    io,
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::sync::mpsc;

use crate::oauth::chatgpt::DeviceCodeInfo;
use crate::session::SessionListResult;
use crate::ui::clipboard::ClipboardImage;

use crate::state::SubmittedPrompt;
use mimir_provider::registry::ProviderCredential;

mod paste_burst;

const TERMINAL_EVENT_POLL_TIMEOUT: Duration = Duration::from_millis(100);

#[derive(Debug)]
pub enum Event {
    Terminal(TerminalEvent, Instant),
    App(AppEvent),
}

#[derive(Debug)]
pub enum AppEvent {
    ExtensionsFinished {
        request_id: u64,
        session_id: String,
        result: Box<Result<super::extensions_flow::ExtensionCompletion, String>>,
    },
    HumanCommandFinished {
        id: String,
        session: std::sync::Weak<crate::runtime::controller::SessionController>,
        result: Result<crate::runtime::controller::CommandCompletion, String>,
    },
    StreamCancellationFinished {
        id: u64,
        session: std::sync::Weak<crate::runtime::controller::SessionController>,
        result: Result<(), crate::runtime::controller::UserCancellationFailure>,
    },
    SubmitInput(SubmittedPrompt),
    FollowUpSubmissionFinished {
        id: String,
        result: Result<(), String>,
    },

    ClipboardPasteFinished {
        request_id: u64,
        result: Result<ClipboardImage, String>,
    },
    #[cfg_attr(
        test,
        expect(dead_code, reason = "the filesystem watcher is disabled in unit tests")
    )]
    PlanArtifactChanged {
        generation: u64,
        path: PathBuf,
    },
    #[cfg_attr(
        test,
        expect(dead_code, reason = "the filesystem watcher is disabled in unit tests")
    )]
    PlanArtifactWatchFailed {
        generation: u64,
        path: PathBuf,
        message: String,
    },
    GitBranchResolved {
        branch: Option<String>,
    },

    MentionSearchUpdated,
    ComposerCompletionsFinished {
        request_id: u64,
        session_id: String,
        revision: u64,
        result: Option<Result<Vec<mimir_plugin::CompletionCandidate>, String>>,
    },
    SessionsLoaded {
        request_id: u64,
        result: Result<SessionListResult, String>,
    },
    SessionsSearched {
        request_id: u64,
        query: String,
        result: Result<Vec<mimir_memory::SessionSearchMatch>, String>,
    },

    StatsLoaded {
        request_id: u64,
        session_id: String,
        result: Box<Result<mimir_memory::UsageSnapshot, String>>,
    },

    TransitionFinished {
        id: u64,
        result: Box<Result<super::transition::TransitionResult, String>>,
    },
    SessionCleanupFailed(String),
    LoginModelsFetched {
        request_id: u64,
        result: Result<crate::llm::connection::FetchedModels, String>,
    },
    ProviderRefreshPlanned {
        request_id: u64,
        forced: bool,
        drafts: Vec<(
            mimir_provider::registry::ProviderSpec,
            crate::llm::connection::ConnectionDraft,
        )>,
    },
    ProviderModelsRefreshed {
        request_id: u64,
        results: Vec<(
            mimir_provider::registry::ProviderSpec,
            Result<Vec<mimir_provider::DiscoveredModel>, String>,
        )>,
    },

    StudioModelsRefreshed(Result<mimir_provider::registry::ProviderSpec, String>),

    ModelsDevCatalogRefreshed {
        result: Result<Option<crate::config::ModelsDevCatalogSnapshot>, String>,
    },

    ChatGptOAuthDeviceCodeStarted {
        request_id: u64,
        info: DeviceCodeInfo,
    },
    ChatGptOAuthFinished {
        request_id: u64,
        result: Result<ProviderCredential, String>,
    },
    ProviderReachabilityResolved {
        generation: u64,
        provider: Box<mimir_provider::registry::ProviderSpec>,
        reachable: bool,
    },
    TreeSnapshotLoaded {
        request_id: u64,
        session_id: String,
        result: Result<Arc<mimir_memory::SessionTreeSnapshot>, String>,
    },
    TreeForkFinished {
        request_id: u64,
        source_session_id: String,
        result: Box<Result<TreeForkResult, String>>,
    },
    NewSession,
    OpenTree,
    Cancel,
    Quit,
}

#[derive(Debug)]
pub struct TreeForkResult {
    pub target_session_id: String,
    pub editor_text: Option<String>,
    pub copied_plan_path: Option<PathBuf>,
}

#[derive(Debug)]
pub struct EventHandler {
    sender: mpsc::UnboundedSender<Event>,
    receiver: mpsc::UnboundedReceiver<Event>,
}

impl EventHandler {
    pub fn new(reader: EventReader) -> Self {
        let (sender, receiver) = mpsc::unbounded_channel();
        let task_sender = sender.clone();
        tokio::spawn(async move {
            let reader_sender = task_sender.clone();
            let reader_handle = tokio::task::spawn_blocking(move || {
                read_terminal_events(&reader, &reader_sender);
            });
            task_sender.closed().await;
            let _ = reader_handle.await;
        });
        Self { sender, receiver }
    }

    #[cfg(test)]
    pub fn new_for_test() -> Self {
        let (sender, receiver) = mpsc::unbounded_channel();
        Self { sender, receiver }
    }

    pub async fn next(&mut self) -> color_eyre::Result<Event> {
        self.receiver
            .recv()
            .await
            .ok_or_eyre("Failed to receive event")
    }

    pub fn sender(&self) -> mpsc::UnboundedSender<Event> {
        self.sender.clone()
    }

    pub fn send(&mut self, app_event: AppEvent) {
        let _ = self.sender.send(Event::App(app_event));
    }
}

#[cfg(test)]
impl Default for EventHandler {
    fn default() -> Self {
        Self::new_for_test()
    }
}

fn read_terminal_events(reader: &EventReader, sender: &mpsc::UnboundedSender<Event>) {
    let mut burst = paste_burst::PasteBurst::default();
    while !sender.is_closed() {
        let events = match reader.poll(
            Some(burst.poll_timeout(TERMINAL_EVENT_POLL_TIMEOUT)),
            |_| true,
        ) {
            Ok(true) => match reader.read(|_| true) {
                Ok(event) => burst.push(event, Instant::now()),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            },
            Ok(false) => burst.flush(Instant::now()),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        };
        for (event, received_at) in events {
            if sender.send(Event::Terminal(event, received_at)).is_err() {
                return;
            }
        }
    }
}
