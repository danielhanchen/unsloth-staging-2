// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::collections::HashMap;
use std::sync::Arc;

use mimir_agent::{TreeNavigationRequest, TreeNavigationTarget};
use mimir_memory::SessionProjectionSnapshot;
use mimir_tools::web_search::WebSearchProvider;

use crate::runtime::config::SessionConfigChange;
use crate::session::{SessionListItem, SessionListResult, ThinkingEffort};
use crate::subagents::runs::{AttemptDelivery, AttemptRefusal};
use crate::ui::theme;

use crate::state::{
    Overlay, SessionsOverlay, SettingsOverlay, SubagentSetting, TreeActionTarget,
    TreeNavigationSelection, TreeOverlay,
};

use super::{
    App,
    events::{AppEvent, TreeForkResult},
};

impl App {
    pub(super) fn open_sessions(&mut self) {
        self.open_sessions_in(false);
    }

    fn open_sessions_in(&mut self, all_folders: bool) {
        self.cancel_sessions();
        self.cancel_stats();
        let request_id = self.next_background_request_id();
        let mut sessions = SessionsOverlay::loading(request_id, self.session.config.id.clone());
        sessions.all_folders = all_folders;
        self.state.view.overlay = Overlay::Sessions(Box::new(sessions));
        self.spawn_sessions_listing(request_id);
    }

    pub(super) fn reload_sessions(&mut self) {
        self.cancel_sessions();
        let request_id = self.next_background_request_id();
        let Overlay::Sessions(sessions) = &mut self.state.view.overlay else {
            return;
        };
        sessions.begin_reload(request_id);
        self.spawn_sessions_listing(request_id);
    }

    fn spawn_sessions_listing(&mut self, request_id: u64) {
        self.pending_sessions_request = Some(request_id);
        let dir = self.session.config.dir.clone();
        let cwd = self.session.config.cwd.clone();
        let all_folders =
            matches!(&self.state.view.overlay, Overlay::Sessions(sessions) if sessions.all_folders);
        let discovery = self.config_store.session_discovery.clone();
        let sender = self.events.sender();
        let cancellation = tokio_util::sync::CancellationToken::new();
        let task_cancellation = cancellation.clone();
        let handle = tokio::spawn(async move {
            let result = if all_folders {
                crate::session::list_all_sessions(&discovery, &task_cancellation).await
            } else {
                mimir_memory::JsonlSessionStore::with_cwd(&dir, &cwd)
                    .sessions(task_cancellation)
                    .await
                    .map_err(|error| error.to_string())
            };
            let _ = sender.send(crate::app::events::Event::App(AppEvent::SessionsLoaded {
                request_id,
                result,
            }));
        });
        self.sessions_tasks
            .insert(request_id, (cancellation, handle));
    }

    pub(super) fn cancel_sessions(&mut self) {
        for request_id in [
            self.pending_sessions_request.take(),
            self.pending_sessions_search.take(),
        ]
        .into_iter()
        .flatten()
        {
            if let Some((cancellation, _)) = self.sessions_tasks.get(&request_id) {
                cancellation.cancel();
            }
        }
    }

    pub(super) fn search_sessions(&mut self) {
        const TYPING_PAUSE: std::time::Duration = std::time::Duration::from_millis(150);
        if let Some(request_id) = self.pending_sessions_search.take()
            && let Some((cancellation, _)) = self.sessions_tasks.get(&request_id)
        {
            cancellation.cancel();
        }
        let Overlay::Sessions(sessions) = &mut self.state.view.overlay else {
            return;
        };
        let query = sessions.search_query();
        if query.is_empty() || sessions.loading {
            sessions.searching = false;
            sessions.finish_content_search(&query, HashMap::new());
            return;
        }
        let candidates = sessions.search_candidates();
        let terms = mimir_memory::search_terms(&query);
        let search = sessions.search.clone();
        sessions.begin_content_search();
        let request_id = self.next_background_request_id();
        self.pending_sessions_search = Some(request_id);
        let sender = self.events.sender();
        let cancellation = tokio_util::sync::CancellationToken::new();
        let task_cancellation = cancellation.clone();
        let handle = tokio::spawn(async move {
            tokio::select! {
                () = task_cancellation.cancelled() => return,
                () = tokio::time::sleep(TYPING_PAUSE) => {}
            }
            let result = search
                .search(candidates, terms, &task_cancellation)
                .await
                .map_err(|error| error.to_string());
            if !task_cancellation.is_cancelled() {
                let _ = sender.send(crate::app::events::Event::App(AppEvent::SessionsSearched {
                    request_id,
                    query,
                    result,
                }));
            }
        });
        self.sessions_tasks
            .insert(request_id, (cancellation, handle));
    }

    pub(super) async fn handle_sessions_searched(
        &mut self,
        request_id: u64,
        query: &str,
        result: Result<Vec<mimir_memory::SessionSearchMatch>, String>,
    ) {
        if let Some((_, handle)) = self.sessions_tasks.remove(&request_id) {
            let _ = handle.await;
        }
        if self.pending_sessions_search != Some(request_id) {
            return;
        }
        self.pending_sessions_search = None;
        let Overlay::Sessions(sessions) = &mut self.state.view.overlay else {
            return;
        };
        match result {
            Ok(matches) => sessions.finish_content_search(
                query,
                matches
                    .into_iter()
                    .map(|found| (found.id, found.excerpt))
                    .collect(),
            ),
            Err(error) => {
                sessions.searching = false;
                sessions.notice = Some(format!("Conversation search failed: {error}"));
            }
        }
        self.state.request_redraw();
    }

    pub(super) async fn drain_sessions_tasks(&mut self) {
        self.cancel_sessions();
        for (cancellation, _) in self.sessions_tasks.values() {
            cancellation.cancel();
        }
        for (_, (_, handle)) in self.sessions_tasks.drain() {
            let _ = handle.await;
        }
    }

    pub(super) async fn handle_sessions_loaded(
        &mut self,
        request_id: u64,
        result: Result<SessionListResult, String>,
    ) {
        if let Some((_, handle)) = self.sessions_tasks.remove(&request_id) {
            let _ = handle.await;
        }
        if self.pending_sessions_request != Some(request_id) {
            return;
        }
        self.pending_sessions_request = None;
        let Overlay::Sessions(sessions) = &mut self.state.view.overlay else {
            return;
        };
        let (updated, diagnostics) = match result {
            Ok(listing) => {
                let diagnostics = listing.diagnostics;
                (
                    sessions.finish_loading(request_id, listing.sessions),
                    diagnostics,
                )
            }
            Err(error) => (sessions.fail_loading(request_id, error), Vec::new()),
        };
        if updated {
            for diagnostic in diagnostics {
                let name = diagnostic
                    .path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("<session>");
                self.state.add_warning(format!(
                    "Skipped malformed session file {name}: {}",
                    diagnostic.message
                ));
            }
            self.state.request_redraw();
            self.search_sessions();
        }
    }

    pub(super) fn close_overlay(&mut self) {
        self.cancel_stats();
        self.cancel_sessions();
        self.state.view.overlay = Overlay::None;
        self.state.view.command_palette_return = None;
    }

    pub(super) fn open_settings(&mut self) {
        self.state.view.overlay = Overlay::Settings(Box::new(SettingsOverlay::new(
            self.session.config.web_search_provider,
            self.session.config.theme_name.clone(),
            theme::available_theme_names(),
        )));
    }

    pub(super) fn open_agents(&mut self) {
        self.state.view.overlay = Overlay::Agents(Box::new(crate::state::AgentsOverlay::new(
            self.subagents.snapshots(),
            self.subagents.types(),
            self.subagents.catalog_warnings(),
            self.session.config.subagents.clone(),
        )));
        self.refresh_command_availability();
    }

    pub(super) fn set_subagent_settings(
        &mut self,
        settings: crate::config::SubagentSettings,
        _changed: SubagentSetting,
    ) {
        if self.transition_pending() {
            return;
        }
        if self
            .config_store
            .config_store()
            .save_global_subagent_settings(&settings)
            .is_err()
        {
            return;
        }
        let mut config = self.controller().configuration().settings;
        config.subagents = settings;
        self.configure_in_background(
            SessionConfigChange {
                settings: Some(config),
                ..Default::default()
            },
            "Agents · settings updated".into(),
            false,
        );
    }

    pub(super) fn stop_subagent(&mut self, run_id: &str, attempt: u32) {
        let outcome = attempt_control_outcome(
            "Not stopped",
            run_id,
            attempt,
            self.subagents
                .stop(run_id, attempt, crate::subagents::runs::ControlSource::User),
        );
        self.finish_agents_run_action(outcome);
    }

    pub(super) fn steer_subagent(&mut self, run_id: &str, attempt: u32, message: String) {
        let outcome = attempt_control_outcome(
            "Guidance not sent",
            run_id,
            attempt,
            self.subagents.steer(
                run_id,
                attempt,
                message,
                crate::subagents::runs::ControlSource::User,
            ),
        );
        self.finish_agents_run_action(outcome);
    }

    fn finish_agents_run_action(&mut self, outcome: Result<(), String>) {
        if let Overlay::Agents(agents) = &mut self.state.view.overlay {
            agents.finish_run_action(outcome);
            self.state.request_redraw();
        }
        self.refresh_agents_overlay();
    }

    pub(super) fn refresh_subagents(&mut self) {
        if self.session.connection.is_none() {
            return;
        }
        self.configure_in_background(
            SessionConfigChange::default(),
            "Agents · refreshed".into(),
            false,
        );
    }

    pub(super) fn refresh_agents_overlay(&mut self) {
        if !matches!(&self.state.view.overlay, Overlay::Agents(_)) {
            return;
        }
        let runs = self.subagents.snapshots();
        let definitions = self.subagents.types();
        let warnings = self.subagents.catalog_warnings();
        if let Overlay::Agents(overlay) = &mut self.state.view.overlay
            && overlay.refresh(runs, definitions, warnings)
        {
            self.state.request_redraw();
        }
    }

    pub(super) fn set_theme(&mut self, theme_name: &str) {
        if self.transition_pending() {
            return;
        }
        if theme::set_active_theme(theme_name).is_err() {
            return;
        }
        let mut config = self.controller().configuration().settings;
        config.theme_name = theme::active_theme_name();
        let message = match self
            .config_store
            .config_store()
            .save_global_theme(&config.theme_name)
        {
            Ok(()) => format!("Settings · theme {}", config.theme_name),
            Err(error) => format!("Settings · save error: {error}"),
        };
        self.configure_in_background(
            SessionConfigChange {
                settings: Some(config),
                ..Default::default()
            },
            message,
            false,
        );
    }

    pub(super) fn set_web_search_provider(&mut self, provider: WebSearchProvider) {
        if self.transition_pending() {
            return;
        }
        let mut config = self.controller().configuration().settings;
        config.web_search_provider = provider;
        let message = match self
            .config_store
            .config_store()
            .save_global_web_search_provider(provider)
        {
            Ok(()) => format!("Settings · web search {provider}"),
            Err(error) => format!("Settings · save error: {error}"),
        };
        self.configure_in_background(
            SessionConfigChange {
                settings: Some(config),
                ..Default::default()
            },
            message,
            false,
        );
    }

    pub(super) fn set_thinking_effort(&mut self, effort: ThinkingEffort, feedback: Option<String>) {
        if self.transition_pending() {
            return;
        }
        let report = feedback.is_some();
        let message = match self
            .config_store
            .config_store()
            .save_global_thinking_effort(effort)
        {
            Ok(()) => feedback
                .unwrap_or_else(|| format!("Thinking effort switched to {}", effort.as_str())),
            Err(error) => format!("Settings · save error: {error}"),
        };
        let settings = self.server_offers_thinking_switch().then(|| {
            let mut config = self.controller().configuration().settings;
            crate::llm::connection::use_thinking_switch(&mut config);
            config
        });
        self.configure_in_background(
            SessionConfigChange {
                settings,
                reasoning: Some(effort),
                ..Default::default()
            },
            message,
            report,
        );
    }

    pub(super) fn start_new_session(&mut self) {
        if self.transition_pending() && self.session_navigation.is_none() {
            return;
        }
        self.cancel_pending_tree_fork_for_transition();
        self.cancel_pending_compression();
        let mut config = self.session.config.clone();
        config.id = mimir_memory::new_session_id();
        self.open_session_in_background(config, false, None, "New session".into());
    }

    pub(super) fn arm_quit(&mut self) {
        if self.state.view.quit_armed {
            self.events.send(AppEvent::Quit);
            return;
        }

        self.state.view.quit_armed = true;
        self.state.request_redraw();
    }

    pub(super) fn interrupt_or_quit(&mut self) {
        if self.state.view.is_streaming || self.state.transcript.active_user_request().is_some() {
            self.events.send(AppEvent::Cancel);
        } else {
            self.arm_quit();
        }
    }

    pub(super) fn disarm_quit(&mut self) {
        if self.state.view.quit_armed {
            self.state.view.quit_armed = false;
            self.state.request_redraw();
        }
    }

    pub(super) fn reload_saved_connection_settings(&mut self) {
        let (settings, _) = self.config_store.config_store().load_settings_with_project(
            &self.session.config.cwd,
            self.session.config.project_trusted_now(),
        );
        self.session.config.apply_settings(settings);
    }

    pub(crate) fn open_startup_session(&mut self, startup: crate::session::StartupSession) {
        self.startup_placeholder = Some(self.session.config.id.clone());
        match startup {
            crate::session::StartupSession::Open(session) => self.resume_session(session),
            crate::session::StartupSession::Pick(query) => {
                // The ID and title lookup already covered every folder.
                self.open_sessions_in(query.is_some());
                if let (Some(query), Overlay::Sessions(sessions)) =
                    (query, &mut self.state.view.overlay)
                {
                    sessions.filter.replace_text(&query);
                }
            }
        }
    }

    pub(super) fn resume_session(&mut self, session: SessionListItem) {
        let notice = if session.id == self.session.config.id {
            self.revoke_session_navigation();
            Some("This session is already open")
        } else if self.transition_pending() && self.session_navigation.is_none() {
            Some("Another session or model change is still loading.")
        } else {
            None
        };
        if let Some(notice) = notice {
            if let Overlay::Sessions(sessions) = &mut self.state.view.overlay {
                sessions.notice = Some(notice.to_string());
            }
            return;
        }
        self.cancel_pending_tree_fork_for_transition();
        self.cancel_pending_compression();
        // A session's trust, instructions and tools belong to its folder.
        if let Some(saved) = session.cwd.as_deref()
            && saved != self.session.config.cwd
        {
            self.exit_notice = Some(format!(
                "This session was saved in {}.\nResume it with:\n  unsloth --resume {}",
                saved.display(),
                session.id
            ));
            self.state.quit();
            return;
        }
        let mut config = self.session.config.clone();
        config.id = session.id;
        self.open_session_in_background(config, true, None, session.title);
    }

    pub(super) fn open_tree(&mut self) {
        let request_id = self.next_background_request_id();
        let session_id = self.session.config.id.clone();
        self.state.view.overlay = Overlay::Tree(Box::new(TreeOverlay::loading(
            request_id,
            session_id.clone(),
        )));
        let memory = self.memory.clone();
        let sender = self.events.sender();
        tokio::spawn(async move {
            let result = memory
                .tree_snapshot(&session_id)
                .await
                .map_err(|error| error.to_string());
            let _ = sender.send(crate::app::events::Event::App(
                AppEvent::TreeSnapshotLoaded {
                    request_id,
                    session_id,
                    result,
                },
            ));
        });
    }

    pub(super) fn handle_tree_snapshot_loaded(
        &mut self,
        request_id: u64,
        session_id: &str,
        result: Result<Arc<mimir_memory::SessionTreeSnapshot>, String>,
    ) {
        if session_id != self.session.config.id {
            return;
        }
        let Overlay::Tree(tree) = &mut self.state.view.overlay else {
            return;
        };
        let updated = match result {
            Ok(snapshot) => tree.finish_loading(request_id, session_id, &snapshot),
            Err(error) => tree.fail_loading(request_id, session_id, error),
        };
        if updated {
            self.state.request_redraw();
        }
    }

    pub(super) fn start_tree_navigation(&mut self, selection: TreeNavigationSelection) {
        if self.session.runtime_state.is_none() {
            if !self
                .restore_tree_overlay_after_operation("Connect a model before navigating the tree")
            {
                self.state
                    .push_system("No model is set up yet. Choose one with /model.");
            }
            return;
        }

        let request = TreeNavigationRequest {
            target: TreeNavigationTarget::Selection(selection.selected_entry_id),
            from: None,
            summary: selection.summary,
        };
        if let Err(error) = self.controller().navigate_tree(request) {
            if !self.restore_tree_overlay_after_operation(error.clone()) {
                self.state.fail_stream(error.clone());
            }
            return;
        }

        self.state.begin_tree_navigation();
    }

    pub(super) fn restore_tree_overlay_after_operation(
        &mut self,
        message: impl Into<String>,
    ) -> bool {
        let Overlay::Tree(tree) = &mut self.state.view.overlay else {
            return false;
        };
        tree.fail_operation(message);
        self.state.request_redraw();
        true
    }

    pub(super) fn fail_tree_navigation(&mut self, message: &str) {
        self.state.view.finish_stream();
        if !self.restore_tree_overlay_after_operation(message) {
            self.state.fail_stream(message);
        }
    }

    pub(super) async fn start_tree_fork(&mut self, selection: TreeActionTarget) {
        if let Some(pending) = self.pending_tree_fork.take() {
            pending.cancellation.cancel();
        }
        self.cancel_pending_follow_ups().await;
        self.state.end_parent_agent_execution();
        self.cancel_pending_compression();

        let request_id = self.next_background_request_id();
        let source_session_id = self.session.config.id.clone();
        let cancellation = tokio_util::sync::CancellationToken::new();
        self.pending_tree_fork = Some(super::PendingTreeFork {
            request_id,
            source_session_id: source_session_id.clone(),
            cancellation: cancellation.clone(),
        });
        let memory = self.memory.clone();
        let plan_store = self.plan_store.clone();
        let sender = self.events.sender();
        tokio::spawn(async move {
            let result = create_tree_fork(
                &memory,
                &plan_store,
                &source_session_id,
                &selection,
                &cancellation,
            )
            .await
            .map_err(|error| error.to_string());
            let _ = sender.send(crate::app::events::Event::App(AppEvent::TreeForkFinished {
                request_id,
                source_session_id,
                result: Box::new(result),
            }));
        });
    }

    pub(super) fn cancel_pending_tree_fork_for_transition(&mut self) {
        if let Some(pending) = self.pending_tree_fork.take() {
            pending.cancellation.cancel();
        }
    }

    pub(super) fn cancel_tree_fork(&mut self) -> bool {
        let Some(pending) = self.pending_tree_fork.as_ref() else {
            return false;
        };
        pending.cancellation.cancel();
        self.restore_tree_overlay_after_operation("Tree fork cancelled");
        true
    }

    pub(super) async fn handle_tree_fork_finished(
        &mut self,
        request_id: u64,
        source_session_id: &str,
        result: Result<TreeForkResult, String>,
    ) -> color_eyre::Result<()> {
        let Some(pending) = self.pending_tree_fork.as_ref() else {
            if let Ok(result) = result {
                cleanup_tree_fork_result(&self.memory, &result).await;
            }
            return Ok(());
        };
        if pending.request_id != request_id
            || pending.source_session_id != source_session_id
            || self.session.config.id != source_session_id
        {
            if let Ok(result) = result {
                cleanup_tree_fork_result(&self.memory, &result).await;
            }
            return Ok(());
        }
        let pending = self
            .pending_tree_fork
            .take()
            .expect("matched tree fork must remain pending");
        if pending.cancellation.is_cancelled() {
            if let Ok(result) = result {
                cleanup_tree_fork_result(&self.memory, &result).await;
            }
            return Ok(());
        }
        match result {
            Ok(result) => {
                self.apply_tree_fork_result(result).await;
                Ok(())
            }
            Err(error) => {
                self.restore_tree_overlay_after_operation(&error);
                Ok(())
            }
        }
    }

    async fn apply_tree_fork_result(&mut self, result: TreeForkResult) {
        if self.transition_pending() && self.session_navigation.is_none() {
            cleanup_tree_fork_result(&self.memory, &result).await;
            return;
        }
        let mut config = self.session.config.clone();
        config.id = result.target_session_id;
        self.open_session_in_background(config, true, result.editor_text, "Forked session".into());
    }

    pub(super) fn apply_session_projection(&mut self, projection: &SessionProjectionSnapshot) {
        if projection.session_id != self.session.config.id {
            return;
        }
        let Ok(artifact_root) = self.session.config.tool_output_artifact_dir() else {
            return;
        };
        self.state.replace_history_projection_with_artifact_root(
            projection,
            &artifact_root,
            &self.session.config.cwd.join(".mimir").join("plans"),
        );
        self.finish_session_projection(projection);
    }

    pub(super) fn finish_session_projection(&mut self, projection: &SessionProjectionSnapshot) {
        self.apply_projection_runtime_state(projection, true);
        self.reconcile_live_session();
        self.reconcile_pending_guidance();
    }

    pub(super) fn apply_live_session_projection(
        &mut self,
        projection: &SessionProjectionSnapshot,
        usage: &mimir_agent::context_analyzer::PromptTokenUsage,
        context_window: u64,
    ) {
        if projection.session_id != self.session.config.id {
            return;
        }
        self.state.apply_live_history_projection(projection);
        self.state.stats.context_usage = *usage;
        if context_window > 0 {
            self.state.stats.context_window = context_window;
        }
        self.apply_projection_runtime_state(projection, false);
        self.reconcile_pending_guidance();
        self.refresh_status_from_session();
    }

    fn apply_projection_runtime_state(
        &mut self,
        projection: &SessionProjectionSnapshot,
        restore_input_mode: bool,
    ) {
        self.restore_plan_for_session(projection.plan_lifecycle.clone());

        if restore_input_mode {
            let session_mode = projection.mode.unwrap_or_default();
            self.sync_input_mode_to_session_mode(session_mode);
        }
    }

    pub(super) fn refresh_status_from_session(&mut self) {
        let items = self
            .session
            .runtime_state
            .as_ref()
            .and_then(mimir_tools::ToolRuntimeState::get_status_update)
            .map(|snapshot| snapshot.items)
            .unwrap_or_default();
        if self.state.plan.lifecycle().is_some_and(|lifecycle| {
            matches!(
                lifecycle.status,
                mimir_memory::PlanLifecycleStatus::Accepted
                    | mimir_memory::PlanLifecycleStatus::Implementing
            )
        }) {
            self.state.transcript.track_plan_progress(&items);
        }
        self.state.set_status_items(items);
    }
}

async fn create_tree_fork(
    memory: &mimir_memory::JsonlSessionStore,
    plan_store: &crate::plan::PlanStore,
    source_session_id: &str,
    selection: &TreeActionTarget,
    cancellation: &tokio_util::sync::CancellationToken,
) -> color_eyre::Result<TreeForkResult> {
    color_eyre::eyre::ensure!(!cancellation.is_cancelled(), "Tree fork cancelled");
    let target_session_id = mimir_memory::new_session_id();
    let resolved = memory
        .resolve_session_selection(source_session_id, &selection.selected_entry_id)
        .await?;
    let target_leaf = resolved.target_leaf.clone();
    let source_projection = memory
        .project_session(source_session_id, target_leaf.clone())
        .await?;
    let source_plan = if let Some(lifecycle) = source_projection.plan_lifecycle.as_ref() {
        let snapshot = plan_store.artifact_snapshot(source_session_id, &lifecycle.artifact);
        let document = crate::plan::PlanStore::load_artifact(&snapshot)?.ok_or_else(|| {
            color_eyre::eyre::eyre!(
                "active plan artifact '{}' is missing",
                snapshot.path().display()
            )
        })?;
        Some((lifecycle.clone(), document))
    } else {
        None
    };
    color_eyre::eyre::ensure!(!cancellation.is_cancelled(), "Tree fork cancelled");

    memory
        .fork(
            source_session_id,
            &selection.selected_entry_id,
            &target_session_id,
            target_leaf,
        )
        .await?;
    let mut copied_plan_path = None;
    let operation = async {
        if let Some((mut lifecycle, source_document)) = source_plan {
            let forked_document =
                plan_store.copy_for_session(&target_session_id, &source_document)?;
            copied_plan_path = Some(forked_document.path.clone());
            lifecycle.artifact = forked_document.identity();
            memory
                .append_entries(
                    &target_session_id,
                    mimir_memory::SessionAppendParent::Active,
                    &[mimir_memory::SessionAppendItem::PlanLifecycle(lifecycle)],
                )
                .await?;
        }
        color_eyre::eyre::ensure!(!cancellation.is_cancelled(), "Tree fork cancelled");
        Ok::<_, color_eyre::Report>(TreeForkResult {
            target_session_id: target_session_id.clone(),
            editor_text: resolved.editor_text,
            copied_plan_path: copied_plan_path.clone(),
        })
    }
    .await;
    if operation.is_err() {
        if let Some(path) = copied_plan_path {
            let _ = std::fs::remove_file(path);
        }
        let _ = memory.delete_session(&target_session_id).await;
    }
    operation
}

async fn cleanup_tree_fork_result(
    memory: &mimir_memory::JsonlSessionStore,
    result: &TreeForkResult,
) {
    if let Some(path) = result.copied_plan_path.as_ref() {
        let _ = std::fs::remove_file(path);
    }
    let _ = memory.delete_session(&result.target_session_id).await;
}

fn attempt_control_outcome(
    refused: &str,
    run_id: &str,
    attempt: u32,
    result: Result<AttemptDelivery, String>,
) -> Result<(), String> {
    let delivery = result.map_err(|error| format!("{refused}: {error}"))?;
    let current = &delivery.snapshot;
    match delivery.refused {
        None => Ok(()),
        Some(AttemptRefusal::AttemptChanged) => Err(format!(
            "{refused}: {run_id} is now on attempt {}",
            current.attempt
        )),
        Some(AttemptRefusal::Terminal) => Err(format!(
            "{refused}: attempt {attempt} of {run_id} is already {}",
            current.status.as_str()
        )),
        Some(AttemptRefusal::Finalizing) => Err(format!(
            "{refused}: attempt {attempt} of {run_id} is finishing"
        )),
    }
}
