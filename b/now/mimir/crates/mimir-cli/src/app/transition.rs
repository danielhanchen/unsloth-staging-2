// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    future::Future,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use super::{
    App,
    events::{AppEvent, Event},
};
use crate::{
    llm::connection::{self, Connection},
    runtime::{config::SessionConfigChange, session_registry::SessionAttachment},
    state::Overlay,
};

pub(super) struct SessionOpenRequest {
    config: crate::session::SessionConfig,
    restore: bool,
    editor_text: Option<String>,
    label: String,
}

pub(super) struct SessionNavigation {
    opening_session_id: String,
    intent: Option<SessionOpenRequest>,
    wanted: Arc<AtomicBool>,
}

pub(super) struct PendingTransition {
    pub id: u64,
    pub task: tokio::task::JoinHandle<()>,
    pub ready_result: Option<Result<TransitionResult, String>>,
}

pub(crate) enum TransitionResult {
    Configured {
        message: String,
        warnings: Vec<String>,
        model: bool,
        feedback: bool,
    },
    PlanDecision {
        document: crate::plan::PlanDocument,
        result: Result<(), String>,
    },

    UnpreparedSession {
        attachment: Arc<SessionAttachment>,
    },
    Session {
        attachment: Arc<SessionAttachment>,
        broker: mimir_plugin::TuiBrokerService,
        updates: crate::runtime::controller::delivery::DeliveryReceiver,
        projection: Arc<mimir_memory::SessionProjectionSnapshot>,
        prepared: Box<crate::state::AppState>,
        render_cache: Option<Box<crate::ui::TranscriptRenderCache>>,
        warnings: Vec<String>,
        editor_text: Option<String>,
    },
}

impl std::fmt::Debug for TransitionResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Configured { message, .. } => f.debug_tuple("Configured").field(message).finish(),
            Self::PlanDecision { document, .. } => {
                f.debug_tuple("PlanDecision").field(&document.slug).finish()
            }
            Self::UnpreparedSession { attachment } => f
                .debug_tuple("UnpreparedSession")
                .field(attachment)
                .finish(),
            Self::Session { attachment, .. } => f.debug_tuple("Session").field(attachment).finish(),
        }
    }
}

pub(crate) async fn resolve_and_configure_connection(
    controller: Arc<crate::runtime::controller::SessionController>,
    store: crate::config::ConfigStore,
    mut config: crate::session::SessionConfig,
    connection: Option<Connection>,
) -> Result<Option<Connection>, String> {
    let (mut credentials, _) = store.load_auth();
    let connection = if let Some(connection) = connection {
        Some(connection)
    } else {
        let (saved, _) = connection::saved_default_connection_with_discovery(
            &store,
            &mut config,
            &credentials,
            &tokio_util::sync::CancellationToken::new(),
        )
        .await
        .map_err(|error| error.to_string())?;
        saved.or_else(|| connection::first_available_connection(&config, &credentials))
    };
    let Some(connection) = connection else {
        return Ok(None);
    };
    super::model_flow::refresh_connection_credentials(
        &store,
        connection.provider_id(),
        &mut credentials,
    )
    .await?;
    let connection = connection::connection_for_saved_model(
        connection.provider_id(),
        connection.model(),
        &config,
        &credentials,
    )
    .map_err(|error| error.to_string())?;
    controller
        .configure(SessionConfigChange {
            provider: Some(connection.provider_id().into()),
            model: Some(connection.model().into()),
            settings: Some(config),
            ..Default::default()
        })
        .await?;
    Ok(Some(connection))
}

async fn prepare_session_view(
    attachment: Arc<SessionAttachment>,
    warnings: Vec<String>,
    editor_text: Option<String>,
    width: Option<u16>,
    wanted: Arc<AtomicBool>,
) -> Result<TransitionResult, String> {
    if !wanted.load(Ordering::Acquire) {
        return Ok(TransitionResult::UnpreparedSession { attachment });
    }
    let phase = std::time::Instant::now();
    let broker = attachment.controller.attach_tui().await?;
    tracing::debug!(target: "mimir::session_switch", phase = "attach_tui", elapsed_us = %phase.elapsed().as_micros());
    if !wanted.load(Ordering::Acquire) {
        return Ok(TransitionResult::UnpreparedSession { attachment });
    }
    let phase = std::time::Instant::now();
    let (projection, updates) = attachment.controller.delivery_snapshot().await?;
    tracing::debug!(target: "mimir::session_switch", phase = "delivery_snapshot", elapsed_us = %phase.elapsed().as_micros());
    if let Some(goal) = attachment.controller.presentation().goal.clone() {
        crate::goal::persist_changes(
            attachment.controller.memory(),
            &projection.session_id,
            &goal,
        )
        .await
        .map_err(|error| error.to_string())?;
    }
    let preparing = Arc::clone(&projection);
    let config = attachment.controller.presentation().config.clone();
    let live_invocations = updates.live_invocations().to_vec();
    let prepared = tokio::task::spawn_blocking(move || {
        if !wanted.load(Ordering::Acquire) {
            return Ok::<_, String>(None);
        }
        let phase = std::time::Instant::now();
        let mut state = crate::state::AppState::for_session(&config.id);
        state.replace_history_projection_with_artifact_root(
            &preparing,
            &config.tool_output_artifact_dir().map_err(|error| error.to_string())?,
            &config.cwd.join(".mimir").join("plans"),
        );
        state.transcript.restore_live_invocations(&live_invocations);
        tracing::debug!(target: "mimir::session_switch", phase = "projection_prep", elapsed_us = %phase.elapsed().as_micros());
        if !wanted.load(Ordering::Acquire) {
            return Ok(None);
        }
        let phase = std::time::Instant::now();
        let render_cache = width.map(|width| Box::new(crate::ui::TranscriptRenderCache::for_history(&config.id, &state, width)));
        tracing::debug!(target: "mimir::session_switch", phase = "for_history", elapsed_us = %phase.elapsed().as_micros());
        Ok(Some((Box::new(state), render_cache)))
    }).await.map_err(|error| error.to_string())??;
    let Some((prepared, render_cache)) = prepared else {
        return Ok(TransitionResult::UnpreparedSession { attachment });
    };
    Ok(TransitionResult::Session {
        attachment,
        broker,
        updates,
        projection,
        prepared,
        render_cache,
        warnings,
        editor_text,
    })
}

impl App {
    pub(super) fn transition_pending(&self) -> bool {
        self.pending_transition.is_some()
            || self
                .session_navigation
                .as_ref()
                .is_some_and(|navigation| navigation.intent.is_some())
    }

    pub(crate) fn session_navigation_label(&self) -> Option<&str> {
        self.session_navigation
            .as_ref()?
            .intent
            .as_ref()
            .map(|intent| intent.label.as_str())
    }

    pub(super) fn start_transition(
        &mut self,
        operation: impl Future<Output = Result<TransitionResult, String>> + Send + 'static,
    ) -> Option<u64> {
        if self.transition_pending() {
            return None;
        }
        let pending = self.spawn_transition(operation);
        let id = pending.id;
        self.pending_transition = Some(pending);
        Some(id)
    }

    fn spawn_transition(
        &mut self,
        operation: impl Future<Output = Result<TransitionResult, String>> + Send + 'static,
    ) -> PendingTransition {
        let id = self.next_background_request_id();
        let sender = self.events.sender();
        // The loading task owns accepted management work until it settles, so old-session teardown cannot race it.
        let extension_tasks = std::mem::take(&mut self.extension_tasks);
        let stream_cancellations = std::mem::take(&mut self.stream_cancellation_tasks);
        let task = tokio::spawn(async move {
            for (_, task) in extension_tasks {
                let _ = task.await;
            }
            for (_, cancellation) in stream_cancellations {
                let _ = cancellation.handle.await;
            }
            let result = operation.await;
            let _ = sender.send(Event::App(AppEvent::TransitionFinished {
                id,
                result: Box::new(result),
            }));
        });
        PendingTransition {
            id,
            task,
            ready_result: None,
        }
    }

    pub(super) fn configure_in_background(
        &mut self,
        change: SessionConfigChange,
        message: String,
        feedback: bool,
    ) {
        let controller = self.controller().clone();
        self.start_transition(async move {
            controller.configure(change).await?;
            Ok(TransitionResult::Configured {
                message,
                warnings: Vec::new(),
                model: false,
                feedback,
            })
        });
    }

    /// A failed save of the global default keeps the active connection and is reported, never rolled back.
    pub(super) fn connect_in_background(
        &mut self,
        connection: Option<Connection>,
        save: bool,
    ) -> Option<u64> {
        if self.transition_pending() {
            return None;
        }
        let controller = self.controller().clone();
        let store = self.config_store.config_store().clone();
        let config = self.session.config.clone();
        self.start_transition(async move {
            let connection =
                resolve_and_configure_connection(controller, store.clone(), config, connection)
                    .await?;
            let Some(connection) = connection else {
                return Ok(TransitionResult::Configured {
                    message: "Select a model with /model".into(),
                    warnings: Vec::new(),
                    model: false,
                    feedback: false,
                });
            };
            let (message, feedback) = match save
                .then(|| {
                    store.save_global_default_model(connection.provider_id(), connection.model())
                })
                .transpose()
            {
                Ok(_) => ("Ready".to_string(), false),
                Err(error) => (
                    format!(
                        "Using {}; default could not be saved: {error}",
                        connection.display_label()
                    ),
                    true,
                ),
            };
            Ok(TransitionResult::Configured {
                message,
                warnings: Vec::new(),
                model: true,
                feedback,
            })
        })
    }

    pub(super) fn open_session_in_background(
        &mut self,
        config: crate::session::SessionConfig,
        restore: bool,
        editor_text: Option<String>,
        label: String,
    ) {
        let request = SessionOpenRequest {
            config,
            restore,
            editor_text,
            label,
        };
        if let Some(navigation) = &mut self.session_navigation {
            navigation.wanted.store(
                request.config.id == navigation.opening_session_id,
                Ordering::Release,
            );
            navigation.intent = Some(request);
            self.close_overlay();
            self.state.request_redraw();
            return;
        }
        if self.transition_pending() {
            return;
        }
        self.close_overlay();
        self.begin_session_open(request);
    }

    pub(super) fn revoke_session_navigation(&mut self) -> bool {
        let Some(navigation) = &mut self.session_navigation else {
            return false;
        };
        if navigation.intent.take().is_none() {
            return false;
        }
        navigation.wanted.store(false, Ordering::Release);
        tracing::debug!(target: "mimir::session_switch", action = "revoked", session_id = %navigation.opening_session_id);
        self.state.request_redraw();
        true
    }

    fn begin_session_open(&mut self, request: SessionOpenRequest) {
        let SessionOpenRequest {
            config,
            restore,
            editor_text,
            label,
        } = request;
        let opening_session_id = config.id.clone();
        let wanted = Arc::new(AtomicBool::new(true));
        self.session_navigation = Some(SessionNavigation {
            opening_session_id: opening_session_id.clone(),
            wanted: Arc::clone(&wanted),
            intent: Some(SessionOpenRequest {
                config: config.clone(),
                restore,
                editor_text: editor_text.clone(),
                label,
            }),
        });
        self.cancel_stats();
        let retirement = self.session_retirements.remove(&opening_session_id);
        let runtime = self.config_store.clone();
        let connection = self.session.connection.clone();
        let mode = self.session_mode();
        let width = self.state.view.messages_area.map(|area| area.width);
        let pending = self.spawn_transition(async move {
            if let Some(retirement) = retirement {
                retirement.await.map_err(|error| error.to_string())??;
            }
            let phase = std::time::Instant::now();
            let (attachment, warnings) = runtime
                .open_controller(
                    crate::runtime::SessionHostOpen {
                        session_config: config,
                        mode,
                        frontend: crate::runtime::SessionFrontend::Tui,
                        interactive: true,
                        connection,
                        resolve_default: false,
                        mcp_servers: Vec::new(),
                        require_trace: false,
                        tool_extensions: mimir_tools::Extensions::default(),
                    },
                    restore,
                )
                .await?;
            tracing::debug!(target: "mimir::session_switch", phase = "open_controller", elapsed_us = %phase.elapsed().as_micros());
            let prepared_result = prepare_session_view(Arc::clone(&attachment), warnings, editor_text, width, wanted).await;
            if let Err(error) = prepared_result {
                attachment.controller.detach_tui().await;
                return match attachment.release().await {
                    Ok(()) => Err(error),
                    Err(cleanup) => Err(format!("{error}; session cleanup failed: {cleanup}")),
                };
            }
            prepared_result
        });
        self.pending_session_open = Some(pending);
    }

    /// Late results for a picker the user already closed never reopen it.
    fn model_picker_waits_on(&self, id: u64) -> bool {
        matches!(&self.state.view.overlay, Overlay::Model(model) if model.is_pending(id))
    }

    fn report_transition_failure(&mut self, id: u64, error: &str) {
        match &mut self.state.view.overlay {
            Overlay::Model(model) if model.is_pending(id) => {
                model.fail_pending(format!("Could not use this model: {error}"));
            }
            _ => self
                .state
                .push_system(format!("Could not finish loading: {error}")),
        }
    }

    pub(super) fn finish_deferred_transition(&mut self) {
        if !self.stream_cancellation_tasks.is_empty() || self.controller().cancellation_is_pending()
        {
            return;
        }
        let pending = if self.pending_transition.is_some() {
            self.pending_transition.as_mut()
        } else {
            self.pending_session_open.as_mut()
        };
        if let Some(pending) = pending
            && let Some(result) = pending.ready_result.take()
        {
            let id = pending.id;
            self.finish_transition(id, result);
        }
    }

    pub(super) fn finish_transition(&mut self, id: u64, result: Result<TransitionResult, String>) {
        let session_open = self
            .pending_session_open
            .as_ref()
            .is_some_and(|pending| pending.id == id);
        if session_open
            && (matches!(&result, Ok(TransitionResult::UnpreparedSession { .. }))
                || self.session_navigation.as_ref().is_some_and(|navigation| {
                    navigation
                        .intent
                        .as_ref()
                        .is_none_or(|intent| intent.config.id != navigation.opening_session_id)
                }))
        {
            let navigation = self.session_navigation.take().expect("session navigation");
            self.pending_session_open = None;
            self.discard_transition_result(id, result);
            if let Some(request) = navigation.intent {
                self.begin_session_open(request);
            }
            self.state.request_redraw();
            return;
        }
        let active_work_pending = session_open && self.pending_transition.is_some();
        let pending = if session_open {
            &mut self.pending_session_open
        } else {
            &mut self.pending_transition
        };
        if pending.as_ref().is_none_or(|pending| pending.id != id) {
            self.discard_transition_result(id, result);
            return;
        }
        if active_work_pending
            || !self.stream_cancellation_tasks.is_empty()
            || self.attachment.controller.cancellation_is_pending()
        {
            pending.as_mut().expect("matched transition").ready_result = Some(result);
            return;
        }
        *pending = None;
        if session_open {
            self.session_navigation = None;
        }
        self.apply_transition_result(id, result);
        if !session_open {
            self.finish_deferred_transition();
        }
    }

    fn retire_session_attachment(
        &mut self,
        attachment: Arc<SessionAttachment>,
        extension_tasks: Vec<tokio::task::JoinHandle<()>>,
    ) {
        let session_id = attachment.controller.presentation().config.id.clone();
        let placeholder = self
            .startup_placeholder
            .take_if(|id| *id == session_id)
            .map(|id| (attachment.controller.memory().clone(), id));
        let sender = self.events.sender();
        let task = tokio::spawn(async move {
            for task in extension_tasks {
                let _ = task.await;
            }
            attachment.controller.detach_tui().await;
            let result = attachment.release().await;
            if result.is_ok()
                && let Some((memory, id)) = placeholder
            {
                discard_unused_session(&memory, &id).await;
            }
            // The retired session's history is freed by now, often after the new session's first frame already trimmed.
            super::release_freed_heap();
            if let Err(error) = &result {
                let _ = sender.send(Event::App(AppEvent::SessionCleanupFailed(error.clone())));
            }
            result
        });
        assert!(
            self.session_retirements.insert(session_id, task).is_none(),
            "one retirement per session incarnation"
        );
    }

    fn discard_transition_result(&mut self, id: u64, result: Result<TransitionResult, String>) {
        match result {
            Ok(
                TransitionResult::Session { attachment, .. }
                | TransitionResult::UnpreparedSession { attachment },
            ) => {
                tracing::debug!(target: "mimir::session_switch", action = "discarded", id, session_id = %attachment.controller.presentation().config.id);
                self.retire_session_attachment(attachment, Vec::new());
            }
            Err(error) => self
                .state
                .add_warning(format!("Unused session transition failed: {error}")),
            _ => {}
        }
    }

    pub(super) async fn drain_session_transitions(&mut self) -> Result<(), String> {
        if let Some(navigation) = self.session_navigation.take() {
            navigation.wanted.store(false, Ordering::Release);
        }
        let mut failures = Vec::new();
        let mut waiting = std::collections::HashSet::new();
        for mut pending in [
            self.pending_transition.take(),
            self.pending_session_open.take(),
        ]
        .into_iter()
        .flatten()
        {
            match pending.task.await {
                Ok(()) => {
                    if let Some(result) = pending.ready_result.take() {
                        self.discard_transition_result(pending.id, result);
                    } else {
                        waiting.insert(pending.id);
                    }
                }
                Err(error) => failures.push(error.to_string()),
            }
        }
        while !waiting.is_empty() {
            match self.events.next().await {
                Ok(Event::App(AppEvent::TransitionFinished { id, result })) => {
                    waiting.remove(&id);
                    self.discard_transition_result(id, *result);
                }
                Ok(_) => {}
                Err(error) => {
                    failures.push(error.to_string());
                    break;
                }
            }
        }
        for (_, task) in self.session_retirements.drain() {
            match task.await {
                Ok(Ok(())) => {}
                Ok(Err(error)) => failures.push(error),
                Err(error) => failures.push(error.to_string()),
            }
        }
        if failures.is_empty() {
            Ok(())
        } else {
            Err(failures.join("; "))
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one exhaustive match applies every transition outcome and its follow-up UI state"
    )]
    fn apply_transition_result(&mut self, id: u64, result: Result<TransitionResult, String>) {
        match result {
            Err(error) => {
                if !self.state.is_shell_mode() {
                    self.sync_input_mode_to_session_mode(self.controller().presentation().mode);
                }
                self.report_transition_failure(id, &error);
            }
            Ok(result @ TransitionResult::UnpreparedSession { .. }) => {
                self.discard_transition_result(id, Ok(result));
            }
            Ok(TransitionResult::Configured {
                message,
                warnings,
                model,
                feedback,
            }) => {
                if feedback {
                    self.state.push_system(message.clone());
                }
                for warning in warnings {
                    self.state.add_warning(warning);
                }
                self.session = self.controller().presentation().as_ref().clone();
                self.provider_credentials = self.config_store.config_store().load_auth().0;
                if model && self.model_picker_waits_on(id) {
                    self.close_overlay();
                } else {
                    self.refresh_model_inventory();
                }
                self.refresh_agents_overlay();
            }
            Ok(TransitionResult::PlanDecision { result, .. }) => {
                // SessionUpdate::PlanChanged is the sole owner of lifecycle state.
                if let Err(error) = result {
                    self.state
                        .push_system(format!("Error saving plan decision: {error}"));
                }
            }

            Ok(TransitionResult::Session {
                attachment,
                broker,
                updates,
                projection,
                prepared,
                render_cache,
                warnings,
                editor_text,
            }) => {
                self.cancel_stats();
                if !matches!(self.state.view.overlay, Overlay::Sessions(_)) {
                    self.cancel_sessions();
                }
                self.pending_shell_command = None;
                self.pending_turn_input_echo = None;
                let previous = std::mem::replace(&mut self.attachment, attachment);
                let extension_tasks = std::mem::take(&mut self.extension_tasks)
                    .into_values()
                    .collect();
                self.retire_session_attachment(previous, extension_tasks);
                self.updates = updates;
                self.session = self.controller().presentation().as_ref().clone();
                self.memory = self.controller().memory().clone();
                self.subagents = self.controller().subagents();
                self.tui_broker = broker;
                self.plan_store = crate::plan::PlanStore::for_cwd(&self.session.config.cwd);
                self.subagent_wait_eligible = false;
                self.pending_clipboard_paste = None;
                self.cancel_composer_completion();
                let draft = std::mem::take(&mut self.state.prompt);
                let left_a_conversation = self.state.transcript.has_user_turn();
                let earlier_warnings = std::mem::take(&mut self.state.view.warnings);
                let overlay = std::mem::take(&mut self.state.view.overlay);
                let command_palette_return = self.state.view.command_palette_return.take();
                self.state = *prepared;
                self.state.view.warnings = earlier_warnings;
                self.state.view.overlay = match overlay {
                    Overlay::Stats(_)
                    | Overlay::Tree(_)
                    | Overlay::Agents(_)
                    | Overlay::Extensions(_) => Overlay::None,
                    overlay => overlay,
                };
                self.state.view.command_palette_return = self
                    .state
                    .view
                    .overlay
                    .is_open()
                    .then_some(command_palette_return)
                    .flatten();
                let snapshot = self
                    .controller()
                    .command_snapshot()
                    .expect("attached TUI session is active");
                let rebase_commands = |menu: &mut crate::commands::CommandPalette, inline: bool| {
                    let filter = std::mem::take(&mut menu.filter);
                    let selected = menu.selected;
                    *menu = if inline {
                        crate::commands::CommandPalette::inline(snapshot.clone())
                    } else {
                        crate::commands::CommandPalette::dialog(snapshot.clone())
                    };
                    menu.filter = filter;
                    menu.selected = selected;
                    menu.clamp_selection();
                };
                match &mut self.state.view.overlay {
                    Overlay::Commands(menu) => rebase_commands(menu, false),
                    Overlay::CommandMenu(menu) => rebase_commands(menu, true),
                    _ => {}
                }
                if let Some(menu) = &mut self.state.view.command_palette_return {
                    rebase_commands(menu, false);
                }
                if let Overlay::Sessions(picker) = &mut self.state.view.overlay {
                    picker
                        .current_session_id
                        .clone_from(&self.session.config.id);
                }
                self.prepared_transcript_cache = render_cache;
                self.finish_session_projection(&projection);
                if left_a_conversation && !self.state.transcript.has_user_turn() {
                    self.state.push_system(
                        "New session. The previous one is saved; /sessions reopens it.",
                    );
                }
                self.reconcile_delivery_checkpoint(&self.updates.checkpoint());
                if let Some(connection) = &self.session.connection {
                    self.state.stats.context_window = connection.context_window();
                }
                self.state.prompt = draft;
                self.refresh_command_availability();
                self.refresh_model_inventory();
                if self.state.input_is_empty()
                    && let Some(text) = editor_text
                {
                    self.state.restore_prompt_text(&text);
                }
                self.sync_tui_composer();
                for warning in warnings {
                    self.state.add_warning(warning);
                }
                self.release_heap_after_draw = true;
                tracing::debug!(target: "mimir::session_switch", action = "applied", id, session_id = %self.session.config.id);
            }
        }
        self.state.request_redraw();
    }
}

/// The store keeps a deleted session's lock files, but nothing will ever open this one again.
async fn discard_unused_session(memory: &mimir_memory::JsonlSessionStore, session_id: &str) {
    let unused = memory
        .session_info(session_id)
        .await
        .is_ok_and(|info| info.is_some_and(|info| info.message_count == 0));
    if !unused || memory.delete_session(session_id).await.is_err() {
        return;
    }
    let journal = memory.session_path(session_id);
    for suffix in ["owner", "lock"] {
        let _ = std::fs::remove_file(journal.with_extension(format!("jsonl.{suffix}")));
    }
}
