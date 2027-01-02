// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod agent_event;
pub mod events;

mod frame_schedule;
mod input;
mod model_flow;
mod open_url;
mod plan_flow;
mod plan_watcher;
mod prompt_flow;
mod retained_terminals;
mod session_events;
mod session_flow;
mod transition;
pub(crate) use transition::connect_default_model;

mod extensions_flow;
mod shell_flow;
mod stats_flow;
mod stream_cancellation;
#[cfg(test)]
mod tests;
mod ui_action;
mod wheel;

use crate::app::events::{AppEvent, Event, EventHandler};
use crate::app::plan_watcher::PlanArtifactWatcher;
use crate::file_reference::FileReferenceSearchSession;
use crate::llm::connection::Connection;
#[cfg(test)]
use crate::session::SessionConfig;
use crate::state::{AppState, Overlay};
#[cfg(test)]
use crate::ui::theme;

use crate::ui::terminal::TerminalHost;

use mimir_memory::instructions::{InstructionFileInfo, InstructionScope};
use ratatui::termina::event::{KeyCode, KeyEvent, KeyEventKind, Modifiers as KeyModifiers};
use std::collections::HashMap;
use std::env;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use tokio_util::sync::CancellationToken;

pub(crate) const VISUAL_FRAME_INTERVAL: Duration = Duration::from_micros(16_667);

const STREAMING_STATUS_INTERVAL: Duration = Duration::from_millis(100);

const HIDDEN_SUBAGENT_POLL_INTERVAL: Duration = Duration::from_secs(1);
const GIT_BRANCH_REFRESH_INTERVAL: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StartupSplashInfo {
    cwd: PathBuf,
    context_labels: Vec<String>,
    skill_names: Vec<String>,
    mcp_server_names: Vec<String>,
    plugin_names: Vec<String>,
}

impl StartupSplashInfo {
    pub(crate) fn new(
        cwd: PathBuf,
        context_labels: Vec<String>,
        skill_names: Vec<String>,
        mut mcp_server_names: Vec<String>,
        mut plugin_names: Vec<String>,
    ) -> Self {
        mcp_server_names.sort_unstable();
        mcp_server_names.dedup();
        plugin_names.sort_unstable();
        plugin_names.dedup();
        Self {
            cwd,
            context_labels,
            skill_names,
            mcp_server_names,
            plugin_names,
        }
    }

    pub(crate) fn cwd(&self) -> &Path {
        &self.cwd
    }

    pub(crate) fn context_labels(&self) -> &[String] {
        &self.context_labels
    }

    pub(crate) fn skill_names(&self) -> &[String] {
        &self.skill_names
    }

    pub(crate) fn mcp_server_names(&self) -> &[String] {
        &self.mcp_server_names
    }

    pub(crate) fn plugin_names(&self) -> &[String] {
        &self.plugin_names
    }
}

fn startup_splash_info(
    session: &crate::runtime::controller::SessionPresentation,
    mcp: &crate::mcp::McpRuntime,
    runtime: &crate::runtime::RuntimeHost,
) -> StartupSplashInfo {
    let mut skill_names = crate::skills::skill_choices(&session.prompt_context)
        .into_iter()
        .map(|skill| skill.label)
        .collect::<Vec<_>>();
    skill_names.sort_unstable();
    skill_names.dedup();
    StartupSplashInfo::new(
        session.config.cwd.clone(),
        startup_context_labels(&session.config.cwd),
        skill_names,
        mcp.standalone_names().into_iter().collect(),
        session
            .plugin_names
            .iter()
            .cloned()
            .chain(runtime.process_plugin_names())
            .collect(),
    )
}

fn startup_context_labels(cwd: &Path) -> Vec<String> {
    let instructions = mimir_memory::instructions::load_all_instruction_files(cwd);
    context_labels_for_instructions(&instructions, cwd)
}

fn context_labels_for_instructions(
    instructions: &[InstructionFileInfo],
    cwd: &Path,
) -> Vec<String> {
    let context_files = instructions
        .iter()
        .filter(|instruction| is_agents_file(&instruction.path))
        .collect::<Vec<_>>();

    if context_files.len() == 1 && context_files[0].scope == InstructionScope::Project {
        return vec!["AGENTS.md".to_string()];
    }

    let home = home_dir_for_context_label();
    let mut labels = Vec::new();
    for instruction in context_files {
        let label = context_path_label(&instruction.path, cwd, home.as_deref());
        if !labels.contains(&label) {
            labels.push(label);
        }
    }
    labels
}

fn is_agents_file(path: &Path) -> bool {
    path.file_name().and_then(|name| name.to_str()) == Some("AGENTS.md")
}

fn context_path_label(path: &Path, cwd: &Path, home: Option<&Path>) -> String {
    if let Ok(relative) = path.strip_prefix(cwd)
        && !relative.as_os_str().is_empty()
    {
        return relative.display().to_string();
    }

    if let Some(home) = home
        && let Ok(relative) = path.strip_prefix(home)
        && !relative.as_os_str().is_empty()
    {
        return home_relative_label(relative);
    }

    path.display().to_string()
}

fn home_relative_label(relative: &Path) -> String {
    let mut label = String::from("~");
    label.push(std::path::MAIN_SEPARATOR);
    label.push_str(&relative.display().to_string());
    label
}

fn home_dir_for_context_label() -> Option<PathBuf> {
    env::var_os("HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("USERPROFILE").map(PathBuf::from))
        .or_else(|| {
            let drive = env::var_os("HOMEDRIVE")?;
            let path = env::var_os("HOMEPATH")?;
            let mut home = PathBuf::from(drive);
            home.push(path);
            Some(home)
        })
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "these flags represent independent capabilities or concurrent state, not mutually exclusive alternatives"
)]
pub(crate) struct App {
    pub state: AppState,
    attachment: std::sync::Arc<crate::runtime::session_registry::SessionAttachment>,
    session: crate::runtime::controller::SessionPresentation,
    updates: crate::runtime::controller::delivery::DeliveryReceiver,
    subagents: crate::subagents::runs::SubagentRuns,
    tui_broker: mimir_plugin::TuiBrokerService,
    memory: mimir_memory::JsonlSessionStore,
    plan_store: crate::plan::PlanStore,
    startup_splash: StartupSplashInfo,
    config_store: crate::runtime::RuntimeHost,
    plan_watcher: PlanArtifactWatcher,
    provider_credentials: HashMap<String, mimir_provider::registry::ProviderCredential>,
    git_branch: Option<String>,
    git_branch_refresh_in_flight: bool,
    last_git_branch_refresh: Option<Instant>,
    retained_terminals: retained_terminals::RetainedTerminals,
    mention_file_search: Option<FileReferenceSearchSession>,

    pending_follow_up_submissions: HashMap<String, prompt_flow::PendingFollowUp>,
    failed_follow_ups: std::collections::VecDeque<(String, crate::state::SubmittedPrompt)>,
    pending_turn_input_echo: Option<crate::state::TextPart>,
    subagent_wait_eligible: bool,
    subagent_animation_active: bool,

    goal_view: Option<crate::goal::GoalViewState>,

    resize_redraw: frame_schedule::ResizeRedraw,
    wheel: wheel::WheelScroll,

    stream_cancellation_tasks: HashMap<u64, stream_cancellation::StreamCancellationTask>,
    pub events: EventHandler,
    next_background_request_id: u64,
    exit_notice: Option<String>,
    pending_sessions_request: Option<u64>,
    pending_sessions_search: Option<u64>,
    sessions_tasks: HashMap<
        u64,
        (
            tokio_util::sync::CancellationToken,
            tokio::task::JoinHandle<()>,
        ),
    >,

    pending_stats_request: Option<u64>,
    stats_refresh_dirty: bool,
    stats_tasks: HashMap<u64, stats_flow::StatsTask>,
    extension_tasks: HashMap<u64, tokio::task::JoinHandle<()>>,
    pending_transition: Option<transition::PendingTransition>,
    pending_session_open: Option<transition::PendingTransition>,
    session_navigation: Option<transition::SessionNavigation>,
    session_retirements: HashMap<String, tokio::task::JoinHandle<Result<(), String>>>,
    /// The fresh session `--continue`/`--resume` open before switching to the saved one.
    startup_placeholder: Option<String>,
    pub(crate) prepared_transcript_cache: Option<Box<crate::ui::TranscriptRenderCache>>,
    release_heap_after_draw: bool,
    pending_shell_command: Option<PendingShellCommand>,
    pending_human_commands: std::collections::HashMap<String, PendingHumanCommand>,

    pending_compression: Option<PendingCompression>,

    pending_clipboard_paste: Option<u64>,
    pending_composer_completion: Option<PendingComposerCompletion>,

    pending_chatgpt_oauth: Option<ChatGptOAuthRequest>,

    pending_tree_fork: Option<PendingTreeFork>,

    catalog_refresh: Option<CatalogRefreshTask>,
    model_work: model_flow::ModelWork,
}

impl std::fmt::Debug for App {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("App")
            .field("session", &self.session)
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
struct PendingHumanCommand {
    cancellation: CancellationToken,
    prompt: Option<crate::state::SubmittedPrompt>,
}

impl Drop for PendingHumanCommand {
    fn drop(&mut self) {
        self.cancellation.cancel();
    }
}

#[derive(Debug)]
struct PendingShellCommand {
    completion: crate::runtime::controller::RequestCompletion,
    command: String,
}

#[derive(Debug)]
struct PendingComposerCompletion {
    request_id: u64,
    revision: u64,
    cancellation: CancellationToken,
}
#[derive(Debug)]
struct PendingCompression {
    completion: crate::runtime::controller::RequestCompletion,
    session_id: String,
    cancellation: CancellationToken,
    started_at: Instant,
}

#[derive(Debug)]
struct ChatGptOAuthRequest {
    request_id: u64,
    cancellation: CancellationToken,
}

#[derive(Debug)]
struct PendingTreeFork {
    request_id: u64,
    source_session_id: String,
    cancellation: CancellationToken,
}

#[derive(Debug)]
struct CatalogRefreshTask {
    cancellation: CancellationToken,
    handle: tokio::task::JoinHandle<()>,
}

impl App {
    #[cfg(test)]
    pub fn new() -> Self {
        Self::new_with_events(EventHandler::new_for_test())
    }

    pub(crate) fn new_with_session(
        events: EventHandler,
        attachment: std::sync::Arc<crate::runtime::session_registry::SessionAttachment>,
        tui_broker: mimir_plugin::TuiBrokerService,
        runtime: crate::runtime::RuntimeHost,
        mut warnings: Vec<String>,
    ) -> Self {
        let (provider_credentials, auth_warnings) = runtime.config_store().load_auth();
        warnings.extend(auth_warnings);
        let controller = &attachment.controller;
        let updates = controller.subscribe();
        let session = controller.presentation().as_ref().clone();
        let startup_splash = startup_splash_info(&session, &controller.mcp, &runtime);
        let subagents = controller.subagents();
        let memory = controller.memory().clone();
        let plan_store = crate::plan::PlanStore::for_cwd(&session.config.cwd);
        let mut app = Self {
            state: AppState::for_session(&session.config.id),
            attachment,
            session,
            updates,
            subagents,
            tui_broker,
            memory,
            plan_store,
            startup_splash,
            config_store: runtime,
            plan_watcher: PlanArtifactWatcher::default(),
            provider_credentials,
            git_branch: None,
            git_branch_refresh_in_flight: false,
            last_git_branch_refresh: None,
            retained_terminals: retained_terminals::RetainedTerminals::default(),
            mention_file_search: None,

            pending_follow_up_submissions: HashMap::new(),
            failed_follow_ups: std::collections::VecDeque::new(),
            pending_turn_input_echo: None,
            subagent_wait_eligible: false,
            subagent_animation_active: false,
            goal_view: None,
            resize_redraw: frame_schedule::ResizeRedraw::default(),
            wheel: wheel::WheelScroll::default(),
            stream_cancellation_tasks: HashMap::new(),
            events,
            next_background_request_id: 0,
            exit_notice: None,
            pending_sessions_request: None,
            pending_sessions_search: None,
            sessions_tasks: HashMap::new(),
            pending_stats_request: None,
            stats_refresh_dirty: false,
            stats_tasks: HashMap::new(),
            extension_tasks: HashMap::new(),
            pending_transition: None,
            pending_session_open: None,
            session_navigation: None,
            session_retirements: HashMap::new(),
            startup_placeholder: None,
            prepared_transcript_cache: None,
            release_heap_after_draw: false,
            pending_shell_command: None,
            pending_human_commands: std::collections::HashMap::new(),
            pending_compression: None,
            pending_clipboard_paste: None,
            pending_composer_completion: None,
            pending_chatgpt_oauth: None,
            pending_tree_fork: None,
            catalog_refresh: None,
            model_work: model_flow::ModelWork::default(),
        };
        app.sync_tui_composer();
        for warning in warnings {
            app.state.add_warning(warning);
        }
        app
    }

    #[cfg(test)]
    pub(crate) fn new_with_host(
        events: EventHandler,
        host: crate::runtime::SessionHost,
        runtime: crate::runtime::RuntimeHost,
        warnings: Vec<String>,
    ) -> Self {
        let broker = host.tui_broker().unwrap().clone();
        let opening = runtime.sessions.reserve(&host.config().id).unwrap();
        let controller = std::sync::Arc::new(crate::runtime::controller::SessionController::new(
            runtime.clone(),
            host,
            std::sync::Arc::new(std::sync::Mutex::new(CancellationToken::new())),
        ));
        Self::new_with_session(
            events,
            opening.attach(controller),
            broker,
            runtime,
            warnings,
        )
    }
    fn controller(&self) -> &std::sync::Arc<crate::runtime::controller::SessionController> {
        &self.attachment.controller
    }

    #[cfg(test)]
    fn new_with_events(events: EventHandler) -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| ".".into());
        let mut session_config = SessionConfig::with_id(cwd, mimir_memory::new_session_id());
        session_config.dir = crate::config::ConfigStore::for_test()
            .agent_dir()
            .join("sessions");
        Self::new_with_session_config(events, session_config)
    }

    #[cfg(test)]
    pub(crate) fn new_with_session_config(
        events: EventHandler,
        mut session_config: SessionConfig,
    ) -> Self {
        let _ = Self::apply_configured_theme(&mut session_config);
        let host = crate::runtime::SessionHost::for_test(session_config);
        Self::new_with_host(
            events,
            host,
            crate::runtime::RuntimeHost::new(
                crate::config::ConfigStore::for_test(),
                crate::runtime::SessionFrontend::Tui,
            ),
            Vec::new(),
        )
    }

    #[cfg(test)]
    fn apply_configured_theme(session_config: &mut SessionConfig) -> Option<String> {
        theme::set_active_theme_or_default(&session_config.theme_name)
            .err()
            .map(|error| {
                session_config.theme_name = theme::active_theme_name();
                format!("Ignoring configured UI theme: {error}")
            })
    }

    fn refresh_startup_splash_integrations(&mut self) {
        self.startup_splash.mcp_server_names = self
            .controller()
            .mcp
            .standalone_names()
            .into_iter()
            .collect();
        self.startup_splash.plugin_names = self
            .session
            .plugin_names
            .iter()
            .cloned()
            .chain(self.config_store.process_plugin_names())
            .collect();
        self.startup_splash.plugin_names.sort_unstable();
        self.startup_splash.plugin_names.dedup();
    }

    pub(crate) fn startup_splash_info(&self) -> &StartupSplashInfo {
        &self.startup_splash
    }

    pub(crate) fn session_id(&self) -> &str {
        &self.session.config.id
    }

    pub(crate) fn subagents(&self) -> &crate::subagents::runs::SubagentRuns {
        &self.subagents
    }

    pub(crate) fn tui_broker(&self) -> &mimir_plugin::TuiBrokerService {
        &self.tui_broker
    }

    pub(crate) fn footer_model_name(&self) -> Option<&str> {
        self.session.connection.as_ref().map(Connection::model_name)
    }

    pub(crate) fn footer_thinking_effort_label(&self) -> &'static str {
        self.session
            .connection
            .as_ref()
            .and_then(|connection| {
                self.session.config.thinking_effort.clamp_to(
                    &crate::session::ThinkingEffort::supported_for_model(
                        connection.thinking_toggle(),
                        connection.thinking_level_map(),
                    ),
                )
            })
            .map_or("default", |effort| effort.as_str())
    }

    pub(crate) fn footer_git_branch(&self) -> Option<&str> {
        self.git_branch.as_deref()
    }

    pub(crate) fn subagent_widget_mode(&self) -> crate::config::AgentWidgetMode {
        self.session.config.subagents.widget_mode
    }

    fn parent_request_is_active(&self) -> bool {
        self.controller().is_busy()
            && self.pending_shell_command.is_none()
            && self.pending_compression.is_none()
            && self.controller().presentation().stream_kind
                != Some(crate::session::ActiveStreamKind::TreeNavigation)
    }

    /// Returns a notice to print once the terminal is restored.
    pub(crate) async fn run(
        mut self,
        terminal: &mut TerminalHost,
    ) -> color_eyre::Result<Option<String>> {
        self.controller().mcp.start_connecting();
        let result = tokio::select! {
            biased;
            signal = tokio::signal::ctrl_c() => signal.map_err(Into::into),
            result = async {
                self.run_loop(terminal).await
            } => result,
        };
        // Restore the terminal before cleanup, but still join accepted work so plan persistence settles.
        let restore = terminal.restore().map_err(color_eyre::eyre::Error::from);
        let transitions = self.drain_session_transitions().await;
        if let Some(task) = self.catalog_refresh.take() {
            task.cancellation.cancel();
            let _ = task.handle.await;
        }
        self.model_work.drain().await;
        self.drain_stats_tasks().await;
        self.drain_sessions_tasks().await;
        self.drain_extension_tasks().await;
        self.drain_stream_cancellation_tasks().await;
        self.drain_follow_up_submissions().await;
        self.controller().detach_tui().await;
        let shutdown = self
            .attachment
            .release()
            .await
            .map_err(color_eyre::eyre::Error::msg);
        let shutdown = shutdown.and(transitions.map_err(color_eyre::eyre::Error::msg));
        match (result, restore, shutdown) {
            (Err(error), _, _) | (Ok(()), Err(error), _) => Err(error),
            (Ok(()), Ok(()), result) => result.map(|()| {
                self.exit_notice.take().or_else(|| {
                    self.state
                        .transcript
                        .has_user_turn()
                        .then(|| "Continue this conversation with: unsloth -c".to_string())
                })
            }),
        }
    }

    async fn run_loop(&mut self, terminal: &mut TerminalHost) -> color_eyre::Result<()> {
        let mut schedule = frame_schedule::FrameSchedule::default();
        let mut tui_changes = self.tui_broker().subscribe();
        let mut last_render_at = None;
        self.refresh_git_branch_if_due();
        while !self.state.view.should_quit {
            self.cancel_closed_overlay_queries();
            rebind_tui_changes(self.tui_broker(), &mut tui_changes);
            self.refresh_command_availability();
            let now = Instant::now();
            if schedule.take_due(now) {
                self.refresh_scheduled_state();
            }
            if self.resize_redraw.take_due(now) {
                self.state.request_redraw();
            }
            if self.state.view.dirty && !self.resize_redraw.blocks_draw() {
                if self.render_allowed(last_render_at) {
                    terminal.draw(self)?;
                    self.state.mark_clean();
                    if std::mem::take(&mut self.release_heap_after_draw) {
                        release_freed_heap();
                    }
                    let rendered_at = Instant::now();
                    last_render_at = Some(rendered_at);
                    self.resize_redraw.mark_rendered(rendered_at);
                } else if let Some(last) = last_render_at {
                    schedule.request(last + VISUAL_FRAME_INTERVAL);
                }
            }
            self.schedule_visual_deadline(&mut schedule);

            tokio::select! {
                biased;
                event = self.events.next() => self.handle_event(event?).await?,
                changed = tui_changes.changed() => {
                    if changed.is_ok() {
                        self.sync_tui_composer();
                        self.state.request_redraw();
                    }
                }
                () = frame_schedule::wait_until(schedule.deadline()) => {},
                update = self.updates.recv() => self.handle_session_update(update).await,
            }
        }
        Ok(())
    }

    fn schedule_visual_deadline(&self, schedule: &mut frame_schedule::FrameSchedule) {
        let now = Instant::now();
        if let Some(deadline) = self.retained_terminals.next_refresh(now) {
            schedule.request(deadline);
        }
        if self
            .state
            .view
            .text_selection
            .autoscroll_direction()
            .is_some()
            || self.state.active_thinking_animation_tick().is_some()
            || self.subagent_animation_active
            || self.tui_broker().has_visible_progress()
            || self.state.view.pending_tool_animation_visible
        {
            schedule.request(now + VISUAL_FRAME_INTERVAL);
        } else if self.state.view.is_streaming || self.is_compressing_context() {
            schedule.request(now + STREAMING_STATUS_INTERVAL);
        } else if self.subagents.has_active_work() {
            schedule.request(now + HIDDEN_SUBAGENT_POLL_INTERVAL);
        }
        if let Some(deadline) = self.resize_redraw.deadline() {
            schedule.request(deadline);
        }

        if !self.git_branch_refresh_in_flight {
            schedule.request(
                self.last_git_branch_refresh
                    .map_or(now, |last| last + GIT_BRANCH_REFRESH_INTERVAL),
            );
        }
    }

    fn render_allowed(&self, last_render_at: Option<Instant>) -> bool {
        if !self.controller().is_busy() && !self.state.view.is_streaming {
            return true;
        }
        last_render_at.is_none_or(|last| last.elapsed() >= VISUAL_FRAME_INTERVAL)
    }

    async fn handle_event(&mut self, event: Event) -> color_eyre::Result<()> {
        match event {
            // Input and app events redraw by default, so a handler never has to remember to.
            Event::Terminal(event, received_at) => match event {
                ratatui::termina::Event::Key(key_event) if should_handle_key_event(key_event) => {
                    self.handle_key_events(key_event).await?;
                    self.state.request_redraw();
                }
                ratatui::termina::Event::Paste(text) => {
                    self.handle_paste(&text).await;
                    self.state.request_redraw();
                }
                ratatui::termina::Event::Mouse(mouse_event) => {
                    let moved = matches!(
                        mouse_event.kind,
                        ratatui::termina::event::MouseEventKind::Moved
                    );
                    self.handle_mouse_event(mouse_event, received_at).await;
                    if !moved {
                        self.state.request_redraw();
                    }
                }
                ratatui::termina::Event::WindowResized(_)
                    if self.resize_redraw.request(Instant::now()) =>
                {
                    self.state.request_redraw();
                }
                _ => {}
            },
            Event::App(app_event) => {
                self.handle_app_event(app_event).await?;
                self.state.request_redraw();
            }
        }
        self.restore_failed_follow_up();
        self.sync_tui_composer();
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "central app event dispatcher is clearer as one exhaustive match"
    )]
    async fn handle_app_event(&mut self, app_event: AppEvent) -> color_eyre::Result<()> {
        match app_event {
            AppEvent::TransitionFinished { id, result } => self.finish_transition(id, *result),
            AppEvent::SessionCleanupFailed(error) => self
                .state
                .push_system(format!("Session cleanup failed: {error}")),

            AppEvent::HumanCommandFinished {
                id,
                session,
                result,
            } => {
                self.finish_human_command(&id, &session, result);
            }
            AppEvent::FollowUpSubmissionFinished { id, result } => {
                self.finish_follow_up_submission(&id, result).await;
            }
            AppEvent::StreamCancellationFinished {
                id,
                session,
                result,
            } => {
                self.finish_stream_cancellation(id, &session, result).await;
            }
            AppEvent::SubmitInput(prompt) => {
                self.disarm_quit();
                self.submit_prompt(prompt).await;
            }

            AppEvent::ClipboardPasteFinished { request_id, result } => {
                self.handle_clipboard_paste_finished(request_id, result);
            }
            AppEvent::PlanArtifactChanged { generation, path } => {
                self.handle_plan_artifact_changed(generation, &path);
            }
            AppEvent::PlanArtifactWatchFailed {
                generation,
                path,
                message,
            } => {
                self.handle_plan_artifact_watch_failed(generation, &path, &message);
            }
            AppEvent::GitBranchResolved { branch } => {
                self.git_branch_refresh_in_flight = false;
                if self.git_branch != branch {
                    self.git_branch = branch;
                    self.state.request_redraw();
                }
            }

            AppEvent::MentionSearchUpdated => {
                if let Some(snapshot) = self
                    .mention_file_search
                    .as_ref()
                    .and_then(FileReferenceSearchSession::drain_latest)
                {
                    self.state.mentions.update_snapshot(snapshot);
                    self.state.request_redraw();
                }
            }
            AppEvent::ComposerCompletionsFinished {
                request_id,
                session_id,
                revision,
                result,
            } => {
                self.handle_composer_completions_finished(
                    request_id,
                    &session_id,
                    revision,
                    result,
                );
            }

            AppEvent::SessionsLoaded { request_id, result } => {
                self.handle_sessions_loaded(request_id, result).await;
            }
            AppEvent::SessionsSearched {
                request_id,
                query,
                result,
            } => {
                self.handle_sessions_searched(request_id, &query, result)
                    .await;
            }

            AppEvent::ExtensionsFinished {
                request_id,
                session_id,
                result,
            } => {
                self.handle_extensions_finished(request_id, &session_id, *result)
                    .await;
            }
            AppEvent::StatsLoaded {
                request_id,
                session_id,
                result,
            } => {
                self.handle_stats_loaded(request_id, &session_id, *result)
                    .await;
            }
            AppEvent::ChatGptOAuthDeviceCodeStarted { request_id, info } => {
                self.handle_chatgpt_oauth_device_code_started(request_id, info);
            }
            AppEvent::ChatGptOAuthFinished { request_id, result } => {
                self.handle_chatgpt_oauth_finished(request_id, result);
            }

            AppEvent::LoginModelsFetched { request_id, result } => {
                self.handle_login_models_fetched(request_id, result);
            }
            AppEvent::ProviderRefreshPlanned {
                request_id,
                forced,
                drafts,
            } => {
                self.handle_provider_refresh_planned(request_id, forced, drafts);
            }
            AppEvent::ProviderModelsRefreshed {
                request_id,
                results,
            } => {
                self.handle_provider_models_refreshed(request_id, results);
            }

            AppEvent::StudioModelsRefreshed(result) => {
                self.handle_studio_models_refreshed(result);
            }
            AppEvent::ModelsDevCatalogRefreshed { result } => {
                self.handle_models_dev_catalog_refreshed(result);
            }
            AppEvent::ProviderReachabilityResolved {
                generation,
                provider,
                reachable,
            } => {
                self.handle_provider_reachability_resolved(generation, &provider, reachable);
            }
            AppEvent::TreeSnapshotLoaded {
                request_id,
                session_id,
                result,
            } => {
                self.handle_tree_snapshot_loaded(request_id, &session_id, result);
            }
            AppEvent::TreeForkFinished {
                request_id,
                source_session_id,
                result,
            } => {
                self.handle_tree_fork_finished(request_id, &source_session_id, *result)
                    .await?;
            }
            AppEvent::NewSession => {
                self.disarm_quit();
                self.start_new_session();
            }
            AppEvent::OpenTree => {
                self.disarm_quit();
                self.open_tree();
            }
            AppEvent::Cancel => {
                self.handle_cancel_app_event();
            }
            AppEvent::Quit => {
                self.cancel_pending_compression();
                self.cancel_pending_tree_fork_for_transition();
                self.state.quit();
            }
        }
        Ok(())
    }

    fn handle_cancel_app_event(&mut self) {
        if !self.pending_human_commands.is_empty() {
            for pending in self.pending_human_commands.values() {
                pending.cancellation.cancel();
            }
            return;
        }
        self.disarm_quit();
        if self.pending_compression.is_some() {
            self.cancel_pending_compression();
        } else if self.parent_request_is_active() {
            self.begin_agent_turn_cancel();
        } else {
            self.controller().cancel();
            self.state.cancel_stream();
        }
    }

    pub(super) fn cancel_pending_compression(&mut self) {
        if let Some(pending) = self.pending_compression.take() {
            pending.cancellation.cancel();
        }
    }

    pub(crate) fn is_compressing_context(&self) -> bool {
        self.pending_compression.is_some()
    }

    pub(crate) fn compression_elapsed(&self) -> Option<Duration> {
        self.pending_compression
            .as_ref()
            .map(|pending| pending.started_at.elapsed())
    }

    pub(crate) fn has_active_goal(&self) -> bool {
        self.goal_record()
            .is_some_and(|record| !record.phase.is_terminal())
    }

    pub(crate) fn goal_record(&self) -> Option<mimir_types::GoalRecord> {
        self.session
            .goal
            .as_ref()
            .and_then(|goal| goal.controller.snapshot())
    }

    pub(crate) fn goal_timing(&self) -> Option<crate::goal::GoalTiming> {
        let record = self.goal_record()?;
        if record.phase != mimir_types::GoalPhase::Active {
            return None;
        }
        self.session
            .goal_window
            .as_ref()
            .map(mimir_agent::ExecutionWindow::remaining)
            .map(crate::goal::GoalTiming::Remaining)
            .or_else(|| {
                (self.session.stream_goal.as_ref() == Some(&record.id)
                    && self.state.view.is_streaming)
                    .then(|| self.state.stream_elapsed())
                    .flatten()
                    .map(crate::goal::GoalTiming::Elapsed)
            })
    }

    pub(crate) const fn goal_view(&self) -> Option<&crate::goal::GoalViewState> {
        self.goal_view.as_ref()
    }

    pub(crate) fn goal_view_mut(&mut self) -> Option<&mut crate::goal::GoalViewState> {
        self.goal_view.as_mut()
    }

    pub(crate) fn open_goal_view(&mut self, record: mimir_types::GoalRecord) {
        self.goal_view = Some(crate::goal::GoalViewState::new(record));
    }

    pub(crate) fn close_goal_view(&mut self) {
        self.goal_view = None;
        self.state.request_redraw();
    }

    fn cancel_closed_overlay_queries(&mut self) {
        if !matches!(self.state.view.overlay, Overlay::Stats(_)) {
            self.cancel_stats();
        }
        if !matches!(self.state.view.overlay, Overlay::Sessions(_)) {
            self.cancel_sessions();
        }
        if !matches!(self.state.view.overlay, Overlay::Model(_)) {
            self.model_work.close_dialog();
        }
    }

    pub(super) fn next_background_request_id(&mut self) -> u64 {
        self.next_background_request_id = self.next_background_request_id.saturating_add(1);
        self.next_background_request_id
    }

    fn tui_commands_busy(&self) -> bool {
        self.controller().is_busy() || self.state.view.is_streaming
    }

    fn refresh_command_availability(&mut self) {
        let busy = self.tui_commands_busy();
        let mut changed = false;
        if let Overlay::Commands(menu) | Overlay::CommandMenu(menu) = &mut self.state.view.overlay {
            changed |= menu.set_busy(busy);
        }
        if let Some(menu) = &mut self.state.view.command_palette_return {
            changed |= menu.set_busy(busy);
        }
        if let Overlay::Agents(agents) = &mut self.state.view.overlay {
            changed |= agents.set_busy(busy);
        }
        if changed {
            self.state.request_redraw();
        }
    }

    fn open_commands(&mut self) {
        self.state.view.command_palette_return = None;
        self.state.view.overlay =
            Overlay::Commands(Box::new(crate::commands::CommandPalette::dialog(
                self.controller()
                    .command_snapshot()
                    .expect("attached TUI session is active"),
            )));
        self.refresh_command_availability();
    }

    fn toggle_warnings(&mut self) {
        self.state.view.overlay = if matches!(self.state.view.overlay, Overlay::Warnings(_)) {
            Overlay::None
        } else {
            Overlay::Warnings(Box::new(crate::state::WarningsOverlay::new(
                self.state.view.warnings.clone(),
            )))
        };
    }

    fn open_command_menu(&mut self) {
        self.state.view.command_palette_return = None;
        self.state.view.overlay =
            Overlay::CommandMenu(Box::new(crate::commands::CommandPalette::inline(
                self.controller()
                    .command_snapshot()
                    .expect("attached TUI session is active"),
            )));
        self.refresh_command_availability();
    }

    fn refresh_scheduled_state(&mut self) {
        self.refresh_retained_terminals(false);
        self.refresh_git_branch_if_due();
        self.subagent_animation_active = self.refresh_inline_subagents();
        self.sync_user_requests();
        self.refresh_agents_overlay();
        self.tick_streaming_status();
        self.tick_selection_autoscroll();
        if self.state.view.pending_tool_animation_visible
            || self.tui_broker().has_visible_progress()
        {
            self.state.request_redraw();
        }
    }

    fn refresh_inline_subagents(&mut self) -> bool {
        self.refresh_subagent_waiting();
        let (snapshots, widget_visibility) =
            crate::ui::subagents::tick_snapshots(self, self.state.view.root_area);
        for snapshot in snapshots {
            let shown_in_widget = widget_visibility.shows(&snapshot.id);
            let outcome = (snapshot.status.is_terminal() && !snapshot.background)
                .then(|| self.subagents.outcome(&snapshot.id).ok().flatten())
                .flatten();
            let terminal_output = outcome
                .as_ref()
                .and_then(|outcome| outcome.result.as_deref().or(outcome.error.as_deref()));
            let output = crate::ui::subagents::inline_progress(&snapshot, terminal_output);
            let animation_owner =
                if snapshot.status == crate::subagents::runs::SubagentRunStatus::Running {
                    if shown_in_widget {
                        crate::state::SubagentAnimationOwner::Widget
                    } else {
                        crate::state::SubagentAnimationOwner::Inline
                    }
                } else {
                    crate::state::SubagentAnimationOwner::None
                };
            self.state.update_live_subagent(
                snapshot.parent_invocation_id.as_deref(),
                &output,
                &snapshot.presentation(),
                animation_owner,
            );
        }
        if widget_visibility.animation_active {
            self.state.request_redraw();
        }
        widget_visibility.animation_active
    }

    fn tick_streaming_status(&mut self) {
        if self.state.view.is_streaming || self.is_compressing_context() {
            self.state.request_redraw();
        }
    }

    fn refresh_git_branch_if_due(&mut self) {
        if self.git_branch_refresh_in_flight {
            return;
        }

        let now = Instant::now();
        if self
            .last_git_branch_refresh
            .is_some_and(|last| now.duration_since(last) < GIT_BRANCH_REFRESH_INTERVAL)
        {
            return;
        }

        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        self.git_branch_refresh_in_flight = true;
        self.last_git_branch_refresh = Some(now);
        let cwd = self.session.config.cwd.clone();
        let sender = self.events.sender();
        handle.spawn(async move {
            let branch = mimir_tools::tool_primitives::git::current_branch(&cwd).await;
            let _ = sender.send(Event::App(AppEvent::GitBranchResolved { branch }));
        });
    }
}

fn should_handle_key_event(key_event: KeyEvent) -> bool {
    match key_event.kind {
        KeyEventKind::Press => true,
        KeyEventKind::Repeat => repeated_key_edits_text(key_event),
        KeyEventKind::Release => false,
    }
}

fn repeated_key_edits_text(key_event: KeyEvent) -> bool {
    if key_event.modifiers.contains(KeyModifiers::CONTROL) {
        return false;
    }

    matches!(
        key_event.code,
        KeyCode::Char(_)
            | KeyCode::Backspace
            | KeyCode::Delete
            | KeyCode::Left
            | KeyCode::Right
            | KeyCode::Up
            | KeyCode::Down
            | KeyCode::Home
            | KeyCode::End
    )
}
fn rebind_tui_changes(
    broker: &mimir_plugin::TuiBrokerService,
    receiver: &mut tokio::sync::watch::Receiver<u64>,
) {
    let current = broker.subscribe();
    if !receiver.same_channel(&current) {
        *receiver = current;
    }
}

#[cfg(test)]
impl Default for App {
    fn default() -> Self {
        Self::new()
    }
}

/// glibc keeps freed pages in per-thread arenas, so without a trim a session holds its peak as RSS.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn release_freed_heap() {
    static TRIM: HeapTrim = HeapTrim::new();
    TRIM.request(trim_allocator);
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn release_freed_heap() {}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn trim_allocator() {
    unsafe extern "C" {
        fn malloc_trim(pad: usize) -> std::ffi::c_int;
    }
    // SAFETY: malloc_trim only returns free allocator pages to the kernel.
    unsafe { malloc_trim(0) };
}

/// At most one trim thread runs; a request during it schedules one more pass.
#[cfg(any(test, all(target_os = "linux", target_env = "gnu")))]
struct HeapTrim(std::sync::atomic::AtomicU8);

#[cfg(any(test, all(target_os = "linux", target_env = "gnu")))]
impl HeapTrim {
    const IDLE: u8 = 0;
    const RUNNING: u8 = 1;
    const RERUN: u8 = 2;

    const fn new() -> Self {
        Self(std::sync::atomic::AtomicU8::new(Self::IDLE))
    }

    fn request(&'static self, trim: fn()) {
        use std::sync::atomic::Ordering;
        let (Ok(previous) | Err(previous)) =
            self.0
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |state| {
                    Some(if state == Self::IDLE {
                        Self::RUNNING
                    } else {
                        Self::RERUN
                    })
                });
        if previous != Self::IDLE {
            return;
        }
        let spawned = std::thread::Builder::new()
            .name("mimir-heap-trim".into())
            .spawn(move || {
                loop {
                    trim();
                    if self
                        .0
                        .compare_exchange(
                            Self::RUNNING,
                            Self::IDLE,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        break;
                    }
                    self.0.store(Self::RUNNING, Ordering::Release);
                }
            });
        if spawned.is_err() {
            self.0.store(Self::IDLE, Ordering::Release);
        }
    }
}
