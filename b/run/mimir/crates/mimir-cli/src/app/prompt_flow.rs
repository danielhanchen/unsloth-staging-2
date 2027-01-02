// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::app::events::AppEvent;
use crate::commands::{
    AcceptedCommand, CommandOutcome, SessionCommand, TuiCommand, init_run_input,
};
use crate::state::{InputMode, SubmittedPrompt, TextPart};

use crate::session::ThinkingEffort;

use super::App;

pub(super) struct PendingFollowUp {
    prompt: SubmittedPrompt,
    session_id: String,
    cancellation: tokio_util::sync::CancellationToken,
    task: tokio::task::JoinHandle<()>,
    completion: crate::runtime::controller::RequestCompletion,
    delivery: crate::runtime::controller::InputDelivery,
}

impl App {
    pub(super) async fn submit_prompt(&mut self, prompt: SubmittedPrompt) {
        if self.pending_compression.is_some() {
            if !self.state.restore_prompt_submission(&prompt) {
                self.restore_unused_images(Some(&prompt));
            }
            return;
        }

        if self.transition_pending() {
            if !self.state.restore_prompt_submission(&prompt) {
                self.restore_unused_images(Some(&prompt));
            }
            return;
        }
        if !self.prompt_images_supported(&prompt) {
            self.restore_unused_images(Some(&prompt));
            return;
        }

        if let Some(command) = self
            .controller()
            .command_snapshot()
            .expect("attached TUI session is active")
            .accept(prompt.text())
        {
            match command {
                Ok(command) => self.execute_accepted_command(command, Some(prompt)).await,
                Err(error) => {
                    self.state.push_system(error.to_string());
                    self.restore_unused_images(Some(&prompt));
                }
            }
            return;
        }

        if self.controller().is_busy() || self.controller().has_queued_inputs() {
            self.enqueue_follow_up(prompt, crate::runtime::controller::InputDelivery::Realtime);
        } else {
            self.start_agent_prompt(prompt);
        }
    }
    pub(super) fn prompt_images_supported(&mut self, prompt: &SubmittedPrompt) -> bool {
        if !prompt.has_images() {
            return true;
        }
        let Some(connection) = self.session.connection.as_ref() else {
            return true;
        };
        if connection.model_supports_image_input() {
            return true;
        }

        let message = format!(
            "Model {} does not support image inputs. Remove images or switch models.",
            connection.display_label()
        );
        self.state.push_system(message);
        false
    }

    pub(super) fn start_agent_prompt(&mut self, prompt: SubmittedPrompt) {
        // A missing or broken plan file is reported; the prompt still runs, and the next proposal replaces the file.
        if self.should_reload_plan_before_prompt() {
            self.reload_current_plan();
        }
        let input = prompt.into_agent_input();
        self.start_agent_input(input);
    }

    pub(super) fn start_agent_input(&mut self, input: mimir_agent::RunInput) -> bool {
        self.start_agent_input_with_user_echo(input, true)
    }

    fn start_agent_input_with_user_echo(
        &mut self,
        input: mimir_agent::RunInput,
        echo_user: bool,
    ) -> bool {
        if echo_user {
            let prompt = TextPart::new(
                input.visible_text(),
                input.selected_mention_ranges().cloned(),
            );
            self.state.push_user(prompt.clone());
            self.pending_turn_input_echo = Some(prompt);
        }
        if self.session.runtime_state.is_none() {
            self.state
                .push_system("No model is set up yet. Choose one with /model.");
            return false;
        }
        let lease = match self.controller().acquire_prompt() {
            Ok(lease) => lease,
            Err(error) => {
                self.state.fail_stream(error);
                return false;
            }
        };
        lease.spawn(input, None, None);
        self.subagent_wait_eligible = false;
        self.state.transcript.set_subagent_waiting(0);
        if self.state.is_plan_mode() {
            self.state.plan.mark_proposal_pending();
        }
        self.state.begin_parent_agent_execution();
        self.state.begin_stream();
        true
    }

    pub(super) fn restore_follow_up_input(&mut self, input: &mimir_agent::RunInput) {
        self.state.prompt.prepend_run_input(input);
        self.cancel_composer_completion();
        self.state.mentions.close();
        self.state.request_redraw();
    }

    pub(super) async fn edit_latest_follow_up(&mut self) {
        let Some(input) = self.controller().withdraw_latest_follow_up() else {
            return;
        };
        self.restore_follow_up_input(&input);
        self.reconcile_pending_guidance();
        if let Err(error) = self.controller().flush_cancelled_requests().await {
            self.state.push_system(error);
        }
    }

    pub(super) fn enqueue_follow_up(
        &mut self,
        prompt: SubmittedPrompt,
        delivery: crate::runtime::controller::InputDelivery,
    ) {
        let id = format!("prompt-{}", mimir_memory::new_session_id());
        let input = prompt.clone().into_agent_input();
        let controller = self.controller().clone();
        let submission = match controller.prepare_submission(input, delivery, id.clone()) {
            Ok(submission) => submission,
            Err(error) => {
                self.failed_follow_ups
                    .push_back((self.session.config.id.clone(), prompt));
                self.state.push_system(format!("Follow-up not accepted: {error}. The submitted draft will return when the composer is empty."));
                self.restore_failed_follow_up();
                return;
            }
        };
        let completion = controller.observe_request_completion(&id);
        let sender = self.events.sender();
        let cancellation = controller.command_token();
        let cancel = cancellation.clone();
        let request_id = id.clone();
        let task = tokio::spawn(async move {
            // Accepted input must finish persisting even when interrupted before the first poll.
            let result = match submission.persist().await {
                Ok(_) if cancel.is_cancelled() => {
                    controller.cancel_request(&request_id).await.map(|_| ())
                }
                Ok(_) => Ok(()),
                Err(error) => Err(error.to_string()),
            };
            let _ = sender.send(crate::app::events::Event::App(
                AppEvent::FollowUpSubmissionFinished {
                    id: request_id,
                    result,
                },
            ));
        });
        self.pending_follow_up_submissions.insert(
            id,
            PendingFollowUp {
                prompt,
                session_id: self.session.config.id.clone(),
                cancellation,
                task,
                completion,
                delivery,
            },
        );
        self.reconcile_pending_guidance();
    }

    pub(super) async fn finish_follow_up_submission(
        &mut self,
        id: &str,
        result: Result<(), String>,
    ) {
        let Some(pending) = self.pending_follow_up_submissions.remove(id) else {
            return;
        };
        let _ = pending.task.await;
        if let Err(error) = result {
            self.state.discard_pending_input(id);
            if !pending.cancellation.is_cancelled() {
                self.failed_follow_ups
                    .push_back((pending.session_id, pending.prompt));
                self.state.push_system(format!("Follow-up not saved: {error}. The submitted draft will return when the composer is empty."));
                self.restore_failed_follow_up();
            }
        }
        self.reconcile_pending_guidance();
    }

    pub(super) fn restore_failed_follow_up(&mut self) {
        if !self.state.input_is_empty() {
            return;
        }
        let Some(index) = self
            .failed_follow_ups
            .iter()
            .position(|(session, _)| session == &self.session.config.id)
        else {
            return;
        };
        if self
            .state
            .restore_prompt_submission(&self.failed_follow_ups[index].1)
        {
            self.failed_follow_ups.remove(index);
        }
    }

    pub(super) async fn drain_follow_up_submissions(&mut self) {
        for (_, pending) in self.pending_follow_up_submissions.drain() {
            pending.cancellation.cancel();
            let _ = pending.task.await;
        }
    }

    pub(super) fn reconcile_pending_guidance(&mut self) {
        let controller = self.controller();
        let mut inputs = controller
            .follow_ups
            .pending_inputs()
            .into_iter()
            .map(|input| {
                (
                    input
                        .prompt_command_id()
                        .expect("queued input has an id")
                        .to_string(),
                    TextPart::new(
                        input.visible_text(),
                        input.selected_mention_ranges().cloned(),
                    ),
                    input.prompt_intent(),
                )
            })
            .collect::<Vec<_>>();
        for (id, pending) in &self.pending_follow_up_submissions {
            if pending.session_id == self.session.config.id
                && !pending.cancellation.is_cancelled()
                && !pending.completion.is_finished()
                && !pending.task.is_finished()
                && !controller.follow_ups.contains(id)
            {
                let input = pending.prompt.clone().into_agent_input();
                inputs.push((
                    id.clone(),
                    TextPart::new(
                        input.visible_text(),
                        input.selected_mention_ranges().cloned(),
                    ),
                    if pending.delivery == crate::runtime::controller::InputDelivery::Realtime {
                        mimir_types::PromptIntent::RealtimeFollowUp
                    } else {
                        input.prompt_intent()
                    },
                ));
            }
        }
        self.state.transcript.replace_pending_inputs(inputs);
        self.state.request_redraw();
    }

    pub(super) fn handle_steering_applied(&mut self, command_id: Option<&str>, visible_text: &str) {
        let Some(id) = command_id else {
            return;
        };
        // This event follows the preceding model/tool work and durable history insertion.
        if self.state.transcript.commit_assistant() {
            self.state.stats.record_assistant_turn();
        }
        if !self.state.promote_pending_input(id) {
            self.state.push_user(visible_text);
        }
    }

    pub(super) async fn cancel_pending_follow_ups(&mut self) {
        for (id, pending) in &self.pending_follow_up_submissions {
            if pending.session_id == self.session.config.id {
                pending.cancellation.cancel();
                self.state.discard_pending_input(id);
            }
        }
        for id in self.controller().cancel_queued_inputs() {
            self.state.discard_pending_input(&id);
        }
        if let Err(error) = self.controller().flush_cancelled_requests().await {
            self.state.push_system(error);
        }
    }

    pub(super) fn refresh_subagent_waiting(&mut self) {
        let eligible = self.subagent_wait_eligible
            && self.session.stream_kind.is_none()
            && self.controller().is_busy()
            && self.session.runtime_state.is_some()
            && !self.transition_pending()
            && self.pending_compression.is_none()
            && !self.controller().has_queued_inputs()
            && self
                .goal_record()
                .is_none_or(|record| record.phase == mimir_types::GoalPhase::Active)
            && !self.state.plan.lifecycle().is_some_and(|lifecycle| {
                lifecycle.status == mimir_memory::PlanLifecycleStatus::ReviewPending
            });
        let remaining = if eligible {
            self.subagents
                .snapshots()
                .iter()
                .filter(|worker| worker.background && !worker.status.is_terminal())
                .count()
        } else {
            0
        };
        self.state.transcript.set_subagent_waiting(remaining);
    }

    pub(super) fn handle_subagent_completed(&mut self, run_id: &str) {
        if !self.subagents.completion_is_pending(run_id) {
            return;
        }
        let Ok(Some(outcome)) = self.subagents.outcome(run_id) else {
            return;
        };

        let Some(completion) = crate::subagents::runs::completion_context(
            &outcome,
            crate::subagents::runs::COMPLETION_PREVIEW_CHARS,
        ) else {
            return;
        };
        self.state
            .transcript
            .record_subagent_completion(completion, false);
        self.state.request_redraw();
    }

    fn should_reload_plan_before_prompt(&self) -> bool {
        self.session.runtime_state.is_some()
            && self.state.is_plan_mode()
            && self.state.plan.tracked_artifact().is_some()
            && !self.state.plan.is_implementing()
    }

    pub(super) fn handle_compression_finished(
        &mut self,
        request_id: &str,
        session_id: &str,
        result: Result<mimir_agent::HistoryCompressionOutcome, String>,
    ) {
        let settles_pending = matches!(
            self.pending_compression.as_ref(),
            Some(pending)
                if pending.completion.id() == request_id && pending.session_id == session_id
        );
        if settles_pending {
            self.pending_compression = None;
        }
        if session_id != self.session.config.id {
            return;
        }
        // Compression ends without a finished run, so nothing else clears the streaming indicator.
        if self.pending_compression.is_none() && !self.controller().is_busy() {
            self.state.view.finish_stream();
        }
        if !settles_pending {
            return;
        }
        match result {
            // Projection and checkpoint events own the visible completion notice.
            Ok(_) => {}
            Err(error) => {
                self.state
                    .push_system(format!("Error compressing context: {error}"));
            }
        }
    }

    pub(super) async fn execute_accepted_command(
        &mut self,
        command: AcceptedCommand,
        prompt: Option<SubmittedPrompt>,
    ) {
        if !command.is_available(self.tui_commands_busy()) {
            self.state.push_system(
                "This command requires an idle session. Finish or cancel the active task first.",
            );
            self.restore_unused_images(prompt.as_ref());
            return;
        }

        let images = prompt
            .as_ref()
            .map(|prompt| prompt.clone().into_agent_input());
        if let Err(error) = self.controller().validate_command_images(
            &command,
            images.as_ref().map_or(&[], mimir_agent::RunInput::images),
        ) {
            self.state.push_system(error);
            self.restore_unused_images(prompt.as_ref());
            return;
        }
        if let Some(prompt) = prompt.as_ref().filter(|prompt| prompt.has_images()) {
            self.state.prompt.retain_submission(prompt);
        }
        self.sync_tui_input();
        if !command.is_native() {
            let controller = self.controller().clone();
            let session = std::sync::Arc::downgrade(&controller);
            let token = controller.command_token();
            let id = mimir_memory::new_session_id();
            self.pending_human_commands.insert(
                id.clone(),
                super::PendingHumanCommand {
                    cancellation: token.clone(),
                    prompt,
                },
            );
            let sender = self.events.sender();
            tokio::spawn(async move {
                let result = controller
                    .execute_human_command(
                        command,
                        &token,
                        images.as_ref().map_or(&[], mimir_agent::RunInput::images),
                        None,
                    )
                    .await;
                let _ = sender.send(super::Event::App(AppEvent::HumanCommandFinished {
                    id,
                    session,
                    result,
                }));
            });
            return;
        }

        match command.dispatch().await {
            Ok(CommandOutcome::Native(command)) => {
                if !matches!(
                    &command,
                    TuiCommand::Session(
                        SessionCommand::Plan { task: Some(_) }
                            | SessionCommand::Init { .. }
                            | SessionCommand::Goal(crate::commands::GoalCommand::Start { .. })
                    )
                ) {
                    self.restore_unused_images(prompt.as_ref());
                }
                self.execute_tui_command(command, prompt).await;
            }
            Ok(CommandOutcome::Display(message)) | Err(message) => {
                self.state.push_system(message);
                self.restore_unused_images(prompt.as_ref());
            }
            Ok(CommandOutcome::Handled) => {
                self.restore_unused_images(prompt.as_ref());
            }
            Ok(CommandOutcome::Submit { .. }) => {
                self.state
                    .push_system("Native command returned a guest submission");
                self.restore_unused_images(prompt.as_ref());
            }
        }
    }

    pub(super) fn finish_human_command(
        &mut self,
        id: &str,
        session: &std::sync::Weak<crate::runtime::controller::SessionController>,
        result: Result<crate::runtime::controller::CommandCompletion, String>,
    ) {
        use crate::runtime::controller::CommandCompletion;
        let Some(pending) = self.pending_human_commands.remove(id) else {
            return;
        };
        if !session
            .upgrade()
            .is_some_and(|session| std::sync::Arc::ptr_eq(&session, self.controller()))
        {
            return;
        }
        if !matches!(result, Ok(CommandCompletion::Submitted { .. })) {
            self.restore_unused_images(pending.prompt.as_ref());
        }
        match result {
            Ok(CommandCompletion::Handled | CommandCompletion::Submitted { .. }) => {}
            Ok(CommandCompletion::Display(message)) | Err(message) => {
                self.state.push_system(message);
            }
        }
    }

    fn restore_unused_images(&mut self, prompt: Option<&SubmittedPrompt>) {
        let Some(prompt) = prompt.filter(|prompt| prompt.has_images()) else {
            return;
        };
        if self.state.restore_prompt_submission(prompt) {
            self.state
                .push_system("The images were not submitted. The draft was restored.");
        } else {
            self.state.prompt.retain_submission(prompt);
            self.state.push_system(
                "The images were not submitted. The image draft is saved in input history. When the composer is empty, press Up to recover it.",
            );
        }
    }

    pub(super) async fn execute_tui_command(
        &mut self,
        command: TuiCommand,
        prompt: Option<SubmittedPrompt>,
    ) {
        match command {
            TuiCommand::Model => self.open_model_settings(),
            TuiCommand::Settings => self.open_settings(),
            TuiCommand::Session(command) => self.execute_session_command(command, prompt).await,
            TuiCommand::New => self.events.send(AppEvent::NewSession),
            TuiCommand::Sessions => self.open_sessions(),
            TuiCommand::Agents => self.open_agents(),
            TuiCommand::Tree => self.events.send(AppEvent::OpenTree),

            TuiCommand::Stats => self.open_stats(),
            TuiCommand::Extensions => self.open_extensions(),
            TuiCommand::Mcp(command) => self.run_mcp_command(command),
            TuiCommand::Ps => self.show_retained_terminals(),
            TuiCommand::Warnings => self.toggle_warnings(),
            TuiCommand::Help => self.show_keymaps(),
            TuiCommand::Effort(effort) => {
                self.handle_thinking_effort_command(effort.as_deref().unwrap_or_default());
            }
            TuiCommand::Quit => self.events.send(AppEvent::Quit),
        }
    }

    pub(super) async fn execute_session_command(
        &mut self,
        command: SessionCommand,
        prompt: Option<SubmittedPrompt>,
    ) {
        let image_draft = prompt
            .as_ref()
            .filter(|prompt| prompt.has_images())
            .cloned();
        let input = match (&command, prompt) {
            (SessionCommand::Goal(command), Some(prompt)) => command
                .start_objective()
                .and_then(|objective| prompt.lower_command_argument(objective, ""))
                .map_or_else(
                    || mimir_agent::RunInput::new(""),
                    SubmittedPrompt::into_agent_input,
                ),
            (SessionCommand::Init { focus: Some(focus) }, Some(prompt)) => {
                let template = init_run_input(Some(focus));
                let prefix = template
                    .visible_text()
                    .strip_suffix(focus)
                    .expect("init template ends with user focus");
                prompt
                    .lower_command_argument(focus, prefix)
                    .expect("parsed init focus is the submitted prompt suffix")
                    .into_agent_input()
            }
            (SessionCommand::Plan { task: Some(task) }, Some(prompt)) => prompt
                .lower_command_argument(task, "")
                .expect("parsed plan task is the submitted prompt suffix")
                .into_agent_input(),
            (_, Some(prompt)) => prompt.into_agent_input(),
            (_, None) => mimir_agent::RunInput::new(""),
        };
        let action = crate::runtime::controller::lower_session_command(command, input);
        let result = self.controller().execute_session_action(action).await;
        match result {
            Ok(crate::runtime::controller::SessionCommandCompletion::Reloaded(message)) => {
                self.state.push_system(message);
            }
            Ok(crate::runtime::controller::SessionCommandCompletion::CompressionStarted {
                completion,
                cancellation,
            }) => {
                self.pending_compression = Some(super::PendingCompression {
                    completion,
                    session_id: self.session.config.id.clone(),
                    cancellation,
                    started_at: std::time::Instant::now(),
                });
            }
            Ok(crate::runtime::controller::SessionCommandCompletion::Goal {
                record,
                request_id,
                show,
            }) => {
                if request_id.is_some() {
                    self.close_goal_view();
                    self.state.set_input_mode(InputMode::Chat);
                    self.state.set_status_items(Vec::new());
                } else if let Some(record) = record {
                    if show {
                        self.open_goal_view(record);
                    } else {
                        self.state.push_system(crate::goal::render(&record));
                    }
                } else {
                    self.state.push_system("No goal exists in this session.");
                }
            }
            Ok(crate::runtime::controller::SessionCommandCompletion::ModeChanged(mode)) => {
                self.present_session_mode(mode);
            }
            Ok(crate::runtime::controller::SessionCommandCompletion::Submitted {
                mode,
                input,
                ..
            }) => {
                self.present_session_mode(mode);
                self.present_submitted_input(&input, true);
            }
            Ok(crate::runtime::controller::SessionCommandCompletion::NoAgent { mode, input }) => {
                if let Some(mode) = mode {
                    self.present_session_mode(mode);
                }
                if let Some(input) = input.as_ref() {
                    self.present_submitted_input(input, false);
                }
                self.state
                    .push_system("No model is set up yet. Choose one with /model.");
                self.restore_unused_images(image_draft.as_ref());
            }
            Err(error) => {
                self.state.push_system(error);
                self.restore_unused_images(image_draft.as_ref());
            }
        }
    }

    fn present_session_mode(&mut self, mode: mimir_agent::SessionMode) {
        match mode {
            mimir_agent::SessionMode::Plan => {
                self.state.set_input_mode(InputMode::Plan);
                if !self.state.plan.review_is_pending() {
                    self.state.plan.begin_planning();
                }
            }
            mimir_agent::SessionMode::Build => {
                self.state.set_input_mode(InputMode::Chat);
                self.state.plan.finish_planning();
            }
        }
    }

    fn present_submitted_input(&mut self, input: &mimir_agent::RunInput, streaming: bool) {
        let prompt = TextPart::new(
            input.visible_text(),
            input.selected_mention_ranges().cloned(),
        );
        self.state.push_user(prompt.clone());
        self.pending_turn_input_echo = Some(prompt);
        if !streaming {
            return;
        }
        self.subagent_wait_eligible = false;
        self.state.transcript.set_subagent_waiting(0);
        if self.state.is_plan_mode() {
            self.state.plan.mark_proposal_pending();
        }
        self.state.begin_parent_agent_execution();
        self.state.begin_stream();
    }

    fn handle_thinking_effort_command(&mut self, effort: &str) {
        let effort = effort.trim();
        if effort.is_empty() {
            self.cycle_thinking_effort_from_command();
            return;
        }

        let Some(requested) = ThinkingEffort::parse(effort) else {
            let message =
                "Unknown thinking effort. Use off, minimal, low, medium, high, xhigh, or max.";
            self.state.push_system(message);
            return;
        };

        self.set_thinking_effort_from_command(requested);
    }

    fn cycle_thinking_effort_from_command(&mut self) {
        let Some(effort) = self.next_thinking_effort_for_current_model() else {
            self.say_no_reasoning_controls();
            return;
        };
        self.set_thinking_effort_from_command(effort);
    }

    fn set_thinking_effort_from_command(&mut self, requested: ThinkingEffort) {
        let Some(effort) = self.clamp_thinking_effort_for_current_model(requested) else {
            self.say_no_reasoning_controls();
            return;
        };
        let message = thinking_effort_command_message(requested, effort);
        self.set_thinking_effort(effort, Some(message));
    }

    /// The chat template of the selected local server has a thinking switch that
    /// nobody has used yet.
    pub(super) fn server_offers_thinking_switch(&self) -> bool {
        self.session
            .connection
            .as_ref()
            .zip(self.session.config.thinking_switch.as_ref())
            .is_some_and(|(connection, (provider, model))| {
                connection.provider_id() == provider
                    && connection.model() == model
                    && !connection.thinking_toggle()
            })
    }

    fn say_no_reasoning_controls(&mut self) {
        let local = self.session.connection.as_ref().is_some_and(|connection| {
            crate::llm::connection::registry_for_session(&self.session.config)
                .provider(connection.provider_id())
                .is_some_and(|provider| crate::llm::connection::is_local_server(&provider.base_url))
        });
        let message = if local {
            format!(
                "Mimir does not know how to switch thinking for this model. For a local server, add this to the model in {}:\n\"reasoning\": true, \"reasoningOptions\": [{{\"type\": \"toggle\"}}]\nThen /effort off and /effort high work in the next session.",
                self.config_store.config_store().models_path().display()
            )
        } else {
            "This model has no declared reasoning controls.".to_string()
        };
        self.state.push_system(message);
    }

    fn next_thinking_effort_for_current_model(&self) -> Option<ThinkingEffort> {
        let current = self.session.config.thinking_effort;
        let Some(connection) = self.session.connection.as_ref() else {
            return Some(current.next());
        };
        current.next_for_model(
            connection.thinking_toggle() || self.server_offers_thinking_switch(),
            connection.thinking_level_map(),
        )
    }

    fn clamp_thinking_effort_for_current_model(
        &self,
        effort: ThinkingEffort,
    ) -> Option<ThinkingEffort> {
        let Some(connection) = self.session.connection.as_ref() else {
            return Some(effort);
        };
        effort.clamp_to(&ThinkingEffort::supported_for_model(
            connection.thinking_toggle() || self.server_offers_thinking_switch(),
            connection.thinking_level_map(),
        ))
    }

    pub(super) fn toggle_plan_mode(&mut self) {
        if self.transition_pending() {
            return;
        }
        let mode = self.state.toggle_plan_mode();
        self.state.plan.close_view();
        self.state.request_redraw();
        self.configure_mode_in_background();
        match mode {
            InputMode::Plan => self.state.plan.begin_planning(),
            InputMode::Chat | InputMode::Shell => self.state.plan.finish_planning(),
        }
    }

    fn configure_mode_in_background(&mut self) {
        self.configure_in_background(
            crate::runtime::config::SessionConfigChange {
                mode: Some(self.session_mode()),
                ..Default::default()
            },
            "Ready".to_string(),
            false,
        );
    }

    pub(super) async fn set_input_mode(&mut self, mode: InputMode) {
        self.state.set_input_mode(mode);
        self.sync_agent_mode().await;
    }

    pub(super) async fn sync_agent_mode(&mut self) {
        if let Err(error) = self
            .controller()
            .configure(crate::runtime::config::SessionConfigChange {
                mode: Some(self.session_mode()),
                ..Default::default()
            })
            .await
        {
            self.state.push_system(error);
        }
    }

    pub(super) fn session_mode(&self) -> mimir_agent::SessionMode {
        if self.state.is_plan_mode() {
            mimir_agent::SessionMode::Plan
        } else {
            mimir_agent::SessionMode::Build
        }
    }
}

fn thinking_effort_command_message(requested: ThinkingEffort, effective: ThinkingEffort) -> String {
    if requested == effective {
        return format!("Thinking effort switched to {}", effective.as_str());
    }
    format!(
        "Thinking effort switched to {} (mapped from {})",
        effective.as_str(),
        requested.as_str()
    )
}
