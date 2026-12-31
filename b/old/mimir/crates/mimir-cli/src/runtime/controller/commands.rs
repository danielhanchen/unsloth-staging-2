// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Human commands are control-plane work, not owners of the model prompt lease.
use std::sync::Arc;

use base64::Engine as _;
use mimir_agent::{RunImage, RunInput, RunSubagentMention, SessionMode};
use mimir_plugin::session_control as api;
use tokio_util::sync::CancellationToken;

use super::SessionController;
use crate::commands::{AcceptedCommand, CommandOutcome, CommandRegistryError};

fn command_error(error: String) -> api::SessionError {
    if error.contains("already active")
        || error.contains("already queued")
        || error == "session admission is reserved for configuration or maintenance"
    {
        api::SessionError::Busy(error)
    } else {
        api::SessionError::Failed(error)
    }
}

// Bound a user turn below common provider payload limits.
pub(crate) const MAX_PROMPT_IMAGES: usize = 4;

#[derive(Debug)]
pub(crate) enum SessionCommandAction {
    ReloadPlugins,
    Compress,
    Goal {
        command: crate::commands::GoalCommand,
        input: Option<RunInput>,
    },
    SetMode(mimir_agent::SessionMode),
    Start {
        mode: mimir_agent::SessionMode,
        input: RunInput,
    },
}

pub(crate) fn lower_session_command(
    command: crate::commands::SessionCommand,
    input: RunInput,
) -> SessionCommandAction {
    match command {
        crate::commands::SessionCommand::PluginsReload => SessionCommandAction::ReloadPlugins,
        crate::commands::SessionCommand::Compress => SessionCommandAction::Compress,
        crate::commands::SessionCommand::Goal(command) => {
            let start = command
                .start_objective()
                .map(|objective| input.with_visible_text(objective));
            SessionCommandAction::Goal {
                command,
                input: start,
            }
        }
        crate::commands::SessionCommand::Plan { task: None } => {
            SessionCommandAction::SetMode(mimir_agent::SessionMode::Plan)
        }
        crate::commands::SessionCommand::Plan { task: Some(task) } => SessionCommandAction::Start {
            mode: mimir_agent::SessionMode::Plan,
            input: input.with_visible_text(task),
        },
        crate::commands::SessionCommand::Init { focus } => {
            let expanded = crate::commands::init_run_input(focus.as_deref());
            let input = if input
                .visible_text()
                .starts_with("## [INIT] Project Guidelines")
            {
                input.with_task_intent(mimir_agent::TaskIntent::Task)
            } else {
                input
                    .with_visible_text(expanded.visible_text())
                    .with_task_intent(mimir_agent::TaskIntent::Task)
            };
            SessionCommandAction::Start {
                mode: mimir_agent::SessionMode::Build,
                input,
            }
        }
    }
}

#[derive(Debug)]
pub(crate) enum SessionCommandCompletion {
    Reloaded(String),
    CompressionStarted {
        completion: RequestCompletion,
        cancellation: CancellationToken,
    },
    Goal {
        record: Option<mimir_types::GoalRecord>,
        request_id: Option<String>,
        show: bool,
    },
    ModeChanged(mimir_agent::SessionMode),
    Submitted {
        request_id: String,
        mode: mimir_agent::SessionMode,
        input: RunInput,
    },
    NoAgent {
        mode: Option<mimir_agent::SessionMode>,
        input: Option<RunInput>,
    },
}

#[derive(Debug)]
pub(crate) enum CommandCompletion {
    Handled,
    Display(String),
    Submitted {
        id: String,
        updates: super::delivery::DeliveryReceiver,
        completion: RequestCompletion,
    },
}

type RequestOutcome = Result<super::PromptOutcome, super::PromptError>;
pub(super) type RequestCompletions = std::collections::HashMap<
    String,
    tokio::sync::watch::Sender<Option<(Option<u64>, RequestOutcome)>>,
>;

/// Dropping this never cancels accepted work.
#[derive(Clone, Debug)]
pub(crate) struct RequestCompletion {
    controller: std::sync::Weak<SessionController>,
    id: String,
    receiver: tokio::sync::watch::Receiver<Option<(Option<u64>, RequestOutcome)>>,
}

impl RequestCompletion {
    pub(crate) fn id(&self) -> &str {
        &self.id
    }

    /// The lifecycle lock fences receipt publication after the terminal ring write.
    pub(crate) fn is_settled_at(&self, sequence: u64) -> bool {
        let Some(controller) = self.controller.upgrade() else {
            return false;
        };
        let _lifecycle = controller
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned");
        self.receiver
            .borrow()
            .as_ref()
            .is_some_and(|(settled, _)| settled.is_some_and(|settled| settled <= sequence))
    }

    pub(crate) fn is_finished(&self) -> bool {
        let Some(controller) = self.controller.upgrade() else {
            return self.receiver.borrow().is_some();
        };
        let _lifecycle = controller
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned");
        self.receiver.borrow().is_some()
    }

    pub(crate) async fn outcome(&mut self) -> Result<RequestOutcome, String> {
        loop {
            if let Some((_, outcome)) = self.receiver.borrow_and_update().clone() {
                return Ok(outcome);
            }
            self.receiver
                .changed()
                .await
                .map_err(|_| "request completion publisher stopped".to_string())?;
        }
    }
}

impl Drop for RequestCompletion {
    fn drop(&mut self) {
        if let Some(controller) = self.controller.upgrade() {
            let mut observers = controller
                .request_completions
                .lock()
                .expect("request completions mutex poisoned");
            if observers
                .get(&self.id)
                .is_some_and(|sender| sender.receiver_count() == 1)
            {
                observers.remove(&self.id);
            }
        }
    }
}

impl SessionController {
    pub(crate) fn observe_request_completion(self: &Arc<Self>, id: &str) -> RequestCompletion {
        let mut observers = self
            .request_completions
            .lock()
            .expect("request completions mutex poisoned");
        let receiver = observers
            .entry(id.to_string())
            .or_insert_with(|| tokio::sync::watch::channel(None).0)
            .subscribe();
        RequestCompletion {
            controller: Arc::downgrade(self),
            id: id.to_string(),
            receiver,
        }
    }

    pub(super) fn complete_request_observer(
        &self,
        id: &str,
        outcome: &RequestOutcome,
        sequence: Option<u64>,
    ) {
        if let Some(sender) = self
            .request_completions
            .lock()
            .expect("request completions mutex poisoned")
            .remove(id)
        {
            sender.send_replace(Some((sequence, outcome.clone())));
        }
    }
}

pub(crate) fn plugin_input(
    input: api::Input,
    subagents: &[api::SubagentDescription],
    mode: SessionMode,
    cwd: Option<&std::path::Path>,
) -> Result<RunInput, String> {
    if input
        .references
        .len()
        .saturating_add(input.skills.len())
        .saturating_add(input.subagent_mentions.len())
        > 64
    {
        return Err("too many selected mentions".into());
    }
    let references = input
        .references
        .iter()
        .map(|selection| {
            crate::file_reference::project::selection(
                cwd.ok_or("file references require a live project")?,
                &input.text,
                selection,
            )
        })
        .collect::<Result<Vec<_>, String>>()?;
    if input.text.trim().is_empty() && input.images.is_empty() {
        return Err("prompt is empty".into());
    }
    let skills = input
        .skills
        .into_iter()
        .map(|selection| super::plugin::selected_skill_from_selection(&input.text, selection))
        .collect::<Result<Vec<_>, _>>()?;
    if input.subagent_mentions.len() > 64 {
        return Err("too many subagent mentions".into());
    }
    let mut ranges = skills
        .iter()
        .filter_map(|skill| skill.text_range().cloned())
        .collect::<Vec<_>>();
    let mentions = input
        .subagent_mentions
        .into_iter()
        .map(|selection| {
            let definition = subagents
                .iter()
                .find(|definition| definition.name == selection.name)
                .ok_or_else(|| format!("unknown or unavailable subagent '{}'", selection.name))?;
            if mode == SessionMode::Plan && !definition.plan_eligible {
                return Err(format!(
                    "Subagent '{}' is not Plan-eligible",
                    definition.name
                ));
            }
            let start = usize::try_from(selection.text_range.start)
                .map_err(|_| "subagent selection range is outside the input")?;
            let end = usize::try_from(selection.text_range.end)
                .map_err(|_| "subagent selection range is outside the input")?;
            let visible = format!("@{}", definition.name);
            if start >= end || input.text.get(start..end) != Some(visible.as_str()) {
                return Err("subagent selection range does not match visible @name".into());
            }
            ranges.push(start..end);
            Ok(RunSubagentMention::new(
                visible,
                definition.name.clone(),
                definition.description.clone(),
                Some(start..end),
            ))
        })
        .collect::<Result<Vec<_>, String>>()?;
    ranges.extend(references.iter().map(|(_, range)| range.clone()));
    ranges.sort_unstable_by_key(|range| range.start);
    if ranges.windows(2).any(|pair| pair[0].end > pair[1].start) {
        return Err("selected mention ranges overlap".into());
    }
    let images = input.images.into_iter().enumerate().map(|(index, image)| {
        RunImage::new(
            format!("[Image #{}]", index + 1),
            mimir_types::ImageSource::base64(
                image.media_type,
                base64::engine::general_purpose::STANDARD.encode(image.data),
                None,
            ),
        )
    });
    Ok(RunInput::new(input.text)
        .with_references(references.into_iter().map(|(reference, _)| reference))
        .with_images(images)
        .with_skills(skills)
        .with_subagent_mentions(mentions))
}

impl SessionController {
    /// Unknown names never
    /// fall through to a model prompt; accepted guest generations stay pinned.
    pub(super) async fn invoke_command(
        self: &Arc<Self>,
        name: &str,
        tail: &str,
        cancel: &CancellationToken,
    ) -> Result<api::CommandResult, api::SessionError> {
        let _activity = self.begin_command_activity().map_err(command_error)?;
        if self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .configuring
        {
            return Err(command_error(
                "session admission is reserved for configuration or maintenance".into(),
            ));
        }
        let accepted = self.accept_command(name, tail)?;
        let token = self.command_token();
        let invocation = async {
            if !accepted.is_native() || accepted.is_goal_control() || accepted.is_host_control() {
                return self
                    .execute_human_command(accepted, &token, &[], None)
                    .await
                    .map(|outcome| match outcome {
                        CommandCompletion::Handled => api::CommandResult::Handled,
                        CommandCompletion::Display(text) => api::CommandResult::Display(text),
                        CommandCompletion::Submitted { id, .. } => {
                            api::CommandResult::Submitted(id)
                        }
                    });
            }
            let outcome = tokio::select! {
                biased;
                () = token.cancelled() => return Err("command cancelled".into()),
                outcome = accepted.dispatch() => outcome?,
            };
            let CommandOutcome::Native(crate::commands::TuiCommand::Session(command)) = outcome
            else {
                return Err("command requires the native TUI".into());
            };
            if token.is_cancelled() || self.is_retiring() {
                return Err("command cancelled".into());
            }
            let action = lower_session_command(command, RunInput::new(format!("/{name} {tail}")));
            self.execute_session_action(action)
                .await
                .and_then(|completion| match completion {
                    SessionCommandCompletion::Reloaded(text) => {
                        Ok(api::CommandResult::Display(text))
                    }
                    SessionCommandCompletion::CompressionStarted { completion, .. } => {
                        Ok(api::CommandResult::Submitted(completion.id().to_owned()))
                    }
                    SessionCommandCompletion::Submitted { request_id, .. }
                    | SessionCommandCompletion::Goal {
                        request_id: Some(request_id),
                        ..
                    } => Ok(api::CommandResult::Submitted(request_id)),
                    SessionCommandCompletion::ModeChanged(_) => Ok(api::CommandResult::Handled),
                    SessionCommandCompletion::Goal { record, .. } => Ok(record
                        .as_ref()
                        .map_or(api::CommandResult::Handled, |record| {
                            api::CommandResult::Display(crate::goal::render(record))
                        })),
                    SessionCommandCompletion::NoAgent { .. } => {
                        Err("command requires a connected model".into())
                    }
                })
        };
        tokio::pin!(invocation);
        tokio::select! {
            biased;
            () = cancel.cancelled() => {
                token.cancel();
                // Keep polling after cancellation so admitted work can settle and return its receipt.
                invocation.await
            }
            result = &mut invocation => result,
        }
        .map_err(command_error)
    }

    /// A short name that two plugins share is invalid.
    fn accept_command(&self, name: &str, tail: &str) -> Result<AcceptedCommand, api::SessionError> {
        if name.is_empty() || name.contains(char::is_whitespace) || name.starts_with('/') {
            return Err(api::SessionError::Invalid(
                "command name must be a nonempty name without a slash or whitespace".into(),
            ));
        }
        let accepted = self
            .command_snapshot()
            .map_err(command_error)?
            .accept(&format!("/{name} {tail}"))
            .ok_or_else(|| api::SessionError::NotFound(format!("unknown command: {name}")))?
            .map_err(|error| match error {
                CommandRegistryError::Ambiguous { .. } => {
                    api::SessionError::Invalid(error.to_string())
                }
                error => api::SessionError::Failed(error.to_string()),
            })?;
        if accepted.is_terminal_only() {
            return Err(api::SessionError::NotFound(
                "command requires the native TUI".into(),
            ));
        }
        Ok(accepted)
    }

    pub(crate) fn command_token(&self) -> CancellationToken {
        let token = self
            .command_lifetime
            .lock()
            .expect("command lifetime mutex poisoned")
            .child_token();
        if self.is_retiring() {
            token.cancel();
        }
        token
    }

    pub(crate) async fn execute_session_action(
        self: &Arc<Self>,
        action: SessionCommandAction,
    ) -> Result<SessionCommandCompletion, String> {
        match action {
            SessionCommandAction::ReloadPlugins => self
                .reload_plugins()
                .await
                .map(SessionCommandCompletion::Reloaded),
            SessionCommandAction::Compress => {
                if !self.has_agent().await {
                    return Ok(SessionCommandCompletion::NoAgent {
                        mode: None,
                        input: None,
                    });
                }
                let lease = self.acquire_prompt()?;
                let completion = self.observe_request_completion(lease.id());
                let cancellation = CancellationToken::new();
                lease.spawn_compression(cancellation.clone());
                Ok(SessionCommandCompletion::CompressionStarted {
                    completion,
                    cancellation,
                })
            }
            SessionCommandAction::Goal { command, input } => {
                let started = matches!(
                    command,
                    crate::commands::GoalCommand::Start { .. }
                        | crate::commands::GoalCommand::Resume { .. }
                );
                let show = command == crate::commands::GoalCommand::Show;
                if started && !self.has_agent().await {
                    return Ok(SessionCommandCompletion::NoAgent { mode: None, input });
                }
                let super::goals::GoalCommandResult { record, request_id } =
                    self.execute_goal(command, input, None).await?;
                Ok(SessionCommandCompletion::Goal {
                    record,
                    request_id,
                    show,
                })
            }
            SessionCommandAction::SetMode(mode) => {
                self.ensure_mode_available(mode).await?;
                self.configure(crate::runtime::config::SessionConfigChange {
                    mode: Some(mode),
                    ..Default::default()
                })
                .await
                .map_err(|error| error.to_string())?;
                Ok(SessionCommandCompletion::ModeChanged(mode))
            }
            SessionCommandAction::Start { mode, input } => {
                self.ensure_mode_available(mode).await?;
                self.configure(crate::runtime::config::SessionConfigChange {
                    mode: Some(mode),
                    ..Default::default()
                })
                .await
                .map_err(|error| error.to_string())?;
                if !self.has_agent().await {
                    return Ok(SessionCommandCompletion::NoAgent {
                        mode: Some(mode),
                        input: Some(input),
                    });
                }
                let receipt = self
                    .submit(input.clone(), super::InputDelivery::Start)
                    .await
                    .map_err(|error| error.message())?;
                Ok(SessionCommandCompletion::Submitted {
                    request_id: receipt.id,
                    mode,
                    input,
                })
            }
        }
    }

    pub(super) async fn ensure_mode_available(
        &self,
        mode: mimir_agent::SessionMode,
    ) -> Result<(), String> {
        if mode == mimir_agent::SessionMode::Plan
            && self
                .host
                .lock()
                .await
                .as_ref()
                .is_some_and(|host| host.session().has_active_goal())
        {
            Err("Clear the active goal with /goal clear before entering Plan mode.".into())
        } else {
            Ok(())
        }
    }

    pub(crate) fn validate_command_images(
        &self,
        command: &AcceptedCommand,
        images: &[RunImage],
    ) -> Result<(), String> {
        if !images.is_empty() && !command.accepts_arguments() {
            return Err("This command takes no arguments and cannot accept images.".into());
        }
        self.validate_images(images)
    }

    fn validate_images(&self, images: &[RunImage]) -> Result<(), String> {
        if images.is_empty() {
            return Ok(());
        }
        if images.len() > MAX_PROMPT_IMAGES {
            return Err(format!(
                "A prompt accepts at most {MAX_PROMPT_IMAGES} images."
            ));
        }
        let mut labels = std::collections::HashSet::new();
        for image in images {
            if !labels.insert(image.placeholder()) {
                return Err(
                    "Command images have conflicting labels. The images were not submitted.".into(),
                );
            }
        }
        if !self.accepts_image_submission()? {
            return Err("selected model does not accept image input".into());
        }
        Ok(())
    }

    pub(crate) async fn execute_human_command(
        self: &Arc<Self>,
        command: AcceptedCommand,
        token: &CancellationToken,
        images: &[RunImage],
        window: Option<mimir_agent::ExecutionWindow>,
    ) -> Result<CommandCompletion, String> {
        let _activity = self.begin_command_activity()?;
        // Plugin availability is enforced here for every frontend; native commands have their own rules.
        if !command.is_native() && !command.is_available(self.is_busy()) {
            return Err(
                "This command requires an idle session. Finish or cancel the active task first."
                    .into(),
            );
        }

        self.validate_command_images(&command, images)?;
        let deadline = window.as_ref().map(mimir_agent::ExecutionWindow::deadline);
        let outcome = tokio::select! {
            biased;
            () = token.cancelled() => return Err("command cancelled".into()),
            outcome = command.dispatch_with_deadline(deadline) => outcome?,
        };
        if token.is_cancelled() || self.is_retiring() {
            return Err("command cancelled".into());
        }
        match outcome {
            CommandOutcome::Handled => Ok(CommandCompletion::Handled),
            CommandOutcome::Display(message) => Ok(CommandCompletion::Display(message)),
            CommandOutcome::Submit { input, delivery } => {
                let input = input.with_images(images.iter().cloned());
                self.validate_images(input.images())?;
                // Once admission starts, the session owns the work even if the invoking frontend disappears.
                let updates = self.subscribe();
                let input = if let Some(window) = window {
                    input.with_execution_window(window)
                } else {
                    input
                };
                let receipt = self
                    .submit(input, delivery)
                    .await
                    .map_err(|error| error.message())?;
                Ok(CommandCompletion::Submitted {
                    id: receipt.id,
                    updates,
                    completion: receipt.completion,
                })
            }
            CommandOutcome::Native(crate::commands::TuiCommand::Session(
                crate::commands::SessionCommand::PluginsReload,
            )) => Ok(CommandCompletion::Display(self.reload_plugins().await?)),

            CommandOutcome::Native(crate::commands::TuiCommand::Session(
                crate::commands::SessionCommand::Goal(command),
            )) if !matches!(
                command,
                crate::commands::GoalCommand::Start { .. }
                    | crate::commands::GoalCommand::Resume { .. }
            ) =>
            {
                let record = self.execute_goal(command, None, None).await?.record;
                Ok(CommandCompletion::Display(record.as_ref().map_or_else(
                    || "No goal exists in this session.".to_string(),
                    crate::goal::render,
                )))
            }

            CommandOutcome::Native(_) => Err("native action returned by a guest command".into()),
        }
    }
}

/// Forwards only this request's events, including those published before the acceptance receipt.
pub(crate) struct FrontendRequest {
    controller: Arc<SessionController>,
    input: RunInput,
    command: Option<AcceptedCommand>,
    lease: Option<super::PromptLease>,
    _activity: Option<super::quiescence::CommandActivity>,
    token: CancellationToken,
}

pub(crate) struct FrontendCompletion {
    pub(crate) id: String,
    pub(crate) outcome: Result<super::PromptOutcome, super::PromptError>,
    prompt: Option<super::requests::PromptCompletion>,
    submitted_controller: Option<Arc<SessionController>>,
}

impl FrontendCompletion {
    pub(crate) async fn record_run_finished(
        &self,
        payload: &serde_json::Value,
    ) -> std::io::Result<()> {
        if let Some(prompt) = &self.prompt {
            prompt.record_run_finished(payload).await
        } else if let Some(controller) = &self.submitted_controller {
            let host = controller.host.lock().await;
            host.as_ref()
                .ok_or_else(|| std::io::Error::other("session is closed"))?
                .record_run_finished(payload)
                .await
        } else {
            Ok(())
        }
    }
}

impl SessionController {
    pub(crate) fn prepare_frontend_input(
        self: &Arc<Self>,
        input: RunInput,
    ) -> Result<FrontendRequest, String> {
        let command = self
            .command_snapshot()?
            .accept(input.visible_text())
            .transpose()
            .map_err(|error| error.to_string())?
            .filter(|command| {
                !command.is_native() || command.is_goal_control() || command.is_host_control()
            });
        let lease = if command.is_none() {
            Some(self.acquire_prompt()?)
        } else {
            None
        };
        let token = lease.as_ref().map_or_else(
            || self.command_token(),
            super::PromptLease::cancellation_token,
        );
        let activity = command
            .as_ref()
            .map(|_| self.begin_command_activity())
            .transpose()?;
        Ok(FrontendRequest {
            controller: self.clone(),
            input,
            _activity: activity,
            command,
            lease,
            token,
        })
    }
}

struct UpdateForwarder<'a, Accepts> {
    updates: &'a mut super::delivery::DeliveryReceiver,
    output: &'a tokio::sync::mpsc::UnboundedSender<super::SessionUpdate>,
    accepts: Accepts,
}

impl<Accepts: Fn(Option<&str>) -> bool> UpdateForwarder<'_, Accepts> {
    fn forward(&self, request: Option<&str>, update: super::SessionUpdate) {
        if (self.accepts)(request) {
            let _ = self.output.send(update);
        }
    }

    async fn forward_next(&mut self) -> Result<(), tokio::sync::broadcast::error::RecvError> {
        match self.updates.recv().await {
            Ok((request, update)) => self.forward(request.as_deref(), update),
            // Presentation can lag; authoritative completion lives in the receipt.
            Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
            Err(error) => return Err(error),
        }
        Ok(())
    }

    fn drain_retained(&mut self) {
        // Completion can win the select before its events; drain only the retained tail.
        for _ in 0..self.updates.len() {
            match self.updates.try_recv() {
                Ok((request, update)) => self.forward(request.as_deref(), update),
                Err(tokio::sync::broadcast::error::TryRecvError::Lagged(_)) => {}
                Err(_) => break,
            }
        }
    }
}

impl FrontendRequest {
    pub(crate) fn cancellation_token(&self) -> CancellationToken {
        self.token.clone()
    }

    pub(crate) async fn run(
        self,
        output: tokio::sync::mpsc::UnboundedSender<super::SessionUpdate>,
    ) -> Result<FrontendCompletion, super::PromptError> {
        let _cancel = self.token.clone().drop_guard();
        tokio::spawn(self.drive(output)).await.map_err(|error| {
            super::PromptError::Failed(format!("frontend request driver stopped: {error}"))
        })?
    }

    async fn drive_prompt(
        lease: super::PromptLease,
        input: RunInput,
        mut updates: super::delivery::DeliveryReceiver,
        output: tokio::sync::mpsc::UnboundedSender<super::SessionUpdate>,
    ) -> Result<FrontendCompletion, super::PromptError> {
        let id = lease.id().to_string();
        let token = lease.cancellation_token();
        let run = lease.run(input);
        tokio::pin!(run);
        let mut forwarding = UpdateForwarder {
            updates: &mut updates,
            output: &output,
            accepts: |request: Option<&str>| request.is_none_or(|request| request == id),
        };
        let completed = loop {
            tokio::select! {
                update = forwarding.forward_next() => if let Err(error) = update {
                    token.cancel();
                    let _ = run.await;
                    return Err(super::PromptError::Failed(error.to_string()));
                },
                result = &mut run => break result?,
            }
        };
        forwarding.drain_retained();
        Ok(FrontendCompletion {
            id,
            outcome: completed.outcome.clone(),
            prompt: Some(completed),
            submitted_controller: None,
        })
    }

    async fn drive_command(
        &self,
        command: crate::commands::AcceptedCommand,
        updates: &mut super::delivery::DeliveryReceiver,
        output: &tokio::sync::mpsc::UnboundedSender<super::SessionUpdate>,
    ) -> Result<CommandCompletion, String> {
        let invocation_id = command.invocation_id().to_string();
        let run = async {
            let completion = self
                .controller
                .execute_human_command(
                    command,
                    &self.token,
                    self.input.images(),
                    self.input.execution_window().cloned(),
                )
                .await;
            // Settle queued observations before the frontend drops its command-scoped subscription.
            self.controller.observation_broker.drain().await;
            completion
        };
        tokio::pin!(run);
        let mut forwarding = UpdateForwarder {
            updates,
            output,
            accepts: |request: Option<&str>| request == Some(invocation_id.as_str()),
        };
        let completion = loop {
            tokio::select! {
                result = &mut run => break result,
                update = forwarding.forward_next() => if let Err(error) = update {
                    return Err(error.to_string());
                },
            }
        };
        forwarding.drain_retained();
        completion
    }

    async fn drive(
        self,
        output: tokio::sync::mpsc::UnboundedSender<super::SessionUpdate>,
    ) -> Result<FrontendCompletion, super::PromptError> {
        use super::{PromptError, PromptOutcome, SessionUpdate};
        let mut updates = self.controller.subscribe();
        if let Some(lease) = self.lease {
            return Self::drive_prompt(lease, self.input, updates, output).await;
        }
        let command = self
            .command
            .clone()
            .expect("frontend request has a command or prompt lease");
        let completion = self.drive_command(command, &mut updates, &output).await;
        if !self.input.images().is_empty()
            && !matches!(completion, Ok(CommandCompletion::Submitted { .. }))
        {
            let _ = output.send(SessionUpdate::Display(
                "The command did not submit the attached images. Retry with the original input to send them.".into(),
            ));
        }
        let (id, mut completion) = match completion {
            Ok(CommandCompletion::Submitted {
                id,
                updates: submitted_updates,
                completion,
            }) => {
                updates = submitted_updates;
                (id, completion)
            }
            Ok(CommandCompletion::Display(message)) => {
                let _ = output.send(SessionUpdate::Display(message));
                return Ok(FrontendCompletion {
                    id: String::new(),
                    outcome: Ok(PromptOutcome::new(mimir_types::StopReason::EndTurn)),
                    prompt: None,
                    submitted_controller: None,
                });
            }
            Ok(CommandCompletion::Handled) => {
                return Ok(FrontendCompletion {
                    id: String::new(),
                    outcome: Ok(PromptOutcome::new(mimir_types::StopReason::EndTurn)),
                    prompt: None,
                    submitted_controller: None,
                });
            }
            Err(_) if self.token.is_cancelled() => {
                return Ok(FrontendCompletion {
                    id: String::new(),
                    outcome: Ok(PromptOutcome::new(mimir_types::StopReason::Cancelled)),
                    prompt: None,
                    submitted_controller: None,
                });
            }
            Err(error) => return Err(PromptError::InvalidInput(error)),
        };
        let mut forwarding = UpdateForwarder {
            updates: &mut updates,
            output: &output,
            accepts: |request: Option<&str>| request == Some(id.as_str()),
        };
        let mut cancelled = false;
        loop {
            tokio::select! {
                () = self.token.cancelled(), if !cancelled => {
                    cancelled = true;
                    self.controller.cancel_request(&id).await.map_err(PromptError::Failed)?;
                }
                update = forwarding.forward_next() => if let Err(error) = update {
                    return Err(PromptError::Failed(error.to_string()));
                },
                outcome = completion.outcome() => {
                    let outcome = outcome.map_err(|_| PromptError::Failed("request completion publisher stopped".into()))?;
                    forwarding.drain_retained();
                    return Ok(FrontendCompletion {
                        id, outcome, prompt: None,
                        submitted_controller: Some(self.controller),
                    });
                }
            }
        }
    }
}
