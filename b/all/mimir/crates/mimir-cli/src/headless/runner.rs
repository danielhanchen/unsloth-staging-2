// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    future::Future,
    io::{self, IsTerminal, Write},
    path::Path,
};

use color_eyre::eyre::{Result, WrapErr, eyre};
use mimir_agent::{
    ExecutionBudgetSource, ExecutionWindow, RunInput, SessionMode, events::SessionEvent,
};
use serde_json::{Value, json};

use crate::{
    llm::connection::Connection,
    runtime::{
        RuntimeHost, SessionFrontend, SessionHostOpen,
        controller::{SessionController, SessionUpdate},
    },
    session::SessionConfig,
};

use super::{
    args::{OutputFormat, PromptSource, RunArgs},
    events::{RunState, event_record, summary_record},
};

#[expect(
    clippy::too_many_lines,
    reason = "startup keeps interruption, deadlines, and owned-resource cleanup in one lifecycle"
)]
pub(crate) async fn run(runtime: RuntimeHost, args: RunArgs) -> Result<()> {
    let execution_window = args.run_timeout_seconds.map(|seconds| {
        ExecutionWindow::new(
            std::time::Duration::from_secs(seconds),
            ExecutionBudgetSource::ConfiguredRoot,
        )
    });
    let config_store = runtime.config_store();
    let (mut session_config, config_warnings) = SessionConfig::new_with_launch_options(
        config_store,
        args.project_trust_override,
        crate::trust::ProjectTrustInteraction::Headless,
    );
    session_config.trace.enabled = true;
    session_config.trace.dir.clone_from(&args.trace_dir);

    let deadline_session = session_config.clone();
    // Poll before opening a host and keep through close_session, so Ctrl+C never skips cleanup.
    let interrupt = async {
        #[cfg(windows)]
        {
            let mut ctrl_break = tokio::signal::windows::ctrl_break()?;
            tokio::select! {
                result = tokio::signal::ctrl_c() => result,
                _ = ctrl_break.recv() => Ok(()),
            }
        }
        #[cfg(not(windows))]
        tokio::signal::ctrl_c().await
    };
    tokio::pin!(interrupt);
    let prompt = tokio::select! {
        biased;
        signal = &mut interrupt => {
            signal.wrap_err("failed to listen for Ctrl+C")?;
            write_pre_run_stop(args.output, &deadline_session, "prompt input", "user_cancelled", "cancelled", "run cancelled")?;
            return Err(eyre!("run cancelled"));
        }
        () = wait_for_deadline(execution_window.as_ref()) => {
            write_pre_run_deadline(args.output, &deadline_session, "prompt input")?;
            return Err(eyre!("run deadline expired during headless prompt input"));
        }
        prompt = read_prompt(&args.prompt) => prompt?,
    };
    let plugin_warnings = tokio::select! {
        biased;
        signal = &mut interrupt => {
            signal.wrap_err("failed to listen for Ctrl+C")?;
            write_pre_run_stop(args.output, &deadline_session, "plugin startup", "user_cancelled", "cancelled", "run cancelled")?;
            return Err(eyre!("run cancelled during plugin startup"));
        }
        () = wait_for_deadline(execution_window.as_ref()) => {
            write_pre_run_deadline(args.output, &deadline_session, "plugin startup")?;
            return Err(eyre!("run deadline expired during plugin startup"));
        }
        result = runtime.start_plugins(&session_config.cwd) => result?,
    };
    let preparation = async {
        let (attachment, warnings) = runtime
            .open_controller(
                SessionHostOpen {
                    session_config,
                    mode: args.mode,

                    frontend: SessionFrontend::Headless,
                    interactive: false,
                    connection: None,

                    resolve_default: true,
                    mcp_servers: Vec::new(),
                    require_trace: true,

                    tool_extensions: mimir_tools::Extensions::default(),
                },
                false,
            )
            .await
            .map_err(|error| eyre!(error))?;
        Ok::<_, color_eyre::Report>((attachment, warnings))
    };
    tokio::pin!(preparation);
    let mut interrupted = false;
    let (attachment, warnings) = tokio::select! {
        biased;
        signal = &mut interrupt => {
            signal.wrap_err("failed to listen for Ctrl+C")?;
            interrupted = true;
            preparation.await?
        }
        () = wait_for_deadline(execution_window.as_ref()) => {
            write_pre_run_deadline(args.output, &deadline_session, "setup")?;
            return Err(eyre!("run deadline expired during headless setup"));
        }
        result = &mut preparation => result?,
    };
    for warning in config_warnings
        .into_iter()
        .chain(plugin_warnings)
        .chain(warnings)
    {
        eprintln!("Config warning: {warning}");
    }

    let mut result = run_prepared_headless(
        &args,
        execution_window.clone(),
        prompt,
        &attachment.controller,
        &mut interrupt,
        &mut interrupted,
    )
    .await;
    // The monitor may have consumed Ctrl+C: never poll that completed future again.
    if result.is_ok() && !interrupted {
        tokio::select! {
            biased;
            signal = &mut interrupt => { signal.wrap_err("failed to listen for Ctrl+C")?; }
            () = wait_for_deadline(execution_window.as_ref()) => {
                result = Err(eyre!("run deadline expired while waiting for plugin services"));
            }
            () = runtime.wait_for_services() => {}
        }
    }
    close_headless_session(attachment, result).await
}

async fn close_headless_session(
    attachment: std::sync::Arc<crate::runtime::session_registry::SessionAttachment>,
    result: Result<()>,
) -> Result<()> {
    match (result, attachment.release().await) {
        (result, Ok(())) => result,
        (Ok(()), Err(error)) => Err(eyre!("headless runtime cleanup did not settle: {error}")),
        (Err(error), Err(cleanup)) => Err(error.wrap_err(format!(
            "headless runtime cleanup did not settle: {cleanup}"
        ))),
    }
}

async fn run_prepared_headless(
    args: &RunArgs,
    execution_window: Option<ExecutionWindow>,
    prompt: String,
    controller: &std::sync::Arc<SessionController>,
    interrupt: &mut (impl Future<Output = io::Result<()>> + Unpin),
    interrupted: &mut bool,
) -> Result<()> {
    let (session, connection) = controller
        .connected_context()
        .await
        .map_err(|error| eyre!(error))?;
    let mut state = RunState::new();
    let mut output = RunOutput::new(args.output, args.mode, &session, &connection);
    let input = RunInput::new(prompt);
    let input = match execution_window {
        Some(window) => input.with_execution_window(window),
        None => input,
    };
    let request = controller
        .prepare_frontend_input(input)
        .map_err(|error| eyre!(error))?;
    let cancel = request.cancellation_token();
    let (sender, mut updates) = tokio::sync::mpsc::unbounded_channel();
    if *interrupted {
        state.request_cancel();
        cancel.cancel();
    }
    let run = request.run(sender);
    tokio::pin!(run);
    let completed = loop {
        tokio::select! {
            biased;
            signal = &mut *interrupt, if !*interrupted => {
                signal.wrap_err("failed to listen for Ctrl+C")?;
                *interrupted = true;
                state.request_cancel();
                cancel.cancel();
            }
            Some(update) = updates.recv() => output.observe_update(controller, update, &mut state).await?,
            result = &mut run => break result,
        }
    }
    .map_err(|error| eyre!(error.to_string()))?;
    while let Ok(update) = updates.try_recv() {
        output
            .observe_update(controller, update, &mut state)
            .await?;
    }
    if let Ok(outcome) = &completed.outcome {
        state.complete(outcome.stop_reason.clone());
    }
    match &completed.outcome {
        Err(error) if state.error().is_none() => {
            state.observe_event(
                &SessionEvent::Run(mimir_agent::RunEvent::Error {
                    message: error.to_string(),
                    diagnostic: error.failure_diagnostic(),
                }),
                args.mode,
                None,
            );
        }
        Ok(outcome)
            if (output.displayed || completed.id.is_empty())
                && !output.started
                && outcome.stop_reason == mimir_types::StopReason::EndTurn =>
        {
            return Ok(());
        }
        _ => {}
    }
    if args.output != OutputFormat::Text {
        // The outer request includes errors raised before a later RunEvent::Complete can be emitted.
        state.refresh_primary_result();
    }
    let mut summary = summary_record(&session, output.mode, &connection, &state);
    summary["sessionId"] = Value::String(session.id.clone());
    summary["request_id"] = Value::String(completed.id.clone());
    let interaction = completed
        .outcome
        .as_ref()
        .ok()
        .and_then(|outcome| outcome.interaction.as_ref())
        .and_then(crate::goal::interaction);
    if let Some((kind, question)) = interaction {
        summary["outcome"] = Value::String("interaction-required".to_string());
        summary["interaction"] =
            json!({ "kind": kind, "question": question, "command": "/goal resume" });
    }
    // Native completion holds admission through presentation; submitted completion does not block other work.
    let trace = completed.record_run_finished(&summary).await;
    if let Err(error) = &trace {
        summary["cleanup_error"] = Value::String(error.to_string());
    }
    output.write_finish(&summary, &state)?;
    trace.wrap_err("failed to write run_finished trace record")?;
    if let Some((_, question)) = interaction {
        if output.format == OutputFormat::Text {
            println!(
                "Interaction required: {}",
                question.unwrap_or("continue with /goal resume")
            );
        }
        Ok(())
    } else {
        with_next_step(validate_terminal_state(&state), &session, &connection)
    }
}

fn with_next_step(
    result: Result<()>,
    session: &SessionConfig,
    connection: &Connection,
) -> Result<()> {
    result.map_err(|error| {
        let registry = crate::llm::connection::registry_for_session(session);
        let base_url = registry
            .provider(connection.provider_id())
            .map(|provider| provider.base_url.as_str());
        if let Some(step) = crate::llm::advice::next_step(&error.to_string(), base_url) {
            eyre!("{error}\n{step}")
        } else {
            error
        }
    })
}

fn write_headless_command_display(
    format: OutputFormat,
    session_id: &str,
    message: &str,
) -> Result<()> {
    let mut stdout = io::stdout().lock();
    match format {
        OutputFormat::Text => writeln!(stdout, "{message}")?,
        OutputFormat::Json => {
            serde_json::to_writer_pretty(
                &mut stdout,
                &json!({ "sessionId": session_id, "outcome": "display", "message": message }),
            )?;
            writeln!(stdout)?;
        }
        OutputFormat::Jsonl => {
            serde_json::to_writer(
                &mut stdout,
                &json!({ "sessionId": session_id, "outcome": "display", "message": message }),
            )?;
            writeln!(stdout)?;
        }
    }
    stdout.flush()?;
    Ok(())
}

fn write_headless_goal_outcome(
    format: OutputFormat,
    session_id: &str,
    record: &mimir_types::GoalRecord,
) -> Result<()> {
    let Some((kind, question)) = crate::goal::interaction(record) else {
        return write_headless_goal(format, Some(record));
    };
    let value = json!({
        "sessionId": session_id,
        "outcome": "interaction-required",
        "goal": goal_json(record),
        "interaction": {
            "kind": kind,
            "question": question,
            "command": "/goal resume"
        }
    });
    let mut stdout = io::stdout().lock();
    match format {
        OutputFormat::Text => {
            writeln!(stdout, "{}", crate::goal::render(record))?;
            if let Some(question) = question {
                writeln!(stdout, "Interaction required: {question}")?;
            } else {
                writeln!(stdout, "Interaction required: continue with /goal resume")?;
            }
            writeln!(stdout, "Session: {session_id}")?;
        }
        OutputFormat::Json => {
            serde_json::to_writer_pretty(&mut stdout, &value)?;
            writeln!(stdout)?;
        }
        OutputFormat::Jsonl => {
            serde_json::to_writer(&mut stdout, &value)?;
            writeln!(stdout)?;
        }
    }
    stdout.flush()?;
    Ok(())
}
fn goal_json(record: &mimir_types::GoalRecord) -> Value {
    json!({
        "id": record.id.as_str(),
        "objective": record.objective,
        "phase": crate::goal::phase_label(record.phase),
        "cause": crate::goal::cause_label(record.cause),
        "reason": record.reason,
        "reviewGap": record.review_gap,
        "doneWhen": record.done_when,
        "workTurns": record.work_rounds_started,
        "maxWorkTurns": record.max_rounds,
        "startedAt": record.started_at,
        "completion": record.completion.as_ref().map(|completion| json!({
            "checklist": completion.checklist,
            "limitations": completion.limitations,
            "completedAt": completion.completed_at,
            "elapsedSeconds": crate::goal::elapsed_seconds(&record.started_at, &completion.completed_at),
        })),
    })
}

fn write_headless_goal(
    format: OutputFormat,
    record: Option<&mimir_types::GoalRecord>,
) -> Result<()> {
    let mut stdout = io::stdout().lock();
    match format {
        OutputFormat::Text => match record {
            Some(record) => writeln!(stdout, "{}", crate::goal::render(record))?,
            None => writeln!(stdout, "No goal")?,
        },
        OutputFormat::Json => {
            serde_json::to_writer_pretty(&mut stdout, &record.map(goal_json))?;
            writeln!(stdout)?;
        }
        OutputFormat::Jsonl => {
            serde_json::to_writer(&mut stdout, &record.map(goal_json))?;
            writeln!(stdout)?;
        }
    }
    stdout.flush()?;
    Ok(())
}

pub(super) fn validate_terminal_state(state: &RunState) -> Result<()> {
    if let Some(error) = state.terminal_error() {
        return Err(eyre!(error.to_string()));
    }
    if !state.is_complete() {
        return Err(eyre!("agent stream ended without completion"));
    }
    Ok(())
}

async fn read_prompt(source: &PromptSource) -> Result<String> {
    let prompt = match source {
        PromptSource::Text(prompt) => prompt.clone(),
        PromptSource::Stdin => {
            // Tokio's stdin read is uncancellable and would block runtime shutdown after Ctrl+C on an open pipe.
            let (send, receive) = tokio::sync::oneshot::channel();
            std::thread::Builder::new()
                .name("headless-stdin".into())
                .spawn(move || {
                    let result = io::read_to_string(io::stdin());
                    let _ = send.send(result);
                })
                .wrap_err("failed to start stdin reader")?;
            receive
                .await
                .wrap_err("stdin reader stopped")??
                .trim_end_matches(['\r', '\n'])
                .to_string()
        }
    };

    if prompt.trim().is_empty() {
        return Err(eyre!("prompt must not be empty"));
    }
    Ok(prompt)
}

async fn wait_for_deadline(window: Option<&ExecutionWindow>) {
    match window {
        Some(window) => tokio::time::sleep_until(window.deadline()).await,
        None => std::future::pending().await,
    }
}

fn write_pre_run_deadline(
    format: OutputFormat,
    session: &SessionConfig,
    stage: &'static str,
) -> Result<()> {
    let message = format!("run deadline expired during headless {stage}");
    write_pre_run_stop(format, session, stage, "deadline", "error", &message)
}

fn write_pre_run_stop(
    format: OutputFormat,
    session: &SessionConfig,
    stage: &'static str,
    cause: &'static str,
    outcome: &'static str,
    message: &str,
) -> Result<()> {
    if format == OutputFormat::Text {
        eprintln!("Error: {message}");
        return Ok(());
    }
    let record = json!({
        "schema": "mimir.run.v2",
        "event": "run_finished",
        "outcome": outcome,
        "session_id": &session.id,
        "trace_path": path_string(session.trace_path()),
        "error": message,
        "execution": {
            "terminal_cause": cause,
            "stage": stage
        }
    });
    let mut stdout = io::stdout().lock();
    if format == OutputFormat::Json {
        serde_json::to_writer_pretty(&mut stdout, &record)?;
    } else {
        serde_json::to_writer(&mut stdout, &record)?;
    }
    writeln!(stdout)?;
    stdout.flush()?;
    Ok(())
}

#[derive(Debug)]
pub(super) struct RunOutput<'a> {
    format: OutputFormat,
    mode: SessionMode,
    session: &'a SessionConfig,
    connection: &'a Connection,

    printed_messages: std::collections::HashSet<String>,
    started: bool,
    displayed: bool,
    /// Set when a person watches: stderr is a terminal, stdout holds only the answer.
    progress: Option<Progress>,
}

#[derive(Debug, Default)]
struct Progress {
    told_loading: bool,
}

impl Progress {
    /// One line per step of a run, so a slow model does not look stuck.
    fn write(&mut self, event: &SessionEvent) {
        match event {
            SessionEvent::Tool(mimir_agent::events::ToolEvent::Started { name, input, .. }) => {
                let detail = ["command", "path", "paths", "pattern", "query", "url"]
                    .iter()
                    .find_map(|key| {
                        let value = input.get(key)?;
                        value.get(0).unwrap_or(value).as_str()
                    })
                    .and_then(|text| text.lines().next())
                    .unwrap_or_default();
                let detail: String = detail.chars().take(100).collect();
                eprintln!("  {name} {detail}");
            }
            SessionEvent::Run(mimir_agent::RunEvent::ModelRetryScheduled(retry))
                if crate::llm::advice::is_loading(&retry.reason) =>
            {
                if !std::mem::replace(&mut self.told_loading, true) {
                    eprintln!("  The server is loading its model");
                }
            }
            SessionEvent::Run(mimir_agent::RunEvent::ModelRetryScheduled(retry)) => {
                eprintln!(
                    "  No answer ({}/{}), asking again in {} s: {}",
                    retry.attempt,
                    retry.max_attempts,
                    retry.delay.as_secs().max(1),
                    retry.reason
                );
            }
            SessionEvent::Context(mimir_agent::events::ContextEvent::Checkpoint(checkpoint))
                if checkpoint.phase == mimir_agent::HistoryCheckpointPhase::Running =>
            {
                eprintln!("  Compressing older messages to make room");
            }
            _ => {}
        }
    }
}

impl<'a> RunOutput<'a> {
    fn new(
        format: OutputFormat,
        mode: SessionMode,
        session: &'a SessionConfig,
        connection: &'a Connection,
    ) -> Self {
        Self {
            format,
            mode,
            session,
            connection,

            printed_messages: std::collections::HashSet::new(),
            started: false,
            displayed: false,
            progress: (format == OutputFormat::Text && io::stderr().is_terminal())
                .then(Progress::default),
        }
    }

    async fn observe_update(
        &mut self,
        controller: &SessionController,
        update: SessionUpdate,
        state: &mut RunState,
    ) -> Result<()> {
        match update {
            SessionUpdate::Event {
                event,
                plan,
                kind: _,
            } => {
                if self.format == OutputFormat::Text
                    && !state.primary_result_is_pinned()
                    && let SessionEvent::Run(mimir_agent::RunEvent::MessageCommitted { entry_id }) =
                        event.as_ref()
                    && !self.printed_messages.contains(entry_id)
                {
                    let projection = controller
                        .projection_at(mimir_memory::SessionLeafTarget::entry(entry_id))
                        .await
                        .map_err(|error| eyre!(error))?;
                    self.write_committed_message(entry_id, &projection, &mut io::stdout().lock())?;
                }

                if let Some(progress) = &mut self.progress {
                    progress.write(&event);
                }
                state.observe_event(&event, self.mode, plan);
                self.write_event(&event, state)?;
                if matches!(
                    event.as_ref(),
                    SessionEvent::Run(mimir_agent::RunEvent::Complete(_))
                ) {
                    state.pin_primary_result();
                }
            }
            SessionUpdate::Started(_) => {
                if !self.started {
                    if self.progress.is_some() {
                        eprintln!("Working with {}", self.connection.display_label());
                    }
                    self.write_start()?;
                    self.started = true;
                }
            }
            SessionUpdate::Display(message) => {
                write_headless_command_display(self.format, &self.session.id, &message)?;
                self.displayed = true;
            }
            SessionUpdate::Goal(record) => {
                if let Some(record) = &record {
                    write_headless_goal_outcome(self.format, &self.session.id, record)?;
                } else {
                    write_headless_goal(self.format, None)?;
                }
                self.displayed = true;
            }
            SessionUpdate::PlanChanged(_)
            | SessionUpdate::SubagentCompletion(_)
            | SessionUpdate::ShellFinished(_)
            | SessionUpdate::CompressionFinished(_)
            | SessionUpdate::FollowUpAccepted { .. }
            | SessionUpdate::State
            | SessionUpdate::Checkpoint(_)
            | SessionUpdate::Finished(_)
            | SessionUpdate::ContextWindow(_)
            | SessionUpdate::WorkerCompleted(_)
            | SessionUpdate::WorkersChanged => {}
        }
        Ok(())
    }

    fn write_start(&mut self) -> Result<()> {
        if self.format != OutputFormat::Jsonl {
            return Ok(());
        }

        let record = json!({
            "schema": "mimir.run.v2",
            "event": "run_start",
            "session_id": &self.session.id,
            "mode": mode_name(self.mode),
            "provider": self.connection.display_label(),
            "trace_path": path_string(self.session.trace_path()),
        });
        Self::write_json_line(&record)
    }

    fn write_event(&mut self, event: &SessionEvent, state: &RunState) -> Result<()> {
        match self.format {
            OutputFormat::Text | OutputFormat::Json => Ok(()),
            OutputFormat::Jsonl => {
                let record = event_record(event, state);
                Self::write_json_line(&record)
            }
        }
    }

    fn write_finish(&mut self, summary: &Value, state: &RunState) -> Result<()> {
        match self.format {
            OutputFormat::Text => self.write_text_finish(state, &mut io::stdout().lock()),
            OutputFormat::Json => Self::write_json_finish(summary),
            OutputFormat::Jsonl => Self::write_json_line(summary),
        }
    }

    fn write_committed_message(
        &mut self,
        entry_id: &str,
        projection: &mimir_memory::SessionProjectionSnapshot,
        stdout: &mut impl Write,
    ) -> Result<()> {
        if self.printed_messages.contains(entry_id) {
            return Ok(());
        }
        if let Some(mimir_memory::SessionDisplayEntry {
            item:
                mimir_memory::SessionDisplayItem::Message(message @ mimir_types::Message::Assistant(_)),
            ..
        }) = projection
            .display_items
            .iter()
            .find(|entry| entry.entry_id == entry_id)
        {
            // A failed reply holds the error, which goes to stderr.
            let failed = matches!(message, mimir_types::Message::Assistant(reply)
                if reply.stop_reason == Some(mimir_types::StopReason::Error));
            let text = mimir_types::proposed_plan::untagged(&message.display_text());
            if !failed && !text.is_empty() {
                stdout.write_all(text.as_bytes())?;
                if !text.ends_with('\n') {
                    writeln!(stdout)?;
                }
                stdout.flush()?;
            }
        }
        self.printed_messages.insert(entry_id.to_string());
        Ok(())
    }

    fn write_text_finish(&self, state: &RunState, stdout: &mut impl Write) -> Result<()> {
        if let Some(plan) = state.plan() {
            writeln!(stdout, "Plan saved: {}", plan.path.display())?;
        }
        writeln!(stdout, "Trace: {}", self.session.trace_path().display())?;
        writeln!(stdout, "Session: {}", self.session.id)?;
        let mode = state.mode().unwrap_or(self.mode);
        writeln!(stdout, "Mode: {}", mode_name(mode))?;
        Ok(())
    }

    fn write_json_finish(summary: &Value) -> Result<()> {
        let mut stdout = io::stdout().lock();
        serde_json::to_writer_pretty(&mut stdout, summary)?;
        writeln!(stdout)?;
        Ok(())
    }

    fn write_json_line(record: &Value) -> Result<()> {
        let mut stdout = io::stdout().lock();
        serde_json::to_writer(&mut stdout, record)?;
        writeln!(stdout)?;
        stdout.flush()?;
        Ok(())
    }
}

pub(super) const fn mode_name(mode: SessionMode) -> &'static str {
    match mode {
        SessionMode::Build => "build",
        SessionMode::Plan => "plan",
    }
}

pub(super) fn path_string(path: impl AsRef<Path>) -> String {
    path.as_ref().display().to_string()
}
