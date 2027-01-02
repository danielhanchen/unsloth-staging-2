// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::BTreeMap,
    path::Path,
    sync::{Arc, Mutex},
};

use mimir_agent::{
    InterceptionOwner, InterceptionPlacement, InterceptionRegistration, ObservationOwner,
    ObservationRegistration, SessionEvent, SessionObservation, SessionObservationBroker,
    ToolPreExecutionOutcome, TurnEvent, TurnStoppingOutcome,
};
use mimir_hooks::{
    CommandDecision, CommandInput, CommandOutput, CommandPoint, CommandProcess, CommandToolResult,
};
use serde_json::{Value, json};

pub(crate) struct CommandRegistrations {
    interceptions: Vec<InterceptionRegistration>,
    observations: Vec<ObservationRegistration>,
}

impl CommandRegistrations {
    /// The host keeps this future when its cleanup wait is cancelled.
    pub(crate) async fn retire(self) {
        let interceptions = futures::future::join_all(
            self.interceptions
                .into_iter()
                .map(InterceptionRegistration::retire),
        );
        let observations = futures::future::join_all(
            self.observations
                .into_iter()
                .map(ObservationRegistration::retire),
        );
        futures::join!(interceptions, observations);
    }
}

#[derive(Clone, Default)]
struct CommandObservationState {
    current_message_count: usize,
    request_message_count: usize,
    model: Option<String>,
}

impl CommandObservationState {
    fn ingest(&mut self, event: &SessionEvent) {
        match event {
            SessionEvent::Lifecycle(mimir_agent::LifecycleEvent::Loaded {
                message_count, ..
            }) => self.current_message_count = *message_count,
            SessionEvent::Context(mimir_agent::events::ContextEvent::Snapshot(snapshot)) => {
                self.current_message_count = snapshot.message_count;
            }
            SessionEvent::Turn(TurnEvent::ModelRequestStarted {
                model,
                message_count,
                ..
            }) => {
                self.model = Some(model.clone());
                self.request_message_count = *message_count;
            }
            SessionEvent::Turn(TurnEvent::ModelResponseStarted { model, .. }) => {
                self.model = Some(model.clone());
            }
            _ => {}
        }
    }
}

type CommandObservationStates = BTreeMap<(String, String), CommandObservationState>;

fn ingest_observation(
    states: &mut CommandObservationStates,
    observation: &SessionObservation,
) -> CommandObservationState {
    let source = &observation.source;
    let state = states
        .entry((source.agent_id.clone(), source.run_id.clone()))
        .or_default();
    state.ingest(&observation.event);
    state.clone()
}

pub(crate) fn register(
    processes: Vec<CommandProcess>,
    interception: &mimir_agent::AgentInterception,
    observations: &SessionObservationBroker,
    session_id: &str,
    cwd: &Path,
) -> CommandRegistrations {
    let mut registrations = CommandRegistrations {
        interceptions: Vec::new(),
        observations: Vec::new(),
    };
    let mut pre_tool = Vec::new();
    let mut observed = BTreeMap::<CommandPoint, Vec<Arc<CommandProcess>>>::new();
    for process in processes {
        let process = Arc::new(process);
        match process.point() {
            CommandPoint::PreToolUse => pre_tool.push(process),
            CommandPoint::PostToolUse => registrations.interceptions.push(register_post_tool(
                interception,
                process,
                session_id,
                cwd,
            )),
            CommandPoint::PostToolBatch => registrations.interceptions.push(register_tool_batch(
                interception,
                process,
                session_id,
                cwd,
            )),
            point @ (CommandPoint::TurnStart
            | CommandPoint::BeforeModelRequest
            | CommandPoint::AfterModelResponse
            | CommandPoint::TurnComplete) => observed.entry(point).or_default().push(process),
        }
    }
    if !observed.is_empty() {
        registrations
            .observations
            .push(register_observer(observations, observed, cwd));
    }
    if !pre_tool.is_empty() {
        registrations.interceptions.push(register_pre_tool(
            interception,
            pre_tool,
            session_id,
            cwd,
        ));
    }
    registrations
}

fn register_pre_tool(
    interception: &mimir_agent::AgentInterception,
    processes: Vec<Arc<CommandProcess>>,
    session_id: &str,
    cwd: &Path,
) -> InterceptionRegistration {
    let owner = InterceptionOwner::native("configured-command:PreToolUse");
    let session_id = session_id.to_string();
    let cwd = cwd.to_path_buf();
    interception.intercept_tool_pre_execution(
        owner,
        InterceptionPlacement::Normal,
        move |mut candidate| {
            let processes = processes.clone();
            let session_id = session_id.clone();
            let cwd = cwd.clone();
            async move {
                let original_input = candidate.input.clone();
                let mut input = command_input(
                    CommandPoint::PreToolUse,
                    &session_id,
                    &cwd,
                    candidate.turn(),
                    candidate.message_count(),
                );
                input.tool_id = Some(candidate.tool_call_id().to_string());
                input.tool_name = Some(candidate.tool_name().to_string());
                input.tool_input = Some(original_input.clone());
                let output = run_pre_tool_processes(&processes, &input).await;
                candidate.context.extend(output.context);
                if let Some(update) = output.updated_input {
                    candidate.input = apply_input_update(&original_input, update);
                }
                let denial = match output.decision {
                    CommandDecision::Deny { reason } => Some(reason),
                    CommandDecision::NoOpinion | CommandDecision::Allow => None,
                };
                if let Some(mut reason) = denial {
                    if !candidate.context.is_empty() {
                        reason.push('\n');
                        reason.push_str(&candidate.context.join("\n"));
                    }
                    Ok(ToolPreExecutionOutcome::Deny(candidate, reason))
                } else {
                    Ok(ToolPreExecutionOutcome::Continue(candidate))
                }
            }
        },
    )
}

fn register_post_tool(
    interception: &mimir_agent::AgentInterception,
    process: Arc<CommandProcess>,
    session_id: &str,
    cwd: &Path,
) -> InterceptionRegistration {
    let owner = InterceptionOwner::native(format!("command:{}", process.name()));
    let session_id = session_id.to_string();
    let cwd = cwd.to_path_buf();
    interception.intercept_tool_post_execution(
        owner,
        InterceptionPlacement::Normal,
        move |mut completed| {
            let process = Arc::clone(&process);
            let session_id = session_id.clone();
            let cwd = cwd.clone();
            async move {
                let mut input = command_input(
                    CommandPoint::PostToolUse,
                    &session_id,
                    &cwd,
                    completed.turn(),
                    completed.message_count(),
                );
                input.tool_id = Some(completed.tool_call_id().to_string());
                input.tool_name = Some(completed.tool_name().to_string());
                input.tool_input = Some(completed.input().clone());
                input.tool_result = Some(completed.result.content.clone());
                input.tool_is_error = Some(completed.result.is_error);
                let output = process.run(&input).await;
                warn_ignored_control(&process, CommandPoint::PostToolUse, &output);
                completed.context.extend(output.context);
                Ok(completed)
            }
        },
    )
}

fn register_tool_batch(
    interception: &mimir_agent::AgentInterception,
    process: Arc<CommandProcess>,
    session_id: &str,
    cwd: &Path,
) -> InterceptionRegistration {
    let owner = InterceptionOwner::native(format!("command:{}", process.name()));
    let session_id = session_id.to_string();
    let cwd = cwd.to_path_buf();
    interception.intercept_turn_stopping(owner, InterceptionPlacement::Normal, move |stopping| {
        let process = Arc::clone(&process);
        let session_id = session_id.clone();
        let cwd = cwd.clone();
        async move {
            if stopping.tool_calls.is_empty() {
                return Ok(TurnStoppingOutcome::Continue);
            }
            let mut input = command_input(
                CommandPoint::PostToolBatch,
                &session_id,
                &cwd,
                stopping.turn,
                stopping.message_count,
            );
            input.tool_batch = stopping
                .tool_calls
                .iter()
                .map(|tool| CommandToolResult {
                    tool_name: tool.name.clone(),
                    tool_input: tool.input.clone(),
                    tool_result: tool.result.clone(),
                    tool_is_error: tool.is_error,
                })
                .collect();
            let output = process.run(&input).await;
            warn_ignored_control(&process, CommandPoint::PostToolBatch, &output);
            let steering = output.context.join("\n");
            if steering.trim().is_empty() {
                Ok(TurnStoppingOutcome::Continue)
            } else {
                Ok(TurnStoppingOutcome::Steer(steering))
            }
        }
    })
}

fn register_observer(
    broker: &SessionObservationBroker,
    processes: BTreeMap<CommandPoint, Vec<Arc<CommandProcess>>>,
    cwd: &Path,
) -> ObservationRegistration {
    let states = Arc::new(Mutex::new(CommandObservationStates::default()));
    let owner = ObservationOwner::native("configured-command:observations");
    let cwd = cwd.to_path_buf();
    broker.observe(owner, move |observation| {
        let processes = processes.clone();
        let cwd = cwd.clone();
        let states = Arc::clone(&states);
        async move {
            let state = {
                let mut states = states.lock().expect("command observation state lock");
                ingest_observation(&mut states, &observation)
            };
            run_observation_commands(&processes, &cwd, &observation, &state).await;
            Ok(())
        }
    })
}

async fn run_observation_commands(
    processes: &BTreeMap<CommandPoint, Vec<Arc<CommandProcess>>>,
    cwd: &Path,
    observation: &SessionObservation,
    state: &CommandObservationState,
) {
    for (point, point_processes) in processes {
        let Some(input) = observation_input(*point, cwd, observation, state) else {
            continue;
        };
        run_observation_processes(point_processes, &input).await;
    }
}

async fn run_observation_processes(processes: &[Arc<CommandProcess>], input: &CommandInput) {
    for process in processes {
        let output = process.run(input).await;
        warn_ignored_control(process, process.point(), &output);
    }
}

fn observation_input(
    point: CommandPoint,
    cwd: &Path,
    observation: &SessionObservation,
    state: &CommandObservationState,
) -> Option<CommandInput> {
    let turn = observation.source.turn.unwrap_or_default();
    let message_count = match point {
        CommandPoint::AfterModelResponse | CommandPoint::BeforeModelRequest => {
            state.request_message_count
        }
        _ => state.current_message_count,
    };
    let mut input = command_input(
        point,
        &observation.source.session_id,
        cwd,
        turn,
        message_count,
    );
    match (point, &observation.event) {
        (CommandPoint::TurnStart, SessionEvent::Turn(TurnEvent::Started { turn })) => {
            input.turn = *turn;
        }
        (
            CommandPoint::BeforeModelRequest,
            SessionEvent::Turn(TurnEvent::ModelRequestStarted {
                turn,
                model,
                message_count,
                token_estimate,
                system_prompt_tokens,
                tool_definitions_tokens,
                conversation_history_tokens,
                tool_results_tokens,
                attachments_tokens,
                request_local_guidance,
                ..
            }),
        ) => {
            input.turn = *turn;
            input.message_count = *message_count;
            input.model = Some(json!({
                "model": model,
                "token_estimate": token_estimate,
                "system_prompt_tokens": system_prompt_tokens,
                "tool_definitions_tokens": tool_definitions_tokens,
                "conversation_history_tokens": conversation_history_tokens,
                "tool_results_tokens": tool_results_tokens,
                "attachments_tokens": attachments_tokens,
                "request_local_guidance": request_local_guidance,
            }));
        }
        (
            CommandPoint::AfterModelResponse | CommandPoint::TurnComplete,
            SessionEvent::Turn(TurnEvent::Completed {
                turn,
                stop_reason,
                usage,
            }),
        ) => {
            input.turn = *turn;
            input.model = Some(json!({
                "model": state.model,
                "stop_reason": stop_reason,
                "usage": usage,
            }));
        }
        _ => return None,
    }
    Some(input)
}

fn command_input(
    point: CommandPoint,
    session_id: &str,
    cwd: &Path,
    turn: u32,
    message_count: usize,
) -> CommandInput {
    let mut input = CommandInput::new(point, turn, message_count);
    input.session_id = Some(session_id.to_string());
    input.cwd = Some(cwd.to_path_buf());
    input
}

fn apply_input_update(original: &Value, update: Value) -> Value {
    match (original, update) {
        (Value::Object(original), Value::Object(update)) => {
            let mut effective = original.clone();
            effective.extend(update);
            Value::Object(effective)
        }
        (_, update) => update,
    }
}

async fn run_pre_tool_processes(
    processes: &[Arc<CommandProcess>],
    input: &CommandInput,
) -> CommandOutput {
    let mut combined = CommandOutput::default();
    for process in processes {
        let CommandOutput {
            decision,
            updated_input,
            context,
        } = process.run(input).await;
        match (&combined.decision, decision) {
            (CommandDecision::Deny { .. }, _) | (_, CommandDecision::NoOpinion) => {}
            (_, CommandDecision::Allow) => combined.decision = CommandDecision::Allow,
            (_, CommandDecision::Deny { reason }) => {
                combined.decision = CommandDecision::Deny { reason };
            }
        }
        if let Some(update) = updated_input {
            merge_input_update(&mut combined.updated_input, update);
        }
        combined.context.extend(context);
    }
    combined
}

fn merge_input_update(existing: &mut Option<Value>, update: Value) {
    let Some(current) = existing else {
        *existing = Some(update);
        return;
    };
    match (current, update) {
        (Value::Object(current), Value::Object(next)) => current.extend(next),
        (current, next) => *current = next,
    }
}

fn warn_ignored_control(process: &CommandProcess, point: CommandPoint, output: &CommandOutput) {
    if !matches!(output.decision, CommandDecision::NoOpinion) || output.updated_input.is_some() {
        tracing::warn!(
            command = process.name(),
            point = %point,
            "Command process control output ignored at observation/additive boundary"
        );
    }
}
