// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use mimir_agent::{
    AgentInterception, GuestInterceptionIdentity, InterceptionFailure, InterceptionOwner,
    InterceptionPlacement, ModelRequestOutcome, ModelStreamError, ToolExecutionError,
    ToolPreExecution, ToolPreExecutionOutcome, TurnInputOutcome, TurnStoppingOutcome,
};
use mimir_plugin::{
    AgentInterceptionRegistration, AgentInterceptionService, GuestAgentInterceptorCallback,
    GuestInterceptor, GuestModelStream, GuestModelStreamNext, GuestToolExecutionNext,
    agent_types as wit,
};

use mimir_provider::CompletionStream;
use mimir_tools::ToolResult;

use mimir_types::{ProviderFailure, StreamEvent};

fn launcher_down(plugin_id: &str) -> String {
    format!(
        "the plugin `{plugin_id}`, which starts shell commands, stopped working; commands cannot run until it restarts or the user disables it"
    )
}

#[derive(Default)]
struct Watch {
    plugins: BTreeMap<String, GuestInterceptor>,
    standin: Option<mimir_agent::InterceptionRegistration>,
}

/// While a plugin is mounted but not running, native listeners stand in so no safeguard is silently dropped.
struct Standins {
    interception: AgentInterception,
    can_ask: bool,
    launchers: Mutex<Watch>,
    approvers: Mutex<Watch>,
}

impl Standins {
    /// Moves the stand-in after every listener registered so far, so running plugins still decide first.
    fn record(self: &Arc<Self>, point: wit::Point, plugin_id: &str, guest: &GuestInterceptor) {
        let standins = Arc::downgrade(self);
        let (watch, standin) = match point {
            wit::Point::ShellLaunch => (
                &self.launchers,
                self.interception.intercept_shell_launch(
                    InterceptionOwner::native("shell-launchers"),
                    InterceptionPlacement::Normal,
                    move |_| {
                        let standins = standins.upgrade();
                        async move {
                            let Some(standins) = standins else {
                                return Ok(None);
                            };
                            match Self::down(&standins.launchers).await {
                                Some(plugin_id) => Err(launcher_down(&plugin_id)),
                                None => Ok(None),
                            }
                        }
                    },
                ),
            ),
            wit::Point::ToolPreExecution => (
                &self.approvers,
                self.interception.intercept_tool_pre_execution(
                    InterceptionOwner::native("tool-approvers"),
                    InterceptionPlacement::Normal,
                    move |input| {
                        let standins = standins.upgrade();
                        async move {
                            let Some(standins) = standins else {
                                return Ok(ToolPreExecutionOutcome::Continue(input));
                            };
                            Ok(match Self::down(&standins.approvers).await {
                                Some(plugin_id) => standins.approver_down(&plugin_id, input).await,
                                None => ToolPreExecutionOutcome::Continue(input),
                            })
                        }
                    },
                ),
            ),
            _ => return,
        };
        let mut watch = watch.lock().expect("stand-in watch mutex poisoned");
        watch.plugins.insert(plugin_id.to_string(), guest.clone());
        watch.standin = Some(standin);
    }

    async fn down(watch: &Mutex<Watch>) -> Option<String> {
        let plugins = watch
            .lock()
            .expect("stand-in watch mutex poisoned")
            .plugins
            .clone();
        for (plugin_id, guest) in plugins {
            if guest.is_down().await {
                return Some(plugin_id);
            }
        }
        None
    }

    /// A shell run whose launch will be refused is not asked about: the refusal is its one answer.
    async fn approver_down(
        &self,
        plugin_id: &str,
        input: ToolPreExecution,
    ) -> ToolPreExecutionOutcome {
        let starts_shell = input.tool_name() == mimir_tools::tool_names::SHELL
            && input
                .input
                .get("action")
                .is_none_or(|action| action == "run");
        if starts_shell && Self::down(&self.launchers).await.is_some() {
            return ToolPreExecutionOutcome::Continue(input);
        }
        let reason = format!(
            "The plugin `{plugin_id}`, which decides approvals, stopped working, so this call needs your approval"
        );
        if self.can_ask {
            ToolPreExecutionOutcome::Ask(input, reason)
        } else {
            ToolPreExecutionOutcome::Deny(input, reason)
        }
    }
}

/// `can_ask` says whether a frontend answers this session's user requests.
pub(crate) fn service(interception: AgentInterception, can_ask: bool) -> AgentInterceptionService {
    let standins = Arc::new(Standins {
        interception,
        can_ask,
        launchers: Mutex::default(),
        approvers: Mutex::default(),
    });
    AgentInterceptionService::new(
        move |plugin_id, activation, callback_id, callback, point, placement, guest| {
            let identity = GuestInterceptionIdentity::new(plugin_id.clone(), callback_id);
            let owner = InterceptionOwner::guest(plugin_id.clone(), activation);
            let placement = match placement {
                wit::Placement::Normal => InterceptionPlacement::Normal,
                wit::Placement::Prepend => InterceptionPlacement::Prepend,
            };
            let registration = register(
                &standins,
                identity,
                owner,
                placement,
                callback,
                point,
                guest.clone(),
            )?;
            standins.record(point, &plugin_id, &guest);
            Ok(AgentInterceptionRegistration::new(move || async move {
                registration.retire().await;
                Ok(())
            }))
        },
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "each interception point has a distinct typed adapter in this exhaustive dispatch"
)]
fn register(
    standins: &Arc<Standins>,
    identity: GuestInterceptionIdentity,
    owner: InterceptionOwner,
    placement: InterceptionPlacement,
    callback: GuestAgentInterceptorCallback,
    point: wit::Point,
    guest: GuestInterceptor,
) -> Result<mimir_agent::InterceptionRegistration, String> {
    let interception = &standins.interception;
    let standins = Arc::downgrade(standins);
    match point {
        wit::Point::TurnInput => {
            interception
                .guest(identity)
                .intercept_turn_input(owner, placement, move |input| {
                    let guest = guest.clone();
                    let callback = callback;
                    async move {
                        let visible_text = input.visible_text().to_string();
                        match guest
                            .intercept_turn_input(callback, wit::TurnInput { visible_text })
                            .await?
                        {
                            wit::TurnInputOutcome::Continue(effective) => {
                                Ok(TurnInputOutcome::Continue(
                                    input.with_visible_text(effective.visible_text),
                                ))
                            }
                            wit::TurnInputOutcome::Reject(message) => {
                                Ok(TurnInputOutcome::Reject(message))
                            }
                        }
                    }
                })
        }
        wit::Point::ModelRequest => {
            interception
                .guest(identity)
                .intercept_model_request(owner, placement, move |request| {
                    let guest = guest.clone();
                    let callback = callback;
                    async move {
                        let projected = model_request_to_wit(&request)?;
                        match guest.intercept_model_request(callback, projected).await? {
                            wit::ModelRequestOutcome::Continue(effective) => {
                                Ok(ModelRequestOutcome::Continue(apply_model_request(
                                    request, effective,
                                )?))
                            }
                            wit::ModelRequestOutcome::Reject(message) => {
                                Ok(ModelRequestOutcome::Reject(message))
                            }
                        }
                    }
                })
        }
        wit::Point::ModelResponseStream => interception
            .guest(identity)
            .intercept_model_response_stream(owner, placement, move |invocation| {
                let guest = guest.clone();
                let callback = callback;
                async move {
                    let owner = invocation.owner().clone();
                    let generation = invocation.generation();
                    let downstream_failure =
                        Arc::new(Mutex::new(None::<(String, InterceptionFailure)>));
                    let next = guest_model_stream_next(invocation, Arc::clone(&downstream_failure));
                    let mut response = guest
                        .intercept_model_response_stream(callback, next)
                        .await
                        .map_err(|error| guest_model_stream_error(error, &downstream_failure))?;
                    let (sender, receiver) = tokio::sync::mpsc::channel(64);
                    tokio::spawn(async move {
                        loop {
                            let event = tokio::select! {
                                biased;
                                () = sender.closed() => return,
                                event = response.events.recv() => event,
                            };
                            let Some(event) = event else {
                                break;
                            };
                            match stream_event_from_wit(event) {
                                Ok(event) => {
                                    if sender.send(event).await.is_err() {
                                        return;
                                    }
                                }
                                Err(error) => {
                                    send_model_stream_error(
                                        &sender,
                                        &owner,
                                        generation,
                                        ModelStreamError::Listener(error),
                                    )
                                    .await;
                                    return;
                                }
                            }
                        }
                        let result = response
                            .completion
                            .await
                            .unwrap_or_else(|_| Err("guest model response cancelled".into()));
                        if let Err(error) = result {
                            send_model_stream_error(
                                &sender,
                                &owner,
                                generation,
                                guest_model_stream_error(error, &downstream_failure),
                            )
                            .await;
                        }
                    });
                    Ok::<CompletionStream, ModelStreamError>(CompletionStream::new(receiver))
                }
            }),
        wit::Point::ToolPreExecution => interception.guest(identity).intercept_tool_pre_execution(
            owner,
            placement,
            move |input| {
                let guest = guest.clone();
                let standins = standins.clone();
                let callback = callback;
                async move {
                    let decided = match guest
                        .intercept_tool_pre_execution(
                            callback,
                            tool_pre_to_wit(&input)?,
                            super::guest_tools::callback_context(input.execution_context())?,
                        )
                        .await
                    {
                        Err(_) if guest.outage().is_some() => {
                            let Some(standins) = standins.upgrade() else {
                                return Err("the session is closing".to_string());
                            };
                            return Ok(standins.approver_down(&guest.plugin_id(), input).await);
                        }
                        decided => decided?,
                    };
                    match decided {
                        wit::ToolPreExecutionOutcome::Continue(effective) => Ok(
                            ToolPreExecutionOutcome::Continue(tool_pre_from_wit(effective, input)?),
                        ),
                        wit::ToolPreExecutionOutcome::Ask(decision) => {
                            let effective = tool_pre_from_wit(decision.value, input)?;
                            Ok(ToolPreExecutionOutcome::Ask(effective, decision.reason))
                        }
                        wit::ToolPreExecutionOutcome::Deny(decision) => {
                            let effective = tool_pre_from_wit(decision.value, input)?;
                            Ok(ToolPreExecutionOutcome::Deny(effective, decision.reason))
                        }
                    }
                }
            },
        ),
        wit::Point::ToolExecution => interception.guest(identity).intercept_tool_execution(
            owner,
            placement,
            move |input, next| {
                let guest = guest.clone();
                let callback = callback;
                async move {
                    let template = input.clone();
                    let projected = tool_execution_to_wit(&input)?;
                    let last_result = Arc::new(Mutex::new(None::<ToolResult>));
                    let next_result = Arc::clone(&last_result);
                    let downstream_failure =
                        Arc::new(Mutex::new(None::<(String, InterceptionFailure)>));
                    let next_failure = Arc::clone(&downstream_failure);
                    let next: GuestToolExecutionNext = Box::new(move |effective| {
                        Box::pin(async move {
                            let effective = tool_execution_from_wit(effective, &template)?;
                            let result = match next.run(effective).await {
                                Ok(result) => result,
                                Err(ToolExecutionError::Downstream(failure)) => {
                                    let marker = downstream_failure_marker(&failure);
                                    *next_failure.lock().map_err(|_| {
                                        "guest downstream failure state is unavailable".to_string()
                                    })? = Some((marker.clone(), failure));
                                    return Err(marker);
                                }
                                Err(ToolExecutionError::Listener(message)) => return Err(message),
                            };
                            *next_result.lock().map_err(|_| {
                                "guest tool result state is unavailable".to_string()
                            })? = Some(result.clone());
                            tool_result_to_wit(&result)
                        })
                    });
                    let effective = match guest
                        .intercept_tool_execution(
                            callback,
                            projected,
                            next,
                            super::guest_tools::callback_context(input.execution_context())
                                .map_err(ToolExecutionError::Listener)?,
                        )
                        .await
                    {
                        Ok(effective) => effective,
                        Err(error) => {
                            if let Some((marker, failure)) = downstream_failure
                                .lock()
                                .map_err(|_| {
                                    ToolExecutionError::Listener(
                                        "guest downstream failure state is unavailable".to_string(),
                                    )
                                })?
                                .take()
                                && error.contains(&marker)
                            {
                                return Err(ToolExecutionError::Downstream(failure));
                            }
                            return Err(ToolExecutionError::Listener(error));
                        }
                    };
                    let base = last_result
                        .lock()
                        .map_err(|_| {
                            ToolExecutionError::Listener(
                                "guest tool result state is unavailable".to_string(),
                            )
                        })?
                        .take()
                        .unwrap_or_else(|| {
                            if effective.is_error {
                                ToolResult::error("")
                            } else {
                                ToolResult::success("")
                            }
                        });
                    apply_tool_result(base, effective).map_err(ToolExecutionError::Listener)
                }
            },
        ),
        wit::Point::ToolPostExecution => interception
            .guest(identity)
            .intercept_tool_post_execution(owner, placement, move |input| {
                let guest = guest.clone();
                let callback = callback;
                async move {
                    let effective = guest
                        .intercept_tool_post_execution(
                            callback,
                            tool_post_to_wit(&input)?,
                            super::guest_tools::callback_context(input.execution_context())?,
                        )
                        .await?;
                    tool_post_from_wit(effective, input)
                }
            }),
        wit::Point::TurnStopping => {
            interception
                .guest(identity)
                .intercept_turn_stopping(owner, placement, move |input| {
                    let guest = guest.clone();
                    let callback = callback;
                    async move {
                        let outcome = guest
                            .intercept_turn_stopping(callback, turn_stopping_to_wit(input)?)
                            .await?;
                        Ok(match outcome {
                            wit::TurnStoppingOutcome::Continue => TurnStoppingOutcome::Continue,
                            wit::TurnStoppingOutcome::Stop => TurnStoppingOutcome::Stop,
                            wit::TurnStoppingOutcome::Steer(value) => {
                                TurnStoppingOutcome::Steer(value)
                            }
                        })
                    }
                })
        }
        wit::Point::ShellLaunch => {
            interception
                .guest(identity)
                .intercept_shell_launch(owner, placement, move |launch| {
                    let guest = guest.clone();
                    let callback = callback;
                    async move {
                        let input = wit::ShellLaunch {
                            tool_call_id: launch.context.tool_call_id.clone().unwrap_or_default(),
                            command: launch.command,
                            working_directory: launch.working_directory.display().to_string(),
                            mode: match launch.context.session_mode {
                                mimir_types::SessionMode::Build => wit::Mode::Build,
                                mimir_types::SessionMode::Plan => wit::Mode::Plan,
                            },
                        };
                        let context = super::guest_tools::callback_context(&launch.context)?;
                        let launcher = guest
                            .intercept_shell_launch(callback, input, context)
                            .await
                            .map_err(|error| match guest.outage() {
                                Some(_) => launcher_down(&guest.plugin_id()),
                                None => error,
                            })?;
                        Ok(launcher.map(|launcher| mimir_tools::shell::ShellLauncher {
                            program: launcher.program,
                            arguments: launcher.arguments,
                        }))
                    }
                })
        }
    }
}

fn guest_model_stream_next(
    invocation: mimir_agent::ModelResponseStreamInvocation,
    downstream_failure: Arc<Mutex<Option<(String, InterceptionFailure)>>>,
) -> GuestModelStreamNext {
    Box::new(move || {
        Box::pin(async move {
            let mut source = match invocation.into_next().run().await {
                Ok(source) => source,
                Err(ModelStreamError::Downstream(failure)) => {
                    let marker = downstream_failure_marker(&failure);
                    *downstream_failure.lock().map_err(|_| {
                        "guest model-stream downstream failure state is unavailable".to_string()
                    })? = Some((marker.clone(), failure));
                    return Err(marker);
                }
                Err(ModelStreamError::Listener(message)) => return Err(message),
            };
            let (events, receiver) = tokio::sync::mpsc::channel(64);
            let (finished, completion) = tokio::sync::oneshot::channel();
            tokio::spawn(async move {
                let result = async {
                loop {
                    let event = tokio::select! {
                        biased;
                        () = events.closed() => return Err("downstream model stream consumer closed".into()),
                        event = source.recv() => event,
                    };
                    let Some(event) = event else { return Ok(()); };
                    let event = stream_event_to_wit(&event)?;
                    if events.send(event).await.is_err() { return Err("downstream model stream consumer closed".into()); }
                }
            }.await;
                let _ = finished.send(result);
            });
            Ok(GuestModelStream {
                events: receiver,
                completion,
            })
        })
    })
}

fn downstream_failure_marker(failure: &InterceptionFailure) -> String {
    format!(
        "mimir-downstream-failure:{}:{}",
        failure.owner.as_str(),
        failure.generation
    )
}

fn guest_model_stream_error(
    error: String,
    downstream_failure: &Arc<Mutex<Option<(String, InterceptionFailure)>>>,
) -> ModelStreamError {
    let Ok(mut downstream_failure) = downstream_failure.lock() else {
        return ModelStreamError::Listener(
            "guest model-stream downstream failure state is unavailable".to_string(),
        );
    };
    if let Some((marker, failure)) = downstream_failure.take()
        && error.contains(&marker)
    {
        return ModelStreamError::Downstream(failure);
    }
    ModelStreamError::Listener(error)
}

async fn send_model_stream_error(
    sender: &tokio::sync::mpsc::Sender<StreamEvent>,
    owner: &InterceptionOwner,
    generation: u64,
    error: ModelStreamError,
) {
    let failure = match error {
        ModelStreamError::Listener(message) => InterceptionFailure {
            point: "model-response-stream",
            owner: owner.clone(),
            generation,
            message,
        },
        ModelStreamError::Downstream(failure) => failure,
    };
    let _ = sender
        .send(StreamEvent::Error {
            failure: ProviderFailure::fatal(failure.to_string(), None),
        })
        .await;
}

use super::guest_interception_codec::{
    apply_model_request, apply_tool_result, model_request_to_wit, stream_event_from_wit,
    stream_event_to_wit, tool_execution_from_wit, tool_execution_to_wit, tool_post_from_wit,
    tool_post_to_wit, tool_pre_from_wit, tool_pre_to_wit, tool_result_to_wit, turn_stopping_to_wit,
};
