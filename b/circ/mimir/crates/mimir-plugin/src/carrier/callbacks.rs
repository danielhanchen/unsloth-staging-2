// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::driver::{CallFuture, Endpoint, Invocation};
use super::{
    GuestAgentInterceptorCallback, GuestHumanCommandCallback, GuestInterceptor,
    GuestLazySkillCallback, GuestModelStreamNext, GuestStore, GuestToolExecutionNext,
    OptionalExports, Resource, agent_types, bindings, human_command_handler,
    prompt_context_handler,
};
use wasmtime::component::Accessor;

impl GuestInterceptor {
    pub(super) fn endpoint(&self) -> Result<Endpoint, String> {
        self.mount_failure.ensure_healthy()?;
        self.instance
            .lock()
            .map_err(|_| "guest execution is unavailable".to_string())?
            .as_ref()
            .map(|driver| driver.endpoint.clone())
            .ok_or_else(|| "guest activation has retired".to_string())
    }

    /// Model-facing reason a carrier failure ended this activation, and whether it is restarting.
    #[must_use]
    pub fn outage(&self) -> Option<String> {
        self.mount_failure.outage()
    }

    /// True while the plugin is mounted but not running; false once disabled, uninstalled or replaced.
    pub async fn is_down(&self) -> bool {
        self.mount_failure.is_down().await
    }

    #[must_use]
    pub fn plugin_id(&self) -> String {
        self.mount_failure.plugin_id()
    }

    async fn invoke_agent_callback<T, F>(
        &self,
        invocation: Invocation,
        callback: GuestAgentInterceptorCallback,
        call: F,
    ) -> Result<T, String>
    where
        T: Send + 'static,
        F: for<'a> FnOnce(
                &'a OptionalExports,
                &'a Accessor<GuestStore>,
                super::CallContext,
                Resource<bindings::mimir::agent::agent_handlers::AgentInterceptor>,
            ) -> CallFuture<'a, Result<T, String>>
            + Send
            + 'static,
    {
        self.endpoint()?
            .call(invocation, move |bindings, accessor, context| {
                call(
                    &bindings.callbacks,
                    accessor,
                    context,
                    Resource::new_borrow(callback.0),
                )
            })
            .await
    }

    pub(super) async fn load_lazy_skill(
        &self,
        callback: GuestLazySkillCallback,
        request: prompt_context_handler::Request,
        context: mimir_tools::prompt_context::SkillLoadContext,
    ) -> Result<String, String> {
        let endpoint = self.endpoint()?;
        let call = endpoint.call(
            super::driver::Invocation {
                point: "lazy-skill",
                deadline: context.deadline(),
                ..Default::default()
            },
            move |bindings, accessor, context| {
                Box::pin(async move {
                    bindings
                        .callbacks
                        .lazy_skill()?
                        .call_load_skill(
                            accessor,
                            Resource::new_borrow(callback.0),
                            context,
                            request,
                        )
                        .await
                })
            },
        );
        tokio::select! {
            biased;
            () = context.cancellation().cancelled() => Err("guest lazy-skill cancelled".into()),
            result = call => result,
        }
    }

    pub async fn execute_accepted_command(
        &self,
        callback: GuestHumanCommandCallback,
        generation: u64,
        name: String,
        tail: String,
        invocation: super::HumanCommandInvocation,
    ) -> Result<human_command_handler::Outcome, String> {
        self.endpoint()?
            .call(
                super::driver::Invocation {
                    point: "human-command",
                    command_generation: Some(generation),
                    session_id: invocation.session_id,
                    command_id: Some(invocation.id),
                    deadline: invocation.deadline,
                    ..Default::default()
                },
                move |bindings, accessor, context| {
                    Box::pin(async move {
                        bindings
                            .callbacks
                            .human_command()?
                            .call_execute_command(
                                accessor,
                                Resource::new_borrow(callback.0),
                                context,
                                human_command_handler::Request { name, tail },
                            )
                            .await
                    })
                },
            )
            .await
    }

    pub async fn intercept_turn_input(
        &self,
        callback: GuestAgentInterceptorCallback,
        input: agent_types::TurnInput,
    ) -> Result<agent_types::TurnInputOutcome, String> {
        self.invoke_agent_callback(
            Invocation {
                point: "turn-input",
                ..Default::default()
            },
            callback,
            move |guest, store, call_context, callback| {
                Box::pin(async move {
                    guest
                        .turn_input()?
                        .call_intercept_turn_input(store, callback, call_context, input)
                        .await
                })
            },
        )
        .await
    }

    pub async fn intercept_model_request(
        &self,
        callback: GuestAgentInterceptorCallback,
        input: agent_types::ModelRequest,
    ) -> Result<agent_types::ModelRequestOutcome, String> {
        self.invoke_agent_callback(
            Invocation {
                point: "model-request",
                ..Default::default()
            },
            callback,
            move |guest, store, call_context, callback| {
                Box::pin(async move {
                    guest
                        .model_request()?
                        .call_intercept_model_request(store, callback, call_context, input)
                        .await
                })
            },
        )
        .await
    }

    pub async fn intercept_model_response_stream(
        &self,
        callback: GuestAgentInterceptorCallback,
        next: GuestModelStreamNext,
    ) -> Result<super::GuestModelStream, String> {
        let endpoint = self.endpoint()?;
        let (opened, ready) = tokio::sync::oneshot::channel();
        let (events, receiver) = tokio::sync::mpsc::channel(64);
        let cancelled = events.clone();
        let (finished, completion) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            let call = endpoint.call(
                super::driver::Invocation {
                    point: "model-response-stream",
                    model_next: Some(next),
                    ..Default::default()
                },
                move |bindings, accessor, context| {
                    Box::pin(async move {
                        let response = match bindings
                            .callbacks
                            .model_response_stream()?
                            .call_intercept_model_response_stream(
                                accessor,
                                Resource::new_borrow(callback.0),
                                context,
                            )
                            .await?
                        {
                            Ok(response) => response,
                            Err(error) => {
                                let _ = opened.send(Err(error.clone()));
                                return Ok(Err(error));
                            }
                        };
                        let (closed, stream_closed) = tokio::sync::oneshot::channel();
                        let (terminal, result) = tokio::sync::oneshot::channel();
                        accessor.with(|mut access| -> wasmtime::Result<()> {
                            response
                                .events
                                .pipe(&mut access, super::stream::EventSink::new(events, closed))?;
                            response
                                .completion
                                .pipe(&mut access, super::stream::Completion(Some(terminal)))?;
                            Ok(())
                        })?;
                        let _ = opened.send(Ok(()));
                        // Keep the invocation lease until both returned channels finish.
                        let (_, result) = tokio::join!(stream_closed, result);
                        Ok(result.unwrap_or_else(|_| {
                            Err("guest model stream cancelled without completion".to_string())
                        }))
                    })
                },
            );
            let result = tokio::select! {
                biased;
                () = cancelled.closed() => Err("guest model stream consumer closed".into()),
                result = call => result,
            };
            let _ = finished.send(result);
        });
        ready
            .await
            .map_err(|_| "guest model stream failed to open".to_string())??;
        Ok(super::GuestModelStream {
            events: receiver,
            completion,
        })
    }

    /// An `Err` may be the guest's refusal of the launch.
    pub async fn intercept_shell_launch(
        &self,
        callback: GuestAgentInterceptorCallback,
        input: agent_types::ShellLaunch,
        context: mimir_tools::ToolContext,
    ) -> Result<Option<agent_types::ShellLauncher>, String> {
        self.invoke_agent_callback(
            Invocation {
                point: "shell-launch",
                tool_context: Some(context),
                ..Default::default()
            },
            callback,
            move |guest, store, call_context, callback| {
                Box::pin(async move {
                    guest
                        .shell_launch()?
                        .call_intercept_shell_launch(store, callback, call_context, input)
                        .await
                })
            },
        )
        .await
    }

    pub async fn intercept_tool_pre_execution(
        &self,
        callback: GuestAgentInterceptorCallback,
        input: agent_types::ToolPreExecution,
        context: mimir_tools::ToolContext,
    ) -> Result<agent_types::ToolPreExecutionOutcome, String> {
        self.invoke_agent_callback(
            Invocation {
                point: "tool-pre-execution",
                tool_context: Some(context),
                ..Default::default()
            },
            callback,
            move |guest, store, call_context, callback| {
                Box::pin(async move {
                    guest
                        .tool_pre_execution()?
                        .call_intercept_tool_pre_execution(store, callback, call_context, input)
                        .await
                })
            },
        )
        .await
    }

    pub async fn intercept_tool_execution(
        &self,
        callback: GuestAgentInterceptorCallback,
        input: agent_types::ToolExecution,
        next: GuestToolExecutionNext,
        context: mimir_tools::ToolContext,
    ) -> Result<agent_types::ToolResult, String> {
        self.invoke_agent_callback(
            Invocation {
                point: "tool-execution",
                tool_next: Some(next),
                tool_context: Some(context),
                ..Default::default()
            },
            callback,
            move |guest, store, call_context, callback| {
                Box::pin(async move {
                    guest
                        .tool_execution()?
                        .call_intercept_tool_execution(store, callback, call_context, input)
                        .await
                })
            },
        )
        .await
    }

    pub async fn execute_contributed_tool_at_generation(
        &self,
        callback: GuestAgentInterceptorCallback,
        input: agent_types::ToolExecution,
        context: mimir_tools::ToolContext,
        generation: mimir_tools::ToolGeneration,
    ) -> Result<agent_types::ToolResult, String> {
        self.invoke_agent_callback(
            Invocation {
                point: "contributed-tool",
                tool_context: Some(context),
                tool_generation: Some(generation),
                ..Default::default()
            },
            callback,
            move |guest, store, call_context, callback| {
                Box::pin(async move {
                    guest
                        .tool_execution()?
                        .call_intercept_tool_execution(store, callback, call_context, input)
                        .await
                })
            },
        )
        .await
    }

    pub async fn intercept_tool_post_execution(
        &self,
        callback: GuestAgentInterceptorCallback,
        input: agent_types::ToolPostExecution,
        context: mimir_tools::ToolContext,
    ) -> Result<agent_types::ToolPostExecution, String> {
        self.invoke_agent_callback(
            Invocation {
                point: "tool-post-execution",
                tool_context: Some(context),
                ..Default::default()
            },
            callback,
            move |guest, store, call_context, callback| {
                Box::pin(async move {
                    guest
                        .tool_post_execution()?
                        .call_intercept_tool_post_execution(store, callback, call_context, input)
                        .await
                })
            },
        )
        .await
    }

    pub async fn intercept_turn_stopping(
        &self,
        callback: GuestAgentInterceptorCallback,
        input: agent_types::TurnStopping,
    ) -> Result<agent_types::TurnStoppingOutcome, String> {
        self.invoke_agent_callback(
            Invocation {
                point: "turn-stopping",
                ..Default::default()
            },
            callback,
            move |guest, store, call_context, callback| {
                Box::pin(async move {
                    guest
                        .turn_stopping()?
                        .call_intercept_turn_stopping(store, callback, call_context, input)
                        .await
                })
            },
        )
        .await
    }
}

impl bindings::mimir::commands::command_handlers::Host for GuestStore {}
impl bindings::mimir::model_provider::provider_handlers::Host for GuestStore {}
impl bindings::mimir::prompt::skill_handlers::Host for GuestStore {}
impl bindings::mimir::agent::agent_handlers::Host for GuestStore {}

impl bindings::mimir::commands::command_handlers::HostHumanCommand for GuestStore {
    fn new(&mut self) -> Resource<bindings::mimir::commands::command_handlers::HumanCommand> {
        self.new_human_callback()
    }

    fn drop(
        &mut self,
        callback: Resource<bindings::mimir::commands::command_handlers::HumanCommand>,
    ) -> wasmtime::Result<()> {
        self.human_callbacks
            .remove(&callback.rep())
            .then_some(())
            .ok_or_else(|| wasmtime::Error::msg("unknown Human Command callback resource"))
    }
}

impl bindings::mimir::model_provider::provider_handlers::HostProvider for GuestStore {
    fn new(&mut self) -> Resource<bindings::mimir::model_provider::provider_handlers::Provider> {
        self.new_provider_callback()
    }

    fn drop(
        &mut self,
        callback: Resource<bindings::mimir::model_provider::provider_handlers::Provider>,
    ) -> wasmtime::Result<()> {
        self.provider_callbacks
            .remove(&callback.rep())
            .then_some(())
            .ok_or_else(|| wasmtime::Error::msg("unknown Model Provider callback resource"))
    }
}

impl bindings::mimir::prompt::skill_handlers::HostLazySkill for GuestStore {
    fn new(&mut self) -> Resource<bindings::mimir::prompt::skill_handlers::LazySkill> {
        self.new_lazy_skill_callback()
    }

    fn drop(
        &mut self,
        callback: Resource<bindings::mimir::prompt::skill_handlers::LazySkill>,
    ) -> wasmtime::Result<()> {
        self.lazy_skill_callbacks
            .remove(&callback.rep())
            .then_some(())
            .ok_or_else(|| wasmtime::Error::msg("unknown lazy-skill callback resource"))
    }
}

impl bindings::mimir::agent::agent_handlers::HostAgentInterceptor for GuestStore {
    fn new(
        &mut self,
        id: String,
    ) -> Resource<bindings::mimir::agent::agent_handlers::AgentInterceptor> {
        self.new_agent_callback(id)
    }

    fn id(
        &mut self,
        callback: Resource<bindings::mimir::agent::agent_handlers::AgentInterceptor>,
    ) -> String {
        self.agent_callback_id(&callback)
            .expect("live Agent Interceptor callback resource")
            .to_string()
    }

    fn drop(
        &mut self,
        callback: Resource<bindings::mimir::agent::agent_handlers::AgentInterceptor>,
    ) -> wasmtime::Result<()> {
        self.agent_callbacks
            .remove(&callback.rep())
            .map(|_| ())
            .ok_or_else(|| wasmtime::Error::msg("unknown Agent Interceptor callback resource"))
    }
}
