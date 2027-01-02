// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::future::Future;
use std::sync::Arc;

use mimir_provider::{CompletionRequest, CompletionStream};
use mimir_tools::ToolResult;
use mimir_tools::shell::{ShellLaunch, ShellLauncher};

use super::{
    AgentInterception, GuestInterceptionIdentity, InterceptionOwner, InterceptionPlacement,
    InterceptionRegistration, ModelRequestOutcome, ModelResponseStreamInvocation, ModelStreamError,
    ToolExecution, ToolExecutionError, ToolExecutionNext, ToolPostExecution, ToolPreExecution,
    ToolPreExecutionOutcome, TurnInput, TurnInputOutcome, TurnStopping, TurnStoppingOutcome,
};

/// Registration view that preserves one guest callback's session-stable ordering slot.
pub struct GuestInterception<'a> {
    pub(super) interception: &'a AgentInterception,
    pub(super) identity: GuestInterceptionIdentity,
}

impl GuestInterception<'_> {
    pub fn intercept_turn_input<F, Fut>(
        self,
        owner: InterceptionOwner,
        placement: InterceptionPlacement,
        callback: F,
    ) -> Result<InterceptionRegistration, String>
    where
        F: Fn(TurnInput) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<TurnInputOutcome, String>> + Send + 'static,
    {
        self.interception.try_register(
            owner,
            placement,
            Some(self.identity),
            &self.interception.core.turn_input,
            Arc::new(move |input| Box::pin(callback(input))),
        )
    }

    pub fn intercept_model_request<F, Fut>(
        self,
        owner: InterceptionOwner,
        placement: InterceptionPlacement,
        callback: F,
    ) -> Result<InterceptionRegistration, String>
    where
        F: Fn(CompletionRequest) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ModelRequestOutcome, String>> + Send + 'static,
    {
        self.interception.try_register(
            owner,
            placement,
            Some(self.identity),
            &self.interception.core.model_request,
            Arc::new(move |request| Box::pin(callback(request))),
        )
    }

    pub fn intercept_model_response_stream<F, Fut, E>(
        self,
        owner: InterceptionOwner,
        placement: InterceptionPlacement,
        callback: F,
    ) -> Result<InterceptionRegistration, String>
    where
        F: Fn(ModelResponseStreamInvocation) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<CompletionStream, E>> + Send + 'static,
        E: Into<ModelStreamError> + Send + 'static,
    {
        self.interception.try_register(
            owner,
            placement,
            Some(self.identity),
            &self.interception.core.model_stream,
            Arc::new(move |invocation| {
                let future = callback(invocation);
                Box::pin(async move { future.await.map_err(Into::into) })
            }),
        )
    }

    pub fn intercept_tool_pre_execution<F, Fut>(
        self,
        owner: InterceptionOwner,
        placement: InterceptionPlacement,
        callback: F,
    ) -> Result<InterceptionRegistration, String>
    where
        F: Fn(ToolPreExecution) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ToolPreExecutionOutcome, String>> + Send + 'static,
    {
        self.interception.try_register(
            owner,
            placement,
            Some(self.identity),
            &self.interception.core.tool_pre,
            Arc::new(move |input| Box::pin(callback(input))),
        )
    }

    pub fn intercept_tool_execution<F, Fut, E>(
        self,
        owner: InterceptionOwner,
        placement: InterceptionPlacement,
        callback: F,
    ) -> Result<InterceptionRegistration, String>
    where
        F: Fn(ToolExecution, ToolExecutionNext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ToolResult, E>> + Send + 'static,
        E: Into<ToolExecutionError> + Send + 'static,
    {
        self.interception.try_register(
            owner,
            placement,
            Some(self.identity),
            &self.interception.core.tool_execution,
            Arc::new(move |input, next| {
                let future = callback(input, next);
                Box::pin(async move { future.await.map_err(Into::into) })
            }),
        )
    }

    pub fn intercept_tool_post_execution<F, Fut>(
        self,
        owner: InterceptionOwner,
        placement: InterceptionPlacement,
        callback: F,
    ) -> Result<InterceptionRegistration, String>
    where
        F: Fn(ToolPostExecution) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ToolPostExecution, String>> + Send + 'static,
    {
        self.interception.try_register(
            owner,
            placement,
            Some(self.identity),
            &self.interception.core.tool_post,
            Arc::new(move |input| Box::pin(callback(input))),
        )
    }

    pub fn intercept_turn_stopping<F, Fut>(
        self,
        owner: InterceptionOwner,
        placement: InterceptionPlacement,
        callback: F,
    ) -> Result<InterceptionRegistration, String>
    where
        F: Fn(TurnStopping) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<TurnStoppingOutcome, String>> + Send + 'static,
    {
        self.interception.try_register(
            owner,
            placement,
            Some(self.identity),
            &self.interception.core.turn_stopping,
            Arc::new(move |input| Box::pin(callback(input))),
        )
    }

    pub fn intercept_shell_launch<F, Fut>(
        self,
        owner: InterceptionOwner,
        placement: InterceptionPlacement,
        callback: F,
    ) -> Result<InterceptionRegistration, String>
    where
        F: Fn(ShellLaunch) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Option<ShellLauncher>, String>> + Send + 'static,
    {
        self.interception.try_register(
            owner,
            placement,
            Some(self.identity),
            &self.interception.core.shell_launch,
            Arc::new(move |launch| Box::pin(callback(launch))),
        )
    }
}
