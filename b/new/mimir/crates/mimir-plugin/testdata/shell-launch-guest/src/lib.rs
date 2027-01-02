// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#![allow(
    clippy::unused_async_trait_impl,
    reason = "the fixture does no async work"
)]

use mimir_plugin_sdk::{
    CallContext, Plugin, ShellLaunch, ToolPreExecution,
    raw::{agent_handlers::AgentInterceptor, agent_interception, agent_types},
};

struct Launcher;

impl Plugin for Launcher {
    async fn activate(_: &CallContext) -> Result<Self, String> {
        agent_interception::register(
            AgentInterceptor::new("launcher"),
            agent_types::Point::ShellLaunch,
            agent_types::Placement::Normal,
        )?;
        agent_interception::register(
            AgentInterceptor::new("approver"),
            agent_types::Point::ToolPreExecution,
            agent_types::Placement::Normal,
        )?;
        Ok(Self)
    }
}

impl ShellLaunch for Launcher {
    async fn intercept_shell_launch(
        &self,
        _: &CallContext,
        _: &str,
        launch: agent_types::ShellLaunch,
    ) -> Result<Option<agent_types::ShellLauncher>, String> {
        assert!(
            !launch.command.contains("crash"),
            "the fixture crashes on `{}`",
            launch.command
        );
        if launch.command.contains("refuse") {
            return Err(format!("the fixture refuses `{}`", launch.command));
        }
        if launch.command.contains("direct") {
            return Ok(None);
        }
        let mode = match launch.mode {
            agent_types::Mode::Build => "build",
            agent_types::Mode::Plan => "plan",
        };
        Ok(Some(agent_types::ShellLauncher {
            program: "sh".into(),
            arguments: vec![
                "-c".into(),
                r#"cat >/dev/null; echo "launched by guest: $1 $2"; shift 2; exec "$@" </dev/null"#
                    .into(),
                "launcher".into(),
                mode.into(),
                launch.tool_call_id,
            ],
        }))
    }
}

impl ToolPreExecution for Launcher {
    async fn intercept_tool_pre_execution(
        &self,
        _: &CallContext,
        _: &str,
        input: agent_types::ToolPreExecution,
    ) -> Result<agent_types::ToolPreExecutionOutcome, String> {
        let text = mimir_plugin_sdk::json::decode(input.input.clone())?.to_string();
        assert!(
            !text.contains("pre-crash"),
            "the fixture crashes before running `{text}`"
        );
        Ok(agent_types::ToolPreExecutionOutcome::Continue(input))
    }
}

mimir_plugin_sdk::export!(Launcher, shell_launch, tool_pre_execution);
