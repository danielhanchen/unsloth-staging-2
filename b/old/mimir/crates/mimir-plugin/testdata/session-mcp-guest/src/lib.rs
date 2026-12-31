// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_plugin_sdk::{
    CallContext, Commands, Plugin,
    exports::human_command_handler::{CommandOutcome, CommandRequest},
    raw::{human_commands, session_control as api},
};
use serde::Deserialize;

struct Probe {
    _command: human_commands::Registration,
}

#[derive(Deserialize)]
struct Attach {
    id: String,
    servers: Vec<api::McpServer>,
}

impl Plugin for Probe {
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT plugin ABI fixes activation as async while this fixture completes synchronously"
    )]
    async fn activate(_: &CallContext) -> Result<Self, String> {
        let command = human_commands::add(&human_commands::Descriptor {
            name: "session-mcp".into(),
            description: "Exercise MCP admission ownership".into(),
            aliases: vec![],
            argument: human_commands::Argument::Optional("JSON action".into()),
            availability: human_commands::Availability::IdleOnly,
            order: 0,
        })?;
        Ok(Self { _command: command })
    }
}

impl Commands for Probe {
    async fn command(
        &self,
        context: &CallContext,
        request: CommandRequest,
    ) -> Result<CommandOutcome, String> {
        let request: Attach = serde_json::from_str(&request.tail).map_err(|e| e.to_string())?;
        let session = api::open(context, request.id, None, api::SummaryDefault::Inherit).await?;
        let grant = session.attach_mcp(context, request.servers).await?;
        grant.close().await?;
        Ok(CommandOutcome::Display("closed".into()))
    }
}

mimir_plugin_sdk::export!(Probe, commands);
