// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#![allow(
    clippy::unused_async_trait_impl,
    reason = "activation only registers a command"
)]

use mimir_plugin_sdk::{
    CallContext, Commands, Plugin, bus,
    exports::human_command_handler::{CommandOutcome, CommandRequest},
    raw::human_commands,
};

struct Consumer {
    _command: human_commands::Registration,
}

impl Plugin for Consumer {
    async fn activate(_: &CallContext) -> Result<Self, String> {
        let command = human_commands::add(&human_commands::Descriptor {
            name: "count".into(),
            description: "Add to the shared counter".into(),
            aliases: vec![],
            argument: human_commands::Argument::Optional("amount".into()),
            availability: human_commands::Availability::IdleOnly,
            order: 0,
        })?;
        Ok(Self { _command: command })
    }
}

impl Commands for Consumer {
    async fn command(
        &self,
        context: &CallContext,
        request: CommandRequest,
    ) -> Result<CommandOutcome, String> {
        let amount: u64 = request
            .tail
            .trim()
            .parse()
            .map_err(|_| "expected a number")?;
        let total: u64 = bus::call(context, "counter", "add", &amount).await?;
        Ok(CommandOutcome::Display(format!("total={total}")))
    }
}

mimir_plugin_sdk::export!(Consumer, commands);
