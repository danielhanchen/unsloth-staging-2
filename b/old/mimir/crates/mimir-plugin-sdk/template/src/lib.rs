// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_plugin_sdk::{
    CallContext, Commands, Plugin, Tool,
    exports::human_command_handler::{CommandOutcome, CommandRequest},
    raw::{agent_types::ToolResult, human_commands},
    tool,
};
use std::cell::Cell;

struct Counter {
    count: Cell<u64>,
    _command: human_commands::Registration,
}

impl Plugin for Counter {
    async fn activate(_: &CallContext) -> Result<Self, String> {
        let command = human_commands::add(&human_commands::Descriptor {
            name: "counter".into(),
            description: "Count calls in this session".into(),
            aliases: Vec::new(),
            argument: human_commands::Argument::None,
            availability: human_commands::Availability::IdleOnly,
            order: 0,
        })?;
        Ok(Self {
            count: Cell::new(0),
            _command: command,
        })
    }
}

impl Commands for Counter {
    async fn command(&self, _: &CallContext, _: CommandRequest) -> Result<CommandOutcome, String> {
        self.count.set(self.count.get() + 1);
        Ok(CommandOutcome::Display(format!(
            "Count: {}",
            self.count.get()
        )))
    }
}

// A tool is its input type. Doc comments on it and its fields become the
// schema descriptions the model reads.
#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Greet {
    /// Who to greet.
    name: String,
}

impl Tool for Greet {
    type Plugin = Counter;
    const NAME: &'static str = "greet";
    const DESCRIPTION: &'static str = "Greet someone by name.";

    async fn run(self, _: &Counter, _: &CallContext) -> Result<ToolResult, String> {
        Ok(tool::text(format!("Hello, {}!", self.name)))
    }
}

mimir_plugin_sdk::export!(Counter, tools: [Greet], commands);
