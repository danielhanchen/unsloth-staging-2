// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod core;

mod guest;
mod registry;
mod tui;

pub(crate) use guest::service as guest_service;

pub(crate) use core::{GoalCommand, GoalGuidance, SessionCommand, init_run_input};
pub(crate) use registry::{
    AcceptedCommand, CommandArgument, CommandAvailability, CommandDescriptor, CommandGeneration,
    CommandOutcome, CommandOwner, CommandRegistryError, CommandSnapshot, HumanCommandRegistry,
};
pub(crate) use tui::{
    CommandItem, CommandPalette, McpCommand, TuiCommand, register_session_commands, tui_commands,
};

#[cfg(test)]
pub(crate) use tui::register_test_tui_commands;
