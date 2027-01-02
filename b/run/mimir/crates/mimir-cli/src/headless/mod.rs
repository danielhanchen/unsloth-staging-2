// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use color_eyre::eyre::{Result, WrapErr};

mod args;
mod events;
mod runner;

#[allow(unused_imports)]
pub(crate) use args::{Command, PluginStatePurgeArgs, ResumeRequest, RunArgs};
use args::{PLUGIN_USAGE, USAGE};

pub(crate) use runner::run;

use runner::{mode_name, path_string};

pub(crate) fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

pub(crate) fn usage() -> &'static str {
    USAGE
}

pub(crate) fn plugin_usage() -> &'static str {
    PLUGIN_USAGE
}

pub(crate) fn parse_env() -> Result<Command> {
    args::parse_args(std::env::args_os())
}

pub(crate) fn purge_plugin_state(
    config_store: &crate::config::ConfigStore,
    args: &PluginStatePurgeArgs,
) -> Result<()> {
    let project = std::env::current_dir().wrap_err("failed to resolve current directory")?;
    purge_plugin_state_for_project(config_store, &project, args)
}

fn purge_plugin_state_for_project(
    config_store: &crate::config::ConfigStore,
    project: &std::path::Path,
    args: &PluginStatePurgeArgs,
) -> Result<()> {
    mimir_plugin::PluginStateService::new(config_store.agent_dir().join("plugin-state"), project)
        .purge(&args.plugin_id, args.scope)?;
    println!(
        "Purged {} plugin state for `{}`.",
        match args.scope {
            mimir_plugin::StateScope::TrustedProject => "project",
            mimir_plugin::StateScope::Global => "global",
            mimir_plugin::StateScope::Memory => unreachable!("the CLI cannot select memory scope"),
        },
        args.plugin_id
    );
    Ok(())
}
