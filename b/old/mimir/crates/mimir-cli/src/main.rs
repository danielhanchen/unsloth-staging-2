// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#![warn(clippy::pedantic)]

use crate::app::App;
use crate::app::events::EventHandler;
use crate::ui::terminal::TerminalHost;

mod agent;
mod app;
mod commands;
mod config;
mod duration;
mod events;
mod extensions;
mod file_reference;
mod headless;

mod goal;
mod llm;
mod mcp;
mod observability;

mod oauth;
mod plan;
mod plugin_commands;
mod plugin_dev;
mod runtime;
mod session;
mod skills;
mod state;
mod subagents;
mod trust;
mod ui;

/// One worker per core multiplies per-thread allocator arenas on large hosts.
const MAX_WORKER_THREADS: usize = 8;

fn main() {
    // Consume the one-use private pipe before Tokio or subprocesses exist.
    let bootstrap = match runtime::studio_local::Bootstrap::from_env() {
        Ok(bootstrap) => bootstrap,
        Err(error) => {
            eprintln!("Error: {error}");
            std::process::exit(1);
        }
    };
    rustls::crypto::ring::default_provider()
        .install_default()
        .expect("rustls crypto provider should be installed exactly once");
    let studio = match bootstrap.map(runtime::studio_local::Bootstrap::connect) {
        None => None,
        Some(Ok(studio)) => Some(studio),
        Some(Err(error)) => {
            eprintln!("Error: {error}");
            std::process::exit(1);
        }
    };
    let workers = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(MAX_WORKER_THREADS);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(workers)
        .enable_all()
        .build()
        .expect("the async runtime should start");
    if let Err(error) = runtime.block_on(run(studio)) {
        eprintln!("Error: {error}");
        std::process::exit(1);
    }
}

async fn run(studio: Option<runtime::studio_local::StudioLocal>) -> color_eyre::Result<()> {
    let command = headless::parse_env()?;
    let frontend = match &command {
        headless::Command::Tui { .. } => runtime::SessionFrontend::Tui,
        _ => runtime::SessionFrontend::Headless,
    };
    let runtime = crate::runtime::RuntimeHost::from_env(frontend, studio);
    observability::install_host_log(runtime.config_store().agent_dir());
    let result = match command {
        headless::Command::Tui {
            project_trust_override,
            resume,
        } => {
            color_eyre::install()?;
            Box::pin(run_tui(runtime.clone(), project_trust_override, resume)).await
        }
        headless::Command::Help => {
            print!("{}", headless::usage());
            Ok(())
        }
        headless::Command::PluginHelp => {
            print!("{}", headless::plugin_usage());
            Ok(())
        }
        headless::Command::Version => {
            println!("{}", headless::version());
            Ok(())
        }
        headless::Command::Run(args) => headless::run(runtime.clone(), args).await,
        headless::Command::PluginInstall { source, sha256 } => {
            plugin_commands::install(&runtime, &source, sha256.as_deref()).await
        }
        headless::Command::PluginCheck(directory) => plugin_commands::check(&runtime, &directory),
        headless::Command::PluginList { json } => plugin_commands::list(&runtime, json),
        headless::Command::PluginRemove(id) => plugin_commands::remove(&runtime, &id),
        headless::Command::PluginRun(id) => runtime.run_frontend(&id).await,
        headless::Command::PluginNew { directory, sdk } => {
            plugin_dev::new_project(&directory, sdk.as_deref())
        }
        headless::Command::PluginDev { directory, locked } => {
            plugin_dev::dev(&runtime, &directory, locked).await
        }
        headless::Command::PluginLogs { id, follow } => {
            plugin_commands::logs(&runtime, &id, follow).await
        }
        headless::Command::PluginStatePurge(args) => {
            headless::purge_plugin_state(runtime.config_store(), &args)
        }
    };
    let cleanup = runtime.shutdown().await;
    match (result, cleanup) {
        (result, Ok(())) => result,
        (Ok(()), Err(cleanup)) => Err(cleanup),
        (Err(error), Err(cleanup)) => {
            Err(error.wrap_err(format!("runtime cleanup failed: {cleanup}")))
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "startup keeps interruption and owned-resource cleanup in one lifecycle"
)]
async fn run_tui(
    runtime: crate::runtime::RuntimeHost,
    project_trust_override: Option<bool>,
    resume: Option<headless::ResumeRequest>,
) -> color_eyre::Result<()> {
    let config_store = runtime.config_store().clone();
    let startup = match resume {
        Some(request) => {
            let cwd = std::env::current_dir()?;
            let startup =
                crate::session::resolve_startup_session(request, &runtime.session_discovery, &cwd)
                    .await
                    .map_err(color_eyre::eyre::Error::msg)?;
            // Checked before the TUI opens a session that the failed load would leave active.
            if let crate::session::StartupSession::Open(session) = &startup
                && let Some(dir) = session.path.as_deref().and_then(std::path::Path::parent)
                && mimir_memory::SessionLease::try_acquire(dir, &session.id)?.is_none()
            {
                return Err(color_eyre::eyre::eyre!(
                    "Session {} is open in another Mimir process; close it there first",
                    session.id
                ));
            }
            if let crate::session::StartupSession::Open(session) = &startup
                && let Some(saved) = session.cwd.as_deref()
                && saved != cwd
            {
                std::env::set_current_dir(saved).map_err(|error| {
                    color_eyre::eyre::eyre!(
                        "Session {} was saved in {}, which cannot be opened: {error}",
                        session.id,
                        saved.display()
                    )
                })?;
            }
            Some(startup)
        }
        None => None,
    };
    let (mut session_config, mut warnings) = crate::session::SessionConfig::new_with_launch_options(
        &config_store,
        project_trust_override,
        crate::trust::ProjectTrustInteraction::Prompt,
    );
    if let Err(error) = crate::ui::theme::set_active_theme_or_default(&session_config.theme_name) {
        session_config.theme_name = crate::ui::theme::active_theme_name();
        warnings.push(format!("Ignoring configured UI theme: {error}"));
    }
    let interrupt = tokio::signal::ctrl_c();
    tokio::pin!(interrupt);
    let plugin_warnings = tokio::select! {
        biased;
        signal = &mut interrupt => { signal?; return Ok(()); }
        result = runtime.start_plugins(&session_config.cwd) => result?,
    };
    warnings.extend(plugin_warnings);
    let (attachment, host_warnings) = {
        let opening = runtime.open_controller(
            crate::runtime::SessionHostOpen {
                session_config,
                mode: mimir_agent::SessionMode::Build,
                frontend: crate::runtime::SessionFrontend::Tui,
                interactive: true,
                connection: None,
                resolve_default: false,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            },
            false,
        );
        tokio::pin!(opening);
        tokio::select! {
            biased;
            signal = &mut interrupt => {
                signal?;
                let (attachment, _) = opening.await.map_err(color_eyre::eyre::Error::msg)?;
                let shutdown = attachment.release().await;
                if shutdown.is_err() { return Err(color_eyre::eyre::eyre!("TUI setup cleanup did not settle")); }
                return Ok(());
            }
            result = &mut opening => result.map_err(color_eyre::eyre::Error::msg)?,
        }
    };
    let startup_controller = attachment.controller.clone();
    let attach_result = {
        let attaching = startup_controller.attach_tui();
        tokio::pin!(attaching);
        tokio::select! {
            biased;
            signal = &mut interrupt => {
                signal?;
                None
            }
            result = &mut attaching => Some(result),
        }
    };
    let Some(attach_result) = attach_result else {
        let _ = attachment.release().await;
        return Ok(());
    };
    let broker = match attach_result {
        Ok(broker) => broker,
        Err(error) => {
            let _ = attachment.release().await;
            return Err(color_eyre::eyre::Error::msg(error));
        }
    };

    let startup_config = attachment.controller.presentation().config.clone();

    let connect_result = {
        let connecting = crate::app::resolve_and_configure_connection(
            attachment.controller.clone(),
            config_store,
            startup_config,
            None,
        );
        tokio::pin!(connecting);
        tokio::select! {
            biased;
            signal = &mut interrupt => {
                signal?;
                None
            }
            result = &mut connecting => Some(result),
        }
    };
    let Some(connect_result) = connect_result else {
        attachment.controller.detach_tui().await;
        let _ = attachment.release().await;
        return Ok(());
    };
    if let Err(error) = connect_result {
        warnings.push(format!("Could not connect configured model: {error}"));
    }
    let mut terminal = match TerminalHost::start() {
        Ok(terminal) => terminal,
        Err(error) => {
            attachment.controller.detach_tui().await;
            let _ = attachment.release().await;
            return Err(color_eyre::eyre::eyre!(
                "Mimir needs a terminal ({error}). In a script use `mimir run \"...\"`"
            ));
        }
    };
    let events = EventHandler::new(terminal.event_reader());
    let mut app = App::new_with_session(
        events,
        attachment,
        broker,
        runtime,
        warnings.into_iter().chain(host_warnings).collect(),
    );

    if let Some(startup) = startup {
        app.open_startup_session(startup);
    }
    app.schedule_models_dev_refresh();
    let result = Box::pin(app.run(&mut terminal)).await;
    let restore_result = terminal.restore();

    match (result, restore_result) {
        (Err(error), _) => Err(error),
        (Ok(_), Err(error)) => Err(error.into()),
        (Ok(notice), Ok(())) => {
            if let Some(notice) = notice {
                println!("{notice}");
            }
            Ok(())
        }
    }
}
