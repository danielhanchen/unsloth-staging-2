// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_plugin_sdk::{
    CallContext, Commands, Plugin, Services,
    exports::human_command_handler::{CommandOutcome, CommandRequest},
    raw::{host_paths, human_commands, plugin_services, process},
};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};
struct Probe {
    activation_session: Option<String>,
    done: Cell<u32>,
    commands: Vec<human_commands::Registration>,
    replacement: RefCell<Option<human_commands::Registration>>,
    tasks: RefCell<Vec<Rc<plugin_services::Service>>>,
    status: futures::lock::Mutex<()>,
}
impl Plugin for Probe {
    async fn activate(context: &CallContext) -> Result<Self, String> {
        let directory = std::env::current_dir().map_err(|error| error.to_string())?;
        std::fs::write("sdk-activation.txt", directory.to_string_lossy().as_bytes())
            .map_err(|error| error.to_string())?;
        let guest = directory.join("sdk-absolute café.txt");
        let native = host_paths::to_host(guest.to_str().unwrap())?;
        let mapped = host_paths::to_guest(&native)?;
        assert_eq!(mapped, guest.to_string_lossy());
        std::fs::write(&mapped, b"absolute path round trip").map_err(|error| error.to_string())?;
        assert_eq!(
            std::fs::read("sdk-absolute café.txt").unwrap(),
            b"absolute path round trip"
        );
        std::fs::write(
            "sdk-native.txt",
            host_paths::to_host(directory.to_str().unwrap())?,
        )
        .map_err(|error| error.to_string())?;
        let unix = host_paths::to_host("/").is_ok();
        let child = process::start(
            context,
            &process::StartOptions {
                program: if unix {
                    "/bin/sh".into()
                } else {
                    "powershell.exe".into()
                },
                arguments: if unix {
                    vec!["-c".into(), "pwd".into()]
                } else {
                    vec![
                        "-NoProfile".into(),
                        "-Command".into(),
                        "[Console]::OutputEncoding = [Text.UTF8Encoding]::new(); [Console]::WriteLine([Environment]::CurrentDirectory)".into(),
                    ]
                },
                working_directory: Some(host_paths::to_host(directory.to_str().unwrap())?),
                environment: Vec::new(),
            },
            None,
        )
        .map_err(|error| format!("{error:?}"))?;
        let mut output = child.stdout.data;
        let mut bytes = Vec::new();
        loop {
            let (status, chunk) = output.read(Vec::with_capacity(1024)).await;
            bytes.extend(chunk);
            if matches!(status, mimir_plugin_sdk::wit_bindgen::StreamResult::Dropped) {
                break;
            }
        }
        child.stdout.completion.await.unwrap();
        assert!(child.completion.await.unwrap().success);
        std::fs::write("sdk-process.txt", bytes).map_err(|error| error.to_string())?;
        let mut commands = Vec::new();
        for name in [
            "start", "wait", "stop", "status", "drop", "identity", "replace",
        ] {
            let registration = human_commands::add(&human_commands::Descriptor {
                name: name.into(),
                description: name.into(),
                aliases: vec![],
                argument: human_commands::Argument::Optional("kind".into()),
                availability: human_commands::Availability::IdleOnly,
                order: 0,
            })?;
            commands.push(registration);
        }
        let temporary = human_commands::add(&human_commands::Descriptor {
            name: "temporary".into(),
            description: "Withdraw before publication".into(),
            aliases: vec![],
            argument: human_commands::Argument::None,
            availability: human_commands::Availability::IdleOnly,
            order: 0,
        })?;
        temporary.close(context).await?;
        let startup = plugin_services::start_service(
            "startup",
            &mimir_plugin_sdk::json::to_wire(&()).unwrap(),
        )?;
        Ok(Self {
            activation_session: context.snapshot()?.session_id,
            done: Cell::new(0),
            commands,
            replacement: RefCell::new(None),
            tasks: RefCell::new(vec![Rc::new(startup)]),
            status: futures::lock::Mutex::new(()),
        })
    }
}
impl Services for Probe {
    async fn run_service(
        &self,
        context: &CallContext,
        name: &str,
        _: mimir_plugin_sdk::raw::agent_types::JsonValue,
    ) -> Result<(), String> {
        assert!(!context.is_cancelled());
        assert_eq!(
            std::fs::read_to_string("sdk-activation.txt").unwrap(),
            std::env::current_dir().unwrap().to_string_lossy()
        );
        if name == "pending" {
            std::future::pending::<()>().await;
        }
        wasip3::clocks::monotonic_clock::wait_until(
            wasip3::clocks::monotonic_clock::now() + 30_000_000,
        )
        .await;
        self.done.set(self.done.get() + 1);
        Ok(())
    }
}
impl Commands for Probe {
    async fn command(
        &self,
        context: &CallContext,
        request: CommandRequest,
    ) -> Result<CommandOutcome, String> {
        if request.name == "replace" {
            if request.tail == "restore" {
                self.replacement.borrow_mut().take();
            } else {
                let registration = self.commands[5].replace(&human_commands::Descriptor {
                    name: "identity".into(),
                    description: "replacement identity".into(),
                    aliases: vec![],
                    argument: human_commands::Argument::Optional("kind".into()),
                    availability: human_commands::Availability::IdleOnly,
                    order: 0,
                })?;
                *self.replacement.borrow_mut() = Some(registration);
            }
            return Ok(CommandOutcome::Display("registration changed".into()));
        }
        if request.name == "identity" {
            return Ok(CommandOutcome::Display(format!(
                "activation={:?} invoking={:?} done={}",
                self.activation_session,
                context.snapshot()?.session_id,
                self.done.get(),
            )));
        }
        if request.name == "start" {
            assert!(
                self.commands[0]
                    .close(context)
                    .await
                    .unwrap_err()
                    .contains("its own closure")
            );
        }
        let task = self.tasks.borrow().last().cloned();
        match request.name.as_str() {
            "start" => self
                .tasks
                .borrow_mut()
                .push(Rc::new(plugin_services::start_service(
                    &request.tail,
                    &mimir_plugin_sdk::json::to_wire(&()).unwrap(),
                )?)),
            "wait" => task.unwrap().wait().await?,
            "stop" => task.unwrap().stop().await?,
            "status" => {
                let _guard = self.status.lock().await;
                wasip3::clocks::monotonic_clock::wait_until(
                    wasip3::clocks::monotonic_clock::now() + 30_000_000,
                )
                .await;
            }
            "drop" => {
                self.tasks.borrow_mut().pop();
                drop(task);
            }
            _ => unreachable!(),
        }
        Ok(CommandOutcome::Display(self.done.get().to_string()))
    }
}
mimir_plugin_sdk::export!(Probe, commands, services);
