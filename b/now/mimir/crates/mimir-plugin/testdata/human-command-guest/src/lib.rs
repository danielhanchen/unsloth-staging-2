// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#![allow(
    clippy::same_length_and_capacity,
    reason = "wit-bindgen canonical ABI marshalling intentionally reconstructs buffers with equal length and capacity; invocation attributes cannot scope this generated code"
)]
wit_bindgen::generate!({
    path: "../../../mimir-plugin-sdk/wit",
    inline: r#"package mimir:fixture;
        world fixture {
            include mimir:plugin/component@6.0.0;
            export mimir:commands/human-command-handler@4.0.0;
        }
    "#,
    world: "fixture",
    generate_all,
});

use std::sync::atomic::{AtomicBool, Ordering};

use exports::mimir::commands::human_command_handler;
use mimir::{
    commands::{command_handlers, human_commands},
    plugin_core::plugin_runtime as runtime,
};

struct HumanCommandGuest;
thread_local! { static COMMANDS: std::cell::RefCell<Vec<human_commands::Registration>> = const { std::cell::RefCell::new(Vec::new()) }; }

static COMMAND_TRAPPED: AtomicBool = AtomicBool::new(false);

impl exports::mimir::plugin_core::lifecycle::Guest for HumanCommandGuest {
    async fn activate(_context: &mimir::plugin_core::plugin_runtime::CallContext) {
        let command = human_commands::add(&human_commands::Descriptor {
            name: "echo".into(),
            description: "Display guest command input".into(),
            aliases: vec!["say".into()],
            argument: human_commands::Argument::Optional("text".into()),
            // Display-only: admitted during active work by design.
            availability: human_commands::Availability::Any,
            order: 20,
        })
        .expect("display command should register");
        COMMANDS.with(|commands| commands.borrow_mut().push(command));
        let command = human_commands::add(&human_commands::Descriptor {
            name: "ask".into(),
            description: "Submit guest command input as a prompt".into(),
            aliases: Vec::new(),
            argument: human_commands::Argument::Optional("text".into()),
            availability: human_commands::Availability::IdleOnly,
            order: 21,
        })
        .expect("prompt command should register");
        COMMANDS.with(|commands| commands.borrow_mut().push(command));
        let command = human_commands::add(&human_commands::Descriptor {
            name: "context".into(),
            description: "Display the mediated operation frontend".into(),
            aliases: Vec::new(),
            argument: human_commands::Argument::None,
            availability: human_commands::Availability::IdleOnly,
            order: 22,
        })
        .expect("context command should register");
        COMMANDS.with(|commands| commands.borrow_mut().push(command));

        let command = human_commands::add(&human_commands::Descriptor {
            name: "operation".into(),
            description: "Display mediated command operation context".into(),
            aliases: Vec::new(),
            argument: human_commands::Argument::None,
            availability: human_commands::Availability::IdleOnly,
            order: 23,
        })
        .expect("operation command should register");
        COMMANDS.with(|commands| commands.borrow_mut().push(command));
    }
}

impl human_command_handler::Guest for HumanCommandGuest {
    fn get_handler() -> command_handlers::HumanCommand {
        command_handlers::HumanCommand::new()
    }

    async fn execute_command(
        _handler: &command_handlers::HumanCommand,
        context: &mimir::plugin_core::plugin_runtime::CallContext,
        request: human_command_handler::CommandRequest,
    ) -> Result<human_command_handler::CommandOutcome, String> {
        match (request.name.as_str(), request.tail.as_str()) {
            (_, "trap-once") if !COMMAND_TRAPPED.swap(true, Ordering::SeqCst) => {
                panic!("requested one-shot command trap");
            }
            (_, "wait-cancel") => {
                context.cancelled().await;
                Err("cancelled".into())
            }
            (_, "fail") => Err("requested command failure".into()),
            ("echo", "held") => {
                use mimir::host::process;
                let running = process::start(context, &process::StartOptions {
                    program: "/bin/sh".into(),
                    arguments: vec!["-c".into(), "echo $$ > held-command.pid; touch held-command.started; while [ ! -f held-command.release ]; do sleep 0.05; done; printf held".into()],
                    working_directory: None, environment: Vec::new(),
                }, None).map_err(|_| "held process failed to start".to_string())?;
                let (stdout, stderr, status) =
                    futures::join!(drain(running.stdout), drain(running.stderr), async {
                        running.completion.await
                    });
                running
                    .stdin_completion
                    .await
                    .map_err(|_| "held stdin failed".to_string())?;
                let status = status.map_err(|_| "held process cancelled".to_string())?;
                if !status.success || !stderr.is_empty() || stdout != b"held" {
                    return Err("held process failed".into());
                }
                Ok(human_command_handler::CommandOutcome::Display(
                    "guest:held".into(),
                ))
            }
            ("echo", "usage") => {
                use mimir::usage::aggregate_usage::{self, QueryRequest, Scope};
                let snapshot = aggregate_usage::query(QueryRequest {
                    scope: Scope::CurrentRoot,
                    start_date: None,
                    end_date: "2026-09-26".into(),
                    as_of: "2026-09-26T12:00:00Z".into(),
                    timezone_offset_minutes: 0,
                })
                .await?;
                Ok(human_command_handler::CommandOutcome::Display(format!(
                    "usage:{}",
                    snapshot.totals.requests
                )))
            }
            ("echo", _) => Ok(human_command_handler::CommandOutcome::Display(format!(
                "guest:{}",
                request.tail
            ))),
            ("ask", _) => Ok(human_command_handler::CommandOutcome::Submit(
                human_command_handler::CommandSubmission {
                    input: mimir::sessions::session_control::Input {
                        references: Vec::new(),
                        subagent_mentions: Vec::new(),
                        text: format!("prompt:{}", request.tail),
                        images: vec![],
                        skills: vec![],
                    },
                    delivery: mimir::sessions::session_control::Delivery::Start,
                },
            )),
            ("context", _) => {
                let frontend = match context.snapshot().unwrap().frontend {
                    runtime::Frontend::Tui => "tui",
                    runtime::Frontend::Headless => "headless",
                };
                Ok(human_command_handler::CommandOutcome::Display(format!(
                    "frontend:{frontend}"
                )))
            }
            ("operation", _) => {
                let snapshot = context.snapshot().unwrap();
                Ok(human_command_handler::CommandOutcome::Display(format!(
                    "operation:{}:deadline:{}:cancelled:{}",
                    snapshot.operation_id,
                    snapshot.deadline_remaining_ms.is_some(),
                    snapshot.cancelled
                )))
            }
            _ => Err(format!("unknown command {}", request.name)),
        }
    }
}

async fn drain(mut output: mimir::host::process::Output) -> Vec<u8> {
    let mut bytes = Vec::new();
    loop {
        let (status, chunk) = output.data.read(Vec::with_capacity(128)).await;
        bytes.extend(chunk);
        if matches!(status, wit_bindgen::StreamResult::Dropped) {
            break;
        }
    }
    let _ = output.completion.await;
    bytes
}

export!(HumanCommandGuest);
