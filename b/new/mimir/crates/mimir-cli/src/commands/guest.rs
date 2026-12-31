// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_plugin::{
    GuestHumanCommandCallback, HumanCommandArgument as GuestArgument,
    HumanCommandAvailability as GuestAvailability, HumanCommandDescriptor as GuestDescriptor,
    HumanCommandRegistration, HumanCommandsService, human_command_handler,
};

use super::{
    CommandArgument, CommandAvailability, CommandDescriptor, CommandGeneration, CommandOutcome,
    CommandOwner, HumanCommandRegistry,
};

pub(crate) fn service(
    registry: HumanCommandRegistry,
    sessions: std::sync::Weak<crate::runtime::session_registry::LiveSessions>,
) -> HumanCommandsService {
    HumanCommandsService::new(
        move |plugin_id,
              activation,
              callback,
              descriptor,
              expected,
              guest,
              activation_gate,
              publication| {
            let owner = CommandOwner::guest(plugin_id, &activation);
            let descriptor = descriptor_from_guest(descriptor);

            let sessions = sessions.clone();
            let command_name = descriptor.name.clone();
            let contribution = registry
                .register_guest(
                    owner.clone(),
                    descriptor,
                    expected.map(CommandGeneration::from_raw),
                    move |generation, tail, invocation| {
                        let guest = guest.clone();
                        let callback: GuestHumanCommandCallback = callback;

                        let command_name = command_name.clone();
                        let sessions = sessions.clone();
                        async move {
                            let session_id = invocation.session_id.clone();
                            let outcome = guest
                                .execute_accepted_command(
                                    callback,
                                    generation.get(),
                                    command_name,
                                    tail,
                                    invocation,
                                )
                                .await?;
                            outcome_from_guest(outcome, &sessions, session_id.as_deref())
                        }
                    },
                    activation_gate,
                    publication,
                )
                .map_err(|error| error.to_string())?;
            let generation = contribution.generation();
            let retirement_registry = registry.clone();
            Ok(HumanCommandRegistration::new(generation.get(), move || {
                let retirement = retirement_registry.withdraw(&owner, generation);
                async move { retirement.await.map_err(|error| error.to_string()) }
            }))
        },
    )
}

fn descriptor_from_guest(descriptor: GuestDescriptor) -> CommandDescriptor {
    CommandDescriptor::new(
        descriptor.name,
        descriptor.description,
        match descriptor.argument {
            GuestArgument::None => CommandArgument::None,
            GuestArgument::Optional(hint) => CommandArgument::optional(hint),
        },
        descriptor.order,
    )
    .aliases(descriptor.aliases)
    .availability(match descriptor.availability {
        GuestAvailability::IdleOnly => CommandAvailability::IdleOnly,
        GuestAvailability::Any => CommandAvailability::Any,
    })
}

fn outcome_from_guest(
    outcome: human_command_handler::Outcome,
    sessions: &std::sync::Weak<crate::runtime::session_registry::LiveSessions>,
    session_id: Option<&str>,
) -> Result<CommandOutcome, String> {
    let (catalog, mode, cwd) = if matches!(&outcome, human_command_handler::Outcome::Submit(submission) if !submission.input.subagent_mentions.is_empty() || !submission.input.references.is_empty())
    {
        let controller = sessions
            .upgrade()
            .ok_or("session runtime is closed")?
            .current(session_id.ok_or("subagent mentions require a live session")?)
            .map_err(|error| error.message())?
            .upgrade()
            .ok_or("session is closed")?;
        controller.input_context()?;
        (
            controller
                .subagents()
                .types()
                .into_iter()
                .map(
                    |definition| mimir_plugin::session_control::SubagentDescription {
                        name: definition.name,
                        description: definition.description,
                        plan_eligible: definition.plan_eligible,
                    },
                )
                .collect(),
            controller.configuration().selected.mode,
            Some(controller.configuration().settings.cwd),
        )
    } else {
        (Vec::new(), mimir_agent::SessionMode::Build, None)
    };
    Ok(match outcome {
        human_command_handler::Outcome::Display(message) => CommandOutcome::Display(message),
        human_command_handler::Outcome::Handled => CommandOutcome::Handled,
        human_command_handler::Outcome::Submit(submission) => CommandOutcome::Submit {
            input: Box::new(crate::runtime::controller::plugin_input(
                submission.input,
                &catalog,
                mode,
                cwd.as_deref(),
            )?),
            delivery: match submission.delivery {
                mimir_plugin::session_control::Delivery::Start => {
                    crate::runtime::controller::InputDelivery::Start
                }
                mimir_plugin::session_control::Delivery::FollowUp => {
                    crate::runtime::controller::InputDelivery::FollowUp
                }
            },
        },
    })
}
