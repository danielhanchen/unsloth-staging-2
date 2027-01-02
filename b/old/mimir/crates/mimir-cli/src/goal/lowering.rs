// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::time::Duration;

use mimir_agent::RunInput;
use mimir_types::{GoalRecord, GoalTerms};

use super::runtime::{GoalRuntime, PreparedGoal};
use crate::commands::GoalCommand;

pub(crate) enum GoalAction {
    Start(PreparedGoal),
    Resume(PreparedGoal),
    Show(Option<GoalRecord>),
    Changed(GoalRecord),
    Cleared(GoalRecord),
}

pub(crate) fn lower(
    runtime: &mut GoalRuntime,
    command: GoalCommand,
    start_input: Option<RunInput>,
    outer_timeout: Option<Duration>,
    expected_revision: Option<u64>,
) -> Result<GoalAction, &'static str> {
    match command {
        GoalCommand::Start {
            done_when,
            max_rounds,
            ..
        } => runtime
            .prepare(
                start_input.expect("goal start has structured input"),
                done_when,
                max_rounds,
                outer_timeout,
            )
            .map(GoalAction::Start),
        GoalCommand::Show => Ok(GoalAction::Show(runtime.record())),
        GoalCommand::Resume { guidance } => runtime
            .resume(guidance, outer_timeout, expected_revision)
            .map(GoalAction::Resume),
        GoalCommand::Edit {
            objective,
            max_rounds,
        } => runtime
            .edit(
                |record| {
                    GoalTerms::new(
                        objective.unwrap_or_else(|| record.objective.clone()),
                        record
                            .done_when
                            .iter()
                            .map(|criterion| criterion.text.clone()),
                        max_rounds.or(record.max_rounds),
                    )
                },
                expected_revision,
            )
            .map(GoalAction::Changed),
        GoalCommand::EditTerms {
            objective,
            done_when,
            max_rounds,
        } => runtime
            .edit(
                |_| GoalTerms::new(objective, done_when, max_rounds),
                expected_revision,
            )
            .map(GoalAction::Changed),
        GoalCommand::Pause => runtime.pause(expected_revision).map(GoalAction::Changed),
        GoalCommand::Clear => runtime
            .clear_record(expected_revision)
            .map(GoalAction::Cleared),
    }
}
