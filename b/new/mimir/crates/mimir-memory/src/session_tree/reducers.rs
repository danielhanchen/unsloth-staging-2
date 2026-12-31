// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::{Result, SessionMode};
use std::collections::HashSet;

use super::leaf::SessionLeafTarget;
use mimir_types::SessionBranchState;

use super::schema::{
    PlanLifecycleStatus, PromptCommandStatus, SessionPlanLifecycle, SessionPromptCommand,
    SessionRunLifecycle,
};
use super::transcript::SessionTranscript;
use super::{SessionEntry, SessionFileContextRecord};

impl SessionTranscript {
    pub fn active_mode(&self, target: &SessionLeafTarget) -> Result<Option<SessionMode>> {
        Ok(active_mode_from_path(&self.active_path_entries(target)?))
    }
    pub fn latest_plan_lifecycle(
        &self,
        target: &SessionLeafTarget,
    ) -> Result<Option<SessionPlanLifecycle>> {
        Ok(latest_plan_lifecycle_from_path(
            &self.active_path_entries(target)?,
        ))
    }

    pub fn pending_prompt_commands(
        &self,
        target: &SessionLeafTarget,
    ) -> Result<Vec<SessionPromptCommand>> {
        Ok(pending_prompt_commands_from_path(
            &self.active_path_entries(target)?,
        ))
    }
}

pub(crate) fn active_branch_state_from_path(path: &[&SessionEntry]) -> Option<SessionBranchState> {
    path.iter()
        .rev()
        .find_map(|entry| entry.branch_state())
        .cloned()
}

pub(crate) fn active_mode_from_path(path: &[&SessionEntry]) -> Option<SessionMode> {
    path.iter().rev().find_map(|entry| entry.mode().copied())
}

pub(crate) fn latest_plan_lifecycle_from_path(
    path: &[&SessionEntry],
) -> Option<SessionPlanLifecycle> {
    path.iter()
        .rev()
        .find_map(|entry| entry.plan_lifecycle())
        .cloned()
}

/// 1 for a new plan, one more for a proposal that changed the document under review.
pub(crate) fn next_plan_version(
    version: u32,
    latest: Option<&SessionPlanLifecycle>,
    plan: &SessionPlanLifecycle,
) -> u32 {
    match latest {
        Some(latest) if latest.artifact.plan_id == plan.artifact.plan_id => {
            version
                + u32::from(
                    plan.status == PlanLifecycleStatus::ReviewPending
                        && plan.fingerprint != latest.fingerprint,
                )
        }
        _ => 1,
    }
}

/// 0 without a plan; `lifecycles` must be in branch order.
pub(crate) fn latest_plan_version<'a>(
    lifecycles: impl Iterator<Item = &'a SessionPlanLifecycle>,
) -> u32 {
    lifecycles
        .fold((0, None), |(version, latest), plan| {
            (next_plan_version(version, latest, plan), Some(plan))
        })
        .0
}

pub(crate) fn active_plan_lifecycle_from_path(
    path: &[&SessionEntry],
) -> Option<SessionPlanLifecycle> {
    path.iter()
        .rev()
        .find_map(|entry| entry.plan_lifecycle())
        .filter(|lifecycle| lifecycle.status.is_active())
        .cloned()
}

pub(crate) fn prompt_commands_from_path(path: &[&SessionEntry]) -> Vec<SessionPromptCommand> {
    let mut commands = Vec::<SessionPromptCommand>::new();
    for command in path.iter().filter_map(|entry| entry.prompt_command()) {
        if let Some(existing) = commands
            .iter_mut()
            .find(|existing| existing.command_id == command.command_id)
        {
            existing.clone_from(command);
        } else {
            commands.push(command.clone());
        }
    }
    commands
}

pub(crate) fn run_lifecycles_from_path(path: &[&SessionEntry]) -> Vec<SessionRunLifecycle> {
    let mut runs = Vec::<SessionRunLifecycle>::new();
    for lifecycle in path.iter().filter_map(|entry| entry.run_lifecycle()) {
        if let Some(existing) = runs
            .iter_mut()
            .find(|existing| existing.run_id == lifecycle.run_id)
        {
            existing.clone_from(lifecycle);
        } else {
            runs.push(lifecycle.clone());
        }
    }
    runs
}

pub(crate) fn pending_prompt_commands_from_path(
    path: &[&SessionEntry],
) -> Vec<SessionPromptCommand> {
    let mut seen = HashSet::new();
    let mut pending = Vec::new();
    for command in path.iter().rev().filter_map(|entry| entry.prompt_command()) {
        if seen.insert(command.command_id.clone()) && command.status == PromptCommandStatus::Queued
        {
            pending.push(command.clone());
        }
    }
    pending.reverse();
    pending
}

pub(crate) fn current_run_lifecycle_from_path(
    path: &[&SessionEntry],
) -> Option<SessionRunLifecycle> {
    path.iter()
        .rev()
        .find_map(|entry| entry.run_lifecycle())
        .cloned()
}

pub(crate) fn active_file_context_records_from_path(
    path: &[&SessionEntry],
) -> Vec<SessionFileContextRecord> {
    path.iter()
        .filter_map(|entry| entry.file_context().cloned())
        .collect()
}
