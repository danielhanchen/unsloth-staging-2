// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::{MimirError, Result};
use std::collections::{HashMap, HashSet};

use super::leaf::SessionLeafTarget;
use mimir_types::SessionBranchState;

use super::schema::{
    SessionBranchSummaryRef, SessionCompactionRef, SessionEntry, SessionFileContextRecord,
    SessionPlanLifecycle, SessionPromptCommand, SessionRunLifecycle,
};
use super::transcript::SessionTranscript;

pub(super) fn validate_canonical_transcript(transcript: &SessionTranscript) -> Result<()> {
    let mut validator = CanonicalEntryValidator::default();
    for entry in &transcript.entries {
        validator.push(entry)?;
    }
    Ok(())
}

#[derive(Debug, Default)]
pub(crate) struct CanonicalEntryValidator {
    seen: HashSet<String>,
    seen_compaction_boundaries: HashSet<String>,

    seen_compactions: HashSet<String>,
    seen_branch_entries: HashSet<String>,
    parent_by_id: HashMap<String, Option<String>>,
}

impl CanonicalEntryValidator {
    pub(crate) fn push(&mut self, entry: &SessionEntry) -> Result<()> {
        let id = entry.id().trim();
        validate_entry_basics(
            entry,
            id,
            &mut self.seen,
            &mut self.seen_compaction_boundaries,
            &mut self.seen_branch_entries,
        )?;
        validate_parent(entry, id, &self.seen_branch_entries)?;
        if entry.is_branch_entry() {
            self.parent_by_id.insert(
                id.to_string(),
                entry.parent_id().map(str::trim).map(ToString::to_string),
            );
        }

        if let Some(summary) = entry.branch_summary() {
            validate_branch_summary(id, summary)?;
        }
        if let Some(compaction) = entry.compaction() {
            validate_compaction_path(
                id,
                entry.parent_id().map(str::trim),
                compaction,
                &self.seen,
                &self.parent_by_id,
            )?;
        }

        if entry.compaction().is_some() {
            self.seen_compactions.insert(id.to_string());
        }
        if let Some(measurement) = entry.compaction_measurement() {
            let checkpoint_id = measurement.checkpoint_id.as_str();
            if checkpoint_id.is_empty()
                || checkpoint_id.trim() != checkpoint_id
                || !self.seen_compactions.contains(checkpoint_id)
                || !is_ancestor(
                    checkpoint_id,
                    entry.parent_id().map(str::trim),
                    &self.parent_by_id,
                )
            {
                return Err(MimirError::Config(format!(
                    "Checkpoint measurement entry '{id}' does not reference a canonical compaction ID on its branch"
                )));
            }
        }
        if let Some(context) = entry.file_context() {
            validate_file_context(id, context)?;
        }

        if let Some(state) = entry.branch_state() {
            validate_branch_state(id, state)?;
        }
        if let Some(command) = entry.prompt_command() {
            validate_prompt_command(id, command)?;
        }
        if let Some(lifecycle) = entry.run_lifecycle() {
            validate_run_lifecycle(id, lifecycle)?;
        }
        if let Some(lifecycle) = entry.plan_lifecycle() {
            validate_plan_lifecycle(id, lifecycle)?;
        }
        if let Some(active_leaf) = entry.active_leaf_target() {
            validate_active_leaf(id, &active_leaf, &self.seen_branch_entries)?;
        }
        Ok(())
    }
}

fn validate_entry_basics(
    entry: &SessionEntry,
    id: &str,
    seen: &mut HashSet<String>,
    seen_compaction_boundaries: &mut HashSet<String>,
    seen_branch_entries: &mut HashSet<String>,
) -> Result<()> {
    if id.is_empty() {
        return Err(MimirError::Config(
            "Session transcript contains an entry with an empty id".to_string(),
        ));
    }
    if !seen.insert(id.to_string()) {
        return Err(MimirError::Config(format!(
            "Session transcript contains duplicate entry id '{id}'"
        )));
    }
    if entry.can_start_compaction_boundary() {
        seen_compaction_boundaries.insert(id.to_string());
    }
    if entry.is_branch_entry() {
        seen_branch_entries.insert(id.to_string());
    }
    if entry.timestamp().trim().is_empty() {
        return Err(MimirError::Config(format!(
            "Session transcript entry '{id}' has an empty timestamp"
        )));
    }
    Ok(())
}

fn validate_parent(
    entry: &SessionEntry,
    id: &str,
    seen_branch_entries: &HashSet<String>,
) -> Result<()> {
    let Some(parent_id) = entry.parent_id().map(str::trim) else {
        return Ok(());
    };
    if parent_id.is_empty() {
        return Err(MimirError::Config(format!(
            "Session transcript entry '{id}' has an empty parentId"
        )));
    }
    if !seen_branch_entries.contains(parent_id) {
        return Err(MimirError::Config(format!(
            "Session transcript entry '{id}' references unknown or later parentId \
             '{parent_id}'"
        )));
    }
    Ok(())
}

pub(crate) fn validate_branch_summary(
    id: &str,
    summary: SessionBranchSummaryRef<'_>,
) -> Result<()> {
    if summary.summary.trim().is_empty() {
        return Err(MimirError::Config(format!(
            "Branch summary entry '{id}' has an empty summary"
        )));
    }
    let source_leaf_id = summary.source_leaf_id.trim();
    if source_leaf_id.is_empty() {
        return Err(MimirError::Config(format!(
            "Branch summary entry '{id}' has an empty sourceLeafId"
        )));
    }
    if let Some(target_leaf_id) = summary.target_leaf_id {
        validate_branch_summary_target(id, target_leaf_id)?;
    }
    Ok(())
}

fn validate_branch_summary_target(id: &str, target_leaf_id: &str) -> Result<()> {
    let target_leaf_id = target_leaf_id.trim();
    if target_leaf_id.is_empty() {
        return Err(MimirError::Config(format!(
            "Branch summary entry '{id}' has an empty targetLeafId"
        )));
    }
    Ok(())
}

pub(crate) fn validate_file_context(id: &str, context: &SessionFileContextRecord) -> Result<()> {
    if context.path.trim().is_empty() {
        return Err(MimirError::Config(format!(
            "File context entry '{id}' has an empty path"
        )));
    }
    if context.content_fingerprint.trim().is_empty() {
        return Err(MimirError::Config(format!(
            "File context entry '{id}' has an empty contentFingerprint"
        )));
    }
    if context.observed_at.trim().is_empty() {
        return Err(MimirError::Config(format!(
            "File context entry '{id}' has an empty observedAt"
        )));
    }
    Ok(())
}
pub(crate) fn validate_branch_state(id: &str, state: &SessionBranchState) -> Result<()> {
    if state.provider.trim().is_empty() || state.model.trim().is_empty() {
        return Err(MimirError::Config(format!(
            "Branch state entry '{id}' has an empty provider or model"
        )));
    }
    if state
        .reasoning
        .as_ref()
        .is_some_and(|reasoning| reasoning.trim().is_empty())
    {
        return Err(MimirError::Config(format!(
            "Branch state entry '{id}' has empty reasoning"
        )));
    }
    Ok(())
}

pub(crate) fn validate_prompt_command(id: &str, command: &SessionPromptCommand) -> Result<()> {
    if command.command_id.trim().is_empty() {
        return Err(MimirError::Config(format!(
            "Prompt command entry '{id}' has an empty commandId"
        )));
    }
    let goal_continuation = command.prompt_intent == mimir_types::PromptIntent::Continue
        && matches!(&command.task_intent, mimir_types::TaskIntent::Goal { goal } if !goal.id.as_str().trim().is_empty());
    if command.text.trim().is_empty()
        && command.subagent_completions.is_empty()
        && command.plugin_notices.is_empty()
        && !goal_continuation
    {
        return Err(MimirError::Config(format!(
            "Prompt command entry '{id}' has empty text"
        )));
    }
    for reference in &command.references {
        if reference.visible_text.trim().is_empty() {
            return Err(MimirError::Config(format!(
                "Prompt command entry '{id}' has an empty reference visibleText"
            )));
        }
        if reference.path.as_os_str().is_empty() {
            return Err(MimirError::Config(format!(
                "Prompt command entry '{id}' has an empty reference path"
            )));
        }
        if let Some(range) = reference.line_range
            && (range.start == 0 || range.end < range.start)
        {
            return Err(MimirError::Config(format!(
                "Prompt command entry '{id}' has an invalid reference lineRange"
            )));
        }
    }
    for skill in &command.skills {
        if skill.visible_text.trim().is_empty() {
            return Err(MimirError::Config(format!(
                "Prompt command entry '{id}' has an empty skill visibleText"
            )));
        }
        if skill.name.trim().is_empty() {
            return Err(MimirError::Config(format!(
                "Prompt command entry '{id}' has an empty skill name"
            )));
        }
    }
    for completion in &command.subagent_completions {
        if completion.agent_id().trim().is_empty() {
            return Err(MimirError::Config(format!(
                "Prompt command entry '{id}' has a subagent completion with an empty agentId"
            )));
        }
        if completion.agent().trim().is_empty() {
            return Err(MimirError::Config(format!(
                "Prompt command entry '{id}' has a subagent completion with an empty agent"
            )));
        }
        if completion.description().trim().is_empty() {
            return Err(MimirError::Config(format!(
                "Prompt command entry '{id}' has a subagent completion with an empty description"
            )));
        }
        if completion
            .changed_files
            .iter()
            .any(|path| path.trim().is_empty())
        {
            return Err(MimirError::Config(format!(
                "Prompt command entry '{id}' has a subagent completion with an empty changed file"
            )));
        }
    }
    Ok(())
}

pub(crate) fn validate_run_lifecycle(id: &str, lifecycle: &SessionRunLifecycle) -> Result<()> {
    if lifecycle.run_id.trim().is_empty() {
        return Err(MimirError::Config(format!(
            "Run lifecycle entry '{id}' has an empty runId"
        )));
    }
    if lifecycle.prompt_command_id.trim().is_empty() {
        return Err(MimirError::Config(format!(
            "Run lifecycle entry '{id}' has an empty promptCommandId"
        )));
    }
    if lifecycle.started_at.trim().is_empty() {
        return Err(MimirError::Config(format!(
            "Run lifecycle entry '{id}' has an empty startedAt"
        )));
    }
    let bounded = lifecycle.budget_limit_ms.is_some();
    let source_bounded =
        lifecycle.budget_source != mimir_types::ExecutionBudgetSource::InteractiveUnbounded;
    if bounded != source_bounded || bounded != lifecycle.deadline_at.is_some() {
        return Err(MimirError::Config(format!(
            "Run lifecycle entry '{id}' has inconsistent budget fields"
        )));
    }
    if lifecycle.budget_limit_ms == Some(0) {
        return Err(MimirError::Config(format!(
            "Run lifecycle entry '{id}' has a zero budgetLimitMs"
        )));
    }
    let started = lifecycle.status == super::RunLifecycleStatus::Started;

    if started != lifecycle.terminal_cause.is_none() {
        return Err(MimirError::Config(format!(
            "Run lifecycle entry '{id}' has inconsistent terminal execution fields"
        )));
    }
    if started != lifecycle.finished_at.is_none() {
        return Err(MimirError::Config(format!(
            "Run lifecycle entry '{id}' has inconsistent terminal timestamps"
        )));
    }
    if started
        && (lifecycle.consumed_ms != 0 || lifecycle.model_calls != 0 || lifecycle.tool_calls != 0)
    {
        return Err(MimirError::Config(format!(
            "Run lifecycle entry '{id}' has counts on a started record"
        )));
    }

    let cause_matches_status = match lifecycle.status {
        super::RunLifecycleStatus::Started => lifecycle.terminal_cause.is_none(),
        super::RunLifecycleStatus::Interrupted => {
            lifecycle.terminal_cause == Some(mimir_types::ExecutionTerminalCause::ParentCancelled)
        }
        super::RunLifecycleStatus::Cancelled => {
            lifecycle.terminal_cause == Some(mimir_types::ExecutionTerminalCause::UserCancelled)
        }
        super::RunLifecycleStatus::Deadline => {
            lifecycle.terminal_cause == Some(mimir_types::ExecutionTerminalCause::Deadline)
        }
        super::RunLifecycleStatus::Completed => {
            lifecycle.terminal_cause == Some(mimir_types::ExecutionTerminalCause::Completed)
        }
        super::RunLifecycleStatus::Errored => matches!(
            lifecycle.terminal_cause,
            Some(
                mimir_types::ExecutionTerminalCause::ProviderFailure
                    | mimir_types::ExecutionTerminalCause::Error
            )
        ),
    };
    if !cause_matches_status {
        return Err(MimirError::Config(format!(
            "Run lifecycle entry '{id}' has a terminal cause inconsistent with its status"
        )));
    }
    if lifecycle.status == super::RunLifecycleStatus::Deadline && !bounded {
        return Err(MimirError::Config(format!(
            "Run lifecycle entry '{id}' records a deadline without a budget"
        )));
    }
    Ok(())
}

pub(crate) fn validate_plan_lifecycle(id: &str, lifecycle: &SessionPlanLifecycle) -> Result<()> {
    if lifecycle.artifact.plan_id.trim().is_empty() {
        return Err(MimirError::Config(format!(
            "Plan lifecycle entry '{id}' has an empty artifact planId"
        )));
    }
    let slug = lifecycle.artifact.slug.trim();
    if slug.is_empty() {
        return Err(MimirError::Config(format!(
            "Plan lifecycle entry '{id}' has an empty artifact slug"
        )));
    }
    if slug == "."
        || slug == ".."
        || slug.contains(['/', '\\'])
        || slug.chars().any(char::is_control)
    {
        return Err(MimirError::Config(format!(
            "Plan lifecycle entry '{id}' has an invalid artifact slug"
        )));
    }
    if lifecycle.artifact.display_name.trim().is_empty() {
        return Err(MimirError::Config(format!(
            "Plan lifecycle entry '{id}' has an empty artifact displayName"
        )));
    }
    Ok(())
}

fn validate_active_leaf(
    id: &str,
    target: &SessionLeafTarget,
    seen_branch_entries: &HashSet<String>,
) -> Result<()> {
    let SessionLeafTarget::Entry(target_leaf_id) = target else {
        return Ok(());
    };
    let target_leaf_id = target_leaf_id.trim();
    if target_leaf_id.is_empty() {
        return Err(MimirError::Config(format!(
            "Active leaf entry '{id}' has an empty targetLeafId"
        )));
    }
    if !seen_branch_entries.contains(target_leaf_id) {
        return Err(MimirError::Config(format!(
            "Active leaf entry '{id}' references unknown or later targetLeafId \
             '{target_leaf_id}'"
        )));
    }
    Ok(())
}

fn validate_compaction_path(
    id: &str,
    parent_id: Option<&str>,
    compaction: SessionCompactionRef<'_>,
    seen: &HashSet<String>,
    parent_by_id: &HashMap<String, Option<String>>,
) -> Result<()> {
    validate_compaction(id, compaction)?;
    if !seen.contains(compaction.source_boundary)
        || !is_ancestor(compaction.source_boundary, parent_id, parent_by_id)
    {
        return Err(MimirError::Config(format!(
            "Compaction entry '{id}' sourceBoundary '{}' is not on the compacted branch",
            compaction.source_boundary
        )));
    }
    Ok(())
}

pub(crate) fn validate_compaction(id: &str, compaction: SessionCompactionRef<'_>) -> Result<()> {
    if compaction.source_boundary.trim().is_empty() {
        return Err(MimirError::Config(format!(
            "Compaction entry '{id}' has an empty sourceBoundary"
        )));
    }
    if compaction.messages.is_empty()
        || compaction
            .messages
            .iter()
            .all(|message| message.display_text().trim().is_empty())
    {
        return Err(MimirError::Config(format!(
            "Compaction entry '{id}' has no model observations"
        )));
    }
    Ok(())
}

fn is_ancestor(
    ancestor_id: &str,
    parent_id: Option<&str>,
    parent_by_id: &HashMap<String, Option<String>>,
) -> bool {
    let mut current = parent_id;
    while let Some(id) = current {
        if id == ancestor_id {
            return true;
        }
        current = parent_by_id.get(id).and_then(Option::as_deref);
    }
    false
}
