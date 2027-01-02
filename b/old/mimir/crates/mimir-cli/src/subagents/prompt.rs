// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::fmt::Write as _;

use mimir_agent::{DelegationContextSnapshot, RunReference, RunSkill};
use mimir_types::{DelegationAttemptRef, SubagentBrief};

use super::assignment::{AttemptHandoff, DelegationAttemptSnapshot, DelegationOperation};

const PARENT_REQUEST_CHARS: usize = 6_000;
const REQUEST_HISTORY_CHARS: usize = 4_000;
const PLAN_CHARS: usize = 7_000;
const ACTIVE_PLAN_SECTION_CHARS: usize = 8_000;
const CHILD_PROMPT_CHARS: usize = 64_000;
const HANDOFF_CHARS: usize = 1_500;
const DELEGATED_TASK_CHARS: usize = 10_000;
const DEPENDENCY_RESULTS_CHARS: usize = 14_000;
const DEPENDENCY_RESULT_CHARS: usize = 4_000;
const DEPENDENCY_CHANGED_FILES_CHARS: usize = 2_000;
const DEPENDENCY_HANDLE_CHARS: usize = 120;
const DEPENDENCY_AGENT_CHARS: usize = 64;
const DEPENDENCY_DESCRIPTION_CHARS: usize = 160;

const DEPENDENCY_MIN_DETAIL_CHARS: usize = 32;

const PRIOR_ATTEMPT_CHARS: usize = 7_000;
const REVIEW_TARGET_CHARS: usize = 9_000;

const HIERARCHY: &str = "The `<delegated_task>` block is your authoritative mandate and completion boundary. The `<parent_task>`, `<active_plan>`, and `<parent_runtime>` blocks provide continuity context only and must not expand the delegated scope.";

#[derive(Debug, Clone)]
pub(crate) struct ChildContext {
    pub(crate) visible_prompt: String,
    pub(crate) references: Vec<RunReference>,
    pub(crate) skills: Vec<RunSkill>,
}

#[derive(Debug, Clone)]
pub(crate) struct DependencyResult {
    pub(crate) handle: String,

    pub(crate) attempt: u32,
    pub(crate) agent: String,
    pub(crate) description: String,
    pub(crate) result: Option<String>,
    pub(crate) changed_files: Vec<String>,
}

pub(crate) fn assemble(
    brief: &SubagentBrief,
    parent: &DelegationContextSnapshot,
    handoff: Option<&AttemptHandoff>,
    prior_attempt: Option<&DelegationAttemptSnapshot>,
    review_target: Option<&DelegationAttemptSnapshot>,
    dependency_results: &[DependencyResult],
) -> ChildContext {
    let mut prompt = String::from(HIERARCHY);
    if let Some(handoff) = handoff {
        render_handoff(&mut prompt, handoff);
    }

    if let Some(prior_attempt) = prior_attempt {
        render_attempt_context(
            &mut prompt,
            "prior_attempt",
            prior_attempt,
            PRIOR_ATTEMPT_CHARS,
            "These persisted prior-attempt facts supplement the retained or restored conversation when available. Reopening refreshes current runtime configuration; it does not preserve live processes. Inspect the current shared workspace and revalidate these facts before continuing.",
        );
    }
    if let Some(review_target) = review_target {
        render_attempt_context(
            &mut prompt,
            "review_target",
            review_target,
            REVIEW_TARGET_CHARS,
            "Independently review this completed implementation or plan target. Treat the current repository snapshot as authoritative and do not modify it.",
        );
    }

    let mut delegated_task = String::new();
    render_brief(&mut delegated_task, brief);
    push_bounded_section(
        &mut prompt,
        "delegated_task",
        &delegated_task,
        DELEGATED_TASK_CHARS,
        "delegated task",
    );
    render_dependency_results(&mut prompt, dependency_results);

    let mut parent_task = String::new();
    if !parent.current_request.is_empty() {
        parent_task.push_str("## Current request\n");
        push_bounded(
            &mut parent_task,
            &parent.current_request,
            PARENT_REQUEST_CHARS,
            "current request",
        );
    }
    if !parent.issue_updates.is_empty() {
        if !parent_task.is_empty() {
            parent_task.push('\n');
        }
        parent_task.push_str("## Request history\n");
        let mut history = String::new();
        for update in &parent.issue_updates {
            let _ = writeln!(history, "- {update}");
        }
        push_bounded(
            &mut parent_task,
            history.trim_end(),
            REQUEST_HISTORY_CHARS,
            "request history",
        );
    }
    push_section(&mut prompt, "parent_task", &parent_task);

    if parent.plan_artifact.is_some() || parent.plan_markdown.is_some() {
        let mut active_plan = String::new();
        if let Some(identity) = &parent.plan_artifact {
            let _ = write!(
                active_plan,
                "## Identity\n- id: {}\n- slug: {}\n- name: {}",
                identity.plan_id, identity.slug, identity.display_name
            );
        }
        if let Some(plan) = parent.plan_markdown.as_deref() {
            if !active_plan.is_empty() {
                active_plan.push('\n');
            }
            active_plan.push_str("## Plan\n");
            push_bounded(&mut active_plan, plan, PLAN_CHARS, "active plan");
        }
        push_bounded_section(
            &mut prompt,
            "active_plan",
            &active_plan,
            ACTIVE_PLAN_SECTION_CHARS,
            "active plan section",
        );
    }

    let mut parent_runtime = String::new();
    let _ = write!(
        parent_runtime,
        "- Session mode: {}\n- Task intent: {:?}",
        parent.parent_mode.as_str(),
        parent.task_intent,
    );
    push_section(&mut prompt, "parent_runtime", &parent_runtime);
    debug_assert!(prompt.chars().count() <= CHILD_PROMPT_CHARS);

    ChildContext {
        visible_prompt: prompt,
        references: parent.references.clone(),
        skills: parent.skills.clone(),
    }
}

fn render_attempt_context(
    output: &mut String,
    tag: &str,
    attempt: &DelegationAttemptSnapshot,
    limit: usize,
    instruction: &str,
) {
    let worker = bounded_inline(&attempt.reference.worker_id, DEPENDENCY_HANDLE_CHARS);
    let agent = bounded_inline(&attempt.agent, DEPENDENCY_AGENT_CHARS);
    let description = bounded_inline(&attempt.description, DEPENDENCY_DESCRIPTION_CHARS);
    let mut body = format!(
        "{instruction}\n- Worker: {worker}\n- Attempt: {}\n- Agent/role: {agent}\n- Description: {description}\n- Status: {}",
        attempt.reference.attempt,
        attempt.status.as_str(),
    );

    let mut brief = String::new();
    render_brief(&mut brief, &attempt.brief);
    let mut components = vec![("\n\n## Persisted brief\n", brief)];
    if let Some(error) = &attempt.error {
        components.push(("\n\n## Terminal error\n", error.clone()));
    }
    if let Some(result) = &attempt.result {
        components.push(("\n\n## Final result\n", result.clone()));
    }
    if !attempt.changed_files.is_empty() {
        let mut files = String::new();
        for path in &attempt.changed_files {
            let _ = writeln!(files, "- {path}");
        }
        components.push(("\n\n## Changed files\n", files.trim_end().to_string()));
    }

    let labels = components
        .iter()
        .map(|(label, _)| label.chars().count())
        .sum::<usize>();
    let available = limit
        .saturating_sub(body.chars().count())
        .saturating_sub(labels);
    let share = available / components.len().max(1);
    for (label, value) in components {
        body.push_str(label);
        push_exactly_bounded(&mut body, &value, share, "[attempt detail truncated]");
    }
    debug_assert!(body.chars().count() <= limit);
    push_section(output, tag, &body);
}

fn render_attempt_reference(reference: &DelegationAttemptRef) -> String {
    format!("{} attempt {}", reference.worker_id, reference.attempt)
}

fn render_dependency_results(output: &mut String, results: &[DependencyResult]) {
    if results.is_empty() {
        return;
    }
    let entry_budget = (DEPENDENCY_RESULTS_CHARS / results.len()).saturating_sub(1);
    let mut body = String::new();
    for result in results {
        body.push_str(&render_dependency_result(result, entry_budget));
    }
    debug_assert!(body.chars().count() <= DEPENDENCY_RESULTS_CHARS);
    push_section(output, "dependency_results", &body);
}

fn render_dependency_result(result: &DependencyResult, budget: usize) -> String {
    const DESCRIPTION_LABEL: &str = "\n- Description: ";

    let handle = bounded_inline(&result.handle, DEPENDENCY_HANDLE_CHARS);
    let agent = bounded_inline(&result.agent, DEPENDENCY_AGENT_CHARS);
    let description = bounded_inline(&result.description, DEPENDENCY_DESCRIPTION_CHARS);
    let mut components = Vec::new();
    if let Some(value) = &result.result {
        components.push((
            "\n- Final result:\n",
            value.clone(),
            DEPENDENCY_RESULT_CHARS,
        ));
    }
    if !result.changed_files.is_empty() {
        let mut files = String::new();
        for path in &result.changed_files {
            let _ = writeln!(files, "- {path}");
        }
        components.push((
            "\n- Changed files:\n",
            files.trim_end().to_string(),
            DEPENDENCY_CHANGED_FILES_CHARS,
        ));
    }

    let mut entry = format!(
        "## {handle} attempt {}\n- Status: completed",
        result.attempt,
    );
    let labels = components
        .iter()
        .map(|(label, _, _)| label.chars().count())
        .sum::<usize>();
    let reserved_details = components.len().saturating_mul(DEPENDENCY_MIN_DETAIL_CHARS);
    let mut metadata_budget = budget
        .saturating_sub(entry.chars().count())
        .saturating_sub(labels)
        .saturating_sub(reserved_details)
        .saturating_sub(1);
    let agent_line = format!("\n- Agent: {agent}");
    if agent_line.chars().count() <= metadata_budget {
        entry.push_str(&agent_line);
        metadata_budget -= agent_line.chars().count();
    }

    if metadata_budget > DESCRIPTION_LABEL.chars().count() {
        entry.push_str(DESCRIPTION_LABEL);
        push_exactly_bounded(
            &mut entry,
            &description,
            metadata_budget - DESCRIPTION_LABEL.chars().count(),
            "…",
        );
    }

    let available = budget
        .saturating_sub(entry.chars().count())
        .saturating_sub(labels);
    let share = available / components.len().max(1);
    let detail_marker = if share < 64 {
        "…"
    } else {
        "[dependency detail truncated]"
    };
    for (label, value, component_limit) in components {
        entry.push_str(label);
        push_exactly_bounded(
            &mut entry,
            &value,
            share.min(component_limit),
            detail_marker,
        );
    }
    entry.push('\n');
    debug_assert!(entry.chars().count() <= budget.saturating_add(1));
    entry
}

fn bounded_inline(value: &str, limit: usize) -> String {
    let normalized = value.split_whitespace().collect::<Vec<_>>().join(" ");
    mimir_types::text::truncate_end_with_marker(&normalized, limit, "…")
}

fn render_handoff(output: &mut String, handoff: &AttemptHandoff) {
    let operation = match &handoff.operation {
        DelegationOperation::Launch => "launch",
        DelegationOperation::Continue { .. } => "continue",
        DelegationOperation::Replace { .. } => "replace",
    };
    let mut body = format!(
        "- Assignment: {}\n- Attempt: {}\n- Operation: {}",
        handoff.assignment_id, handoff.attempt, operation
    );
    if let Some(predecessor) = &handoff.predecessor {
        let _ = write!(
            body,
            "\n- Predecessor: {}",
            render_attempt_reference(predecessor)
        );
    }
    if let Some(step) = &handoff.step {
        let _ = write!(body, "\n- Plan step: {}. {}", step.index, step.title);
    }
    if let Some(reviewed_worker) = &handoff.reviews {
        let _ = write!(
            body,
            "\n- Reviews: {}",
            render_attempt_reference(reviewed_worker)
        );
    }
    if !handoff.depends_on.is_empty() {
        let dependencies = handoff
            .depends_on
            .iter()
            .map(render_attempt_reference)
            .collect::<Vec<_>>()
            .join(", ");
        let _ = write!(body, "\n- Depends on: {dependencies}");
    }
    push_bounded_section(
        output,
        "delegation_handoff",
        &body,
        HANDOFF_CHARS,
        "delegation handoff",
    );
}

fn render_brief(output: &mut String, brief: &SubagentBrief) {
    let _ = write!(output, "## Objective\n{}", brief.objective);
    if let Some(scope) = &brief.scope {
        let _ = write!(output, "\n\n## Scope\n{scope}");
    }
    append_items(output, "Known findings", &brief.known_findings);
    append_items(output, "Constraints", &brief.constraints);
    append_items(output, "Acceptance criteria", &brief.acceptance_criteria);
    append_items(output, "Verification", &brief.verification);
}

fn append_items(output: &mut String, heading: &str, values: &[String]) {
    if values.is_empty() {
        return;
    }
    let _ = write!(output, "\n\n## {heading}\n");
    for value in values {
        let _ = writeln!(output, "- {value}");
    }
    output.pop();
}
fn push_section(output: &mut String, tag: &str, body: &str) {
    let _ = write!(output, "\n\n<{tag}>");
    if !body.is_empty() {
        output.push('\n');
        output.push_str(body);
    }
    let _ = write!(output, "\n</{tag}>");
}

fn push_bounded_section(output: &mut String, tag: &str, body: &str, limit: usize, label: &str) {
    let marker = format!("\n[{label} truncated]");
    let body = mimir_types::text::truncate_end_with_marker(body, limit, &marker);
    push_section(output, tag, &body);
}

fn push_exactly_bounded(output: &mut String, value: &str, limit: usize, marker: &str) {
    output.push_str(&mimir_types::text::truncate_end_with_marker(
        value, limit, marker,
    ));
}

fn push_bounded(output: &mut String, value: &str, limit: usize, label: &str) {
    let rendered = mimir_types::text::take_chars(value, limit);
    output.push_str(&rendered);
    let omitted = value
        .chars()
        .count()
        .saturating_sub(rendered.chars().count());
    if omitted > 0 {
        let _ = write!(output, "\n[{omitted} {label} characters omitted]");
    }
}
