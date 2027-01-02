// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.
// Mimir adapted part of the plan handoff text under Apache-2.0. See crates/mimir-cli/NOTICE.

use std::fmt::Write as _;

use mimir_tools::status_update::{StatusItem, StatusItemStatus, StatusSnapshot};
use mimir_types::{AcceptedPlanContext, TaskIntent};

const CURRENT_SESSION_ACCEPTED_PLAN_PREFIX: &str = "The user accepted the plan you proposed. Implement it now. The plan file holds the approved version: read it first if the proposal is no longer visible above or plan_lifecycle says the user edited it.";
const FRESH_SESSION_ACCEPTED_PLAN_PREFIX: &str = concat!(
    "The user accepted the plan above and cleared the earlier conversation so ",
    "it can be implemented in this fresh context. Treat the plan as the source ",
    "of user intent, re-read files as needed, and carry the work through ",
    "implementation and verification."
);
const CONTINUING_PLAN_PREFIX: &str =
    "You are implementing the accepted plan. Apply this update to that work.";
const ACCEPTED_PLAN_EXECUTION_RULES: &str = "How to carry out the plan:
- Treat the accepted plan as the primary execution guide and reviewed design.
- Execute the Delivery Plan stages in order; do not skip or reorder dependent stages. Run independent stages together only when the plan or the user authorizes it and their ownership is isolated.
- The stages are loaded into the update_status task list under the titles below; keep those titles. Mark a stage in_progress when you start it and completed once its verification passes; mark it failed or cancelled with a reason when it cannot finish. Avoid bookkeeping-only rounds.
- Do not edit the plan file to track progress. Edit it only when the user explicitly asks to revise the plan.";

pub(crate) fn stage_status(
    intent: &TaskIntent,
    plan_markdown: Option<&str>,
) -> Option<StatusSnapshot> {
    let TaskIntent::PlanImplement { .. } = intent else {
        return None;
    };
    let plan = mimir_types::PlanProposal::from_markdown(plan_markdown?)?;
    let items = plan
        .delivery_steps
        .into_iter()
        .map(|stage| StatusItem {
            active_form: stage.title.clone(),
            step: stage.title,
            status: StatusItemStatus::Pending,
            blocked_by: Vec::new(),
        })
        .collect::<Vec<_>>();
    (!items.is_empty()).then_some(StatusSnapshot {
        analysis: None,
        items,
        next_step: None,
    })
}

pub(crate) fn render(
    intent: &TaskIntent,
    plan_markdown: Option<&str>,
    cwd: &std::path::Path,
) -> Option<String> {
    let TaskIntent::PlanImplement { artifact, context } = intent else {
        return None;
    };
    // The plan itself is already in the conversation or in the fresh context's checkpoint.
    let mut guidance = match (plan_markdown, context) {
        (Some(_), AcceptedPlanContext::CurrentSession) => {
            CURRENT_SESSION_ACCEPTED_PLAN_PREFIX.to_string()
        }
        (Some(_), AcceptedPlanContext::FreshSession) => {
            FRESH_SESSION_ACCEPTED_PLAN_PREFIX.to_string()
        }
        (None, _) => CONTINUING_PLAN_PREFIX.to_string(),
    };
    let _ = write!(
        guidance,
        "\n\nPlan file: {}\n\n{ACCEPTED_PLAN_EXECUTION_RULES}",
        artifact.path_in(cwd).display()
    );
    if let Some(stages) = stage_status(intent, plan_markdown) {
        guidance.push_str("\n\nStages:");
        for (index, item) in stages.items.iter().enumerate() {
            let _ = write!(guidance, "\n{}. {}", index + 1, item.step);
        }
    }
    Some(guidance)
}
