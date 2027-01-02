// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_plugin_sdk::public_rows::prefix;
use mimir_plugin_sdk::raw::{presentation::SubagentRunStatus, session_control as api};
use serde_json::{Value, json};

const MAX_TEXT: usize = 512;

#[derive(Default)]
pub struct Watched {
    state: Option<api::ViewState>,
    children: Vec<api::ViewChild>,
}

fn handle(child: &api::ViewChild) -> &str {
    match child {
        api::ViewChild::Child(info) => &info.handle,
        api::ViewChild::Oversized(header) => &header.handle,
    }
}

impl Watched {
    pub fn apply(&mut self, item: &api::ViewItem) -> bool {
        match item {
            api::ViewItem::Start(start) | api::ViewItem::Reset(start) => {
                self.state = Some(start.state.clone());
                self.children.clone_from(&start.children);
            }
            api::ViewItem::State(state) => self.state = Some(state.clone()),
            api::ViewItem::Child(child) => {
                match self
                    .children
                    .iter_mut()
                    .find(|known| handle(known) == handle(child))
                {
                    Some(known) => known.clone_from(child),
                    None => self.children.push(child.clone()),
                }
            }
            _ => return false,
        }
        true
    }

    /// `None` until the first capture; `user_requests` must project pending requests exactly as views publish them.
    pub fn summary(
        &self,
        user_requests: impl FnOnce(&api::ViewState) -> Vec<Value>,
    ) -> Option<Value> {
        let state = self.state.as_ref()?;
        let text = |value: &str| prefix(value, MAX_TEXT).0.to_string();
        let todos = state.todos.as_ref().map(|list| {
            let completed = list
                .items
                .iter()
                .filter(|item| item.status == api::TodoStatus::Completed)
                .count();
            let in_progress = list
                .items
                .iter()
                .find(|item| item.status == api::TodoStatus::InProgress)
                .map(|item| text(&item.active_form));
            json!({"completed":completed,"total":list.items.len(),"in_progress":in_progress})
        });
        let children: Vec<_> = self
            .children
            .iter()
            .filter_map(|child| match child {
                api::ViewChild::Child(info) if active(info.status) => Some(json!({
                    "handle":info.handle,"attempt":info.attempt,"status":info.status,
                    "label":text(&info.description),"profile":text(&info.profile),
                    "activity":info.activity.as_deref().map(text),
                })),
                api::ViewChild::Oversized(header) if active(header.status) => Some(json!({
                    "handle":header.handle,"attempt":header.attempt,"status":header.status,
                    "label":null,"profile":null,"activity":null,
                })),
                _ => None,
            })
            .collect();
        Some(json!({
            "conversation_id":state.info.id,
            "cwd":state.info.cwd,
            "updated_at":state.info.updated_at,
            "running":state.active_request.is_some()
                || state.requests.iter().any(|request| request.status == api::RequestStatus::Queued),
            "waiting":waiting(state, user_requests(state)),
            "todos":todos,
            "goal_phase":state.goal.as_ref().map(|goal| goal.phase),
            "children":children,
        }))
    }
}

const fn active(status: SubagentRunStatus) -> bool {
    matches!(
        status,
        SubagentRunStatus::Queued | SubagentRunStatus::Running
    )
}

/// Questions and approvals come from the published `user_requests`, so summary and view never disagree.
fn waiting(state: &api::ViewState, user_requests: Vec<Value>) -> Vec<Value> {
    let main = json!({"kind":"main"});
    let mut reasons: Vec<_> = user_requests
        .into_iter()
        .map(|request| {
            let kind = if request.get("approval").is_some() {
                "approval"
            } else {
                "question"
            };
            json!({"kind":kind,"source":request["source"],"request_id":request["id"]})
        })
        .collect();
    if state
        .plan
        .as_ref()
        .is_some_and(|plan| plan.status == api::PlanStatus::ReviewPending)
    {
        reasons.push(json!({"kind":"plan_review","source":main}));
    }
    if let Some(goal) = &state.goal {
        let reason = goal
            .reason
            .as_deref()
            .map(|reason| prefix(reason, MAX_TEXT).0);
        match (goal.phase, goal.cause) {
            (api::GoalPhase::Blocked, _) => {
                reasons.push(json!({"kind":"goal_blocked","source":main,"reason":reason}));
            }
            // The person's own pause or cancel asks nothing of them.
            (api::GoalPhase::Paused, api::GoalCause::UserPaused | api::GoalCause::Manual) => {}
            (api::GoalPhase::Paused, cause) => reasons
                .push(json!({"kind":"goal_paused","source":main,"cause":cause,"reason":reason})),
            _ => {}
        }
    }
    reasons
}

#[cfg(test)]
mod tests;
