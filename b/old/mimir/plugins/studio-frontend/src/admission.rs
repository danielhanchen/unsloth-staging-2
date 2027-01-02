// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Studio admission checks. Only the native controller selects or runs a model.
use crate::protocol::{Command, ConfigurationChange, Error, ExpectedRoute, PromptDelivery};
use mimir_plugin_sdk::raw::session_control as api;
use serde::Serialize;

/// Configuration is mutable until native start. Once pinned, the running
/// request is independent of the picker, but a queued successor is not.
pub fn check_change(state: &api::ViewState, change: &ConfigurationChange) -> Result<(), Error> {
    let current = &state.configuration;
    // Provider-only changes can select that provider's default model.
    let changes_route = change.provider.as_ref().is_some_and(|provider| {
        Some(provider) != current.provider.as_ref() || change.model.is_none()
    }) || change
        .model
        .as_ref()
        .is_some_and(|model| Some(model) != current.model.as_ref());
    if changes_route
        && ((state.active_request.is_some() && state.running_configuration.is_none())
            || state
                .requests
                .iter()
                .any(|request| request.status == api::RequestStatus::Queued))
    {
        return Err(Error::new(
            "busy",
            "Wait for the queued message to start or withdraw it before changing models.",
        ));
    }
    Ok(())
}

// Only decisions that launch work need model admission. Saving or stopping
// must remain possible when a provider disappears.
pub fn launch_route(command: &Command) -> Option<&ExpectedRoute> {
    match command {
        Command::DecidePlan {
            decision: api::PlanDecision::Implement | api::PlanDecision::ImplementFresh,
            expected_route,
            ..
        }
        | Command::ChangeGoal {
            change: api::GoalChange::Start(_) | api::GoalChange::Resume(_),
            expected_route,
            ..
        } => expected_route.as_ref(),
        _ => None,
    }
}

pub fn check_route(state: &api::ViewState, expected: Option<&ExpectedRoute>) -> Result<(), Error> {
    let current = &state.configuration;
    if state.selection_unavailable.is_some()
        || expected.is_some_and(|route| {
            current.provider.as_ref() != Some(&route.provider)
                || current.model.as_ref() != Some(&route.model)
        })
    {
        return Err(Error::new(
            "invalid",
            "The selected model changed or is unavailable. Check the model before sending again.",
        ));
    }
    Ok(())
}

pub fn check_prompt(
    state: &api::ViewState,
    expected: Option<&ExpectedRoute>,
    delivery: PromptDelivery,
) -> Result<(), Error> {
    check_route(state, expected)?;
    let current = &state.configuration;
    // A steer can be taken by the running turn or become the next request.
    if delivery == PromptDelivery::Steer
        && state.running_configuration.as_ref().is_some_and(|running| {
            running.provider != current.provider || running.model != current.model
        })
    {
        return Err(Error::new(
            "busy",
            "The running model differs from the selected model. Queue this message instead.",
        ));
    }
    Ok(())
}

#[derive(Clone, Debug, Serialize)]
pub struct Overlap {
    pub cwd: String,
    pub conversations: Vec<Conversation>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Conversation {
    pub id: String,
}

impl Overlap {
    pub fn new(target: &api::ViewState) -> Self {
        Self {
            cwd: target.info.cwd.clone(),
            conversations: Vec::new(),
        }
    }

    pub fn include(&mut self, target_id: &str, other: &api::ViewState) {
        if other.info.id != target_id
            && other.info.cwd == self.cwd
            && (other.active_request.is_some()
                || !other.user_requests.is_empty()
                || other.requests.iter().any(|request| {
                    matches!(
                        request.status,
                        api::RequestStatus::Queued | api::RequestStatus::Running
                    )
                }))
        {
            self.conversations.push(Conversation {
                id: other.info.id.clone(),
            });
        }
    }

    pub fn check(self) -> Result<(), Error> {
        if self.conversations.is_empty() {
            Ok(())
        } else {
            Err(Error {
                code: "overlap_required",
                message: "Another conversation is working in this project folder. Confirm overlap before starting.".into(),
                overlap: Some(self),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn state(id: &str, cwd: &str) -> api::ViewState {
        serde_json::from_value(json!({
            "info":{"id":id,"cwd":cwd,"title":null,"live":true},
            "configuration":{"provider":null,"model":null,"reasoning":null,"mode":"build"},
            "active_request":null,"requests":[],"plan":null,"goal":null,"user_requests":[],
            "goal_controls":{"revision":"fixture-revision","actions":[]}
        }))
        .unwrap()
    }

    #[test]
    fn only_launching_controls_require_the_reviewed_route() {
        let mut view = state("c", "/project");
        view.configuration.model = Some("Q4".into());
        for (method, mut params, launches) in [
            ("decide_plan", json!({"decision":"implement"}), true),
            ("decide_plan", json!({"decision":"implement_fresh"}), true),
            ("decide_plan", json!({"decision":"save_and_stop"}), false),
            (
                "change_goal",
                json!({"action":"start","objective":"work"}),
                true,
            ),
            ("change_goal", json!({"action":"resume"}), true),
            (
                "change_goal",
                json!({"action":"edit","objective":"work"}),
                false,
            ),
            ("change_goal", json!({"action":"pause"}), false),
            ("change_goal", json!({"action":"clear"}), false),
        ] {
            params["conversation_id"] = json!("c");
            params["revision"] = json!(format!("review_pending:{}", "a".repeat(64)));
            if method == "decide_plan" {
                params["plan_id"] = json!("plan");
            }
            params["expected_route"] = json!({"provider":"studio-local","model":"Q4"});
            let decode = |params| {
                crate::protocol::Request {
                    id: 1,
                    method: method.into(),
                    params,
                }
                .command()
            };
            let command = decode(params.clone()).unwrap().1;
            let expected = launch_route(&command);
            assert_eq!(expected.is_some(), launches);
            view.configuration.provider = Some("studio-local".into());
            check_route(&view, expected).unwrap();
            view.configuration.provider = Some("cloud".into());
            assert_eq!(check_route(&view, expected).is_err(), launches);
            params["expected_route"]["model"] = json!("");
            assert!(decode(params).is_err());
        }
    }

    #[test]
    fn only_a_pinned_turn_without_queued_work_allows_switching() {
        let mut view = state("c", "/project");
        view.configuration.provider = Some("studio-local".into());
        view.configuration.model = Some("Q4".into());
        let change = ConfigurationChange {
            provider: Some("connected".into()),
            model: Some("Q4".into()),
            ..Default::default()
        };
        assert!(check_change(&view, &change).is_ok());
        view.active_request = Some("running".into());
        assert_eq!(check_change(&view, &change).unwrap_err().code, "busy");
        view.running_configuration = Some(view.configuration.clone());
        assert!(check_change(&view, &change).is_ok());
        view.requests.push(api::RequestInfo {
            id: "next".into(),
            status: api::RequestStatus::Queued,
            submission_key: Some("k".into()),
        });
        assert_eq!(check_change(&view, &change).unwrap_err().code, "busy");
        assert!(
            check_change(
                &view,
                &ConfigurationChange {
                    model: Some("Q8".into()),
                    ..Default::default()
                }
            )
            .is_err()
        );
        assert!(
            check_change(
                &view,
                &ConfigurationChange {
                    provider: Some("studio-local".into()),
                    ..Default::default()
                }
            )
            .is_err()
        );
        assert!(
            check_change(
                &view,
                &ConfigurationChange {
                    reasoning: Some("high".into()),
                    ..Default::default()
                }
            )
            .is_ok()
        );
        view.requests[0].status = api::RequestStatus::Cancelled;
        assert!(check_change(&view, &change).is_ok());
    }

    #[test]
    fn stale_route_or_misdirected_steer_is_refused() {
        let mut view = state("c", "/project");
        let expected = ExpectedRoute {
            provider: "studio-local".into(),
            model: "Q4".into(),
        };
        view.configuration.provider = Some("connected".into());
        view.configuration.model = Some("Q4".into());
        for delivery in [
            PromptDelivery::Start,
            PromptDelivery::Queue,
            PromptDelivery::Steer,
        ] {
            assert!(check_prompt(&view, Some(&expected), delivery).is_err());
        }
        view.running_configuration = Some(view.configuration.clone());
        view.configuration.provider = Some("studio-local".into());
        assert!(check_prompt(&view, Some(&expected), PromptDelivery::Queue).is_ok());
        assert!(check_prompt(&view, Some(&expected), PromptDelivery::Steer).is_err());
        view.running_configuration = Some(view.configuration.clone());
        assert!(check_prompt(&view, Some(&expected), PromptDelivery::Steer).is_ok());
        view.selection_unavailable = Some("Model unavailable".into());
        assert!(check_prompt(&view, Some(&expected), PromptDelivery::Queue).is_err());
    }

    #[test]
    fn queued_running_and_pending_questions_warn_but_terminal_requests_do_not() {
        let target = state("target", "/project");
        for status in [
            api::RequestStatus::Queued,
            api::RequestStatus::Running,
            api::RequestStatus::Completed,
            api::RequestStatus::Cancelled,
            api::RequestStatus::Failed,
            api::RequestStatus::Interrupted,
        ] {
            let busy = matches!(
                status,
                api::RequestStatus::Queued | api::RequestStatus::Running
            );
            let mut other = state("other", "/project");
            other.requests.push(api::RequestInfo {
                id: "request".into(),
                status,
                submission_key: None,
            });
            let mut overlap = Overlap::new(&target);
            overlap.include("target", &other);
            assert_eq!(overlap.check().is_err(), busy);
        }
        let mut value = serde_json::to_value(state("other", "/project")).unwrap();
        value["user_requests"] = json!([{"request":{"id":"question","questions":[]},"source":{"child":{"handle":"child","attempt":1}}}]);
        let other = serde_json::from_value(value).unwrap();
        let mut overlap = Overlap::new(&target);
        overlap.include("target", &other);
        assert!(overlap.check().is_err());
    }
}
