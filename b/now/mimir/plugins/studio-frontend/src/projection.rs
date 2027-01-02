// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_plugin_sdk::raw::{
    agent_types as agent, presentation, session_control as api, session_observation as observed,
};
use serde_json::{Value, json};
use std::collections::HashMap;

pub const MAX_TEXT: usize = 16 * 1024;
pub const IMAGE_UNSUPPORTED: &str = "The selected model does not accept image input. Choose a vision-capable model or remove the attachments.";
pub use mimir_plugin_sdk::public_rows::entry;
use mimir_plugin_sdk::public_rows::{
    ToolIdentity, answer_row, argument, outcome, output, output_profile, prefix, revision, row,
    run, tool_row,
};
mod page;
#[cfg(target_os = "wasi")]
pub use page::EntryPage;

fn live_argument(input: &str) -> Option<String> {
    argument(&serde_json::from_str(input).ok()?)
}

const MAX_PLAN_TEXT: usize = 64 * 1024;
fn plan(value: &api::PlanArtifact) -> Value {
    let (markdown, clipped) = prefix(&value.markdown, MAX_PLAN_TEXT);
    json!({"id":value.id,"name":value.name,"path":value.path,"markdown":markdown,
        "status":value.status,"revision":revision(value.status,&value.fingerprint),
        "version":value.version,
        "sections":if clipped {Vec::new()} else {value.sections.clone()},
        "stages":if clipped {Vec::new()} else {value.stages.clone()}, "clipped":clipped,
        "action_disabled_reason":if clipped {Some("plan_content_clipped")} else {value.action_disabled_reason.as_deref()}})
}
// JSON escaping can expand each byte sixfold, so this budget leaves room for the envelopes.
const MAX_GOAL_TEXT: usize = 64 * 1024;
const MAX_GOAL_REQUIREMENTS: usize = 128;

fn goal_text(value: &mut Value, remaining: &mut usize, clipped: &mut bool) {
    if let Some(text) = value.as_str() {
        let (shown, omitted) = prefix(text, MAX_TEXT.min(*remaining));
        *remaining -= shown.len();
        *clipped |= omitted;
        if omitted {
            *value = Value::String(shown.to_string());
        }
    }
}

fn goal(goal: &api::GoalInfo) -> Value {
    let mut value = serde_json::to_value(goal).expect("native goal serializes");
    if matches!(goal.cause, api::GoalCause::RuntimeFailure) {
        value["reason"] = Value::Null;
    }
    let mut remaining = MAX_GOAL_TEXT;
    let mut clipped = false;
    for field in ["objective", "reason", "review_gap", "alternative"] {
        goal_text(&mut value[field], &mut remaining, &mut clipped);
    }
    for alternative in value["accepted_alternatives"]
        .as_array_mut()
        .expect("native accepted alternatives")
    {
        goal_text(alternative, &mut remaining, &mut clipped);
    }
    for criterion in value["done_when"].as_array_mut().expect("native criteria") {
        for field in ["text", "evidence"] {
            goal_text(&mut criterion[field], &mut remaining, &mut clipped);
        }
    }
    if let Some(completion) = value["completion"].as_object_mut() {
        let checklist = completion["checklist"]
            .as_array_mut()
            .expect("native checklist");
        let omitted = checklist.len().saturating_sub(MAX_GOAL_REQUIREMENTS);
        checklist.truncate(MAX_GOAL_REQUIREMENTS);
        clipped |= omitted > 0;
        for entry in checklist {
            for field in ["requirement", "evidence"] {
                goal_text(&mut entry[field], &mut remaining, &mut clipped);
            }
        }
        goal_text(&mut completion["limitations"], &mut remaining, &mut clipped);
        if omitted > 0 {
            completion.insert("omitted_checklist_entries".into(), json!(omitted));
        }
    }
    if clipped {
        value["display_clipped"] = json!(true);
    }
    value
}

const MAX_TODOS: usize = 128;
const MAX_TODO_TEXT: usize = 1024;
fn todos(list: &api::TodoList) -> Value {
    let mut clipped = list.items.len() > MAX_TODOS;
    let mut text = |value: &str| {
        let (shown, omitted) = prefix(value, MAX_TODO_TEXT);
        clipped |= omitted;
        shown.to_string()
    };
    let items: Vec<_> = list
        .items
        .iter()
        .take(MAX_TODOS)
        .map(|item| {
            json!({"step":text(&item.step),"active_form":text(&item.active_form),
                "status":item.status,"blocked_by":item.blocked_by})
        })
        .collect();
    let next_step = list.next_step.as_deref().map(&mut text);
    json!({"items":items,"next_step":next_step,"clipped":clipped})
}

pub fn state(state: &api::ViewState) -> Value {
    json!({
        "info": state.info,
        "configuration": state.configuration,
        "selection_unavailable": state.selection_unavailable,
        "running_configuration": state.running_configuration,
        "execution_preparation": state.execution_preparation.as_ref().map(|preparation| json!({
            "request_id": preparation.request_id,
            "configuration": preparation.configuration,
            "phase": match preparation.phase {
                api::ExecutionPreparationPhase::Loading => "loading",
                api::ExecutionPreparationPhase::Busy => "busy",
                api::ExecutionPreparationPhase::Failed => "failed",
                api::ExecutionPreparationPhase::CleanupPending => "cleanup_pending",
            },
            "error_code": preparation.error_code,
            "message": preparation.message,
            "retryable": preparation.retryable,
        })),
        "active_request": state.active_request,
        "requests": state.requests.iter().map(|request| json!({
            "id": request.id, "status": request.status, "submission_key":request.submission_key
        })).collect::<Vec<_>>(),
        "todos": state.todos.as_ref().map(todos),
        "plan": state.plan.as_ref().map(plan),
        "action_disabled_reason": if state.active_request.is_some() || state.requests.iter().any(|request| matches!(request.status,api::RequestStatus::Queued)) {Some("busy")} else {None},

        "goal": state.goal.as_ref().map(goal),
        "goal_controls": state.goal_controls,
        "user_requests": user_requests(state),
    })
}

pub fn user_requests(state: &api::ViewState) -> Vec<Value> {
    state
        .user_requests
        .iter()
        .map(|pending| {
            json!({
                "id": pending.request.id,
                "questions": pending.request.questions,
                "source": agent(&pending.source),
            })
        })
        .collect()
}

fn agent(agent: &api::SessionAgent) -> Value {
    match agent {
        api::SessionAgent::Main => json!({"kind":"main"}),
        api::SessionAgent::Child(child) => {
            json!({"kind":"child","handle":child.handle,"attempt":child.attempt})
        }
    }
}

pub fn child(value: &api::ViewChild) -> Value {
    match value {
        api::ViewChild::Child(info) => {
            let presentation = run(&info.presentation, false);
            let (profile, pc) = prefix(&info.profile, 512);
            let (description, dc) = prefix(&info.description, 512);
            let model = info.model.as_deref().map(|model| prefix(model, 512));
            // On failure the runtime copies a truncated diagnostic into activity.
            let activity = match info.status {
                presentation::SubagentRunStatus::Failed => None,
                _ => info.activity.as_deref().map(|text| prefix(text, 512)),
            };
            let ended_by = info.ended_by.as_ref().map(|end| {
                let kind = match end {
                    api::ChildEnd::User => "user",
                    api::ChildEnd::Parent => "parent",
                    api::ChildEnd::Conversation => "conversation",
                    api::ChildEnd::Goal => "goal",
                    api::ChildEnd::Failure(_) => "failure",
                    api::ChildEnd::Deadline => "deadline",
                    api::ChildEnd::Restart => "restart",
                };
                json!({"kind":kind,"message":null})
            });
            json!({"handle":info.handle,"attempt":info.attempt,"status":info.status,
                "completion_pending":info.completion_pending,"cut":info.cut,
                "profile":profile,"description":description,"model":model.map(|m|m.0),
                "activity":activity.map(|a|a.0),"background":info.background,
                "can_modify_workspace":info.can_modify_workspace,"ended_by":ended_by,
                "clipped":pc || dc || model.is_some_and(|m|m.1) || activity.is_some_and(|a|a.1) || presentation["clipped"] == true,
                "presentation":presentation})
        }
        api::ViewChild::Oversized(header) => json!({
            "handle":header.handle,"attempt":header.attempt,"status":header.status,
            "completion_pending":header.completion_pending,"cut":header.cut,"oversized":true
        }),
    }
}

pub fn terminal(terminal: &api::TerminalInfo) -> Value {
    let (command, clipped) = prefix(&terminal.command, 4096);
    json!({"launch_id":terminal.launch_id,"agent":agent(&terminal.agent),"session_id":terminal.session_id,
        "command":command,"cwd":terminal.cwd,"status":terminal.status,
        "exit_code":terminal.exit_code,"duration_ms":terminal.duration_ms,
        "termination_reason":terminal.termination_reason,
        "unread_output":terminal.unread_output,"clipped":clipped})
}

pub fn child_detail(
    children: &[api::ChildInfo],
    outcome: Option<&api::ChildOutcome>,
    handle: &str,
    attempt: u32,
) -> Value {
    let info = children
        .iter()
        .find(|info| info.handle == handle && info.attempt == attempt)
        .map(|info| child(&api::ViewChild::Child(info.clone())));
    let outcome = outcome
        .filter(|o| o.handle == handle && o.attempt == attempt)
        .map(|o| {
            let result = o.result.as_deref().map(|text| prefix(text, MAX_TEXT));
            let error = o
                .error
                .as_ref()
                .map(|_| "The subagent failed. Studio’s runtime diagnostics have the details.");
            json!({"handle":o.handle,"attempt":o.attempt,"status":o.status,
            "result":result.map(|p|p.0),"error":error,
            "result_clipped":result.is_some_and(|p|p.1),"error_clipped":false})
        });
    json!({"child":info,"outcome":outcome})
}

#[derive(Default)]
pub struct Projection {
    answerable: (String, Vec<String>),
    blocks: HashMap<String, u64>,
    tools: HashMap<String, (Value, String, String)>,
    // Native checkpoints name the child journal; ordered child items supply its exact attempt.
    children: HashMap<String, u32>,
}
impl Projection {
    pub fn matches_answer(&self, conversation: &str, user_request: &str) -> bool {
        let (captured, pending) = &self.answerable;
        captured == conversation && pending.iter().any(|id| id == user_request)
    }
    fn capture_answer(&mut self, state: &api::ViewState) {
        self.answerable = (
            state.info.id.clone(),
            state
                .user_requests
                .iter()
                .map(|pending| pending.request.id.clone())
                .collect(),
        );
    }
    pub fn event(&mut self, event: &api::ViewEvent) -> Option<Value> {
        match &event.item {
            api::ViewItem::Start(start) | api::ViewItem::Reset(start) => {
                self.blocks.clear();
                self.tools.clear();
                self.children.clear();
                let children = start
                    .children
                    .iter()
                    .map(|value| self.capture_child(value))
                    .collect::<Vec<_>>();
                let activity = start
                    .activity
                    .iter()
                    .filter_map(|activity| match &activity.item {
                        api::ViewActivityItem::Observation(value) => {
                            self.observation(activity.position, value)
                        }
                        api::ViewActivityItem::Display(value) => {
                            Some(Self::display(activity.position, value))
                        }
                        api::ViewActivityItem::Completed(value) => Some(self.completed(value)),
                    })
                    .collect::<Vec<_>>();
                self.capture_answer(&start.state);
                let mut captured = json!({"type":if matches!(event.item,api::ViewItem::Start(_)) {"start"} else {"reset"},"state":state(&start.state),"root":start.root,"children":children});
                captured["activity"] = Value::Array(activity);
                Some(captured)
            }
            api::ViewItem::Checkpoint(checkpoint) => {
                let (scope, identity) = match &checkpoint.cut.journal {
                    api::JournalRef::Root => ("root".to_owned(), None),
                    api::JournalRef::Child(handle) => {
                        let attempt = *self.children.get(handle)?;
                        (
                            format!("child:{handle}:{attempt}"),
                            Some(json!({"handle":handle,"attempt":attempt})),
                        )
                    }
                };
                self.blocks
                    .retain(|id, _| !id.starts_with(&format!("{scope}:")));
                self.tools.retain(|_, (row, _, journal)| {
                    journal != &scope
                        || row["tool"]["invocation_id"].as_str().is_some_and(|id| {
                            checkpoint.live_invocations.iter().any(|live| live == id)
                        })
                });
                let mut event = json!({"type":"checkpoint","cut":checkpoint.cut,"live_invocations":checkpoint.live_invocations});
                if let Some(identity) = identity {
                    event["child"] = identity;
                }
                Some(event)
            }
            api::ViewItem::State(value) => {
                self.capture_answer(value);
                Some(json!({"type":"state","state":state(value)}))
            }
            api::ViewItem::Completed(value) => Some(self.completed(value)),
            api::ViewItem::Observation(value) => self.observation(event.position, value),
            api::ViewItem::Child(value) => {
                Some(json!({"type":"child","child":self.capture_child(value)}))
            }
            api::ViewItem::Display(text) => Some(Self::display(event.position, text)),
        }
    }
    fn completed(&mut self, value: &api::Completion) -> Value {
        let failed = value.error.is_some()
            || matches!(
                value.stop_reason.as_str(),
                "error" | "deadline" | "content_filter" | "context_overflow" | "quota_exceeded"
            );
        // Static text only: native error strings can carry private cleanup detail.
        let error = failed.then_some(match value.stop_reason.as_str() {
            "cancelled" => "Stopping didn't finish cleanly. Check that no work is still running.",
            "deadline" => "The request ran out of time.",
            "content_filter" => "The model provider blocked the reply.",
            "quota_exceeded" => "Your usage limit has been reached. Try again after it resets.",
            "image_unsupported" => IMAGE_UNSUPPORTED,
            "context_overflow" => "This request exceeds the model’s context window. Shorten your message or choose a model with a larger window.",
            _ => "The request failed. Studio's runtime diagnostics have the details.",
        });
        json!({"type":"completed","request_id":value.request_id,"stop_reason":value.stop_reason,"failed":failed,"error":error})
    }
    fn display(position: u64, text: &str) -> Value {
        let mut event = json!({"type":"activity"});
        event["rows"] = Value::Array(vec![row(
            &format!("display:{position}"),
            "notice",
            text,
            None,
            None,
        )]);
        event
    }
    fn capture_child(&mut self, value: &api::ViewChild) -> Value {
        let public = child(value);
        let (handle, attempt) = match value {
            api::ViewChild::Child(info) => (&info.handle, info.attempt),
            api::ViewChild::Oversized(header) => (&header.handle, header.attempt),
        };
        if let Some(previous) = self.children.insert(handle.clone(), attempt)
            && previous != attempt
        {
            let scope = format!("child:{handle}:{previous}");
            self.blocks
                .retain(|id, _| !id.starts_with(&format!("{scope}:")));
            self.tools.retain(|_, (_, _, journal)| journal != &scope);
        }
        public
    }
    fn observation(&mut self, position: u64, value: &api::ViewObservation) -> Option<Value> {
        let source = &value.observation.source;
        let identity = match (source.parent_agent_id.as_ref(), value.child_attempt) {
            (Some(_), Some(attempt)) => Some(json!({"handle":source.agent_id,"attempt":attempt})),
            (None, None) => None,
            // Never route an incompletely identified child's activity to root.
            _ => return None,
        };
        let scope = value.child_attempt.map_or_else(
            || "root".to_owned(),
            |attempt| format!("child:{}:{attempt}", source.agent_id),
        );
        let public_prefix = if identity.is_some() {
            format!("{scope}:")
        } else {
            String::new()
        };
        let request = value.request_id.as_deref();
        let id = format!("{public_prefix}live:{position}");
        let rows = match &value.observation.event {
            observed::Event::InputAccepted(value) => {
                vec![row(&id, "user", &value.text, None, request)]
            }
            observed::Event::TextDelta(_) | observed::Event::ThinkingDelta(_) => {
                let (index, delta, kind) = match &value.observation.event {
                    observed::Event::TextDelta(value) => {
                        (value.index, value.value.as_str(), "assistant")
                    }
                    observed::Event::ThinkingDelta(value)
                        if matches!(
                            value.kind,
                            agent::ThinkingKind::Summary | agent::ThinkingKind::Full
                        ) =>
                    {
                        (value.index, value.value.as_str(), "reasoning")
                    }
                    _ => return None,
                };
                let id = format!(
                    "{public_prefix}{kind}:{}:{}:{}:{index}",
                    source.run_id,
                    source.turn.unwrap_or(0),
                    source.model_attempt.unwrap_or(0),
                );
                if delta.is_empty() {
                    return None;
                }
                let offset = self.blocks.entry(format!("{scope}:{id}")).or_default();
                let mut event = json!({"type":"text_delta","row":{"id":id,"entry_id":null,"request_id":request,"kind":kind},"offset":*offset,"delta":delta});
                *offset += delta.len() as u64;
                if let Some(identity) = identity {
                    event["child"] = identity;
                }
                return Some(event);
            }
            observed::Event::ToolStarted(value) => {
                let mut public = tool_row(
                    &format!("tool:{}", value.invocation_id),
                    None,
                    request,
                    ToolIdentity {
                        invocation: Some(&value.invocation_id),
                        call: &value.id,
                        name: &value.name,
                    },
                    Some(&value.presentation),
                    "running",
                    "",
                    live_argument(&value.input_json),
                );
                // Bounded like other text, but never cut: a cut path names another file.
                public["tool"]["target_path"] = json!(
                    value
                        .target_path
                        .as_deref()
                        .filter(|path| path.len() <= 4096)
                );
                self.tools.insert(
                    tool_key(source, &value.id),
                    (
                        public.clone(),
                        prefix(&value.presentation.title, 256).0.to_owned(),
                        scope.clone(),
                    ),
                );
                vec![public]
            }
            observed::Event::ToolFinished(value) => {
                self.tools.remove(&tool_key(source, &value.id));
                let mut row = tool_row(
                    &format!("tool:{}", value.invocation_id),
                    None,
                    request,
                    ToolIdentity {
                        invocation: Some(&value.invocation_id),
                        call: &value.id,
                        name: &value.name,
                    },
                    Some(&value.presentation),
                    if matches!(value.outcome, agent::ToolOutcome::Completed) {
                        "completed"
                    } else {
                        "failed"
                    },
                    &output(&value.display_content, &value.output),
                    live_argument(&value.input_json),
                );
                row["tool"]["output_profile"] =
                    output_profile::project(Some(&value.output_profile));
                row["tool"]["outcome"] = outcome(Some(&value.outcome));
                vec![row]
            }
            observed::Event::ToolStyled(value) => {
                let (row, base_title, _) = self.tools.get_mut(&tool_key(source, &value.id))?;
                row["tool"]["title"] =
                    json!(prefix(value.style.title.as_deref().unwrap_or(base_title), 256).0);
                row["tool"]["quiet"] = json!(value.style.quiet);
                row["tool"]["row_group"] = json!(value.style.group.as_ref().map(|group|json!({"key":prefix(&group.key,128).0,"label":prefix(&group.label,256).0,"item":prefix(&group.item,256).0})));
                vec![row.clone()]
            }
            // A child's item says who or what ended it in `ended_by`.
            observed::Event::RunError(_) if identity.is_none() => vec![row(
                &id,
                "notice",
                "Mimir reported a runtime interruption. Awaiting terminal cleanup.",
                None,
                request,
            )],
            // Tool output deltas wait for ToolFinished; hidden thinking, context, provider data and errors never leak.
            _ => return None,
        };
        let mut rows = rows;
        if let Some(answer) = &value.answer {
            rows.push(answer_row(&id, None, answer));
        }
        let mut event = json!({"type":"activity","rows":rows});
        if let Some(identity) = identity {
            event["child"] = identity;
        }
        Some(event)
    }
}
fn tool_key(source: &observed::Source, call: &str) -> String {
    format!(
        "{}:{}:{}:{call}",
        source.run_id,
        source.turn.unwrap_or(0),
        source.model_attempt.unwrap_or(0)
    )
}
#[cfg(test)]
mod children_tests;
#[cfg(test)]
mod fidelity_tests;
#[cfg(test)]
mod output_profile_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod transfer_tests;
