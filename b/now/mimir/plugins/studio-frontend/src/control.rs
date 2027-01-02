// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Never retain model messages, error reasons, provider payloads or tool arguments.
use crate::{projection::MAX_TEXT, protocol::Error};
use mimir_plugin_sdk::public_rows::prefix;
use mimir_plugin_sdk::raw::{
    agent_types as agent, human_commands as commands, session_control as api,
    session_observation as observed,
};
use serde_json::{Value, json};
use std::{
    collections::{HashMap, VecDeque},
    time::Instant,
};

const MAX_COMMANDS: usize = 128;
const SETTLED_RECEIPTS: usize = 128;

pub fn catalog(id: &str, descriptors: &[commands::Descriptor]) -> Result<Value, Error> {
    // Do not silently omit a command or alter its executable identity.
    if descriptors.len() > MAX_COMMANDS {
        return Err(Error::limit());
    }
    let mut clipped = false;
    let mut rows = Vec::new();
    for d in descriptors {
        if d.name.len() > 256 || d.aliases.len() > 16 || d.aliases.iter().any(|a| a.len() > 256) {
            return Err(Error::limit());
        }
        let (description, truncated) = prefix(&d.description, 1024);
        clipped |= truncated;
        let argument = match &d.argument {
            commands::Argument::None => None,
            commands::Argument::Optional(label) => {
                let (label, truncated) = prefix(label, 256);
                clipped |= truncated;
                Some(label)
            }
        };
        rows.push(json!({"name":d.name,"aliases":d.aliases,"description":description,"argument":argument,
            "availability":match d.availability { commands::Availability::Any => "any", commands::Availability::IdleOnly => "idle-only" }}));
    }
    Ok(json!({"conversation_id":id,"commands":rows,"clipped":clipped}))
}

pub fn outcome(id: &str, result: &api::CommandResult) -> Value {
    match result {
        api::CommandResult::Handled => json!({"conversation_id":id,"outcome":"handled"}),
        api::CommandResult::Submitted(request) => {
            json!({"conversation_id":id,"outcome":"submitted","request_id":request})
        }
        api::CommandResult::Display(value) => {
            let (value, clipped) = prefix(value, MAX_TEXT);
            json!({"conversation_id":id,"outcome":"display","text":value,"clipped":clipped})
        }
    }
}

/// An operation ID runs at most once while its receipt is kept; pending receipts are never evicted.
#[derive(Default)]
pub struct Receipts {
    values: HashMap<String, Option<Result<Value, Error>>>,
    settled: VecDeque<String>,
}
impl Receipts {
    pub fn reserve(&mut self, operation: &str) -> Result<(), Error> {
        if self.values.contains_key(operation) {
            return Err(Error::new(
                "conflict",
                "Command operation ID was already used. Inspect its receipt; do not replay the command.",
            ));
        }
        self.values.insert(operation.to_string(), None);
        Ok(())
    }
    pub fn settle(&mut self, operation: &str, result: &Result<Value, Error>) {
        *self
            .values
            .get_mut(operation)
            .expect("receipt was reserved before native dispatch") = Some(result.clone());
        self.settled.push_back(operation.to_string());
        if self.settled.len() > SETTLED_RECEIPTS
            && let Some(oldest) = self.settled.pop_front()
        {
            self.values.remove(&oldest);
        }
    }
    pub fn read(&self, conversation: &str, operation: &str) -> Result<Value, Error> {
        let receipt = self.values.get(operation).ok_or(Error::new(
            "not_found",
            "Command receipt is unavailable. Its outcome is unknown; do not retry automatically.",
        ))?;
        Ok(match receipt {
            None => {
                json!({"conversation_id":conversation,"operation_id":operation,"status":"pending"})
            }
            Some(Ok(result)) => {
                json!({"conversation_id":conversation,"operation_id":operation,"status":"completed","result":result})
            }
            Some(Err(error)) => {
                json!({"conversation_id":conversation,"operation_id":operation,"status":"failed","error":error})
            }
        })
    }
}

/// Generation time runs from first response byte to turn completion, as observed by this process.
#[derive(Default)]
pub struct Diagnostics {
    prompt: Option<Value>,
    context_window: Option<u64>,
    request_usage: Option<Value>,
    execution: Option<Value>,
    response_started: Option<Instant>,
    last_response: Option<Value>,
    compression: Option<Value>,
    // Native root observation sequence deduplicates multiple attached views.
    sequence: Option<u64>,
    stale: bool,
}
impl Diagnostics {
    pub fn usage(&self) -> Value {
        json!({"prompt_tokens":self.prompt,"context_window":self.context_window,
            "request_usage":self.request_usage,"execution":self.execution,
            "last_response":self.last_response,"stale":self.stale})
    }
    pub fn compression(&self) -> &Option<Value> {
        &self.compression
    }
    pub fn compression_started(&mut self, request: &str) {
        self.compression = Some(json!({"request_id":request,"status":"running","phase":null}));
    }
    pub fn reconcile(&mut self, state: &api::ViewState) {
        let Some(value) = self.compression.as_mut() else {
            return;
        };
        let Some(id) = value["request_id"].as_str() else {
            return;
        };
        if let Some(request) = state.requests.iter().find(|r| r.id == id) {
            // Terminal journal status alone does not establish terminal cleanup.
            if state.active_request.as_deref() == Some(id) {
                value["status"] = json!("running");
                return;
            }
            value["status"] = json!(match request.status {
                api::RequestStatus::Queued | api::RequestStatus::Running => "running",
                api::RequestStatus::Completed => "completed",
                api::RequestStatus::Cancelled => "cancelled",
                api::RequestStatus::Failed => "failed",
                api::RequestStatus::Interrupted => "interrupted",
            });
        }
    }
    /// Returns whether this view must publish usage, even when another view already aggregated it.
    pub fn event(&mut self, event: &api::ViewEvent, now: Instant, unix_ms: u64) -> bool {
        match &event.item {
            api::ViewItem::Start(start) | api::ViewItem::Reset(start) => {
                self.stale |= matches!(event.item, api::ViewItem::Reset(_));
                self.reconcile(&start.state);
                return false;
            }
            api::ViewItem::State(state) => {
                self.reconcile(state);
                return false;
            }
            api::ViewItem::Completed(completion) => {
                if let Some(value) = self.compression.as_mut()
                    && value["request_id"] == completion.request_id
                {
                    value["status"] = json!(if completion.error.is_some() {
                        "failed"
                    } else {
                        match completion.stop_reason.as_str() {
                            "cancelled" => "cancelled",
                            "error" | "deadline" | "context_overflow" | "quota_exceeded" => {
                                "failed"
                            }
                            _ => "completed",
                        }
                    });
                    return true;
                }
                return false;
            }
            _ => {}
        }
        let api::ViewItem::Observation(value) = &event.item else {
            return false;
        };
        if value.child_attempt.is_some() || value.observation.source.parent_agent_id.is_some() {
            return false;
        }
        use observed::Event;
        let publish = matches!(
            value.observation.event,
            Event::InputAccepted(_)
                | Event::ContextProjection(_)
                | Event::ContextSnapshot(_)
                | Event::CumulativeUsage(_)
                | Event::TurnCompleted(_)
                | Event::RunComplete(_)
                | Event::ExecutionStarted(_)
                | Event::ExecutionFinished(_)
                | Event::HistoryCheckpoint(_)
                | Event::HistoryCheckpointMeasurement(_)
        );
        let sequence = value.observation.sequence;
        if self.sequence.is_some_and(|previous| sequence <= previous) {
            return publish;
        }
        self.sequence = Some(sequence);
        match &value.observation.event {
            Event::InputAccepted(_) => {
                self.request_usage = None;
                self.execution = None;
                self.response_started = None;
                self.last_response = None;
                self.stale = self.prompt.is_some();
            }
            Event::ContextProjection(v) => {
                self.prompt = Some(json!(v.prompt_usage));
                self.context_window = Some(v.context_window);
                self.stale = false;
            }
            Event::ContextSnapshot(v) => {
                self.prompt = Some(
                    json!({"used_prompt_tokens":v.used_prompt_tokens,"confirmed_prompt_tokens":v.confirmed_prompt_tokens,
                    "estimated_tail_tokens":v.estimated_tail_tokens,"provider_confirmed":v.provider_confirmed}),
                );
                self.context_window = Some(v.context_window);
                self.stale = false;
            }
            Event::ModelResponseStarted(_) => {
                self.response_started = Some(now);
                return false;
            }
            Event::CumulativeUsage(v) => self.request_usage = Some(usage(&v.request)),
            Event::TurnCompleted(v) => {
                self.request_usage = Some(usage(&v.usage));
                let started = self.response_started.take();
                self.last_response = started
                    .filter(|_| v.usage.output_tokens > 0)
                    .map(|started| {
                        json!({"output_tokens":v.usage.output_tokens,
                        "duration_ms":millis(now.saturating_duration_since(started))})
                    });
            }
            Event::RunComplete(v) => {
                self.request_usage = Some(usage(&v.usage));
                self.finish(v.execution.consumed_ms);
            }
            Event::ExecutionStarted(v) => {
                self.execution = Some(
                    json!({"started_at_ms":unix_ms.saturating_sub(v.elapsed_ms),"duration_ms":null}),
                );
            }
            Event::ExecutionFinished(v) => self.finish(v.consumed_ms),
            Event::HistoryCheckpoint(v) => {
                if v.trigger == "manual"
                    && let Some(compression) = self.compression.as_mut()
                {
                    compression["phase"] = json!(match v.phase.as_str() {
                        "running" => "running",
                        "applied" => "applied",
                        "skipped" => "skipped",
                        "failed" => "failed",
                        _ => "unknown",
                    });
                    compression["duration_ms"] = json!(v.duration_ms);
                }
            }
            Event::HistoryCheckpointMeasurement(v) => {
                if v.trigger == "manual"
                    && let Some(compression) = self.compression.as_mut()
                {
                    compression["before_tokens"] = json!(v.before_request_tokens);
                    compression["after_tokens"] = json!(v.after_request_tokens);
                }
            }
            _ => return false,
        }
        true
    }
    fn finish(&mut self, consumed_ms: u64) {
        let started_at_ms = self
            .execution
            .as_ref()
            .map_or(Value::Null, |execution| execution["started_at_ms"].clone());
        self.execution = Some(json!({"started_at_ms":started_at_ms,"duration_ms":consumed_ms}));
    }
}
fn millis(duration: std::time::Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}
fn usage(value: &agent::Usage) -> Value {
    json!({"input_tokens":value.input_tokens,"output_tokens":value.output_tokens})
}

#[cfg(test)]
mod tests;
