// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::{
    admission::{self, Overlap},
    control, projection,
    protocol::{self, Command, ConfigurationChange, Error, Mode, Request},
    public_entry::{ContentOwner, PublicEntries},
    retention::Retention,
    summary::Watched,
    transfer::EventFrames,
};
use futures::{
    FutureExt as _, StreamExt as _,
    future::LocalBoxFuture,
    stream::{FuturesUnordered, LocalBoxStream},
};
use mimir_plugin_sdk::{CallContext, Frontend, Plugin, raw::session_control as api};
use serde_json::{Value, json};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    rc::Rc,
};

const MAX_PENDING_COMMANDS: usize = 64;

// These futures borrow the live callback context and must never escape `Frontend::run`.
enum Completion {
    Opened {
        id: protocol::RequestId,
        opening: Option<String>,
        result: Result<(Rc<api::Session>, api::ViewState), Error>,
    },
    State {
        id: protocol::RequestId,
        conversation: String,
        session: Rc<api::Session>,
        result: Result<api::ViewState, Error>,
    },
    View {
        id: protocol::RequestId,
        conversation: String,
        session: Rc<api::Session>,
        subscription: String,
        result: Result<(LocalBoxStream<'static, api::ViewEvent>, api::ViewEvent), Error>,
    },
    Reply {
        id: protocol::RequestId,
        attachment: Option<(String, Rc<api::Session>)>,
        result: Result<Value, Error>,
    },
    Invoked {
        id: protocol::RequestId,
        conversation: String,
        session: Rc<api::Session>,
        operation: String,
        compression: bool,
        result: Result<api::CommandResult, Error>,
    },
    Closed {
        id: protocol::RequestId,
        conversation: String,
        session: Rc<api::Session>,
        result: Result<(), Error>,
    },
}

async fn next_pending<'a>(
    pending: &mut FuturesUnordered<LocalBoxFuture<'a, Completion>>,
) -> Completion {
    if pending.is_empty() {
        return futures::future::pending().await;
    }
    pending.next().await.expect("a retained command exists")
}

pub struct StudioFrontend;
impl Plugin for StudioFrontend {
    async fn activate(_: &CallContext) -> Result<Self, String> {
        Ok(Self)
    }
}

fn attach_control_details(state: &mut Value, session: &api::Session) {
    if let Some(requests) = state["requests"].as_array_mut()
        && requests
            .iter()
            .any(|r| r["status"] == "queued" && r["submission_key"].is_string())
        && let Ok(pending) = session.pending_follow_ups()
    {
        let by_id: std::collections::HashMap<_, _> = pending
            .iter()
            .map(|entry| (entry.request_id.as_str(), entry))
            .collect();
        for request in requests {
            if request["status"] == "queued"
                && let Some(entry) = request["id"].as_str().and_then(|id| by_id.get(id))
            {
                request["pending_follow_up"] =
                    json!({"delivery":entry.delivery,"preview":entry.preview});
            }
        }
    }
    if let Some(requests) = state["user_requests"].as_array_mut() {
        attach_approvals(requests, session);
    }
}

fn attach_approvals(requests: &mut [Value], session: &api::Session) {
    for request in requests {
        if let Some(id) = request["id"].as_str()
            && let Ok(Some(detail)) = session.approval_details(id)
        {
            request["approval"] = json!({
                "tool": detail.tool, "cwd": detail.cwd, "reason": detail.reason,
                "input": detail.input_json.as_deref().and_then(|text| serde_json::from_str::<Value>(text).ok()),
            });
        }
    }
}

fn unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| {
            u64::try_from(since.as_millis()).unwrap_or(u64::MAX)
        })
}

fn native_error(error: api::SessionError) -> Error {
    // Never forward arbitrary diagnostics: they may contain credentials/settings.
    let (code, message) = match error {
        api::SessionError::Closed => ("closed", "Conversation has closed."),
        api::SessionError::NotReady => (
            "not_ready",
            "Conversation is not ready. Retry after activation.",
        ),
        api::SessionError::NotFound(_) => ("not_found", "Project or conversation was not found."),
        api::SessionError::Busy(message)
            if matches!(
                message.as_str(),
                "A follow-up is already queued; wait for it to settle"
                    | "Extensions are being applied; wait for application to finish"
                    | "A request is active or stopping; wait for awaited cleanup"
            ) =>
        {
            (
                "busy",
                "Goal start or resume is busy. Wait for current work and awaited cleanup, then refresh the native view.",
            )
        }
        api::SessionError::Busy(message) if message.starts_with("a prompt is already active") => (
            "busy",
            "Conversation has active work. Wait for terminal cleanup or stop the exact request.",
        ),
        api::SessionError::Busy(message)
            if message
                == "this conversation is already open somewhere else; close it there first" =>
        {
            (
                "busy",
                "Conversation is in use by another process. Close that owner before reopening.",
            )
        }
        api::SessionError::Busy(_) => (
            "busy",
            "Conversation is busy with native work or another owner. Wait for authoritative idle state before acting.",
        ),
        api::SessionError::Invalid(message) if message.starts_with("saved model unavailable:") => (
            "model_unavailable",
            "The saved provider/model is unavailable. Restore that exact model's configuration or credentials before reopening; saved identity and history were not changed.",
        ),
        api::SessionError::Failed(message)
            if matches!(
                message.as_str(),
                "a prompt is already active for this session"
                    | "a follow-up is already queued for this session"
                    | "This command requires an idle session. Finish or cancel the active task first."
            ) =>
        {
            (
                "busy",
                "This command requires an idle conversation. Wait for terminal cleanup or stop the exact request.",
            )
        }
        api::SessionError::Failed(message) if message == "command requires the native TUI" => (
            "unsupported_command",
            "This command requires the native terminal UI and cannot run in Studio.",
        ),
        api::SessionError::Failed(message) if message == "command requires a connected model" => (
            "not_ready",
            "This command requires a connected native model.",
        ),
        api::SessionError::Invalid(message)
            if message == "stale goal controls; refresh the native view" =>
        {
            (
                "stale_goal",
                "Goal controls changed. Refresh the native view before choosing an action; do not replay the old command.",
            )
        }
        api::SessionError::Invalid(message)
            if message == "Connect a model before running a goal" =>
        {
            ("invalid", "Connect a model before running a goal.")
        }
        api::SessionError::Invalid(message)
            if matches!(
                message.as_str(),
                "No goal exists in this session"
                    | "A terminal goal cannot be edited"
                    | "Only an active goal can be paused"
                    | "Only a paused or blocked goal can be resumed"
                    | "Goal is already cleared"
                    | "A nonterminal goal already exists; inspect, resume or clear it"
            ) =>
        {
            (
                "invalid",
                "This goal action is not admitted. Refresh the native view and inspect its action reasons.",
            )
        }
        api::SessionError::Invalid(message)
            if message == "answer does not match pending question controls" =>
        {
            (
                "invalid_answer",
                "Answer every current question once using its available options or freeform text.",
            )
        }
        api::SessionError::Invalid(message)
            if message == "requested project trust conflicts with the live session" =>
        {
            (
                "trust_conflict",
                "Conversation is already open with different project trust. Close it before reopening with the requested trust.",
            )
        }
        api::SessionError::Invalid(message)
            if message.starts_with(
                "session directory must be an existing readable/searchable folder:",
            ) && message.contains("(os error 2)") =>
        {
            (
                "not_found",
                "That host folder does not exist. Choose an existing folder.",
            )
        }
        api::SessionError::Invalid(message)
            if message.starts_with(
                "session directory must be an existing readable/searchable folder:",
            ) && message.contains("(os error 13)") =>
        {
            (
                "denied",
                "The host OS denies access to that folder. Choose another folder or ask its owner for access.",
            )
        }
        api::SessionError::Invalid(message)
            if message.starts_with("session directory is not an existing folder:") =>
        {
            ("invalid", "Choose a host directory, not a file.")
        }
        api::SessionError::Invalid(message)
            if matches!(
                message.as_str(),
                "the selected plan is no longer current"
                    | "the selected plan has changed"
                    | "the selected plan has already been decided"
                    | "the selected plan has finished"
                    | "plan file is missing"
            ) =>
        {
            (
                "stale_plan",
                "The reviewed plan changed or was already decided. Refresh authoritative state before choosing again.",
            )
        }
        api::SessionError::Invalid(message)
            if message == "selected model does not accept image input" =>
        {
            ("image_unsupported", projection::IMAGE_UNSUPPORTED)
        }
        api::SessionError::Invalid(_) => (
            "invalid",
            "Project directory or configuration is invalid or inaccessible. Check host permissions and model choices.",
        ),
        api::SessionError::Cancelled => ("cancelled", "Operation was cancelled."),
        api::SessionError::Failed(message)
            if message
                .contains("Required session plugin 'studio.sandbox-terminal' is inactive") =>
        {
            (
                "unavailable",
                "Code needs its permissions plugin for this project. Check the project's plugin settings and try again.",
            )
        }
        api::SessionError::Failed(_) => (
            "failed",
            "Mimir could not complete the operation. Check the host runtime diagnostics.",
        ),
    };
    Error::new(code, message)
}

fn prompt_error(error: api::SessionError) -> Error {
    match error {
        api::SessionError::Busy(_) => Error::new(
            "busy",
            "Conversation cannot accept another prompt while native work is active. Wait for it to finish or stop its exact request, then retry.",
        ),
        error => native_error(error),
    }
}

impl From<ConfigurationChange> for api::ConfigurationChange {
    fn from(change: ConfigurationChange) -> Self {
        Self {
            provider: change.provider,
            model: change.model,
            reasoning: change.reasoning,
            preserve_thinking: change.preserve_thinking,
            mode: change.mode.map(|mode| match mode {
                Mode::Build => api::Mode::Build,
                Mode::Plan => api::Mode::Plan,
            }),
        }
    }
}

struct View {
    conversation: String,
    reader: LocalBoxStream<'static, api::ViewEvent>,
    projection: projection::Projection,
}
/// Unlike a `View`, it does not hold the conversation open against idle retirement.
struct Watch {
    reader: LocalBoxStream<'static, api::ViewEvent>,
    watched: Watched,
    sent: Option<Value>,
}
enum Next {
    View(String, Option<api::ViewEvent>),
    Watch(String, Option<api::ViewEvent>),
}
fn reader(
    session: &api::Session,
    detail: api::ViewDetail,
) -> Result<LocalBoxStream<'static, api::ViewEvent>, Error> {
    let reader = session.open_view(detail).map_err(native_error)?;
    Ok(futures::stream::unfold(reader, |mut reader| async move {
        reader.next().await.map(|event| (event, reader))
    })
    .boxed_local())
}
fn summary_event(event: Value) -> Value {
    json!({"subscription":"summaries","event":event})
}
struct Owner {
    /// Shared by all Studio tabs, including reopens of the same native owner.
    route: Rc<futures::lock::Mutex<()>>,
    content: Rc<ContentOwner>,
    session: Rc<api::Session>,
    retention: Retention,
    /// The idle epoch whose retirement failed; the owner is then retry-only.
    failed_epoch: Option<u64>,
}
#[derive(Default)]
struct Runtime {
    connections: Rc<futures::lock::Mutex<crate::connections::Registrations>>,
    prompt_admission: Rc<futures::lock::Mutex<()>>,
    public_entries: Rc<PublicEntries>,
    frames: VecDeque<(String, EventFrames)>,
    sessions: HashMap<String, Owner>,
    opening: HashSet<String>,
    pending_creates: usize,
    pending_views: HashSet<String>,
    closing: HashSet<String>,
    diagnostics: HashMap<String, control::Diagnostics>,
    receipts: HashMap<String, control::Receipts>,
    views: HashMap<String, View>,
    watches: Option<HashMap<String, Watch>>,
    notifications: VecDeque<Value>,
    next_subscription: u64,
    maintenance_admitted: bool,
    cleanup_failed: bool,
}

fn response(id: protocol::RequestId, result: Result<Value, Error>) -> Vec<u8> {
    let response = match result {
        Ok(value) => json!({"id":id,"result":value}),
        Err(error) => json!({"id":id,"error":error}),
    };
    protocol::encode(&response).unwrap_or_else(|error| {
        protocol::encode(&json!({"id":id,"error":error})).expect("bounded error frame")
    })
}

fn cleanup_error() -> Error {
    Error::new(
        "failed",
        "Idle cleanup failed. Resources may still be owned; inspect native diagnostics before retrying.",
    )
}

impl Runtime {
    fn check_admission(&self) -> Result<(), Error> {
        if self.maintenance_admitted {
            return Err(Error::new(
                "closed",
                "Runtime admission is closed for maintenance. Await process cleanup before reopening.",
            ));
        }
        Ok(())
    }
    fn owner(&self, id: &str) -> Result<&Owner, Error> {
        self.check_admission()?;
        if self.closing.contains(id) {
            return Err(Error::new(
                "closed",
                "Conversation is closing; await native cleanup.",
            ));
        }
        self.sessions.get(id).ok_or_else(Error::not_found)
    }
    fn session(&self, id: &str) -> Result<&Rc<api::Session>, Error> {
        let owner = self.owner(id)?;
        if owner.failed_epoch.is_some() {
            return Err(cleanup_error());
        }
        Ok(&owner.session)
    }
    fn is_current(&self, conversation: &str, session: &Rc<api::Session>) -> bool {
        self.sessions
            .get(conversation)
            .is_some_and(|owner| Rc::ptr_eq(&owner.session, session))
    }
    fn forget(&mut self, conversation: &str) {
        self.diagnostics.remove(conversation);
        self.receipts.remove(conversation);
        if let Some(watches) = &mut self.watches
            && watches.remove(conversation).is_some()
        {
            self.notifications.push_back(summary_event(
                json!({"type":"summary_closed","conversation_id":conversation}),
            ));
        }
    }
    fn watch_all(&mut self) {
        let Some(watches) = &mut self.watches else {
            return;
        };
        for (id, owner) in &self.sessions {
            if !watches.contains_key(id)
                && !self.closing.contains(id)
                && let Ok(reader) = reader(&owner.session, api::ViewDetail::Lifecycle)
            {
                let watch = Watch {
                    reader,
                    watched: Watched::default(),
                    sent: None,
                };
                watches.insert(id.clone(), watch);
            }
        }
    }
    fn interrupt(&mut self, id: &str) {
        if let Some(owner) = self.sessions.get_mut(id) {
            owner.retention.interrupt();
        }
    }
    async fn maintain(&mut self, context: &CallContext) {
        if self.maintenance_admitted {
            return;
        }
        let mut released = Vec::new();
        for (id, owner) in &mut self.sessions {
            // Never retire an attachment that retained work still holds, or race an explicit close.
            if self.views.values().any(|view| view.conversation == *id)
                || Rc::strong_count(&owner.session) > 1
                || owner.failed_epoch.is_some()
                || self.closing.contains(id)
            {
                owner.retention.interrupt();
                continue;
            }
            let status = match owner.session.quiescence(context) {
                Ok(status) => status,
                Err(_) => {
                    // Unknown is not quiescent; no elapsed eligibility survives.
                    owner.retention.interrupt();
                    continue;
                }
            };
            // Sample after each owner's observation: another owner's awaited cleanup may have taken time.
            let now = wasip3::clocks::monotonic_clock::now();
            let epoch = status.quiescent.then_some(status.epoch);
            let Some(epoch) = owner.retention.observe(now, epoch) else {
                continue;
            };
            // Native closes only if still quiescent; keep the owner until it confirms release.
            match owner.session.close_if_quiescent(context, epoch).await {
                Ok(result) if result.released => released.push(id.clone()),
                Ok(_) => owner.retention.interrupt(),
                Err(_) => owner.failed_epoch = Some(epoch),
            }
        }
        for id in released {
            if let Some(owner) = self.sessions.remove(&id) {
                self.public_entries.close(&owner.content);
            }
            self.forget(&id);
        }
    }
    fn open<'a>(
        &mut self,
        context: &'a CallContext,
        id: protocol::RequestId,
        command: Command,
    ) -> Result<LocalBoxFuture<'a, Completion>, Error> {
        self.check_admission()?;
        let opening = match &command {
            Command::Open(conversation, _) => {
                if self.opening.contains(conversation) || self.closing.contains(conversation) {
                    return Err(Error::new(
                        "busy",
                        "Conversation is opening or closing. Await its completion.",
                    ));
                }
                Some(conversation.clone())
            }
            Command::Create { .. } => None,
            _ => unreachable!("only opens acquire attachments"),
        };
        let previous = opening.as_ref().and_then(|conversation| {
            self.sessions
                .get(conversation)
                .map(|owner| (owner.session.clone(), owner.failed_epoch))
        });
        if previous.is_none() {
            let new_opens = self
                .opening
                .iter()
                .filter(|id| !self.sessions.contains_key(*id))
                .count();
            if self.sessions.len() + new_opens + self.pending_creates >= protocol::MAX_SESSIONS {
                return Err(Error::limit());
            }
        }
        if let Some(conversation) = &opening {
            self.opening.insert(conversation.clone());
            self.interrupt(conversation);
        } else {
            self.pending_creates += 1;
        }
        Ok(async move {
            let result = async {
                if let Some((session, Some(epoch))) = &previous {
                    let retired = session
                        .close_if_quiescent(context, *epoch)
                        .await
                        .map_err(|_| cleanup_error())?;
                    if !retired.released {
                        return Err(cleanup_error());
                    }
                }
                let session = match command {
                    Command::Open(conversation, summary) => {
                        api::open(context, conversation, None, summary).await
                    }
                    Command::Create {
                        cwd,
                        configuration,
                        summary,
                    } => api::create(context, cwd, configuration.into(), None, summary).await,
                    _ => unreachable!(),
                }
                .map_err(native_error)?;
                let state = match session.state(context).await {
                    Ok(state) => state,
                    Err(error) => {
                        let close = session.close(context).await;
                        return Err(native_error(close.err().unwrap_or(error)));
                    }
                };
                let session = if let Some((previous, None)) = previous {
                    session.close(context).await.map_err(native_error)?;
                    previous
                } else {
                    Rc::new(session)
                };
                Ok((session, state))
            }
            .await;
            Completion::Opened {
                id,
                opening,
                result,
            }
        }
        .boxed_local())
    }
    fn read<'a>(
        &mut self,
        context: &'a CallContext,
        id: protocol::RequestId,
        command: Command,
    ) -> Result<LocalBoxFuture<'a, Completion>, Error> {
        if let Command::ClosePublicEntry {
            conversation_id,
            transfer_id,
        } = command
        {
            let entries = self.public_entries.clone();
            return Ok(async move {
                let result = entries
                    .release(&conversation_id, &transfer_id)
                    .await
                    .map(|()| json!({}));
                Completion::Reply {
                    id,
                    attachment: None,
                    result,
                }
            }
            .boxed_local());
        }
        self.check_admission()?;
        let conversation = match &command {
            Command::State(conversation) | Command::View(conversation) => conversation,
            Command::ReadEntries {
                conversation_id, ..
            }
            | Command::OpenPublicEntry {
                conversation_id, ..
            }
            | Command::ReadPublicEntry {
                conversation_id, ..
            }
            | Command::Withdraw {
                conversation_id, ..
            }
            | Command::Cancel {
                conversation_id, ..
            }
            | Command::StopTerminal {
                conversation_id, ..
            }
            | Command::ChildDetail {
                conversation_id, ..
            }
            | Command::Files {
                conversation_id, ..
            } => conversation_id,
            _ => unreachable!("only independent session reads are retained here"),
        }
        .clone();
        let session = self.session(&conversation)?.clone();
        let content_owner = self.owner(&conversation)?.content.clone();
        let public_entries = self.public_entries.clone();
        self.interrupt(&conversation);
        if let Command::OpenPublicEntry {
            transfer_id,
            cut,
            entry_id,
            ..
        } = &command
        {
            let source = session
                .public_entry(context, cut, entry_id)
                .map_err(native_error)?;
            let reader = futures::stream::unfold(source.data, |mut reader| async move {
                reader.next().await.map(|text| (text, reader))
            })
            .boxed_local();
            let retained = session.clone();
            let completion = async move {
                let result = source.completion.await.map_err(native_error);
                drop(retained);
                result
            }
            .boxed_local();
            let result = public_entries.open(
                content_owner,
                transfer_id.clone(),
                cut,
                entry_id,
                reader,
                completion,
            );
            return Ok(async move {
                Completion::Reply {
                    id,
                    attachment: Some((conversation, session)),
                    result,
                }
            }
            .boxed_local());
        }
        let subscription = if matches!(command, Command::View(_)) {
            if self.views.len() + self.pending_views.len() >= protocol::MAX_VIEWS {
                return Err(Error::limit());
            }
            self.next_subscription = self
                .next_subscription
                .checked_add(1)
                .ok_or_else(Error::limit)?;
            let subscription = format!("view-{}", self.next_subscription);
            self.pending_views.insert(subscription.clone());
            Some(subscription)
        } else {
            None
        };
        Ok(async move {
            if matches!(command, Command::State(_)) {
                let result = session.state(context).await.map_err(native_error);
                return Completion::State { id, conversation, session, result };
            }
            if let Some(subscription) = subscription {
                let result = async {
                    let mut reader = reader(&session, api::ViewDetail::Full)?;
                    let start = reader.next().await.ok_or(Error::new("closed", "Native view ended before its initial capture."))?;
                    if !matches!(start.item, api::ViewItem::Start(_)) {
                        return Err(Error::new("failed", "Native view did not return its initial capture."));
                    }
                    Ok((reader, start))
                }.await;
                return Completion::View { id, conversation, session, subscription, result };
            }
            let result = async {
                Ok(match command {
                    Command::ReadEntries { selection, .. } => Self::read_entries(context, &session, selection).await?,
                    Command::ReadPublicEntry { transfer_id, max_bytes, .. } => {
                        session.quiescence(context).map_err(native_error)?;
                        public_entries.read(&content_owner, &transfer_id, max_bytes as usize).await?
                    },
                    Command::Files { query, max_results, .. } => json!(session.files(context, query, max_results).await.map_err(native_error)?),
                    Command::Withdraw { request_id, .. } => {
                        let withdrawn = session.withdraw(context, request_id).await.map_err(native_error)?;
                        json!({"withdrawn":withdrawn})
                    }
                    Command::Cancel { request_id, .. } => {
                        let cancelled = session.cancel_request(context, request_id.clone()).await.map_err(native_error)?;
                        json!({"conversation_id":conversation,"request_id":request_id,"cancel_requested":cancelled})
                    }
                    Command::StopTerminal { launch_id, .. } => {
                        let stopped = session.stop_terminal(context, launch_id.clone()).await.map_err(native_error)?;
                        json!({"conversation_id":conversation,"launch_id":launch_id,"stopped":stopped})
                    }
                    Command::ChildDetail { handle, attempt, .. } => {
                        let outcome = session.child_outcome(&handle, attempt).map_err(native_error)?;
                        let children = session.children(context).await.map_err(native_error)?;
                        projection::child_detail(&children, outcome.as_ref(), &handle, attempt)
                    }
                    _ => unreachable!(),
                })
            }.await;
            Completion::Reply { id, attachment: Some((conversation, session)), result }
        }.boxed_local())
    }
    fn retain<'a>(
        &mut self,
        context: &'a CallContext,
        id: protocol::RequestId,
        command: Command,
    ) -> Result<LocalBoxFuture<'a, Completion>, Error> {
        self.check_admission()?;
        let conversation = match &command {
            Command::Configure {
                conversation_id, ..
            }
            | Command::DecidePlan {
                conversation_id, ..
            }
            | Command::ChangeGoal {
                conversation_id, ..
            } => Some(conversation_id),
            Command::Models(id) | Command::RefreshModels(id) => Some(id),
            Command::Catalog(_)
            | Command::SyncProviders(_)
            | Command::List { .. }
            | Command::Delete(_)
            | Command::Project(_) => None,
            _ => unreachable!("only independent native waits are retained here"),
        };
        let connections = self.connections.clone();
        let route = conversation
            .map(|id| self.owner(id).map(|owner| owner.route.clone()))
            .transpose()?;
        let attachment = conversation
            .map(|conversation| {
                let session = self.session(conversation)?.clone();
                self.interrupt(conversation);
                Ok((conversation.clone(), session))
            })
            .transpose()?;
        Ok(async move {
            let result = async {
                let session = attachment.as_ref().map(|(_, session)| session);
                // Hold the same owner lock as configure through native admission.
                // Waiting inline would prevent the pending configure from completing.
                let _launch = if let Some(expected) = admission::launch_route(&command) {
                    let guard = route.as_ref().unwrap().lock().await;
                    let state = session.unwrap().state(context).await.map_err(native_error)?;
                    admission::check_route(&state, Some(expected))?;
                    Some(guard)
                } else {
                    None
                };
                Ok(match command {
                    Command::ChangeGoal {
                        conversation_id,
                        revision,
                        change,
                        ..
                    } => {
                        let request_id = session.unwrap()
                            .change_goal(context, revision, change)
                            .await
                            .map_err(native_error)?;
                        json!({"conversation_id":conversation_id,"request_id":request_id})
                    }
                    Command::DecidePlan {
                        conversation_id,
                        plan_id,
                        plan_fingerprint,
                        plan_status,
                        decision,
                        ..
                    } => {
                        let request_id = session.unwrap()
                            .decide_plan(
                                context,
                                plan_id.clone(),
                                plan_fingerprint,
                                plan_status,
                                decision,
                            )
                            .await
                            .map_err(native_error)?;
                        json!({"conversation_id":conversation_id,"plan_id":plan_id,"decision":decision,"request_id":request_id})
                    }
                    Command::Configure { configuration, .. } => {
                        let session = session.unwrap();
                        let _route = route.as_ref().unwrap().lock().await;
                        if configuration.provider.is_some() || configuration.model.is_some() {
                            let state = session.state(context).await.map_err(native_error)?;
                            admission::check_change(&state, &configuration)?;
                        }
                        json!(
                            session
                                .configure(context, configuration.into())
                                .await
                                .map_err(native_error)?
                        )
                    }
                    Command::Models(_) => json!(
                        session
                            .unwrap()
                            .models(context)
                            .await
                            .map_err(native_error)?
                    ),
                    Command::RefreshModels(_) => json!(
                        session
                            .unwrap()
                            .refresh_models(context)
                            .await
                            .map_err(native_error)?
                    ),
                    Command::Project(operation) => crate::project_files::execute(operation).await?,
                    Command::SyncProviders(snapshot) => {
                        connections.lock().await.sync(context, snapshot).await?;
                        json!({})
                    }
                    Command::Catalog(cwd) => json!(
                        api::catalog(context, cwd, None)
                            .await
                            .map_err(native_error)?
                    ),
                    Command::List { cwd, cursor } => json!(
                        api::list(context, cwd, cursor)
                            .await
                            .map_err(native_error)?
                    ),
                    Command::Delete(conversation) => {
                        api::delete(context, conversation)
                            .await
                            .map_err(|error| match error {
                                api::SessionError::Busy(_) => Error::new(
                                    "busy",
                                    "Conversation is open. Close it everywhere before deleting it.",
                                ),
                                error => native_error(error),
                            })?;
                        json!({"deleted":true})
                    }
                    _ => unreachable!("retained command was validated before polling"),
                })
            }
            .await;
            Completion::Reply {
                id,
                attachment,
                result,
            }
        }
        .boxed_local())
    }
    fn invoke<'a>(
        &mut self,
        context: &'a CallContext,
        id: protocol::RequestId,
        conversation: String,
        operation: String,
        name: String,
        tail: String,
    ) -> Result<LocalBoxFuture<'a, Completion>, Error> {
        let session = self.session(&conversation)?.clone();
        self.receipts
            .entry(conversation.clone())
            .or_default()
            .reserve(&operation)?;
        self.interrupt(&conversation);
        // Native names take priority over plugin short names, so this identifies native compression.
        let compression = session.commands().is_ok_and(|descriptors| {
            descriptors
                .iter()
                .any(|d| d.name == "compress" && (d.name == name || d.aliases.contains(&name)))
        });
        Ok(async move {
            let result = session
                .command(context, name, tail)
                .await
                .map_err(|error| match error {
                    api::SessionError::NotFound(_) => Error::new(
                        "unsupported_command",
                        "Unknown or terminal-only command. Choose an effective native command.",
                    ),
                    api::SessionError::Invalid(message) => Error::new("ambiguous_command", message),
                    error => native_error(error),
                });
            Completion::Invoked {
                id,
                conversation,
                session,
                operation,
                compression,
                result,
            }
        }
        .boxed_local())
    }
    /// `Err` hands the command back to be answered inline by [`Self::command`].
    fn start<'a>(
        &mut self,
        context: &'a CallContext,
        pending: usize,
        id: protocol::RequestId,
        command: Command,
    ) -> Result<Result<LocalBoxFuture<'a, Completion>, Error>, Command> {
        let admit = |limit: usize| {
            if pending >= limit {
                Err(Error::limit())
            } else {
                Ok(())
            }
        };
        Ok(match command {
            command @ (Command::Open(..) | Command::Create { .. }) => {
                admit(MAX_PENDING_COMMANDS).and_then(|()| self.open(context, id, command))
            }
            command @ Command::ClosePublicEntry { .. } => self.read(context, id, command),
            command @ (Command::State(_)
            | Command::View(_)
            | Command::ReadEntries { .. }
            | Command::OpenPublicEntry { .. }
            | Command::ReadPublicEntry { .. }
            | Command::ChildDetail { .. }
            | Command::Files { .. }
            | Command::Withdraw { .. }
            | Command::Cancel { .. }
            | Command::StopTerminal { .. }) => {
                // Reserve control admission even when history/discovery fills its budget.
                let limit = if matches!(
                    command,
                    Command::Cancel { .. }
                        | Command::Withdraw { .. }
                        | Command::StopTerminal { .. }
                ) {
                    MAX_PENDING_COMMANDS + 16
                } else {
                    MAX_PENDING_COMMANDS
                };
                admit(limit).and_then(|()| self.read(context, id, command))
            }
            Command::Invoke {
                conversation_id,
                operation_id,
                name,
                tail,
            } => admit(MAX_PENDING_COMMANDS)
                .and_then(|()| self.invoke(context, id, conversation_id, operation_id, name, tail)),
            Command::Close(conversation) => {
                admit(MAX_PENDING_COMMANDS).and_then(|()| self.close(context, id, conversation))
            }
            command @ (Command::Prompt { .. } | Command::Overlap(_)) => {
                admit(MAX_PENDING_COMMANDS).and_then(|()| self.admit_prompt(context, id, command))
            }
            command @ (Command::ChangeGoal { .. } | Command::DecidePlan { .. }) => {
                admit(MAX_PENDING_COMMANDS + 16).and_then(|()| self.retain(context, id, command))
            }
            command @ (Command::Configure { .. }
            | Command::Models(_)
            | Command::RefreshModels(_)
            | Command::Project(_)
            | Command::SyncProviders(_)
            | Command::Catalog(_)
            | Command::List { .. }
            | Command::Delete(_)) => {
                admit(MAX_PENDING_COMMANDS).and_then(|()| self.retain(context, id, command))
            }
            command => return Err(command),
        })
    }
    fn end_views(&mut self, conversation: &str, event: Value) {
        self.views.retain(|subscription, view| {
            if view.conversation != conversation {
                return true;
            }
            self.notifications
                .push_back(json!({"subscription":subscription,"event":event}));
            false
        });
        self.frames
            .retain(|(subscription, _)| self.views.contains_key(subscription));
    }
    fn close<'a>(
        &mut self,
        context: &'a CallContext,
        id: protocol::RequestId,
        conversation: String,
    ) -> Result<LocalBoxFuture<'a, Completion>, Error> {
        if self.opening.contains(&conversation) {
            return Err(Error::new(
                "busy",
                "Conversation is opening. Await its completion before closing.",
            ));
        }
        // Explicit close remains a cleanup retry even after failed retirement.
        let session = self.owner(&conversation)?.session.clone();
        self.public_entries
            .close(&self.owner(&conversation)?.content);
        self.interrupt(&conversation);
        self.closing.insert(conversation.clone());
        // Ends read/answer authority immediately; only the close completion may acknowledge release.
        self.end_views(&conversation, json!({"type":"closed"}));
        Ok(async move {
            let result = session.close(context).await.map_err(native_error);
            Completion::Closed {
                id,
                conversation,
                session,
                result,
            }
        }
        .boxed_local())
    }
    fn completed(&mut self, completed: Completion) -> (protocol::RequestId, Result<Value, Error>) {
        match completed {
            Completion::Opened {
                id,
                opening,
                result,
            } => {
                if let Some(conversation) = opening.as_ref() {
                    self.opening.remove(conversation);
                } else {
                    self.pending_creates -= 1;
                }
                let result = result.map(|(session, state)| {
                    let conversation = state.info.id.clone();
                    let replacing = self.sessions.contains_key(&conversation)
                        && !self.is_current(&conversation, &session);
                    if replacing {
                        self.public_entries
                            .close(&self.sessions[&conversation].content);
                        self.forget(&conversation);
                    }
                    let content = self
                        .sessions
                        .get(&conversation)
                        .filter(|_| !replacing)
                        .map(|owner| owner.content.clone())
                        .unwrap_or_else(|| Rc::new(ContentOwner::new(conversation.clone())));
                    let route = self
                        .sessions
                        .get(&conversation)
                        .map(|owner| owner.route.clone())
                        .unwrap_or_default();
                    self.sessions.insert(
                        conversation.clone(),
                        Owner {
                            route,
                            content,
                            session,
                            retention: Retention::default(),
                            failed_epoch: None,
                        },
                    );
                    if opening.is_some() {
                        self.end_views(
                            &conversation,
                            json!({"type":"invalidated","reason":"reopened"}),
                        );
                    }
                    self.watch_all();
                    self.state(&state)
                });
                (id, result)
            }
            Completion::State {
                id,
                conversation,
                session,
                result,
            } => {
                let result = result.and_then(|state| {
                    if !self.is_current(&conversation, &session)
                        || self.closing.contains(&conversation)
                    {
                        return Err(native_error(api::SessionError::Closed));
                    }
                    self.interrupt(&conversation);
                    Ok(self.state(&state))
                });
                (id, result)
            }
            Completion::View {
                id,
                conversation,
                session,
                subscription,
                result,
            } => {
                self.pending_views.remove(&subscription);
                let result = result.and_then(|(reader, start)| {
                    if !self.is_current(&conversation, &session)
                        || self.closing.contains(&conversation)
                    {
                        return Err(native_error(api::SessionError::Closed));
                    }
                    let mut projection = projection::Projection::default();
                    let mut event = projection
                        .event(&start)
                        .expect("start has a safe projection");
                    let diagnostics = self.diagnostics.entry(conversation.clone()).or_default();
                    diagnostics.event(&start, std::time::Instant::now(), unix_ms());
                    attach_control_details(&mut event["state"], &session);
                    event["state"]["usage"] = diagnostics.usage();
                    event["state"]["compression"] = json!(diagnostics.compression());
                    self.views.insert(
                        subscription.clone(),
                        View {
                            conversation,
                            reader,
                            projection,
                        },
                    );
                    let position = start.position;
                    drop(start);
                    let mut frames = EventFrames::new(subscription.clone(), position, event);
                    let first = frames
                        .next()
                        .expect("a captured view has one or more frames");
                    self.frames.push_back((subscription, frames));
                    Ok(serde_json::from_slice(&first[4..]).expect("encoded view envelope"))
                });
                (id, result)
            }
            Completion::Reply {
                id,
                attachment,
                result,
            } => {
                if let Some((conversation, session)) = attachment
                    && self.is_current(&conversation, &session)
                {
                    self.interrupt(&conversation);
                }
                (id, result)
            }
            Completion::Invoked {
                id,
                conversation,
                session,
                operation,
                compression,
                result,
            } => {
                // The saved ID may be reopened before this settles; only its exact attachment may update state.
                let current = self.is_current(&conversation, &session);
                let result = result.map(|native| {
                    if compression
                        && let api::CommandResult::Submitted(request) = &native
                        && current
                    {
                        self.diagnostics
                            .entry(conversation.clone())
                            .or_default()
                            .compression_started(request);
                    }
                    let mut public = control::outcome(&conversation, &native);
                    public["operation_id"] = json!(operation);
                    public
                });
                if current {
                    if let Some(receipts) = self.receipts.get_mut(&conversation) {
                        receipts.settle(&operation, &result);
                    }
                    self.interrupt(&conversation);
                }
                (id, result)
            }
            Completion::Closed {
                id,
                conversation,
                session,
                result,
            } => {
                if self.is_current(&conversation, &session) {
                    self.closing.remove(&conversation);
                    if result.is_ok() {
                        self.sessions.remove(&conversation);
                        self.forget(&conversation);
                    } else {
                        self.sessions.get_mut(&conversation).unwrap().content =
                            Rc::new(ContentOwner::new(conversation.clone()));
                        self.interrupt(&conversation);
                    }
                }
                (id, result.map(|()| json!({"closed":true})))
            }
        }
    }
    async fn next_frame(&mut self) -> Option<Vec<u8>> {
        while let Some((_, frames)) = self.frames.front_mut() {
            if let Some(frame) = frames.next() {
                return Some(frame);
            }
            self.frames.pop_front();
        }
        let (subscription, event) = match self.next_event().await {
            Next::View(subscription, event) => (subscription, event),
            Next::Watch(conversation, event) => {
                let summary = self.summarize(conversation, event)?;
                return Some(protocol::encode(&summary).expect("bounded summary"));
            }
        };
        match event {
            Some(event) => {
                let projected = self.event(&subscription, &event)?;
                let position = event.position;
                drop(event);
                let mut frames = EventFrames::new(subscription.clone(), position, projected);
                let first = frames.next();
                self.frames.push_back((subscription, frames));
                first
            }
            None => {
                self.views.remove(&subscription);
                Some(
                    protocol::encode(
                        &json!({"subscription":subscription,"event":{"type":"closed"}}),
                    )
                    .expect("bounded view close"),
                )
            }
        }
    }

    async fn next_event(&mut self) -> Next {
        // Pending reads live in each retained stream, so cancelling this selection loses no item.
        let views = self.views.iter_mut().map(|(id, view)| {
            let id = id.clone();
            view.reader
                .next()
                .map(move |event| Next::View(id, event))
                .boxed_local()
        });
        let watches = self.watches.iter_mut().flatten().map(|(id, watch)| {
            let id = id.clone();
            watch
                .reader
                .next()
                .map(move |event| Next::Watch(id, event))
                .boxed_local()
        });
        let reads = views.chain(watches).collect::<Vec<_>>();
        // Without streams this must not spin or starve stdin.
        if reads.is_empty() {
            return futures::future::pending().await;
        }
        futures::future::select_all(reads).await.0
    }
    fn summarize(&mut self, conversation: String, event: Option<api::ViewEvent>) -> Option<Value> {
        let watches = self.watches.as_mut()?;
        let Some(event) = event else {
            watches.remove(&conversation);
            return Some(summary_event(
                json!({"type":"summary_closed","conversation_id":conversation}),
            ));
        };
        let watch = watches.get_mut(&conversation)?;
        if !watch.watched.apply(&event.item) {
            return None;
        }
        let session = self.sessions.get(&conversation).map(|owner| &owner.session);
        let summary = watch.watched.summary(|state| {
            let mut requests = projection::user_requests(state);
            if let Some(session) = session {
                attach_approvals(&mut requests, session);
            }
            requests
        })?;
        if watch.sent.as_ref() == Some(&summary) {
            return None;
        }
        watch.sent = Some(summary.clone());
        Some(summary_event(json!({"type":"summary","summary":summary})))
    }
    fn state(&mut self, state: &api::ViewState) -> Value {
        let diagnostics = self.diagnostics.entry(state.info.id.clone()).or_default();
        diagnostics.reconcile(state);
        let mut public = projection::state(state);
        if let Some(owner) = self.sessions.get(&state.info.id) {
            attach_control_details(&mut public, &owner.session);
        }
        public["usage"] = diagnostics.usage();
        public["compression"] = json!(diagnostics.compression());
        public
    }
    fn event(&mut self, subscription: &str, event: &api::ViewEvent) -> Option<Value> {
        let view = self
            .views
            .get_mut(subscription)
            .expect("selected view exists");
        let diagnostics = self
            .diagnostics
            .entry(view.conversation.clone())
            .or_default();
        let changed = diagnostics.event(event, std::time::Instant::now(), unix_ms());
        let mut projected = view.projection.event(event);
        if let Some(value) = projected.as_mut() {
            if value.get("state").is_some() {
                if let Some(owner) = self.sessions.get(&view.conversation) {
                    attach_control_details(&mut value["state"], &owner.session);
                }
                value["state"]["usage"] = diagnostics.usage();
                value["state"]["compression"] = json!(diagnostics.compression());
            }
            if changed {
                value["usage"] = diagnostics.usage();
                value["compression"] = json!(diagnostics.compression());
            }
        } else if changed {
            projected = Some(
                json!({"type":"usage","usage":diagnostics.usage(),"compression":diagnostics.compression()}),
            );
        }
        projected
    }
    fn admit_prompt<'a>(
        &mut self,
        context: &'a CallContext,
        id: protocol::RequestId,
        command: Command,
    ) -> Result<LocalBoxFuture<'a, Completion>, Error> {
        self.check_admission()?;
        let conversation = match &command {
            Command::Prompt {
                conversation_id, ..
            } => conversation_id.clone(),
            Command::Overlap(id) => id.clone(),
            _ => unreachable!("prompt admission only"),
        };
        self.interrupt(&conversation);
        let session = self.session(&conversation)?.clone();
        let route = self.owner(&conversation)?.route.clone();
        let peers: Vec<_> = self
            .sessions
            .iter()
            .filter(|(id, _)| *id != &conversation)
            .map(|(_, owner)| Rc::downgrade(&owner.session))
            .collect();
        let admission = self.prompt_admission.clone();
        Ok(async move {
            let result = async {
                // Keeps overlap checks and keyed admission ordered without blocking views or cancellation.
                let _route = route.lock().await;
                let _admission = admission.lock().await;
                // A retry can recover a receipt even after the picker moved on.
                if let Command::Prompt { submission_key, .. } = &command
                    && let Some(request_id) = session.submitted_request(context, submission_key.clone())
                        .await.map_err(native_error)?
                {
                    return Ok(json!({"conversation_id":conversation,"submission_key":submission_key,"request_id":request_id}));
                }
                let target = session.state(context).await.map_err(native_error)?;
                let overlap = async {
                    let mut overlap = Overlap::new(&target);
                    for peer in peers {
                        let Some(peer) = peer.upgrade() else { continue; };
                        let state = peer.state(context).await.map_err(|error| match error {
                            api::SessionError::Closed => Error::new("busy", "Another conversation is closing. Wait for cleanup, then retry."),
                            error => native_error(error),
                        })?;
                        overlap.include(&target.info.id, &state);
                    }
                    overlap.conversations.sort_by(|a, b| a.id.cmp(&b.id));
                    Ok::<_, Error>(overlap)
                };
                match command {
                    Command::Overlap(_) => Ok(json!(overlap.await?)),
                    Command::Prompt { submission_key, input, delivery, overlap_confirmed, expected_route, .. } => {
                        admission::check_prompt(&target, expected_route.as_ref(), delivery)?;
                        if !overlap_confirmed {
                            overlap.await?.check()?;
                        }
                        let key = Some(submission_key.clone());
                        let request_id = match delivery {
                            protocol::PromptDelivery::Start => session.prompt(context, input, api::Delivery::Start, key).await,
                            protocol::PromptDelivery::Queue => session.prompt(context, input, api::Delivery::FollowUp, key).await,
                            protocol::PromptDelivery::Steer => session.steer_prompt(context, input, key).await,
                        }.map_err(prompt_error)?;
                        Ok(json!({"conversation_id":conversation,"submission_key":submission_key,"request_id":request_id}))
                    }
                    _ => unreachable!("prompt admission only"),
                }
            }.await;
            Completion::Reply { id, attachment: Some((conversation, session)), result }
        }.boxed_local())
    }

    async fn command(&mut self, context: &CallContext, command: Command) -> Result<Value, Error> {
        if !matches!(
            command,
            Command::Ping | Command::ConnectionFormats | Command::MaintenanceStatus
        ) {
            self.check_admission()?;
        }
        Ok(match command {
            Command::Ping => json!({"protocol":1,"plugin":"studio.frontend"}),
            Command::Summaries => {
                let watches = self.watches.get_or_insert_default();
                for watch in watches.values() {
                    if let Some(summary) = watch.sent.clone() {
                        self.notifications
                            .push_back(summary_event(json!({"type":"summary","summary":summary})));
                    }
                }
                self.watch_all();
                json!({"subscription":"summaries"})
            }
            Command::ConnectionFormats => {
                use crate::connections::ApiFormat;
                json!([ApiFormat::ChatCompletions, ApiFormat::Responses])
            }
            Command::MaintenanceStatus => {
                json!({"admitted":self.maintenance_admitted,"cleanup_failed":self.cleanup_failed})
            }
            Command::PrepareRestart | Command::Shutdown => {
                let idle_only = matches!(command, Command::PrepareRestart);
                let ids = match api::drain(context, idle_only).await {
                    Ok(ids) => ids,
                    Err(api::SessionError::Busy(_)) => {
                        return Err(Error::new(
                            "busy",
                            "Whole-runtime restart refused: a hosted conversation has active, queued, question, child, tool, MCP, opening or cleanup work. Stop it explicitly and await cleanup first.",
                        ));
                    }
                    Err(api::SessionError::Failed(_)) => {
                        self.maintenance_admitted = true;
                        self.cleanup_failed = true;
                        return Err(Error::new(
                            "cleanup_failed",
                            "Native conversation cleanup is incomplete. Runtime admission is closed; do not replace this process or report clean shutdown.",
                        ));
                    }
                    Err(error) => return Err(native_error(error)),
                };
                self.maintenance_admitted = true;
                self.close_views();
                self.sessions.clear();
                self.closing.clear();
                self.diagnostics.clear();
                self.receipts.clear();
                json!({"cleanup_confirmed":true,"scope":"all_hosted_conversations","conversation_ids":ids,"runtime_cleanup":"pending_process_exit"})
            }
            Command::Skills(id) => {
                crate::inputs::skills(self.session(&id)?.skills().map_err(native_error)?)
            }
            Command::Subagents(id) => {
                json!({"subagents": self.session(&id)?.subagents().map_err(native_error)?})
            }
            Command::Answer {
                conversation_id,
                subscription,
                user_request_id,
                answers,
            } => {
                let stale = || {
                    Error::new(
                        "stale_answer",
                        "This question is no longer answerable from this view. Reconnect and check the current question and accepted history before answering.",
                    )
                };
                let view = self.views.get(&subscription).ok_or_else(stale)?;
                if view.conversation != conversation_id
                    || !view
                        .projection
                        .matches_answer(&conversation_id, &user_request_id)
                {
                    return Err(stale());
                }
                // The native handle checks cancellation, exact pending ID and answer controls atomically.
                self.session(&conversation_id)?
                    .answer(&user_request_id, &answers)
                    .map_err(|error| match error {
                        api::SessionError::NotFound(_) | api::SessionError::Closed => stale(),
                        _ => native_error(error),
                    })?;
                json!({"conversation_id":conversation_id,"subscription":subscription,"user_request_id":user_request_id,"accepted":true})
            }
            Command::Commands(id) => {
                control::catalog(&id, &self.session(&id)?.commands().map_err(native_error)?)?
            }
            Command::Receipt {
                conversation_id,
                operation_id,
            } => {
                self.session(&conversation_id)?;
                self.receipts
                    .entry(conversation_id.clone())
                    .or_default()
                    .read(&conversation_id, &operation_id)?
            }
            Command::ControlChild {
                conversation_id,
                handle,
                attempt,
                message,
            } => {
                let session = self.session(&conversation_id)?;
                let source = api::ControlSource::User;
                let control = match &message {
                    Some(text) => session.steer_child(&handle, attempt, text, source),
                    None => session.stop_child(&handle, attempt, source),
                }
                .map_err(native_error)?;
                let (control, current_attempt) = match control {
                    api::ChildControl::Accepted => ("accepted", None),
                    api::ChildControl::AttemptChanged(current) => {
                        ("attempt_changed", Some(current))
                    }
                    api::ChildControl::Terminal => ("terminal", None),
                    api::ChildControl::Finalizing => ("finalizing", None),
                };
                json!({"conversation_id":conversation_id,"handle":handle,"attempt":attempt,
                    "control":control,"current_attempt":current_attempt})
            }
            Command::Terminals(id) => {
                let terminals = self.session(&id)?.terminals().map_err(native_error)?;
                let terminals: Vec<_> = terminals.iter().map(projection::terminal).collect();
                json!({"conversation_id":id,"terminals":terminals})
            }
            Command::TerminalTail {
                conversation_id,
                launch_id,
                max_bytes,
            } => {
                let output = self
                    .session(&conversation_id)?
                    .terminal_tail(&launch_id, max_bytes)
                    .map_err(native_error)?;
                json!({"conversation_id":conversation_id,"launch_id":launch_id,"output":output})
            }
            Command::CloseView(subscription) => {
                self.views
                    .remove(&subscription)
                    .ok_or_else(Error::not_found)?;
                self.frames.retain(|(id, _)| id != &subscription);
                json!({"closed":true})
            }
            Command::Prompt { .. }
            | Command::Overlap(_)
            | Command::Invoke { .. }
            | Command::Create { .. }
            | Command::Open(..)
            | Command::State(_)
            | Command::View(_)
            | Command::ReadEntries { .. }
            | Command::OpenPublicEntry { .. }
            | Command::ReadPublicEntry { .. }
            | Command::ClosePublicEntry { .. }
            | Command::Cancel { .. }
            | Command::StopTerminal { .. }
            | Command::Withdraw { .. }
            | Command::ChildDetail { .. }
            | Command::Files { .. }
            | Command::Close(_)
            | Command::Configure { .. }
            | Command::ChangeGoal { .. }
            | Command::DecidePlan { .. }
            | Command::Models(_)
            | Command::RefreshModels(_)
            | Command::Project(_)
            | Command::SyncProviders(_)
            | Command::Catalog(_)
            | Command::List { .. }
            | Command::Delete(_) => {
                unreachable!("long-lived operations are retained by Runtime::start")
            }
        })
    }
    async fn read_entries(
        context: &CallContext,
        session: &api::Session,
        selection: api::EntrySelection,
    ) -> Result<Value, Error> {
        let mut page = session
            .read_entries(context, selection.clone())
            .await
            .map_err(native_error)?;
        let mut public = projection::EntryPage::new(&page, &selection);
        if !matches!(selection.anchor, api::EntryAnchor::After(_)) {
            page.entries.reverse();
        }
        for item in page.entries {
            match item {
                api::PageEntry::Entry(entry) => {
                    let native_bytes = serde_json::to_vec(&entry).unwrap().len() as u64;
                    let rows = projection::entry(&entry);
                    if !public.push(entry.id, rows, native_bytes)? {
                        break;
                    }
                }
                api::PageEntry::Oversized(header) => {
                    let native_bytes = serde_json::to_vec(&header).unwrap().len() as u64;
                    if !public.reference(header.id, native_bytes)? {
                        break;
                    }
                }
            }
        }
        Ok(public.finish())
    }

    fn close_views(&mut self) {
        self.views.clear();
        self.watches = None;
        self.frames.clear();
        for owner in self.sessions.values() {
            self.public_entries.close(&owner.content);
        }
    }

    async fn close_all(&mut self, context: &CallContext) -> Result<(), String> {
        self.close_views();
        let mut failed = self.public_entries.shutdown().await.is_err();
        for (_, owner) in self.sessions.drain() {
            // Attempt every owner even if one native close reports failure.
            if owner.session.close(context).await.is_err() {
                failed = true;
            }
        }
        if failed {
            Err("conversation close failed; host recovery remains awaited".into())
        } else {
            Ok(())
        }
    }
}

impl Frontend for StudioFrontend {
    async fn run(&self, context: &CallContext) -> Result<(), String> {
        let (input, input_done) = wasip3::cli::stdin::read_via_stream();
        // Dropping a WASI StreamRead can lose consumed bytes, so the read stays in this stream.
        let mut chunks = futures::stream::unfold(input, |mut input| async move {
            let chunk = input.read(Vec::with_capacity(8192)).await;
            Some((chunk, input))
        })
        .boxed_local();
        let (mut output, bytes) = wasip3::wit_stream::new();
        let output_done = wasip3::cli::stdout::write_via_stream(bytes);
        let mut runtime = Runtime::default();
        let mut pending = FuturesUnordered::<LocalBoxFuture<'_, Completion>>::new();
        let mut decoder = protocol::Decoder::default();
        // Retain the timer across selections so a busy stream cannot defer idle maintenance.
        let mut tick = wasip3::clocks::monotonic_clock::wait_for(1_000_000_000).boxed_local();
        let mut eof = false;
        let result = async {
            loop {
                let frame = if let Some(notification) = runtime.notifications.pop_front() {
                    Some(protocol::encode(&notification).expect("bounded view invalidation"))
                } else if let Some(Some(completed)) = pending.next().now_or_never() {
                    // Poll retained invocations even during a burst of buffered input.
                    let (id, result) = runtime.completed(completed);
                    Some(response(id, result))
                } else if let Some(body) = decoder.take()? {
                    let request = Request::decode(&body)?;
                    drop(body);
                    let (id, result) = match request.command() {
                        Ok((id, command)) => match runtime.start(context, pending.len(), id, command) {
                            Ok(Ok(future)) => {
                                pending.push(future);
                                continue;
                            }
                            Ok(Err(error)) => (id, Err(error)),
                            Err(command) => (id, runtime.command(context, command).boxed_local().await),
                        },
                        Err((id, error)) => (id, Err(error)),
                    };
                    Some(response(id, result))
                } else if eof {
                    decoder.finish()?;
                    return Ok(());
                } else {
                    futures::select_biased! {
                        completed = next_pending(&mut pending).fuse() => {
                            let (id, result) = runtime.completed(completed);
                            Some(response(id, result))
                        },
                        chunk = chunks.next().fuse() => {
                            let chunk = chunk.expect("retained stdin stream always yields a read result");
                            eof = matches!(chunk.0, mimir_plugin_sdk::wit_bindgen::StreamResult::Dropped);
                            decoder.push(&chunk.1)?;
                            None
                        },
                        () = tick.as_mut().fuse() => {
                            runtime.maintain(context).boxed_local().await;
                            tick = wasip3::clocks::monotonic_clock::wait_for(1_000_000_000).boxed_local();
                            None
                        },
                        frame = runtime.next_frame().boxed_local().fuse() => frame,
                    }
                };
                if let Some(frame) = frame
                    && !output.write_all(frame).await.is_empty()
                {
                    return Err("frontend output closed".to_string());
                }
            }
        }
        .await;
        // Close cancels command work; poll retained invocations alongside until both settle.
        drop(chunks);
        let (cleanup, opened_cleanup) =
            futures::join!(runtime.close_all(context).boxed_local(), async {
                let mut failed = false;
                while let Some(completed) = pending.next().await {
                    if let Completion::Opened {
                        result: Ok((session, _)),
                        ..
                    } = completed
                    {
                        failed |= session.close(context).await.is_err();
                    }
                }
                if failed {
                    Err("pending conversation close failed".to_string())
                } else {
                    Ok(())
                }
            });
        let cleanup = cleanup.and(opened_cleanup);
        let cleanup = if runtime.cleanup_failed {
            Err("native maintenance cleanup failed; shutdown was not clean".into())
        } else {
            cleanup
        };
        drop(output);
        let flushed = output_done
            .await
            .map_err(|_| "frontend stdout failed".to_string());
        // On protocol errors, return without awaiting stdin: host recovery cancels pending reads.
        if eof {
            input_done
                .await
                .map_err(|_| "frontend stdin failed".to_string())?;
        }
        result.and(cleanup).and(flushed)
    }
}

mimir_plugin_sdk::export!(StudioFrontend, frontend);
