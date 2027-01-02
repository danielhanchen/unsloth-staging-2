// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_plugin_sdk::raw::session_control as api;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::{self, Write};

pub const MAX_FRAME: usize = 32 * 1024 * 1024;
pub const MAX_ID: usize = 128;
pub const MAX_PATH: usize = 16 * 1024;
pub const MAX_SESSIONS: usize = 32;
pub const MAX_VIEWS: usize = 64;
/// 2^53 - 1, used to size worst-case response envelopes.
pub const MAX_REQUEST_ID: u64 = 9_007_199_254_740_991;
const MAX_GOAL_CRITERIA: usize = 64;
pub type RequestId = u64;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub id: RequestId,
    pub method: String,
    #[serde(default = "empty_params")]
    pub params: Value,
}

fn empty_params() -> Value {
    json!({})
}

#[derive(Clone, Debug, Serialize)]
pub struct Error {
    pub code: &'static str,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overlap: Option<crate::admission::Overlap>,
}

impl Error {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            overlap: None,
        }
    }
    pub fn invalid() -> Self {
        Self::new("invalid", "Invalid request.")
    }
    pub fn limit() -> Self {
        Self::new("limit", "Frontend resource or response limit exceeded.")
    }
    pub fn not_found() -> Self {
        Self::new("not_found", "Conversation or view is not open.")
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfigurationChange {
    pub provider: Option<String>,
    pub model: Option<String>,
    pub reasoning: Option<String>,
    pub preserve_thinking: Option<bool>,
    pub mode: Option<Mode>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Build,
    Plan,
}

pub enum Command {
    Ping,
    ConnectionFormats,
    Summaries,
    SyncProviders(crate::connections::Snapshot),
    PrepareRestart,
    Shutdown,
    MaintenanceStatus,
    Catalog(String),
    Project(crate::project_files::Operation),
    Models(String),
    RefreshModels(String),
    Create {
        cwd: String,
        configuration: ConfigurationChange,
        summary: api::SummaryDefault,
    },
    List {
        cwd: Option<String>,
        cursor: Option<String>,
    },
    Open(String, api::SummaryDefault),
    State(String),
    DecidePlan {
        expected_route: Option<ExpectedRoute>,
        conversation_id: String,
        plan_id: String,
        plan_fingerprint: String,
        plan_status: api::PlanStatus,
        decision: api::PlanDecision,
    },
    Commands(String),
    Invoke {
        conversation_id: String,
        operation_id: String,
        name: String,
        tail: String,
    },
    Receipt {
        conversation_id: String,
        operation_id: String,
    },
    Configure {
        conversation_id: String,
        configuration: ConfigurationChange,
    },
    Overlap(String),
    Skills(String),
    Files {
        conversation_id: String,
        query: String,
        max_results: u32,
    },
    Subagents(String),
    View(String),
    CloseView(String),
    Close(String),
    Delete(String),
    Prompt {
        conversation_id: String,
        submission_key: String,
        input: mimir_plugin_sdk::raw::input::Input,
        expected_route: Option<ExpectedRoute>,
        delivery: PromptDelivery,
        overlap_confirmed: bool,
    },
    Withdraw {
        conversation_id: String,
        request_id: String,
    },
    Cancel {
        conversation_id: String,
        request_id: String,
    },
    ChangeGoal {
        expected_route: Option<ExpectedRoute>,
        conversation_id: String,
        revision: String,
        change: api::GoalChange,
    },
    Answer {
        conversation_id: String,
        subscription: String,
        user_request_id: String,
        answers: Vec<api::Answer>,
    },
    ReadEntries {
        conversation_id: String,
        selection: api::EntrySelection,
    },
    OpenPublicEntry {
        conversation_id: String,
        transfer_id: String,
        cut: api::JournalCut,
        entry_id: String,
    },
    ReadPublicEntry {
        conversation_id: String,
        transfer_id: String,
        max_bytes: u32,
    },
    ClosePublicEntry {
        conversation_id: String,
        transfer_id: String,
    },
    ChildDetail {
        conversation_id: String,
        handle: String,
        attempt: u32,
    },
    /// Stops the attempt, or messages it as the user when `message` is set.
    ControlChild {
        conversation_id: String,
        handle: String,
        attempt: u32,
        message: Option<String>,
    },
    Terminals(String),
    TerminalTail {
        conversation_id: String,
        launch_id: String,
        max_bytes: u32,
    },
    StopTerminal {
        conversation_id: String,
        launch_id: String,
    },
}

// A command may contain raw configuration secrets. Never derive field Debug.
impl std::fmt::Debug for Command {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Command(<redacted>)")
    }
}
impl std::fmt::Debug for Request {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Request")
            .field("id", &self.id)
            .field("method", &self.method)
            .finish_non_exhaustive()
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Empty {}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Folder {
    cwd: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Create {
    cwd: String,
    #[serde(default)]
    configuration: ConfigurationChange,
    summary_model: Option<SummaryTarget>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Open {
    conversation_id: String,
    summary_model: Option<SummaryTarget>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SummaryTarget {
    provider: String,
    model: String,
    thinking_effort: Option<String>,
}
fn summary_default(target: Option<SummaryTarget>) -> Result<api::SummaryDefault, Error> {
    let Some(target) = target else {
        return Ok(api::SummaryDefault::Active);
    };
    bounded(&target.provider, 1024)?;
    bounded(&target.model, 1024)?;
    if let Some(effort) = &target.thinking_effort {
        bounded(effort, 16)?;
    }
    Ok(api::SummaryDefault::Target(api::SummaryTarget {
        provider: target.provider,
        model: target.model,
        thinking_effort: target.thinking_effort,
    }))
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct List {
    cwd: Option<String>,
    cursor: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Conversation {
    conversation_id: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DecidePlan {
    expected_route: Option<ExpectedRoute>,
    conversation_id: String,
    plan_id: String,
    revision: String,
    decision: api::PlanDecision,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Configure {
    conversation_id: String,
    configuration: ConfigurationChange,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Subscription {
    subscription: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeCommand {
    conversation_id: String,
    operation_id: String,
    name: String,
    #[serde(default)]
    tail: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CommandReceipt {
    conversation_id: String,
    operation_id: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Files {
    conversation_id: String,
    #[serde(default)]
    query: String,
    #[serde(default = "file_limit")]
    max_results: u32,
}
fn file_limit() -> u32 {
    40
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PromptDelivery {
    #[default]
    Start,
    Queue,
    Steer,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpectedRoute {
    pub provider: String,
    pub model: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Prompt {
    expected_route: Option<ExpectedRoute>,
    #[serde(default)]
    delivery: PromptDelivery,
    conversation_id: String,
    submission_key: String,
    text: String,
    #[serde(default)]
    overlap_confirmed: bool,
    #[serde(default)]
    skill_mentions: Vec<crate::inputs::SkillMention>,
    #[serde(default)]
    subagent_mentions: Vec<crate::inputs::SubagentMention>,
    #[serde(default)]
    file_mentions: Vec<crate::inputs::FileMention>,
    #[serde(default)]
    images: Vec<crate::inputs::Image>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cancel {
    conversation_id: String,
    request_id: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChangeGoal {
    expected_route: Option<ExpectedRoute>,
    conversation_id: String,
    revision: String,
    action: api::GoalAction,
    objective: Option<String>,
    done_when: Option<Vec<String>>,
    max_rounds: Option<u32>,
    guidance: Option<GoalGuidance>,
}
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum GoalGuidance {
    AcceptAlternative,
    Text { text: String },
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Answer {
    conversation_id: String,
    subscription: String,
    user_request_id: String,
    answers: Vec<QuestionAnswer>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QuestionAnswer {
    question_id: String,
    selected_options: Vec<String>,
    freeform_text: Option<String>,
    #[serde(default)]
    none_of_above: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cut {
    journal: api::JournalRef,
    leaf: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChildDetail {
    conversation_id: String,
    handle: String,
    attempt: u32,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Terminal {
    conversation_id: String,
    launch_id: String,
    max_bytes: Option<u32>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MessageChild {
    conversation_id: String,
    handle: String,
    attempt: u32,
    text: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadEntries {
    conversation_id: String,
    cut: Cut,
    anchor: Option<api::EntryAnchor>,
    max_entries: Option<u32>,
    max_bytes: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OpenPublicEntry {
    conversation_id: String,
    transfer_id: String,
    cut: Cut,
    entry_id: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadPublicEntry {
    conversation_id: String,
    transfer_id: String,
    max_bytes: Option<u32>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ClosePublicEntry {
    conversation_id: String,
    transfer_id: String,
}

fn bounded(value: &str, max: usize) -> Result<(), Error> {
    if value.is_empty() || value.len() > max || value.contains('\0') {
        Err(Error::invalid())
    } else {
        Ok(())
    }
}

#[inline(never)]
fn decode<T: serde::de::DeserializeOwned>(value: Value) -> Result<T, Error> {
    serde_json::from_value(value).map_err(|_| Error::invalid())
}

fn empty(params: Value) -> Result<(), Error> {
    decode::<Empty>(params).map(drop)
}

fn conversation(params: Value) -> Result<String, Error> {
    let params: Conversation = decode(params)?;
    bounded(&params.conversation_id, MAX_ID)?;
    Ok(params.conversation_id)
}

fn configuration(change: &ConfigurationChange) -> Result<(), Error> {
    for field in [&change.provider, &change.model, &change.reasoning]
        .into_iter()
        .flatten()
    {
        bounded(field, 1024)?;
    }
    Ok(())
}

fn cut(cut: Cut) -> Result<api::JournalCut, Error> {
    if let api::JournalRef::Child(handle) = &cut.journal {
        bounded(handle, MAX_ID)?;
    }
    if let Some(leaf) = &cut.leaf {
        bounded(leaf, MAX_ID)?;
    }
    Ok(api::JournalCut {
        journal: cut.journal,
        leaf: cut.leaf,
    })
}

fn create(params: Value) -> Result<Command, Error> {
    let params: Create = decode(params)?;
    bounded(&params.cwd, MAX_PATH)?;
    configuration(&params.configuration)?;
    Ok(Command::Create {
        cwd: params.cwd,
        configuration: params.configuration,
        summary: summary_default(params.summary_model)?,
    })
}

fn list(params: Value) -> Result<Command, Error> {
    let params: List = decode(params)?;
    for value in [&params.cwd, &params.cursor].into_iter().flatten() {
        bounded(value, MAX_PATH)?;
    }
    Ok(Command::List {
        cwd: params.cwd,
        cursor: params.cursor,
    })
}

fn configure(params: Value) -> Result<Command, Error> {
    let params: Configure = decode(params)?;
    bounded(&params.conversation_id, MAX_ID)?;
    configuration(&params.configuration)?;
    Ok(Command::Configure {
        conversation_id: params.conversation_id,
        configuration: params.configuration,
    })
}

fn invoke(params: Value) -> Result<Command, Error> {
    let params: NativeCommand = decode(params)?;
    bounded(&params.conversation_id, MAX_ID)?;
    bounded(&params.operation_id, MAX_ID)?;
    bounded(&params.name, 256)?;
    if params.name.starts_with('/')
        || params.name.contains(char::is_whitespace)
        || params.tail.len() > 16 * 1024
        || params.tail.contains('\0')
    {
        return Err(Error::invalid());
    }
    Ok(Command::Invoke {
        conversation_id: params.conversation_id,
        operation_id: params.operation_id,
        name: params.name,
        tail: params.tail,
    })
}

fn receipt(params: Value) -> Result<Command, Error> {
    let params: CommandReceipt = decode(params)?;
    bounded(&params.conversation_id, MAX_ID)?;
    bounded(&params.operation_id, MAX_ID)?;
    Ok(Command::Receipt {
        conversation_id: params.conversation_id,
        operation_id: params.operation_id,
    })
}

fn files(params: Value) -> Result<Command, Error> {
    let params: Files = decode(params)?;
    bounded(&params.conversation_id, MAX_ID)?;
    if params.query.len() > 1024
        || params.query.chars().any(char::is_control)
        || !(1..=40).contains(&params.max_results)
    {
        return Err(Error::invalid());
    }
    Ok(Command::Files {
        conversation_id: params.conversation_id,
        query: params.query,
        max_results: params.max_results,
    })
}

fn change_goal(params: Value) -> Result<Command, Error> {
    use api::{GoalAction, GoalChange, GoalTerms};
    let params: ChangeGoal = decode(params)?;
    bounded(&params.conversation_id, MAX_ID)?;
    bounded(&params.revision, MAX_ID)?;
    if let Some(objective) = &params.objective {
        bounded(objective, 64 * 1024)?;
        if objective.trim().is_empty() {
            return Err(Error::invalid());
        }
    }
    if params.done_when.as_ref().is_some_and(|done_when| {
        done_when.len() > MAX_GOAL_CRITERIA
            || done_when.iter().any(|criterion| {
                criterion.trim().is_empty() || bounded(criterion, 4 * 1024).is_err()
            })
    }) || params.max_rounds == Some(0)
    {
        return Err(Error::invalid());
    }
    if let Some(GoalGuidance::Text { text }) = &params.guidance {
        bounded(text, 64 * 1024)?;
        if text.trim().is_empty() {
            return Err(Error::invalid());
        }
    }
    let sets_terms = params.done_when.is_some() || params.max_rounds.is_some();
    let guidance = params.guidance.map(|guidance| match guidance {
        GoalGuidance::AcceptAlternative => api::GoalGuidance::AcceptAlternative,
        GoalGuidance::Text { text } => api::GoalGuidance::Text(text),
    });
    let terms = |objective| GoalTerms {
        objective,
        done_when: params.done_when.unwrap_or_default(),
        max_rounds: params.max_rounds,
    };
    let change = match (params.action, params.objective, guidance) {
        (GoalAction::Start, Some(objective), None) => GoalChange::Start(terms(objective)),
        (GoalAction::Edit, Some(objective), None) => GoalChange::Edit(terms(objective)),
        (GoalAction::Pause, None, None) if !sets_terms => GoalChange::Pause,
        (GoalAction::Resume, None, guidance) if !sets_terms => GoalChange::Resume(guidance),
        (GoalAction::Clear, None, None) if !sets_terms => GoalChange::Clear,
        _ => return Err(Error::invalid()),
    };
    Ok(Command::ChangeGoal {
        expected_route: checked_route(params.expected_route)?,
        conversation_id: params.conversation_id,
        revision: params.revision,
        change,
    })
}

fn checked_route(route: Option<ExpectedRoute>) -> Result<Option<ExpectedRoute>, Error> {
    if let Some(route) = &route {
        bounded(&route.provider, 1024)?;
        bounded(&route.model, 1024)?;
    }
    Ok(route)
}

fn prompt(params: Value) -> Result<Command, Error> {
    let params: Prompt = decode(params)?;
    bounded(&params.conversation_id, MAX_ID)?;
    bounded(&params.submission_key, MAX_ID)?;
    bounded(&params.text, 64 * 1024)?;
    if params.text.trim().is_empty() {
        return Err(Error::invalid());
    }
    if params.text.trim_start().starts_with('/') {
        return Err(Error::new(
            "command_required",
            "Slash commands must use native command dispatch, not model prompts.",
        ));
    }
    Ok(Command::Prompt {
        conversation_id: params.conversation_id,
        submission_key: params.submission_key,
        overlap_confirmed: params.overlap_confirmed,
        delivery: params.delivery,
        expected_route: checked_route(params.expected_route)?,
        input: crate::inputs::native_input(
            params.text,
            params.skill_mentions,
            params.subagent_mentions,
            params.images,
            params.file_mentions,
        )?,
    })
}

fn request_target(params: Value) -> Result<Cancel, Error> {
    let params: Cancel = decode(params)?;
    bounded(&params.conversation_id, MAX_ID)?;
    bounded(&params.request_id, MAX_ID)?;
    Ok(params)
}

fn withdraw(params: Value) -> Result<Command, Error> {
    let params = request_target(params)?;
    Ok(Command::Withdraw {
        conversation_id: params.conversation_id,
        request_id: params.request_id,
    })
}

fn cancel(params: Value) -> Result<Command, Error> {
    let params = request_target(params)?;
    Ok(Command::Cancel {
        conversation_id: params.conversation_id,
        request_id: params.request_id,
    })
}

fn decide_plan(params: Value) -> Result<Command, Error> {
    let params: DecidePlan = decode(params)?;
    bounded(&params.conversation_id, MAX_ID)?;
    bounded(&params.plan_id, MAX_ID)?;
    bounded(&params.revision, MAX_ID)?;
    let (status, fingerprint) = params.revision.split_once(':').ok_or_else(Error::invalid)?;
    let plan_status = decode(json!(status))?;
    if fingerprint.len() != 64
        || !fingerprint
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err(Error::invalid());
    }
    Ok(Command::DecidePlan {
        expected_route: checked_route(params.expected_route)?,
        conversation_id: params.conversation_id,
        plan_id: params.plan_id,
        plan_fingerprint: fingerprint.to_string(),
        plan_status,
        decision: params.decision,
    })
}

fn answer(params: Value) -> Result<Command, Error> {
    let params: Answer = decode(params)?;
    for identity in [
        &params.conversation_id,
        &params.subscription,
        &params.user_request_id,
    ] {
        bounded(identity, MAX_ID)?;
    }
    if !(1..=3).contains(&params.answers.len()) {
        return Err(Error::invalid());
    }
    let mut answers = Vec::new();
    for answer in params.answers {
        if answer.selected_options.len() > 4 {
            return Err(Error::invalid());
        }
        // Question IDs, labels and freeform text have no limit below the frame size; native validates the controls.
        answers.push(api::Answer {
            question_id: answer.question_id,
            selected_options: answer.selected_options,
            freeform_text: answer.freeform_text,
            none_of_above: answer.none_of_above,
        });
    }
    Ok(Command::Answer {
        conversation_id: params.conversation_id,
        subscription: params.subscription,
        user_request_id: params.user_request_id,
        answers,
    })
}

fn open_public_entry(params: Value) -> Result<Command, Error> {
    let params: OpenPublicEntry = decode(params)?;
    for value in [
        &params.conversation_id,
        &params.transfer_id,
        &params.entry_id,
    ] {
        bounded(value, MAX_ID)?;
    }
    Ok(Command::OpenPublicEntry {
        conversation_id: params.conversation_id,
        transfer_id: params.transfer_id,
        cut: cut(params.cut)?,
        entry_id: params.entry_id,
    })
}

fn read_public_entry(params: Value) -> Result<Command, Error> {
    let params: ReadPublicEntry = decode(params)?;
    bounded(&params.conversation_id, MAX_ID)?;
    bounded(&params.transfer_id, MAX_ID)?;
    let max_bytes = params.max_bytes.unwrap_or(65536);
    if !(1024..=262144).contains(&max_bytes) {
        return Err(Error::invalid());
    }
    Ok(Command::ReadPublicEntry {
        conversation_id: params.conversation_id,
        transfer_id: params.transfer_id,
        max_bytes,
    })
}

fn close_public_entry(params: Value) -> Result<Command, Error> {
    let params: ClosePublicEntry = decode(params)?;
    bounded(&params.conversation_id, MAX_ID)?;
    bounded(&params.transfer_id, MAX_ID)?;
    Ok(Command::ClosePublicEntry {
        conversation_id: params.conversation_id,
        transfer_id: params.transfer_id,
    })
}

fn read_entries(params: Value) -> Result<Command, Error> {
    let params: ReadEntries = decode(params)?;
    bounded(&params.conversation_id, MAX_ID)?;
    let cut = cut(params.cut)?;
    let anchor = params.anchor.unwrap_or(api::EntryAnchor::Latest);
    if let api::EntryAnchor::Before(id) | api::EntryAnchor::After(id) = &anchor {
        bounded(id, MAX_ID)?;
    }
    let max_entries = params.max_entries.unwrap_or(32);
    let max_bytes = params.max_bytes.unwrap_or(128 * 1024);
    if !(1..=128).contains(&max_entries) || !(1024..=256 * 1024).contains(&max_bytes) {
        return Err(Error::invalid());
    }
    Ok(Command::ReadEntries {
        conversation_id: params.conversation_id,
        selection: api::EntrySelection {
            cut,
            anchor,
            max_entries,
            max_bytes,
        },
    })
}

fn child_target(conversation_id: &str, handle: &str, attempt: u32) -> Result<(), Error> {
    bounded(conversation_id, MAX_ID)?;
    bounded(handle, MAX_ID)?;
    if attempt == 0 {
        return Err(Error::invalid());
    }
    Ok(())
}

fn child_detail(params: Value) -> Result<Command, Error> {
    let params: ChildDetail = decode(params)?;
    child_target(&params.conversation_id, &params.handle, params.attempt)?;
    Ok(Command::ChildDetail {
        conversation_id: params.conversation_id,
        handle: params.handle,
        attempt: params.attempt,
    })
}

fn message_child(params: Value) -> Result<Command, Error> {
    let params: MessageChild = decode(params)?;
    child_target(&params.conversation_id, &params.handle, params.attempt)?;
    bounded(&params.text, 64 * 1024)?;
    if params.text.trim().is_empty() {
        return Err(Error::invalid());
    }
    Ok(Command::ControlChild {
        conversation_id: params.conversation_id,
        handle: params.handle,
        attempt: params.attempt,
        message: Some(params.text),
    })
}

fn stop_child(params: Value) -> Result<Command, Error> {
    let params: ChildDetail = decode(params)?;
    child_target(&params.conversation_id, &params.handle, params.attempt)?;
    Ok(Command::ControlChild {
        conversation_id: params.conversation_id,
        handle: params.handle,
        attempt: params.attempt,
        message: None,
    })
}

fn terminal(params: Value, tail: bool) -> Result<Command, Error> {
    let params: Terminal = decode(params)?;
    bounded(&params.conversation_id, MAX_ID)?;
    bounded(&params.launch_id, MAX_ID)?;
    Ok(if tail {
        let max_bytes = params.max_bytes.unwrap_or(4096);
        if !(1..=4096).contains(&max_bytes) {
            return Err(Error::invalid());
        }
        Command::TerminalTail {
            conversation_id: params.conversation_id,
            launch_id: params.launch_id,
            max_bytes,
        }
    } else {
        if params.max_bytes.is_some() {
            return Err(Error::invalid());
        }
        Command::StopTerminal {
            conversation_id: params.conversation_id,
            launch_id: params.launch_id,
        }
    })
}

fn close_view(params: Value) -> Result<Command, Error> {
    let params: Subscription = decode(params)?;
    bounded(&params.subscription, MAX_ID)?;
    Ok(Command::CloseView(params.subscription))
}

type Parse = fn(Value) -> Result<Command, Error>;

/// Each parser is its own small function so no single function instantiates every params decoder.
const METHODS: &[(&str, Parse)] = &[
    ("ping", |p| empty(p).map(|()| Command::Ping)),
    ("maintenance_status", |p| {
        empty(p).map(|()| Command::MaintenanceStatus)
    }),
    ("prepare_restart", |p| {
        empty(p).map(|()| Command::PrepareRestart)
    }),
    ("shutdown", |p| empty(p).map(|()| Command::Shutdown)),
    ("connection_formats", |p| {
        empty(p).map(|()| Command::ConnectionFormats)
    }),
    ("summaries", |p| empty(p).map(|()| Command::Summaries)),
    ("sync_providers", |p| {
        crate::connections::parse(p).map(Command::SyncProviders)
    }),
    ("catalog", |p| {
        let p: Folder = decode(p)?;
        bounded(&p.cwd, MAX_PATH)?;
        Ok(Command::Catalog(p.cwd))
    }),
    ("project_directory", |p| {
        crate::project_files::directory_request(p).map(Command::Project)
    }),
    ("project_search", |p| {
        crate::project_files::search_request(p).map(Command::Project)
    }),
    ("project_file", |p| {
        crate::project_files::file_request(p).map(Command::Project)
    }),
    ("create", create),
    ("list", list),
    ("open", |p| {
        let params: Open = decode(p)?;
        bounded(&params.conversation_id, MAX_ID)?;
        Ok(Command::Open(
            params.conversation_id,
            summary_default(params.summary_model)?,
        ))
    }),
    ("state", |p| conversation(p).map(Command::State)),
    ("overlap", |p| conversation(p).map(Command::Overlap)),
    ("skills", |p| conversation(p).map(Command::Skills)),
    ("subagents", |p| conversation(p).map(Command::Subagents)),
    ("view", |p| conversation(p).map(Command::View)),
    ("close", |p| conversation(p).map(Command::Close)),
    ("delete", |p| conversation(p).map(Command::Delete)),
    ("commands", |p| conversation(p).map(Command::Commands)),
    ("models", |p| conversation(p).map(Command::Models)),
    ("models.refresh", |p| {
        conversation(p).map(Command::RefreshModels)
    }),
    ("command", invoke),
    ("command_receipt", receipt),
    ("files", files),
    ("change_goal", change_goal),
    ("configure", configure),
    ("prompt", prompt),
    ("withdraw", withdraw),
    ("cancel", cancel),
    ("decide_plan", decide_plan),
    ("answer", answer),
    ("open_public_entry", open_public_entry),
    ("read_public_entry", read_public_entry),
    ("close_public_entry", close_public_entry),
    ("read_entries", read_entries),
    ("child_detail", child_detail),
    ("message_child", message_child),
    ("stop_child", stop_child),
    ("terminals", |p| conversation(p).map(Command::Terminals)),
    ("terminal_tail", |p| terminal(p, true)),
    ("stop_terminal", |p| terminal(p, false)),
    ("close_view", close_view),
];

impl Request {
    pub fn decode(body: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(body).map_err(|_| "invalid frontend JSON request".to_string())
    }
    pub fn command(self) -> Result<(RequestId, Command), (RequestId, Error)> {
        let id = self.id;
        let parse = METHODS
            .iter()
            .find(|(method, _)| *method == self.method)
            .map(|(_, parse)| parse);
        match parse {
            Some(parse) if id <= MAX_REQUEST_ID => parse(self.params),
            _ => Err(Error::invalid()),
        }
        .map(|command| (id, command))
        .map_err(|error| (id, error))
    }
}

/// Holds at most one maximum frame plus a single native read chunk.
#[derive(Default)]
pub struct Decoder {
    bytes: Vec<u8>,
}
impl Decoder {
    pub fn push(&mut self, chunk: &[u8]) -> Result<(), String> {
        if self.bytes.len().saturating_add(chunk.len()) > MAX_FRAME + 4 + 8192 {
            return Err("frontend input buffer exceeded its bound".into());
        }
        self.bytes.extend_from_slice(chunk);
        Ok(())
    }
    pub fn take(&mut self) -> Result<Option<Vec<u8>>, String> {
        if self.bytes.len() < 4 {
            return Ok(None);
        }
        let len =
            u32::from_be_bytes(self.bytes[..4].try_into().expect("four-byte header")) as usize;
        if len == 0 || len > MAX_FRAME {
            return Err("invalid frontend frame length".into());
        }
        if self.bytes.len() < 4 + len {
            return Ok(None);
        }
        let body = self.bytes[4..4 + len].to_vec();
        self.bytes.drain(..4 + len);
        Ok(Some(body))
    }
    pub fn finish(&self) -> Result<(), String> {
        if self.bytes.is_empty() {
            Ok(())
        } else {
            Err("incomplete frontend frame at EOF".into())
        }
    }
}

struct BoundedWriter(Vec<u8>);
impl Write for BoundedWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.0.len().saturating_add(bytes.len()) > MAX_FRAME {
            return Err(io::Error::other("frontend response exceeded frame bound"));
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>, Error> {
    let mut writer = BoundedWriter(Vec::new());
    serde_json::to_writer(&mut writer, value).map_err(|_| Error::limit())?;
    let mut frame = (writer.0.len() as u32).to_be_bytes().to_vec();
    frame.extend(writer.0);
    Ok(frame)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_and_multiple_frames_round_trip() {
        let first = encode(&json!({"id":1,"method":"ping","params":{}})).unwrap();
        let second = encode(&json!({"id":2,"method":"list","params":{}})).unwrap();
        let mut decoder = Decoder::default();
        decoder.push(&first[..2]).unwrap();
        assert!(decoder.take().unwrap().is_none());
        decoder.push(&first[2..]).unwrap();
        decoder.push(&second).unwrap();
        let request = Request::decode(&decoder.take().unwrap().unwrap()).unwrap();
        assert!(matches!(request.command().unwrap().1, Command::Ping));
        let request = Request::decode(&decoder.take().unwrap().unwrap()).unwrap();
        assert!(matches!(request.command().unwrap().1, Command::List { .. }));
        assert!(decoder.take().unwrap().is_none());
        decoder.finish().unwrap();
    }

    #[test]
    fn invalid_lengths_and_partial_eof_fail() {
        for len in [0, (MAX_FRAME + 1) as u32, u32::MAX] {
            let mut decoder = Decoder::default();
            decoder.push(&len.to_be_bytes()).unwrap();
            assert!(decoder.take().is_err());
        }
        for bytes in [&[0, 0][..], &[0, 0, 0, 2, b'{'][..]] {
            let mut decoder = Decoder::default();
            decoder.push(bytes).unwrap();
            assert!(decoder.finish().is_err());
        }
    }
    #[test]
    fn only_public_methods_and_exact_fields_are_accepted() {
        for value in [
            json!({"id":1,"method":"prompt","params":{"input":"secret"}}),
            json!({"id":1,"method":"prompt","params":{"conversation_id":"c","submission_key":"k","text":"  "}}),
            json!({"id":1,"method":"prompt","params":{"conversation_id":"c","submission_key":"k","text":"x".repeat(65537)}}),
            json!({"id":1,"method":"cancel","params":{"conversation_id":"c","request_id":"r","cancel_all":true}}),
            json!({"id":1,"method":"read_entries","params":{"conversation_id":"c","cut":{"journal":"child","leaf":null}}}),
            json!({"id":1,"method":"read_entries","params":{"conversation_id":"c","cut":{"journal":"root","leaf":null},"max_entries":129}}),
            json!({"id":1,"method":"read_entries","params":{"conversation_id":"c","cut":{"journal":"root","leaf":null},"max_bytes":262145}}),
            json!({"id":1,"method":"read_entries","params":{"conversation_id":"c","cut":{"journal":"root","leaf":null,"private":true}}}),
            json!({"id":1,"method":"create","params":{"cwd":"/p","trust":true}}),
            json!({"id":1,"method":"create","params":{"cwd":"/p","configuration":{"api_key":"secret"}}}),
            json!({"id":1,"method":"configure","params":{"conversation_id":"c","configuration":{"api_key":"secret"}}}),
            json!({"id":1,"method":"models.refresh","params":{"conversation_id":"c","cwd":"/other"}}),
            json!({"id":1,"method":"models.refresh","params":{"conversation_id":"c","api_key":"secret"}}),
            json!({"id":1,"method":"models","params":{"conversation_id":""}}),
            json!({"id":1,"method":"configure","params":{"conversation_id":"c","configuration":{"model":""}}}),
            json!({"id":1,"method":"configure","params":{"conversation_id":"c","configuration":{"model":"x".repeat(1025)}}}),
            json!({"id":1,"method":"configure","params":{"conversation_id":"c","configuration":{"mode":"fast"}}}),
            json!({"id":1,"method":"prompt","params":{"conversation_id":"c","submission_key":"k","text":"x","configuration":{"model":"snapshot"}}}),
            json!({"id":MAX_REQUEST_ID + 1,"method":"ping","params":{}}),
            json!({"id":1,"method":"state","params":{"conversation_id":"x".repeat(129)}}),
            json!({"id":1,"method":"catalog","params":{"cwd":"/p\0"}}),
            json!({"id":1,"method":"ping","params":null}),
        ] {
            let request: Request = serde_json::from_value(value).unwrap();
            assert_eq!(request.command().unwrap_err().1.code, "invalid");
        }
        assert!(
            serde_json::from_value::<Request>(json!({"id":1,"method":"ping","extra":true}))
                .is_err()
        );
    }
    #[test]
    fn plan_commands_require_exact_native_selection() {
        for decision in ["implement", "implement_fresh", "save_and_stop"] {
            let request: Request = serde_json::from_value(json!({"id":2,"method":"decide_plan","params":{"conversation_id":"c","plan_id":"native-id","revision":format!("review_pending:{}", "a".repeat(64)),"decision":decision}})).unwrap();
            let Command::DecidePlan {
                expected_route: None,
                conversation_id,
                plan_id,
                plan_status,
                plan_fingerprint,
                decision: selected,
            } = request.command().unwrap().1
            else {
                panic!("plan")
            };
            assert_eq!(conversation_id, "c");
            assert_eq!(serde_json::to_value(selected).unwrap(), json!(decision));
            assert_eq!(plan_id, "native-id");
            assert_eq!(plan_status, api::PlanStatus::ReviewPending);
            assert_eq!(plan_fingerprint, "a".repeat(64));
        }
        for revision in [
            "a".repeat(64),
            format!("review_pending:{}", "A".repeat(64)),
            "review_pending:abc".into(),
            format!("unknown:{}", "a".repeat(64)),
        ] {
            let request: Request = serde_json::from_value(json!({"id":2,"method":"decide_plan","params":{"conversation_id":"c","plan_id":"native-id","revision":revision,"decision":"implement"}})).unwrap();
            assert!(request.command().is_err());
        }
        for (method, params) in [
            (
                "decide_plan",
                json!({"conversation_id":"c","plan_id":"native-id","decision":"implement"}),
            ),
            (
                "decide_plan",
                json!({"conversation_id":"c","plan_id":"native-id","revision":format!("review_pending:{}","a".repeat(64)),"decision":"retry"}),
            ),
        ] {
            let request: Request =
                serde_json::from_value(json!({"id":2,"method":method,"params":params})).unwrap();
            assert!(request.command().is_err());
        }
    }

    #[test]
    fn goal_controls_require_exact_revision_and_action_inputs() {
        use api::GoalChange;
        for (action, extra) in [
            (
                "start",
                json!({"objective":"deliver","done_when":["tests pass"],"max_rounds":30}),
            ),
            ("edit", json!({"objective":"changed"})),
            ("pause", json!({})),
            ("resume", json!({"guidance":{"kind":"accept_alternative"}})),
            ("clear", json!({})),
        ] {
            let mut params =
                json!({"conversation_id":"c","revision":"native-revision","action":action});
            params
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let request: Request =
                serde_json::from_value(json!({"id":1,"method":"change_goal","params":params}))
                    .unwrap();
            let Command::ChangeGoal {
                expected_route: None,
                conversation_id,
                revision,
                change,
            } = request.command().unwrap().1
            else {
                panic!("goal command")
            };
            assert_eq!(conversation_id, "c");
            assert_eq!(revision, "native-revision");
            match (action, change) {
                ("start", GoalChange::Start(value)) => {
                    assert_eq!(value.objective, "deliver");
                    assert_eq!(value.done_when, ["tests pass"]);
                    assert_eq!(value.max_rounds, Some(30));
                }
                ("edit", GoalChange::Edit(value)) => {
                    assert_eq!(value.objective, "changed");
                    assert!(value.done_when.is_empty() && value.max_rounds.is_none());
                }
                ("resume", GoalChange::Resume(Some(api::GoalGuidance::AcceptAlternative)))
                | ("pause", GoalChange::Pause)
                | ("clear", GoalChange::Clear) => {}
                _ => panic!("action payload changed"),
            }
        }
        for params in [
            json!({"conversation_id":"c","action":"pause"}),
            json!({"conversation_id":"c","revision":"","action":"pause"}),
            json!({"conversation_id":"c","revision":"r","action":"start"}),
            json!({"conversation_id":"c","revision":"r","action":"edit","objective":"  "}),
            json!({"conversation_id":"c","revision":"r","action":"pause","objective":"hidden"}),
            json!({"conversation_id":"c","revision":"r","action":"resume","duration_seconds":1800}),
            json!({"conversation_id":"c","revision":"r","action":"resume","max_rounds":3}),
            json!({"conversation_id":"c","revision":"r","action":"resume","guidance":{"kind":"text","text":" "}}),
            json!({"conversation_id":"c","revision":"r","action":"pause","guidance":{"kind":"accept_alternative"}}),
            json!({"conversation_id":"c","revision":"r","action":"start","objective":"x","max_rounds":0}),
            json!({"conversation_id":"c","revision":"r","action":"start","objective":"x","done_when":[" "]}),
            json!({"conversation_id":"c","revision":"r","action":"complete"}),
            json!({"conversation_id":"c","revision":"r","action":"pause","force":true}),
        ] {
            let request: Request =
                serde_json::from_value(json!({"id":1,"method":"change_goal","params":params}))
                    .unwrap();
            assert_eq!(request.command().unwrap_err().1.code, "invalid");
        }
    }

    #[test]
    fn answer_preserves_native_control_lengths_within_transport_envelope() {
        for (id_bytes, label_bytes, text_bytes) in [
            (128, 1024, 16 * 1024),
            (129, 1025, 16 * 1024 + 1),
            (4096, 8192, 32 * 1024),
        ] {
            let question = "q".repeat(id_bytes);
            let label = "l".repeat(label_bytes);
            let text = "t".repeat(text_bytes);
            let wire = json!({"id":1,"method":"answer","params":{
                "conversation_id":"conversation","subscription":"view-1",
                "user_request_id":"question",
                "answers":[{"question_id":question,"selected_options":[label],"freeform_text":text}]
            }});
            let frame = encode(&wire).unwrap();
            let mut decoder = Decoder::default();
            decoder.push(&frame).unwrap();
            let request: Request =
                serde_json::from_slice(&decoder.take().unwrap().unwrap()).unwrap();
            let Command::Answer { answers, .. } = request.command().unwrap().1 else {
                panic!("expected exact answer");
            };
            assert_eq!(answers[0].question_id, question);
            assert_eq!(answers[0].selected_options, vec![label]);
            assert_eq!(answers[0].freeform_text.as_deref(), Some(text.as_str()));
        }
        assert!(encode(&json!({"id":1,"method":"answer","params":{
            "conversation_id":"conversation","subscription":"view-1",
            "user_request_id":"question",
            "answers":[{"question_id":"path","selected_options":[],"freeform_text":"x".repeat(MAX_FRAME)}]
        }})).is_err(), "the transport envelope remains bounded");
    }

    #[test]
    fn answer_requires_exact_bounded_target_and_controls() {
        let valid = json!({"conversation_id":"conversation","subscription":"view-1","user_request_id":"question","answers":[{"question_id":"path","selected_options":[],"freeform_text":"src"}]});
        let decode = |params| {
            serde_json::from_value::<Request>(json!({"id":1,"method":"answer","params":params}))
                .unwrap()
                .command()
        };
        assert!(decode(valid.clone()).is_ok());
        for field in [
            "conversation_id",
            "subscription",
            "user_request_id",
            "answers",
        ] {
            let mut params = valid.clone();
            params.as_object_mut().unwrap().remove(field);
            assert!(decode(params).is_err(), "missing {field}");
        }
        let mut unknown = valid.clone();
        unknown["answers"][0]["private_details"] = json!(true);
        assert!(decode(unknown).is_err());
        let mut too_many_selections = valid.clone();
        too_many_selections["answers"][0]["selected_options"] = json!(["a", "b", "c", "d", "e"]);
        assert!(decode(too_many_selections).is_err());
        let mut no_questions = valid;
        no_questions["answers"] = json!([]);
        assert!(decode(no_questions).is_err());
    }

    #[test]
    fn native_commands_have_exact_bounded_inputs() {
        for (method, params) in [
            ("commands", json!({"conversation_id":"c"})),
            (
                "command_receipt",
                json!({"conversation_id":"c","operation_id":"operation"}),
            ),
            (
                "command",
                json!({"conversation_id":"c","operation_id":"operation","name":"qualified:command","tail":"arguments"}),
            ),
        ] {
            let request: Request =
                serde_json::from_value(json!({"id":1,"method":method,"params":params})).unwrap();
            match request.command().unwrap().1 {
                Command::Commands(id) => assert_eq!(id, "c"),
                Command::Invoke {
                    conversation_id,
                    operation_id,
                    name,
                    tail,
                } => {
                    assert_eq!(conversation_id, "c");
                    assert_eq!(operation_id, "operation");
                    assert_eq!(name, "qualified:command");
                    assert_eq!(tail, "arguments");
                }
                Command::Receipt {
                    conversation_id,
                    operation_id,
                } => {
                    assert_eq!(conversation_id, "c");
                    assert_eq!(operation_id, "operation");
                }
                _ => panic!("expected a control method"),
            }
        }
        for params in [
            json!({"conversation_id":"c","operation_id":"operation","name":"/compress"}),
            json!({"conversation_id":"c","operation_id":"operation","name":"two words"}),
            json!({"conversation_id":"c","operation_id":"operation","name":"compress","tail":"x".repeat(16385)}),
            json!({"conversation_id":"c","operation_id":"operation","name":"compress","tail":"\0"}),
            json!({"conversation_id":"c","operation_id":"operation","name":"compress","retry":true}),
        ] {
            let request: Request =
                serde_json::from_value(json!({"id":1,"method":"command","params":params})).unwrap();
            assert_eq!(request.command().unwrap_err().1.code, "invalid");
        }
        for text in ["/unknown", "  /quit", "\n/compress"] {
            let request: Request = serde_json::from_value(json!({"id":1,"method":"prompt","params":{"conversation_id":"c","submission_key":"k","text":text}})).unwrap();
            assert_eq!(request.command().unwrap_err().1.code, "command_required");
        }
    }
    #[test]
    fn prompt_route_accepts_only_an_exact_provider_model_pair() {
        let request = |route: Value| {
            prompt(json!({
                "conversation_id":"c","submission_key":"k","text":"draft","expected_route":route
            }))
        };
        assert!(
            matches!(request(json!({"provider":"studio-local","model":"exact-Q4"})),
            Ok(Command::Prompt { expected_route: Some(route), .. })
            if route.provider == "studio-local" && route.model == "exact-Q4")
        );
        for invalid in [
            json!({"model":"m"}),
            json!({"provider":"p","model":""}),
            json!({"provider":"p","model":"x".repeat(1025)}),
            json!({"provider":"p","model":"m","reasoning":"high"}),
        ] {
            assert!(request(invalid).is_err());
        }
    }

    #[test]
    fn prompt_delivery_reuses_keyed_rich_admission() {
        for (wire, expected) in [
            ("start", PromptDelivery::Start),
            ("queue", PromptDelivery::Queue),
            ("steer", PromptDelivery::Steer),
        ] {
            let command = prompt(json!({"conversation_id":"c","submission_key":"k","text":"please revise","delivery":wire})).unwrap();
            assert!(matches!(command, Command::Prompt { delivery, .. } if delivery == expected));
        }
        assert!(prompt(json!({"conversation_id":"c","submission_key":"k","text":"test","delivery":"urgent"})).is_err());
    }

    #[test]
    fn overlap_confirmation_is_a_strict_optional_boolean() {
        for confirmed in [false, true] {
            let request: Request = serde_json::from_value(json!({"id":1,"method":"prompt","params":{
                "conversation_id":"c","submission_key":"k","text":"work","overlap_confirmed":confirmed
            }})).unwrap();
            assert!(
                matches!(request.command().unwrap().1, Command::Prompt { overlap_confirmed, .. } if overlap_confirmed == confirmed)
            );
        }
        for invalid in [json!(null), json!("true"), json!(1)] {
            let request: Request = serde_json::from_value(json!({"id":1,"method":"prompt","params":{
                "conversation_id":"c","submission_key":"k","text":"work","overlap_confirmed":invalid
            }})).unwrap();
            assert_eq!(request.command().unwrap_err().1.code, "invalid");
        }
        assert!(
            serde_json::to_value(Error::invalid())
                .unwrap()
                .get("overlap")
                .is_none()
        );
    }

    #[test]
    fn public_entry_reads_validate_exact_ids_offsets_and_encoded_budgets() {
        let base = json!({"conversation_id":"conversation","transfer_id":"transfer"});
        for budget in [1024, 65536, 262144] {
            let mut params = base.clone();
            params["max_bytes"] = json!(budget);
            let request: Request = serde_json::from_value(
                json!({"id":1,"method":"read_public_entry","params":params}),
            )
            .unwrap();
            let (_, Command::ReadPublicEntry { max_bytes, .. }) = request.command().unwrap() else {
                panic!("public entry")
            };
            assert_eq!(max_bytes, budget);
        }
        for (key, value) in [
            ("offset", json!(-1)),
            ("offset", json!(1.5)),
            ("offset", json!(MAX_REQUEST_ID + 1)),
            ("max_bytes", json!(1023)),
            ("max_bytes", json!(262145)),
            ("entry_id", json!("")),
            ("conversation_id", json!("")),
            ("extra", json!(true)),
            ("cut", json!({"journal":{"child":""},"leaf":"cut"})),
        ] {
            let mut params = base.clone();
            params[key] = value;
            let request: Request = serde_json::from_value(
                json!({"id":1,"method":"read_public_entry","params":params}),
            )
            .unwrap();
            assert_eq!(request.command().unwrap_err().1.code, "invalid");
        }
    }

    fn assert_decoded_fields(command: Command, expected: &str) {
        match command {
            Command::Catalog(value)
            | Command::Models(value)
            | Command::RefreshModels(value)
            | Command::Open(value, _)
            | Command::State(value)
            | Command::Overlap(value)
            | Command::Skills(value)
            | Command::Subagents(value)
            | Command::Terminals(value)
            | Command::View(value)
            | Command::Close(value)
            | Command::Delete(value)
            | Command::CloseView(value) => assert_eq!(value, expected),
            Command::Create { cwd, .. } => assert_eq!(cwd, expected),
            Command::Files {
                conversation_id,
                query,
                max_results,
            } => {
                assert_eq!(conversation_id, expected);
                assert_eq!(query, "path with spaces");
                assert_eq!(max_results, 40);
            }
            Command::Configure {
                conversation_id,
                configuration,
            } => {
                assert_eq!(conversation_id, expected);
                assert_eq!(configuration.provider.as_deref(), Some("p"));
                assert_eq!(configuration.model.as_deref(), Some("alias/path"));
                assert_eq!(configuration.reasoning.as_deref(), Some("high"));
            }
            Command::List { cwd, cursor } => {
                assert_eq!(cwd.as_deref(), Some(expected));
                assert_eq!(cursor.as_deref(), Some("page-2"));
            }
            Command::Prompt {
                conversation_id,
                submission_key,
                input,
                overlap_confirmed,
                delivery,
                expected_route,
            } => {
                assert!(expected_route.is_none());
                assert!(matches!(delivery, PromptDelivery::Start));
                assert!(!overlap_confirmed);
                assert_eq!(conversation_id, expected);
                assert_eq!(submission_key, "submission");
                assert_eq!(input.text, "write a file");
                assert!(input.skills.is_empty() && input.images.is_empty());
            }
            Command::Withdraw {
                conversation_id,
                request_id,
            }
            | Command::Cancel {
                conversation_id,
                request_id,
            } => {
                assert_eq!(conversation_id, expected);
                assert_eq!(request_id, "request");
            }
            Command::Answer {
                conversation_id,
                subscription,
                user_request_id,
                answers,
            } => {
                assert_eq!(conversation_id, expected);
                assert_eq!(subscription, "view-1");
                assert_eq!(user_request_id, "question");
                assert_eq!(answers[0].freeform_text.as_deref(), Some("src"));
                assert!(!answers[0].none_of_above);
            }
            Command::ReadEntries {
                conversation_id,
                selection,
            } => {
                assert_eq!(conversation_id, expected);
                assert_eq!(selection.max_entries, 32);
                assert_eq!(selection.max_bytes, 128 * 1024);
            }
            Command::OpenPublicEntry {
                conversation_id,
                transfer_id,
                cut,
                entry_id,
            } => {
                assert_eq!(conversation_id, expected);
                assert_eq!(transfer_id, "transfer");
                assert_eq!(cut.leaf.as_deref(), Some("cut"));
                assert_eq!(entry_id, "entry");
            }
            Command::ReadPublicEntry {
                conversation_id,
                transfer_id,
                max_bytes,
            } => {
                assert_eq!(conversation_id, expected);
                assert_eq!(transfer_id, "transfer");
                assert_eq!(max_bytes, 65536);
            }
            Command::ClosePublicEntry {
                conversation_id,
                transfer_id,
            } => {
                assert_eq!(conversation_id, expected);
                assert_eq!(transfer_id, "transfer");
            }
            Command::Ping
            | Command::ConnectionFormats
            | Command::Summaries
            | Command::SyncProviders(_)
            | Command::Project(_)
            | Command::PrepareRestart
            | Command::Shutdown
            | Command::MaintenanceStatus
            | Command::DecidePlan { .. }
            | Command::ChangeGoal { .. }
            | Command::Commands(_)
            | Command::Invoke { .. }
            | Command::Receipt { .. }
            | Command::ChildDetail { .. }
            | Command::ControlChild { .. }
            | Command::TerminalTail { .. }
            | Command::StopTerminal { .. } => panic!("unexpected method"),
        }
    }

    #[test]
    fn all_public_methods_decode_exact_fields_and_numeric_ids() {
        assert_eq!(MAX_SESSIONS, 32);
        assert_eq!(MAX_VIEWS, 64);
        assert_eq!(Error::not_found().code, "not_found");
        for (method, params, expected) in [
            ("catalog", json!({"cwd":"/project"}), "/project"),
            ("create", json!({"cwd":"/project"}), "/project"),
            (
                "list",
                json!({"cwd":"/project","cursor":"page-2"}),
                "/project",
            ),
            ("open", json!({"conversation_id":"native-id"}), "native-id"),
            ("state", json!({"conversation_id":"native-id"}), "native-id"),
            (
                "open_public_entry",
                json!({"conversation_id":"native-id","transfer_id":"transfer","cut":{"journal":"root","leaf":"cut"},"entry_id":"entry"}),
                "native-id",
            ),
            (
                "read_public_entry",
                json!({"conversation_id":"native-id","transfer_id":"transfer"}),
                "native-id",
            ),
            (
                "close_public_entry",
                json!({"conversation_id":"native-id","transfer_id":"transfer"}),
                "native-id",
            ),
            (
                "files",
                json!({"conversation_id":"native-id","query":"path with spaces","max_results":40}),
                "native-id",
            ),
            (
                "models",
                json!({"conversation_id":"native-id"}),
                "native-id",
            ),
            (
                "models.refresh",
                json!({"conversation_id":"native-id"}),
                "native-id",
            ),
            (
                "configure",
                json!({"conversation_id":"native-id","configuration":{"provider":"p","model":"alias/path","reasoning":"high"}}),
                "native-id",
            ),
            (
                "overlap",
                json!({"conversation_id":"native-id"}),
                "native-id",
            ),
            (
                "skills",
                json!({"conversation_id":"native-id"}),
                "native-id",
            ),
            ("view", json!({"conversation_id":"native-id"}), "native-id"),
            ("close", json!({"conversation_id":"native-id"}), "native-id"),
            (
                "delete",
                json!({"conversation_id":"native-id"}),
                "native-id",
            ),
            ("close_view", json!({"subscription":"view-1"}), "view-1"),
            (
                "prompt",
                json!({"conversation_id":"native-id","submission_key":"submission","text":"write a file"}),
                "native-id",
            ),
            (
                "cancel",
                json!({"conversation_id":"native-id","request_id":"request"}),
                "native-id",
            ),
            (
                "answer",
                json!({"conversation_id":"native-id","subscription":"view-1","user_request_id":"question","answers":[{"question_id":"path","selected_options":[],"freeform_text":"src"}]}),
                "native-id",
            ),
            (
                "read_entries",
                json!({"conversation_id":"native-id","cut":{"journal":"root","leaf":null}}),
                "native-id",
            ),
        ] {
            let request: Request =
                serde_json::from_value(json!({"id":1,"method":method,"params":params})).unwrap();
            let (id, command) = request.command().unwrap();
            assert_eq!(id, 1);
            assert_decoded_fields(command, expected);
        }
        for id in [json!("1"), json!(-1), json!(1.5), json!(null), json!(true)] {
            assert!(serde_json::from_value::<Request>(json!({"id":id,"method":"ping"})).is_err());
        }
        let request: Request = serde_json::from_value(
            json!({"id":1,"method":"catalog","params":{"cwd":"/project","project_trust":true}}),
        )
        .unwrap();
        assert_eq!(request.command().unwrap_err().1.code, "invalid");
    }

    #[test]
    fn child_reads_keep_native_journal_and_positive_exact_attempt_only() {
        let request: Request =
            serde_json::from_value(json!({"id":1,"method":"read_entries","params":{
                "conversation_id":"c","cut":{"journal":{"child":"agent-exact"},"leaf":"captured"}
            }}))
            .unwrap();
        let (_, Command::ReadEntries { selection, .. }) = request.command().unwrap() else {
            panic!("read")
        };
        assert_eq!(
            serde_json::to_value(selection.cut).unwrap(),
            json!({"journal":{"child":"agent-exact"},"leaf":"captured"})
        );
        for (method, text) in [
            ("stop_child", None),
            ("message_child", Some("Use the fixture")),
        ] {
            let mut params = json!({"conversation_id":"c","handle":"agent-exact","attempt":2});
            if let Some(text) = text {
                params["text"] = json!(text);
            }
            let request: Request =
                serde_json::from_value(json!({"id":1,"method":method,"params":params})).unwrap();
            let (
                _,
                Command::ControlChild {
                    handle,
                    attempt,
                    message,
                    ..
                },
            ) = request.command().unwrap()
            else {
                panic!("{method}")
            };
            assert_eq!(
                (handle.as_str(), attempt, message.as_deref()),
                ("agent-exact", 2, text)
            );
        }
        let request: Request =
            serde_json::from_value(json!({"id":1,"method":"child_detail","params":{
                "conversation_id":"c","handle":"agent-exact","attempt":1
            }}))
            .unwrap();
        let (
            _,
            Command::ChildDetail {
                conversation_id,
                handle,
                attempt,
            },
        ) = request.command().unwrap()
        else {
            panic!("detail")
        };
        assert_eq!(conversation_id, "c");
        assert_eq!(handle, "agent-exact");
        assert_eq!(attempt, 1);
        for (method, params) in [
            (
                "child_detail",
                json!({"conversation_id":"c","handle":"agent-exact","attempt":0}),
            ),
            (
                "child_detail",
                json!({"conversation_id":"c","handle":"agent-exact","attempt":4294967296u64}),
            ),
            (
                "child_detail",
                json!({"conversation_id":"c","handle":"agent-exact","attempt":1,"claim":true}),
            ),
            (
                "child_detail",
                json!({"conversation_id":"c","handle":"agent-exact"}),
            ),
            (
                "read_entries",
                json!({"conversation_id":"c","cut":{"journal":{"child":""},"leaf":null}}),
            ),
            ("launch_child", json!({})),
            ("continue_child", json!({})),
            ("steer_child", json!({})),
            (
                "stop_child",
                json!({"conversation_id":"c","handle":"agent-exact","attempt":0}),
            ),
            (
                "message_child",
                json!({"conversation_id":"c","handle":"agent-exact","attempt":1,"text":"  "}),
            ),
            (
                "message_child",
                json!({"conversation_id":"c","handle":"agent-exact","attempt":1}),
            ),
        ] {
            let request: Request =
                serde_json::from_value(json!({"id":1,"method":method,"params":params})).unwrap();
            assert_eq!(request.command().unwrap_err().1.code, "invalid");
        }
    }

    #[test]
    fn terminal_methods_take_one_launch_and_a_bounded_tail() {
        let command = |method: &str, params: Value| {
            serde_json::from_value::<Request>(json!({"id":1,"method":method,"params":params}))
                .unwrap()
                .command()
                .map(|(_, command)| command)
                .map_err(|(_, error)| error.code)
        };
        let Ok(Command::TerminalTail { max_bytes, .. }) = command(
            "terminal_tail",
            json!({"conversation_id":"c","launch_id":"l"}),
        ) else {
            panic!("tail")
        };
        assert_eq!(max_bytes, 4096);
        let Ok(Command::StopTerminal {
            conversation_id,
            launch_id,
        }) = command(
            "stop_terminal",
            json!({"conversation_id":"c","launch_id":"l"}),
        )
        else {
            panic!("stop")
        };
        assert_eq!((conversation_id.as_str(), launch_id.as_str()), ("c", "l"));
        for (method, params) in [
            (
                "terminal_tail",
                json!({"conversation_id":"c","launch_id":"l","max_bytes":0}),
            ),
            (
                "terminal_tail",
                json!({"conversation_id":"c","launch_id":"l","max_bytes":4097}),
            ),
            ("terminal_tail", json!({"conversation_id":"c"})),
            (
                "stop_terminal",
                json!({"conversation_id":"c","launch_id":"l","max_bytes":1}),
            ),
            (
                "stop_terminal",
                json!({"conversation_id":"c","launch_id":"l".repeat(129)}),
            ),
            ("terminals", json!({})),
        ] {
            assert_eq!(command(method, params).err().as_deref(), Some("invalid"));
        }
    }
}
