// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#[derive(Clone, Debug, Serialize)]
pub struct UserRequest {
    pub id: String,
    pub questions: Vec<AskUserQuestion>,
    #[serde(skip)]
    pub approval: Option<ToolApprovalDetails>,
    #[serde(skip)]
    pub source: SessionAgent,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionAgent {
    Main,
    /// Exactly this attempt of a delegated child.
    Child {
        handle: String,
        attempt: u32,
    },
}

type Answer = (Option<String>, AskUserResponse);

struct Pending {
    request: UserRequest,
    answer: tokio::sync::oneshot::Sender<Answer>,
}

/// Shared by the session's agent tree, in the order asked; answering or withdrawing one leaves the others pending.
#[derive(Clone, Default)]
pub struct UserRequests(std::sync::Arc<parking_lot::Mutex<Vec<Pending>>>);

impl UserRequests {
    pub(crate) fn begin(
        &self,
        source: SessionAgent,
        questions: Vec<AskUserQuestion>,
        approval: Option<ToolApprovalDetails>,
    ) -> AskUserWait {
        let (answer, response_rx) = tokio::sync::oneshot::channel();
        let request = UserRequest {
            id: uuid::Uuid::new_v4().to_string(),
            questions,
            approval,
            source,
        };
        self.0.lock().push(Pending {
            request: request.clone(),
            answer,
        });
        AskUserWait {
            request,
            requests: self.clone(),
            response_rx,
            accepted_request_id: None,
        }
    }

    #[must_use]
    pub fn pending(&self) -> Vec<UserRequest> {
        self.0
            .lock()
            .iter()
            .map(|pending| pending.request.clone())
            .collect()
    }

    #[must_use]
    pub fn get(&self, id: &str) -> Option<UserRequest> {
        self.0
            .lock()
            .iter()
            .find(|pending| pending.request.id == id)
            .map(|pending| pending.request.clone())
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.lock().is_empty()
    }

    pub(crate) fn any_from(&self, source: impl Fn(&SessionAgent) -> bool) -> bool {
        self.0
            .lock()
            .iter()
            .any(|pending| source(&pending.request.source))
    }

    /// Invalid or stale responses leave every request pending.
    pub fn answer(&self, id: &str, request_id: Option<String>, response: AskUserResponse) -> bool {
        let mut pending = self.0.lock();
        let Some(index) = pending.iter().position(|pending| {
            pending.request.id == id
                && validate_response(&pending.request.questions, &response).is_ok()
        }) else {
            return false;
        };
        pending
            .remove(index)
            .answer
            .send((request_id, response))
            .is_ok()
    }

    pub fn withdraw(&self, id: &str) {
        self.0.lock().retain(|pending| pending.request.id != id);
    }
}

/// Dropping this wait withdraws only its own request.
pub struct AskUserWait {
    request: UserRequest,
    requests: UserRequests,
    response_rx: tokio::sync::oneshot::Receiver<Answer>,
    accepted_request_id: Option<String>,
}

impl AskUserWait {
    #[must_use]
    pub fn request(&self) -> &UserRequest {
        &self.request
    }

    #[must_use]
    pub fn accepted_request_id(&self) -> Option<&str> {
        self.accepted_request_id.as_deref()
    }
}

impl std::future::Future for AskUserWait {
    type Output = Result<AskUserResponse, tokio::sync::oneshot::error::RecvError>;
    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        std::pin::Pin::new(&mut self.response_rx)
            .poll(cx)
            .map(|result| {
                result.map(|(request_id, response)| {
                    self.accepted_request_id = request_id;
                    response
                })
            })
    }
}

impl Drop for AskUserWait {
    fn drop(&mut self) {
        self.requests.withdraw(&self.request.id);
    }
}

/// Asks the person before a shell command, file write or edit; refused where nobody can answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChangeApproval {
    pub can_ask: bool,
}

impl ChangeApproval {
    #[must_use]
    pub fn covers(tool: &str, input: &Value) -> bool {
        matches!(
            tool,
            crate::tool_names::WRITE_FILE | crate::tool_names::EDIT_FILE
        ) || Self::covers_command(tool, input)
    }

    #[must_use]
    pub fn covers_command(tool: &str, input: &Value) -> bool {
        tool == crate::tool_names::SHELL && input.get("action").is_none_or(|action| action == "run")
    }
}

/// Marks a session where nobody answers; an approval asked there is refused, not left waiting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NoApprover;

#[derive(Debug, Clone)]
pub struct ToolApprovalDetails {
    pub tool: String,
    pub cwd: String,
    pub reason: String,
    /// Absent when the entire input exceeds the public display budget.
    pub input_json: Option<String>,
}

/// Publishes a request only after its response waiter is ready.
#[derive(Clone)]
pub struct RequestPublisher(pub std::sync::Arc<dyn Fn(String, UserRequest) + Send + Sync>);

#[async_trait::async_trait]
pub trait UserResponder: Send + Sync {
    async fn respond(
        &self,
        request: &UserRequest,
        ctx: &ToolContext,
    ) -> Result<AskUserResponse, String>;
}

pub type UserResponderHandle = std::sync::Arc<dyn UserResponder>;

use std::collections::HashSet;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolDisplayKind, ToolPresentation,
    ToolPreviewPolicy, ToolResult,
};

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AskUserInput {
    pub questions: Vec<AskUserQuestion>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AskUserQuestion {
    pub id: String,
    pub prompt: String,
    #[serde(default)]
    pub allow_multiple: bool,
    #[serde(default)]
    pub options: Vec<AskUserOption>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AskUserOption {
    pub label: String,
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AskUserAnswer {
    pub question_id: String,
    pub selected_options: Vec<String>,
    pub freeform_text: Option<String>,
    pub none_of_above: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AskUserResponse {
    pub answers: Vec<AskUserAnswer>,
}

impl AskUserResponse {
    const DETAILS_KEY: &'static str = "ask_user_response";

    #[must_use]
    pub fn from_details(details: &Value) -> Option<Self> {
        serde_json::from_value(details.get(Self::DETAILS_KEY)?.clone()).ok()
    }

    pub fn write_to_details(&self, details: &mut Value) {
        if !details.is_object() {
            *details = serde_json::json!({});
        }
        if let Some(map) = details.as_object_mut()
            && let Ok(response) = serde_json::to_value(self)
        {
            map.insert(Self::DETAILS_KEY.to_string(), response);
        }
    }
}

const QUESTIONS_DETAILS_KEY: &str = "ask_user_questions";

/// Results saved before the questions were recorded have none.
#[must_use]
pub fn questions_from_details(details: &Value) -> Option<Vec<AskUserQuestion>> {
    serde_json::from_value(details.get(QUESTIONS_DETAILS_KEY)?.clone()).ok()
}

pub fn validate_response(
    questions: &[AskUserQuestion],
    response: &AskUserResponse,
) -> Result<(), String> {
    if response.answers.len() != questions.len() {
        return Err("answer every pending question exactly once".into());
    }
    for (question, answer) in questions.iter().zip(&response.answers) {
        let selected: HashSet<_> = answer.selected_options.iter().collect();
        if answer.question_id != question.id
            || selected.len() != answer.selected_options.len()
            || (!question.allow_multiple && selected.len() > 1)
            || selected.iter().any(|label| {
                !question
                    .options
                    .iter()
                    .any(|option| &option.label == *label)
            })
            || (answer.none_of_above && (question.options.is_empty() || !selected.is_empty()))
            || (selected.is_empty()
                && !answer.none_of_above
                && answer
                    .freeform_text
                    .as_ref()
                    .is_none_or(|text| text.trim().is_empty()))
        {
            return Err("answer does not match the pending question controls".into());
        }
    }
    Ok(())
}

pub struct AskUserQuestionTool;

#[async_trait]
impl Tool for AskUserQuestionTool {
    fn name(&self) -> &str {
        crate::tool_names::ASK_USER
    }

    fn presentation(&self, _input: &Value) -> ToolPresentation {
        ToolPresentation::new(ToolDisplayKind::UserRequest, "Ask user")
            .with_running_title("Asking user")
            .with_preview(ToolPreviewPolicy::Compact)
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::None
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "description": "Prefer one question; do not exceed three. Use options when the answer space is bounded.",
                    "minItems": 1,
                    "maxItems": 3,
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "id": { "type": "string", "description": "Stable unique snake_case identifier for this question." },
                            "prompt": { "type": "string", "description": "One short, self-contained question in a single plain-text sentence." },
                            "allow_multiple": { "type": "boolean", "description": "Whether more than one option may be selected.", "default": false },
                            "options": {
                                "type": "array",
                                "description": "Two to four meaningful options when useful. Put the recommended option first. Do not include Other/Something else.",
                                "minItems": 2,
                                "maxItems": 4,
                                "items": {
                                    "type": "object",
                                    "additionalProperties": false,
                                    "properties": {
                                        "label": { "type": "string", "description": "Short 1-5 word label." },
                                        "description": { "type": "string", "description": "One short sentence explaining the impact or trade-off if selected." }
                                    },
                                    "required": ["label", "description"]
                                }
                            }
                        },
                        "required": ["id", "prompt"]
                    }
                }
            },
            "required": ["questions"],
            "additionalProperties": false
        })
    }

    fn contract(&self) -> ToolContract {
        crate::compact_contract(
            self,
            "Ask up to three short, self-contained clarification questions and wait for the response. Use only when the answer is not discoverable from the request or project context. Keep questions and options in plain text; put diagrams, code blocks, and longer explanations in a regular message before calling this tool.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input: AskUserInput = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };

        if let Err(error) = validate_input(&input) {
            return ToolResult::error(error);
        }

        let mut response_rx = ctx.tool_runtime.begin_ask_user(input.questions.clone());
        if let Some(publisher) = ctx.extensions.get::<RequestPublisher>() {
            (publisher.0)(
                ctx.tool_call_id.clone().unwrap_or_default(),
                response_rx.request().clone(),
            );
        }

        let response = if let Some(responder) = ctx.extensions.get::<UserResponderHandle>() {
            let request = response_rx.request().clone();
            tokio::select! {
                biased;
                // A native/plugin answer already accepted wins over cancellation.
                response = &mut response_rx => response,
                response = responder.respond(&request, ctx) => {
                    match response {
                        Ok(response) => {
                            if let Err(error) = validate_response(&request.questions, &response) {
                                return ToolResult::error(error);
                            }
                            // A concurrent native answer can win, so read this exact waiter.
                            ctx.tool_runtime
                                .user_requests()
                                .answer(&request.id, None, response);
                            (&mut response_rx).await
                        }
                        Err(error) => return ToolResult::error(error),
                    }
                }
                () = ctx.cancel_token.cancelled() => return ToolResult::error("ask_user was cancelled before the user replied"),
            }
        } else {
            (&mut response_rx).await
        };

        match response {
            Ok(response) => {
                let content = format_response_for_model(&input.questions, &response);
                let mut details = Value::Null;
                response.write_to_details(&mut details);
                details["ask_user_request_id"] = serde_json::json!(response_rx.request().id);
                details[QUESTIONS_DETAILS_KEY] = serde_json::json!(response_rx.request().questions);
                details["ask_user_active_request_id"] =
                    serde_json::json!(response_rx.accepted_request_id());
                ToolResult::success(format!("User replied:\n{content}")).with_metadata(details)
            }
            Err(_) => ToolResult::error("ask_user was cancelled before the user replied"),
        }
    }
}

fn format_response_for_model(questions: &[AskUserQuestion], response: &AskUserResponse) -> String {
    let mut lines = Vec::new();
    for question in questions {
        let Some(answer) = response
            .answers
            .iter()
            .find(|answer| answer.question_id == question.id)
        else {
            continue;
        };
        let mut selected = answer.selected_options.clone();
        if answer.none_of_above {
            selected.push("None of the above".to_string());
        }

        if question.options.is_empty() {
            lines.push(format!(
                "{}: {}",
                question.id,
                answer.freeform_text.as_deref().unwrap_or_default()
            ));
        } else {
            lines.push(format!("{}: {}", question.id, selected.join(", ")));
            if let Some(note) = &answer.freeform_text {
                lines.push(format!("  note: {note}"));
            }
        }
    }
    lines.join("\n")
}

fn validate_input(input: &AskUserInput) -> std::result::Result<(), String> {
    if input.questions.is_empty() || input.questions.len() > 3 {
        return Err("ask_user requires between one and three questions".to_string());
    }
    let mut question_ids = HashSet::with_capacity(input.questions.len());
    for question in &input.questions {
        if question.id.trim().is_empty() || question.prompt.trim().is_empty() {
            return Err("ask_user questions require non-empty id and prompt".to_string());
        }
        if !is_snake_case_identifier(&question.id) {
            return Err("ask_user question id must be snake_case".to_string());
        }
        if !question_ids.insert(question.id.as_str()) {
            return Err("ask_user question ids must be unique".to_string());
        }
        if question.options.len() == 1 || question.options.len() > 4 {
            return Err(
                "ask_user options must be omitted or contain two to four choices".to_string(),
            );
        }
        if question
            .options
            .iter()
            .any(|option| option.label.trim().is_empty() || option.description.trim().is_empty())
        {
            return Err("ask_user options require non-empty label and description".to_string());
        }
        if question
            .options
            .iter()
            .any(|option| is_redundant_other_label(&option.label))
        {
            return Err(
                "ask_user options must not include Other/Something else choices".to_string(),
            );
        }
    }

    Ok(())
}

fn is_snake_case_identifier(value: &str) -> bool {
    let mut previous_underscore = false;
    let mut saw_char = false;
    for ch in value.chars() {
        match ch {
            'a'..='z' | '0'..='9' => {
                previous_underscore = false;
                saw_char = true;
            }
            '_' if saw_char && !previous_underscore => {
                previous_underscore = true;
            }
            _ => return false,
        }
    }
    saw_char && !previous_underscore
}

fn is_redundant_other_label(label: &str) -> bool {
    let normalized = label.trim().to_ascii_lowercase();
    matches!(
        normalized.as_str(),
        "other" | "something else" | "i'll specify myself" | "ill specify myself" | "you tell"
    )
}
