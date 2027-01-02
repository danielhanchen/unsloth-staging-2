// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_tools::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolDisplayKind, ToolPresentation,
    ToolPresentationOverride, ToolPreviewPolicy, ToolResult, ToolRetryPolicy, explicit_contract,
};
use serde::Deserialize;
use serde_json::{Value, json};

use super::definition::{
    AGENT_TOOL_NAME, GET_SUBAGENT_RESULT_TOOL_NAME, SEND_SUBAGENT_MESSAGE_TOOL_NAME,
    WAIT_FOR_UPDATES_TOOL_NAME,
};
use super::runs::{SubagentRequest, SubagentRunStatus, SubagentRuns};

use super::assignment::{DelegationOperation, DelegationRelations, MAX_DEPENDENCIES};

const SUBAGENT_HANDLE_PREFIX: &str = "agent-";
const SUBAGENT_HANDLE_PATTERN: &str = "^agent-.+$";

fn validate_subagent_handle(handle: &str) -> Result<&str, String> {
    let handle = handle.trim();
    if handle.starts_with(SUBAGENT_HANDLE_PREFIX) && handle.len() > SUBAGENT_HANDLE_PREFIX.len() {
        return Ok(handle);
    }
    if !handle.is_empty() && handle.chars().all(|character| character.is_ascii_digit()) {
        return Err(format!(
            "Expected a subagent handle such as `agent-…`; `{handle}` looks like a shell session ID. Use `shell` with action `inspect` and session_id {handle} instead."
        ));
    }
    Err(format!(
        "Expected a subagent handle beginning with `agent-`; received `{handle}`. Use the exact handle returned by the `agent` tool."
    ))
}
#[derive(Clone)]
pub(crate) struct AgentTool {
    runs: SubagentRuns,
}

#[derive(Clone)]
pub(crate) struct GetSubagentResultTool {
    runs: SubagentRuns,
}

#[derive(Clone)]
pub(crate) struct SendSubagentMessageTool {
    runs: SubagentRuns,
}

#[derive(Clone)]
pub(crate) struct WaitForUpdatesTool {
    runs: SubagentRuns,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AgentInput {
    operation: AgentOperation,
    brief: mimir_types::SubagentBrief,
    description: String,
    #[serde(flatten)]
    relations: DelegationRelations,
    #[serde(default = "default_background")]
    run_in_background: bool,
    model: Option<String>,
    reasoning_level: Option<String>,
}

const fn default_background() -> bool {
    true
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum AgentOperation {
    Launch { agent: String },
    Continue { handle: String },
    Replace { handle: String, agent: String },
}

impl AgentInput {
    fn launch_overrides(&self) -> Result<super::runs::SubagentLaunchOverrides, String> {
        if matches!(&self.operation, AgentOperation::Continue { .. })
            && (self.model.is_some() || self.reasoning_level.is_some())
        {
            return Err(
                "model and reasoning_level apply only to launch or replace; continue keeps the retained launch configuration"
                    .to_string(),
            );
        }
        let reasoning_level = self
            .reasoning_level
            .as_deref()
            .map(|value| {
                let value = value.trim().to_ascii_lowercase();
                if !REASONING_LEVELS.contains(&value.as_str()) {
                    return Err(format!(
                        "Unknown reasoning level '{}'; expected one of: {}",
                        value,
                        REASONING_LEVELS.join(", ")
                    ));
                }
                crate::session::ThinkingEffort::parse(&value)
                    .ok_or_else(|| format!("Unsupported reasoning level '{value}'"))
            })
            .transpose()?;
        Ok(super::runs::SubagentLaunchOverrides {
            model: self.model.clone(),
            reasoning_level,
        })
    }
}

enum SelectedOperation {
    Launch(String),
    Continue(String),
    Replace { handle: String, agent: String },
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ResultInput {
    agent_id: String,
}

const WAIT_FOR_UPDATES_DEFAULT_SECONDS: u16 = 900;
const WAIT_FOR_UPDATES_MAX_SECONDS: u16 = 3600;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WaitForUpdatesInput {
    timeout_seconds: Option<u16>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MessageInput {
    agent_id: String,
    attempt: std::num::NonZeroU32,
    message: String,
}

const CATALOG_MAX_DEFINITIONS: usize = 12;
const CATALOG_DESCRIPTION_CHARS: usize = 140;
const CATALOG_CHARS: usize = 2_500;
const CATALOG_OMITTED: &str =
    "- [additional definitions omitted; an explicit @agent mention remains authoritative]\n";

const REASONING_LEVELS: [&str; 7] = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];

pub(crate) fn delegation_catalog(runs: &SubagentRuns) -> String {
    let definitions = runs.types();
    let mut output = format!(
        "The agent tool's concurrency limit is {}. Launchable definitions:\n",
        runs.max_concurrent()
    );
    let row_limit = CATALOG_CHARS.saturating_sub(CATALOG_OMITTED.chars().count());
    let mut shown = 0usize;
    for definition in definitions.iter().take(CATALOG_MAX_DEFINITIONS) {
        let description = mimir_types::text::truncate_end_with_marker(
            &definition.description,
            CATALOG_DESCRIPTION_CHARS,
            "…",
        );
        let mut tags = vec![if definition.plan_eligible {
            "read-only"
        } else {
            "write/execute"
        }];
        if definition
            .effective_tools
            .iter()
            .any(|name| name == mimir_tools::tool_names::SHELL)
        {
            tags.push("shell");
        }
        if definition
            .effective_tools
            .iter()
            .any(|name| name == crate::mcp::TOOL_NAME)
        {
            tags.push("MCP");
        }
        let row = format!(
            "- {} [{}; Plan: {}]: {}\n",
            definition.name,
            tags.join(", "),
            if definition.plan_eligible {
                "yes"
            } else {
                "no"
            },
            description,
        );
        if output.chars().count() + row.chars().count() > row_limit {
            break;
        }
        output.push_str(&row);
        shown += 1;
    }
    if shown < definitions.len() {
        output.push_str(CATALOG_OMITTED);
    }
    debug_assert!(output.chars().count() <= CATALOG_CHARS);

    output.trim_end().to_string()
}

impl AgentTool {
    pub(crate) fn new(runs: SubagentRuns) -> Self {
        Self { runs }
    }

    fn execution_presentation(background: bool) -> ToolPresentation {
        let title = if background {
            "Start background agent"
        } else {
            "Run agent"
        };
        ToolPresentation::new(ToolDisplayKind::Agent, title)
            .with_running_title(if background {
                "Starting background agent"
            } else {
                "Running agent"
            })
            .with_preview(ToolPreviewPolicy::Compact)
    }

    fn background_receipt(status: &str, run_id: &str, attempt: u32) -> String {
        format!(
            "Background subagent admitted as {status} with ID {run_id}, attempt {attempt}. Use this exact agent_id and attempt with send_subagent_message; status may change before delivery. While queued or running, it owns its assignment; do not duplicate that work. Completion arrives automatically. Continue meaningful independent work; when blocked on the required result, call wait_for_updates. Do not invent busywork, poll, sleep, or finish before integrating and verifying required results."
        )
    }
}

impl GetSubagentResultTool {
    pub(crate) fn new(runs: SubagentRuns) -> Self {
        Self { runs }
    }

    fn result_presentation() -> ToolPresentation {
        ToolPresentation::new(ToolDisplayKind::Agent, "Get agent result")
            .with_preview(ToolPreviewPolicy::Compact)
    }

    fn presentation_for_id(&self, agent_id: &str) -> ToolPresentation {
        let presentation = Self::result_presentation();
        self.runs
            .snapshot(agent_id)
            .map_or(presentation.clone(), |snapshot| {
                presentation
                    .with_summary(&snapshot.description)
                    .with_subagent(snapshot.presentation())
            })
    }

    fn status_presentation(snapshot: &super::runs::SubagentSnapshot) -> ToolPresentation {
        ToolPresentation::new(ToolDisplayKind::Agent, "Check agent result")
            .with_summary(&snapshot.description)
            .with_subagent(snapshot.presentation())
            .with_preview(ToolPreviewPolicy::Compact)
    }
}

fn subagent_handle_schema(description: &str) -> Value {
    json!({
        "type": "string",
        "pattern": SUBAGENT_HANDLE_PATTERN,
        "description": description
    })
}

impl SendSubagentMessageTool {
    pub(crate) fn new(runs: SubagentRuns) -> Self {
        Self { runs }
    }

    fn message_presentation() -> ToolPresentation {
        ToolPresentation::new(ToolDisplayKind::Agent, "Send agent guidance")
            .with_preview(ToolPreviewPolicy::Compact)
    }

    fn presentation_for_id(&self, agent_id: &str) -> ToolPresentation {
        let presentation = Self::message_presentation();
        self.runs
            .snapshot(agent_id)
            .map_or(presentation.clone(), |snapshot| {
                presentation
                    .with_summary(&snapshot.description)
                    .with_subagent(snapshot.presentation())
            })
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "the component lifecycle keeps staged effects and their exact inverse recoveries in one activation operation"
)]
#[async_trait::async_trait]
impl Tool for AgentTool {
    fn name(&self) -> &str {
        AGENT_TOOL_NAME
    }

    fn presentation(&self, input: &Value) -> ToolPresentation {
        let background = input
            .get("run_in_background")
            .and_then(Value::as_bool)
            .unwrap_or_else(default_background);
        let mut presentation = Self::execution_presentation(background);
        match input.pointer("/operation/kind").and_then(Value::as_str) {
            Some("continue") => {
                presentation.title = "Continue agent".to_string();
                presentation.running_title = Some("Continuing agent".to_string());
            }
            Some("replace") => {
                presentation.title = "Replace agent".to_string();
                presentation.running_title = Some("Replacing agent".to_string());
            }
            _ => {}
        }
        let role = input
            .pointer("/operation/agent")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| {
                let handle = input.pointer("/operation/handle").and_then(Value::as_str)?;
                self.runs.snapshot(handle).map(|snapshot| snapshot.agent)
            });
        if let Some(description) = input.get("description").and_then(Value::as_str)
            && !description.trim().is_empty()
        {
            if let Some(role) = role.filter(|role| !role.trim().is_empty()) {
                let mut chars = role.trim().chars();
                let role = chars
                    .next()
                    .unwrap()
                    .to_uppercase()
                    .chain(chars)
                    .collect::<String>();
                presentation.title = format!("{role}: {}", description.trim());
            } else {
                presentation.summary = Some(description.trim().to_string());
            }
        }
        presentation
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "operation": {
                    "oneOf": [
                        {
                            "type": "object",
                            "properties": {
                                "kind": {"const": "launch"},
                                "agent": {"type": "string"}
                            },
                            "required": ["kind", "agent"],
                            "additionalProperties": false
                        },
                        {
                            "type": "object",
                            "properties": {
                                "kind": {"const": "continue"},
                                "handle": {"type": "string", "pattern": SUBAGENT_HANDLE_PATTERN}
                            },
                            "required": ["kind", "handle"],
                            "additionalProperties": false
                        },
                        {
                            "type": "object",
                            "properties": {
                                "kind": {"const": "replace"},
                                "handle": {"type": "string", "pattern": SUBAGENT_HANDLE_PATTERN},
                                "agent": {"type": "string"}
                            },
                            "required": ["kind", "handle", "agent"],
                            "additionalProperties": false
                        }
                    ],
                    "description": "Launch a new assignment, continue the same retained worker, or replace a terminal worker with a fresh conversation on the same assignment."
                },
                "step": {
                    "type": "object",
                    "properties": {
                        "index": {"type": "integer", "minimum": 1},
                        "title": {"type": "string"}
                    },
                    "required": ["index", "title"],
                    "additionalProperties": false,
                    "description": "Optional delivery-plan step owned by this attempt."
                },
                "depends_on": {
                    "type": "array",

                    "maxItems": MAX_DEPENDENCIES,

                    "uniqueItems": true,
                    "items": {"type": "string", "pattern": SUBAGENT_HANDLE_PATTERN},
                    "description": "Known prerequisite handles. Active prerequisites keep this attempt queued; it starts after all succeed and receives their completed results."
                },
                "reviews": {
                    "type": "string",
                    "pattern": SUBAGENT_HANDLE_PATTERN,
                    "description": "Completed worker handle whose implementation or plan this fresh independent review checks."
                },
                "brief": {
                    "type": "object",
                    "properties": {
                        "objective": {"type": "string"},
                        "scope": {"type": "string"},
                        "known_findings": {"type": "array", "items": {"type": "string"}},
                        "constraints": {"type": "array", "items": {"type": "string"}},
                        "acceptance_criteria": {"type": "array", "items": {"type": "string"}},
                        "verification": {"type": "array", "items": {"type": "string"}}
                    },
                    "required": ["objective"],
                    "additionalProperties": false
                },
                "description": {
                    "type": "string",
                    "description": "Short 3-5 word activity label shown in the TUI."
                },
                "model": {
                    "type": "string",
                    "description": "Optional configured model name, fuzzy selector, or provider/model selector for a fresh launch or replacement. Omit to use definition or parent defaults."
                },
                "reasoning_level": {
                    "type": "string",
                    "enum": REASONING_LEVELS,
                    "description": "Optional reasoning level for a fresh launch or replacement when the selected definition does not pin one."
                },
                "run_in_background": {
                    "type": "boolean",
                    "default": true,
                    "description": "Return immediately while the child continues (default true); choose background when meaningful parent work can overlap. Set false for justified sequential delegation for quality or context, not speed."
                }
            },
            "required": ["operation", "brief", "description"],
            "additionalProperties": false
        })
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::Execute
    }

    fn contract(&self) -> ToolContract {
        let capability = format!(
            "Capability: starts or continues a session-scoped child in the shared working tree. Work directly by default. Honor explicit delegation requests; otherwise delegate only when concrete parallel benefit, context compression, genuine specialization, or risk-justified independent review outweighs launch, coordination, and integration overhead. Size or separability alone is not enough. Background delegation needs meaningful concurrent parent work, not a token task before waiting. Sequential delegation must justify quality or context benefits, not speed. Give each child a concrete objective, relevant context, scope, and expected result. Children run concurrently up to the limit and overflow queues. Queued/running work is exclusively child-owned: do not duplicate it. The parent must integrate required results and verify the combined outcome. run_in_background defaults to true; explicit false waits for the result. Fresh launch uses a fresh conversation. Continue reuses the terminal worker conversation, including persisted conversation restoration after reopening the same saved session when available. Reopening refreshes current runtime configuration; it does not preserve live processes or automatically resume interrupted work. Revalidate the current workspace. Replace uses a fresh conversation when the assignment needs a different approach. Background completion arrives automatically. Once launched, continue independent work; when blocked on a required result, call wait_for_updates. Do not poll, sleep, or finish before integrating required results. Model and reasoning_level are opt-in for a fresh launch or replacement only. A definition-pinned value wins; otherwise an omitted value inherits the parent. Model accepts configured names, fuzzy selectors, and provider/model selectors. reasoning_level accepts one of: {}; invalid values are rejected before launch. The launchable definitions and the concurrency limit are in the `delegation` runtime section.",
            REASONING_LEVELS.join(", "),
        );
        explicit_contract(
            self,
            "Launch or continue a Mimir subagent. Its final answer is the retained result; request the evidence and verification you need in the brief, not a JSON reporting envelope.",
            &capability,
            &[
                r#"{"operation":{"kind":"launch","agent":"explore"},"brief":{"objective":"Summarize cross-crate authentication flow while I implement the independent audit-log change","verification":["Return a compact map with concrete files and symbols"]},"description":"Map auth flow"}"#,
                r#"{"operation":{"kind":"continue","handle":"agent-3f8b2c"},"brief":{"objective":"Resolve the validation edge case using your retained investigation","scope":"crates/auth/src/validation.rs","verification":["Add and run the focused regression"]},"description":"Correct auth tests","run_in_background":false}"#,
                r#"{"operation":{"kind":"launch","agent":"general-purpose"},"model":"chatgpt/gpt-5.6-terra","reasoning_level":"high","brief":{"objective":"Implement validation regression tests while I update the independent audit-log module","scope":"crates/auth/tests/validation.rs","verification":["Run the focused regression"]},"description":"Test validation"}"#,
                r#"{"operation":{"kind":"launch","agent":"review"},"reviews":"agent-3f8b2c","brief":{"objective":"Independently check the completed authentication change for privilege escalation before release"},"description":"Review high-risk auth change","run_in_background":false}"#,
            ],
            "Use launch for new scope or independent review; continue the same terminal handle for related follow-ups where retained conversation and evidence remain useful, including after reopening the same saved session. Continue does not accept model or reasoning_level; it keeps the retained launch configuration, while a cold rebuild uses current definition and parent defaults. Continue retains the worker role: explore and review remain read-only. Replace with general-purpose when a follow-up needs implementation, or when the strategy was wrong. Steer queued/running handles instead. Reviews are fresh launches against completed targets. depends_on accepts unique exact handles for fan-in. Unknown definitions and relation handles are rejected. If an explicit model cannot be resolved, use a configured suggestion or omit it to inherit. In Plan Mode choose a Plan-eligible definition.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input: AgentInput = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return contract_error(format!("Invalid agent input: {error}")),
        };
        let presentation = ToolPresentationOverride::default();
        if input.description.trim().is_empty() {
            return contract_error("description must not be empty").with_presentation(presentation);
        }

        let launch_overrides = match input.launch_overrides() {
            Ok(configuration) => configuration,
            Err(error) => return contract_error(error).with_presentation(presentation),
        };
        let operation = match input.operation {
            AgentOperation::Launch { agent } if !agent.trim().is_empty() => {
                SelectedOperation::Launch(agent.trim().to_string())
            }
            AgentOperation::Continue { handle } => match validate_subagent_handle(&handle) {
                Ok(handle) => SelectedOperation::Continue(handle.to_string()),
                Err(error) => return contract_error(error).with_presentation(presentation),
            },
            AgentOperation::Replace { handle, agent } if !agent.trim().is_empty() => {
                let handle = match validate_subagent_handle(&handle) {
                    Ok(handle) => handle.to_string(),
                    Err(error) => return contract_error(error).with_presentation(presentation),
                };
                SelectedOperation::Replace {
                    handle,
                    agent: agent.trim().to_string(),
                }
            }
            AgentOperation::Launch { .. } | AgentOperation::Replace { .. } => {
                return contract_error("operation.agent must be a non-empty string")
                    .with_presentation(presentation);
            }
        };

        let brief = match input.brief.normalize() {
            Ok(brief) => brief,
            Err(error) => return contract_error(error).with_presentation(presentation),
        };
        let Some(parent_context) = ctx
            .extensions
            .get::<mimir_agent::DelegationContextSnapshot>()
        else {
            return contract_error("The active parent request did not provide delegation context")
                .with_presentation(presentation);
        };
        let attempt = super::runs::SubagentAttemptRequest {
            brief,
            parent_context: (*parent_context).clone(),
            description: input.description,

            operation: match &operation {
                SelectedOperation::Launch(_) => DelegationOperation::Launch,
                SelectedOperation::Continue(handle) => DelegationOperation::Continue {
                    worker: handle.clone(),
                },
                SelectedOperation::Replace { handle, .. } => DelegationOperation::Replace {
                    worker: handle.clone(),
                },
            },
            relations: input.relations,
            run_in_background: input.run_in_background,
            parent_invocation_deadline: ctx.invocation_deadline,
            parent_invocation_id: ctx.invocation_id.clone(),
        };
        let admitted = match operation {
            SelectedOperation::Launch(agent) | SelectedOperation::Replace { agent, .. } => {
                let request = SubagentRequest {
                    agent,
                    launch_overrides,
                    attempt,
                    plan_mode: ctx.session_mode == mimir_types::SessionMode::Plan,
                };
                match self.runs.launch_request(request) {
                    Ok(run_id) => run_id,
                    Err(error) => return contract_error(error).with_presentation(presentation),
                }
            }
            SelectedOperation::Continue(handle) => {
                match self.runs.continue_handle(&handle, attempt) {
                    Ok(run_id) => run_id,
                    Err(error) => return contract_error(error).with_presentation(presentation),
                }
            }
        };
        let run_id = admitted.id.clone();
        let presentation = presentation
            .with_summary(&admitted.description)
            .with_subagent(admitted.presentation());
        if input.run_in_background {
            return ToolResult::success(Self::background_receipt(
                admitted.status.as_str(),
                &run_id,
                admitted.attempt,
            ))
            .with_presentation(presentation);
        }

        let mut cancellation_guard =
            ForegroundCancellationGuard::new(self.runs.clone(), run_id.clone(), admitted.attempt);
        let outcome = tokio::select! {
            result = self.runs.wait(&run_id) => result,
            () = invocation_deadline(ctx.invocation_deadline) => {
                return ToolResult::error(format!("Subagent {run_id} did not finish before the parent invocation deadline"))
                    .with_presentation(presentation.clone());
            }
            () = ctx.cancel_token.cancelled() => {
                return ToolResult::error(format!("Subagent {run_id} was cancelled"))
                    .with_presentation(presentation.clone());
            }
        };

        cancellation_guard.disarm();
        outcome_result(outcome, presentation, true)
    }
}

#[async_trait::async_trait]
impl Tool for GetSubagentResultTool {
    fn name(&self) -> &str {
        GET_SUBAGENT_RESULT_TOOL_NAME
    }

    fn presentation(&self, input: &Value) -> ToolPresentation {
        input
            .get("agent_id")
            .and_then(Value::as_str)
            .map_or_else(Self::result_presentation, |agent_id| {
                self.presentation_for_id(agent_id)
            })
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "agent_id": subagent_handle_schema("Subagent handle beginning with `agent-`, returned by the agent tool. Never use a shell session_id.")
            },
            "required": ["agent_id"],
            "additionalProperties": false
        })
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn contract(&self) -> ToolContract {
        explicit_contract(
            self,
            "Retrieve a subagent's retained result.",
            "Capability: returns the full retained output for a session worker handle. An active run returns one status snapshot without blocking. Foreground launches already return their result directly, and background completion is announced automatically. Retrieve after completion when the preview was truncated. To wait for completion, call wait_for_updates instead. Do not poll repeatedly or pair this tool with sleeps.",
            &[r#"{"agent_id":"agent-3f8b2c"}"#],
            "Use the exact agent_id from the launch result or completion notification. A successful terminal retrieval consumes the redundant automatic follow-up while retaining the result for later recovery. Do not retrieve again unless prior output was compacted or unavailable. Completed, failed, deadline, stopped, and interrupted handles may be continued with the agent tool; queued or running handles must be steered instead.",
        )
    }

    async fn execute(&self, input: Value, _ctx: &ToolContext) -> ToolResult {
        let input: ResultInput = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return contract_error(format!("Invalid result input: {error}")),
        };

        let agent_id = match validate_subagent_handle(&input.agent_id) {
            Ok(agent_id) => agent_id.to_string(),
            Err(error) => {
                return contract_error(error);
            }
        };
        match self.runs.outcome(&agent_id) {
            Ok(Some(outcome)) => {
                let include_usage = self.runs.claim_completion(&agent_id);
                outcome_result(
                    Ok(outcome),
                    ToolPresentationOverride::default(),
                    include_usage,
                )
            }
            Ok(None) => match self.runs.snapshot(&agent_id) {
                Some(snapshot) => {
                    let timing = snapshot.remaining.map_or_else(
                        || {
                            format!(
                                "{} elapsed",
                                crate::duration::format_duration(snapshot.elapsed)
                            )
                        },
                        |remaining| {
                            format!("{} remaining", crate::duration::format_duration(remaining))
                        },
                    );
                    ToolResult::success(format!(
                        "Subagent {} is {}: {} ({timing}, phase {}, {} tool uses).",
                        agent_id,
                        snapshot.status.as_str(),
                        snapshot.activity,
                        snapshot.phase,
                        snapshot.tool_uses
                    ))
                    .with_presentation(Self::status_presentation(&snapshot).into())
                }
                None => contract_error(format!("Unknown subagent '{agent_id}'")),
            },
            Err(error) => contract_error(error),
        }
    }
}

impl WaitForUpdatesTool {
    pub(crate) fn new(runs: SubagentRuns) -> Self {
        Self { runs }
    }

    fn presentation() -> ToolPresentation {
        ToolPresentation::new(ToolDisplayKind::Generic, "Wait for updates")
            .with_running_title("Waiting for updates")
            .with_preview(ToolPreviewPolicy::Compact)
            .quiet()
    }

    /// Prefers source counts over signal flags, which may be stale.
    fn pending(
        &self,
        signal: &mimir_tools::BoundarySignal,
        notices: Option<&crate::runtime::notices::SessionNotices>,
    ) -> Vec<String> {
        let mut pending = Vec::new();
        if signal.pending().steering {
            pending.push("user guidance".to_string());
        }
        let completions = self.runs.pending_completion_count();
        if completions > 0 {
            pending.push(counted(completions, "subagent completion"));
        }
        let notices = notices.map_or(0, crate::runtime::notices::SessionNotices::waking);
        if notices > 0 {
            pending.push(counted(notices, "plugin wake notice"));
        }
        pending
    }

    fn active_workers(&self) -> usize {
        self.runs
            .snapshots()
            .iter()
            .filter(|snapshot| snapshot.background && !snapshot.status.is_terminal())
            .count()
    }
}

fn counted(count: usize, noun: &str) -> String {
    if count == 1 {
        format!("1 {noun}")
    } else {
        format!("{count} {noun}s")
    }
}

#[async_trait::async_trait]
impl Tool for WaitForUpdatesTool {
    fn name(&self) -> &str {
        WAIT_FOR_UPDATES_TOOL_NAME
    }

    fn presentation(&self, _input: &Value) -> ToolPresentation {
        Self::presentation()
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "timeout_seconds": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": WAIT_FOR_UPDATES_MAX_SECONDS,
                    "default": WAIT_FOR_UPDATES_DEFAULT_SECONDS,
                    "description": "Longest wait before returning with no update. Background work continues after a timeout."
                }
            },
            "additionalProperties": false
        })
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn contract(&self) -> ToolContract {
        explicit_contract(
            self,
            "Wait for user guidance, subagent completions, or plugin wake notices.",
            "Capability: blocks until input for this session is ready, then returns what is pending; that input is delivered with this result at the next model boundary. Returns at once when something is already pending, and otherwise on user guidance, a background subagent completion, a plugin wake notice, timeout (default 900 s, maximum 3600 s), or cancellation. Use it only when no useful independent work remains; it replaces polling, sleeps, and repeated status checks. A timeout leaves background work running.",
            &["{}", r#"{"timeout_seconds":300}"#],
            "Read the delivered input before acting. After a timeout, decide whether waiting is still useful before calling again.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input: WaitForUpdatesInput = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return contract_error(format!("Invalid wait input: {error}")),
        };
        let seconds = input
            .timeout_seconds
            .unwrap_or(WAIT_FOR_UPDATES_DEFAULT_SECONDS);
        if !(1..=WAIT_FOR_UPDATES_MAX_SECONDS).contains(&seconds) {
            return contract_error(format!(
                "timeout_seconds must be 1–{WAIT_FOR_UPDATES_MAX_SECONDS}"
            ));
        }
        let Some(signal) = ctx.extensions.get::<mimir_tools::BoundarySignal>() else {
            return contract_error(
                "wait_for_updates is available only to the session's root agent".to_string(),
            );
        };
        let notices = ctx
            .extensions
            .get::<crate::runtime::notices::SessionNotices>();
        let presentation = Self::presentation();
        let deadline =
            tokio::time::Instant::now() + std::time::Duration::from_secs(u64::from(seconds));
        loop {
            // Observe before checking sources so a racing signal still wakes this wait.
            let observed = signal.generation();
            let pending = self.pending(&signal, notices.as_deref());
            if !pending.is_empty() {
                return ToolResult::success(format!(
                    "Updates are ready: {}. They are delivered with this result; read them before acting.",
                    pending.join(", ")
                ))
                .with_presentation(presentation.with_summary(pending.join(", ")).into());
            }
            tokio::select! {
                biased;
                () = ctx.cancel_token.cancelled() => {
                    return ToolResult::error("Stopped waiting for updates; background work continues")
                        .with_presentation(presentation.into());
                }
                () = invocation_deadline(ctx.invocation_deadline) => {
                    return ToolResult::error("Stopped waiting at the parent invocation deadline; background work continues")
                        .with_presentation(presentation.into());
                }
                () = tokio::time::sleep_until(deadline) => {
                    return ToolResult::success(format!(
                        "No updates arrived within {seconds}s; {} still active. Continue useful work, or wait again only if the next step still depends on an update.",
                        counted(self.active_workers(), "background subagent")
                    ))
                    .with_presentation(presentation.with_summary("no updates").into());
                }
                () = signal.changed_after(observed) => {}
            }
        }
    }
}

async fn invocation_deadline(deadline: Option<mimir_tools::InvocationDeadline>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline.instant()).await,
        None => std::future::pending().await,
    }
}

#[async_trait::async_trait]
impl Tool for SendSubagentMessageTool {
    fn name(&self) -> &str {
        SEND_SUBAGENT_MESSAGE_TOOL_NAME
    }

    fn presentation(&self, input: &Value) -> ToolPresentation {
        input
            .get("agent_id")
            .and_then(Value::as_str)
            .map_or_else(Self::message_presentation, |agent_id| {
                self.presentation_for_id(agent_id)
            })
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "agent_id": subagent_handle_schema("Queued or running subagent handle beginning with `agent-`. Never use a shell session_id."),
                "attempt": {"type": "integer", "minimum": 1, "maximum": u32::MAX, "description": "Exact attempt from that worker's admission receipt or session-worker snapshot. Never substitute a newer attempt automatically."},
                "message": {"type": "string", "description": "New facts, constraints, or corrected direction."}
            },
            "required": ["agent_id", "attempt", "message"],
            "additionalProperties": false
        })
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn contract(&self) -> ToolContract {
        explicit_contract(
            self,
            "Steer a queued or running subagent at its next safe boundary.",
            "Capability: queues material facts, constraints, or corrected direction for one exact queued or running child attempt. Queued guidance is retained before the child's first model request; running guidance is consumed at its next safe boundary without cancelling active work. A queued acknowledgement confirms enqueue, not that the child has read it. Send a concise, self-contained message only when new information changes the task. This tool does not launch, stop, or resume a subagent. Expected lifecycle races return structured not_delivered outcomes, not tool errors.",
            &[
                r#"{"agent_id":"agent-3f8b2c","attempt":1,"message":"Keep the public API unchanged and run the auth integration test before returning."}"#,
            ],
            "Require the exact agent_id and attempt from the admission receipt or session-worker snapshot. Missing or invalid attempts, unknown handles, and empty messages are errors. not_delivered includes reason, current_attempt, current_status, and action: terminal means retrieve/integrate the result and explicitly continue only if needed; finalizing means wait for completion rather than retrying; attempt_changed means reassess the newer attempt, never blindly resend to it. No message is enqueued on not_delivered.",
        )
    }

    async fn execute(&self, input: Value, _ctx: &ToolContext) -> ToolResult {
        let input: MessageInput = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return contract_error(format!("Invalid message input: {error}")),
        };

        let agent_id = match validate_subagent_handle(&input.agent_id) {
            Ok(agent_id) => agent_id.to_string(),
            Err(error) => {
                return contract_error(error);
            }
        };
        if input.message.trim().is_empty() {
            return contract_error("message must not be empty");
        }
        match self.runs.steer(
            &agent_id,
            input.attempt.get(),
            input.message,
            super::runs::ControlSource::Parent,
        ) {
            Ok(delivery) => {
                use super::runs::AttemptRefusal;
                let (status, reason, action) = match delivery.refused {
                    None => (
                        "queued",
                        None,
                        "Guidance is queued for the next safe boundary; this does not confirm it has been read.",
                    ),
                    Some(AttemptRefusal::AttemptChanged) => (
                        "not_delivered",
                        Some("attempt_changed"),
                        "Reassess the current attempt and whether this guidance still applies. Do not blindly resend using a newer attempt.",
                    ),
                    Some(AttemptRefusal::Terminal) => (
                        "not_delivered",
                        Some("terminal"),
                        "Retrieve and integrate the result if needed. Use agent operation=continue with a new brief only for a necessary related follow-up.",
                    ),
                    Some(AttemptRefusal::Finalizing) => (
                        "not_delivered",
                        Some("finalizing"),
                        "Wait for its completion with wait_for_updates, then integrate the result. Do not retry steering this attempt.",
                    ),
                };
                ToolResult::success(
                    json!({
                        "status": status,
                        "agent_id": agent_id,
                        "attempt": input.attempt.get(),
                        "current_attempt": delivery.snapshot.attempt,
                        "current_status": delivery.snapshot.status.as_str(),
                        "reason": reason,
                        "action": action,
                    })
                    .to_string(),
                )
                .with_presentation(
                    Self::message_presentation()
                        .with_subagent(delivery.snapshot.presentation())
                        .with_title(if delivery.refused.is_some() {
                            "Agent guidance not delivered"
                        } else {
                            "Agent guidance queued"
                        })
                        .into(),
                )
            }
            Err(error) => {
                contract_error(error).with_presentation(self.presentation_for_id(&agent_id).into())
            }
        }
    }
}

fn terminal_status_note(snapshot: &super::runs::SubagentSnapshot) -> String {
    let operation = json!({"kind": "continue", "handle": snapshot.id});
    format!(
        "Subagent {} attempt {} is {} (terminal). send_subagent_message cannot resume this worker. For a related follow-up, use agent with \"operation\":{operation} plus a new brief and description; this explicitly continues the retained conversation. No restart happens automatically.",
        snapshot.id,
        snapshot.attempt,
        snapshot.status.as_str(),
    )
}

fn outcome_result(
    outcome: Result<super::runs::SubagentOutcome, String>,
    presentation: ToolPresentationOverride,
    include_usage: bool,
) -> ToolResult {
    match outcome {
        Ok(outcome) => {
            let completed = outcome.snapshot.status == SubagentRunStatus::Completed;
            let summary = outcome.snapshot.description.clone();
            let presentation = presentation
                .with_summary(summary)
                .with_subagent(outcome.snapshot.presentation());
            let mut content = terminal_status_note(&outcome.snapshot);
            if !completed {
                let error = outcome
                    .error
                    .unwrap_or_else(|| "No additional error detail was returned.".to_string());
                content.push_str("\n\n");
                content.push_str(&error);
            }
            let usage = outcome.usage;
            let result = outcome.result.unwrap_or_default();
            if !result.is_empty() {
                content.push_str("\n\n");
                content.push_str(&result);
            }
            let mut metadata = serde_json::Map::new();
            if include_usage {
                metadata.insert(
                    mimir_types::SUBAGENT_USAGE_METADATA_KEY.to_string(),
                    serde_json::json!(usage),
                );
            }
            let result = if completed {
                ToolResult::success(content)
            } else {
                ToolResult::error(content)
            }
            .with_presentation(presentation);
            if metadata.is_empty() {
                result
            } else {
                result.with_metadata(serde_json::Value::Object(metadata))
            }
        }
        Err(error) => contract_error(error).with_presentation(presentation),
    }
}

fn contract_error(message: impl Into<String>) -> ToolResult {
    ToolResult::error(message).with_retry_policy(ToolRetryPolicy::ContractRejected)
}

struct ForegroundCancellationGuard {
    runs: SubagentRuns,
    run_id: String,
    attempt: u32,
    armed: bool,
}

impl ForegroundCancellationGuard {
    fn new(runs: SubagentRuns, run_id: String, attempt: u32) -> Self {
        Self {
            runs,
            run_id,
            attempt,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ForegroundCancellationGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.runs.stop(
                &self.run_id,
                self.attempt,
                super::runs::ControlSource::Parent,
            );
        }
    }
}
