// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use async_trait::async_trait;
use mimir_types::{
    GoalCause, GoalCompletion, GoalContext, GoalPhase, GoalRecord, GoalRequirement, GoalStop,
    GoalVerdict,
};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolDisplayKind, ToolPresentation,
    ToolResult, ToolRetryPolicy,
};

fn rejected(message: impl Into<String>) -> ToolResult {
    ToolResult::error(message.into()).with_retry_policy(ToolRetryPolicy::ContractRejected)
}

#[expect(
    clippy::result_large_err,
    reason = "the missing-goal case is returned directly as the tool's rejection result"
)]
fn goal(ctx: &ToolContext) -> Result<std::sync::Arc<GoalContext>, ToolResult> {
    ctx.extensions
        .get::<GoalContext>()
        .ok_or_else(|| rejected(
            "No goal is active. Goal tools apply only to a /goal run; finish ordinary work, including an accepted plan, with a normal answer.",
        ))
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum UpdateGoalAction {
    Pause,
    Blocked,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UpdateGoalInput {
    action: UpdateGoalAction,
    need: String,
    #[serde(default)]
    alternative: Option<String>,
}

pub struct UpdateGoalTool;

#[async_trait]
impl Tool for UpdateGoalTool {
    fn name(&self) -> &str {
        crate::tool_names::UPDATE_GOAL
    }

    fn presentation(&self, input: &Value) -> ToolPresentation {
        let title = if input.get("action").and_then(Value::as_str) == Some("blocked") {
            "Block goal"
        } else {
            "Pause goal"
        };
        ToolPresentation::new(ToolDisplayKind::Status, title)
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::None
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "action": {"type": "string", "enum": ["pause", "blocked"]},
                "need": {
                    "type": "string",
                    "minLength": 1,
                    "description": "What you need from the user: the decision, access or input, and why the goal cannot continue without it."
                },
                "alternative": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Optional. Work you will do yourself instead if the user agrees, written as your own action, such as \"Test against the public mirror instead of the gated model\". Offer it only when it changes what the goal delivers or verifies. Omit it when the only way forward is for the user to provide or decide something; put that in need. If the user accepts it, the goal resumes on that basis."
                }
            },
            "required": ["action", "need"]
        })
    }

    fn contract(&self) -> ToolContract {
        crate::compact_contract(
            self,
            "Only during a /goal run, shown by the goal_execution runtime section. Stops the goal until the user responds. Pause it when continuing would need an unsafe or irreversible guess; block it on a confirmed external prerequisite such as missing access. Never stop for difficulty, an actionable failure, or a reversible choice within the goal: make that choice yourself and note it as an assumption.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input = match serde_json::from_value::<UpdateGoalInput>(input) {
            Ok(input) => input,
            Err(error) => return rejected(format!("Invalid update_goal input: {error}")),
        };
        let need = input.need.trim().to_string();
        if need.is_empty() {
            return rejected("need must not be empty");
        }
        let alternative = input
            .alternative
            .map(|text| text.trim().to_string())
            .filter(|text| !text.is_empty());
        let goal = match goal(ctx) {
            Ok(goal) => goal,
            Err(result) => return result,
        };
        let Some(record) = goal.controller.snapshot() else {
            return rejected("Goal state is unavailable");
        };
        let (stop, state) = match input.action {
            UpdateGoalAction::Pause => (GoalStop::Pause, "paused"),
            UpdateGoalAction::Blocked => (GoalStop::Block, "blocked"),
        };
        match goal
            .controller
            .ask_user(record.revision, stop, need.clone(), alternative)
        {
            Ok(record) => ToolResult::success(format!("Goal {state}: {need}"))
                .with_metadata(json!({ GOAL_DETAILS_KEY: record })),
            Err(error) => rejected(error),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FinishGoalInput {
    checklist: Vec<GoalRequirement>,
    #[serde(default)]
    limitations: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GoalReviewError {
    TimeLimit,
    Failed(String),
}

impl std::fmt::Display for GoalReviewError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TimeLimit => formatter.write_str("the run reached its time limit"),
            Self::Failed(message) => formatter.write_str(message),
        }
    }
}

/// A completion review that the runner performs while `finish_goal` waits.
pub struct GoalReviewRequest {
    pub goal: GoalRecord,
    pub checklist: Vec<GoalRequirement>,
    pub limitations: Option<String>,
    pub reply: tokio::sync::oneshot::Sender<Result<GoalVerdict, GoalReviewError>>,
}

/// The runner serves each request inside the await of the batch that holds this port.
#[derive(Clone)]
pub struct GoalReviewPort(tokio::sync::mpsc::UnboundedSender<GoalReviewRequest>);

impl GoalReviewPort {
    #[must_use]
    pub fn channel() -> (
        Self,
        tokio::sync::mpsc::UnboundedReceiver<GoalReviewRequest>,
    ) {
        let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
        (Self(sender), receiver)
    }

    async fn review(
        &self,
        goal: GoalRecord,
        checklist: Vec<GoalRequirement>,
        limitations: Option<String>,
    ) -> Result<GoalVerdict, GoalReviewError> {
        let (reply, verdict) = tokio::sync::oneshot::channel();
        self.0
            .send(GoalReviewRequest {
                goal,
                checklist,
                limitations,
                reply,
            })
            .map_err(|_| GoalReviewError::Failed("the completion review is not running".into()))?;
        verdict.await.map_err(|_| {
            GoalReviewError::Failed("the completion review ended without a verdict".into())
        })?
    }
}

pub const GOAL_DETAILS_KEY: &str = "goal";

const CLOSING_REPORT_REQUEST: &str = "The completion review accepted every requirement; the goal is complete. Write your closing report to the user now, as your final answer in Markdown:\n## Outcome\nWhat now works, in a sentence or two.\n## What changed\nBy area, naming the key files, and commits if you made any.\n## Verification\nThe commands or checks you ran and what they showed.\n## Decisions and assumptions\nChoices you made without the user.\n## Limitations and follow-ups\nAnything incomplete, risky, or worth doing next; say so plainly when there is nothing.\nReport only what the work shows.";

type IncompleteChildren = std::sync::Arc<dyn Fn(&mimir_types::GoalId) -> Vec<String> + Send + Sync>;

pub struct FinishGoalTool {
    incomplete_children: IncompleteChildren,
}

impl FinishGoalTool {
    pub fn new(
        incomplete_children: impl Fn(&mimir_types::GoalId) -> Vec<String> + Send + Sync + 'static,
    ) -> Self {
        Self {
            incomplete_children: std::sync::Arc::new(incomplete_children),
        }
    }
}

#[async_trait]
impl Tool for FinishGoalTool {
    fn name(&self) -> &str {
        crate::tool_names::FINISH_GOAL
    }

    fn presentation(&self, _input: &Value) -> ToolPresentation {
        ToolPresentation::new(ToolDisplayKind::Answer, "Review goal completion")
            .with_running_title("Reviewing goal completion")
            .with_preview(crate::ToolPreviewPolicy::Compact)
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::None
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "checklist": {
                    "type": "array",
                    "minItems": 1,
                    "description": "Every requirement of the objective, in the user's terms, each with the evidence that shows it is met.",
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "requirement": {"type": "string", "minLength": 1},
                            "evidence": {
                                "type": "string",
                                "minLength": 1,
                                "description": "Observed results: commands and their output, tests, files, or sources."
                            }
                        },
                        "required": ["requirement", "evidence"]
                    }
                },
                "limitations": {
                    "type": "string",
                    "description": "Known gaps or caveats that do not block the objective."
                }
            },
            "required": ["checklist"]
        })
    }

    fn contract(&self) -> ToolContract {
        crate::explicit_contract(
            self,
            "Only during a /goal run, shown by the goal_execution runtime section: ask an independent reviewer to confirm the goal is complete. Ordinary requests and accepted plans end with a normal answer instead.",
            "Call alone, after verifying the whole objective. List every requirement of the objective in the user's terms with the evidence you observed for it. The reviewer checks each entry against the tool results in the conversation. On acceptance the goal completes and you write the closing report; otherwise the result names one gap to close before calling again.",
            &[
                r#"{"checklist":[{"requirement":"`mimir export` writes CSV","evidence":"cargo run -- export --format csv wrote out.csv; header and 3 rows checked"},{"requirement":"Existing JSON export unchanged","evidence":"cargo test export:: passed (14 tests)"}]}"#,
            ],
            "Evidence must come from observed results, not intentions. When the result names a gap, fix and verify it before calling again.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input = match serde_json::from_value::<FinishGoalInput>(input) {
            Ok(input) => input,
            Err(error) => return rejected(format!("Invalid finish_goal input: {error}")),
        };
        let checklist = input
            .checklist
            .into_iter()
            .map(|entry| GoalRequirement {
                requirement: entry.requirement.trim().to_string(),
                evidence: entry.evidence.trim().to_string(),
            })
            .collect::<Vec<_>>();
        if checklist.is_empty()
            || checklist
                .iter()
                .any(|entry| entry.requirement.is_empty() || entry.evidence.is_empty())
        {
            return rejected("checklist needs at least one requirement, each with evidence");
        }
        let limitations = input
            .limitations
            .map(|text| text.trim().to_string())
            .filter(|text| !text.is_empty());
        let goal = match goal(ctx) {
            Ok(goal) => goal,
            Err(result) => return result,
        };
        let incomplete_children = (self.incomplete_children)(&goal.id);
        if !incomplete_children.is_empty() {
            return rejected(format!(
                "Goal-owned subagent work is still active: {}",
                incomplete_children.join(", ")
            ));
        }
        let Some(record) = goal.controller.snapshot() else {
            return rejected("Goal state is unavailable");
        };
        if record.phase != GoalPhase::Active {
            return rejected("finish_goal requires an active goal");
        }
        let Some(port) = ctx.extensions.get::<GoalReviewPort>() else {
            return rejected("The completion review is unavailable for this call");
        };
        let verdict = tokio::select! {
            biased;
            () = ctx.cancel_token.cancelled() => return ToolResult::error("Cancelled"),
            verdict = port.review(record.clone(), checklist.clone(), limitations.clone()) => verdict,
        };
        if verdict.is_err() && ctx.cancel_token.is_cancelled() {
            return ToolResult::error("Cancelled");
        }
        let applied = match &verdict {
            Ok(verdict) => goal.controller.review(
                record.revision,
                verdict.clone(),
                GoalCompletion {
                    checklist,
                    limitations,
                    completed_at: chrono::Utc::now().to_rfc3339(),
                },
            ),
            Err(GoalReviewError::TimeLimit) => {
                goal.controller
                    .pause(record.revision, GoalCause::TimeLimit, None)
            }
            Err(GoalReviewError::Failed(error)) => goal.controller.pause(
                record.revision,
                GoalCause::ReviewUnavailable,
                Some(error.clone()),
            ),
        };
        let record = match applied {
            Ok(record) => record,
            Err(error) => {
                return rejected(format!("The goal changed during the review: {error}"));
            }
        };
        // The transcript renders an accepted goal's card from this record.
        let metadata = json!({ GOAL_DETAILS_KEY: record });
        match verdict.as_ref().map(GoalVerdict::gap) {
            Ok(None) => ToolResult::success("Accepted.")
                .with_model_guidance(CLOSING_REPORT_REQUEST)
                .with_metadata(metadata),
            Ok(Some(gap)) => ToolResult::success(format!(
                "Not complete yet: {gap}\nClose this gap and verify it, then call finish_goal again."
            ))
            .with_metadata(metadata),
            Err(GoalReviewError::TimeLimit) => ToolResult::error(
                "The run reached its time limit during the completion review; the goal is paused.",
            )
            .with_metadata(metadata),
            Err(GoalReviewError::Failed(error)) => ToolResult::error(format!(
                "The completion review could not run ({error}); the goal is paused until the user resumes it."
            ))
            .with_metadata(metadata),
        }
    }
}
