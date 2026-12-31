// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::time::Duration;

use mimir_agent::{ExecutionBudgetSource, ExecutionWindow, RunInput};

use crate::commands::GoalGuidance;
use mimir_types::{
    GoalCause, GoalContext, GoalController, GoalCriterion, GoalId, GoalPhase, GoalRecord,
    GoalTerms, PromptIntent, TaskIntent,
};

#[derive(Debug, Clone)]
struct ActiveGoal {
    context: GoalContext,
    window: Option<ExecutionWindow>,
}

#[derive(Debug, Clone)]
pub(crate) struct PreparedGoal {
    active: ActiveGoal,
    input: RunInput,
}

impl PreparedGoal {
    pub(crate) fn input(&self) -> RunInput {
        self.input.clone()
    }
}

#[derive(Debug, Default)]
pub(crate) struct GoalRuntime {
    active: Option<ActiveGoal>,
}

impl GoalRuntime {
    pub(crate) fn is_active(&self) -> bool {
        self.record()
            .is_some_and(|record| !record.phase.is_terminal())
    }

    pub(crate) fn context(&self) -> Option<GoalContext> {
        self.active.as_ref().map(|active| active.context.clone())
    }

    pub(crate) fn window(&self) -> Option<ExecutionWindow> {
        self.active
            .as_ref()
            .and_then(|active| active.window.clone())
    }

    pub(crate) fn record(&self) -> Option<GoalRecord> {
        self.active
            .as_ref()
            .and_then(|active| active.context.controller.snapshot())
    }

    pub(crate) fn restore_projection(&mut self, record: Option<GoalRecord>) {
        let Some(record) = record else {
            self.active = None;
            return;
        };
        let id = record.id.clone();
        let controller = GoalController::restored(record);
        if let Some(record) = controller.snapshot()
            && record.phase == GoalPhase::Active
        {
            let _ = controller.pause(
                record.revision,
                GoalCause::Restart,
                Some("Goal execution was interrupted by restart".to_string()),
            );
        }
        self.active = Some(ActiveGoal {
            context: GoalContext::with_controller(id, controller),
            window: None,
        });
    }

    pub(crate) fn prepare(
        &self,
        input: RunInput,
        done_when: Vec<String>,
        max_rounds: Option<std::num::NonZeroU32>,
        outer_timeout: Option<Duration>,
    ) -> Result<PreparedGoal, &'static str> {
        if let Some(reason) = mimir_types::GoalControlAction::Start.refusal(self.record().as_ref())
        {
            return Err(reason);
        }
        let terms = GoalTerms::new(input.visible_text(), done_when, max_rounds)?;
        let id = GoalId::new(format!("goal-{}", mimir_memory::new_session_id()));
        let record = GoalRecord {
            id: id.clone(),
            revision: 1,
            objective: terms.objective().to_string(),
            done_when: terms
                .done_when()
                .iter()
                .map(|criterion| GoalCriterion::unmet(criterion.as_str()))
                .collect(),
            phase: GoalPhase::Active,
            cause: GoalCause::Started,
            reason: None,
            review_gap: None,
            work_rounds_started: 1,
            completion: None,
            max_rounds: terms.max_rounds(),
            started_at: chrono::Utc::now().to_rfc3339(),
            alternative: None,
            accepted_alternatives: Vec::new(),
        };
        let context = GoalContext::with_controller(id, GoalController::new(record));
        Ok(prepared(
            context,
            execution_window(outer_timeout),
            input.with_prompt_intent(PromptIntent::Ask),
        ))
    }

    pub(crate) fn resume(
        &self,
        guidance: Option<GoalGuidance>,
        outer_timeout: Option<Duration>,
        expected_revision: Option<u64>,
    ) -> Result<PreparedGoal, &'static str> {
        let active = self
            .active
            .as_ref()
            .ok_or("No goal is available to resume")?;
        let record = active
            .context
            .controller
            .snapshot()
            .ok_or("Goal state is unavailable")?;
        if let Some(reason) = mimir_types::GoalControlAction::Resume.refusal(Some(&record)) {
            return Err(reason);
        }
        let controller = GoalController::restored(record.clone());
        let revision = expected_revision.unwrap_or(record.revision);
        let text = match guidance {
            None => controller.resume(revision).map(|_| String::new()),
            Some(GoalGuidance::Text(text)) => controller.resume(revision).map(|_| text),
            Some(GoalGuidance::AcceptAlternative) => {
                controller.accept_alternative(revision).map(|resumed| {
                    format!(
                        "I accept your alternative: {}. Carry it out and continue the goal on that basis.",
                        resumed.accepted_alternatives.last().expect("accepted alternative")
                    )
                })
            }
        }
        .map_err(|_| "Goal resume transition failed")?;
        Ok(prepared(
            GoalContext::with_controller(record.id, controller),
            execution_window(outer_timeout),
            RunInput::new(text).with_prompt_intent(PromptIntent::Continue),
        ))
    }

    pub(crate) fn route_prompt(&self, input: RunInput) -> RunInput {
        if self
            .record()
            .is_some_and(|record| record.phase == GoalPhase::Active)
            && self.active.as_ref().is_some_and(|active| {
                active
                    .window
                    .as_ref()
                    .is_none_or(|window| !window.remaining().is_zero())
            })
        {
            self.preserve(input)
        } else if input.prompt_intent() == PromptIntent::RealtimeFollowUp
            && matches!(input.task_intent(), TaskIntent::Goal { .. })
        {
            input.with_task_intent(TaskIntent::Task)
        } else {
            input
        }
    }

    pub(crate) fn edit(
        &self,
        edit: impl FnOnce(&GoalRecord) -> Result<GoalTerms, &'static str>,
        expected_revision: Option<u64>,
    ) -> Result<GoalRecord, &'static str> {
        let active = self.active.as_ref().ok_or("No goal is available to edit")?;
        let record = active
            .context
            .controller
            .snapshot()
            .ok_or("Goal state is unavailable")?;
        let terms = edit(&record)?;
        active
            .context
            .controller
            .edit(expected_revision.unwrap_or(record.revision), terms)
            .map_err(|_| "Goal edit transition failed")
    }

    pub(crate) fn pause(&self, expected_revision: Option<u64>) -> Result<GoalRecord, &'static str> {
        let active = self
            .active
            .as_ref()
            .ok_or("No goal is available to pause")?;
        let record = active
            .context
            .controller
            .snapshot()
            .ok_or("Goal state is unavailable")?;
        active
            .context
            .controller
            .pause(
                expected_revision.unwrap_or(record.revision),
                GoalCause::UserPaused,
                None,
            )
            .map_err(|_| "Goal pause transition failed")
    }

    pub(crate) fn clear_record(
        &self,
        expected_revision: Option<u64>,
    ) -> Result<GoalRecord, &'static str> {
        let active = self
            .active
            .as_ref()
            .ok_or("No goal is available to clear")?;
        let record = active
            .context
            .controller
            .snapshot()
            .ok_or("Goal state is unavailable")?;
        active
            .context
            .controller
            .clear(expected_revision.unwrap_or(record.revision))
            .map_err(|_| "Goal clear transition failed")
    }

    pub(crate) fn pause_for_manual_cancel(&self) -> Result<(), &'static str> {
        let Some(active) = &self.active else {
            return Ok(());
        };
        let record = active
            .context
            .controller
            .snapshot()
            .ok_or("Goal state is unavailable")?;
        if record.phase != mimir_types::GoalPhase::Active {
            return Ok(());
        }
        active
            .context
            .controller
            .pause(record.revision, GoalCause::Manual, None)
            .map(|_| ())
            .map_err(|_| "Goal cancellation transition failed")
    }

    pub(crate) fn commit(&mut self, prepared: PreparedGoal) {
        self.active = Some(prepared.active);
    }

    pub(crate) fn preserve(&self, input: RunInput) -> RunInput {
        let Some(active) = &self.active else {
            return input;
        };
        let mut input = input
            .with_task_intent(TaskIntent::Goal {
                goal: active.context.clone(),
            })
            .with_prompt_intent(PromptIntent::RealtimeFollowUp);
        if let Some(window) = &active.window
            && input
                .execution_window()
                .is_none_or(|explicit| window.deadline() < explicit.deadline())
        {
            input = input.with_execution_window(window.clone());
        }
        input
    }

    pub(crate) fn finish(&mut self) -> Option<GoalId> {
        self.active
            .as_ref()
            .filter(|_| {
                self.record()
                    .is_some_and(|record| record.phase.is_terminal())
            })
            .map(|active| active.context.id.clone())
    }
}

fn prepared(
    context: GoalContext,
    window: Option<ExecutionWindow>,
    input: RunInput,
) -> PreparedGoal {
    let mut input = input.with_task_intent(TaskIntent::Goal {
        goal: context.clone(),
    });
    if let Some(window) = &window {
        input = input.with_execution_window(window.clone());
    }
    PreparedGoal {
        active: ActiveGoal { context, window },
        input,
    }
}

fn execution_window(outer_timeout: Option<Duration>) -> Option<ExecutionWindow> {
    outer_timeout.map(|outer| ExecutionWindow::new(outer, ExecutionBudgetSource::ConfiguredRoot))
}
