// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::fmt;
use std::sync::Arc;

use color_eyre::eyre::{Result, eyre};
use mimir_agent::events::{RunEvent, SessionEvent, TreeEvent};
use mimir_agent::{Agent, AgentStream, RunInput, SessionMode, TreeNavigationRequest};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ActiveStreamKind {
    AgentTurn,
    TreeNavigation,
}

#[derive(Default)]
pub struct MimirSession {
    agent: Option<Arc<Agent>>,
    stream_control: Option<mimir_agent::AgentStreamControl>,
    stream_kind: Option<ActiveStreamKind>,

    stream_goal: Option<mimir_types::GoalId>,

    cancelling_stream: bool,

    goal: crate::goal::GoalRuntime,

    finished_goal: Option<mimir_types::GoalId>,
}

impl MimirSession {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn attach_agent(&mut self, agent: Arc<Agent>) {
        self.hard_cancel();
        self.agent = Some(agent);
    }

    pub const fn has_agent(&self) -> bool {
        self.agent.is_some()
    }

    pub(crate) fn agent(&self) -> Option<Arc<Agent>> {
        self.agent.clone()
    }

    pub fn set_mode(&self, mode: SessionMode) {
        if let Some(agent) = &self.agent {
            agent.set_mode(mode);
        }
    }

    pub(crate) fn lower_goal(
        &mut self,
        command: crate::commands::GoalCommand,
        start_input: Option<mimir_agent::RunInput>,
        outer_timeout: Option<std::time::Duration>,
        expected_revision: Option<u64>,
    ) -> Result<crate::goal::GoalAction, &'static str> {
        let preempts_root = matches!(
            &command,
            crate::commands::GoalCommand::Pause | crate::commands::GoalCommand::Clear
        );
        let action = crate::goal::lower(
            &mut self.goal,
            command,
            start_input,
            outer_timeout,
            expected_revision,
        )?;
        let affected_goal = match &action {
            crate::goal::GoalAction::Changed(record) | crate::goal::GoalAction::Cleared(record) => {
                Some(record)
            }
            crate::goal::GoalAction::Start(_)
            | crate::goal::GoalAction::Resume(_)
            | crate::goal::GoalAction::Show(_) => None,
        };
        if let Some(record) = affected_goal
            && self.stream_goal.as_ref() == Some(&record.id)
            && preempts_root
        {
            self.hard_cancel_active_stream();
        }
        Ok(action)
    }
    pub(crate) async fn pause_goal_for_manual_cancel(&self) -> Result<()> {
        self.goal
            .pause_for_manual_cancel()
            .map_err(|error| eyre!(error))?;
        if let Some(agent) = &self.agent {
            agent.flush_goal_changes().await?;
        }
        Ok(())
    }

    pub(crate) fn restore_goal_projection(&mut self, record: Option<mimir_types::GoalRecord>) {
        self.goal.restore_projection(record);
    }

    pub(crate) fn commit_goal(&mut self, goal: crate::goal::PreparedGoal) {
        self.finished_goal = None;
        self.goal.commit(goal);
    }

    pub(crate) fn has_active_goal(&self) -> bool {
        self.goal.is_active()
    }

    pub(crate) fn goal_record(&self) -> Option<mimir_types::GoalRecord> {
        self.goal.record()
    }

    pub(crate) fn goal_window(&self) -> Option<mimir_agent::ExecutionWindow> {
        self.goal.window()
    }

    pub(crate) fn route_goal_prompt(&self, input: RunInput) -> RunInput {
        self.goal.route_prompt(input)
    }

    pub(crate) fn goal_context(&self) -> Option<mimir_types::GoalContext> {
        self.goal.context()
    }

    pub(crate) fn settle_terminal_goal(&mut self) -> Option<mimir_types::GoalId> {
        let goal_id = self.goal.finish();
        self.finished_goal.clone_from(&goal_id);
        goal_id
    }

    pub(crate) fn take_finished_goal(&mut self) -> Option<mimir_types::GoalId> {
        self.finished_goal.take()
    }

    pub(crate) fn preserve_active_goal(&self, input: RunInput) -> RunInput {
        self.goal.preserve(input)
    }

    pub const fn is_streaming(&self) -> bool {
        self.stream_kind.is_some()
    }

    #[cfg(test)]
    pub(crate) const fn is_cancelling_stream(&self) -> bool {
        self.stream_kind.is_some() && self.cancelling_stream
    }

    pub(crate) fn stream_control(&self) -> Option<mimir_agent::AgentStreamControl> {
        self.stream_control.clone()
    }

    pub(crate) const fn active_stream_kind(&self) -> Option<ActiveStreamKind> {
        self.stream_kind
    }

    pub(crate) fn active_stream_goal_id(&self) -> Option<&mimir_types::GoalId> {
        self.stream_goal.as_ref()
    }

    pub fn start(&mut self, input: RunInput) -> Result<AgentStream> {
        if self.stream_kind.is_some() {
            return Err(eyre!("an agent stream is already active"));
        }

        let stream_goal = match input.task_intent() {
            mimir_types::TaskIntent::Goal { goal } => Some(goal.id.clone()),
            _ => None,
        };

        let agent = self
            .agent
            .as_ref()
            .ok_or_else(|| eyre!("no Mimir session agent is attached"))?;

        let stream = agent.run_stream(input);
        self.stream_control = Some(stream.control().clone());
        self.stream_kind = Some(ActiveStreamKind::AgentTurn);

        self.stream_goal = stream_goal;
        self.cancelling_stream = false;
        Ok(stream)
    }

    pub fn navigate_tree(&mut self, request: TreeNavigationRequest) -> Result<AgentStream> {
        if self.stream_kind.is_some() {
            return Err(eyre!("an agent stream is already active"));
        }

        let agent = self
            .agent
            .as_ref()
            .ok_or_else(|| eyre!("no Mimir session agent is attached"))?;

        let stream = agent.navigate_tree_stream(request);
        self.stream_control = Some(stream.control().clone());
        self.stream_kind = Some(ActiveStreamKind::TreeNavigation);
        self.cancelling_stream = false;
        Ok(stream)
    }

    pub async fn append_prompt_command(
        &self,
        command: mimir_memory::SessionPromptCommand,
    ) -> Result<String> {
        let agent = self
            .agent
            .as_ref()
            .ok_or_else(|| eyre!("no Mimir session agent is attached"))?;
        Ok(agent.append_prompt_command(command).await?)
    }

    pub async fn append_plan_lifecycle(
        &self,
        lifecycle: mimir_memory::SessionPlanLifecycle,
    ) -> Result<String> {
        let agent = self
            .agent
            .as_ref()
            .ok_or_else(|| eyre!("no Mimir session agent is attached"))?;
        Ok(agent.append_plan_lifecycle(lifecycle).await?)
    }

    pub(crate) fn clear_if_stream_finished(&mut self, event: Option<&SessionEvent>) {
        if matches!(
            event,
            None | Some(SessionEvent::Run(
                RunEvent::Error { .. } | RunEvent::Complete(_)
            ))
        ) {
            self.finished_goal = self.goal.finish();
        }
        let stream_finished = matches!(
            (self.stream_kind, event),
            (
                Some(ActiveStreamKind::TreeNavigation),
                Some(SessionEvent::Tree(TreeEvent::NavigationFinished(_))) | None,
            ) | (
                _,
                None | Some(SessionEvent::Run(
                    RunEvent::Complete(_) | RunEvent::Error { .. }
                )),
            )
        );
        if stream_finished {
            self.clear_active_stream();
        }
    }

    pub(crate) fn hard_cancel_active_stream(&mut self) {
        if let Some(agent) = &self.agent {
            agent.cancel();
        }
        if let Some(control) = &self.stream_control {
            control.cancel();
            self.cancelling_stream = true;
        }
    }

    fn clear_active_stream(&mut self) {
        self.stream_control = None;
        self.stream_kind = None;

        self.stream_goal = None;
        self.cancelling_stream = false;
    }

    pub(crate) fn hard_cancel(&mut self) {
        if let Some(agent) = &self.agent {
            agent.cancel();
        }
        self.clear_active_stream();
    }
}

#[expect(
    clippy::missing_fields_in_debug,
    reason = "agent and stream internals are intentionally summarized for readable app debug output"
)]
impl fmt::Debug for MimirSession {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MimirSession")
            .field("has_agent", &self.has_agent())
            .field("is_streaming", &self.is_streaming())
            .field("stream_kind", &self.stream_kind)
            .field("stream_goal", &self.stream_goal)
            .finish()
    }
}
