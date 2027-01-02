// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::Message;

use crate::{RunInput, contract::RequestGuidance, turn_mode::acceptance::AcceptanceGuidance};

#[derive(Debug, Default)]
pub(super) struct GuidanceQueue {
    pending: Vec<RequestGuidance>,
    acceptance: Option<RequestGuidance>,
}

impl GuidanceQueue {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn push_doom_loop(&mut self) {
        self.push(RequestGuidance::RepeatedToolErrors);
    }

    pub(super) fn push_repeated_call(&mut self) {
        self.push(RequestGuidance::RepeatedCall);
    }

    pub(super) fn push_last_answer(&mut self) {
        self.push(RequestGuidance::LastAnswer);
    }

    pub(super) fn push_max_tokens_continuation(&mut self) {
        self.push(RequestGuidance::MaxTokenContinuation);
    }

    pub(super) fn push_text_tool_call(&mut self) {
        self.push(RequestGuidance::TextToolCall);
    }

    pub(super) fn push_bare_thought(&mut self) {
        self.push(RequestGuidance::BareThought);
    }

    pub(super) fn push_running_command(
        &mut self,
        session_id: u32,
        command: &str,
        waited_in_vain: bool,
    ) {
        let first_line = command.trim().lines().next().unwrap_or_default();
        self.push(RequestGuidance::RunningCommand {
            session_id,
            command: first_line.chars().take(200).collect(),
            waited_in_vain,
        });
    }

    pub(super) fn push_status_reminder(&mut self) {
        self.push(RequestGuidance::StatusReminder);
    }

    pub(super) fn push_goal_continuation(
        &mut self,
        record: &mimir_types::GoalRecord,
        stalled: bool,
    ) {
        self.push(RequestGuidance::Custom(crate::goal::prompt::continuation(
            record, stalled,
        )));
    }

    pub(super) fn push_steering(&mut self, steering: String) {
        if !steering.trim().is_empty() {
            self.push(RequestGuidance::Custom(steering));
        }
    }

    pub(super) fn push_acceptance_packs(&mut self, input: &RunInput, messages: &[Message]) {
        self.acceptance = AcceptanceGuidance::select(input, messages).map(|guidance| {
            RequestGuidance::AcceptancePacks {
                identifiers: guidance.identifiers(),
                text: guidance.render(),
            }
        });
    }

    pub(super) fn push_plan_intent(&mut self, input: &RunInput, cwd: &std::path::Path) {
        if let Some(guidance) = input.plan_guidance(cwd) {
            self.push(RequestGuidance::PlanIntent(guidance));
        }
    }

    pub(super) fn drain(&mut self) -> Vec<RequestGuidance> {
        let mut guidance = self.acceptance.iter().cloned().collect::<Vec<_>>();
        guidance.append(&mut self.pending);
        guidance
    }

    fn push(&mut self, guidance: RequestGuidance) {
        self.pending.push(guidance);
    }
}

pub(super) fn guidance_trace_names(request_guidance: &[RequestGuidance]) -> Vec<String> {
    let mut names = request_guidance
        .iter()
        .map(RequestGuidance::trace_name)
        .map(ToString::to_string)
        .collect::<Vec<_>>();
    for guidance in request_guidance {
        if let RequestGuidance::AcceptancePacks { identifiers, .. } = guidance {
            names.extend(
                identifiers
                    .iter()
                    .map(|identifier| format!("acceptance_pack:{identifier}")),
            );
        }
    }
    names
}
