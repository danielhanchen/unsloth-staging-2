// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! `<proposed_plan>` text accumulates across max-tokens continuations and resets on a tool call.

use mimir_provider::CompletionResponse;
use mimir_types::{PlanProposal, StopReason, proposed_plan};

use crate::{
    Agent,
    events::{PlanEvent, SessionEvent},
};

use super::context_events::emit_agent_event;

#[derive(Debug, Default)]
pub(super) struct PlanAnswer {
    text: String,
}

impl PlanAnswer {
    pub(super) fn reset(&mut self) {
        self.text.clear();
    }

    pub(super) async fn observe(
        &mut self,
        agent: &Agent,
        event_tx: &crate::SessionEventEmitter,
        response: &CompletionResponse,
        id: String,
    ) {
        self.text.push_str(&response.message.display_text());
        if response.stop_reason == StopReason::MaxTokens {
            return;
        }
        let answer = std::mem::take(&mut self.text);
        if !matches!(
            response.stop_reason,
            StopReason::EndTurn | StopReason::StopSequence
        ) {
            return;
        }
        let Some(markdown) = proposed_plan::last_complete_block(&answer) else {
            return;
        };
        if PlanProposal::from_markdown(markdown).is_none() {
            return;
        }
        emit_agent_event(
            agent,
            event_tx,
            SessionEvent::Plan(PlanEvent::Proposed {
                id,
                session_id: agent.session_id().to_string(),
                markdown: markdown.to_string(),
            }),
        )
        .await;
    }
}
