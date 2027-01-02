// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::collections::{BTreeMap, VecDeque};

use color_eyre::eyre::Result;
use mimir_agent::{SessionMode, events::SessionEvent};
use mimir_memory::{
    JsonlSessionStore, PlanLifecycleStatus, SessionAppendItem, SessionAppendParent,
};

use crate::{
    events::EventOutcome,
    plan::{PlanDocument, PlanStore},
    session::SessionConfig,
};

const MAX_PENDING_PLAN_OUTCOMES: usize = 64;

#[derive(Debug, Default)]
#[expect(
    clippy::struct_field_names,
    reason = "field names retain explicit units and domain identity in serialized data or contract assertions"
)]
pub(crate) struct SessionEventPersistence {
    plan_outcomes: BTreeMap<String, VecDeque<Option<PlanDocument>>>,

    plan_outcome_order: VecDeque<String>,
    plan_waiters: BTreeMap<String, VecDeque<tokio::sync::oneshot::Sender<Option<PlanDocument>>>>,
}

impl SessionEventPersistence {
    pub(crate) async fn apply_observation(
        &mut self,
        event: &SessionEvent,
        mode: SessionMode,
        session: &SessionConfig,
        plan_store: &PlanStore,
        session_store: &JsonlSessionStore,
    ) -> Result<()> {
        let Some(proposal_id) = proposal_id(event) else {
            return Ok(());
        };
        let outcome = Self::apply(event, mode, session, plan_store, session_store).await;
        let receipt = outcome.as_ref().ok().cloned().flatten();

        let completed = outcome.is_err() || receipt.is_some();
        let waiter = self
            .plan_waiters
            .get_mut(proposal_id)
            .and_then(VecDeque::pop_front);
        if self
            .plan_waiters
            .get(proposal_id)
            .is_some_and(VecDeque::is_empty)
        {
            self.plan_waiters.remove(proposal_id);
        }
        if let Some(waiter) = waiter {
            let _ = waiter.send(receipt);
        } else if completed {
            self.store_plan_outcome(proposal_id, receipt);
        }
        outcome.map(|_| ())
    }

    pub(crate) async fn apply(
        event: &SessionEvent,
        mode: SessionMode,
        session: &SessionConfig,
        plan_store: &PlanStore,
        session_store: &JsonlSessionStore,
    ) -> Result<Option<PlanDocument>> {
        let EventOutcome::PlanProposed(proposal) = EventOutcome::from_event(event) else {
            return Ok(None);
        };
        if mode != SessionMode::Plan || proposal.session_id != session.id {
            return Ok(None);
        }

        // A decided plan is never revised.
        let document = match Self::plan_under_review(session, session_store).await? {
            Some(current) => plan_store.save_revision(&current, proposal.markdown)?,
            None => plan_store.save_proposed(&session.id, proposal.markdown)?,
        };
        session_store
            .append_entries(
                &session.id,
                SessionAppendParent::Active,
                &[SessionAppendItem::PlanLifecycle(
                    document.lifecycle(PlanLifecycleStatus::ReviewPending),
                )],
            )
            .await?;
        Ok(Some(document))
    }

    pub(crate) fn plan_outcome_receipt(
        &mut self,
        proposal_id: &str,
    ) -> tokio::sync::oneshot::Receiver<Option<PlanDocument>> {
        let (sender, receiver) = tokio::sync::oneshot::channel();
        let outcome = self.take_plan_outcome(proposal_id);
        if self
            .plan_outcomes
            .get(proposal_id)
            .is_some_and(VecDeque::is_empty)
        {
            self.plan_outcomes.remove(proposal_id);
        }
        if let Some(outcome) = outcome {
            let _ = sender.send(outcome);
        } else {
            self.plan_waiters
                .entry(proposal_id.to_string())
                .or_default()
                .push_back(sender);
        }
        receiver
    }

    fn store_plan_outcome(&mut self, proposal_id: &str, outcome: Option<PlanDocument>) {
        self.plan_outcomes
            .entry(proposal_id.to_string())
            .or_default()
            .push_back(outcome);
        self.plan_outcome_order.push_back(proposal_id.to_string());

        if self.plan_outcome_order.len() > MAX_PENDING_PLAN_OUTCOMES
            && let Some(oldest_proposal_id) = self.plan_outcome_order.pop_front()
        {
            let remove_entry =
                self.plan_outcomes
                    .get_mut(&oldest_proposal_id)
                    .is_some_and(|outcomes| {
                        outcomes.pop_front();
                        outcomes.is_empty()
                    });
            if remove_entry {
                self.plan_outcomes.remove(&oldest_proposal_id);
            }
        }
    }

    #[expect(
        clippy::option_option,
        reason = "the outer option records whether an outcome arrived; the inner option records whether that outcome contains a plan"
    )]
    fn take_plan_outcome(&mut self, proposal_id: &str) -> Option<Option<PlanDocument>> {
        let outcome = self
            .plan_outcomes
            .get_mut(proposal_id)
            .and_then(VecDeque::pop_front);
        if outcome.is_some()
            && let Some(index) = self
                .plan_outcome_order
                .iter()
                .position(|pending| pending == proposal_id)
        {
            self.plan_outcome_order.remove(index);
        }
        outcome
    }

    async fn plan_under_review(
        session: &SessionConfig,
        session_store: &JsonlSessionStore,
    ) -> Result<Option<PlanDocument>> {
        let active_leaf = session_store.active_leaf_target(&session.id).await?;
        let projection = session_store
            .project_session(&session.id, active_leaf)
            .await?;
        let Some(lifecycle) = projection
            .plan_lifecycle
            .as_ref()
            .filter(|lifecycle| lifecycle.status == PlanLifecycleStatus::ReviewPending)
        else {
            return Ok(None);
        };
        let artifact =
            PlanStore::for_cwd(&session.cwd).artifact_snapshot(&session.id, &lifecycle.artifact);
        // An unreadable or hand-broken file under review is replaced, not fatal.
        Ok(PlanStore::load_artifact(&artifact).ok().flatten())
    }
}

fn proposal_id(event: &SessionEvent) -> Option<&str> {
    match event {
        SessionEvent::Plan(mimir_agent::events::PlanEvent::Proposed { id, .. }) => Some(id),
        _ => None,
    }
}
