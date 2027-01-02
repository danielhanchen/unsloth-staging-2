// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use color_eyre::eyre::{Result, eyre};
use mimir_memory::{PlanLifecycleStatus, SessionPlanLifecycle};
use mimir_plugin::session_control::PlanDecision;

use super::SessionHost;
use crate::plan::PlanDocument;

impl SessionHost {
    pub(crate) async fn decide_plan(
        &self,
        document: &PlanDocument,
        mut lifecycle: SessionPlanLifecycle,
        decision: PlanDecision,
    ) -> Result<(SessionPlanLifecycle, Option<mimir_agent::RunInput>)> {
        if document.session_id != self.session_config.id {
            return Err(eyre!("plan belongs to another session"));
        }
        let context = match decision {
            PlanDecision::Implement => Some(mimir_agent::AcceptedPlanContext::CurrentSession),
            PlanDecision::ImplementFresh => Some(mimir_agent::AcceptedPlanContext::FreshSession),
            PlanDecision::SaveAndStop => None,
        };
        if context.is_some() && !self.session.has_agent() {
            return Err(eyre!("connect a model before implementing the plan"));
        }
        let plan = crate::plan::strip_frontmatter(&document.markdown).trim();
        if context == Some(mimir_agent::AcceptedPlanContext::FreshSession) {
            let agent = self
                .session
                .agent()
                .ok_or_else(|| eyre!("connect a model before implementing the plan"))?;
            // Clear the context first, so a failed handoff leaves the plan under review rather than accepted.
            match agent.start_fresh_context(plan).await? {
                mimir_agent::HistoryCompressionOutcome::Applied { .. } => {}
                mimir_agent::HistoryCompressionOutcome::SessionChanged => {
                    return Err(eyre!(
                        "the session changed before the conversation could be cleared; choose again"
                    ));
                }
                mimir_agent::HistoryCompressionOutcome::NoCompletedHistory
                | mimir_agent::HistoryCompressionOutcome::TimeUnavailable => {
                    return Err(eyre!("there is no conversation to clear"));
                }
            }
        }
        let input = context.map(|context| {
            mimir_agent::RunInput::accepted_plan_artifact(plan, context, lifecycle.artifact.clone())
        });
        lifecycle.status = if context.is_some() {
            PlanLifecycleStatus::Accepted
        } else {
            PlanLifecycleStatus::SavedStopped
        };
        lifecycle.fingerprint = document.fingerprint();
        lifecycle.markdown = Some(plan.to_string());
        if self.session.has_agent() {
            self.session
                .append_plan_lifecycle(lifecycle.clone())
                .await?;
        } else {
            self.memory
                .append_entries(
                    &self.session_config.id,
                    mimir_memory::SessionAppendParent::Active,
                    &[mimir_memory::SessionAppendItem::PlanLifecycle(
                        lifecycle.clone(),
                    )],
                )
                .await?;
        }
        Ok((lifecycle, input))
    }
}
