// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::sync::Arc;

use mimir_agent::RunInput;
use mimir_plugin::session_control::PlanDecision;
use mimir_types::TaskIntent;

use super::SessionController;

impl SessionController {
    /// Without this publication, frontends keep a stale actionable review for the finished plan.
    pub(super) async fn publish_implementing_plan_lifecycle(&self, input: &RunInput) {
        let TaskIntent::PlanImplement { artifact, .. } = input.task_intent() else {
            return;
        };
        let Ok(projection) = self.projection().await else {
            return;
        };
        let Some(lifecycle) = projection
            .latest_plan_lifecycle
            .as_ref()
            .filter(|lifecycle| lifecycle.artifact.plan_id == artifact.plan_id)
            .filter(|lifecycle| {
                matches!(
                    lifecycle.status,
                    mimir_memory::PlanLifecycleStatus::Implementing
                        | mimir_memory::PlanLifecycleStatus::Completed
                        | mimir_memory::PlanLifecycleStatus::Abandoned
                )
            })
            .cloned()
        else {
            return;
        };
        self.publish_update(super::SessionUpdate::PlanChanged(lifecycle));
    }

    pub(crate) async fn decide_plan(
        self: &Arc<Self>,
        plan_id: &str,
        fingerprint: &str,
        status: mimir_memory::PlanLifecycleStatus,
        decision: PlanDecision,
    ) -> Result<Option<String>, String> {
        use mimir_memory::PlanLifecycleStatus as Status;

        let lease = self.acquire_prompt()?;
        let boundary = self.host_operation.lock().await;
        let projection = self.projection().await?;
        let lifecycle = projection
            .latest_plan_lifecycle
            .as_ref()
            .filter(|lifecycle| lifecycle.artifact.plan_id == plan_id)
            .ok_or("the selected plan is no longer current")?;
        if lifecycle.status != status {
            return Err("the selected plan has changed".into());
        }
        match lifecycle.status {
            Status::ReviewPending => {}
            Status::SavedStopped if !matches!(decision, PlanDecision::SaveAndStop) => {}
            Status::SavedStopped | Status::Accepted | Status::Implementing => {
                return Err("the selected plan has already been decided".into());
            }
            Status::Completed | Status::Abandoned => {
                return Err("the selected plan has finished".into());
            }
        }
        let store = crate::plan::PlanStore::for_cwd(&self.cwd);
        let artifact = store.artifact_snapshot(&self.session_id, &lifecycle.artifact);
        let document = crate::plan::PlanStore::load_artifact(&artifact)
            .map_err(|error| error.to_string())?
            .ok_or("plan file is missing")?;
        if document.fingerprint() != fingerprint {
            return Err("the selected plan has changed".into());
        }
        let (lifecycle, input) = {
            let host = self.host.lock().await;
            let host = host.as_ref().ok_or("session is closed")?;
            // The handoff checkpoint runs outside a run stream.
            let forwarding = matches!(decision, PlanDecision::ImplementFresh)
                .then(|| host.session().agent())
                .flatten()
                .map(|agent| self.forward_checkpoint_events(&agent, "plan-handoff"));
            let decided = host
                .decide_plan(&document, lifecycle.clone(), decision)
                .await;
            if let Some(forwarding) = forwarding {
                forwarding.retire().await;
            }
            decided.map_err(|error| error.to_string())?
        };
        drop(boundary);
        self.configure(crate::runtime::config::SessionConfigChange {
            mode: Some(mimir_agent::SessionMode::Build),
            ..Default::default()
        })
        .await?;
        self.publish_update(super::SessionUpdate::PlanChanged(lifecycle));
        if let Some(input) = input {
            let id = lease.id().to_string();
            let input = input.with_prompt_command_id(&id);
            self.persist_request(&input, mimir_memory::PromptCommandStatus::Queued)
                .await?;
            lease.spawn(input, None, None);
            Ok(Some(id))
        } else {
            Ok(None)
        }
    }
}
