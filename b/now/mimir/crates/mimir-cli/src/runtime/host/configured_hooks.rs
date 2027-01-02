// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Registers processes in catalog order so the `PreToolUse` chain keeps its order.

use std::{path::PathBuf, sync::Arc};

use async_trait::async_trait;
use mimir_agent::{AgentInterception, SessionObservationBroker};
use mimir_hooks::CommandProcess;
use mimir_runtime::{
    ActivationScope, AppliedEffect, Component, ComponentResult, ComponentSpec, Context, Effect,
};

use crate::{
    agent::command_interception,
    config::{ConfigStore, HookCatalog},
    session::SessionConfig,
};

use super::{
    SessionHost,
    reconcile::{Desired, ExtensionKind, Reconciler},
};

const HOOKS_ID: &str = "configured-hooks";

/// Disabled definitions are retained too; they contribute no process registrations.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AppliedConfiguredHook {
    pub(crate) path: PathBuf,
    pub(crate) event: String,
    pub(crate) index: usize,
    pub(crate) definition: serde_json::Value,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ConfiguredHooksSnapshot {
    pub(crate) applied: Vec<AppliedConfiguredHook>,
    pub(crate) retiring: bool,
}

/// Processes follow from the definitions, so only definitions are compared.
#[derive(Clone, Debug)]
pub(crate) struct HookSet {
    hooks: Vec<AppliedConfiguredHook>,
    processes: Vec<CommandProcess>,
}

impl PartialEq for HookSet {
    fn eq(&self, other: &Self) -> bool {
        self.hooks == other.hooks
    }
}

impl HookSet {
    fn from_catalog(catalog: &HookCatalog) -> Self {
        Self {
            hooks: catalog
                .entries
                .iter()
                .filter(|entry| entry.trusted && entry.error.is_none())
                .map(|entry| AppliedConfiguredHook {
                    path: entry.path.clone(),
                    event: entry.event.clone(),
                    index: entry.index,
                    definition: entry.definition.clone(),
                })
                .collect(),
            processes: catalog.processes(),
        }
    }
}

pub(super) type ConfiguredHooks = Reconciler<HookSet>;

struct HookKind<'a> {
    interception: &'a AgentInterception,
    observations: &'a SessionObservationBroker,
    session: &'a SessionConfig,
}

impl ExtensionKind for HookKind<'_> {
    type Item = HookSet;
    type Prepared = Arc<HookSetComponent>;

    fn id(_: &HookSet) -> String {
        HOOKS_ID.into()
    }

    fn prepare(
        &self,
        set: &HookSet,
    ) -> impl Future<Output = Result<Arc<HookSetComponent>, String>> + Send {
        std::future::ready(Ok(Arc::new(HookSetComponent {
            processes: set.processes.clone(),
            interception: self.interception.clone(),
            observations: self.observations.clone(),
            session_id: self.session.id.clone(),
            cwd: self.session.cwd.clone(),
        })))
    }

    fn component(prepared: &Arc<HookSetComponent>) -> Arc<dyn Component> {
        Arc::clone(prepared) as Arc<dyn Component>
    }
}

struct HookSetComponent {
    processes: Vec<CommandProcess>,
    interception: AgentInterception,
    observations: SessionObservationBroker,
    session_id: String,
    cwd: PathBuf,
}

#[async_trait]
impl Component for HookSetComponent {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new()
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let processes = self.processes.clone();
        let interception = self.interception.clone();
        let observations = self.observations.clone();
        let session_id = self.session_id.clone();
        let cwd = self.cwd.clone();
        scope
            .install(Effect::new(move |_| async move {
                let registrations = command_interception::register(
                    processes,
                    &interception,
                    &observations,
                    &session_id,
                    &cwd,
                );
                Ok(AppliedEffect::new((), move || async move {
                    registrations.retire().await;
                    Ok(())
                }))
            }))
            .await?;
        Ok(())
    }
}

/// Startup is permissive: valid hooks are installed even when another source is invalid.
pub(super) async fn start(
    hooks: &mut ConfiguredHooks,
    context: &Context,
    catalog: &HookCatalog,
    interception: &AgentInterception,
    observations: &SessionObservationBroker,
    session: &SessionConfig,
) -> Vec<String> {
    let kind = HookKind {
        interception,
        observations,
        session,
    };
    hooks
        .reconcile(&kind, context, &desired(catalog))
        .await
        .diagnostics
}

fn desired(catalog: &HookCatalog) -> Desired<HookSet> {
    let set = HookSet::from_catalog(catalog);
    Desired {
        items: if set.hooks.is_empty() {
            Vec::new()
        } else {
            vec![set]
        },
        diagnostics: catalog.warnings.clone(),
        ..Desired::default()
    }
}

impl SessionHost {
    /// Caller owns the session mutation boundary and child admission guard.
    pub(crate) async fn reload_configured_hooks(&mut self) -> Result<Vec<String>, String> {
        let store = ConfigStore::from_agent_dir(&self.session_config.agent_dir);
        let catalog = store.hook_catalog(
            &self.session_config.cwd,
            self.session_config.project_trusted_now(),
        );
        if catalog.invalid {
            return Err(catalog.warnings.join("\n"));
        }
        let kind = HookKind {
            interception: &self.agent_interception,
            observations: &self.observation_broker,
            session: &self.session_config,
        };
        let outcome = self
            .configured_hooks
            .reconcile(&kind, &self.context, &desired(&catalog))
            .await;
        Ok(outcome.diagnostics)
    }

    pub(crate) async fn configured_hooks_snapshot(&self) -> ConfiguredHooksSnapshot {
        let live = self
            .configured_hooks
            .snapshot::<HookKind>(&Desired::default())
            .await
            .into_iter()
            .find_map(|snapshot| snapshot.live);
        ConfiguredHooksSnapshot {
            retiring: live.as_ref().is_some_and(|live| live.retirement.is_some()),
            applied: live.map(|live| live.applied.hooks).unwrap_or_default(),
        }
    }
}
