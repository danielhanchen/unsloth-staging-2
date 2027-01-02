// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::sync::Arc;

use mimir_plugin::{FoundationHost, GuestComponent, PluginStatusSink};
use mimir_runtime::{Component, Context, MountHandle};

use super::super::plugins::SelectedPlugin;
pub(crate) use super::reconcile::ReconcileOutcome;
use super::reconcile::{ExtensionKind, ExtensionSnapshot, Reconciler};

use super::{PluginSelectionPlan, RuntimeHost, SessionFrontend};

pub(crate) type PluginSnapshot = ExtensionSnapshot<SelectedPlugin>;

/// Selection diagnostics also cover invalid packages without a loader entry.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PluginLoaderSnapshot {
    pub(crate) entries: Vec<PluginSnapshot>,
    pub(crate) selection_diagnostics: Vec<String>,
    pub(crate) selected_frontend: Option<String>,
}

/// Retaining this exact component never grants authority to a replacement mount.
pub(super) struct FrontendLaunch {
    id: String,
    state: std::sync::Mutex<(
        Option<mimir_plugin::FrontendStdio>,
        Option<Arc<GuestComponent>>,
    )>,
}

impl FrontendLaunch {
    pub(super) fn new(id: &str, selection: &PluginSelectionPlan) -> color_eyre::Result<Self> {
        if !selection
            .selected()
            .iter()
            .any(|entry| entry.package.id == id)
        {
            return Err(super::eyre!(
                "frontend {id} must be installed, enabled, headless-eligible, and runtime-lifetime: {}",
                selection.diagnostics().join("; ")
            ));
        }
        let stdio = mimir_plugin::FrontendStdio::acquire()?;
        Ok(Self {
            id: id.to_owned(),
            state: std::sync::Mutex::new((Some(stdio), None)),
        })
    }

    pub(super) fn component(&self) -> Result<Arc<GuestComponent>, String> {
        self.state
            .lock()
            .expect("frontend launch mutex poisoned")
            .1
            .clone()
            .ok_or_else(|| {
                format!(
                    "frontend {} did not activate; inspect plugin diagnostics",
                    self.id
                )
            })
    }
}

struct PluginKind<'a> {
    runtime: &'a RuntimeHost,
    foundation: &'a FoundationHost,
    frontend: SessionFrontend,
    status: Option<&'a PluginStatusSink>,
    launch: Option<&'a FrontendLaunch>,
}

impl ExtensionKind for PluginKind<'_> {
    type Item = SelectedPlugin;
    type Prepared = Arc<GuestComponent>;

    fn id(item: &SelectedPlugin) -> String {
        item.package.id.clone()
    }

    async fn prepare(&self, selected: &SelectedPlugin) -> Result<Arc<GuestComponent>, String> {
        let launch = self
            .launch
            .filter(|launch| launch.id == selected.package.id);
        let stdio = launch
            .map(|launch| {
                launch
                    .state
                    .lock()
                    .expect("frontend launch mutex poisoned")
                    .0
                    .take()
                    .ok_or("selected frontend cannot be replaced during its lifetime")
            })
            .transpose()?;
        let component = prepare(self.runtime, selected, self.status, stdio).await?;
        if let Some(launch) = launch {
            launch
                .state
                .lock()
                .expect("frontend launch mutex poisoned")
                .1 = Some(component.clone());
        }
        Ok(component)
    }

    fn component(prepared: &Arc<GuestComponent>) -> Arc<dyn Component> {
        Arc::clone(prepared) as Arc<dyn Component>
    }

    fn mounted(&self, component: &Arc<GuestComponent>, mount: &Arc<MountHandle>) {
        component.bind_mount(mount);
    }

    fn settled(&self, id: &str, diagnostics: &mut Vec<String>) {
        diagnostics.extend(self.foundation.take_diagnostics(id).into_iter().filter_map(
            |diagnostic| super::super::plugins::startup_diagnostic(diagnostic, self.frontend),
        ));
    }
}

#[derive(Default)]
pub(super) struct PluginLoader {
    reconciler: Reconciler<SelectedPlugin>,
    status: Option<PluginStatusSink>,
    launch: Option<FrontendLaunch>,
    required_guard: Option<std::sync::Mutex<mimir_agent::InterceptionRegistration>>,
}

impl std::fmt::Debug for PluginLoader {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PluginLoader")
            .field("reconciler", &self.reconciler)
            .field("guards_required_plugins", &self.required_guard.is_some())
            .field("reports_status", &self.status.is_some())
            .field("frontend", &self.launch.as_ref().map(|launch| &launch.id))
            .finish()
    }
}

impl PluginLoader {
    /// Session agents share this interceptor, including children built before an idle reload.
    /// A missing requirement must leave a guard in place even when the reload itself fails.
    pub(super) async fn guard_required(
        &mut self,
        required: &[String],
        selection: &PluginSelectionPlan,
        interception: &mimir_agent::AgentInterception,
    ) -> Result<(), String> {
        use mimir_agent::{InterceptionOwner, InterceptionPlacement};
        use std::sync::Weak;

        async fn check(mounts: &[(String, Weak<MountHandle>)]) -> Result<(), String> {
            for (id, mount) in mounts {
                if let Some(mount) = mount.upgrade()
                    && mount.active_generation().await.is_some()
                {
                    continue;
                }
                return Err(format!(
                    "Required session plugin '{id}' is inactive. Check its installation and project settings."
                ));
            }
            Ok(())
        }

        if required.is_empty() {
            return Ok(());
        }
        let mounts = required
            .iter()
            .map(|id| {
                let mount = selection
                    .selected()
                    .iter()
                    .find(|item| item.package.id == *id)
                    .and_then(|_| self.reconciler.mount(id));
                (
                    id.clone(),
                    mount.as_ref().map(Arc::downgrade).unwrap_or_default(),
                )
            })
            .collect::<Arc<[_]>>();
        let current = Arc::clone(&mounts);
        let guard = interception.intercept_tool_execution(
            InterceptionOwner::native("required-session-plugins"),
            InterceptionPlacement::Prepend,
            move |input, next| {
                let mounts = Arc::clone(&mounts);
                async move {
                    check(&mounts)
                        .await
                        .map_err(mimir_agent::ToolExecutionError::Listener)?;
                    next.run(input).await
                }
            },
        );
        self.required_guard = Some(std::sync::Mutex::new(guard));
        check(&current).await
    }

    pub(super) fn select_frontend(&mut self, launch: FrontendLaunch) {
        self.launch = Some(launch);
    }

    pub(super) fn frontend(&self) -> Result<Arc<GuestComponent>, String> {
        self.launch
            .as_ref()
            .ok_or("no frontend selected")?
            .component()
    }

    pub(super) fn reporting_to(status: PluginStatusSink) -> Self {
        Self {
            reconciler: Reconciler::default(),
            status: Some(status),
            launch: None,
            required_guard: None,
        }
    }

    /// Short Context queries only: no reconciliation, filesystem reads, execution lease or guest calls.
    pub(super) async fn snapshot(&self, selection: &PluginSelectionPlan) -> PluginLoaderSnapshot {
        PluginLoaderSnapshot {
            entries: self
                .reconciler
                .snapshot::<PluginKind>(&selection.desired())
                .await,
            selection_diagnostics: selection.diagnostics().to_vec(),
            selected_frontend: self.launch.as_ref().map(|launch| launch.id.clone()),
        }
    }

    pub(super) fn display_names(&self) -> Vec<String> {
        self.reconciler
            .applied()
            .map(|selected| selected.package.display_name().to_owned())
            .collect()
    }

    #[cfg(test)]
    pub(super) fn mounts(&self) -> Vec<(String, Arc<MountHandle>)> {
        self.reconciler
            .ids()
            .into_iter()
            .filter_map(|id| Some((id.clone(), self.reconciler.mount(&id)?)))
            .collect()
    }

    pub(super) async fn reconcile(
        &mut self,
        runtime: &RuntimeHost,
        context: &Context,
        foundation: &FoundationHost,
        selection: &PluginSelectionPlan,
        frontend: SessionFrontend,
    ) -> ReconcileOutcome {
        let kind = PluginKind {
            runtime,
            foundation,
            frontend,
            status: self.status.as_ref(),
            launch: self.launch.as_ref(),
        };
        let mut desired = selection.desired();
        if let Some(launch) = &self.launch
            && let Some(applied) = self
                .reconciler
                .applied()
                .find(|item| item.package.id == launch.id)
        {
            // The one-use stdio activation is not a maintenance target, even when its package is removed or disabled.
            desired.items.retain(|item| item.package.id != launch.id);
            desired.items.push(applied.clone());
        }
        let mut outcome = self.reconciler.reconcile(&kind, context, &desired).await;
        outcome.failed |= selection.service_selection_failed();
        outcome
    }
}

async fn prepare(
    runtime: &RuntimeHost,
    selected: &SelectedPlugin,
    status: Option<&PluginStatusSink>,
    stdio: Option<mimir_plugin::FrontendStdio>,
) -> Result<Arc<GuestComponent>, String> {
    let engine = runtime
        .plugin_runtime
        .as_ref()
        .map_err(|error| {
            format!(
                "{} · runtime: Wasmtime engine initialization failed: {error}",
                selected.package.id
            )
        })?
        .clone();
    let package = selected.package.clone();
    let factory = tokio::task::spawn_blocking(move || engine.compile(&package))
        .await
        .map_err(|error| format!("{} · compilation: {error}", selected.package.id))?
        .map_err(|diagnostic| diagnostic.attributed())?;
    let mut factory = factory.with_memory_limit(selected.memory_limit);
    if let Some(timeout) = selected.activation_timeout {
        factory = factory.with_activation_timeout(timeout);
    }
    if let Some(status) = status {
        factory = factory.with_status_sink(Arc::clone(status));
    }
    if let Some(stdio) = stdio {
        factory = factory.with_frontend_stdio(stdio)?;
    }
    let component = factory
        .instantiate_with_configuration(selected.config.to_string())
        .map_err(|diagnostic| diagnostic.attributed())?;
    Ok(Arc::new(component))
}
