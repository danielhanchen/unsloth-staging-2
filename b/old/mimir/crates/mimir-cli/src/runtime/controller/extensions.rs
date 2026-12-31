// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Saving never mutates a pinned turn; Apply explicitly closes admission at the configuration boundary.

#[cfg(test)]
#[path = "extensions_tests.rs"]
mod tests;

use super::{SessionController, SessionUpdate};
use crate::extensions::ExtensionOutcome;
use crate::extensions::{
    ExtensionEntry, ExtensionInventory, ExtensionScope, ExtensionTab, ExtensionTarget,
    edit::{self, ExtensionEdit},
};

/// Prompts, tool calls, direct MCP requests and subagent runs are refused, never cancelled, until this drops.
pub(crate) struct ExtensionApplication<'a> {
    controller: &'a SessionController,
    _tools: tokio::sync::OwnedRwLockWriteGuard<()>,
    _mcp: tokio::sync::OwnedRwLockWriteGuard<()>,
    _children: crate::subagents::runs::SubagentConfigurationGuard,
}
impl ExtensionApplication<'_> {
    /// Awaited shutdown must drain resources afterward, outside the registry lock.
    pub(crate) fn seal(&self) {
        self.controller.seal_runtime_admission();
    }
}

impl Drop for ExtensionApplication<'_> {
    fn drop(&mut self) {
        let mut lifecycle = self
            .controller
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned");
        lifecycle.configuring = false;
        lifecycle.goal_control_epoch += 1;
    }
}

impl SessionController {
    pub(crate) fn reserve_runtime_idle(
        &self,
    ) -> Result<
        (
            super::super::activity::OperationGuard<'_>,
            ExtensionApplication<'_>,
        ),
        String,
    > {
        let operation = self
            .host_operation
            .try_lock()
            .map_err(|_| "session host operation is active".to_string())?;
        let guard = self.begin_extension_application()?;
        {
            let lifecycle = self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            if lifecycle.protection_cleanup_pending {
                return Err(
                    "The local model is still being released. Try again in a moment.".into(),
                );
            }
            if lifecycle.active_commands > 0 {
                return Err("session command is active".into());
            }
        }
        if !self
            .user_requests
            .lock()
            .expect("session question state mutex poisoned")
            .is_empty()
        {
            return Err("session question is pending".into());
        }
        Ok((operation, guard))
    }

    pub(crate) fn begin_extension_application(&self) -> Result<ExtensionApplication<'_>, String> {
        // Lock subagents before lifecycle, as cancellation and root settlement do.
        #[cfg(test)]
        tests::before_subagents_lock();
        let subagents = self
            .subagents
            .lock()
            .expect("Session subagent mutex poisoned");
        let mut lifecycle = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned");
        if lifecycle.check_config()? || lifecycle.configuring {
            return Err("extensions can only be applied while the session is idle; wait for the active request or configuration to finish".into());
        }
        if self.follow_ups.has_unsettled() {
            return Err("extensions require an idle session; requests are queued, so let the queue finish first".into());
        }
        if !self
            .user_requests
            .lock()
            .expect("user request mutex poisoned")
            .is_empty()
        {
            return Err(
                "extensions require an idle session; a question is pending, so answer it first"
                    .into(),
            );
        }
        let tools = self.tool_runtime.try_configuration_guard()?;
        let mcp = self.mcp.try_configuration_guard()?;
        let children = subagents.try_configuration_guard()?;
        lifecycle.epoch = lifecycle.epoch.saturating_add(1);
        lifecycle.configuring = true;
        lifecycle.goal_control_epoch += 1;
        Ok(ExtensionApplication {
            controller: self,
            _tools: tools,
            _mcp: mcp,
            _children: children,
        })
    }

    pub(crate) async fn extension_inventory(&self) -> ExtensionInventory {
        use crate::{extensions::SkillSnapshot, runtime::PluginSelectionPlan};
        use mimir_plugin::{CatalogScan, PluginLifetime};

        let trusted = self.configuration().settings.project_trusted_now();
        let store = self.runtime.config_store();
        let catalog = CatalogScan::scan(&store.agent_dir().join("plugins"));
        // Never wait behind a model/configuration operation just to open a view.
        let locked = self.host.try_lock().ok();
        let host = locked.as_ref().and_then(|host| host.as_ref());
        let session = PluginSelectionPlan::from_catalog(
            store,
            &self.cwd,
            trusted,
            self.frontend,
            PluginLifetime::Session,
            &catalog,
        );
        let runtime = PluginSelectionPlan::from_catalog(
            store,
            &self.cwd,
            false,
            self.runtime.frontend,
            PluginLifetime::Runtime,
            &catalog,
        );
        let mut plugins = Vec::new();
        let mut hooks = None;
        let mut skills = None;
        if let Some(host) = host {
            plugins.push(host.plugin_snapshot(&session).await);
            skills = Some(SkillSnapshot {
                inventory: host.prompt_context_inventory(),
                applied: host.prompt_context_snapshot(),
                pending: host.pending_skill_names(),
            });
            hooks = Some(host.configured_hooks_snapshot().await);
        }
        drop(locked);
        let mut inventory = ExtensionInventory::default();
        if let Some(snapshot) = self.runtime.process_plugin_snapshot(&runtime).await {
            plugins.push(snapshot);
        } else {
            inventory.diagnostic(
                ExtensionTab::Plugins,
                "Runtime live state unavailable: startup or reconciliation in progress.".into(),
            );
        }
        inventory.hooks(store, &self.cwd, trusted, hooks.as_ref());
        inventory.skills(store, &self.cwd, trusted, skills.as_ref());
        inventory.plugins(&catalog, &session, &runtime, &plugins);
        inventory.mcp(store, &self.cwd, trusted, self.mcp.management_snapshot());
        inventory
    }

    pub(crate) fn extension_edit(
        &self,
        entry: &ExtensionEntry,
        scope: ExtensionScope,
    ) -> Result<ExtensionEdit, String> {
        let trusted = self.configuration().settings.project_trusted_now();
        ExtensionEdit::existing(
            &entry.target,
            selected_scope(scope, entry),
            self.runtime.config_store(),
            &self.cwd,
            trusted,
        )
    }

    pub(crate) fn extension_new(
        &self,
        tab: ExtensionTab,
        scope: ExtensionScope,
    ) -> Result<ExtensionEdit, String> {
        let trusted = self.configuration().settings.project_trusted_now();
        ExtensionEdit::new(tab, scope, self.runtime.config_store(), &self.cwd, trusted)
    }

    pub(crate) async fn save_extension(
        &self,
        edit: ExtensionEdit,
        text: String,
    ) -> Result<ExtensionOutcome, String> {
        let _boundary = self.host_operation.lock().await;
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .ensure_active()?;
        edit.save(
            &self.runtime,
            &self.cwd,
            self.configuration().settings.project_trusted_now(),
            &text,
        )
        .await?;
        Ok(ExtensionOutcome::Saved { removed: false })
    }

    pub(crate) async fn toggle_extension(
        &self,
        entry: ExtensionEntry,
        scope: ExtensionScope,
    ) -> Result<ExtensionOutcome, String> {
        let _boundary = self.host_operation.lock().await;
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .ensure_active()?;
        edit::set_enabled(
            &entry.target,
            selected_scope(scope, &entry),
            self.runtime.config_store(),
            &self.cwd,
            self.configuration().settings.project_trusted_now(),
            !entry.enabled,
        )?;
        Ok(ExtensionOutcome::Saved { removed: false })
    }

    pub(crate) fn extension_removal(
        &self,
        entry: &ExtensionEntry,
        scope: ExtensionScope,
    ) -> Result<ExtensionEdit, String> {
        if let ExtensionTarget::Plugin { id, .. } = &entry.target {
            return Ok(ExtensionEdit::RemovePlugin(id.clone()));
        }
        self.extension_edit(entry, scope)
    }

    pub(crate) async fn remove_extension(
        &self,
        edit: ExtensionEdit,
    ) -> Result<ExtensionOutcome, String> {
        let _boundary = self.host_operation.lock().await;
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .ensure_active()?;
        if let ExtensionEdit::RemovePlugin(id) = edit {
            self.runtime
                .plugin_engine()
                .map_err(|error| error.to_string())?
                .remove_package(
                    &id,
                    &self.runtime.config_store().agent_dir().join("plugins"),
                )?;
        } else {
            edit.remove(
                self.configuration().settings.project_trusted_now(),
                &self.cwd,
            )?;
        }
        Ok(ExtensionOutcome::Saved { removed: true })
    }

    pub(crate) async fn reload_mcp(&self) -> Result<ExtensionOutcome, String> {
        let _boundary = self.host_operation.lock().await;
        let _admission = self.begin_extension_application()?;
        let diagnostics = self.mcp.reload().await;
        self.refresh_capabilities();
        Ok(ExtensionOutcome::Applied { diagnostics })
    }

    pub(crate) async fn reconnect_mcp(
        &self,
        server: Option<&str>,
    ) -> Result<ExtensionOutcome, String> {
        let _boundary = self.host_operation.lock().await;
        let _admission = self.begin_extension_application()?;
        let statuses = self
            .mcp
            .reconnect(server)
            .await
            .map_err(|_| "MCP reconnect failed; inspect server configuration".to_string())?;
        self.refresh_capabilities();
        Ok(ExtensionOutcome::Reconnected { servers: statuses })
    }

    pub(crate) async fn apply_extensions(&self) -> Result<ExtensionOutcome, String> {
        // Same order as plugin reload and process shutdown, never session first.
        let _plugins = self.runtime.begin_plugin_operation().await;
        let _boundary = self.host_operation.lock().await;
        let _admission = self.begin_extension_application()?;
        let mut host = self.host.lock().await;
        let host = host.as_mut().ok_or("session is closed")?;
        let mut diagnostics = host.reload_configured_hooks().await?;
        diagnostics.extend(host.refresh_extension_skills());
        diagnostics.extend(
            self.runtime
                .reconcile_plugins_locked(host)
                .await
                .diagnostics,
        );
        diagnostics.extend(self.mcp.reload().await);
        self.refresh_capabilities();
        self.publish_presentation(host);
        self.publish_update(SessionUpdate::State);
        Ok(ExtensionOutcome::Applied { diagnostics })
    }
}

fn selected_scope(scope: ExtensionScope, entry: &ExtensionEntry) -> ExtensionScope {
    if scope == ExtensionScope::Effective {
        entry.scope
    } else {
        scope
    }
}
