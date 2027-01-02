// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Management never starts, reloads or retires a server.
use std::path::PathBuf;

use super::{BTreeMap, BTreeSet, McpRuntime, McpServerStatus, ServerState, config, read_lock};
use config::inventory::{McpConfigInventory, McpConfigState};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum McpManagementSource {
    Configured,
    Session,
    Attachment,
}

impl McpManagementSource {
    pub(crate) const fn read_only(self) -> bool {
        !matches!(self, Self::Configured)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct McpManagementServer {
    pub(crate) name: String,
    pub(crate) source: McpManagementSource,
    pub(crate) desired_state: Option<McpConfigState>,
    pub(crate) desired_path: Option<PathBuf>,
    pub(crate) live: Option<McpServerStatus>,
    /// Desired enabled config differs from the retained one; a connection failure alone is not pending.
    pub(crate) pending_apply: bool,
    pub(crate) diagnostics: Vec<String>,
}

#[derive(Default)]
pub(super) struct McpRevisions {
    desired: Option<([u8; 32], BTreeMap<String, config::ServerConfig>)>,
    saved: String,
    pub(super) applied: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct McpManagementSnapshot {
    pub(crate) saved_revision: String,
    pub(crate) applied_revision: Option<String>,
    /// Identity is (name, source).
    pub(crate) servers: Vec<McpManagementServer>,
    pub(crate) diagnostics: Vec<String>,
}

impl McpRuntime {
    /// Never waits for configuration work or takes an execution lease.
    pub(crate) fn desired_revision(&self, inventory: &McpConfigInventory) -> String {
        let key = (inventory.revision, inventory.loaded().servers.clone());
        let mut revisions = super::lock(&self.inner.revisions);
        if revisions.desired.as_ref() != Some(&key) {
            revisions.desired = Some(key);
            revisions.saved = uuid::Uuid::new_v4().to_string();
        }
        revisions.saved.clone()
    }

    pub(crate) fn management_snapshot(&self) -> Result<McpManagementSnapshot, String> {
        let inventory = self.inner.source.as_ref().map(|source| {
            config::inventory::load(&source.agent_dir, &source.cwd, source.project_trusted_now())
        });
        self.management_snapshot_for(inventory.as_ref())
    }

    pub(crate) fn management_snapshot_for(
        &self,
        inventory: Option<&McpConfigInventory>,
    ) -> Result<McpManagementSnapshot, String> {
        let _configuration = self
            .inner
            .configuration
            .idle_guard()
            .ok_or_else(|| "MCP configuration is changing; refresh the snapshot".to_string())?;
        let current = read_lock(&self.inner.servers).clone();
        let sessions = read_lock(&self.inner.session_servers)
            .keys()
            .cloned()
            .collect::<BTreeSet<_>>();
        let attachments = read_lock(&self.inner.owned_servers)
            .values()
            .flatten()
            .cloned()
            .collect::<BTreeSet<_>>();

        let mut snapshot = McpManagementSnapshot::default();
        if let Some(inventory) = inventory {
            snapshot.saved_revision = self.desired_revision(inventory);
            let actual = current
                .iter()
                .filter(|(name, _)| !sessions.contains(*name) && !attachments.contains(*name))
                .map(|(name, server)| (name.clone(), server.config.clone()))
                .collect::<BTreeMap<_, _>>();
            let mut revisions = super::lock(&self.inner.revisions);
            if inventory.loaded().warnings.is_empty() && actual == inventory.loaded().servers {
                revisions.applied = Some(snapshot.saved_revision.clone());
            }
            snapshot.applied_revision.clone_from(&revisions.applied);
        }
        let mut configured = inventory.map_or_else(BTreeMap::new, |inventory| {
            snapshot.configured_rows(inventory)
        });
        let desired = inventory.map(McpConfigInventory::loaded);
        let names = configured
            .keys()
            .chain(current.keys())
            .cloned()
            .collect::<BTreeSet<_>>();
        for name in names {
            let source = if sessions.contains(&name) {
                McpManagementSource::Session
            } else if attachments.contains(&name) {
                McpManagementSource::Attachment
            } else {
                McpManagementSource::Configured
            };
            let live = current.get(&name);
            let wanted = desired
                .as_ref()
                .and_then(|desired| desired.servers.get(&name));
            let collision = source.read_only() && wanted.is_some();
            if configured.contains_key(&name) || !source.read_only() {
                let mut row = configured
                    .remove(&name)
                    .unwrap_or_else(|| McpManagementServer {
                        name: name.clone(),
                        source: McpManagementSource::Configured,
                        desired_state: None,
                        desired_path: None,
                        live: None,
                        pending_apply: false,
                        diagnostics: Vec::new(),
                    });
                let applied = live.filter(|_| !source.read_only());
                row.pending_apply = applied.map(|server| &server.config) != wanted;
                row.live = applied.map(|server| server.management_status());
                if collision {
                    row.diagnostics.push("Name conflicts with a read-only MCP server; reload cannot apply this definition".into());
                }
                snapshot.servers.push(row);
            }
            if source.read_only() {
                snapshot.servers.push(McpManagementServer {
                    name, source, desired_state: None, desired_path: None,
                    live: live.map(|server| server.management_status()), pending_apply: false,
                    diagnostics: if collision {
                        vec!["A disk definition conflicts with this read-only MCP server; its ownership is unchanged".into()]
                    } else { Vec::new() },
                });
            }
        }
        Ok(snapshot)
    }
}

impl McpManagementSnapshot {
    fn configured_rows(
        &mut self,
        inventory: &McpConfigInventory,
    ) -> BTreeMap<String, McpManagementServer> {
        for document in &inventory.documents {
            // Config diagnostics carry no resolved transport values or peer output.
            self.diagnostics.extend(document.diagnostics.clone());
        }
        let mut configured = BTreeMap::new();
        for (index, entry) in inventory.entries.iter().enumerate() {
            let effective = inventory.effective.get(&entry.name);
            if effective.is_some_and(|effective| effective.entry != index) {
                continue;
            }
            let diagnostics = entry.diagnostics.clone();
            configured.insert(
                entry.name.clone(),
                McpManagementServer {
                    name: entry.name.clone(),
                    source: McpManagementSource::Configured,
                    desired_state: Some(effective.map_or(entry.state, |effective| effective.state)),
                    desired_path: Some(inventory.documents[entry.document].path.clone()),
                    live: None,
                    pending_apply: false,
                    diagnostics,
                },
            );
        }
        configured
    }
}

impl ServerState {
    fn management_status(&self) -> McpServerStatus {
        let mut status = self.status();
        if status.error.is_some() {
            // Stdio errors can echo command arguments and peer-provided secrets.
            status.error = Some("MCP connection failed (transport details redacted)".into());
        }
        status
    }
}
