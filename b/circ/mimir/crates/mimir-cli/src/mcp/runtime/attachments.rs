// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{
    Arc, BTreeSet, CancellationToken, McpRuntime, Ordering, ServerState, SessionMcpServer, config,
    retire_all, write_lock,
};

impl McpRuntime {
    pub(crate) async fn attach_servers(
        &self,
        owner: &str,
        declarations: Vec<SessionMcpServer>,
        cancel: &CancellationToken,
    ) -> Result<bool, String> {
        let _configuration = tokio::select! {
            guard = self.inner.configuration.lock() => guard,
            () = cancel.cancelled() => return Ok(false),
        };
        if cancel.is_cancelled() {
            return Ok(false);
        }
        if self.inner.closed.load(Ordering::Acquire) {
            return Err("MCP runtime is closing".into());
        }
        let configured = self.inner.source.as_ref().map(config::load);
        let current = self.configured_names();
        let mut names = BTreeSet::new();
        for server in &declarations {
            if !names.insert(server.name().to_string())
                || current.contains(server.name())
                || configured
                    .as_ref()
                    .is_some_and(|config| config.servers.contains_key(server.name()))
            {
                return Err("MCP server name conflicts with configured or attached servers".into());
            }
        }
        let mut staged = StagedServers(
            declarations
                .into_iter()
                .map(|server| {
                    let (name, config) = server.into_config();
                    Arc::new(ServerState::new(name, config))
                })
                .collect(),
        );
        for server in &staged.0 {
            if server
                .connect_with_deadline(cancel, None, true)
                .await
                .is_err()
            {
                // Never expose transport diagnostics: URL, headers or peer data.
                let settled = retire_all(staged.0.clone()).await;
                staged.0.clear();
                if settled && cancel.is_cancelled() {
                    return Ok(false);
                }
                return Err(if settled {
                    "MCP attachment connection failed"
                } else {
                    "MCP attachment connection failed; cleanup did not settle"
                }
                .into());
            }
        }
        if cancel.is_cancelled() {
            let settled = retire_all(staged.0.clone()).await;
            staged.0.clear();
            return if settled {
                Ok(false)
            } else {
                Err("MCP attachment cleanup did not settle".into())
            };
        }

        // No await between publication and returning ownership to the caller.
        let mut servers = write_lock(&self.inner.servers);
        servers.extend(
            std::mem::take(&mut staged.0)
                .into_iter()
                .map(|server| (server.name.clone(), server)),
        );
        write_lock(&self.inner.owned_servers).insert(owner.into(), names.into_iter().collect());
        Ok(true)
    }

    pub(crate) async fn detach_servers(&self, owner: &str) -> Result<(), String> {
        let _configuration = self.inner.configuration.lock().await;
        let names = write_lock(&self.inner.owned_servers)
            .remove(owner)
            .unwrap_or_default();
        let removed = {
            let mut servers = write_lock(&self.inner.servers);
            names
                .into_iter()
                .filter_map(|name| servers.remove(&name))
                .collect()
        };
        // Removal never reloads files or reconnects, so a broken endpoint cannot prevent release.
        if retire_all(removed).await {
            Ok(())
        } else {
            Err("MCP attachment cleanup did not settle".into())
        }
    }
}

/// Cancelled admission must also retire servers already initialized.
struct StagedServers(Vec<Arc<ServerState>>);

impl Drop for StagedServers {
    fn drop(&mut self) {
        if !self.0.is_empty() {
            let servers = std::mem::take(&mut self.0);
            tokio::spawn(async move { retire_all(servers).await });
        }
    }
}
