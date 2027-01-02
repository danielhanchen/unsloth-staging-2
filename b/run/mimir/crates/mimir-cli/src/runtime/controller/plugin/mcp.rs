// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use mimir_plugin::session_control::{PluginMcpAttachment, SessionError};
use tokio::sync::watch;

use crate::runtime::session_registry::SessionAttachment;

type Completion = Option<Result<(), String>>;

pub(super) struct McpGrant {
    pub(super) owner: String,
    cleanup: Mutex<Option<(Arc<SessionAttachment>, watch::Sender<Completion>)>>,
    completed: watch::Receiver<Completion>,
}

impl McpGrant {
    pub(super) fn new(session: Arc<SessionAttachment>) -> Arc<Self> {
        let (sender, completed) = watch::channel(None);
        Arc::new(Self {
            owner: mimir_memory::new_session_id(),
            cleanup: Mutex::new(Some((session, sender))),
            completed,
        })
    }

    fn start_cleanup(&self) {
        let Some((session, completed)) = self
            .cleanup
            .lock()
            .expect("MCP grant cleanup mutex poisoned")
            .take()
        else {
            return;
        };
        let owner = self.owner.clone();
        // Once started, cleanup outlives a cancelled close() wait.
        tokio::spawn(async move {
            let result = session.controller.mcp.detach_servers(&owner).await;
            session.controller.refresh_capabilities();
            let release = SessionAttachment::release_plugin(session).await;
            completed.send_replace(Some(result.and(release)));
        });
    }
}

#[async_trait]
impl PluginMcpAttachment for McpGrant {
    async fn close(&self) -> Result<(), SessionError> {
        self.start_cleanup();
        Ok(self
            .completed
            .clone()
            .wait_for(Option::is_some)
            .await
            .map_err(|_| SessionError::Failed("MCP attachment cleanup completion was lost".into()))?
            .as_ref()
            .expect("completed MCP cleanup")
            .clone()
            .map_err(SessionError::Failed)?)
    }
}

impl Drop for McpGrant {
    fn drop(&mut self) {
        self.start_cleanup();
    }
}
