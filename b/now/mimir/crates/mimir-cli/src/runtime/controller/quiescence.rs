// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::SessionController;
use mimir_plugin::session_control::{Quiescence, SessionError};
use std::sync::Arc;

pub(super) struct CommandActivity(Arc<SessionController>);
impl Drop for CommandActivity {
    fn drop(&mut self) {
        self.0
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .active_commands -= 1;
        self.0.idle.notify_waiters();
    }
}

impl SessionController {
    pub(super) fn begin_command_activity(self: &Arc<Self>) -> Result<CommandActivity, String> {
        let mut lifecycle = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned");
        lifecycle.ensure_active()?;
        lifecycle.epoch = lifecycle.epoch.saturating_add(1);
        lifecycle.active_commands += 1;
        Ok(CommandActivity(self.clone()))
    }
    fn eligibility_epoch(&self) -> u64 {
        let children = self.subagents();
        self.eligibility_epoch_locked(
            &self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned"),
            &children,
        )
    }
    fn eligibility_epoch_locked(
        &self,
        lifecycle: &super::ControllerLifecycle,
        children: &crate::subagents::runs::SubagentRuns,
    ) -> u64 {
        [
            lifecycle.epoch,
            self.host_operation.activity_epoch(),
            self.keyed_admission.activity_epoch(),
            self.cancelled_flush.activity_epoch(),
            self.tool_runtime.activity_epoch(),
            self.mcp.activity_epoch(),
            children.activity_epoch(),
            self.follow_ups.activity_epoch(),
            self.composition.activity_epoch(),
        ]
        .into_iter()
        .fold(0_u64, u64::saturating_add)
    }

    pub(crate) fn quiescence(&self) -> Result<Quiescence, SessionError> {
        if self.is_retiring() {
            return Err(SessionError::Closed);
        }
        let epoch = self.eligibility_epoch();
        // Lock order: never acquire the child-owner mutex while holding lifecycle admission.
        let children = self.subagents();
        let lifecycle = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned");
        let quiescent = !lifecycle.retiring
            && !lifecycle.configuring
            && lifecycle.active_request.is_none()
            && lifecycle.failed_terminal_settlement.is_none()
            && !lifecycle.user_cancellation.is_pending()
            && !lifecycle.protection_cleanup_pending
            && lifecycle.active_commands == 0
            && self.host_operation.is_idle()
            && self.keyed_admission.is_idle()
            && self.cancelled_flush.is_idle()
            && self.host.try_lock().is_ok()
            && self.composition.is_quiescent()
            && self.tool_runtime.is_quiescent()
            && self.mcp.is_quiescent()
            && children.is_quiescent()
            && !self.follow_ups.has_unsettled()
            && self
                .user_requests
                .lock()
                .expect("user request mutex poisoned")
                .is_empty();
        drop(lifecycle);
        let after = self.eligibility_epoch();
        Ok(Quiescence {
            epoch: after,
            quiescent: quiescent && epoch == after && after != u64::MAX,
        })
    }

    /// The closure runs while every admission family is fenced, including composition uses.
    fn with_quiescence<T>(
        &self,
        action: impl FnOnce(
            &mut super::ControllerLifecycle,
            &mut mimir_runtime::ContextQuiescenceGuard<'_>,
            &crate::subagents::runs::SubagentRuns,
        ) -> T,
    ) -> Option<T> {
        let _host_operation = self.host_operation.idle_guard()?;
        let _keyed = self.keyed_admission.idle_guard()?;
        let _flush = self.cancelled_flush.idle_guard()?;
        let host = self.host.try_lock().ok()?;
        let _host = host.as_ref()?;
        let mut composition = self.composition.try_quiescence_guard()?;
        let _tools = self.tool_runtime.try_configuration_guard().ok()?;
        let _mcp = self.mcp.try_retirement_guard().ok()?;
        let children = self.subagents();
        let _children = children.try_retirement_guard().ok()?;
        let mut lifecycle = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned");
        if lifecycle.retiring
            || lifecycle.configuring
            || lifecycle.active_request.is_some()
            || lifecycle.failed_terminal_settlement.is_some()
            || lifecycle.user_cancellation.is_pending()
            || lifecycle.protection_cleanup_pending
            || lifecycle.active_commands != 0
            || self.follow_ups.has_unsettled()
            || !self
                .user_requests
                .lock()
                .expect("user request mutex poisoned")
                .is_empty()
        {
            return None;
        }
        Some(action(&mut lifecycle, &mut composition, &children))
    }

    pub(crate) fn retire_if_quiescent(&self, epoch: u64) -> bool {
        self.with_quiescence(|lifecycle, composition, children| {
            if epoch == u64::MAX || self.eligibility_epoch_locked(lifecycle, children) != epoch {
                return false;
            }
            if lifecycle.active_request.is_some()
                || lifecycle.active_commands != 0
                || lifecycle.configuring
                || lifecycle.user_cancellation.is_pending()
            {
                return false;
            }
            lifecycle.retire();
            composition.close_admission();
            // Escaped tool/MCP/child handles must not admit work before the cleanup task starts.
            self.tool_runtime.close_admission();
            self.mcp.close_admission();
            children.close_admission();
            true
        })
        .unwrap_or(false)
    }
}
