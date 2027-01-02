// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Plugin source or `settings.json` changes reconcile at the next idle boundary; unchanged plugins keep running.

use std::{
    sync::{
        Arc, Weak,
        atomic::Ordering::{AcqRel, Release},
    },
    time::Duration,
};

use mimir_plugin::session_control::SessionError;

use notify::{RecursiveMode, Watcher};

use super::SessionController;

const DEBOUNCE: Duration = Duration::from_millis(300);
const BUSY_RETRY: Duration = Duration::from_secs(1);
const RELOAD_DEFERRED: &str = "Plugins will reload when the current work finishes.";

impl SessionController {
    /// Dropping the reply leaves the reconciliation and its idle retry alive in this controller.
    pub(crate) async fn reload_plugins(self: &Arc<Self>) -> Result<String, String> {
        if self.is_retiring() {
            return Err(SessionError::Closed.message());
        }
        if self.plugin_reload_pending.swap(true, AcqRel) {
            return Err("a plugin reload is already pending for this session".into());
        }
        let Ok(activity) = self.begin_command_activity() else {
            self.plugin_reload_pending.store(false, Release);
            return Err(SessionError::Closed.message());
        };
        let (reply, result) = tokio::sync::oneshot::channel();
        let controller = Arc::downgrade(self);
        tokio::spawn(async move {
            let _activity = activity;
            let Some(session) = controller.upgrade() else {
                return;
            };
            let outcome = session.reconcile_plugins().await;
            if outcome.as_ref().err().is_some_and(|error| is_busy(error)) && !session.is_retiring()
            {
                let _ = reply.send(Ok(RELOAD_DEFERRED.to_string()));
                drop(session);
                let outcome = reconcile_when_idle(&controller).await;
                if let Some(session) = controller.upgrade() {
                    session.plugin_reload_pending.store(false, Release);
                    match outcome {
                        Some(Ok(outcome)) => session.display(super::reload_message(&outcome)),
                        Some(Err(error)) => {
                            session.display(format!("Plugin reload failed: {error}"));
                        }
                        None => {}
                    }
                }
            } else {
                session.plugin_reload_pending.store(false, Release);
                let _ = reply.send(outcome.map(|outcome| super::reload_message(&outcome)));
            }
        });
        result.await.map_err(|_| SessionError::Closed.message())?
    }

    /// Best effort: without a watcher, `/plugins reload` still works.
    pub(crate) fn watch_plugin_catalog(self: &Arc<Self>) {
        let agent_dir = self.runtime.config_store().agent_dir().to_path_buf();
        let catalog = agent_dir.join("plugins");
        if std::fs::create_dir_all(&catalog).is_err() {
            return;
        }
        let (notify_change, mut changes) = tokio::sync::mpsc::unbounded_channel();
        let relevant = catalog.clone();
        let change_owner = Arc::downgrade(self);
        let Ok(mut watcher) =
            notify::recommended_watcher(move |event: notify::Result<notify::Event>| {
                if let Ok(event) = event
                    && !event.kind.is_access()
                    && event.paths.iter().any(|path| {
                        path.starts_with(&relevant)
                            || path.file_name().is_some_and(|name| name == "settings.json")
                    })
                    && let Some(session) = change_owner.upgrade()
                    && let Ok(activity) = session.begin_command_activity()
                {
                    let _ = notify_change.send(activity);
                }
            })
        else {
            return;
        };
        if watcher.watch(&catalog, RecursiveMode::Recursive).is_err() {
            return;
        }
        // Settings files are replaced atomically, so watch their directories.
        let _ = watcher.watch(&agent_dir, RecursiveMode::NonRecursive);
        let project = self.cwd.join(".mimir");
        if project.is_dir() {
            let _ = watcher.watch(&project, RecursiveMode::NonRecursive);
        }
        *self
            .plugin_watch
            .lock()
            .expect("plugin watch mutex poisoned") = Some(watcher);
        let controller = Arc::downgrade(self);
        tokio::spawn(async move {
            let mut shown = match controller.upgrade() {
                Some(session) => session
                    .reconcile_plugins()
                    .await
                    .map(|outcome| outcome.diagnostics)
                    .unwrap_or_default(),
                None => return,
            };
            while let Some(_activity) = changes.recv().await {
                tokio::time::sleep(DEBOUNCE).await;
                while changes.try_recv().is_ok() {}
                let Some(outcome) = reconcile_when_idle(&controller).await else {
                    return;
                };
                while changes.try_recv().is_ok() {}
                match outcome {
                    Ok(outcome) if outcome.changed > 0 || outcome.diagnostics != shown => {
                        if let Some(session) = controller.upgrade() {
                            session.display(super::reload_message(&outcome));
                        }
                        shown = outcome.diagnostics;
                    }
                    Ok(_) => {}
                    Err(error) => {
                        if let Some(session) = controller.upgrade() {
                            session.display(format!("Plugin reload failed: {error}"));
                        }
                    }
                }
            }
        });
    }
}

async fn reconcile_when_idle(
    controller: &Weak<SessionController>,
) -> Option<Result<super::super::host::ReconcileOutcome, String>> {
    loop {
        let session = controller.upgrade()?;
        if session.is_retiring() {
            return None;
        }
        match session.reconcile_plugins().await {
            Err(error) if is_busy(&error) => {}
            outcome => return Some(outcome),
        }
        drop(session);
        tokio::time::sleep(BUSY_RETRY).await;
    }
}

fn is_busy(error: &str) -> bool {
    ["idle", "must finish", "active", "admission is closed"]
        .iter()
        .any(|busy| error.contains(busy))
}
