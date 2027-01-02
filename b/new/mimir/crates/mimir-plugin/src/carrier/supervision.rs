// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! First failure per generation fails the mount; only post-commit failures restart, with backoff and a budget.

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, Weak},
    time::{Duration, Instant},
};

use mimir_runtime::{DiagnosticStage, MountHandle};

use crate::foundation::{DiagnosticSeverity, DiagnosticsService, OperationContext};

/// Delays before restarts inside [`RESTART_WINDOW`]; a failure after the last one leaves the mount failed.
const RESTART_BACKOFF: [Duration; 3] = [
    Duration::from_secs(1),
    Duration::from_secs(5),
    Duration::from_secs(30),
];
const RESTART_WINDOW: Duration = Duration::from_mins(10);
const OUTAGE_CAUSE_CHARS: usize = 200;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PluginStatus {
    /// `restart` is the scheduled supervised restart, or `None` when it stays down until plugins reload.
    Failed {
        plugin_id: String,
        cause: String,
        restart: Option<PluginRestart>,
    },
    /// A supervised restart activated the plugin again.
    Restarted { plugin_id: String },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PluginRestart {
    pub delay: Duration,
    /// 1-based number inside the restart window.
    pub attempt: usize,
    pub limit: usize,
}

impl PluginStatus {
    /// One bounded line without Wasm backtrace, as the model is told; the plugin log keeps the complete failure.
    #[must_use]
    pub fn cause_summary(&self) -> Option<String> {
        match self {
            Self::Failed { cause, .. } => Some(bounded_cause(cause)),
            Self::Restarted { .. } => None,
        }
    }
}

pub type PluginStatusSink = Arc<dyn Fn(PluginStatus) + Send + Sync>;

type ActivationLog = (DiagnosticsService, OperationContext);

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum Restart {
    #[default]
    None,
    /// A restart follows unless recovery fails or the budget is spent.
    Expected,
    Scheduled,
    Refused,
}

#[derive(Default)]
struct Supervisor {
    plugin_id: String,
    sink: Option<PluginStatusSink>,
    mount: Weak<MountHandle>,
    generation: u64,
    log: Option<ActivationLog>,
    activated: bool,
    never_restart: bool,
    restarted: bool,
    /// The newest carrier failure and the generation it ended.
    failure: Option<(u64, String)>,
    restart: Restart,
    restarts: RestartBudget,
}

#[derive(Default)]
struct RestartBudget(VecDeque<Instant>);

impl RestartBudget {
    fn admit(&mut self, now: Instant) -> Option<PluginRestart> {
        while self
            .0
            .front()
            .is_some_and(|start| now.saturating_duration_since(*start) >= RESTART_WINDOW)
        {
            self.0.pop_front();
        }
        let delay = *RESTART_BACKOFF.get(self.0.len())?;
        self.0.push_back(now);
        Some(PluginRestart {
            delay,
            attempt: self.0.len(),
            limit: RESTART_BACKOFF.len(),
        })
    }
}

/// Reports from an older generation are ignored.
#[derive(Clone, Default)]
pub(super) struct MountFailure {
    supervisor: Arc<Mutex<Supervisor>>,
    generation: u64,
}

impl MountFailure {
    pub(super) fn prevent_restart(&self) {
        self.supervisor().never_restart = true;
    }

    pub(super) fn new(plugin_id: String, sink: Option<PluginStatusSink>) -> Self {
        Self {
            supervisor: Arc::new(Mutex::new(Supervisor {
                plugin_id,
                sink,
                ..Supervisor::default()
            })),
            generation: 0,
        }
    }

    fn supervisor(&self) -> std::sync::MutexGuard<'_, Supervisor> {
        self.supervisor
            .lock()
            .expect("carrier supervisor is available")
    }

    pub(super) fn bind(&self, mount: &Arc<MountHandle>) {
        self.supervisor().mount = Arc::downgrade(mount);
    }

    pub(super) fn begin(&self, generation: u64) -> Self {
        let mut supervisor = self.supervisor();
        supervisor.restarted = supervisor.restart == Restart::Scheduled;
        supervisor.restart = Restart::None;
        supervisor.generation = generation;
        supervisor.log = None;
        supervisor.activated = false;
        Self {
            supervisor: Arc::clone(&self.supervisor),
            generation,
        }
    }

    pub(super) fn log_to(&self, diagnostics: DiagnosticsService, context: OperationContext) {
        let mut supervisor = self.supervisor();
        if supervisor.generation == self.generation {
            supervisor.log = Some((diagnostics, context));
        }
    }

    pub(super) fn activated(&self) {
        let mut supervisor = self.supervisor();
        if supervisor.generation != self.generation {
            return;
        }
        supervisor.activated = true;
        if std::mem::take(&mut supervisor.restarted) {
            let status = PluginStatus::Restarted {
                plugin_id: supervisor.plugin_id.clone(),
            };
            let (log, sink) = (supervisor.log.clone(), supervisor.sink.clone());
            drop(supervisor);
            announce(log.as_ref(), sink.as_ref(), status);
        }
    }

    pub(super) fn report(&self, stage: &str, message: String) {
        let mut supervisor = self.supervisor();
        if supervisor.generation != self.generation
            || supervisor
                .failure
                .as_ref()
                .is_some_and(|(generation, _)| *generation == self.generation)
        {
            return;
        }
        supervisor.failure = Some((self.generation, message.clone()));
        supervisor.restart = if supervisor.activated && !supervisor.never_restart {
            Restart::Expected
        } else {
            Restart::Refused
        };
        let plugin_id = supervisor.plugin_id.clone();
        let log = supervisor.log.clone();
        let mount = supervisor.mount.upgrade();
        drop(supervisor);
        tracing::error!(
            target: "mimir_plugin",
            plugin = %plugin_id,
            generation = self.generation,
            stage,
            "plugin carrier failed: {message}"
        );
        if let Some((diagnostics, context)) = &log {
            diagnostics.emit(
                context,
                DiagnosticSeverity::Error,
                "carrier-failure".into(),
                format!("stage={stage}: {message}"),
            );
        }
        if let Some(mount) = mount {
            let failure = self.clone();
            tokio::spawn(async move {
                tokio::task::yield_now().await;
                mount.carrier_failed(message).await;
                failure.supervise(mount).await;
            });
        }
    }

    async fn supervise(self, mount: Arc<MountHandle>) {
        let Some(failures) = mount.failure().await else {
            return;
        };
        let recovered = failures
            .iter()
            .all(|failure| failure.stage() == DiagnosticStage::Carrier);
        let (restart, status, log, sink) = {
            let mut supervisor = self.supervisor();
            if supervisor.generation != self.generation {
                return;
            }
            let restart = (supervisor.restart == Restart::Expected && recovered)
                .then(|| supervisor.restarts.admit(Instant::now()))
                .flatten();
            supervisor.restart = if restart.is_some() {
                Restart::Scheduled
            } else {
                Restart::Refused
            };
            let status = PluginStatus::Failed {
                plugin_id: supervisor.plugin_id.clone(),
                cause: supervisor
                    .failure
                    .as_ref()
                    .map(|(_, cause)| cause.clone())
                    .unwrap_or_default(),
                restart,
            };
            (
                restart,
                status,
                supervisor.log.clone(),
                supervisor.sink.clone(),
            )
        };
        announce(log.as_ref(), sink.as_ref(), status);
        let Some(restart) = restart else {
            return;
        };
        let mount = Arc::downgrade(&mount);
        tokio::time::sleep(restart.delay).await;
        let Some(mount) = mount.upgrade() else {
            return;
        };
        if !mount.restart().await {
            return;
        }
        let Some(failures) = mount.failure().await else {
            return;
        };
        // The restart itself failed to activate; that is never restarted.
        let cause = failures
            .iter()
            .map(mimir_runtime::ContextDiagnostic::message)
            .collect::<Vec<_>>()
            .join("; ");
        let (status, log, sink) = {
            let mut supervisor = self.supervisor();
            let generation = supervisor.generation;
            supervisor.restarted = false;
            if supervisor
                .failure
                .as_ref()
                .is_some_and(|(failed, _)| *failed == generation)
            {
                // That activation reported its own carrier failure.
                return;
            }
            supervisor.restart = Restart::Refused;
            supervisor.failure = Some((generation, cause.clone()));
            (
                PluginStatus::Failed {
                    plugin_id: supervisor.plugin_id.clone(),
                    cause,
                    restart: None,
                },
                supervisor.log.clone(),
                supervisor.sink.clone(),
            )
        };
        announce(log.as_ref(), sink.as_ref(), status);
    }

    pub(super) fn ensure_healthy(&self) -> Result<(), String> {
        let supervisor = self.supervisor();
        match &supervisor.failure {
            Some((generation, message)) if *generation == self.generation => {
                Err(format!("guest Activation carrier has failed: {message}"))
            }
            _ if supervisor.generation != self.generation => {
                Err("guest activation has retired".to_string())
            }
            _ => Ok(()),
        }
    }

    /// True if this activation failed or a restart is pending; a retired mount is not down.
    pub(super) async fn is_down(&self) -> bool {
        let (failed, mount) = {
            let supervisor = self.supervisor();
            let failed = supervisor.generation == self.generation
                && supervisor
                    .failure
                    .as_ref()
                    .is_some_and(|(failed, _)| *failed == self.generation);
            (failed, supervisor.mount.upgrade())
        };
        let Some(mount) = mount else {
            return false;
        };
        mount.retirement().await.is_none() && (failed || mount.active_generation().await.is_none())
    }

    pub(super) fn plugin_id(&self) -> String {
        self.supervisor().plugin_id.clone()
    }

    pub(super) fn outage(&self) -> Option<String> {
        let supervisor = self.supervisor();
        let (failed, cause) = supervisor.failure.as_ref()?;
        if *failed < self.generation {
            return None;
        }
        let cause = bounded_cause(cause);
        let plugin = &supervisor.plugin_id;
        Some(if *failed < supervisor.generation && supervisor.activated {
            format!(
                "provider plugin `{plugin}` restarted after a failure ({cause}); call the tool again"
            )
        } else if supervisor.restarted
            || matches!(supervisor.restart, Restart::Expected | Restart::Scheduled)
        {
            format!(
                "provider plugin `{plugin}` is not running ({cause}); restarting — continue other work"
            )
        } else {
            format!(
                "provider plugin `{plugin}` is not running ({cause}) and stays down until plugins are reloaded — continue other work"
            )
        })
    }
}

/// Wasmtime puts the guest backtrace between a failed call and its trap.
const WASM_BACKTRACE: &str = "error while executing at wasm backtrace:";
const WASM_TRAP: &str = "wasm trap:";

fn bounded_cause(cause: &str) -> String {
    let (head, trap) = cause
        .split_once(WASM_BACKTRACE)
        .map_or((cause, None), |(head, frames)| {
            (head, frames.find(WASM_TRAP).map(|at| &frames[at..]))
        });
    let head = head.lines().next().unwrap_or_default().trim();
    let line = match trap.and_then(|trap| trap.lines().next()) {
        Some(trap) => format!("{head} {}", trap.trim()).trim().to_string(),
        None => head.trim_end_matches(':').to_string(),
    };
    mimir_types::text::truncate_end_with_marker(&line, OUTAGE_CAUSE_CHARS, "…")
}

fn announce(log: Option<&ActivationLog>, sink: Option<&PluginStatusSink>, status: PluginStatus) {
    let (severity, message) = match &status {
        PluginStatus::Failed {
            plugin_id,
            restart: Some(restart),
            ..
        } => {
            tracing::warn!(
                target: "mimir_plugin",
                plugin = %plugin_id,
                delay_ms = restart.delay.as_millis(),
                attempt = restart.attempt,
                limit = restart.limit,
                "restarting plugin after carrier failure"
            );
            (
                DiagnosticSeverity::Warning,
                format!(
                    "restarting in {} ms ({}/{})",
                    restart.delay.as_millis(),
                    restart.attempt,
                    restart.limit
                ),
            )
        }
        PluginStatus::Failed {
            plugin_id,
            cause,
            restart: None,
        } => {
            tracing::error!(
                target: "mimir_plugin",
                plugin = %plugin_id,
                "plugin stays failed until plugins are reloaded: {cause}"
            );
            (
                DiagnosticSeverity::Error,
                format!("not restarted; stays failed until plugins are reloaded: {cause}"),
            )
        }
        PluginStatus::Restarted { plugin_id } => {
            tracing::info!(
                target: "mimir_plugin",
                plugin = %plugin_id,
                "plugin restarted after carrier failure"
            );
            (DiagnosticSeverity::Info, "restarted".to_string())
        }
    };
    if let Some((diagnostics, context)) = log {
        diagnostics.emit(context, severity, "carrier-restart".into(), message);
    }
    if let Some(sink) = sink {
        sink(status);
    }
}
