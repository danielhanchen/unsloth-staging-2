// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};

use color_eyre::eyre::{Context, Result};
use serde_json::{Value, json};
use tracing_subscriber::{layer::SubscriberExt as _, util::SubscriberInitExt as _};

use crate::session::SessionConfig;

mod trace_payload;

pub(crate) use trace_payload::{event_payload, redact_text, redact_value};

const TRACE_ENV: &str = "MIMIR_AGENT_TRACE";
const HOST_LOG_ENV: &str = "MIMIR_LOG";
const HOST_LOG_ROTATE_BYTES: u64 = 8 * 1024 * 1024;

/// Best effort: a missing log never stops Mimir.
pub(crate) fn install_host_log(agent_dir: &std::path::Path) {
    let level = std::env::var(HOST_LOG_ENV)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(tracing::level_filters::LevelFilter::INFO);
    if level == tracing::level_filters::LevelFilter::OFF {
        return;
    }
    let directory = agent_dir.join("logs");
    let path = directory.join("mimir.log");
    if fs::metadata(&path).is_ok_and(|metadata| metadata.len() >= HOST_LOG_ROTATE_BYTES) {
        let _ = fs::rename(&path, path.with_extension("log.1"));
    }
    let Ok(file) = fs::create_dir_all(&directory)
        .and_then(|()| OpenOptions::new().create(true).append(true).open(&path))
    else {
        return;
    };
    // Dependencies log at most warnings, so debug and trace stay readable.
    let filter = tracing_subscriber::filter::Targets::new()
        .with_target("mimir", level)
        .with_default(level.min(tracing::level_filters::LevelFilter::WARN));
    let _ = tracing_subscriber::registry()
        .with(
            tracing_subscriber::fmt::layer()
                .with_writer(Mutex::new(file))
                .with_ansi(false),
        )
        .with(filter)
        .try_init();
}
const TRACE_SCHEMA: &str = "mimir.agent_trace.v1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentTraceSettings {
    pub enabled: bool,
    pub dir: Option<PathBuf>,
}

impl AgentTraceSettings {
    pub fn from_env() -> Self {
        Self {
            enabled: std::env::var(TRACE_ENV).is_ok_and(|value| trace_enabled_value(&value)),
            dir: None,
        }
    }

    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            dir: None,
        }
    }
}

impl Default for AgentTraceSettings {
    fn default() -> Self {
        Self::disabled()
    }
}

#[derive(Debug, Clone)]
pub struct AgentTraceRecorder {
    session_id: String,
    inner: Arc<Mutex<TraceWriter>>,
}

impl AgentTraceRecorder {
    pub fn start(session: &SessionConfig) -> Result<Option<Self>> {
        if !session.trace.enabled {
            return Ok(None);
        }

        let path = session.trace_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).wrap_err_with(|| {
                format!("failed to create trace directory {}", parent.display())
            })?;
        }

        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .wrap_err_with(|| format!("failed to open agent trace {}", path.display()))?;

        let mut writer = TraceWriter::new(file, session, path);
        let trace_path = writer.path.display().to_string();
        let payload = json!({
            "cwd": session.cwd.display().to_string(),
            "trace_env": TRACE_ENV,
            "trace_path": trace_path,
        });
        writer
            .write_record("trace_start", &payload)
            .wrap_err("failed to write trace_start record")?;

        Ok(Some(Self {
            session_id: session.id.clone(),
            inner: Arc::new(Mutex::new(writer)),
        }))
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn record_observation(
        &self,
        observation: &mimir_agent::SessionObservation,
    ) -> io::Result<()> {
        let (event_name, event) = event_payload(&observation.event);
        let payload = json!({
            "observation_sequence": observation.sequence,
            "source": {
                "session_id": &observation.source.session_id,
                "run_id": &observation.source.run_id,
                "agent_id": &observation.source.agent_id,
                "parent_agent_id": &observation.source.parent_agent_id,
                "turn": observation.source.turn,
                "model_attempt": observation.source.model_attempt,
                "tool_call_id": &observation.source.tool_call_id,
            },
            "event": event,
        });
        self.record_internal(event_name, &payload)
    }

    pub fn record_agent_rebuilt(&self, active_tools: &[String], available_tools: &[String]) {
        let payload = json!({
            "active_tools": active_tools,
            "available_tools": available_tools,
        });
        let _ = self.record_internal("agent_rebuilt", &payload);
    }

    pub fn record_run_finished(&self, payload: &Value) -> io::Result<()> {
        self.record_internal("run_finished", payload)
    }

    pub fn record_plugin_model_request(
        &self,
        plugin_id: &str,
        activation_id: &str,
        operation_id: &str,
        request: &mimir_provider::CompletionRequest,
    ) {
        let _ = self.record_internal(
            "plugin_model_request_start",
            &json!({
                "plugin_id": plugin_id,
                "activation_id": activation_id,
                "operation_id": operation_id,
                "model": request.model,
                "reasoning_effort": request.options.reasoning_effort,
            }),
        );
    }

    fn record_internal(&self, event_name: &str, payload: &Value) -> io::Result<()> {
        self.inner
            .lock()
            .map_err(|_| io::Error::other("agent trace writer lock poisoned"))?
            .write_record(event_name, payload)
    }
}

#[derive(Debug)]
struct TraceWriter {
    file: File,
    path: PathBuf,
    session_id: String,
    sequence: u64,
}

impl TraceWriter {
    fn new(file: File, session: &SessionConfig, path: PathBuf) -> Self {
        Self {
            file,
            path,
            session_id: session.id.clone(),
            sequence: 0,
        }
    }

    fn write_record(&mut self, event_name: &str, payload: &Value) -> io::Result<()> {
        self.sequence = self.sequence.saturating_add(1);
        let record = json!({
            "schema": TRACE_SCHEMA,
            "sequence": self.sequence,
            "timestamp_ms": unix_timestamp_ms(),
            "session_id": &self.session_id,
            "event": event_name,
            "payload": payload,
        });
        let mut line = serde_json::to_vec(&record)?;
        line.push(b'\n');
        self.file.write_all(&line)
    }
}

fn unix_timestamp_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_millis())
}

fn trace_enabled_value(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}
