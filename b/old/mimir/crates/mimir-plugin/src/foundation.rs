// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use mimir_runtime::{
    ActivationScope, Component, ComponentResult, ComponentSpec, MountId, ServiceKey, UseGate,
};
use sha2::{Digest, Sha256};

use crate::{
    Frontend,
    host_system::{HOST_SYSTEM_SERVICE, HostSystemService},
};

pub(crate) const PLUGIN_RUNTIME_SERVICE: ServiceKey<PluginRuntimeService> =
    ServiceKey::new("mimir.plugin-runtime");
pub(crate) const PLUGIN_STATE_SERVICE: ServiceKey<crate::PluginStateService> =
    ServiceKey::new("mimir.plugin-state");

pub const PROMPT_CONTEXT_SERVICE: ServiceKey<mimir_tools::prompt_context::PromptContextRegistry> =
    ServiceKey::new("mimir.prompt-context-registry");

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OperationSnapshot {
    pub frontend: Frontend,
    pub session_id: Option<String>,
    pub workspace_id: String,
    pub operation_id: String,
    pub deadline_remaining_ms: Option<u64>,
    pub cancelled: bool,
}

impl OperationContext {
    pub(crate) fn plugin_id(&self) -> &str {
        &self.plugin_id
    }

    pub(crate) fn agent_run_call(
        &self,
        activation_id: &str,
        sequence: u64,
    ) -> crate::AgentRunCallContext {
        crate::AgentRunCallContext {
            plugin_id: self.plugin_id.to_string(),
            activation_id: activation_id.to_string(),
            operation_id: opaque_id(
                "operation",
                format!("{}:agent-run:{sequence}", self.operation_id).as_bytes(),
            ),
            deadline: self.deadline,
            parent_cancelled: self.cancelled.clone(),
            gate: Some(self.gate.clone()),
        }
    }

    pub(crate) fn mcp_call(
        &self,
        activation_id: &str,
        sequence: u64,
        cancellation: tokio_util::sync::CancellationToken,
    ) -> crate::McpCallContext {
        let operation_id = opaque_id(
            "operation",
            format!("{}:mcp-operation:{sequence}", self.operation_id).as_bytes(),
        );
        crate::McpCallContext {
            plugin_id: self.plugin_id.to_string(),
            activation_id: activation_id.to_string(),
            operation_id,
            deadline: self.deadline,
            cancellation,
            parent_cancelled: self.cancelled.clone(),
            gate: Some(self.gate.clone()),
            events: None,
        }
    }
}

#[derive(Clone)]
pub struct OperationContextService {
    frontend: Frontend,
    session_id: Option<Arc<str>>,
    workspace_id: Arc<str>,
}

impl std::fmt::Debug for OperationContextService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OperationContextService")
            .field("frontend", &self.frontend)
            .field("session_id", &self.session_id)
            .field("workspace_id", &self.workspace_id)
            .finish()
    }
}

impl OperationContextService {
    fn new(frontend: Frontend, session_identity: Option<&str>, workspace_identity: &Path) -> Self {
        Self {
            frontend,
            session_id: session_identity.map(Into::into),
            workspace_id: opaque_path_id("workspace", workspace_identity).into(),
        }
    }

    pub(crate) fn activation(
        &self,
        plugin_id: &str,
        owner: MountId,
        generation: u64,
        gate: UseGate,
        deadline: Option<tokio::time::Instant>,
    ) -> OperationContext {
        OperationContext {
            frontend: self.frontend,
            session_id: self.session_id.clone(),
            command_invocation: None,
            workspace_id: self.workspace_id.clone(),
            operation_kind: "activation".into(),
            operation_id: opaque_id(
                "operation",
                format!("{plugin_id}:{owner}:{generation}").as_bytes(),
            )
            .into(),
            plugin_id: plugin_id.into(),
            owner,
            generation,
            gate,
            cancelled: None,

            deadline,
        }
    }
}

#[derive(Clone)]
pub(crate) struct OperationContext {
    frontend: Frontend,
    session_id: Option<Arc<str>>,
    command_invocation: Option<Arc<str>>,
    workspace_id: Arc<str>,
    operation_kind: Arc<str>,
    operation_id: Arc<str>,
    plugin_id: Arc<str>,
    owner: MountId,
    generation: u64,
    gate: UseGate,
    cancelled: Option<tokio_util::sync::CancellationToken>,

    deadline: Option<tokio::time::Instant>,
}

impl OperationContext {
    pub(crate) fn activation_identity(
        plugin_id: &str,
        owner: MountId,
        generation: u64,
        gate: UseGate,
        deadline: Option<tokio::time::Instant>,
    ) -> Self {
        Self {
            frontend: Frontend::Headless,
            session_id: None,
            command_invocation: None,
            workspace_id: "workspace-unavailable".into(),
            operation_kind: "activation".into(),
            operation_id: opaque_id(
                "operation",
                format!("{plugin_id}:{owner}:{generation}").as_bytes(),
            )
            .into(),
            plugin_id: plugin_id.into(),
            owner,
            generation,
            gate,
            cancelled: None,
            deadline,
        }
    }

    pub(crate) fn call(
        &self,
        kind: &str,
        sequence: u64,
        identity: Option<&str>,
        cancelled: tokio_util::sync::CancellationToken,
        deadline: Option<tokio::time::Instant>,
    ) -> Self {
        let mut context = self.clone();
        context.operation_kind = kind.into();
        let identity = identity.map_or_else(|| sequence.to_string(), str::to_owned);
        context.operation_id = opaque_id(
            "operation",
            format!("{}:{kind}:{identity}", self.operation_id).as_bytes(),
        )
        .into();
        context.cancelled = Some(cancelled);
        context.deadline = deadline;
        context
    }
    pub(crate) fn allows_tool_updates(&self) -> bool {
        matches!(
            self.operation_kind.as_ref(),
            "tool-execution" | "contributed-tool"
        )
    }

    pub(crate) fn with_command(
        mut self,
        session_id: Option<Arc<str>>,
        invocation: Option<Arc<str>>,
    ) -> Self {
        self.session_id = session_id;
        self.command_invocation = invocation;
        self
    }

    pub(crate) fn tool_call(
        &self,
        parent: Option<mimir_tools::ToolContext>,
    ) -> crate::ToolCallContext {
        crate::ToolCallContext {
            plugin_id: self.plugin_id.to_string(),
            command_invocation: self.command_invocation.clone(),
            cancellation: self.cancelled.clone().unwrap_or_default(),
            deadline: self.deadline,
            parent,
        }
    }

    pub(crate) fn model_call(
        &self,
        activation_id: &str,
        sequence: u64,
        cancellation: tokio_util::sync::CancellationToken,
    ) -> crate::ModelCallContext {
        let operation_id = opaque_id(
            "operation",
            format!("{}:model-inference:{sequence}", self.operation_id).as_bytes(),
        );
        crate::ModelCallContext {
            plugin_id: self.plugin_id.to_string(),
            activation_id: activation_id.to_string(),
            operation_id,
            deadline: self.deadline,
            cancellation,

            parent_cancelled: self.cancelled.clone(),
            gate: Some(self.gate.clone()),
        }
    }

    pub(crate) fn forwarded(
        &self,
    ) -> (
        Option<Arc<str>>,
        Option<tokio::time::Instant>,
        tokio_util::sync::CancellationToken,
    ) {
        (
            self.session_id.clone(),
            self.deadline,
            // A child: dropping the call must not cancel the caller.
            self.cancelled.as_ref().map_or_else(
                Default::default,
                tokio_util::sync::CancellationToken::child_token,
            ),
        )
    }

    pub(crate) fn snapshot(&self) -> OperationSnapshot {
        OperationSnapshot {
            frontend: self.frontend,
            session_id: self.session_id.as_deref().map(str::to_owned),
            workspace_id: self.workspace_id.to_string(),
            operation_id: self.operation_id.to_string(),
            deadline_remaining_ms: self.deadline.map(|deadline| {
                u64::try_from(
                    deadline
                        .saturating_duration_since(tokio::time::Instant::now())
                        .as_millis(),
                )
                .unwrap_or(u64::MAX)
            }),
            cancelled: self.is_cancelled(),
        }
    }

    pub(crate) fn deadline_reached(&self) -> bool {
        self.deadline
            .is_some_and(|deadline| tokio::time::Instant::now() >= deadline)
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        !self.gate.is_accepting()
            || self
                .cancelled
                .as_ref()
                .is_some_and(tokio_util::sync::CancellationToken::is_cancelled)
            || self.deadline_reached()
    }

    pub(crate) async fn cancelled(&self) {
        let cancelled = async {
            match &self.cancelled {
                Some(cancelled) => cancelled.cancelled().await,
                None => std::future::pending().await,
            }
        };
        let expired = async {
            match self.deadline {
                Some(deadline) => tokio::time::sleep_until(deadline).await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            () = self.gate.closed() => {},
            () = cancelled => {},
            () = expired => {},
        }
    }
}

fn opaque_id(kind: &str, source: &[u8]) -> String {
    let digest = Sha256::digest(source);
    let mut value = String::with_capacity(kind.len() + 1 + 32);
    value.push_str(kind);
    value.push('-');
    for byte in &digest[..16] {
        use std::fmt::Write as _;
        let _ = write!(value, "{byte:02x}");
    }
    value
}

pub(crate) fn opaque_path_id(kind: &str, source: &Path) -> String {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt as _;
        opaque_id(kind, source.as_os_str().as_bytes())
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt as _;
        let source = source
            .as_os_str()
            .encode_wide()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        opaque_id(kind, &source)
    }
    #[cfg(not(any(unix, windows)))]
    {
        opaque_id(kind, source.as_os_str().as_encoded_bytes())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiagnosticSeverity {
    Info,
    Warning,
    Error,
}

impl DiagnosticSeverity {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Info => "info",
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FoundationDiagnostic {
    pub plugin_id: String,
    pub owner: MountId,
    pub generation: u64,
    pub operation_id: String,
    pub severity: DiagnosticSeverity,
    pub code: String,
    pub message: String,
}

impl FoundationDiagnostic {
    #[must_use]
    pub fn attributed(&self, frontend: Frontend) -> String {
        format!(
            "plugin={} frontend={} stage=diagnostic owner={} generation={} operation={} severity={} code={}: {}",
            self.plugin_id,
            frontend.as_str(),
            self.owner,
            self.generation,
            self.operation_id,
            self.severity.as_str(),
            self.code,
            self.message,
        )
    }
}

/// The oldest in-memory diagnostics are dropped first; the plugin's log file has complete messages.
const MAX_DIAGNOSTIC_ENTRIES: usize = 1024;
const MAX_DIAGNOSTIC_MESSAGE_BYTES: usize = 4 * 1024;

fn bounded_utf8(mut value: String, max_bytes: usize) -> String {
    if value.len() > max_bytes {
        let mut end = max_bytes;
        while !value.is_char_boundary(end) {
            end -= 1;
        }
        value.truncate(end);
        value.shrink_to_fit();
    }
    value
}

#[derive(Clone, Default)]
pub struct DiagnosticsService {
    entries: Arc<Mutex<std::collections::VecDeque<FoundationDiagnostic>>>,
    logs: Arc<std::sync::OnceLock<crate::log::PluginLogs>>,
}

impl std::fmt::Debug for DiagnosticsService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DiagnosticsService")
            .finish_non_exhaustive()
    }
}

impl DiagnosticsService {
    pub(crate) fn emit(
        &self,
        context: &OperationContext,
        severity: DiagnosticSeverity,
        code: String,
        message: String,
    ) {
        self.record(FoundationDiagnostic {
            plugin_id: context.plugin_id.to_string(),
            owner: context.owner,
            generation: context.generation,
            operation_id: context.operation_id.to_string(),
            severity,
            code,
            message,
        });
    }

    fn record(&self, mut diagnostic: FoundationDiagnostic) {
        if let Some(logs) = self.logs.get() {
            logs.append(&diagnostic);
        }
        diagnostic.message = bounded_utf8(diagnostic.message, MAX_DIAGNOSTIC_MESSAGE_BYTES);
        let mut entries = self.entries.lock().expect("foundation diagnostics lock");
        if entries.len() >= MAX_DIAGNOSTIC_ENTRIES {
            entries.pop_front();
        }
        entries.push_back(diagnostic);
    }

    fn take_for(&self, plugin_id: &str) -> Vec<FoundationDiagnostic> {
        let mut entries = self.entries.lock().expect("foundation diagnostics lock");
        let (selected, retained) = entries
            .drain(..)
            .partition(|diagnostic| diagnostic.plugin_id == plugin_id);
        *entries = retained;
        selected.into()
    }
}

#[derive(Clone, Debug)]
pub(crate) struct PluginRuntimeService {
    operation_context: OperationContextService,
    diagnostics: DiagnosticsService,
}

impl PluginRuntimeService {
    pub(crate) fn activation(
        &self,
        plugin_id: &str,
        owner: MountId,
        generation: u64,
        gate: UseGate,
        deadline: Option<tokio::time::Instant>,
    ) -> OperationContext {
        self.operation_context
            .activation(plugin_id, owner, generation, gate, deadline)
    }

    pub(crate) fn diagnostics(&self) -> DiagnosticsService {
        self.diagnostics.clone()
    }
}

#[derive(Clone, Debug)]
pub struct FoundationHost {
    host_system: HostSystemService,
    plugin_runtime: PluginRuntimeService,
    plugin_state: crate::PluginStateService,
    prompt_context: Option<mimir_tools::prompt_context::PromptContextRegistry>,
}

impl FoundationHost {
    pub fn new(
        state_root: PathBuf,
        frontend: Frontend,
        session_identity: &str,
        workspace_identity: impl AsRef<Path>,

        prompt_context: mimir_tools::prompt_context::PromptContextRegistry,
    ) -> Self {
        let mut host = Self::for_runtime(state_root, frontend, workspace_identity);
        host.plugin_runtime.operation_context.session_id = Some(session_identity.into());
        host.prompt_context = Some(prompt_context);
        host
    }

    /// Process services have no implicit session or Prompt Context registry.
    pub fn for_runtime(
        state_root: PathBuf,
        frontend: Frontend,
        workspace_identity: impl AsRef<Path>,
    ) -> Self {
        let workspace_identity = workspace_identity.as_ref();
        let operation_context = OperationContextService::new(frontend, None, workspace_identity);
        let diagnostics = DiagnosticsService::default();
        Self {
            host_system: HostSystemService::new(frontend, workspace_identity, diagnostics.clone()),
            plugin_runtime: PluginRuntimeService {
                operation_context,
                diagnostics,
            },
            plugin_state: crate::PluginStateService::new(state_root, workspace_identity),
            prompt_context: None,
        }
    }

    /// Also append every plugin diagnostic to `<directory>/<plugin-id>.log`.
    #[must_use]
    pub fn with_log_directory(self, directory: PathBuf) -> Self {
        let _ = self
            .plugin_runtime
            .diagnostics
            .logs
            .set(crate::log::PluginLogs::new(directory));
        self
    }

    #[must_use]
    pub fn take_diagnostics(&self, plugin_id: &str) -> Vec<FoundationDiagnostic> {
        self.plugin_runtime.diagnostics.take_for(plugin_id)
    }
}

#[async_trait]
impl Component for FoundationHost {
    fn spec(&self) -> ComponentSpec {
        let spec = ComponentSpec::new()
            .provide(HOST_SYSTEM_SERVICE)
            .provide(PLUGIN_RUNTIME_SERVICE)
            .provide(PLUGIN_STATE_SERVICE);
        if self.prompt_context.is_some() {
            spec.provide(PROMPT_CONTEXT_SERVICE)
        } else {
            spec
        }
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(HOST_SYSTEM_SERVICE, self.host_system.clone())
            .await?;
        scope
            .provide(PLUGIN_RUNTIME_SERVICE, self.plugin_runtime.clone())
            .await?;
        scope
            .provide(PLUGIN_STATE_SERVICE, self.plugin_state.clone())
            .await?;
        if let Some(prompt_context) = &self.prompt_context {
            scope
                .provide(PROMPT_CONTEXT_SERVICE, prompt_context.clone())
                .await?;
        }
        Ok(())
    }
}
