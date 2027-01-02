// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::BTreeMap,
    env,
    path::{Path, PathBuf},
};

use mimir_runtime::ServiceKey;
use wasmtime::component::ResourceTable;
use wasmtime_wasi::{WasiCtx, WasiCtxBuilder, WasiCtxView, WasiView};
use wasmtime_wasi_http::{WasiHttpCtx, WasiHttpCtxView, WasiHttpHooks, WasiHttpView};

use crate::{
    Frontend,
    foundation::{DiagnosticSeverity, DiagnosticsService, OperationContext},
};

mod paths;
mod stdio;
pub use stdio::FrontendStdio;

pub const HOST_SYSTEM_SERVICE: ServiceKey<HostSystemService> = ServiceKey::new("mimir.host-system");

/// Effects already observed outside Wasm cannot be rolled back during recovery.
pub const HOST_SYSTEM_RECOVERY_LIMITATIONS: &str =
    "file mutations, process output, packets, requests, accepted traffic are not rolled back";
#[derive(Clone)]
pub struct HostSystemService {
    frontend: Frontend,
    workspace: PathBuf,
    environment: Vec<(String, String)>,
    diagnostics: DiagnosticsService,
}

impl std::fmt::Debug for HostSystemService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("HostSystemService")
            .field("frontend", &self.frontend)
            .field("workspace", &self.workspace)
            .field("environment_entries", &self.environment.len())
            .finish_non_exhaustive()
    }
}

impl HostSystemService {
    pub(crate) fn new(
        frontend: Frontend,
        workspace: impl AsRef<Path>,
        diagnostics: DiagnosticsService,
    ) -> Self {
        Self {
            frontend,
            workspace: workspace.as_ref().to_path_buf(),
            // Never include environment values in diagnostics.
            environment: environment_snapshot(env::vars_os().filter_map(|(name, value)| {
                Some((name.into_string().ok()?, value.into_string().ok()?))
            })),
            diagnostics,
        }
    }

    pub(crate) fn emit_recovery_boundary(&self, context: &OperationContext) {
        self.diagnostics.emit(
            context,
            DiagnosticSeverity::Info,
            "host-system.recovery-boundary".to_string(),
            HOST_SYSTEM_RECOVERY_LIMITATIONS.to_string(),
        );
    }

    pub(crate) fn store_state(
        &self,
        context: &OperationContext,
        stdio: Option<FrontendStdio>,
    ) -> Result<HostSystemState, String> {
        let mut builder = WasiCtxBuilder::new();
        let workspace = std::path::absolute(&self.workspace)
            .map_err(|error| format!("cannot resolve workspace: {error}"))?;
        let paths = paths::Paths::preopen(&mut builder, &workspace)?;
        builder
            .stdout(DiagnosticOutput::new(
                &self.diagnostics,
                context,
                "guest.stdout",
            ))
            .stderr(DiagnosticOutput::new(
                &self.diagnostics,
                context,
                "guest.stderr",
            ))
            .envs(&self.environment)
            .initial_cwd(paths.to_guest(&workspace)?)
            .inherit_network()
            .allow_ip_name_lookup(true)
            .allow_tcp(true)
            .allow_udp(true);

        #[cfg(windows)]
        let mut frontend_workers = None;
        if let Some(stdio) = stdio {
            builder.stdin(stdio.input).stdout(stdio.output);
            #[cfg(windows)]
            {
                frontend_workers = Some(stdio.workers);
            }
        }

        Ok(HostSystemState {
            workspace,
            paths,
            wasi: builder.build(),
            table: resource_table(),
            http: WasiHttpCtx::new(),
            http_hooks: [],
            #[cfg(windows)]
            frontend_workers,
        })
    }
}

/// Guest writes may split a line across streams, so all streams share the partial line.
#[derive(Clone)]
struct DiagnosticOutput {
    line: std::sync::Arc<PendingLine>,
}

impl DiagnosticOutput {
    fn new(
        diagnostics: &DiagnosticsService,
        context: &OperationContext,
        code: &'static str,
    ) -> Self {
        Self {
            line: std::sync::Arc::new(PendingLine {
                diagnostics: diagnostics.clone(),
                context: context.clone(),
                code,
                bytes: std::sync::Mutex::default(),
            }),
        }
    }
}

struct PendingLine {
    diagnostics: DiagnosticsService,
    context: OperationContext,
    code: &'static str,
    bytes: std::sync::Mutex<Vec<u8>>,
}

const MAX_PENDING_LINE: usize = 64 * 1024;

impl PendingLine {
    fn emit(&self, line: &[u8]) {
        self.diagnostics.emit(
            &self.context,
            DiagnosticSeverity::Info,
            self.code.into(),
            String::from_utf8_lossy(line).into_owned(),
        );
    }

    fn write(&self, bytes: &[u8]) {
        let mut pending = self
            .bytes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pending.extend_from_slice(bytes);
        while let Some(end) = pending.iter().position(|byte| *byte == b'\n') {
            let line = pending.drain(..=end).collect::<Vec<_>>();
            self.emit(&line[..end]);
        }
        if pending.len() >= MAX_PENDING_LINE {
            let line = std::mem::take(&mut *pending);
            self.emit(&line);
        }
    }
}

impl Drop for PendingLine {
    fn drop(&mut self) {
        let pending = std::mem::take(
            self.bytes
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        if !pending.is_empty() {
            self.emit(&pending);
        }
    }
}

impl wasmtime_wasi::cli::IsTerminal for DiagnosticOutput {
    fn is_terminal(&self) -> bool {
        false
    }
}

impl wasmtime_wasi::cli::StdoutStream for DiagnosticOutput {
    fn async_stream(&self) -> Box<dyn tokio::io::AsyncWrite + Send + Sync> {
        Box::new(self.clone())
    }
}

impl tokio::io::AsyncWrite for DiagnosticOutput {
    fn poll_write(
        self: std::pin::Pin<&mut Self>,
        _: &mut std::task::Context<'_>,
        bytes: &[u8],
    ) -> std::task::Poll<std::io::Result<usize>> {
        self.line.write(bytes);
        std::task::Poll::Ready(Ok(bytes.len()))
    }
    fn poll_flush(
        self: std::pin::Pin<&mut Self>,
        _: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        std::task::Poll::Ready(Ok(()))
    }
    fn poll_shutdown(
        self: std::pin::Pin<&mut Self>,
        _: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        std::task::Poll::Ready(Ok(()))
    }
}

fn environment_snapshot(
    environment: impl IntoIterator<Item = (String, String)>,
) -> Vec<(String, String)> {
    environment
        .into_iter()
        .filter(|(name, _)| !mimir_types::is_host_private_environment_key(name))
        .collect::<BTreeMap<_, _>>()
        .into_iter()
        .collect()
}

// Bounds leaked WASI handles per activation.
const MAX_HOST_RESOURCES_PER_ACTIVATION: usize = 65_536;

fn resource_table() -> ResourceTable {
    let mut table = ResourceTable::new();
    table.set_max_capacity(MAX_HOST_RESOURCES_PER_ACTIVATION);
    table
}

pub(crate) struct HostSystemState {
    paths: paths::Paths,
    workspace: PathBuf,
    wasi: WasiCtx,
    table: ResourceTable,
    http: WasiHttpCtx,
    http_hooks: [(); 0],
    #[cfg(windows)]
    frontend_workers: Option<stdio::Workers>,
}

impl HostSystemState {
    /// Take P2 workers before dropping the store so recovery can cancel and join them.
    pub(crate) fn take_io(
        &mut self,
    ) -> (
        Vec<wasmtime_wasi::p2::DynInputStream>,
        Vec<wasmtime_wasi::p2::DynOutputStream>,
    ) {
        use wasmtime_wasi::p2::{
            DynInputStream, DynOutputStream,
            pipe::{ClosedInputStream, ClosedOutputStream},
        };
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        for entry in self.table.iter_mut() {
            if let Some(input) = entry.downcast_mut::<DynInputStream>() {
                inputs.push(std::mem::replace(input, Box::new(ClosedInputStream)));
            } else if let Some(output) = entry.downcast_mut::<DynOutputStream>() {
                outputs.push(std::mem::replace(output, Box::new(ClosedOutputStream)));
            }
        }
        (inputs, outputs)
    }

    #[cfg(windows)]
    pub(crate) fn take_frontend_workers(&mut self) -> Option<stdio::Workers> {
        let workers = self.frontend_workers.take()?;
        workers.request_stop();
        Some(workers)
    }

    pub(crate) fn unavailable() -> Self {
        Self {
            paths: paths::Paths::default(),
            workspace: PathBuf::from("."),
            wasi: WasiCtxBuilder::new().build(),
            table: resource_table(),
            http: WasiHttpCtx::new(),
            http_hooks: [],
            #[cfg(windows)]
            frontend_workers: None,
        }
    }

    pub(crate) fn to_guest(&self, path: &str) -> Result<String, String> {
        self.paths.to_guest(Path::new(path))
    }

    pub(crate) fn to_host(&self, path: &str) -> Result<String, String> {
        self.paths
            .to_host(path)?
            .into_os_string()
            .into_string()
            .map_err(|_| "host path must be UTF-8".into())
    }

    pub(crate) fn workspace(&self) -> &Path {
        &self.workspace
    }
}

impl WasiView for HostSystemState {
    fn ctx(&mut self) -> WasiCtxView<'_> {
        WasiCtxView {
            ctx: &mut self.wasi,
            table: &mut self.table,
        }
    }
}

impl WasiHttpView for HostSystemState {
    fn http(&mut self) -> WasiHttpCtxView<'_> {
        WasiHttpCtxView {
            ctx: &mut self.http,
            table: &mut self.table,
            hooks: &mut self.http_hooks as &mut dyn WasiHttpHooks,
        }
    }
}
