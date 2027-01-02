// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{future::Future, pin::Pin, sync::Arc};

use mimir_runtime::{ServiceKey, UseGate};
use tokio::sync::{mpsc, watch};
use tokio_util::sync::CancellationToken;

use crate::operation_runtime::{self, Operation, OperationStop};

pub const MCP_RUNTIME_SERVICE: ServiceKey<McpRuntimeService> = ServiceKey::new("mimir.mcp-runtime");

pub const MCP_RUNTIME_STREAM_CAPACITY: usize = 256;

pub use crate::carrier::bindings::mimir::mcp::mcp_runtime::{
    Capabilities as McpCapabilities, Progress as McpProgress, Response as McpResponse,
    Server as McpServerDescriptor, Terminal as McpTerminal,
};

#[derive(Clone, Debug)]
pub enum McpRequest {
    ListTools {
        server: String,
        cursor: Option<String>,
    },
    CallTool {
        server: String,
        name: String,
        arguments: crate::agent_types::JsonValue,
    },
    ListResources {
        server: String,
        cursor: Option<String>,
    },
    ListResourceTemplates {
        server: String,
        cursor: Option<String>,
    },
    ReadResource {
        server: String,
        uri: String,
    },
    SubscribeResource {
        server: String,
        uri: String,
    },
    UnsubscribeResource {
        server: String,
        uri: String,
    },
    ListPrompts {
        server: String,
        cursor: Option<String>,
    },
    GetPrompt {
        server: String,
        name: String,
        arguments: crate::agent_types::JsonValue,
    },
    Direct {
        server: String,
        method: String,
        parameters: crate::agent_types::JsonValue,
    },
}

impl McpRequest {
    #[must_use]
    pub fn server(&self) -> &str {
        match self {
            Self::ListTools { server, .. }
            | Self::CallTool { server, .. }
            | Self::ListResources { server, .. }
            | Self::ListResourceTemplates { server, .. }
            | Self::ReadResource { server, .. }
            | Self::SubscribeResource { server, .. }
            | Self::UnsubscribeResource { server, .. }
            | Self::ListPrompts { server, .. }
            | Self::GetPrompt { server, .. }
            | Self::Direct { server, .. } => server,
        }
    }
}

#[derive(Clone)]
pub struct McpCallContext {
    pub plugin_id: String,
    pub activation_id: String,
    pub operation_id: String,
    pub deadline: Option<tokio::time::Instant>,
    pub cancellation: CancellationToken,
    pub(crate) parent_cancelled: Option<tokio_util::sync::CancellationToken>,
    pub(crate) gate: Option<UseGate>,
    pub(crate) events: Option<mpsc::Sender<McpProgress>>,
}

impl McpCallContext {
    /// A caller may discard progress and still await the terminal result.
    pub async fn emit_progress(&self, progress: McpProgress) -> Result<(), String> {
        let events = self
            .events
            .as_ref()
            .ok_or_else(|| "MCP operation stream is not active".to_string())?;
        tokio::select! {
            biased;
            () = self.cancelled() => Err("MCP operation cancelled".into()),
            _ = events.send(progress) => Ok(()),
        }
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        operation_runtime::is_cancelled(
            &self.cancellation,
            self.parent_cancelled.as_ref(),
            self.gate.as_ref(),
        )
    }

    pub async fn cancelled(&self) {
        operation_runtime::cancelled(
            &self.cancellation,
            self.parent_cancelled.as_ref(),
            self.gate.as_ref(),
        )
        .await;
    }
}

type StartFuture = Pin<Box<dyn Future<Output = Result<McpResponse, String>> + Send>>;
type StartOperation = dyn Fn(McpRequest, McpCallContext) -> StartFuture + Send + Sync + 'static;

#[derive(Clone)]
pub struct McpRuntimeService {
    catalog: Arc<dyn Fn() -> Vec<McpServerDescriptor> + Send + Sync>,
    start: Arc<StartOperation>,
}

impl std::fmt::Debug for McpRuntimeService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("McpRuntimeService")
            .field("servers", &self.catalog().len())
            .finish_non_exhaustive()
    }
}

impl McpRuntimeService {
    #[must_use]
    pub fn new<C, F, Fut>(catalog: C, start: F) -> Self
    where
        C: Fn() -> Vec<McpServerDescriptor> + Send + Sync + 'static,
        F: Fn(McpRequest, McpCallContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<McpResponse, String>> + Send + 'static,
    {
        Self {
            catalog: Arc::new(catalog),
            start: Arc::new(move |request, context| Box::pin(start(request, context))),
        }
    }

    #[must_use]
    pub fn catalog(&self) -> Vec<McpServerDescriptor> {
        (self.catalog)()
    }

    pub(crate) fn start(
        &self,
        request: McpRequest,
        mut context: McpCallContext,
        runtime: &tokio::runtime::Handle,
    ) -> Result<McpOperation, String> {
        if !self
            .catalog()
            .iter()
            .any(|server| server.name == request.server())
        {
            return Err(format!(
                "MCP server `{}` is not in the sanitized catalog",
                request.server()
            ));
        }
        if context.is_cancelled() {
            return Err("MCP operation is already cancelled".to_string());
        }
        if context
            .deadline
            .is_some_and(|deadline| tokio::time::Instant::now() >= deadline)
        {
            return Err("MCP operation deadline has expired".to_string());
        }
        let (events, receiver) = mpsc::channel(MCP_RUNTIME_STREAM_CAPACITY);
        context.events = Some(events);
        let (finished, completion) = watch::channel(None);
        let operation = McpOperation {
            events: Some(receiver),
            transferred: "MCP progress transferred exactly once",
            cancellation: context.cancellation.clone(),
            completion,
            closed: McpTerminal::Cancelled,
        };
        runtime.spawn(run_operation(
            request,
            context,
            Arc::clone(&self.start),
            finished,
        ));
        Ok(operation)
    }
}

pub(crate) type McpOperation = Operation<McpProgress, McpTerminal>;

async fn run_operation(
    request: McpRequest,
    context: McpCallContext,
    start: Arc<StartOperation>,
    finished: watch::Sender<Option<McpTerminal>>,
) {
    let operation = start(request, context.clone());
    let terminal =
        match operation_runtime::select(context.deadline, context.cancelled(), operation).await {
            Err(OperationStop::Deadline) => McpTerminal::Deadline,
            Err(OperationStop::Cancelled) => McpTerminal::Cancelled,
            Ok(result) => result.map_or_else(McpTerminal::Failed, McpTerminal::Complete),
        };
    finished.send_replace(Some(terminal));
}
