// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{McpRuntime, SessionConfig, SessionMode};

pub(super) fn mcp_runtime_service(
    runtime: McpRuntime,
    session: &SessionConfig,
) -> mimir_plugin::McpRuntimeService {
    let catalog_runtime = runtime.clone();
    let cwd = session.cwd.clone();
    let session_id = session.id.clone();
    mimir_plugin::McpRuntimeService::new(
        move || {
            catalog_runtime
                .sanitized_servers()
                .into_iter()
                .map(|server| {
                    let capabilities =
                        server
                            .capabilities
                            .map(|capabilities| mimir_plugin::McpCapabilities {
                                tools: capabilities.tools.is_some(),
                                resources: capabilities.resources.is_some(),
                                resource_subscriptions: capabilities
                                    .resources
                                    .as_ref()
                                    .and_then(|resources| resources.subscribe)
                                    .unwrap_or(false),
                                prompts: capabilities.prompts.is_some(),
                                completion: capabilities.completions.is_some(),
                                logging: capabilities.logging.is_some(),
                            });
                    mimir_plugin::McpServerDescriptor {
                        name: server.name,
                        connected: server.connected,
                        capabilities,
                    }
                })
                .collect()
        },
        move |request, context| {
            let runtime = runtime.clone();
            let cwd = cwd.clone();
            let session_id = session_id.clone();
            async move {
                let operation_id = context.operation_id.clone();
                let deadline = context.deadline;

                let cancel = tokio_util::sync::CancellationToken::new();
                let cancellation = cancel.clone();
                let cancellation_context = context.clone();
                let watcher = tokio::spawn(async move {
                    cancellation_context.cancelled().await;
                    cancellation.cancel();
                });
                let tool_context = mimir_tools::ToolContext {
                    working_dir: cwd,
                    session_id,
                    cancel_token: cancel,
                    tool_call_id: Some(operation_id),
                    invocation_id: None,
                    invocation_deadline: deadline.map(mimir_tools::InvocationDeadline::new),
                    session_mode: SessionMode::Build,
                    tool_runtime: mimir_tools::ToolRuntimeState::default(),
                    extensions: mimir_tools::Extensions::default(),
                };
                let result = runtime.plugin_request(request, context, tool_context).await;
                watcher.abort();
                result
            }
        },
    )
}
