// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod config;
mod runtime;
mod sse;
mod tool;

pub(crate) use config::{McpEdit, SessionMcpServer, SessionMcpTransport, inventory};
pub(crate) use runtime::{McpManagementSnapshot, McpManagementSource, McpRuntime, McpServerStatus};
pub(crate) use tool::{McpTool, McpToolAccess};

pub(crate) const TOOL_NAME: &str = "mcp";
