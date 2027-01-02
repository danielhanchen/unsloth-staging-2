// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{collections::BTreeMap, path::PathBuf, time::Duration};

pub(crate) mod inventory;

mod edit;
mod redaction;
pub(crate) use edit::McpEdit;

mod parse;
mod session;

pub(crate) use session::{SessionMcpServer, SessionMcpTransport};

const MAX_SERVERS: usize = 100;

#[derive(Clone, PartialEq, Eq)]
pub(super) struct ServerConfig {
    pub(super) transport: TransportConfig,
    pub(super) connect_timeout: Duration,
    pub(super) request_timeout: Duration,
    pub(super) serialize_requests: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum TransportConfig {
    Stdio {
        command: String,
        args: Vec<String>,
        env: BTreeMap<String, String>,
        cwd: Option<PathBuf>,
    },
    Http {
        url: String,
        headers: BTreeMap<String, String>,
    },
    Sse {
        url: String,
        headers: BTreeMap<String, String>,
    },
}

impl TransportConfig {
    pub(super) const fn label(&self) -> &'static str {
        match self {
            Self::Stdio { .. } => "stdio",
            Self::Http { .. } => "http",
            Self::Sse { .. } => "sse",
        }
    }

    pub(super) fn redact_error(&self, error: impl std::fmt::Display) -> String {
        match self {
            Self::Http { .. } | Self::Sse { .. } => {
                "HTTP transport error (endpoint and headers redacted)".to_string()
            }
            Self::Stdio { env, .. } => {
                let mut error = error.to_string();
                let mut values = env
                    .values()
                    .filter(|value| !value.is_empty())
                    .collect::<Vec<_>>();
                values.sort_unstable_by_key(|value| std::cmp::Reverse(value.len()));
                for value in values {
                    error = error.replace(value, "[REDACTED]");
                }
                error
            }
        }
    }

    pub(super) const fn is_http(&self) -> bool {
        matches!(self, Self::Http { .. } | Self::Sse { .. })
    }
}

#[derive(Clone)]
pub(super) struct ConfigSource {
    pub(super) agent_dir: PathBuf,
    pub(super) cwd: PathBuf,
    pub(super) project_trusted: bool,
    pub(super) project_trust_fallback: Option<bool>,
}

impl ConfigSource {
    pub(super) fn project_trusted_now(&self) -> bool {
        crate::trust::trusted_now(&self.cwd, self.project_trusted, self.project_trust_fallback)
    }
}

pub(super) struct LoadedConfig {
    pub(super) servers: BTreeMap<String, ServerConfig>,
    pub(super) warnings: Vec<String>,
}

pub(super) fn load(source: &ConfigSource) -> LoadedConfig {
    crate::mcp::inventory::load(&source.agent_dir, &source.cwd, source.project_trusted_now())
        .into_loaded()
}
