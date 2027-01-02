// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::{BTreeMap, HashSet},
    path::PathBuf,
    time::Duration,
};

use super::{ServerConfig, TransportConfig};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SessionMcpTransport {
    Stdio {
        command: PathBuf,
        args: Vec<String>,
        env: Vec<(String, String)>,
    },
    Http {
        url: String,
        headers: Vec<(String, String)>,
    },
    Sse {
        url: String,
        headers: Vec<(String, String)>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SessionMcpServer {
    name: String,
    transport: TransportConfig,
}

impl SessionMcpServer {
    pub(crate) fn validate(
        servers: impl IntoIterator<Item = (String, SessionMcpTransport)>,
    ) -> Result<Vec<Self>, String> {
        let mut names = HashSet::new();
        let mut validated = Vec::new();
        for (name, transport) in servers {
            super::parse::validate_server_name(&name)?;
            if !names.insert(name.clone()) {
                return Err(format!("session MCP server name `{name}` is repeated"));
            }
            let transport = match transport {
                SessionMcpTransport::Stdio { command, args, env } => {
                    if command.as_os_str().is_empty() || args.iter().any(|arg| arg.contains('\0')) {
                        return Err(format!("MCP server `{name}` has an invalid command"));
                    }
                    TransportConfig::Stdio {
                        command: command.to_string_lossy().into_owned(),
                        args,
                        env: unique_map(&name, "environment", env)?,
                        cwd: None,
                    }
                }
                SessionMcpTransport::Http { url, headers } => TransportConfig::Http {
                    url: validated_url(&name, &url)?,
                    headers: unique_map(&name, "headers", headers)?,
                },
                SessionMcpTransport::Sse { url, headers } => TransportConfig::Sse {
                    url: validated_url(&name, &url)?,
                    headers: unique_map(&name, "headers", headers)?,
                },
            };
            validated.push(Self { name, transport });
        }
        Ok(validated)
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(in crate::mcp) fn into_config(self) -> (String, ServerConfig) {
        (
            self.name,
            ServerConfig {
                transport: self.transport,
                connect_timeout: Duration::from_secs(30),
                request_timeout: Duration::from_mins(5),
                serialize_requests: false,
            },
        )
    }
}

fn validated_url(name: &str, value: &str) -> Result<String, String> {
    let url =
        url::Url::parse(value).map_err(|_| format!("MCP server `{name}` has an invalid URL"))?;
    if !matches!(url.scheme(), "http" | "https") || !url.has_host() {
        return Err(format!("MCP server `{name}` URL must be HTTP(S)"));
    }
    Ok(url.into())
}

fn unique_map(
    name: &str,
    field: &str,
    values: Vec<(String, String)>,
) -> Result<BTreeMap<String, String>, String> {
    let mut map = BTreeMap::new();
    for (key, value) in values {
        if key.is_empty() || key.contains(['=', '\0']) || value.contains('\0') {
            return Err(format!("MCP server `{name}` has an invalid {field} entry"));
        }
        if map.insert(key.clone(), value).is_some() {
            return Err(format!("MCP server `{name}` repeats {field} key `{key}`"));
        }
    }
    Ok(map)
}
