// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_plugin_sdk::raw::session_control::{McpRemote, McpServer, McpTransport};
use serde_json::json;

#[test]
fn session_mcp_declarations_have_the_generated_bridge_wire_shape() {
    let wire = json!({
        "name": "client_tools",
        "transport": {"http": {
            "url": "http://127.0.0.1:1234/mcp",
            "headers": [["Authorization", "Bearer transient"]]
        }}
    });
    let server = McpServer {
        name: "client_tools".into(),
        transport: McpTransport::Http(McpRemote {
            url: "http://127.0.0.1:1234/mcp".into(),
            headers: vec![("Authorization".into(), "Bearer transient".into())],
        }),
    };
    assert_eq!(serde_json::to_value(server).unwrap(), wire);
    let decoded: McpServer = serde_json::from_value(wire.clone()).unwrap();
    assert_eq!(serde_json::to_value(decoded).unwrap(), wire);
}
