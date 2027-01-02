// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#![allow(
    clippy::same_length_and_capacity,
    reason = "wit-bindgen canonical ABI marshalling intentionally reconstructs buffers with equal length and capacity; invocation attributes cannot scope this generated code"
)]
wit_bindgen::generate!({
    path: "../../../mimir-plugin-sdk/wit",
    inline: r#"package mimir:fixture;
        world fixture {
            import mimir:mcp/mcp-runtime@2.0.0;
            export run: interface {
                use mimir:plugin-core/plugin-runtime@3.0.0.{call-context};
                run: async func(context: borrow<call-context>) -> result<string, string>;
            }
        }"#,
    world: "fixture",
    generate_all,
});

use mimir::{json::types as json, mcp::mcp_runtime};

struct McpRuntimeGuest;

fn empty_object() -> json::JsonValue {
    json::JsonValue {
        root: 0,
        nodes: vec![json::JsonNode::Object(Vec::new())],
    }
}

async fn exercise(mut operation: mcp_runtime::PendingOperation) -> Result<(), String> {
    let progress = operation.progress.next().await.ok_or("missing progress")?;
    assert_eq!(progress.progress.to_bits(), 1.0_f64.to_bits());
    drop(operation.progress);
    assert!(matches!(
        operation.completion.await,
        mcp_runtime::Terminal::Complete(_)
    ));
    operation.operation.cancel();
    drop(operation.operation);
    Ok(())
}

impl exports::run::Guest for McpRuntimeGuest {
    async fn run(
        context: &mimir::plugin_core::plugin_runtime::CallContext,
    ) -> Result<String, String> {
        let server = mcp_runtime::servers()
            .into_iter()
            .next()
            .ok_or_else(|| "empty-catalog".to_string())?;
        let name = server.name;
        exercise(mcp_runtime::list_tools(context, &name, None)?).await?;
        exercise(mcp_runtime::call_tool(
            context,
            &name,
            "fixture-tool",
            &empty_object(),
        )?)
        .await?;
        exercise(mcp_runtime::list_resources(context, &name, None)?).await?;
        exercise(mcp_runtime::list_resource_templates(context, &name, None)?).await?;
        exercise(mcp_runtime::read_resource(
            context,
            &name,
            "fixture://resource",
        )?)
        .await?;
        exercise(mcp_runtime::subscribe_resource(
            context,
            &name,
            "fixture://resource",
        )?)
        .await?;
        exercise(mcp_runtime::unsubscribe_resource(
            context,
            &name,
            "fixture://resource",
        )?)
        .await?;
        exercise(mcp_runtime::list_prompts(context, &name, None)?).await?;
        exercise(mcp_runtime::get_prompt(
            context,
            &name,
            "fixture-prompt",
            &empty_object(),
        )?)
        .await?;
        exercise(mcp_runtime::direct_call(
            context,
            &name,
            "fixture/direct",
            &empty_object(),
        )?)
        .await?;
        Ok(format!(
            "mcp-runtime:{name}:{}",
            server.capabilities.is_some()
        ))
    }
}

export!(McpRuntimeGuest);
