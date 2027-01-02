// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

wasmtime::component::bindgen!({
    path: "../mimir-plugin-sdk/wit",
    world: "component-full",
    imports: {
        "mimir:sessions/session-control.drain": store,
        "mimir:sessions/session-control.catalog": store,
        "mimir:sessions/session-control.list": store,
        "mimir:sessions/session-control.create": store,
        "mimir:sessions/session-control.open": store,
        "mimir:sessions/session-control.[method]session.open-view": store,
        "mimir:sessions/session-control.[method]session.state": store,
        "mimir:sessions/session-control.[method]session.read-entries": store,
        "mimir:sessions/session-control.[method]session.public-entry": store,
        "mimir:sessions/session-control.[method]session.children": store,
        "mimir:sessions/session-control.[method]session.close": store,
        "mimir:sessions/session-control.[method]session.prompt": store,
        "mimir:sessions/session-control.[method]session.command": store,
        "mimir:sessions/session-control.[method]session.configure": store,
        "mimir:sessions/session-control.[method]session.decide-plan": store,
        "mimir:sessions/session-control.[method]session.change-goal": store,
        "mimir:sessions/session-control.[method]session.attach-mcp": store,
        "mimir:sessions/session-control.[method]mcp-attachment.close": store,
        "mimir:commands/human-commands.[method]registration.close": store,
        "mimir:model-provider/provider-catalog.add": store,

        "mimir:model-provider/provider-catalog.add-native": store,
        "mimir:model-provider/provider-catalog.[method]registration.replace-models": store,

        "mimir:model-provider/provider-catalog.[method]registration.replace-native": store,
        "mimir:model-provider/provider-catalog.[method]registration.close": store,

        "mimir:tool-catalog/tool-catalog.[method]registration.close": store,
        "mimir:tool-catalog/tool-catalog.[method]suppression.close": store,
        "mimir:plugin-core/plugin-runtime.[method]call-context.cancelled": store,
        "mimir:services/plugin-services.[method]service.wait": store,
        "mimir:services/plugin-services.[method]service.stop": store,
        "mimir:agent/agent-interception.run-next-model-response-stream": store,
        "mimir:agents/agent-runtime.[method]run.wait": store,
        "mimir:tools/tool-invocation.acquire": store,
        "mimir:tools/tool-invocation.[method]snapshot.invoke": store,
        "mimir:tools/tool-invocation.[method]predecessor.invoke": store,
        "mimir:agent/agent-interception.run-next-tool-execution": store,
        "mimir:host/process.start": store,
        "mimir:host/process.[method]child.cancel": store,
        "mimir:tui/tui-broker.ask": store,
        // An unknown cursor handle is a host bug, not a guest-visible error.
        "mimir:state/plugin-state.[method]cursor.next": trappable,

        "mimir:usage/aggregate-usage.query": store,
        "mimir:bus/bus.call": store,
        "mimir:model/model-runtime.infer": store,
        "mimir:model-configuration/model-configuration.save-native": store,
        "mimir:mcp/mcp-runtime.list-tools": store,
        "mimir:mcp/mcp-runtime.call-tool": store,
        "mimir:mcp/mcp-runtime.list-resources": store,
        "mimir:mcp/mcp-runtime.list-resource-templates": store,
        "mimir:mcp/mcp-runtime.read-resource": store,
        "mimir:mcp/mcp-runtime.subscribe-resource": store,
        "mimir:mcp/mcp-runtime.unsubscribe-resource": store,
        "mimir:mcp/mcp-runtime.list-prompts": store,
        "mimir:mcp/mcp-runtime.get-prompt": store,
        "mimir:mcp/mcp-runtime.direct-call": store,

    },
    exports: { default: async | store },
});

// Generated from the same WIT as the SDK, with its snake-case names.
include!(concat!(env!("OUT_DIR"), "/message-serde.rs"));
