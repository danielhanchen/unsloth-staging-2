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
            include mimir:plugin/component@6.0.0;
            export mimir:agent/turn-input-handler@8.0.0;
            export mimir:agent/tool-execution-handler@8.0.0;
        }
    "#,
    world: "fixture",
    generate_all,
});

use mimir::tools::tool_invocation;
use std::cell::RefCell;

use mimir::agent::agent_types as ai;
use mimir::json::types::{JsonField, JsonNode};
use mimir::{
    agent::{agent_handlers, agent_interception, agent_types},
    plugin_core::plugin_runtime as runtime,
    tool_catalog::tool_catalog,
};

struct ToolCatalogGuest;

thread_local! {
    static ESCAPED_SNAPSHOT: RefCell<Option<tool_invocation::Snapshot>> = const { RefCell::new(None) };
    static REGISTRATIONS: RefCell<Vec<tool_catalog::Registration>> = const { RefCell::new(Vec::new()) };

    static LIVE_REGISTRATION: RefCell<Option<tool_catalog::Registration>> = const { RefCell::new(None) };
}

fn exported_generic_profile() -> ai::JsonValue {
    ai::JsonValue {
        root: 0,
        nodes: vec![
            JsonNode::Object(vec![JsonField {
                key: "profile".into(),
                value: 1,
            }]),
            JsonNode::StringValue("generic".into()),
        ],
    }
}

fn tool_result(content: impl Into<String>, is_error: bool) -> ai::ToolResult {
    ai::ToolResult {
        content: content.into(),
        model_content: None,
        is_error,
        metadata: None,
        output_profile: exported_generic_profile(),
        presentation: None,
        display_content: vec![],
        retry_policy: ai::ToolRetryPolicy::Retryable,
        model_guidance: None,
    }
}

fn object(fields: Vec<(&str, u32)>, mut nodes: Vec<JsonNode>) -> agent_types::JsonValue {
    nodes.insert(
        0,
        JsonNode::Object(
            fields
                .into_iter()
                .map(|(key, value)| JsonField {
                    key: key.into(),
                    value,
                })
                .collect(),
        ),
    );
    agent_types::JsonValue { root: 0, nodes }
}

fn descriptor(name: &str) -> tool_catalog::Descriptor {
    let schema = object(
        vec![("type", 1), ("properties", 2), ("additionalProperties", 5)],
        vec![
            JsonNode::StringValue("object".into()),
            JsonNode::Object(vec![JsonField {
                key: "value".into(),
                value: 3,
            }]),
            JsonNode::Object(vec![JsonField {
                key: "type".into(),
                value: 4,
            }]),
            JsonNode::StringValue("string".into()),
            JsonNode::Boolean(false),
        ],
    );
    let presentation = agent_types::ToolPresentation {
        title: format!("Guest {name}"),
        running_title: None,
        display_kind: mimir::presentation::types::ToolDisplayKind::Generic,
        summary: None,
        locations: vec![],
        result_state: mimir::presentation::types::ToolResultState::Normal,
        preview: mimir::presentation::types::ToolPreviewPolicy::Full,
        subagent: None,
        semantic_content: None,
        quiet: false,
        group: None,
    };
    tool_catalog::Descriptor {
        name: name.into(),
        summary: format!("{name} summary"),
        usage: format!("Use {name}."),
        input_schema: schema,
        examples: vec![r#"{"value":"example"}"#.into()],
        recovery: "Retry with a string value.".into(),
        permission_level: tool_catalog::PermissionLevel::ReadOnly,
        presentation,
    }
}

fn contribution(
    handler: &str,
    name: &str,
    expected_generation: Option<u64>,
    pin_predecessor: bool,
) -> tool_catalog::Contribution {
    tool_catalog::Contribution {
        callback: agent_handlers::AgentInterceptor::new(handler),
        descriptor: descriptor(name),
        expected_generation,
        pin_predecessor,
    }
}

fn retain(registration: tool_catalog::Registration) {
    REGISTRATIONS.with(|registrations| registrations.borrow_mut().push(registration));
}

impl exports::mimir::plugin_core::lifecycle::Guest for ToolCatalogGuest {
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT guest ABI fixes this callback as async while the fixture completes synchronously"
    )]
    async fn activate(_context: &runtime::CallContext) {
        let configuration = runtime::configuration();
        if configuration == "partial-batch" {
            retain(
                tool_catalog::publish(vec![contribution("keep", "StagedKeep", None, false)])
                    .unwrap(),
            );
            assert!(
                tool_catalog::publish(vec![
                    contribution("new", "StagedNew", None, false),
                    contribution("duplicate", "StagedKeep", None, false),
                ])
                .is_err()
            );
            return;
        }
        for (role, name) in [("sender", "WebSaveSource"), ("receiver", "SourceSave")] {
            if configuration == format!(r#"{{"role":"{role}"}}"#) {
                retain(tool_catalog::publish(vec![contribution(role, name, None, false)]).unwrap());
                return;
            }
        }
        let echo = tool_catalog::inspect("GuestEcho");
        let mut contributions = vec![contribution(
            "echo",
            "GuestEcho",
            echo.as_ref().map(|inspection| inspection.generation),
            echo.is_some(),
        )];
        retain(tool_catalog::publish(contributions).unwrap());
        assert!(
            configuration != "trap-after-register",
            "requested activation trap"
        );
        contributions = [
            ("temporary", "GuestTemporary"),
            ("nested", "GuestNested"),
            ("blocking", "GuestBlocking"),
            ("self-withdraw", "GuestSelfWithdraw"),
            ("retain-snapshot", "GuestRetainSnapshot"),
            ("use-retained-snapshot", "GuestUseRetainedSnapshot"),
        ]
        .into_iter()
        .map(|(handler, name)| contribution(handler, name, None, false))
        .collect();
        retain(tool_catalog::publish(contributions).unwrap());
        if configuration == "late-interceptor" {
            agent_interception::register(
                agent_handlers::AgentInterceptor::new("late-register"),
                agent_interception::Point::TurnInput,
                agent_interception::Placement::Normal,
            )
            .unwrap();
        }
        if configuration == "trap-after-all-register" {
            agent_interception::register(
                agent_handlers::AgentInterceptor::new("recovery-probe"),
                agent_interception::Point::TurnInput,
                agent_interception::Placement::Normal,
            )
            .unwrap();
            panic!("requested activation trap after all registrations");
        }
    }
}

impl exports::mimir::agent::turn_input_handler::Guest for ToolCatalogGuest {
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT guest ABI fixes this callback as async while the fixture completes synchronously"
    )]
    async fn intercept_turn_input(
        handler: &agent_handlers::AgentInterceptor,
        _context: &runtime::CallContext,
        input: ai::TurnInput,
    ) -> Result<ai::TurnInputOutcome, String> {
        let handler_id = handler.id();
        if handler_id == "late-register" {
            match input.visible_text.as_str() {
                "late" => {
                    let registration = tool_catalog::publish(vec![contribution(
                        "late",
                        "GuestLate",
                        None,
                        false,
                    )])?;
                    LIVE_REGISTRATION.with(|live| *live.borrow_mut() = Some(registration));
                }
                "bad-replace" => {
                    LIVE_REGISTRATION.with(|live| {
                        let live = live.borrow();
                        let registration = live.as_ref().ok_or("no live registration")?;
                        if registration
                            .replace(vec![contribution("bad", "WrongName", None, false)])
                            .is_ok()
                        {
                            Err("invalid replacement unexpectedly succeeded".to_string())
                        } else {
                            Ok(())
                        }
                    })?;
                }
                "replace" => {
                    let replacement = LIVE_REGISTRATION.with(|live| {
                        live.borrow()
                            .as_ref()
                            .ok_or("no live registration")?
                            .replace(vec![contribution("late-v2", "GuestLate", None, false)])
                    })?;
                    LIVE_REGISTRATION.with(|live| *live.borrow_mut() = Some(replacement));
                }
                "remove" => {
                    LIVE_REGISTRATION.with(|live| drop(live.borrow_mut().take()));
                }
                _ => {}
            }
        }
        Ok(ai::TurnInputOutcome::Continue(input))
    }
}

impl exports::mimir::agent::tool_execution_handler::Guest for ToolCatalogGuest {
    async fn intercept_tool_execution(
        handler: &agent_handlers::AgentInterceptor,
        context: &runtime::CallContext,
        input: ai::ToolExecution,
    ) -> Result<ai::ToolResult, String> {
        let handler_id = handler.id();
        let has_value = |expected: &str| {
            input
                .input
                .nodes
                .iter()
                .any(|node| matches!(node, JsonNode::StringValue(value) if value == expected))
        };
        if handler_id == "sender" {
            let snapshot = tool_invocation::acquire(context, None).await?;
            if has_value("pause") {
                snapshot
                    .invoke("HostPause".into(), object(vec![], vec![]))
                    .await?;
            }
            // Optional membership is an ordinary tool failure.
            return Ok(snapshot
                .invoke("SourceSave".into(), input.input)
                .await
                .unwrap_or_else(|error| tool_result(error, true)));
        }
        if handler_id == "receiver" && has_value("block") {
            return tool_invocation::acquire(context, None)
                .await?
                .invoke("HostBlock".into(), object(vec![], vec![]))
                .await;
        }

        if handler_id == "echo"
            && let Some(predecessor) = tool_invocation::pinned_predecessor(context)?
        {
            return predecessor.invoke(object(vec![], vec![])).await;
        }
        if handler_id == "retain-snapshot" {
            let snapshot = tool_invocation::acquire(context, None).await?;
            ESCAPED_SNAPSHOT.with(|escaped| *escaped.borrow_mut() = Some(snapshot));
        }
        if handler_id == "use-retained-snapshot" {
            let snapshot = ESCAPED_SNAPSHOT
                .with(|escaped| escaped.borrow_mut().take())
                .ok_or("no retained snapshot")?;
            return snapshot
                .invoke("HostTarget".into(), object(vec![], vec![]))
                .await;
        }
        if handler_id == "self-withdraw" {
            let snapshot = tool_invocation::acquire(context, None).await?;
            snapshot
                .invoke("HostBlock".into(), object(vec![], vec![]))
                .await?;
        }
        if handler_id == "blocking" {
            let snapshot = tool_invocation::acquire(context, None).await?;
            let result = snapshot
                .invoke("HostBlock".into(), object(vec![], vec![]))
                .await?;
            return Ok(result);
        }
        if handler_id == "nested" {
            let snapshot = tool_invocation::acquire(context, None).await?;
            let result = snapshot
                .invoke("HostTarget".into(), object(vec![], vec![]))
                .await?;
            return Ok(result);
        }
        Ok(tool_result(
            if handler_id == "receiver" {
                "guest-source-saved"
            } else {
                "guest-echo"
            },
            false,
        ))
    }
}

export!(ToolCatalogGuest);
