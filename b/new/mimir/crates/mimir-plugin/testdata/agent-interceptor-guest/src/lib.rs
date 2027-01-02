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
            export mimir:agent/model-request-handler@8.0.0;
            export mimir:agent/model-response-stream-handler@8.0.0;
            export mimir:agent/tool-pre-execution-handler@8.0.0;
            export mimir:agent/tool-execution-handler@8.0.0;
            export mimir:agent/tool-post-execution-handler@8.0.0;
            export mimir:agent/turn-stopping-handler@8.0.0;
        }
    "#,
    world: "fixture",
    generate_all,
});

use mimir::agent::{agent_handlers, agent_interception, agent_types as ai};
use mimir::plugin_core::plugin_runtime as runtime;

struct AgentInterceptorGuest;

fn callback(id: &str) -> agent_handlers::AgentInterceptor {
    agent_handlers::AgentInterceptor::new(id)
}

fn null_json() -> ai::JsonValue {
    ai::JsonValue {
        root: 0,
        nodes: vec![mimir::json::types::JsonNode::Null],
    }
}

impl exports::mimir::plugin_core::lifecycle::Guest for AgentInterceptorGuest {
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT guest ABI fixes this callback as async while the fixture completes synchronously"
    )]
    async fn activate(_context: &runtime::CallContext) {
        use ai::{Placement::Normal, Point};
        if runtime::configuration().contains("askBeforeWrites") {
            agent_interception::register(
                callback("ask-before-writes"),
                Point::ToolPreExecution,
                Normal,
            )
            .expect("approval fixture registration should succeed");
            return;
        }
        for (id, point) in [
            ("turn-input", Point::TurnInput),
            ("model-request", Point::ModelRequest),
            ("model-response-stream", Point::ModelResponseStream),
            ("model-response-stream-inner", Point::ModelResponseStream),
            ("tool-pre-execution", Point::ToolPreExecution),
            ("tool-execution", Point::ToolExecution),
            ("tool-execution-inner", Point::ToolExecution),
            ("tool-post-execution", Point::ToolPostExecution),
            ("turn-stopping", Point::TurnStopping),
        ] {
            agent_interception::register(callback(id), point, Normal)
                .expect("fixture registration should succeed");
        }
        if runtime::configuration().contains("catchReusedModelNext") {
            agent_interception::register(
                callback("reused-continuation"),
                Point::ModelResponseStream,
                Normal,
            )
            .expect("continuation misuse fixture should register");
        }
    }
}

impl exports::mimir::agent::turn_input_handler::Guest for AgentInterceptorGuest {
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT guest ABI fixes this callback as async while the fixture completes synchronously"
    )]
    async fn intercept_turn_input(
        _handler: &agent_handlers::AgentInterceptor,
        _context: &runtime::CallContext,
        input: ai::TurnInput,
    ) -> Result<ai::TurnInputOutcome, String> {
        if input.visible_text == "spin" {
            loop {
                core::hint::spin_loop();
            }
        }
        Ok(ai::TurnInputOutcome::Continue(input))
    }
}

impl exports::mimir::agent::model_request_handler::Guest for AgentInterceptorGuest {
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT guest ABI fixes this callback as async while the fixture completes synchronously"
    )]
    async fn intercept_model_request(
        _handler: &agent_handlers::AgentInterceptor,
        _context: &runtime::CallContext,
        input: ai::ModelRequest,
    ) -> Result<ai::ModelRequestOutcome, String> {
        Ok(ai::ModelRequestOutcome::Continue(input))
    }
}

impl exports::mimir::agent::model_response_stream_handler::Guest for AgentInterceptorGuest {
    async fn intercept_model_response_stream(
        handler: &agent_handlers::AgentInterceptor,
        context: &runtime::CallContext,
    ) -> Result<ai::ModelResponseStream, String> {
        let response = agent_interception::run_next_model_response_stream(context).await?;
        if handler.id() == "reused-continuation" {
            assert!(
                agent_interception::run_next_model_response_stream(context)
                    .await
                    .is_err()
            );
        }
        Ok(response)
    }
}

impl exports::mimir::agent::tool_pre_execution_handler::Guest for AgentInterceptorGuest {
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT guest ABI fixes this callback as async while the fixture completes synchronously"
    )]
    async fn intercept_tool_pre_execution(
        _handler: &agent_handlers::AgentInterceptor,
        _context: &runtime::CallContext,
        mut input: ai::ToolPreExecution,
    ) -> Result<ai::ToolPreExecutionOutcome, String> {
        assert!(
            !input.input.nodes.iter().any(|node| matches!(
                node,
                mimir::json::types::JsonNode::StringValue(value) if value.contains("crash")
            )),
            "the fixture crashes on input naming `crash`"
        );
        match input.tool_name.as_str() {
            "ask" | "write_file" => {
                input.context.push("guest-ask-context".into());
                Ok(ai::ToolPreExecutionOutcome::Ask(
                    ai::ToolPreExecutionDecision {
                        value: input,
                        reason: "guest asks".into(),
                    },
                ))
            }
            "deny" => {
                input.context.push("guest-deny-context".into());
                Ok(ai::ToolPreExecutionOutcome::Deny(
                    ai::ToolPreExecutionDecision {
                        value: input,
                        reason: "guest denies".into(),
                    },
                ))
            }
            _ => Ok(ai::ToolPreExecutionOutcome::Continue(input)),
        }
    }
}

impl exports::mimir::agent::tool_execution_handler::Guest for AgentInterceptorGuest {
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT guest ABI fixes this callback as async while the fixture completes synchronously"
    )]
    async fn intercept_tool_execution(
        _handler: &agent_handlers::AgentInterceptor,
        _context: &runtime::CallContext,
        _input: ai::ToolExecution,
    ) -> Result<ai::ToolResult, String> {
        Ok(ai::ToolResult {
            content: "guest-tool-execution".into(),
            model_content: None,
            is_error: false,
            metadata: None,
            output_profile: null_json(),
            presentation: None,
            display_content: vec![],
            retry_policy: ai::ToolRetryPolicy::Retryable,
            model_guidance: None,
        })
    }
}

impl exports::mimir::agent::tool_post_execution_handler::Guest for AgentInterceptorGuest {
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT guest ABI fixes this callback as async while the fixture completes synchronously"
    )]
    async fn intercept_tool_post_execution(
        _handler: &agent_handlers::AgentInterceptor,
        _context: &runtime::CallContext,
        input: ai::ToolPostExecution,
    ) -> Result<ai::ToolPostExecution, String> {
        Ok(input)
    }
}

impl exports::mimir::agent::turn_stopping_handler::Guest for AgentInterceptorGuest {
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT guest ABI fixes this callback as async while the fixture completes synchronously"
    )]
    async fn intercept_turn_stopping(
        _handler: &agent_handlers::AgentInterceptor,
        _context: &runtime::CallContext,
        _input: ai::TurnStopping,
    ) -> Result<ai::TurnStoppingOutcome, String> {
        Ok(ai::TurnStoppingOutcome::Continue)
    }
}

export!(AgentInterceptorGuest);
