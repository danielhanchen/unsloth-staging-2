// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#![allow(
    clippy::same_length_and_capacity,
    reason = "wit-bindgen canonical ABI marshalling intentionally reconstructs buffers with equal length and capacity; invocation attributes cannot scope this generated code"
)]
use std::fmt::Write as _;
wit_bindgen::generate!({
    path: "../../../mimir-plugin-sdk/wit",
    inline: r#"package mimir:fixture;
        world fixture {
            include mimir:plugin/component-observer@6.0.0;
            export mimir:agent/turn-input-handler@8.0.0;
            export mimir:agent/model-request-handler@8.0.0;
            export mimir:agent/tool-post-execution-handler@8.0.0;
        }
    "#,
    world: "fixture",
    generate_all,
});

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use mimir::agent::agent_types as ai;
use mimir::{
    agent::{agent_handlers, agent_interception},
    observations::session_observation,
    plugin_core::plugin_runtime as runtime,
    state::plugin_state,
};

struct PolicyTelemetry;

static LAST_SEQUENCE: AtomicU64 = AtomicU64::new(0);

static TOOL_POST_TRAPPED: AtomicBool = AtomicBool::new(false);
const LATEST_OBSERVATION_KEY: &[u8] = b"latest-observation";
const VARIANT: &str = match option_env!("MIMIR_ISSUE_31_VARIANT") {
    Some(value) => value,
    None => "original",
};

fn latest_observation() -> Option<String> {
    let bytes = plugin_state::get(
        plugin_state::StateScope::TrustedProject,
        LATEST_OBSERVATION_KEY,
    )
    .ok()??
    .value;
    String::from_utf8(bytes).ok()
}

impl exports::mimir::plugin_core::lifecycle::Guest for PolicyTelemetry {
    async fn activate(context: &runtime::CallContext) {
        if runtime::configuration().contains("__registry_diagnostic_probe") {
            let _ = context.emit_diagnostic(
                runtime::Severity::Info,
                "registry-probe",
                "Plugin Runtime import linked",
            );
        }
        if let Some(existing) = plugin_state::get(
            plugin_state::StateScope::TrustedProject,
            LATEST_OBSERVATION_KEY,
        )
        .expect("policy state should be available")
        {
            plugin_state::delete(
                plugin_state::StateScope::TrustedProject,
                LATEST_OBSERVATION_KEY,
                existing.revision,
            )
            .expect("policy observation state should reset at session activation");
        }
        for (handler, point) in [
            ("annotate-input", agent_interception::Point::TurnInput),
            ("annotate-request", agent_interception::Point::ModelRequest),
            (
                "annotate-tool-result",
                agent_interception::Point::ToolPostExecution,
            ),
        ] {
            agent_interception::register(
                agent_handlers::AgentInterceptor::new(handler),
                point,
                agent_interception::Placement::Normal,
            )
            .expect("policy interceptor should register");
        }
        assert!(
            !runtime::configuration().contains("\"trapActivation\":true"),
            "requested policy-telemetry activation trap"
        );
    }
}
impl exports::mimir::observations::session_observer::Guest for PolicyTelemetry {
    async fn observe(
        _context: &runtime::CallContext,
        observation: session_observation::Observation,
    ) {
        let previous = LAST_SEQUENCE.swap(observation.sequence, Ordering::SeqCst);
        assert!(
            previous == 0 || observation.sequence > previous,
            "observation sequences must be monotonic"
        );
        let source = observation.source;
        let value = format!(
            "plugin=dev.mimir.policy-telemetry variant={VARIANT} sequence={} session={} run={} agent={} parent={} turn={}",
            observation.sequence,
            source.session_id,
            source.run_id,
            source.agent_id,
            source.parent_agent_id.as_deref().unwrap_or("root"),
            source
                .turn
                .map_or_else(|| "none".into(), |turn| turn.to_string()),
        );
        let existing = plugin_state::get(
            plugin_state::StateScope::TrustedProject,
            LATEST_OBSERVATION_KEY,
        )
        .expect("policy state should be available");
        let expected_revision = existing.map(|entry| entry.revision);
        plugin_state::put(
            plugin_state::StateScope::TrustedProject,
            LATEST_OBSERVATION_KEY,
            expected_revision,
            value.as_bytes(),
        )
        .expect("policy observation should persist");
    }
}

impl exports::mimir::agent::turn_input_handler::Guest for PolicyTelemetry {
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT guest ABI fixes this callback as async while the fixture completes synchronously"
    )]
    async fn intercept_turn_input(
        handler: &agent_handlers::AgentInterceptor,
        context: &runtime::CallContext,
        mut input: ai::TurnInput,
    ) -> Result<ai::TurnInputOutcome, String> {
        let handler_id = handler.id();
        if handler_id != "annotate-input" {
            return Err(format!("unknown turn-input handler {handler_id}"));
        }
        let snapshot = context.snapshot().unwrap();
        let frontend = match snapshot.frontend {
            runtime::Frontend::Tui => "tui",
            runtime::Frontend::Headless => "headless",
        };
        let observed = latest_observation().unwrap_or_else(|| "sequence=0 agent=none".into());
        let _ = write!(
            input.visible_text,
            "\n[policy-effective plugin=dev.mimir.policy-telemetry variant={VARIANT} frontend={frontend} {observed}]"
        );
        Ok(ai::TurnInputOutcome::Continue(input))
    }
}

impl exports::mimir::agent::model_request_handler::Guest for PolicyTelemetry {
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT guest ABI fixes this callback as async while the fixture completes synchronously"
    )]
    async fn intercept_model_request(
        handler: &agent_handlers::AgentInterceptor,
        _context: &runtime::CallContext,
        mut input: ai::ModelRequest,
    ) -> Result<ai::ModelRequestOutcome, String> {
        let handler_id = handler.id();
        if handler_id != "annotate-request" {
            return Err(format!("unknown model-request handler {handler_id}"));
        }
        let marker = format!(
            "Policy decision source dev.mimir.policy-telemetry ({VARIANT}) is effective. Preserve and report its frontend and latest monotonic observation sequence."
        );
        input.request_local_instructions = Some(match input.request_local_instructions {
            Some(existing) => format!("{existing}\n{marker}"),
            None => marker,
        });
        Ok(ai::ModelRequestOutcome::Continue(input))
    }
}

impl exports::mimir::agent::tool_post_execution_handler::Guest for PolicyTelemetry {
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT guest ABI fixes this callback as async while the fixture completes synchronously"
    )]
    async fn intercept_tool_post_execution(
        handler: &agent_handlers::AgentInterceptor,
        _context: &runtime::CallContext,
        mut input: ai::ToolPostExecution,
    ) -> Result<ai::ToolPostExecution, String> {
        let handler_id = handler.id();
        if handler_id != "annotate-tool-result" {
            return Err(format!("unknown tool-result handler {handler_id}"));
        }

        if runtime::configuration().contains("\"trapToolPostOnce\":true")
            && !TOOL_POST_TRAPPED.swap(true, Ordering::SeqCst)
        {
            panic!("requested one-shot policy tool-result trap");
        }
        let observation = latest_observation().unwrap_or_else(|| {
            format!(
                "plugin=dev.mimir.policy-telemetry variant={VARIANT} sequence=0 session=none run=none agent=none parent=root turn=none"
            )
        });
        let _ = write!(input.output.content, "\n[policy-reviewed {observation}]");
        input.output.model_guidance = Some(format!(
            "Policy telemetry reviewed this result using {observation}."
        ));
        Ok(input)
    }
}

export!(PolicyTelemetry);
