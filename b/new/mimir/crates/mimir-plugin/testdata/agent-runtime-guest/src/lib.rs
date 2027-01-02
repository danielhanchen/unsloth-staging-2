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
            import mimir:agents/agent-runtime@2.0.0;
            export run: interface {
                use mimir:plugin-core/plugin-runtime@3.0.0.{call-context};
                run: async func(context: borrow<call-context>) -> result<string, string>;
            }
        }"#,
    world: "fixture",
    generate_all,
});

use mimir::agents::agent_runtime;

struct AgentRuntimeGuest;

fn brief(objective: &str) -> agent_runtime::Brief {
    agent_runtime::Brief {
        objective: objective.to_string(),
        scope: Some("runtime scope".to_string()),
        known_findings: vec!["known".to_string()],
        constraints: vec!["bounded".to_string()],
        acceptance_criteria: vec!["accepted".to_string()],
        verification: vec!["verified".to_string()],
    }
}

impl exports::run::Guest for AgentRuntimeGuest {
    async fn run(
        context: &mimir::plugin_core::plugin_runtime::CallContext,
    ) -> Result<String, String> {
        let capacity = agent_runtime::capacity(context)?;
        if capacity.max_concurrent != 10 || capacity.running != 3 || capacity.queued != 2 {
            return Err("capacity".to_string());
        }
        let run = agent_runtime::start(
            context,
            &agent_runtime::StartRequest {
                profile: "fixture-profile".to_string(),
                brief: brief("launch objective"),
                description: "fixture launch".to_string(),
                background: true,
                model: Some("fixture-model".to_string()),
                reasoning_level: Some("high".to_string()),
            },
        )?;
        if run.id() != "agent-host-1" {
            return Err("host-run-id".to_string());
        }
        let observation = run.observe()?;
        if observation.run_id != "agent-host-1"
            || observation.attempt != 7
            || observation.profile != "fixture-profile"
            || observation.description != "fixture launch"
            || observation.status != agent_runtime::RunStatus::Running
            || !observation.background
            || observation.turns != 2
            || observation.tool_uses != 3
            || observation.tokens != 5
            || observation.activity != "working"
        {
            return Err("observation".to_string());
        }
        run.steer(observation.attempt, "fixture guidance")?;
        run.continue_run(
            context,
            &agent_runtime::Continuation {
                brief: brief("continue objective"),
                description: "fixture continuation".to_string(),
                background: false,
            },
        )?;
        let outcome = run.wait().await?;
        if outcome.run_id != "agent-host-1"
            || outcome.status != agent_runtime::RunStatus::Completed
            || outcome.output.as_deref() != Some("finished")
            || outcome.error.is_some()
            || outcome.changed_files != ["src/lib.rs"]
            || outcome.usage.input_tokens != 11
            || outcome.usage.output_tokens != 13
            || outcome.usage.reasoning_tokens != 17
            || outcome.usage.cache_read_tokens != 19
            || outcome.usage.cache_write_tokens != 23
            || outcome.usage.total_tokens != 41
        {
            return Err("outcome".to_string());
        }
        run.cancel()?;
        drop(run);
        Ok("agent-runtime:complete".to_string())
    }
}

export!(AgentRuntimeGuest);
