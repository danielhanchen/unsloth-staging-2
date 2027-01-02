// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Tests replay offline; capture writes candidates only.

use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use mimir_agent::{Agent, AgentOutput, RunInput};
use mimir_test_support::native_vcr::{self, DEEPSEEK, GLM, LUNA, ScenarioModel, provider};
use mimir_tools::{
    Tool, ToolCatalog, ToolContext, ToolOwner, ToolResult, view_image::ViewImageTool,
};
use mimir_types::StopReason;
use serde_json::{Value, json};

const SENTINEL: &str = "violet-orbit-731";

struct FixtureLookup(Arc<AtomicUsize>);

#[async_trait]
impl Tool for FixtureLookup {
    fn name(&self) -> &'static str {
        "fixture_lookup"
    }

    fn input_schema(&self) -> Value {
        json!({"type":"object", "properties":{"key":{"type":"string", "enum":["release"]}}, "required":["key"], "additionalProperties":false})
    }

    async fn execute(&self, input: Value, _ctx: &ToolContext) -> ToolResult {
        assert_eq!(input, json!({"key":"release"}));
        self.0.fetch_add(1, Ordering::SeqCst);
        ToolResult::success(SENTINEL)
    }
}

async fn exercise(
    endpoint: &str,
    record: bool,
    scenario: ScenarioModel,
    tool_followup: bool,
) -> mimir_types::Result<(AgentOutput, usize)> {
    let directory = tempfile::Builder::new()
        .prefix("mimir-replay-")
        .tempdir()
        .unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let catalog = ToolCatalog::new();
    let _contribution = tool_followup.then(|| {
        catalog
            .add(
                ToolOwner::new("native-provider-vcr"),
                Arc::new(FixtureLookup(Arc::clone(&calls))),
            )
            .unwrap()
    });
    let agent = Agent::builder()
        .shared_provider(provider(endpoint, record, scenario))
        .execution_provider_id(scenario.provider)
        .model(scenario.model)
        .reasoning_effort(scenario.reasoning)
        .max_tokens(2048)
        .tool_catalog(catalog.view())
        .session_id("native-provider-vcr")
        .working_dir(directory.path())
        .role_prompt("You are exercising a deterministic integration fixture. Follow the user's short output instructions exactly.")
        .build()?;
    let prompt = if tool_followup {
        "Call fixture_lookup exactly once with key release, then reply with only the exact value it returns. Do not guess the value or call any other tool."
    } else {
        "Reply with exactly VCR_READY and nothing else. Do not use tools."
    };
    let output = agent.run(RunInput::new(prompt)).await?;
    Ok((output, calls.load(Ordering::SeqCst)))
}

fn verify_output(output: &AgentOutput, calls: usize, tool_followup: bool) {
    assert_eq!(output.stop_reason, StopReason::EndTurn);
    assert!(output.usage.input_tokens > 0);
    assert!(output.usage.output_tokens > 0);
    if tool_followup {
        assert_eq!(calls, 1, "the actual tool must execute once");
        assert_eq!(output.turns, 2, "one tool turn and one answer turn");
        assert_eq!(output.text().trim(), SENTINEL);
        assert_eq!(output.tool_calls.len(), 1);
        let tool = &output.tool_calls[0];
        assert_eq!(tool.name, "fixture_lookup");
        assert_eq!(tool.input, json!({"key":"release"}));
        assert_eq!(tool.result, SENTINEL);
        assert_eq!(tool.model_result, SENTINEL);
        assert!(!tool.is_error);
        assert!(!tool.id.is_empty());
        assert!(!tool.invocation_id.is_empty());
    } else {
        assert_eq!(calls, 0);
        assert_eq!(output.turns, 1);
        assert!(output.tool_calls.is_empty());
        assert_eq!(output.text().trim(), "VCR_READY");
    }
}

async fn scenario(model: ScenarioModel, name: &str, tool_followup: bool) {
    let (output, calls) = native_vcr::run(
        model,
        name,
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/recordings"),
        mimir_test_support::TransportOptions::default(),
        |endpoint, record| async move { exercise(&endpoint, record, model, tool_followup).await },
    )
    .await
    .expect("native agent run");
    verify_output(&output, calls, tool_followup);
}

#[tokio::test]
#[ignore = "needs a gpt-6-luna re-recording after the harness prompt change"]
async fn luna_streaming_completion() {
    scenario(LUNA, "completion", false).await;
}

#[tokio::test]
#[ignore = "needs a gpt-6-luna re-recording after the harness prompt change"]
async fn luna_tool_followup() {
    scenario(LUNA, "tool-followup", true).await;
}

#[tokio::test]
async fn glm_streaming_completion() {
    scenario(GLM, "completion", false).await;
}

#[tokio::test]
async fn glm_tool_followup() {
    scenario(GLM, "tool-followup", true).await;
}

#[tokio::test]
async fn deepseek_streaming_completion() {
    scenario(DEEPSEEK, "completion", false).await;
}

#[tokio::test]
async fn deepseek_tool_followup() {
    scenario(DEEPSEEK, "tool-followup", true).await;
}

const SWATCHES: [(&str, [u8; 3]); 3] = [
    ("red.png", [220, 30, 30]),
    ("blue.png", [30, 60, 220]),
    ("green.png", [30, 170, 60]),
];

/// Each request replays the earlier images byte for byte.
async fn image_exercise(endpoint: &str, record: bool) -> mimir_types::Result<Vec<AgentOutput>> {
    let directory = tempfile::Builder::new()
        .prefix("mimir-replay-")
        .tempdir()
        .unwrap();
    for (name, color) in SWATCHES {
        image::RgbImage::from_pixel(512, 512, image::Rgb(color))
            .save(directory.path().join(name))
            .unwrap();
    }
    let catalog = ToolCatalog::new();
    let _contribution = catalog
        .add(
            ToolOwner::new("native-provider-vcr"),
            Arc::new(ViewImageTool),
        )
        .unwrap();
    let agent = Agent::builder()
        .shared_provider(provider(endpoint, record, LUNA))
        .execution_provider_id(LUNA.provider)
        .model(LUNA.model)
        .reasoning_effort(LUNA.reasoning)
        .max_tokens(2048)
        .tool_catalog(catalog.view())
        .session_id("native-provider-vcr-images")
        .working_dir(directory.path())
        .role_prompt("You are exercising a deterministic integration fixture. Follow the user's short output instructions exactly.")
        .build()?;
    let mut outputs = Vec::new();
    for (index, (name, _)) in SWATCHES.iter().enumerate() {
        let prompt = format!(
            "View {name} with view_image. Then reply with only the colors of every image you have viewed in this conversation, in viewing order, as lowercase words separated by single spaces."
        );
        let input = if index == 0 {
            RunInput::new(prompt)
        } else {
            RunInput::continue_task(prompt)
        };
        outputs.push(agent.run(input).await?);
    }
    Ok(outputs)
}

#[tokio::test]
#[ignore = "needs a gpt-6-luna re-recording after the harness prompt change"]
async fn luna_replays_viewed_images_from_the_prompt_cache() {
    let outputs = native_vcr::run(
        LUNA,
        "image-replay",
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/recordings"),
        mimir_test_support::TransportOptions::default(),
        |endpoint, record| async move { image_exercise(&endpoint, record).await },
    )
    .await
    .expect("image runs");

    let expected = ["red", "red blue", "red blue green"];
    for (index, (output, expected)) in outputs.iter().zip(expected).enumerate() {
        assert_eq!(output.stop_reason, StopReason::EndTurn);
        assert_eq!(output.text().trim(), expected);
        assert_eq!(output.tool_calls.len(), 1);
        assert_eq!(output.tool_calls[0].name, "view_image");
        assert!(
            !output.tool_calls[0].is_error,
            "{}",
            output.tool_calls[0].result
        );
        if index > 0 {
            assert!(
                output.usage.cache_read_tokens > 0,
                "run {index}: {:?}",
                output.usage
            );
        }
    }
}
