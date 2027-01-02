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
            import mimir:model/model-runtime@5.0.0;
            import mimir:model-configuration/model-configuration@1.0.0;
            export run: interface {
                use mimir:plugin-core/plugin-runtime@3.0.0.{call-context};
                run: async func(context: borrow<call-context>) -> result<string, string>;
            }
        }"#,
    world: "fixture",
    generate_all,
});

use mimir::{agent::agent_types as ai, model::model_runtime};

struct ModelRuntimeGuest;

impl exports::run::Guest for ModelRuntimeGuest {
    async fn run(
        context: &mimir::plugin_core::plugin_runtime::CallContext,
    ) -> Result<String, String> {
        use mimir::{
            json::types::{JsonNode, JsonValue},
            model_configuration::model_configuration as settings,
        };
        let native = settings::list_native()?
            .into_iter()
            .next()
            .ok_or("empty native settings")?;
        assert_eq!(native.provider_id, "fixture");
        assert_eq!(native.model_id, "model");
        let saved = settings::save_native(
            context,
            "fixture".into(),
            "model".into(),
            JsonValue {
                root: 0,
                nodes: vec![JsonNode::Object(vec![])],
            },
            vec!["/limit/context".into()],
        )
        .await?;
        assert_eq!(saved.provider_id, native.provider_id);
        assert_eq!(saved.model_id, native.model_id);
        let model = model_runtime::catalog()
            .into_iter()
            .next()
            .ok_or_else(|| "empty-catalog".to_string())?;
        let request = ai::ModelRequest {
            model: model.id,
            messages: Vec::new(),
            stable_instructions: None,
            request_local_instructions: None,
            tools: Vec::new(),
            max_tokens: 16,
            temperature: None,
            stop_sequences: Vec::new(),
            options: ai::ProviderOptions {
                provider_turn_id: None,
                thinking_budget: None,
                reasoning_effort: None,
                cache_affinity: ai::CacheAffinity {
                    prompt_cache_key: None,
                    provider_session_id: None,
                },
                prompt_cache_breakpoint: false,
                local_cache_prompt: false,
                tool_choice: ai::ToolChoice::None,
                openai: ai::OpenaiOptions {
                    reasoning_summary: None,
                    text_verbosity: None,
                    service_tier: None,
                    oauth_transport: None,
                },
            },
        };
        let mut unknown = request.clone();
        unknown.model = "missing".into();
        assert!(matches!(
            model_runtime::infer(context, &unknown),
            Err(model_runtime::InferError::UnknownModel)
        ));
        let infer =
            |request| model_runtime::infer(context, request).map_err(|error| format!("{error:?}"));
        let mut response = infer(&request)?;
        let mut text = String::new();
        while let Some(event) = response.events.next().await {
            if let ai::ModelStreamEvent::TextDelta(delta) = event {
                text.push_str(&delta.text);
            }
        }
        let outcome = response.completion.await;
        assert!(matches!(
            outcome.terminal,
            model_runtime::Terminal::End(ai::StopReason::EndTurn)
        ));
        assert_eq!(outcome.usage.unwrap().input_tokens, 11);
        assert_eq!(text, "complete");
        drop(response.inference);

        let mut cancelled = infer(&request)?;
        assert!(cancelled.events.next().await.is_some());
        cancelled.inference.cancel();
        drop(cancelled.events);
        assert!(matches!(
            cancelled.completion.await.terminal,
            model_runtime::Terminal::Cancelled
        ));
        drop(cancelled.inference);

        let mut dropped = infer(&request)?;
        assert!(dropped.events.next().await.is_some());
        drop(dropped.inference);
        drop(dropped.events);
        assert!(matches!(
            dropped.completion.await.terminal,
            model_runtime::Terminal::Cancelled
        ));
        Ok("model-runtime:complete".into())
    }
}
export!(ModelRuntimeGuest);
