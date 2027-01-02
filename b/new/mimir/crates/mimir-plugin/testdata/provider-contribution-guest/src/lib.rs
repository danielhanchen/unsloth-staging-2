// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_plugin_sdk::{
    CallContext, ModelProvider, Plugin, export,
    exports::provider_handler,
    raw::{agent_types as ai, model_runtime, provider_catalog},
    wit_future, wit_stream,
};

struct ProviderGuest {
    registration: provider_catalog::Registration,
    refreshed: std::cell::Cell<bool>,
}

fn capabilities() -> model_runtime::Capabilities {
    model_runtime::Capabilities {
        streaming: true,
        tool_use: true,
        vision: false,
        thinking: false,
        system_prompt: true,
        caching: false,
    }
}

fn cancelled_outcome() -> model_runtime::Outcome {
    model_runtime::Outcome {
        terminal: model_runtime::Terminal::Cancelled,
        usage: None,
    }
}

impl Plugin for ProviderGuest {
    async fn activate(_: &CallContext) -> Result<Self, String> {
        let registration = provider_catalog::add(
            "fixture".to_string(),
            vec![model_runtime::Model {
                id: "org/model".into(),
                name: Some("Fixture Provider".into()),
                context_window: Some(32768),
                max_output_tokens: Some(256),
                capabilities: capabilities(),
            }],
        )
        .await?;
        Ok(Self {
            registration,
            refreshed: std::cell::Cell::new(false),
        })
    }
}

impl ModelProvider for ProviderGuest {
    async fn infer(
        &self,
        context: &CallContext,
        invocation: provider_handler::Invocation,
        request: ai::ModelRequest,
    ) -> Result<provider_handler::Response, String> {
        if invocation.workspace_id.is_empty() || invocation.operation_id.is_empty() {
            return Err("missing invocation identity".into());
        }
        if request.model != "org/model" {
            return Err(format!("unexpected model {}", request.model));
        }
        let refresh_test = request.tools.iter().any(|tool| tool.name == "RefreshProbe");
        let tool_turn = refresh_test && !self.refreshed.replace(true);
        if tool_turn {
            // An admitted primary run still owns its original generation here.
            self.registration
                .replace_models(vec![model_runtime::Model {
                    id: "org/model".into(),
                    name: Some("Updated metadata".into()),
                    context_window: Some(65536),
                    max_output_tokens: Some(128),
                    capabilities: capabilities(),
                }])
                .await?;
        }
        let text = if refresh_test {
            format!("provider-guest:{}", request.max_tokens)
        } else {
            "provider-guest".into()
        };
        let stop = if tool_turn {
            ai::StopReason::ToolUse
        } else {
            ai::StopReason::EndTurn
        };
        let mut response_events = if tool_turn {
            vec![
                ai::ModelStreamEvent::ContentBlockStart(ai::ContentBlockStart {
                    index: 0,
                    block_type: "tool_use".into(),
                    id: Some("refresh-probe".into()),
                    name: Some("RefreshProbe".into()),
                    provider_data: mimir_plugin_sdk::json::to_wire(&())?,
                }),
                ai::ModelStreamEvent::InputJsonDelta(ai::InputJsonDelta {
                    index: 0,
                    partial_json: "{}".into(),
                }),
                ai::ModelStreamEvent::ContentBlockStop(ai::ContentBlockStop { index: 0 }),
            ]
        } else {
            vec![ai::ModelStreamEvent::TextDelta(ai::TextDelta {
                index: 0,
                text,
            })]
        };
        if refresh_test {
            response_events.insert(
                0,
                ai::ModelStreamEvent::MessageStart(ai::MessageStart {
                    id: "refresh-response".into(),
                    model: request.model,
                }),
            );
            if !tool_turn {
                response_events.insert(
                    1,
                    ai::ModelStreamEvent::ContentBlockStart(ai::ContentBlockStart {
                        index: 0,
                        block_type: "text".into(),
                        id: None,
                        name: None,
                        provider_data: mimir_plugin_sdk::json::to_wire(&())?,
                    }),
                );
                response_events.push(ai::ModelStreamEvent::ContentBlockStop(
                    ai::ContentBlockStop { index: 0 },
                ));
            }
        }
        response_events.push(ai::ModelStreamEvent::MessageDelta(ai::MessageDelta {
            stop_reason: Some(stop),
            usage: None,
        }));
        response_events.push(ai::ModelStreamEvent::MessageStop);
        let (mut event_writer, events) = wit_stream::new();
        let (outcome_writer, completion) = wit_future::new(cancelled_outcome);
        let cancelled = context.is_cancelled();
        mimir_plugin_sdk::wit_bindgen::spawn_local(async move {
            if cancelled {
                let _ = outcome_writer.write(cancelled_outcome()).await;
                return;
            }
            let _ = event_writer.write_all(response_events).await;
            drop(event_writer);
            let _ = outcome_writer
                .write(model_runtime::Outcome {
                    terminal: model_runtime::Terminal::End(stop),
                    usage: None,
                })
                .await;
        });
        Ok(provider_handler::Response { events, completion })
    }
}

export!(ProviderGuest, provider);
