// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::*;
use serde_json::json;

#[test]
fn responses_cache_keys_obey_the_unicode_scalar_limit() {
    let mut request = CompletionRequest::new("gpt-6.1-sol");
    request.options.cache_affinity.prompt_cache_key = Some("🦀".repeat(80));
    let body = build_body(
        &request,
        &request.model,
        true,
        None,
        &serde_json::Map::new(),
    );
    assert_eq!(body["prompt_cache_key"], "🦀".repeat(64));
}

#[test]
fn model_switch_drops_foreign_reasoning_but_keeps_the_answer() {
    let mut request = CompletionRequest::new("gpt-6.1-sol");
    request.messages.push(Message::assistant_with_metadata(
        serde_json::from_value(json!([
            {"type":"thinking", "thinking":"Private reasoning", "durationMs":0, "signature":"{\"type\":\"reasoning\",\"id\":\"rs_old\",\"encrypted_content\":\"opaque\"}"},
            {"type":"text", "text":"Visible answer"}
        ])).unwrap(),
        mimir_types::MessageMetadata { model: Some("gpt-6-astra".into()), ..Default::default() },
    ));
    let body = build_body(
        &request,
        &request.model,
        true,
        None,
        &serde_json::Map::new(),
    );
    assert_eq!(body["input"].as_array().unwrap().len(), 1);
    assert_eq!(body["input"][0]["content"][0]["text"], "Visible answer");
    assert!(!body.to_string().contains("opaque"));
}

#[tokio::test]
async fn response_done_respects_failed_and_incomplete_status() {
    for status in ["failed", "cancelled", "incomplete"] {
        let (tx, mut rx) = mpsc::channel(32);
        parse_byte_stream(
            event_stream(vec![json!({
                "type":"response.done", "response": {
                    "status": status,
                    "error": {"message":"Provider rejected the response"},
                    "incomplete_details": {"reason":"max_output_tokens"}
                }
            })]),
            tx,
            Duration::from_secs(1),
        )
        .await;
        let mut events = Vec::new();
        while let Some(event) = rx.recv().await {
            events.push(event);
        }
        if status == "incomplete" {
            assert!(
                events.iter().any(|event| matches!(
                    event,
                    StreamEvent::MessageDelta {
                        stop_reason: Some(StopReason::MaxTokens),
                        ..
                    }
                )),
                "{events:?}"
            );
        } else {
            assert!(
                events
                    .iter()
                    .any(|event| matches!(event, StreamEvent::Error { .. })),
                "{events:?}"
            );
            assert!(
                !events
                    .iter()
                    .any(|event| matches!(event, StreamEvent::MessageStop))
            );
        }
    }
}

#[tokio::test]
async fn terminal_response_backfills_encrypted_reasoning() {
    let (tx, rx) = mpsc::channel(64);
    parse_byte_stream(event_stream(vec![
        json!({"type":"response.created","response":{"id":"resp","model":"gpt-6.1-sol"}}),
        json!({"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"Checking"}]}}),
        json!({"type":"response.reasoning_summary_text.delta","output_index":0,"delta":"late duplicate"}),
        json!({"type":"response.reasoning_summary_text.done","output_index":0,"text":"late duplicate"}),
        json!({"type":"response.reasoning_summary_part.done","output_index":0,"part":{"type":"summary_text","text":"late duplicate"}}),
        json!({"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"wrong duplicate"}],"encrypted_content":"wrong-signature"}}),
        json!({"type":"response.completed","response":{"status":"completed","output":[{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"Checking"}],"encrypted_content":"terminal-secret"}]}}),
    ]), tx, Duration::from_secs(1)).await;
    let response = collect_response(rx).await;
    let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
        panic!("expected blocks")
    };
    assert_eq!(blocks.len(), 1);
    assert!(
        matches!(&blocks[0], ContentBlock::Thinking { thinking, signature, .. } if thinking == "Checking" && signature.contains("terminal-secret")),
        "{blocks:?}"
    );
}

#[test]
fn public_api_keeps_explicit_twelve_hour_cache_policy_opt_in() {
    let request = CompletionRequest::new("gpt-6.1-sol");
    let options = json!({"prompt_cache_options": {"ttl": "12h"}});
    let body = build_body(
        &request,
        &request.model,
        true,
        None,
        options.as_object().unwrap(),
    );
    assert_eq!(body["prompt_cache_options"], json!({"ttl": "12h"}));
    assert!(body.get("prompt_cache_retention").is_none());
    let default = build_body(
        &request,
        &request.model,
        true,
        None,
        &serde_json::Map::new(),
    );
    assert!(default.get("prompt_cache_options").is_none());
}
