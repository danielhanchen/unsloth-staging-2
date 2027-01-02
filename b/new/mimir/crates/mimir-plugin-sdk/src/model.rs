// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Helpers over Model Runtime, not a separate inference lifecycle; authors may consume the raw response themselves.

use crate::raw::{agent_types as types, model_runtime};

impl model_runtime::InferError {
    #[must_use]
    pub fn message(&self) -> String {
        match self {
            Self::UnknownModel => "model is not in the Model Runtime catalog".into(),
            Self::Cancelled => "inference cancelled before it started".into(),
            Self::Deadline => "inference deadline passed before it started".into(),
            Self::Invalid(message) | Self::Failed(message) => message.clone(),
        }
    }
}

impl From<model_runtime::InferError> for String {
    fn from(error: model_runtime::InferError) -> Self {
        error.message()
    }
}

#[must_use]
pub fn user_message(text: impl Into<String>) -> types::Message {
    types::Message::User(types::UserMessage {
        content: types::MessageContent::Text(text.into()),
        details: crate::json::encode(serde_json::Value::Null),
    })
}

/// Builds a request with no tools or provider continuation; session history is neither read nor written.
#[must_use]
pub fn text_request(
    model: impl Into<String>,
    messages: Vec<types::Message>,
    instructions: impl Into<String>,
    max_tokens: u32,
) -> types::ModelRequest {
    types::ModelRequest {
        model: model.into(),
        messages,
        stable_instructions: Some(instructions.into()),
        request_local_instructions: None,
        tools: Vec::new(),
        max_tokens,
        temperature: None,
        stop_sequences: Vec::new(),
        options: types::ProviderOptions {
            provider_turn_id: None,
            thinking_budget: None,
            reasoning_effort: None,
            cache_affinity: types::CacheAffinity {
                prompt_cache_key: None,
                provider_session_id: None,
            },
            prompt_cache_breakpoint: false,
            local_cache_prompt: false,
            tool_choice: types::ToolChoice::None,
            openai: types::OpenaiOptions {
                reasoning_summary: None,
                text_verbosity: None,
                service_tier: None,
                oauth_transport: None,
            },
        },
    }
}

/// Check `outcome`: `End(MaxTokens)` is distinguishable from a complete answer.
pub struct TextResponse {
    pub text: String,
    pub outcome: model_runtime::Outcome,
}

/// On a stream failure or size limit, cancels inference and drains before returning the error.
pub async fn collect_text(
    mut response: model_runtime::Response,
    max_bytes: usize,
) -> Result<TextResponse, String> {
    let mut text = String::new();
    let mut failure = None;
    while let Some(event) = response.events.next().await {
        if failure.is_some() {
            continue;
        }
        let result = match event {
            types::ModelStreamEvent::TextDelta(delta) => {
                append_text(&mut text, &delta.text, max_bytes)
            }
            types::ModelStreamEvent::Error(error) => Err(error.message),
            _ => Ok(()),
        };
        if let Err(error) = result {
            failure = Some(error);
            response.inference.cancel();
        }
    }
    let outcome = response.completion.await;
    if let Some(failure) = failure {
        return Err(failure);
    }
    match &outcome.terminal {
        model_runtime::Terminal::End(
            types::StopReason::EndTurn
            | types::StopReason::MaxTokens
            | types::StopReason::StopSequence,
        ) => Ok(TextResponse { text, outcome }),
        model_runtime::Terminal::Failed(error) => Err(error.message.clone()),
        model_runtime::Terminal::Cancelled => Err("inference cancelled".into()),
        model_runtime::Terminal::Deadline => Err("inference deadline exceeded".into()),
        model_runtime::Terminal::End(reason) => {
            Err(format!("inference ended without a text answer: {reason:?}"))
        }
    }
}

fn append_text(text: &mut String, delta: &str, max_bytes: usize) -> Result<(), String> {
    if delta.len() > max_bytes.saturating_sub(text.len()) {
        return Err("inference text exceeds the requested byte limit".into());
    }
    text.push_str(delta);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_request_has_no_tools_or_provider_continuation() {
        let request = text_request(
            "model",
            vec![user_message("question")],
            "answer briefly",
            123,
        );
        assert_eq!(request.model, "model");
        assert_eq!(request.max_tokens, 123);
        assert_eq!(request.messages.len(), 1);
        assert_eq!(
            request.stable_instructions.as_deref(),
            Some("answer briefly")
        );
        assert!(request.request_local_instructions.is_none());
        assert!(request.tools.is_empty());
        assert!(matches!(
            request.options.tool_choice,
            types::ToolChoice::None
        ));
        assert!(request.options.provider_turn_id.is_none());
        assert!(request.options.cache_affinity.provider_session_id.is_none());
        assert!(request.options.cache_affinity.prompt_cache_key.is_none());
    }

    #[test]
    fn byte_limit_preserves_utf8_and_does_not_append_partial_delta() {
        let mut text = String::new();
        append_text(&mut text, "é", 5).unwrap();
        append_text(&mut text, "界", 5).unwrap();
        assert_eq!(text.len(), 5);
        assert!(append_text(&mut text, "!", 5).is_err());
        assert_eq!(text, "é界");
        assert!(append_text(&mut String::new(), "x", 0).is_err());
    }
}
