// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! What a person can do about a failed model request.

/// Mimir's own instructions and tools take about this many tokens.
const FIXED_REQUEST_TOKENS: u64 = 5_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cause {
    Loading,
    NoAnswer,
    Key,
    NotFound,
    UnknownModel,
    Window(Option<u64>),
}

fn cause(error: &str) -> Option<Cause> {
    let error = error.to_lowercase();
    let has = |words: &[&str]| words.iter().any(|word| error.contains(word));
    if is_loading(&error) {
        Some(Cause::Loading)
    } else if has(&["error sending request", "connection refused"]) {
        Some(Cause::NoAnswer)
    } else if has(&["http 401", "http 403", "error 401", "error 403"]) {
        Some(Cause::Key)
    } else if let Some((_, count)) = error.split_once("context overflow: ") {
        let window = count
            .split_once('/')
            .and_then(|(_, rest)| rest.split_once(" tokens"))
            .and_then(|(window, _)| window.parse().ok());
        Some(Cause::Window(window))
    } else if has(&[
        "context window",
        "context size",
        "context length",
        "context_length",
    ]) {
        let window = error
            .split_once("exceeding the ")
            .and_then(|(_, rest)| rest.split_once("-token context window"))
            .and_then(|(window, _)| window.parse().ok());
        Some(Cause::Window(window))
    } else if has(&["http 404", "error 404"]) {
        Some(if error.contains("model") {
            Cause::UnknownModel
        } else {
            Cause::NotFound
        })
    } else {
        None
    }
}

/// Whether a server refused only because it is still loading its model.
pub(crate) fn is_loading(error: &str) -> bool {
    error.contains("503") && mimir_types::says_model_is_loading(error)
}

/// The next step after a failed turn, in one or two sentences.
pub(crate) fn next_step(error: &str, base_url: Option<&str>) -> Option<String> {
    let server = base_url.unwrap_or("the server");
    Some(match cause(error)? {
        Cause::Loading => {
            "The server is still loading its model. Send the message again in a moment.".into()
        }
        Cause::NoAnswer => format!(
            "No answer from {server}. Start the server and send the message again, or choose another model with /model."
        ),
        Cause::Key => format!(
            "{server} refused the API key. Open /model, highlight the provider and press F6 to enter another one."
        ),
        Cause::NotFound => format!(
            "{server} answers, but has no chat endpoint there. The address usually ends in /v1; /model changes it."
        ),
        Cause::UnknownModel => {
            "Load this model on the server, or choose another one with /model.".into()
        }
        Cause::Window(Some(window)) if window < FIXED_REQUEST_TOKENS * 2 => format!(
            "The agent's instructions and tools alone take about {FIXED_REQUEST_TOKENS} tokens. Start the server with a larger context, 16384 or more (llama-server: -c 16384, Unsloth Studio: Context Length), then open a /new session."
        ),
        Cause::Window(_) => {
            "The request does not fit the context window. /compress shortens the conversation, /new starts a fresh one.".into()
        }
    })
}

/// What to correct in the provider form, short enough for one line of it.
pub(crate) fn setup_error(error: &str, base_url: &str) -> Option<String> {
    Some(match cause(error)? {
        Cause::Loading => {
            "The server is still loading its model. Press Enter again in a moment.".into()
        }
        Cause::NoAnswer => format!("No answer from {base_url}. Is the server running?"),
        Cause::Key => "The server refused the API key. Enter the one it was started with.".into(),
        Cause::NotFound | Cause::UnknownModel => {
            format!("{base_url}/models was not found. Check the address.")
        }
        Cause::Window(_) => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_turn_names_the_next_step() {
        let url = Some("http://127.0.0.1:8080/v1");
        for (error, expected) in [
            ("Context overflow: 14428/8192 tokens (estimate)", "-c 16384"),
            (
                "Context overflow: 34000/32768 tokens (estimate)",
                "/compress",
            ),
            (
                r#"Provider stream error: HTTP 503: {"error":{"message":"Loading model","code":503}}"#,
                "still loading",
            ),
            (
                "Provider stream error: error sending request for url (http://127.0.0.1:8080/v1/chat/completions)",
                "No answer from http://127.0.0.1:8080/v1",
            ),
            (
                r#"Provider stream error: HTTP 401: {"error":{"message":"Invalid API Key"}}"#,
                "F6",
            ),
            (
                r#"Provider stream error: HTTP 404: {"error":{"message":"File Not Found"}}"#,
                "/v1; /model",
            ),
            (
                "Provider stream error: HTTP 404: model `x` not found",
                "Load this model",
            ),
            (
                "Provider error: Assembled request needs an estimated 4997 input tokens plus 256 safety tokens, exceeding the 4096-token context window; recovery stopped",
                "-c 16384",
            ),
            (
                "Provider error: Assembled request needs an estimated 40000 input tokens plus 256 safety tokens, exceeding the 32768-token context window; recovery stopped",
                "/compress",
            ),
        ] {
            let step = next_step(error, url).unwrap_or_default();
            assert!(step.contains(expected), "{error}\n-> {step}");
        }
        assert_eq!(next_step("tool failed", url), None);
    }

    #[test]
    fn a_refused_setup_says_what_to_correct() {
        let url = "http://127.0.0.1:8080/v1";
        for (error, expected) in [
            (
                "HTTP error: error sending request for url (x)",
                "Is the server running?",
            ),
            ("Provider error 401: Invalid API Key", "refused the API key"),
            ("Provider error 404: File Not Found", "Check the address"),
            ("Provider error 503: Loading model", "Press Enter again"),
        ] {
            let shown = setup_error(error, url).unwrap_or_default();
            assert!(shown.contains(expected), "{error}\n-> {shown}");
            assert!(shown.len() <= 90, "{shown}");
        }
    }
}
