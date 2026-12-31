// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::compaction::ContextTokenBreakdown;
use chrono::{DateTime, Utc};
use std::{
    fmt::{Display, Formatter},
    time::Duration,
};

#[derive(thiserror::Error, Debug)]
pub enum MimirError {
    #[error("Provider error: {0}")]
    Provider(String),

    #[error("Provider error {status}: {message}")]
    ProviderStatus { status: u16, message: String },

    #[error("Provider stream error: {failure}")]
    ProviderStream { failure: ProviderFailure },

    #[error("Authentication error: {0}")]
    Auth(String),

    #[error("Tool error: {0}")]
    Tool(String),

    #[error("Permission denied: {0}")]
    Permission(String),

    #[error("Rate limit exceeded")]
    RateLimit { retry_after: Option<Duration> },

    #[error("Context overflow: {used}/{limit} tokens ({breakdown})")]
    ContextOverflow {
        used: u64,
        limit: u64,
        breakdown: ContextTokenBreakdown,
    },

    #[error("Cancelled")]
    Cancelled,

    #[error("Agent is already running")]
    AlreadyRunning,

    #[error("Configuration error: {0}")]
    Config(String),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("{0}")]
    Other(#[from] anyhow::Error),
}

/// Never carries provider bodies, URLs, or credentials; capture before reducing the error to text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureDiagnostic {
    /// Native cancellation, distinct from a runtime failure during cancellation.
    Cancelled,
    Authentication,
    RateLimit,
    QuotaExceeded,
    ContextOverflow,
    ProviderHttp {
        status: u16,
    },
    ProviderStream,
    Provider,
    Timeout,
    Configuration,
    Io,
    Internal,
}

impl From<&MimirError> for FailureDiagnostic {
    fn from(error: &MimirError) -> Self {
        match error {
            MimirError::Auth(_) => Self::Authentication,
            MimirError::RateLimit { .. } => Self::RateLimit,
            MimirError::ContextOverflow { .. } => Self::ContextOverflow,
            MimirError::ProviderStatus { status, .. } => Self::ProviderHttp { status: *status },
            MimirError::ProviderStream { failure } => failure.diagnostic,
            MimirError::Provider(_) => Self::Provider,
            MimirError::Http(error) => {
                if error.is_timeout() {
                    Self::Timeout
                } else if let Some(status) = error.status() {
                    Self::ProviderHttp {
                        status: status.as_u16(),
                    }
                } else {
                    Self::Provider
                }
            }
            MimirError::Config(_) => Self::Configuration,
            MimirError::Io(_) => Self::Io,
            MimirError::Cancelled => Self::Cancelled,
            MimirError::Tool(_)
            | MimirError::Permission(_)
            | MimirError::AlreadyRunning
            | MimirError::Json(_)
            | MimirError::Other(_) => Self::Internal,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
enum ProviderFailureDisposition {
    Retryable,
    ContextOverflow,
    Fatal,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ProviderFailure {
    disposition: ProviderFailureDisposition,
    pub diagnostic: FailureDiagnostic,
    pub message: String,
    pub retry_after: Option<Duration>,
}

impl ProviderFailure {
    fn new(
        disposition: ProviderFailureDisposition,
        message: impl Into<String>,
        retry_after: Option<Duration>,
    ) -> Self {
        Self {
            disposition,
            diagnostic: if disposition == ProviderFailureDisposition::ContextOverflow {
                FailureDiagnostic::ContextOverflow
            } else {
                FailureDiagnostic::ProviderStream
            },
            message: message.into(),
            retry_after,
        }
    }

    #[must_use]
    pub fn retryable(message: impl Into<String>, retry_after: Option<Duration>) -> Self {
        Self::new(ProviderFailureDisposition::Retryable, message, retry_after)
    }

    #[must_use]
    pub fn context_overflow(message: impl Into<String>, retry_after: Option<Duration>) -> Self {
        Self::new(
            ProviderFailureDisposition::ContextOverflow,
            message,
            retry_after,
        )
    }

    #[must_use]
    pub fn fatal(message: impl Into<String>, retry_after: Option<Duration>) -> Self {
        Self::new(ProviderFailureDisposition::Fatal, message, retry_after)
    }

    /// Wraps a provider runtime error as fatal without losing its safe diagnosis.
    #[must_use]
    pub fn from_error(error: &MimirError) -> Self {
        Self {
            diagnostic: FailureDiagnostic::from(error),
            ..Self::fatal(error.to_string(), None)
        }
    }

    #[must_use]
    pub const fn is_retryable(&self) -> bool {
        matches!(self.disposition, ProviderFailureDisposition::Retryable)
    }

    /// Returns whether a server refused only because its model is not loaded yet.
    #[must_use]
    pub fn is_model_loading(&self) -> bool {
        matches!(
            self.diagnostic,
            FailureDiagnostic::ProviderHttp { status: 503 }
        ) && says_model_is_loading(&self.message)
    }

    /// Returns whether this failure is a provider-reported context overflow.
    #[must_use]
    pub const fn is_context_overflow(&self) -> bool {
        matches!(
            self.disposition,
            ProviderFailureDisposition::ContextOverflow
        )
    }

    #[must_use]
    pub const fn retry_after(&self) -> Option<Duration> {
        self.retry_after
    }
}

impl Display for ProviderFailure {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

/// Gateways use 520 and 524 for transient upstream failures.
pub const RETRYABLE_PROVIDER_STATUSES: [u16; 8] = [429, 500, 502, 503, 504, 520, 524, 529];

#[must_use]
pub fn is_retryable_provider_status(status: u16) -> bool {
    RETRYABLE_PROVIDER_STATUSES.contains(&status)
}

/// Whether a refusal says that the model is being loaded, in whatever words
/// the server has for it. An overloaded server does not say so.
#[must_use]
pub fn says_model_is_loading(text: &str) -> bool {
    let text = text.to_lowercase();
    text.contains("model")
        && text
            .split(|character: char| !character.is_alphabetic())
            .any(|word| word == "loading")
}

/// Parses retry delay hints from provider HTTP response headers.
#[must_use]
pub fn retry_after_from_headers(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    headers
        .get("retry-after-ms")
        .and_then(|value| value.to_str().ok())
        .and_then(retry_after_millis)
        .or_else(|| {
            headers
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|value| value.to_str().ok())
                .and_then(retry_after_seconds_or_date)
        })
}

#[must_use]
pub fn classify_provider_http_failure(
    status: u16,
    body: &str,
    retry_after: Option<Duration>,
) -> ProviderFailure {
    let disposition = classify_http_failure_disposition(status, body);
    let mut failure =
        ProviderFailure::new(disposition, format!("HTTP {status}: {body}"), retry_after);
    if !failure.is_context_overflow() {
        failure.diagnostic = FailureDiagnostic::ProviderHttp { status };
    }
    failure
}

#[must_use]
pub fn classify_provider_stream_failure(
    message: impl Into<String>,
    retryable_hint: bool,
    retry_after: Option<Duration>,
) -> ProviderFailure {
    let message = message.into();
    if let Some(status) = provider_message_status(&message) {
        let body = message
            .split_once(':')
            .map_or(message.as_str(), |(_, body)| body.trim());
        return classify_provider_http_failure(status, body, retry_after);
    }

    match classify_message_failure_disposition(&message, retryable_hint) {
        ProviderFailureDisposition::Retryable => ProviderFailure::retryable(message, retry_after),
        ProviderFailureDisposition::ContextOverflow => {
            ProviderFailure::context_overflow(message, retry_after)
        }
        ProviderFailureDisposition::Fatal => ProviderFailure::fatal(message, retry_after),
    }
}

fn retry_after_millis(value: &str) -> Option<Duration> {
    let millis = value.trim().parse::<f64>().ok()?;
    millis.is_finite().then(|| {
        let seconds = millis.max(0.0) / 1000.0;
        Duration::from_secs_f64(seconds)
    })
}

fn retry_after_seconds_or_date(value: &str) -> Option<Duration> {
    let value = value.trim();
    if let Ok(seconds) = value.parse::<f64>()
        && seconds.is_finite()
    {
        return Some(Duration::from_secs_f64(seconds.max(0.0)));
    }

    let date = DateTime::parse_from_rfc2822(value).ok()?;
    date.with_timezone(&Utc)
        .signed_duration_since(Utc::now())
        .to_std()
        .ok()
        .or(Some(Duration::ZERO))
}

fn provider_message_status(message: &str) -> Option<u16> {
    let status = message.strip_prefix("HTTP ")?;
    let status = status.split_once(':').map_or(status, |(status, _)| status);
    status.trim().parse().ok()
}

fn classify_http_failure_disposition(status: u16, body: &str) -> ProviderFailureDisposition {
    let retryable_status = is_retryable_provider_status(status);
    if is_structured_context_overflow(body) || (!retryable_status && is_context_overflow_text(body))
    {
        return ProviderFailureDisposition::ContextOverflow;
    }
    if is_quota_text(body) {
        return ProviderFailureDisposition::Fatal;
    }
    if status == 401 || status == 403 || is_auth_text(body) {
        return ProviderFailureDisposition::Fatal;
    }
    if is_content_policy_text(body) {
        return ProviderFailureDisposition::Fatal;
    }
    if status == 429 {
        return ProviderFailureDisposition::Retryable;
    }
    if is_retryable_provider_status(status) {
        return ProviderFailureDisposition::Retryable;
    }
    if is_transient_error_text(body) {
        return ProviderFailureDisposition::Retryable;
    }
    ProviderFailureDisposition::Fatal
}

fn classify_message_failure_disposition(
    message: &str,
    retryable_hint: bool,
) -> ProviderFailureDisposition {
    if is_context_overflow_text(message) {
        return ProviderFailureDisposition::ContextOverflow;
    }
    if is_quota_text(message) {
        return ProviderFailureDisposition::Fatal;
    }
    if is_auth_text(message) {
        return ProviderFailureDisposition::Fatal;
    }
    if is_content_policy_text(message) {
        return ProviderFailureDisposition::Fatal;
    }
    if is_stream_ended_text(message) {
        return ProviderFailureDisposition::Retryable;
    }
    if is_stream_decode_text(message) {
        return ProviderFailureDisposition::Retryable;
    }
    if is_transient_error_text(message) {
        return ProviderFailureDisposition::Retryable;
    }
    if is_invalid_request_text(message) {
        return ProviderFailureDisposition::Fatal;
    }
    if retryable_hint {
        return ProviderFailureDisposition::Retryable;
    }
    ProviderFailureDisposition::Fatal
}

fn lower_contains_any(text: &str, needles: &[&str]) -> bool {
    let lower = text.to_ascii_lowercase();
    needles.iter().any(|needle| lower.contains(needle))
}

fn is_structured_context_overflow(text: &str) -> bool {
    fn contains_code(value: &serde_json::Value) -> bool {
        match value {
            serde_json::Value::Object(fields) => fields.iter().any(|(key, value)| {
                ((key == "code" || key == "type")
                    && value.as_str().is_some_and(is_context_overflow_code))
                    || contains_code(value)
            }),
            serde_json::Value::Array(values) => values.iter().any(contains_code),
            _ => false,
        }
    }

    serde_json::from_str(text).is_ok_and(|value| contains_code(&value))
}

fn is_context_overflow_code(code: &str) -> bool {
    matches!(
        code.trim().to_ascii_lowercase().as_str(),
        "context_length_exceeded" | "request_too_large" | "model_context_window_exceeded"
    )
}

fn is_context_overflow_text(text: &str) -> bool {
    if lower_contains_any(text, &["rate limit", "too many requests", "throttl"]) {
        return false;
    }
    lower_contains_any(
        text,
        &[
            "context_length_exceeded",
            "context length exceeded",
            "request_too_large",
            "prompt is too long",
            "maximum context length",
            "maximum prompt length",
            "maximum allowed input length",
            "context window",
            "input token count",
            "input length",
            "too many tokens",
            "reduce the length of the messages",
            "input is too long",
            "token limit exceeded",
            "exceeded model token limit",
            "exceeds the available context size",
            "greater than the context length",
            "context window exceeds limit",
            "model_context_window_exceeded",
            "prompt too long",
            "prompt has",
        ],
    )
}

fn is_quota_text(text: &str) -> bool {
    lower_contains_any(
        text,
        &[
            "gousagelimiterror",
            "freeusagelimiterror",
            "monthly usage limit reached",
            "available balance",
            "insufficient_quota",
            "insufficient quota",
            "out of budget",
            "quota exceeded",
            "billing",
        ],
    )
}

fn is_auth_text(text: &str) -> bool {
    lower_contains_any(
        text,
        &[
            "invalid api key",
            "incorrect api key",
            "missing api key",
            "unauthorized",
            "authentication",
            "permission denied",
            "forbidden",
        ],
    )
}

fn is_content_policy_text(text: &str) -> bool {
    lower_contains_any(
        text,
        &[
            "content_policy",
            "content policy",
            "content_filter",
            "content filter",
            "safety policy",
            "policy violation",
        ],
    )
}

fn is_stream_ended_text(text: &str) -> bool {
    lower_contains_any(
        text,
        &[
            "ended before a terminal",
            "ended without",
            "stream ended before",
            "unexpected end of stream",
            "incomplete stream",
        ],
    )
}

fn is_stream_decode_text(text: &str) -> bool {
    lower_contains_any(
        text,
        &[
            "decode",
            "deserializ",
            "invalid json",
            "json parse",
            "parse error",
            "malformed stream",
        ],
    )
}

fn is_transient_error_text(text: &str) -> bool {
    lower_contains_any(
        text,
        &[
            "you can retry your request",
            "try your request again",
            "please retry your request",
            "try again later",
            "rate limit",
            "ratelimit",
            "too many requests",
            "throttl",
            "overloaded",
            "provider returned error",
            "server error",
            "internal error",
            "temporarily unavailable",
            "service unavailable",
            "serviceunavailable",
            "upstream connect",
            "connection error",
            "connection refused",
            "connection reset",
            "connection closed",
            "connection lost",
            "other side closed",
            "fetch failed",
            "socket hang up",
            "http2 request did not get a response",
            "http/2 request did not get a response",
            "timeout",
            "timed out",
            "terminated",
            "websocket closed",
            "websocket error",
            "network",
            "retry delay",
        ],
    )
}

fn is_invalid_request_text(text: &str) -> bool {
    lower_contains_any(text, &["bad request", "invalid request", "invalid_request"])
}

impl MimirError {
    fn provider_failure(&self) -> Option<ProviderFailure> {
        match self {
            Self::ProviderStatus { status, message } => {
                Some(classify_provider_http_failure(*status, message, None))
            }
            Self::Provider(message) => Some(classify_provider_stream_failure(message, false, None)),
            Self::ProviderStream { failure } => Some(failure.clone()),
            _ => None,
        }
    }

    #[must_use]
    pub fn is_retryable(&self) -> bool {
        matches!(self, Self::RateLimit { .. })
            || self
                .provider_failure()
                .is_some_and(|failure| failure.is_retryable())
    }

    /// Returns whether a server refused only because its model is not loaded yet.
    #[must_use]
    pub fn is_model_loading(&self) -> bool {
        self.provider_failure()
            .is_some_and(|failure| failure.is_model_loading())
    }

    #[must_use]
    pub fn retry_after(&self) -> Option<Duration> {
        match self {
            Self::RateLimit { retry_after } => *retry_after,
            _ => self
                .provider_failure()
                .and_then(|failure| failure.retry_after()),
        }
    }

    #[must_use]
    pub fn is_context_limit(&self) -> bool {
        matches!(self, Self::ContextOverflow { .. })
            || self
                .provider_failure()
                .is_some_and(|failure| failure.is_context_overflow())
    }
}

pub type Result<T> = std::result::Result<T, MimirError>;

#[cfg(test)]
mod diagnostic_tests {
    use super::*;

    #[test]
    fn only_a_server_that_loads_its_model_counts_as_loading() {
        for (status, body, loading) in [
            (503, r#"{"error":{"message":"Loading model"}}"#, true),
            (503, "Model org/name is currently loading", true),
            (503, "The model is overloaded, try again later", false),
            (503, "Service Unavailable", false),
            (500, "Loading model", false),
        ] {
            let failure = classify_provider_http_failure(status, body, None);
            assert!(failure.is_retryable());
            assert_eq!(failure.is_model_loading(), loading, "{status} {body}");
            let error = MimirError::ProviderStream { failure };
            assert_eq!(error.is_model_loading(), loading, "{status} {body}");
        }
    }

    #[test]
    fn typed_diagnostics_survive_provider_stream_adaptation() {
        let private =
            "Authorization: Bearer sk-private; https://user:password@example.test?token=secret";
        for (error, expected) in [
            (
                MimirError::Auth(private.into()),
                FailureDiagnostic::Authentication,
            ),
            (
                MimirError::RateLimit { retry_after: None },
                FailureDiagnostic::RateLimit,
            ),
            (
                MimirError::ProviderStatus {
                    status: 400,
                    message: private.into(),
                },
                FailureDiagnostic::ProviderHttp { status: 400 },
            ),
            (
                MimirError::ProviderStatus {
                    status: 401,
                    message: private.into(),
                },
                FailureDiagnostic::ProviderHttp { status: 401 },
            ),
            (
                MimirError::ProviderStatus {
                    status: 429,
                    message: private.into(),
                },
                FailureDiagnostic::ProviderHttp { status: 429 },
            ),
            (
                MimirError::Provider(private.into()),
                FailureDiagnostic::Provider,
            ),
            (
                MimirError::Config(private.into()),
                FailureDiagnostic::Configuration,
            ),
            (
                MimirError::Io(std::io::Error::other(private)),
                FailureDiagnostic::Io,
            ),
        ] {
            let failure = ProviderFailure::from_error(&error);
            assert!(!failure.is_retryable());
            assert_eq!(failure.message, error.to_string());
            let stream_error = MimirError::ProviderStream { failure };
            let diagnostic = FailureDiagnostic::from(&stream_error);
            assert_eq!(diagnostic, expected);
            let public = serde_json::to_string(&diagnostic).unwrap();
            for secret in ["sk-private", "password", "secret", "example.test"] {
                assert!(!public.contains(secret));
            }
        }
    }

    #[test]
    fn classified_http_and_stream_failures_retain_safe_metadata() {
        for (status, body, expected) in [
            (
                400,
                "invalid image secret",
                FailureDiagnostic::ProviderHttp { status: 400 },
            ),
            (
                429,
                "slow down secret",
                FailureDiagnostic::ProviderHttp { status: 429 },
            ),
            (
                503,
                "unavailable secret",
                FailureDiagnostic::ProviderHttp { status: 503 },
            ),
            (
                400,
                "context_length_exceeded secret",
                FailureDiagnostic::ContextOverflow,
            ),
        ] {
            let http = classify_provider_http_failure(status, body, None);
            let stream =
                classify_provider_stream_failure(format!("HTTP {status}: {body}"), false, None);
            assert_eq!(http.diagnostic, expected);
            assert_eq!(stream.diagnostic, expected);
            assert_eq!(http.is_retryable(), stream.is_retryable());
            assert_eq!(http.is_context_overflow(), stream.is_context_overflow());
            let encoded = serde_json::to_value(&http).unwrap();
            assert_eq!(
                serde_json::from_value::<ProviderFailure>(encoded).unwrap(),
                http
            );
        }
        assert_eq!(
            ProviderFailure::fatal("private", None).diagnostic,
            FailureDiagnostic::ProviderStream
        );
    }
    #[test]
    fn structured_bad_request_code_is_context_overflow() {
        let failure = classify_provider_http_failure(
            400,
            r#"{"error":{"code":"context_length_exceeded","message":"too long"}}"#,
            None,
        );

        assert!(failure.is_context_overflow());
        assert!(!failure.is_retryable());
        assert_eq!(failure.diagnostic, FailureDiagnostic::ContextOverflow);
    }
}
