// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::{
    FailureDiagnostic, ProviderFailure, StreamEvent, classify_provider_http_failure,
    classify_provider_stream_failure, retry_after_from_headers,
};
use tokio::sync::mpsc;

use crate::STREAM_IDLE_TIMEOUT;

/// Loopback servers are reached directly: an ambient `HTTP_PROXY` cannot forward to the user's loopback.
pub(crate) fn client_for(base_url: &str) -> reqwest::Client {
    if is_loopback_url(base_url) {
        let mut builder = reqwest::Client::builder().no_proxy();
        if base_url.trim().starts_with("http://") {
            // Reading the system's certificates delays the start, and plain HTTP needs none.
            builder = builder.tls_certs_only([]);
        }
        builder.build().expect("loopback provider HTTP client")
    } else {
        reqwest::Client::new()
    }
}

pub(crate) fn is_loopback_url(base_url: &str) -> bool {
    match url::Url::parse(base_url.trim())
        .ok()
        .as_ref()
        .and_then(url::Url::host)
    {
        Some(url::Host::Domain(host)) => host == "localhost" || host.ends_with(".localhost"),
        Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
        Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
        None => false,
    }
}

pub(crate) async fn execute_stream_request(
    client: &reqwest::Client,
    request: reqwest::Request,
    tx: &mpsc::Sender<StreamEvent>,
    provider_name: &str,
) -> Option<reqwest::Response> {
    execute_stream_request_with_timeout(client, request, tx, provider_name, STREAM_IDLE_TIMEOUT)
        .await
}

pub(crate) async fn execute_stream_request_with_timeout(
    client: &reqwest::Client,
    request: reqwest::Request,
    tx: &mpsc::Sender<StreamEvent>,
    provider_name: &str,
    idle_timeout: std::time::Duration,
) -> Option<reqwest::Response> {
    match tokio::time::timeout(idle_timeout, client.execute(request)).await {
        Ok(Ok(response)) => Some(response),
        Ok(Err(error)) => {
            send_network_error(tx, error).await;
            None
        }
        Err(_) => {
            send_stream_error(
                tx,
                stream_failure(
                    format!(
                        "{provider_name} request timed out after {}s waiting for response headers",
                        idle_timeout.as_secs_f64()
                    ),
                    true,
                ),
            )
            .await;
            None
        }
    }
}

pub(crate) async fn send_stream_error(tx: &mpsc::Sender<StreamEvent>, failure: ProviderFailure) {
    let _ = tx.send(StreamEvent::Error { failure }).await;
}

pub(crate) async fn send_network_error(
    tx: &mpsc::Sender<StreamEvent>,
    error: impl std::fmt::Display,
) {
    send_stream_error(tx, ProviderFailure::retryable(error.to_string(), None)).await;
}

pub(crate) async fn send_http_error(
    tx: &mpsc::Sender<StreamEvent>,
    response: reqwest::Response,
    classify: impl FnOnce(u16, &str, Option<std::time::Duration>) -> ProviderFailure,
) {
    send_http_error_with_timeout(tx, response, classify, STREAM_IDLE_TIMEOUT).await;
}

async fn send_http_error_with_timeout(
    tx: &mpsc::Sender<StreamEvent>,
    response: reqwest::Response,
    classify: impl FnOnce(u16, &str, Option<std::time::Duration>) -> ProviderFailure,
    idle_timeout: std::time::Duration,
) {
    let status = response.status().as_u16();
    let no_retry = response
        .headers()
        .get("x-should-retry")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.trim().eq_ignore_ascii_case("false"));
    let retry_after = retry_after_from_headers(response.headers());
    let body = match tokio::time::timeout(idle_timeout, response.text()).await {
        Ok(body) => body.unwrap_or_default(),
        Err(_) => format!(
            "provider error response body timed out after {}s",
            idle_timeout.as_secs_f64()
        ),
    };
    let mut failure = classify(status, &body, retry_after);
    // Retry-After can describe a quota reset, even when replay is explicitly refused.
    if no_retry && !failure.is_context_overflow() {
        let diagnostic = if status == 429 && quota_exceeded(&body) {
            FailureDiagnostic::QuotaExceeded
        } else {
            failure.diagnostic
        };
        failure = ProviderFailure::fatal(failure.message, None);
        failure.diagnostic = diagnostic;
    }
    send_stream_error(tx, failure).await;
}

fn quota_exceeded(body: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(body).is_ok_and(|value| {
        matches!(
            value.pointer("/error/code").and_then(|code| code.as_str()),
            Some("token_limit_reached" | "insufficient_quota")
        )
    })
}

pub(crate) fn provider_response_failure(
    status: u16,
    body: &str,
    retry_after: Option<std::time::Duration>,
) -> ProviderFailure {
    classify_provider_http_failure(status, body, retry_after)
}

pub(crate) fn stream_failure(message: impl Into<String>, retryable_hint: bool) -> ProviderFailure {
    classify_provider_stream_failure(message, retryable_hint, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

    async fn http_error(status: u16, directive: &str, body: &str) -> ProviderFailure {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let reply = format!(
            "HTTP/1.1 {status} Error\r\n{directive}Retry-After: 3600\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let server = async {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = BufReader::new(&mut socket).lines();
            while let Some(header) = request.next_line().await.unwrap() {
                if header.is_empty() {
                    break;
                }
            }
            socket.write_all(reply.as_bytes()).await.unwrap();
        };
        let (_, response) = tokio::join!(server, client_for(&url).get(&url).send());
        let (tx, mut rx) = mpsc::channel(1);
        send_http_error(&tx, response.unwrap(), provider_response_failure).await;
        let Some(StreamEvent::Error { failure }) = rx.recv().await else {
            panic!("expected provider error");
        };
        failure
    }

    #[tokio::test]
    async fn explicit_no_retry_overrides_delay_and_preserves_safe_diagnostics() {
        let deny = "X-Should-Retry: False\r\n";
        let quota = http_error(
            429,
            deny,
            r#"{"error":{"code":"token_limit_reached","message":"secret"}}"#,
        )
        .await;
        assert!(!quota.is_retryable());
        assert_eq!(quota.retry_after(), None);
        assert_eq!(quota.diagnostic, FailureDiagnostic::QuotaExceeded);

        let other = http_error(429, deny, r#"{"error":{"message":"token_limit_reached"}}"#).await;
        assert!(!other.is_retryable());
        assert_eq!(
            other.diagnostic,
            FailureDiagnostic::ProviderHttp { status: 429 }
        );
        assert!(!http_error(502, deny, "bad gateway").await.is_retryable());
        assert!(
            http_error(400, deny, "context length exceeded")
                .await
                .is_context_overflow()
        );
    }

    #[tokio::test]
    async fn ordinary_limits_and_loading_still_wait() {
        for directive in ["", "x-should-retry: true\r\n"] {
            let limit = http_error(429, directive, "slow down").await;
            assert!(limit.is_retryable());
            assert_eq!(limit.retry_after(), Some(Duration::from_secs(3600)));
            let loading = http_error(503, directive, "model is loading").await;
            assert!(loading.is_retryable());
            assert!(loading.is_model_loading());
        }
    }

    #[test]
    fn only_hosts_on_this_machine_skip_the_proxy() {
        for url in [
            "http://127.0.0.1:8080/v1",
            "http://127.5.6.7/v1",
            "http://localhost:11434/v1",
            "http://LocalHost:1234",
            "http://studio.localhost/v1",
            "http://[::1]:8000/v1",
            " http://127.0.0.1:8080/v1 ",
        ] {
            assert!(is_loopback_url(url), "{url}");
        }
        for url in [
            "https://api.openai.com/v1",
            "http://10.0.0.5:8080/v1",
            "http://192.168.1.20/v1",
            "http://localhost.example.com/v1",
            "http://[::ffff:8.8.8.8]/v1",
            "not a url",
            "",
        ] {
            assert!(!is_loopback_url(url), "{url}");
        }
    }
}
