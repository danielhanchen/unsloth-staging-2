// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

use std::sync::Arc;

use mimir_provider::ProviderCacheHintPolicy;
use mimir_provider::registry::{
    ApiFormat, AuthRequirement, AuthStore, CredentialKind, ProviderRegistry, ProviderSpec,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

#[tokio::test]
async fn a_loopback_provider_is_reached_with_a_proxy_set_and_no_proxy_unset() {
    let dead_proxy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let proxy = format!("http://{}", dead_proxy.local_addr().unwrap());
    drop(dead_proxy);
    // SAFETY: this binary has one test and sets the variables before any client exists.
    unsafe {
        for key in ["HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"] {
            std::env::set_var(key, &proxy);
        }
        for key in ["NO_PROXY", "no_proxy"] {
            std::env::remove_var(key);
        }
    }

    let server = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}/v1", server.local_addr().unwrap());
    tokio::spawn(async move {
        let (mut stream, _) = server.accept().await.unwrap();
        let mut request = Vec::new();
        let mut buf = [0; 1024];
        while !request.windows(4).any(|w| w == b"\r\n\r\n") {
            let read = stream.read(&mut buf).await.unwrap();
            if read == 0 {
                return;
            }
            request.extend_from_slice(&buf[..read]);
        }
        let body = r#"{"data":[{"id":"local-model"}]}"#;
        let response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(response.as_bytes()).await.unwrap();
    });

    let provider = ProviderSpec {
        id: "my-local".into(),
        name: "My local server".into(),
        base_url,
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::None,
        env_keys: Vec::new(),
        headers: Vec::new(),
        cache_hints: ProviderCacheHintPolicy::disabled(),
        cache_hints_configured: false,
        default_model: String::new(),
        models: Arc::new(Vec::new()),
    };
    let listing =
        ProviderRegistry::build_provider_for_listing(&provider, &AuthStore::no_credentials())
            .unwrap();
    let models = tokio::time::timeout(std::time::Duration::from_secs(20), listing.list_models())
        .await
        .expect("listing timed out")
        .expect("the loopback server is reached directly");
    assert_eq!(
        models.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
        ["local-model"]
    );
}
