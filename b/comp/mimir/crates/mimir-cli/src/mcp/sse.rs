// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{collections::HashMap, fmt, future::ready, time::Duration};

use futures::StreamExt;
use reqwest::header::{ACCEPT, HeaderMap, HeaderName, HeaderValue};
use rmcp::{
    RoleClient,
    service::{RxJsonRpcMessage, TxJsonRpcMessage},
    transport::Transport,
};
use sse_stream::{Sse, SseStream};
use tokio::sync::{mpsc, oneshot, watch};
use tokio_util::sync::CancellationToken;
use url::Url;

const MAX_RECONNECTS: usize = 2;
const RECONNECT_DELAY: Duration = Duration::from_millis(250);
const MAX_ENDPOINT_BYTES: usize = 16 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct LegacySseError(&'static str);

impl fmt::Display for LegacySseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}

impl std::error::Error for LegacySseError {}

pub(super) struct LegacySseTransport {
    client: reqwest::Client,
    headers: HeaderMap,
    endpoint: watch::Receiver<Option<Url>>,
    incoming: mpsc::Receiver<RxJsonRpcMessage<RoleClient>>,
    cancel: CancellationToken,
}

impl LegacySseTransport {
    pub(super) async fn connect(
        event_url: &str,
        headers: HashMap<HeaderName, HeaderValue>,
        lifetime: CancellationToken,
    ) -> Result<Self, LegacySseError> {
        let event_url = validated_url(event_url)?;
        let headers = header_map(headers);
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|_| LegacySseError("could not construct legacy SSE client"))?;
        let (endpoint_tx, endpoint) = watch::channel(None);
        let (incoming_tx, incoming) = mpsc::channel(64);
        let (ready_tx, ready_rx) = oneshot::channel();

        tokio::spawn(run_event_stream(
            client.clone(),
            event_url,
            headers.clone(),
            endpoint_tx,
            incoming_tx,
            lifetime.clone(),
            ready_tx,
        ));

        match ready_rx.await {
            Ok(result) => result?,
            Err(_) => {
                return Err(LegacySseError(
                    "legacy SSE event stream closed before setup",
                ));
            }
        }

        Ok(Self {
            client,
            headers,
            endpoint,
            incoming,
            cancel: lifetime,
        })
    }
}

impl Transport<RoleClient> for LegacySseTransport {
    type Error = LegacySseError;

    fn send(
        &mut self,
        item: TxJsonRpcMessage<RoleClient>,
    ) -> impl Future<Output = Result<(), Self::Error>> + Send + 'static {
        let client = self.client.clone();
        let headers = self.headers.clone();
        let endpoint = self.endpoint.borrow().clone();
        async move {
            let endpoint = endpoint.ok_or(LegacySseError("legacy SSE endpoint is unavailable"))?;
            let response = client
                .post(endpoint)
                .headers(headers)
                .json(&item)
                .send()
                .await
                .map_err(|_| LegacySseError("legacy SSE message request failed"))?;
            if !response.status().is_success() {
                return Err(LegacySseError("legacy SSE message request was rejected"));
            }
            Ok(())
        }
    }

    async fn receive(&mut self) -> Option<RxJsonRpcMessage<RoleClient>> {
        self.incoming.recv().await
    }

    fn close(&mut self) -> impl Future<Output = Result<(), Self::Error>> + Send {
        self.cancel.cancel();
        ready(Ok(()))
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_event_stream(
    client: reqwest::Client,
    event_url: Url,
    headers: HeaderMap,
    endpoint: watch::Sender<Option<Url>>,
    incoming: mpsc::Sender<RxJsonRpcMessage<RoleClient>>,
    cancel: CancellationToken,
    ready: oneshot::Sender<Result<(), LegacySseError>>,
) {
    let mut ready = Some(ready);
    let mut last_event_id = None;

    for attempt in 0..=MAX_RECONNECTS {
        let result = consume_connection(
            &client,
            &event_url,
            &headers,
            &endpoint,
            &incoming,
            &cancel,
            &mut ready,
            &mut last_event_id,
        )
        .await;
        if cancel.is_cancelled() || incoming.is_closed() {
            return;
        }
        if attempt == MAX_RECONNECTS {
            if let Some(ready) = ready.take() {
                let _ = ready.send(Err(result.unwrap_err_or_closed()));
            }
            return;
        }
        tokio::select! {
            () = cancel.cancelled() => return,
            () = tokio::time::sleep(RECONNECT_DELAY) => {}
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "the orchestration boundary names each service, policy input, and lifecycle authority explicitly"
)]
async fn consume_connection(
    client: &reqwest::Client,
    event_url: &Url,
    headers: &HeaderMap,
    endpoint: &watch::Sender<Option<Url>>,
    incoming: &mpsc::Sender<RxJsonRpcMessage<RoleClient>>,
    cancel: &CancellationToken,
    ready: &mut Option<oneshot::Sender<Result<(), LegacySseError>>>,
    last_event_id: &mut Option<String>,
) -> Result<(), LegacySseError> {
    let mut request = client
        .get(event_url.clone())
        .headers(headers.clone())
        .header(ACCEPT, "text/event-stream");
    if let Some(id) = last_event_id.as_deref() {
        request = request.header("last-event-id", id);
    }
    let response = tokio::select! {
        () = cancel.cancelled() => return Ok(()),
        response = request.send() => response
            .map_err(|_| LegacySseError("legacy SSE event request failed"))?,
    };
    if !response.status().is_success() {
        return Err(LegacySseError("legacy SSE event request was rejected"));
    }

    let stream = SseStream::from_bytes_stream(response.bytes_stream());
    tokio::pin!(stream);
    loop {
        let event = tokio::select! {
            () = cancel.cancelled() => return Ok(()),
            event = stream.next() => event,
        };
        let Some(event) = event else {
            return Err(LegacySseError("legacy SSE event stream ended"));
        };
        let event = event.map_err(|_| LegacySseError("legacy SSE event stream was malformed"))?;
        if let Some(id) = &event.id {
            *last_event_id = Some(id.clone());
        }
        handle_event(event_url, endpoint, incoming, ready, event).await?;
    }
}

async fn handle_event(
    event_url: &Url,
    endpoint: &watch::Sender<Option<Url>>,
    incoming: &mpsc::Sender<RxJsonRpcMessage<RoleClient>>,
    ready: &mut Option<oneshot::Sender<Result<(), LegacySseError>>>,
    event: Sse,
) -> Result<(), LegacySseError> {
    match event.event.as_deref() {
        Some("endpoint") => {
            let data = event
                .data
                .as_deref()
                .ok_or(LegacySseError("legacy SSE endpoint event has no data"))?;
            let resolved = resolve_endpoint(event_url, data)?;
            endpoint
                .send(Some(resolved))
                .map_err(|_| LegacySseError("legacy SSE transport is closed"))?;
            if let Some(ready) = ready.take() {
                let _ = ready.send(Ok(()));
            }
        }
        None | Some("" | "message") => {
            let Some(data) = event.data else {
                return Ok(());
            };
            let message = serde_json::from_str(&data)
                .map_err(|_| LegacySseError("legacy SSE message was malformed"))?;
            incoming
                .send(message)
                .await
                .map_err(|_| LegacySseError("legacy SSE transport is closed"))?;
        }
        _ => {}
    }
    Ok(())
}

fn validated_url(value: &str) -> Result<Url, LegacySseError> {
    let url = Url::parse(value).map_err(|_| LegacySseError("legacy SSE URL is invalid"))?;
    if !matches!(url.scheme(), "http" | "https")
        || !url.has_host()
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return Err(LegacySseError(
            "legacy SSE URL must be credential-free HTTP(S)",
        ));
    }
    Ok(url)
}

fn resolve_endpoint(event_url: &Url, value: &str) -> Result<Url, LegacySseError> {
    let value = value.trim();
    if value.is_empty() || value.len() > MAX_ENDPOINT_BYTES {
        return Err(LegacySseError("legacy SSE endpoint is invalid"));
    }
    let endpoint = event_url
        .join(value)
        .map_err(|_| LegacySseError("legacy SSE endpoint is invalid"))?;
    if !endpoint.username().is_empty()
        || endpoint.password().is_some()
        || !same_origin(event_url, &endpoint)
    {
        return Err(LegacySseError(
            "legacy SSE endpoint must use the configured origin",
        ));
    }
    Ok(endpoint)
}

fn same_origin(left: &Url, right: &Url) -> bool {
    left.scheme() == right.scheme()
        && left.host_str() == right.host_str()
        && left.port_or_known_default() == right.port_or_known_default()
}

fn header_map(headers: HashMap<HeaderName, HeaderValue>) -> HeaderMap {
    headers.into_iter().collect()
}

trait ConnectionResultExt {
    fn unwrap_err_or_closed(self) -> LegacySseError;
}

impl ConnectionResultExt for Result<(), LegacySseError> {
    fn unwrap_err_or_closed(self) -> LegacySseError {
        match self {
            Ok(()) => LegacySseError("legacy SSE event stream closed before setup"),
            Err(error) => error,
        }
    }
}
