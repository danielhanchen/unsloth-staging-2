// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Binds RMCP's HTTP work to the connection lifetime: its worker ignores cancellation during the initial POST.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, OnceLock},
};

use futures::{StreamExt, stream::BoxStream};
use reqwest::header::{HeaderName, HeaderValue};
use rmcp::{
    model::ClientJsonRpcMessage,
    transport::streamable_http_client::{
        StreamableHttpClient, StreamableHttpError, StreamableHttpPostResponse,
    },
};
use tokio_util::sync::CancellationToken;

type Error = StreamableHttpError<reqwest::Error>;

#[derive(Clone)]
pub(super) struct OwnedHttpClient {
    client: reqwest::Client,
    cancel: CancellationToken,
    cleanup: Arc<SessionCleanup>,
}

#[derive(Default)]
struct SessionCleanup {
    session: Mutex<Option<SessionRequest>>,
    completed: OnceLock<tokio::sync::watch::Receiver<Option<Result<(), String>>>>,
}

#[derive(Clone)]
struct SessionRequest {
    uri: Arc<str>,
    id: Arc<str>,
    auth: Option<String>,
    headers: HashMap<HeaderName, HeaderValue>,
}

impl OwnedHttpClient {
    pub(super) fn new(cancel: CancellationToken) -> Result<Self, String> {
        // Match RMCP: never forward credentials to redirects or keep idle connections after an owner closes.
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .pool_max_idle_per_host(0)
            .build()
            .map_err(|_| "could not construct MCP HTTP client".to_string())?;
        Ok(Self {
            client,
            cancel,
            cleanup: Arc::default(),
        })
    }

    pub(super) async fn cleanup(&self) -> Result<(), String> {
        let session = super::lock(&self.cleanup.session).clone();
        let Some(session) = session else {
            return Ok(());
        };
        // A cancelled waiter must not abandon or repeat the DELETE.
        let completed = self.cleanup.completed.get_or_init(|| {
            let (sender, receiver) = tokio::sync::watch::channel(None);
            let client = self.client.clone();
            tokio::spawn(async move {
                let result = tokio::time::timeout(
                    super::SHUTDOWN_TIMEOUT,
                    client.delete_session(session.uri, session.id, session.auth, session.headers),
                )
                .await;
                let result = match result {
                    Ok(
                        Ok(())
                        | Err(Error::ServerDoesNotSupportDeleteSession | Error::SessionExpired),
                    ) => Ok(()),
                    _ => Err("MCP HTTP session cleanup failed or timed out".into()),
                };
                sender.send_replace(Some(result));
            });
            receiver
        });
        completed
            .clone()
            .wait_for(Option::is_some)
            .await
            .map_err(|_| "MCP HTTP cleanup completion was lost".to_string())?
            .as_ref()
            .expect("completed HTTP cleanup")
            .clone()
    }

    fn remember(
        &self,
        uri: Arc<str>,
        id: Arc<str>,
        auth: Option<String>,
        headers: HashMap<HeaderName, HeaderValue>,
    ) {
        *super::lock(&self.cleanup.session) = Some(SessionRequest {
            uri,
            id,
            auth,
            headers,
        });
    }
}

impl StreamableHttpClient for OwnedHttpClient {
    type Error = reqwest::Error;

    async fn post_message(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<StreamableHttpPostResponse, Error> {
        if let Some(id) = &session_id {
            // Includes the negotiated protocol-version header before the initialized notification can hang or fail.
            self.remember(
                uri.clone(),
                id.clone(),
                auth_header.clone(),
                custom_headers.clone(),
            );
        }
        let saved = (uri.clone(), auth_header.clone(), custom_headers.clone());

        let response = tokio::select! {
            biased;
            () = self.cancel.cancelled() => return Err(Error::TransportChannelClosed),
            result = self.client.post_message(uri, message, session_id, auth_header, custom_headers) => result.map_err(redact)?,
        };
        if let StreamableHttpPostResponse::Json(_, Some(id))
        | StreamableHttpPostResponse::Sse(_, Some(id)) = &response
        {
            self.remember(saved.0, id.clone().into(), saved.1, saved.2);
        }

        Ok(match response {
            StreamableHttpPostResponse::Sse(stream, session) => StreamableHttpPostResponse::Sse(
                stream
                    .take_until(self.cancel.clone().cancelled_owned())
                    .boxed(),
                session,
            ),
            response => response,
        })
    }

    async fn get_stream(
        &self,
        uri: Arc<str>,
        session_id: Arc<str>,
        last_event_id: Option<String>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<BoxStream<'static, Result<sse_stream::Sse, sse_stream::Error>>, Error> {
        let stream = tokio::select! {
            biased;
            () = self.cancel.cancelled() => return Err(Error::TransportChannelClosed),
            result = self.client.get_stream(uri, session_id, last_event_id, auth_header, custom_headers) => result.map_err(redact)?,
        };
        Ok(stream
            .take_until(self.cancel.clone().cancelled_owned())
            .boxed())
    }

    async fn delete_session(
        &self,
        uri: Arc<str>,
        session_id: Arc<str>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<(), Error> {
        self.remember(uri, session_id, auth_header, custom_headers);
        self.cleanup()
            .await
            .map_err(|error| Error::UnexpectedServerResponse(error.into()))
    }
}

fn redact(error: Error) -> Error {
    // RMCP's worker can log errors, so drop peer text and request URLs.
    match error {
        Error::SessionExpired
        | Error::ServerDoesNotSupportSse
        | Error::ServerDoesNotSupportDeleteSession
        | Error::TransportChannelClosed => error,
        _ => Error::UnexpectedServerResponse(
            "HTTP transport error (endpoint and headers redacted)".into(),
        ),
    }
}
