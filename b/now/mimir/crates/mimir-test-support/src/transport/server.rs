// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::HashMap,
    convert::Infallible,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};

use bytes::Bytes;
use futures::{SinkExt, StreamExt, stream};
use http_body_util::{BodyExt, Full, StreamBody, combinators::UnsyncBoxBody};
use hyper::{Request, Response, StatusCode, body::Frame, body::Incoming, service::service_fn};
use hyper_util::rt::TokioIo;
use tokio::{
    net::TcpListener,
    sync::{mpsc, watch},
    task::{JoinHandle, JoinSet},
};
use tokio_tungstenite::{
    WebSocketStream, connect_async,
    tungstenite::{
        Error as WsError, Message,
        client::IntoClientRequest,
        error::ProtocolError,
        handshake::derive_accept_key,
        protocol::{CloseFrame, Role, frame::coding::CloseCode},
    },
};

use super::cassette::{
    Cassette, Direction, Interaction, Normalizer, Outcome, RecordedBody, RecordedClose,
    RecordedHeader, RecordedRequest, RecordedResponse, Transport, TransportOptions, WsDisconnect,
    WsEvent, WsMessage, body_bytes, decode_body, lane_keys, manifests, recorded_body,
    relevant_headers, response_headers, response_ids, scrub_query, scrub_upstream_url,
};
use super::{Result, TransportError};

type BoxError = Box<dyn std::error::Error + Send + Sync>;
type HttpBody = UnsyncBoxBody<Bytes, BoxError>;

const TRANSPORT_MOUNT: &str = "/__mimir_transport";
const SETTLEMENT_TIMEOUT: Duration = Duration::from_secs(5);

fn ensure_tls_crypto_provider() -> Result<()> {
    if rustls::crypto::CryptoProvider::get_default().is_none() {
        let _ = rustls::crypto::ring::default_provider().install_default();
    }
    if rustls::crypto::CryptoProvider::get_default().is_some() {
        Ok(())
    } else {
        Err(TransportError::Configuration(
            "failed to install the rustls ring crypto provider".into(),
        ))
    }
}

/// Live upstream proxy which writes a scrubbed candidate cassette only from [`Self::finish`].
pub struct RecordingServer {
    server: Server,
    path: PathBuf,
}

pub struct ReplayServer {
    server: Option<Server>,
    finish_completed: bool,
}

struct Server {
    address: SocketAddr,
    state: Arc<State>,
    shutdown: watch::Sender<bool>,
    listener: JoinHandle<()>,
}

struct State {
    mode: Mode,
    options: TransportOptions,
    normalizer: Mutex<Normalizer>,
    lanes: Mutex<LaneRegistry>,
    tasks: Tasks,
    errors: Mutex<Vec<String>>,
}

enum Mode {
    Record {
        upstream: String,
        recorded_upstream: String,
        client: reqwest::Client,
        interactions: Mutex<Vec<Interaction>>,
        sequences: Mutex<HashMap<String, usize>>,
    },
    Replay {
        cassette: Cassette,
        consumed: Mutex<Vec<bool>>,
    },
}

#[derive(Default)]
struct LaneRegistry {
    values: HashMap<String, std::collections::HashSet<String>>,
    next: usize,
}

impl LaneRegistry {
    fn bound(&self, keys: &[String]) -> Result<Option<String>> {
        let mut candidates = None::<std::collections::HashSet<String>>;
        for lanes in keys.iter().filter_map(|key| self.values.get(key)) {
            if let Some(candidates) = &mut candidates {
                candidates.retain(|lane| lanes.contains(lane));
            } else {
                candidates = Some(lanes.clone());
            }
        }
        let Some(candidates) = candidates else {
            return Ok(None);
        };
        if candidates.len() != 1 {
            return Err(TransportError::Verification(
                "wire identities resolve to conflicting or ambiguous conversation lanes".into(),
            ));
        }
        Ok(candidates.into_iter().next())
    }
}

struct Tasks {
    // None closes descendant admission as well as the listener's admission.
    owned: Mutex<Option<JoinSet<()>>>,
}

impl RecordingServer {
    /// # Errors
    ///
    /// Returns an error for an invalid upstream, normalization policy, HTTP client, or loopback listener.
    pub async fn start(
        upstream: impl Into<String>,
        path: impl Into<PathBuf>,
        options: TransportOptions,
    ) -> Result<Self> {
        let upstream = upstream.into().trim_end_matches('/').to_string();
        let recorded_upstream = scrub_upstream_url(&upstream, &options)?;
        if !upstream.starts_with("http://") && !upstream.starts_with("https://") {
            return Err(TransportError::Configuration(
                "upstream must be an http(s) URL".into(),
            ));
        }

        if upstream.starts_with("https://") {
            ensure_tls_crypto_provider()?;
        }
        let normalizer = Normalizer::new(&options.normalization_rules)?;
        let state = Arc::new(State {
            mode: Mode::Record {
                upstream,
                recorded_upstream,
                client: reqwest::Client::builder()
                    .no_gzip()
                    .no_brotli()
                    .no_deflate()
                    .no_zstd()
                    .build()
                    .map_err(TransportError::Upstream)?,
                interactions: Mutex::new(Vec::new()),
                sequences: Mutex::new(HashMap::new()),
            },
            options,
            normalizer: Mutex::new(normalizer),
            lanes: Mutex::new(LaneRegistry::default()),
            tasks: Tasks::default(),
            errors: Mutex::new(Vec::new()),
        });
        Ok(Self {
            server: Server::start(state).await?,
            path: path.into(),
        })
    }

    #[must_use]
    pub fn endpoint(&self) -> String {
        self.server.endpoint()
    }

    /// Stops admission, awaits all work, scrubs, validates, and atomically writes the candidate.
    ///
    /// # Panics
    ///
    /// Panics only if an internal mutex was previously poisoned by a panic.
    ///
    /// # Errors
    ///
    /// Returns an error when admitted work fails to settle or sanitize, or when the candidate cannot be serialized and atomically written.
    pub async fn finish(self) -> Result<()> {
        let state = self.server.stop().await?;
        let Mode::Record {
            recorded_upstream,
            interactions,
            ..
        } = &state.mode
        else {
            unreachable!("recording server has recording state")
        };
        state.check_errors()?;
        let mut interactions = interactions
            .lock()
            .expect("recorded interactions lock should not be poisoned")
            .clone();
        interactions.sort_by(|left, right| {
            left.lane
                .cmp(&right.lane)
                .then(left.sequence.cmp(&right.sequence))
        });
        let cassette = Cassette {
            version: super::cassette::CASSETTE_VERSION,
            upstream: recorded_upstream.clone(),
            normalization: manifests(&state.options),
            interactions,
        };
        let bytes = serde_json::to_vec_pretty(&cassette).map_err(TransportError::Serialize)?;
        if let Some(parent) = self.path.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(TransportError::Io)?;
        }
        let temporary = self.path.with_extension("candidate.tmp");
        tokio::fs::write(&temporary, bytes)
            .await
            .map_err(TransportError::Io)?;
        tokio::fs::rename(&temporary, &self.path)
            .await
            .map_err(TransportError::Io)
    }
}

impl ReplayServer {
    /// # Errors
    ///
    /// Returns an error when the cassette cannot be read, decoded, validated, or served from a loopback listener.
    pub async fn start(path: impl AsRef<Path>, options: TransportOptions) -> Result<Self> {
        let bytes = tokio::fs::read(path.as_ref())
            .await
            .map_err(TransportError::Io)?;
        let cassette: Cassette =
            serde_json::from_slice(&bytes).map_err(TransportError::Serialize)?;
        if cassette.version != super::cassette::CASSETTE_VERSION {
            return Err(TransportError::Cassette(format!(
                "unsupported cassette version {}; expected {}",
                cassette.version,
                super::cassette::CASSETTE_VERSION
            )));
        }
        let expected_rules = manifests(&options);
        if cassette.normalization.len() != expected_rules.len()
            || cassette
                .normalization
                .iter()
                .zip(&expected_rules)
                .any(|(actual, expected)| {
                    actual.name != expected.name
                        || actual.pattern != expected.pattern
                        || actual.replacement != expected.replacement
                })
        {
            return Err(TransportError::Configuration(
                "replay normalization rules differ from the cassette manifest".into(),
            ));
        }

        if let Some(interaction) = cassette.interactions.iter().find(|interaction| {
            if interaction.transport != Transport::WebSocket
                || interaction.response.status != StatusCode::SWITCHING_PROTOCOLS.as_u16()
            {
                return false;
            }
            let events = &interaction.response.websocket;
            !events
                .last()
                .is_some_and(|event| is_ws_terminal(&event.message))
                || events
                    .iter()
                    .take(events.len().saturating_sub(1))
                    .any(|event| is_ws_terminal(&event.message))
        }) {
            return Err(TransportError::Cassette(format!(
                "websocket interaction {}#{} must end at exactly one close or disconnect boundary",
                interaction.lane, interaction.sequence
            )));
        }
        let consumed = vec![false; cassette.interactions.len()];
        let normalizer = Normalizer::new(&options.normalization_rules)?;
        let state = Arc::new(State {
            mode: Mode::Replay {
                cassette,
                consumed: Mutex::new(consumed),
            },
            options,
            normalizer: Mutex::new(normalizer),
            lanes: Mutex::new(LaneRegistry::default()),
            tasks: Tasks::default(),
            errors: Mutex::new(Vec::new()),
        });
        Ok(Self {
            server: Some(Server::start(state).await?),
            finish_completed: false,
        })
    }

    /// # Panics
    ///
    /// Panics only if called during finalization, which requires exclusive ownership.
    #[must_use]
    pub fn endpoint(&self) -> String {
        self.server
            .as_ref()
            .expect("replay server exists before finish")
            .endpoint()
    }

    /// Stops admission and fails on mismatch, early drop, or unused tape.
    ///
    /// # Panics
    ///
    /// Panics only if an internal mutex was previously poisoned by a panic.
    ///
    /// # Errors
    ///
    /// Returns an error for a mismatch, early drop, task failure, extra request, or unconsumed interaction.
    pub async fn finish(mut self) -> Result<()> {
        let server = self
            .server
            .take()
            .expect("replay server exists before finish");
        let result = server.stop().await;
        // Cancellation must leave the drop guard armed; a terminal error must disarm it to avoid a second panic.
        self.finish_completed = true;
        let state = result?;
        let mut failures = state
            .errors
            .lock()
            .expect("transport error lock should not be poisoned")
            .clone();
        let Mode::Replay { cassette, consumed } = &state.mode else {
            unreachable!("replay server has replay state")
        };
        let consumed = consumed
            .lock()
            .expect("replay consumption lock should not be poisoned");
        let labels = consumed
            .iter()
            .enumerate()
            .filter_map(|(index, used)| (!used).then_some(index))
            .map(|index| {
                let interaction = &cassette.interactions[index];
                format!(
                    "{}#{} {} {}",
                    interaction.lane,
                    interaction.sequence,
                    interaction.request.method,
                    interaction.request.endpoint
                )
            })
            .collect::<Vec<_>>();
        if !labels.is_empty() {
            failures.push(format!(
                "unconsumed cassette interactions: {}",
                labels.join(", ")
            ));
        }
        if failures.is_empty() {
            Ok(())
        } else {
            Err(TransportError::Verification(failures.join("\n")))
        }
    }
}

impl Drop for ReplayServer {
    fn drop(&mut self) {
        if self.finish_completed || std::thread::panicking() {
            return;
        }
        if let Some(server) = &self.server {
            let _ = server.shutdown.send(true);
        }
        panic!(
            "ReplayServer dropped without awaiting finish(); cassette consumption was not verified"
        );
    }
}

impl Server {
    async fn start(state: Arc<State>) -> Result<Self> {
        let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .await
            .map_err(TransportError::Io)?;
        let address = listener.local_addr().map_err(TransportError::Io)?;
        let (shutdown, mut shutdown_rx) = watch::channel(false);
        let listener_state = Arc::clone(&state);
        let listener_task = tokio::spawn(async move {
            loop {
                tokio::select! {
                    changed = shutdown_rx.changed() => {
                        if changed.is_err() || *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    accepted = listener.accept() => {
                        match accepted {
                            Ok((stream, _)) => {
                                let state = Arc::clone(&listener_state);
                                let error_state = Arc::clone(&listener_state);
                                let mut connection_shutdown = shutdown_rx.clone();
                                listener_state.tasks.spawn(async move {
                                    let service = service_fn(move |request| {
                                        let state = Arc::clone(&state);
                                        async move { Ok::<_, Infallible>(state.handle(request).await) }
                                    });
                                    let connection = hyper::server::conn::http1::Builder::new()
                                        .serve_connection(TokioIo::new(stream), service)
                                        .with_upgrades();
                                    tokio::pin!(connection);
                                    tokio::select! {
                                        result = &mut connection => {
                                            if let Err(error) = result
                                                && !error.is_incomplete_message()
                                            {
                                                error_state.record_error(format!("loopback connection failed: {error}"));
                                            }
                                        }
                                        () = wait_for_shutdown(&mut connection_shutdown) => {
                                            connection.as_mut().graceful_shutdown();
                                            // A client that stopped reading after its terminal event is not an error.
                                            if let Err(error) = connection.await
                                                && !error.is_incomplete_message()
                                            {
                                                error_state.record_error(format!("loopback connection shutdown failed: {error}"));
                                            }
                                        }
                                    }
                                });
                            }
                            Err(error) => {
                                listener_state.record_error(format!("listener accept failed: {error}"));
                                break;
                            }
                        }
                    }
                }
            }
        });
        Ok(Self {
            address,
            state,
            shutdown,
            listener: listener_task,
        })
    }

    fn endpoint(&self) -> String {
        format!("http://{}{TRANSPORT_MOUNT}", self.address)
    }

    async fn stop(mut self) -> Result<Arc<State>> {
        let _ = self.shutdown.send(true);
        if let Err(error) = (&mut self.listener).await {
            self.state.tasks.abort_and_wait().await;
            return Err(TransportError::Join(error));
        }
        self.state.tasks.settle().await?;
        Ok(Arc::clone(&self.state))
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        // A dropped finish cannot await, but must not detach the listener or leave an Arc cycle.
        let _ = self.shutdown.send(true);
        self.listener.abort();
        drop(self.state.tasks.close());
    }
}

impl State {
    async fn handle(self: Arc<Self>, mut request: Request<Incoming>) -> Response<HttpBody> {
        let Some(uri) = unmount_transport_uri(request.uri()) else {
            return response_with(
                StatusCode::NOT_FOUND,
                http::HeaderMap::new(),
                full_body(Bytes::new()),
            );
        };
        *request.uri_mut() = uri;
        let is_websocket = is_websocket_upgrade(&request);
        let result = if is_websocket {
            self.clone().handle_websocket(request).await
        } else {
            self.clone().handle_http(request).await
        };
        match result {
            Ok(response) => response,
            Err(error) => {
                let message = error.to_string();
                self.record_error(message.clone());
                response_with(
                    StatusCode::BAD_GATEWAY,
                    http::HeaderMap::new(),
                    full_body(message),
                )
            }
        }
    }

    async fn handle_http(
        self: Arc<Self>,
        request: Request<Incoming>,
    ) -> Result<Response<HttpBody>> {
        let (parts, body) = request.into_parts();
        let body = body
            .collect()
            .await
            .map_err(|error| TransportError::Protocol(error.to_string()))?
            .to_bytes()
            .to_vec();
        let encoding = content_encoding(&parts.headers);
        match &self.mode {
            Mode::Record {
                upstream, client, ..
            } => {
                let recording: Result<(String, usize, RecordedRequest)> = (|| {
                    let decoded = decode_body(&body, encoding.as_deref())?;
                    let lane =
                        self.record_lane(&parts.method, &parts.uri, &parts.headers, &decoded)?;
                    let recorded_request = self.recorded_request(
                        &parts.method,
                        &parts.uri,
                        &parts.headers,
                        &decoded,
                        encoding.as_deref(),
                        &lane,
                    )?;
                    let sequence = self.reserve_sequence(&lane);
                    Ok((lane, sequence, recorded_request))
                })();
                let url = upstream_url(upstream, &parts.uri);
                let mut builder = client.request(parts.method.clone(), url);
                for (name, value) in &parts.headers {
                    if !is_hop_header(name.as_str())
                        && !name
                            .as_str()
                            .eq_ignore_ascii_case(&self.options.lane_header)
                    {
                        builder = builder.header(name, value);
                    }
                }
                let upstream_response = builder
                    .body(body)
                    .send()
                    .await
                    .map_err(TransportError::Upstream)?;
                match recording {
                    Ok((lane, sequence, recorded_request)) => Ok(self.streaming_record_response(
                        upstream_response,
                        lane,
                        sequence,
                        recorded_request,
                        Transport::Http,
                        Vec::new(),
                    )),
                    Err(error) => {
                        self.record_error(error.to_string());
                        Ok(self.streaming_unrecorded_response(upstream_response))
                    }
                }
            }
            Mode::Replay { .. } => {
                let decoded = decode_body(&body, encoding.as_deref())?;
                let (interaction, _) = self.claim_request(
                    &parts.method,
                    &parts.uri,
                    &parts.headers,
                    &decoded,
                    encoding.as_deref(),
                    Transport::Http,
                )?;
                self.replay_http(&interaction)
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the handshake must keep upstream-before-local-upgrade and replay rejection ordering together"
    )]
    async fn handle_websocket(
        self: Arc<Self>,
        mut request: Request<Incoming>,
    ) -> Result<Response<HttpBody>> {
        let (lane, request_record, replay_interaction) = match &self.mode {
            Mode::Record { .. } => {
                let lane =
                    self.record_lane(request.method(), request.uri(), request.headers(), &[])?;
                let request_record = self.recorded_request(
                    request.method(),
                    request.uri(),
                    request.headers(),
                    &[],
                    None,
                    &lane,
                )?;
                (lane, Some(request_record), None)
            }
            Mode::Replay { .. } => {
                let (interaction, lane) = self.claim_request(
                    request.method(),
                    request.uri(),
                    request.headers(),
                    &[],
                    None,
                    Transport::WebSocket,
                )?;
                (lane, None, Some(interaction))
            }
        };
        match &self.mode {
            Mode::Record { upstream, .. } => {
                let sequence = self.reserve_sequence(&lane);
                let ws_url = upstream_ws_url(upstream, request.uri())?;
                let mut upstream_request = ws_url
                    .into_client_request()
                    .map_err(|error| TransportError::Protocol(error.to_string()))?;
                for (name, value) in request.headers() {
                    if !is_hop_header(name.as_str())
                        && !name.as_str().starts_with("sec-websocket-")
                        && !name.as_str().eq_ignore_ascii_case("host")
                        && !name
                            .as_str()
                            .eq_ignore_ascii_case(&self.options.lane_header)
                    {
                        upstream_request.headers_mut().append(name, value.clone());
                    }
                }
                match connect_async(upstream_request).await {
                    Ok((upstream_socket, upstream_response)) => {
                        let status = upstream_response.status();
                        let upstream_headers = upstream_response.headers().clone();
                        let key = request
                            .headers()
                            .get("sec-websocket-key")
                            .ok_or_else(|| {
                                TransportError::Protocol("missing sec-websocket-key".into())
                            })?
                            .as_bytes();
                        let accept = derive_accept_key(key);
                        let on_upgrade = hyper::upgrade::on(&mut request);
                        let response = websocket_switching_response(&accept, &upstream_headers)?;
                        let state = Arc::clone(&self);
                        self.tasks.spawn(async move {
                            let result: Result<()> = async {
                                let upgraded = on_upgrade
                                    .await
                                    .map_err(|error| TransportError::Protocol(error.to_string()))?;
                                let local = WebSocketStream::from_raw_socket(
                                    TokioIo::new(upgraded),
                                    Role::Server,
                                    None,
                                )
                                .await;
                                let events = state
                                    .record_websocket(local, upstream_socket, &lane)
                                    .await?;
                                let response = RecordedResponse {
                                    status: status.as_u16(),
                                    headers: state.recorded_headers(
                                        &upstream_headers,
                                        &lane,
                                        true,
                                    )?,
                                    body: RecordedBody::default(),
                                    outcome: Outcome::Complete,
                                    websocket: events,
                                };
                                state.push_interaction(Interaction {
                                    lane,
                                    sequence,
                                    request: request_record.expect("recording request exists"),
                                    response,
                                    transport: Transport::WebSocket,
                                });
                                Ok(())
                            }
                            .await;
                            if let Err(error) = result {
                                state.record_error(error.to_string());
                            }
                        });
                        Ok(response)
                    }
                    Err(tokio_tungstenite::tungstenite::Error::Http(response)) => {
                        let status = response.status();
                        let headers = response.headers().clone();
                        let raw = response.body().clone().unwrap_or_default();
                        let response = self.completed_recorded_response(
                            status.as_u16(),
                            &headers,
                            std::slice::from_ref(&raw),
                            Outcome::Complete,
                            &lane,
                            Vec::new(),
                        )?;
                        self.push_interaction(Interaction {
                            lane,
                            sequence,
                            request: request_record.expect("recording request exists"),
                            response,
                            transport: Transport::WebSocket,
                        });
                        Ok(response_with(status, headers, full_body(raw)))
                    }
                    Err(error) => Err(TransportError::Protocol(format!(
                        "upstream websocket handshake failed: {error}"
                    ))),
                }
            }
            Mode::Replay { .. } => {
                let interaction = replay_interaction.expect("replay interaction exists");
                if interaction.response.status != StatusCode::SWITCHING_PROTOCOLS.as_u16() {
                    let status = StatusCode::from_u16(interaction.response.status)
                        .map_err(|error| TransportError::Cassette(error.to_string()))?;
                    let chunks = self.restored_response_body(&interaction)?;
                    let bytes = chunks.concat();
                    return Ok(response_with(
                        status,
                        restored_headers(&interaction.response.headers)?,
                        full_body(bytes),
                    ));
                }
                let key = request
                    .headers()
                    .get("sec-websocket-key")
                    .ok_or_else(|| TransportError::Protocol("missing sec-websocket-key".into()))?
                    .as_bytes();
                let accept = derive_accept_key(key);
                let on_upgrade = hyper::upgrade::on(&mut request);
                let response = websocket_switching_response(&accept, &http::HeaderMap::new())?;
                let events = interaction.response.websocket;
                let state = Arc::clone(&self);
                self.tasks.spawn(async move {
                    let result: Result<()> = async {
                        let upgraded = on_upgrade
                            .await
                            .map_err(|error| TransportError::Protocol(error.to_string()))?;
                        let local = WebSocketStream::from_raw_socket(
                            TokioIo::new(upgraded),
                            Role::Server,
                            None,
                        )
                        .await;
                        state.replay_websocket(local, events, &lane).await
                    }
                    .await;
                    if let Err(error) = result {
                        state.record_error(error.to_string());
                    }
                });
                Ok(response)
            }
        }
    }

    fn streaming_record_response(
        self: &Arc<Self>,
        response: reqwest::Response,
        lane: String,
        sequence: usize,
        request: RecordedRequest,
        transport: Transport,
        websocket: Vec<WsEvent>,
    ) -> Response<HttpBody> {
        let status = response.status();
        let headers = response.headers().clone();
        let response_headers_live = headers.clone();
        let (sender, receiver) = mpsc::channel::<std::result::Result<Bytes, BoxError>>(1);
        let state = Arc::clone(self);
        self.tasks.spawn(async move {
            let mut stream = response.bytes_stream();
            let mut chunks = Vec::new();
            let mut outcome = Outcome::Complete;
            let mut response_identity_bound = false;
            let encoding = content_encoding(&headers);
            let sse = encoding.is_none()
                && headers
                    .get(http::header::CONTENT_TYPE)
                    .and_then(|value| value.to_str().ok())
                    .is_some_and(|value| value.starts_with("text/event-stream"));
            let mut identity_event = Vec::new();
            while let Some(next) = stream.next().await {
                match next {
                    Ok(bytes) => {
                        chunks.push(bytes.to_vec());
                        // A provider may continue after a terminal SSE event, so bind the response ID before forwarding it.
                        if !response_identity_bound {
                            let decoded = if sse {
                                identity_event.extend_from_slice(&bytes);
                                let end = identity_event
                                    .windows(2)
                                    .rposition(|pair| pair == b"\n\n")
                                    .map(|offset| offset + 2)
                                    .into_iter()
                                    .chain(
                                        identity_event
                                            .windows(4)
                                            .rposition(|end| end == b"\r\n\r\n")
                                            .map(|offset| offset + 4),
                                    )
                                    .max()
                                    .unwrap_or(0);
                                let complete = identity_event[..end].to_vec();
                                drop(identity_event.drain(..end));
                                Ok(complete)
                            } else {
                                decode_body(&chunks.concat(), encoding.as_deref())
                            };
                            if let Ok(decoded) = decoded {
                                response_identity_bound = state.bind_response_ids(&lane, &decoded);
                            }
                        }
                        if sender.send(Ok(bytes)).await.is_err() {
                            outcome = Outcome::ClientCancelled;
                            break;
                        }
                    }
                    Err(error) => {
                        outcome = Outcome::UpstreamError;
                        let message = format!("upstream body failed: {error}");
                        let _ = sender.send(Err(message.clone().into())).await;
                        state.record_error(message);
                        break;
                    }
                }
            }
            match state.completed_recorded_response(
                status.as_u16(),
                &headers,
                &chunks,
                outcome,
                &lane,
                websocket,
            ) {
                Ok(response) => state.push_interaction(Interaction {
                    lane,
                    sequence,
                    request,
                    response,
                    transport,
                }),
                Err(error) => state.record_error(error.to_string()),
            }
            drop(sender);
        });
        response_with(status, response_headers_live, channel_body(receiver))
    }

    fn streaming_unrecorded_response(
        self: &Arc<Self>,
        response: reqwest::Response,
    ) -> Response<HttpBody> {
        let status = response.status();
        let headers = response.headers().clone();
        let (sender, receiver) = mpsc::channel::<std::result::Result<Bytes, BoxError>>(1);
        let state = Arc::clone(self);
        self.tasks.spawn(async move {
            let mut stream = response.bytes_stream();
            while let Some(next) = stream.next().await {
                match next {
                    Ok(bytes) => {
                        if sender.send(Ok(bytes)).await.is_err() {
                            break;
                        }
                    }
                    Err(error) => {
                        let message = format!("upstream body failed: {error}");
                        let _ = sender.send(Err(message.clone().into())).await;
                        state.record_error(message);
                        break;
                    }
                }
            }
        });
        response_with(status, headers, channel_body(receiver))
    }
    fn restored_response_body(&self, interaction: &Interaction) -> Result<Vec<Vec<u8>>> {
        let chunks = body_bytes(&interaction.response.body)?;
        let lengths = chunks.iter().map(Vec::len).collect::<Vec<_>>();
        let restored = self
            .normalizer
            .lock()
            .expect("normalizer lock should not be poisoned")
            .restore_response(&interaction.lane, &chunks.concat())?;
        self.bind_response_ids(&interaction.lane, &restored);
        Ok(repartition_body(restored, &lengths))
    }

    fn replay_http(self: &Arc<Self>, interaction: &Interaction) -> Result<Response<HttpBody>> {
        let status = StatusCode::from_u16(interaction.response.status)
            .map_err(|error| TransportError::Cassette(error.to_string()))?;
        let headers = restored_headers(&interaction.response.headers)?;
        let decoded_chunks = self.restored_response_body(interaction)?;
        let encoded = replay_chunks(
            decoded_chunks,
            interaction
                .response
                .body
                .original_content_encoding
                .as_deref(),
        )?;
        let identity = format!("{}#{}", interaction.lane, interaction.sequence);
        let outcome = interaction.response.outcome;
        if outcome == Outcome::Complete && encoded.iter().all(Vec::is_empty) {
            // Hyper never reads recorded-empty bodies, so a channel body would falsely report a dropped response.
            return Ok(response_with(status, headers, full_body(Bytes::new())));
        }
        let (sender, receiver) = mpsc::channel::<std::result::Result<Bytes, BoxError>>(1);
        let state = Arc::clone(self);
        self.tasks.spawn(async move {
            for chunk in encoded {
                if sender.send(Ok(Bytes::from(chunk))).await.is_err() {
                    state.record_error(format!(
                        "replay response {identity} was dropped before its recorded end"
                    ));
                    return;
                }
                tokio::task::yield_now().await;
            }
            if outcome == Outcome::UpstreamError {
                let _ = sender
                    .send(Err("recorded upstream body failure".into()))
                    .await;
            }
        });
        Ok(response_with(status, headers, channel_body(receiver)))
    }

    async fn record_websocket<S>(
        &self,
        local: WebSocketStream<TokioIo<hyper::upgrade::Upgraded>>,
        upstream: WebSocketStream<S>,
        lane: &str,
    ) -> Result<Vec<WsEvent>>
    where
        S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
    {
        let (mut local_tx, mut local_rx) = local.split();
        let (mut upstream_tx, mut upstream_rx) = upstream.split();
        let mut events = Vec::new();
        loop {
            tokio::select! {
                message = local_rx.next() => {
                    let message = match message {
                        None => {
                            events.push(WsEvent {
                                direction: Direction::Client,
                                message: WsMessage::Disconnect(WsDisconnect::Eof),
                            });
                            break;
                        }
                        Some(Err(error)) => {
                            let disconnect = classify_ws_disconnect(&error).ok_or_else(|| {
                                TransportError::Protocol(error.to_string())
                            })?;
                            events.push(WsEvent {
                                direction: Direction::Client,
                                message: WsMessage::Disconnect(disconnect),
                            });
                            break;
                        }
                        Some(Ok(message)) => message,
                    };
                    let closed = message.is_close();
                    events.push(WsEvent {
                        direction: Direction::Client,
                        message: self.record_ws_message(lane, &message, Direction::Client)?,
                    });
                    if let Err(error) = upstream_tx.send(message).await {
                        if closed {
                            return Err(TransportError::Protocol(error.to_string()));
                        }
                        let disconnect = classify_ws_disconnect(&error).ok_or_else(|| {
                            TransportError::Protocol(error.to_string())
                        })?;
                        events.push(WsEvent {
                            direction: Direction::Server,
                            message: WsMessage::Disconnect(disconnect),
                        });
                        break;
                    }
                    if closed { break; }
                }
                message = upstream_rx.next() => {
                    let message = match message {
                        None => {
                            events.push(WsEvent {
                                direction: Direction::Server,
                                message: WsMessage::Disconnect(WsDisconnect::Eof),
                            });
                            break;
                        }
                        Some(Err(error)) => {
                            let disconnect = classify_ws_disconnect(&error).ok_or_else(|| {
                                TransportError::Protocol(error.to_string())
                            })?;
                            events.push(WsEvent {
                                direction: Direction::Server,
                                message: WsMessage::Disconnect(disconnect),
                            });
                            break;
                        }
                        Some(Ok(message)) => message,
                    };
                    let closed = message.is_close();
                    events.push(WsEvent {
                        direction: Direction::Server,
                        message: self.record_ws_message(lane, &message, Direction::Server)?,
                    });
                    if let Err(error) = local_tx.send(message).await {
                        if closed {
                            return Err(TransportError::Protocol(error.to_string()));
                        }
                        let disconnect = classify_ws_disconnect(&error).ok_or_else(|| {
                            TransportError::Protocol(error.to_string())
                        })?;
                        events.push(WsEvent {
                            direction: Direction::Client,
                            message: WsMessage::Disconnect(disconnect),
                        });
                        break;
                    }
                    if closed { break; }
                }
            }
        }
        if !events
            .last()
            .is_some_and(|event| is_ws_terminal(&event.message))
        {
            return Err(TransportError::UnsafeRecording(
                "websocket ended without a terminal close or disconnect boundary".into(),
            ));
        }
        Ok(events)
    }

    async fn replay_websocket(
        &self,
        mut local: WebSocketStream<TokioIo<hyper::upgrade::Upgraded>>,
        events: Vec<WsEvent>,
        lane: &str,
    ) -> Result<()> {
        for (index, event) in events.into_iter().enumerate() {
            match (event.direction, event.message) {
                (Direction::Client, WsMessage::Disconnect(_)) => {
                    // Whether the socket reports EOF or a reset depends on timing, so either ends the conversation.
                    match local.next().await {
                        None => {}
                        Some(Err(error)) => {
                            classify_ws_disconnect(&error)
                                .ok_or_else(|| TransportError::Protocol(error.to_string()))?;
                        }
                        Some(Ok(message)) => {
                            let actual =
                                self.record_ws_message(lane, &message, Direction::Client)?;
                            return Err(TransportError::Verification(format!(
                                "unexpected websocket client event at terminal event {index}: {actual:?}"
                            )));
                        }
                    }
                }
                (Direction::Server, WsMessage::Disconnect(_)) => return Ok(()),
                (Direction::Client, expected) => {
                    let actual = match local.next().await {
                        None => {
                            return Err(TransportError::Verification(format!(
                                "websocket client ended with Eof before event {index}"
                            )));
                        }
                        Some(Err(error)) => {
                            if let Some(disconnect) = classify_ws_disconnect(&error) {
                                return Err(TransportError::Verification(format!(
                                    "websocket client ended with {disconnect:?} before event {index}"
                                )));
                            }
                            return Err(TransportError::Protocol(error.to_string()));
                        }
                        Some(Ok(message)) => {
                            self.record_ws_message(lane, &message, Direction::Client)?
                        }
                    };
                    if actual != expected {
                        return Err(TransportError::Verification(format!(
                            "websocket client event {index} mismatch\nexpected: {expected:?}\nactual:   {actual:?}"
                        )));
                    }
                }
                (Direction::Server, message) => {
                    if let Err(error) = local.send(self.restored_ws_message(lane, message)?).await {
                        if let Some(disconnect) = classify_ws_disconnect(&error) {
                            return Err(TransportError::Verification(format!(
                                "websocket client ended with {disconnect:?} before server event {index}"
                            )));
                        }
                        return Err(TransportError::Protocol(error.to_string()));
                    }
                }
            }
        }
        Ok(())
    }

    fn bind_response_ids(&self, lane: &str, body: &[u8]) -> bool {
        let ids = response_ids(body);
        if ids.is_empty() {
            return false;
        }
        let mut lanes = self
            .lanes
            .lock()
            .expect("lane registry lock should not be poisoned");
        for id in ids {
            let key = format!("response:{id}");
            // IDs can repeat across sockets; an unqualified continuation must fail rather than choose a lane.
            lanes.values.entry(key).or_default().insert(lane.to_owned());
        }
        true
    }

    fn record_lane(
        &self,
        method: &http::Method,
        uri: &http::Uri,
        headers: &http::HeaderMap,
        body: &[u8],
    ) -> Result<String> {
        let mut keys = lane_keys(headers, body, &self.options);
        if keys.is_empty() {
            keys.push(format!("route:{method}:{}", uri.path()));
        }
        let mut lanes = self
            .lanes
            .lock()
            .expect("lane registry lock should not be poisoned");
        let lane = lanes.bound(&keys)?.unwrap_or_else(|| {
            lanes.next += 1;
            format!("lane-{}", lanes.next)
        });
        for key in keys {
            lanes.values.entry(key).or_default().insert(lane.clone());
        }
        Ok(lane)
    }

    fn recorded_request(
        &self,
        method: &http::Method,
        uri: &http::Uri,
        headers: &http::HeaderMap,
        decoded: &[u8],
        encoding: Option<&str>,
        lane: &str,
    ) -> Result<RecordedRequest> {
        let mut normalizer = self
            .normalizer
            .lock()
            .expect("normalizer lock should not be poisoned");
        normalize_request(
            &self.options,
            &mut normalizer,
            method,
            uri,
            headers,
            decoded,
            encoding,
            lane,
        )
    }

    fn claim_request(
        &self,
        method: &http::Method,
        uri: &http::Uri,
        headers: &http::HeaderMap,
        decoded: &[u8],
        encoding: Option<&str>,
        transport: Transport,
    ) -> Result<(Interaction, String)> {
        let Mode::Replay { cassette, consumed } = &self.mode else {
            unreachable!("claim is replay-only")
        };
        let mut keys = lane_keys(headers, decoded, &self.options);
        if keys.is_empty() {
            keys.push(format!("route:{method}:{}", uri.path()));
        }
        let mut lanes = self
            .lanes
            .lock()
            .expect("lane registry lock should not be poisoned");
        let bound = lanes.bound(&keys)?;
        let mut consumed = consumed
            .lock()
            .expect("replay consumption lock should not be poisoned");
        let mut next_by_lane = HashMap::<&str, (usize, usize)>::new();
        for (index, interaction) in cassette.interactions.iter().enumerate() {
            if consumed[index]
                || bound
                    .as_deref()
                    .is_some_and(|lane| lane != interaction.lane)
            {
                continue;
            }
            let next = next_by_lane
                .entry(&interaction.lane)
                .or_insert((index, interaction.sequence));
            if interaction.sequence < next.1 {
                *next = (index, interaction.sequence);
            }
        }

        if next_by_lane.is_empty() {
            return Err(TransportError::Verification(format!(
                "unexpected request: cassette has no remaining interaction for {method} {}",
                uri.path()
            )));
        }
        let base = self
            .normalizer
            .lock()
            .expect("normalizer lock should not be poisoned")
            .clone();
        let mut matches = Vec::new();
        let mut diagnostic = None;
        for (index, _) in next_by_lane.values().copied() {
            let expected = &cassette.interactions[index];
            if expected.transport != transport {
                continue;
            }
            let mut trial = base.clone();
            let actual = normalize_request(
                &self.options,
                &mut trial,
                method,
                uri,
                headers,
                decoded,
                encoding,
                &expected.lane,
            )?;
            if diagnostic.is_none() {
                diagnostic = Some(actual.clone());
            }
            if actual == expected.request {
                matches.push((index, trial));
            }
        }
        if matches.len() > 1 {
            // Redacted openings can be byte-identical; bind to the earliest recorded interaction.
            matches.sort_by_key(|(index, _)| *index);
        }
        let Some((index, trial)) = matches.into_iter().next() else {
            let actual = diagnostic.map_or_else(
                || format!("{} {}", method, uri.path()),
                |request| serde_json::to_string_pretty(&request).unwrap_or_default(),
            );
            return Err(TransportError::Verification(format!(
                "request mismatch: did not match the next interaction in any eligible lane\nactual: {actual}"
            )));
        };
        let expected = cassette.interactions[index].clone();
        consumed[index] = true;
        *self
            .normalizer
            .lock()
            .expect("normalizer lock should not be poisoned") = trial;
        for key in keys {
            lanes
                .values
                .entry(key)
                .or_default()
                .insert(expected.lane.clone());
        }
        Ok((expected.clone(), expected.lane))
    }

    fn completed_recorded_response(
        &self,
        status: u16,
        headers: &http::HeaderMap,
        chunks: &[Vec<u8>],
        outcome: Outcome,
        lane: &str,
        websocket: Vec<WsEvent>,
    ) -> Result<RecordedResponse> {
        let encoding = content_encoding(headers);
        let lengths = chunks.iter().map(Vec::len).collect::<Vec<_>>();
        let raw = chunks.concat();
        let decoded = decode_body(&raw, encoding.as_deref())?;
        self.bind_response_ids(lane, &decoded);
        let headers = self.recorded_headers(headers, lane, true)?;
        let scrubbed = self
            .normalizer
            .lock()
            .expect("normalizer lock should not be poisoned")
            .scrub_response(lane, &decoded)?;
        Ok(RecordedResponse {
            status,
            headers,
            body: recorded_body(&scrubbed, &lengths, encoding),
            outcome,
            websocket,
        })
    }

    fn recorded_headers(
        &self,
        headers: &http::HeaderMap,
        lane: &str,
        include_response_headers: bool,
    ) -> Result<Vec<RecordedHeader>> {
        let mut normalizer = self
            .normalizer
            .lock()
            .expect("normalizer lock should not be poisoned");
        normalize_headers(
            &self.options,
            &mut normalizer,
            headers,
            lane,
            include_response_headers,
        )
    }

    fn record_ws_message(
        &self,
        lane: &str,
        message: &Message,
        direction: Direction,
    ) -> Result<WsMessage> {
        let raw = ws_message(message)?;
        Ok(match raw {
            WsMessage::Text(text) => {
                if direction == Direction::Server {
                    self.bind_response_ids(lane, text.as_bytes());
                }
                let mut normalizer = self
                    .normalizer
                    .lock()
                    .expect("normalizer lock should not be poisoned");
                let scrubbed = match direction {
                    Direction::Client => normalizer.scrub_request(lane, text.as_bytes())?,
                    Direction::Server => normalizer.scrub_response(lane, text.as_bytes())?,
                };
                WsMessage::Text(String::from_utf8(scrubbed).map_err(|error| {
                    TransportError::UnsafeRecording(format!(
                        "websocket text became invalid UTF-8 after scrubbing: {error}"
                    ))
                })?)
            }
            WsMessage::Binary(encoded) => {
                use base64::{Engine as _, engine::general_purpose::STANDARD};
                let bytes = STANDARD
                    .decode(encoded)
                    .map_err(|error| TransportError::Protocol(error.to_string()))?;
                if direction == Direction::Server {
                    self.bind_response_ids(lane, &bytes);
                }
                let mut normalizer = self
                    .normalizer
                    .lock()
                    .expect("normalizer lock should not be poisoned");
                let scrubbed = match direction {
                    Direction::Client => normalizer.scrub_request(lane, &bytes)?,
                    Direction::Server => normalizer.scrub_response(lane, &bytes)?,
                };
                WsMessage::Binary(STANDARD.encode(scrubbed))
            }
            other => other,
        })
    }

    fn restored_ws_message(&self, lane: &str, message: WsMessage) -> Result<Message> {
        match message {
            WsMessage::Text(text) => {
                let restored = self
                    .normalizer
                    .lock()
                    .expect("normalizer lock should not be poisoned")
                    .restore_response(lane, text.as_bytes())?;
                self.bind_response_ids(lane, &restored);
                let text = String::from_utf8(restored)
                    .map_err(|error| TransportError::Cassette(error.to_string()))?;
                Ok(Message::Text(text.into()))
            }
            WsMessage::Binary(encoded) => {
                use base64::{Engine as _, engine::general_purpose::STANDARD};
                let bytes = STANDARD
                    .decode(encoded)
                    .map_err(|error| TransportError::Cassette(error.to_string()))?;
                let restored = self
                    .normalizer
                    .lock()
                    .expect("normalizer lock should not be poisoned")
                    .restore_response(lane, &bytes)?;
                self.bind_response_ids(lane, &restored);
                Ok(Message::Binary(restored.into()))
            }
            other => restore_ws_message(other),
        }
    }

    fn reserve_sequence(&self, lane: &str) -> usize {
        let Mode::Record { sequences, .. } = &self.mode else {
            unreachable!("sequence reservation is record-only")
        };
        let mut sequences = sequences
            .lock()
            .expect("sequence lock should not be poisoned");
        let next = sequences.entry(lane.to_string()).or_default();
        let sequence = *next;
        *next += 1;
        sequence
    }

    fn push_interaction(&self, interaction: Interaction) {
        let Mode::Record { interactions, .. } = &self.mode else {
            unreachable!("interaction insertion is record-only")
        };
        interactions
            .lock()
            .expect("interaction lock should not be poisoned")
            .push(interaction);
    }

    fn record_error(&self, error: String) {
        self.errors
            .lock()
            .expect("transport error lock should not be poisoned")
            .push(error);
    }

    fn check_errors(&self) -> Result<()> {
        let errors = self
            .errors
            .lock()
            .expect("transport error lock should not be poisoned");
        if errors.is_empty() {
            Ok(())
        } else {
            Err(TransportError::Verification(errors.join("\n")))
        }
    }
}
fn unmount_transport_uri(uri: &http::Uri) -> Option<http::Uri> {
    let suffix = uri.path().strip_prefix(TRANSPORT_MOUNT)?;
    if !suffix.is_empty() && !suffix.starts_with('/') {
        return None;
    }
    let logical_path = if suffix.is_empty() { "/" } else { suffix };
    let path_and_query = uri.query().map_or_else(
        || logical_path.to_string(),
        |query| format!("{logical_path}?{query}"),
    );
    let mut parts = uri.clone().into_parts();
    parts.path_and_query = Some(path_and_query.parse().ok()?);
    http::Uri::from_parts(parts).ok()
}

#[expect(
    clippy::too_many_arguments,
    reason = "the strict serialized request keeps each matched wire dimension explicit"
)]
fn normalize_request(
    options: &TransportOptions,
    normalizer: &mut Normalizer,
    method: &http::Method,
    uri: &http::Uri,
    headers: &http::HeaderMap,
    decoded: &[u8],
    encoding: Option<&str>,
    lane: &str,
) -> Result<RecordedRequest> {
    let headers = normalize_headers(options, normalizer, headers, lane, false)?;
    let endpoint = String::from_utf8(normalizer.scrub(lane, uri.path().as_bytes())?)
        .map_err(|error| TransportError::UnsafeRecording(error.to_string()))?;
    let query = scrub_query(uri.query(), normalizer, lane)?;
    let scrubbed = normalizer.scrub_request(lane, decoded)?;
    Ok(RecordedRequest {
        method: method.as_str().into(),
        endpoint,
        query,
        headers,
        body: recorded_body(&scrubbed, &[scrubbed.len()], encoding.map(str::to_owned)),
    })
}

fn normalize_headers(
    options: &TransportOptions,
    normalizer: &mut Normalizer,
    headers: &http::HeaderMap,
    lane: &str,
    include_response_headers: bool,
) -> Result<Vec<RecordedHeader>> {
    for (name, value) in headers {
        if options
            .secret_headers
            .iter()
            .any(|candidate| candidate.eq_ignore_ascii_case(name.as_str()))
            && let Ok(value) = value.to_str()
        {
            normalizer.secret(lane, value);
        }
    }
    let mut recorded = if include_response_headers {
        response_headers(headers, options)
    } else {
        relevant_headers(headers, options)
    };
    for header in &mut recorded {
        if header.value == "<redacted>" {
            continue;
        }
        if matches!(
            header.name.as_str(),
            "session-id"
                | "session_id"
                | "thread-id"
                | "x-client-request-id"
                | "x-codex-turn-state"
                | "x-prompt-cache-key"
                | "prompt-cache-key"
        ) {
            header.value = normalizer.identity(lane, &header.value);
        } else {
            header.value = String::from_utf8(normalizer.scrub(lane, header.value.as_bytes())?)
                .map_err(|error| TransportError::UnsafeRecording(error.to_string()))?;
        }
    }
    Ok(recorded)
}

impl Default for Tasks {
    fn default() -> Self {
        Self {
            owned: Mutex::new(Some(JoinSet::new())),
        }
    }
}

impl Tasks {
    fn spawn<F>(&self, future: F)
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        if let Some(owned) = self
            .owned
            .lock()
            .expect("transport task lock should not be poisoned")
            .as_mut()
        {
            owned.spawn(future);
        }
    }

    async fn settle(&self) -> Result<()> {
        let result = tokio::time::timeout(SETTLEMENT_TIMEOUT, async {
            // Never hold the mutex while awaiting a task that may need it to admit a child.
            while let Some(joined) = std::future::poll_fn(|cx| {
                self.owned
                    .lock()
                    .expect("transport task lock should not be poisoned")
                    .as_mut()
                    .expect("task admission remains open during settlement")
                    .poll_join_next(cx)
            })
            .await
            {
                joined.map_err(TransportError::Join)?;
            }
            Ok(())
        })
        .await
        .unwrap_or_else(|_| {
            Err(TransportError::Verification(format!(
                "transport work did not settle within {SETTLEMENT_TIMEOUT:?}"
            )))
        });
        if result.is_err() {
            self.abort_and_wait().await;
        }
        result
    }

    fn close(&self) -> JoinSet<()> {
        self.owned
            .lock()
            .expect("transport task lock should not be poisoned")
            .take()
            .unwrap_or_default()
    }

    async fn abort_and_wait(&self) {
        // Close admission before aborting, so a task still being polled cannot spawn a descendant.
        let mut owned = self.close();
        owned.abort_all();
        while owned.join_next().await.is_some() {}
    }
}

async fn wait_for_shutdown(receiver: &mut watch::Receiver<bool>) {
    while !*receiver.borrow() {
        if receiver.changed().await.is_err() {
            break;
        }
    }
}

fn is_websocket_upgrade(request: &Request<Incoming>) -> bool {
    request
        .headers()
        .get("upgrade")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.eq_ignore_ascii_case("websocket"))
}

fn content_encoding(headers: &http::HeaderMap) -> Option<String> {
    headers
        .get("content-encoding")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned)
}

fn upstream_url(upstream: &str, uri: &http::Uri) -> String {
    let path = uri
        .path_and_query()
        .map_or("/", http::uri::PathAndQuery::as_str);
    format!("{upstream}{path}")
}

fn upstream_ws_url(upstream: &str, uri: &http::Uri) -> Result<String> {
    let mut url = upstream_url(upstream, uri);
    if let Some(rest) = url.strip_prefix("https://") {
        url = format!("wss://{rest}");
    } else if let Some(rest) = url.strip_prefix("http://") {
        url = format!("ws://{rest}");
    } else {
        return Err(TransportError::Configuration(
            "websocket upstream is not http(s)".into(),
        ));
    }
    Ok(url)
}

fn is_hop_header(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "transfer-encoding"
            | "upgrade"
            | "host"
    )
}

fn response_with(
    status: StatusCode,
    headers: http::HeaderMap,
    body: HttpBody,
) -> Response<HttpBody> {
    let mut response = Response::new(body);
    *response.status_mut() = status;
    *response.headers_mut() = headers;
    response
}

fn full_body(data: impl Into<Bytes>) -> HttpBody {
    Full::new(data.into())
        .map_err(|never: Infallible| -> BoxError { match never {} })
        .boxed_unsync()
}

fn channel_body(receiver: mpsc::Receiver<std::result::Result<Bytes, BoxError>>) -> HttpBody {
    let stream = stream::unfold(receiver, |mut receiver| async move {
        receiver
            .recv()
            .await
            .map(|item| (item.map(Frame::data), receiver))
    });
    StreamBody::new(stream).boxed_unsync()
}

fn restored_headers(headers: &[RecordedHeader]) -> Result<http::HeaderMap> {
    let mut restored = http::HeaderMap::new();
    for header in headers {
        if header.value == "<redacted>" {
            continue;
        }
        let name = http::HeaderName::try_from(header.name.as_str())
            .map_err(|error| TransportError::Cassette(error.to_string()))?;
        let value = http::HeaderValue::try_from(header.value.as_str())
            .map_err(|error| TransportError::Cassette(error.to_string()))?;
        restored.append(name, value);
    }
    Ok(restored)
}

fn replay_chunks(chunks: Vec<Vec<u8>>, encoding: Option<&str>) -> Result<Vec<Vec<u8>>> {
    if encoding.is_none() || encoding == Some("identity") {
        return Ok(chunks);
    }
    chunks
        .into_iter()
        .map(|chunk| super::cassette::encode_body(&chunk, encoding))
        .collect()
}

fn repartition_body(bytes: Vec<u8>, lengths: &[usize]) -> Vec<Vec<u8>> {
    if lengths.is_empty() {
        return vec![bytes];
    }
    let mut chunks = Vec::with_capacity(lengths.len());
    let mut cursor = 0usize;
    for (index, length) in lengths.iter().enumerate() {
        let end = if index + 1 == lengths.len() {
            bytes.len()
        } else {
            cursor.saturating_add(*length).min(bytes.len())
        };
        chunks.push(bytes[cursor..end].to_vec());
        cursor = end;
    }
    chunks
}

fn websocket_switching_response(
    accept: &str,
    upstream_headers: &http::HeaderMap,
) -> Result<Response<HttpBody>> {
    let mut response = Response::new(full_body(Bytes::new()));
    *response.status_mut() = StatusCode::SWITCHING_PROTOCOLS;
    response
        .headers_mut()
        .insert("upgrade", http::HeaderValue::from_static("websocket"));
    response
        .headers_mut()
        .insert("connection", http::HeaderValue::from_static("Upgrade"));
    response.headers_mut().insert(
        "sec-websocket-accept",
        http::HeaderValue::try_from(accept)
            .map_err(|error| TransportError::Protocol(error.to_string()))?,
    );
    if let Some(protocol) = upstream_headers.get("sec-websocket-protocol") {
        response
            .headers_mut()
            .insert("sec-websocket-protocol", protocol.clone());
    }
    Ok(response)
}

fn is_ws_terminal(message: &WsMessage) -> bool {
    matches!(message, WsMessage::Close(_) | WsMessage::Disconnect(_))
}

fn classify_ws_disconnect(error: &WsError) -> Option<WsDisconnect> {
    match error {
        WsError::Protocol(ProtocolError::ResetWithoutClosingHandshake) => Some(WsDisconnect::Eof),
        WsError::Io(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => {
            Some(WsDisconnect::Eof)
        }
        WsError::Io(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::ConnectionReset
                    | std::io::ErrorKind::ConnectionAborted
                    | std::io::ErrorKind::BrokenPipe
            ) =>
        {
            Some(WsDisconnect::Reset)
        }
        _ => None,
    }
}

fn ws_message(message: &Message) -> Result<WsMessage> {
    Ok(match message {
        Message::Text(text) => WsMessage::Text(text.to_string()),
        Message::Binary(bytes) => WsMessage::Binary(base64::Engine::encode(
            &base64::engine::general_purpose::STANDARD,
            bytes,
        )),
        Message::Ping(bytes) => WsMessage::Ping(base64::Engine::encode(
            &base64::engine::general_purpose::STANDARD,
            bytes,
        )),
        Message::Pong(bytes) => WsMessage::Pong(base64::Engine::encode(
            &base64::engine::general_purpose::STANDARD,
            bytes,
        )),
        Message::Close(frame) => WsMessage::Close(frame.as_ref().map(|frame| RecordedClose {
            code: frame.code.into(),
            reason: frame.reason.to_string(),
        })),
        Message::Frame(_) => {
            return Err(TransportError::Protocol(
                "raw websocket frames are not emitted by tungstenite streams".into(),
            ));
        }
    })
}

fn restore_ws_message(message: WsMessage) -> Result<Message> {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    Ok(match message {
        WsMessage::Text(text) => Message::Text(text.into()),
        WsMessage::Binary(bytes) => Message::Binary(
            STANDARD
                .decode(bytes)
                .map_err(|error| TransportError::Cassette(error.to_string()))?
                .into(),
        ),
        WsMessage::Ping(bytes) => Message::Ping(
            STANDARD
                .decode(bytes)
                .map_err(|error| TransportError::Cassette(error.to_string()))?
                .into(),
        ),
        WsMessage::Pong(bytes) => Message::Pong(
            STANDARD
                .decode(bytes)
                .map_err(|error| TransportError::Cassette(error.to_string()))?
                .into(),
        ),
        WsMessage::Close(frame) => Message::Close(frame.map(|frame| CloseFrame {
            code: CloseCode::from(frame.code),
            reason: frame.reason.into(),
        })),
        WsMessage::Disconnect(_) => {
            return Err(TransportError::Cassette(
                "websocket disconnect boundary cannot be restored as a frame".into(),
            ));
        }
    })
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn repeated_response_alias_requires_a_disambiguating_session_identity() {
        let mut registry = LaneRegistry::default();
        for (key, lane) in [
            ("wire:session-one", "lane-1"),
            ("wire:session-two", "lane-2"),
            ("response:repeated-id", "lane-1"),
            ("response:repeated-id", "lane-2"),
        ] {
            registry
                .values
                .entry(key.into())
                .or_default()
                .insert(lane.into());
        }
        assert!(registry.bound(&["response:repeated-id".into()]).is_err());
        assert_eq!(
            registry
                .bound(&["wire:session-two".into(), "response:repeated-id".into()])
                .unwrap(),
            Some("lane-2".into())
        );
        assert!(
            registry
                .bound(&["wire:session-one".into(), "wire:session-two".into()])
                .is_err()
        );
        assert_eq!(registry.values["response:repeated-id"].len(), 2);
    }

    async fn stop_listener(server: &Server) {
        server.shutdown.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            while !server.listener.is_finished() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("listener must exit before testing task settlement");
    }

    async fn replay_with_unused_interaction() -> ReplayServer {
        let directory = tempfile::tempdir().unwrap();
        let tape = directory.path().join("unused.json");
        let recorder =
            RecordingServer::start("http://127.0.0.1:1", &tape, TransportOptions::default())
                .await
                .unwrap();
        recorder.server.state.push_interaction(Interaction {
            lane: "lane-1".into(),
            sequence: 0,
            request: RecordedRequest {
                method: "GET".into(),
                endpoint: "/unused".into(),
                query: None,
                headers: Vec::new(),
                body: RecordedBody::default(),
            },
            response: RecordedResponse {
                status: 200,
                headers: Vec::new(),
                body: RecordedBody::default(),
                outcome: Outcome::Complete,
                websocket: Vec::new(),
            },
            transport: Transport::Http,
        });
        recorder.finish().await.unwrap();
        ReplayServer::start(&tape, TransportOptions::default())
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn cancelled_replay_finish_still_requires_verification() {
        for during_abort_cleanup in [false, true] {
            let replay = replay_with_unused_interaction().await;
            let server = replay.server.as_ref().unwrap();
            let address = server.address;
            let state = Arc::clone(&server.state);
            let weak = Arc::downgrade(&state);
            if during_abort_cleanup {
                state
                    .tasks
                    .spawn(async { panic!("synthetic replay task panic") });
            }
            let (dropped, destroyed) = tokio::sync::oneshot::channel::<()>();
            server.state.tasks.spawn(async move {
                let _owned = (state, dropped);
                std::future::pending::<()>().await;
            });
            stop_listener(server).await;
            let mut finish = Box::pin(replay.finish());
            assert!(futures::poll!(&mut finish).is_pending());
            assert_eq!(
                weak.upgrade()
                    .unwrap()
                    .tasks
                    .owned
                    .lock()
                    .unwrap()
                    .is_none(),
                during_abort_cleanup,
                "the finish poll must enter settlement or abort-and-join cleanup"
            );
            let dropped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(finish)));
            tokio::time::timeout(Duration::from_secs(2), async {
                assert!(destroyed.await.is_err());
                while weak.upgrade().is_some() {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("cancelled replay cleanup must release task/state ownership");
            assert!(tokio::net::TcpStream::connect(address).await.is_err());
            assert!(
                dropped.is_err(),
                "cancelled finish bypassed consumption verification"
            );
        }
    }

    #[tokio::test]
    async fn completed_replay_finish_errors_do_not_trigger_drop_panic() {
        use futures::FutureExt as _;

        for task_failure in [false, true] {
            let replay = replay_with_unused_interaction().await;
            if task_failure {
                replay.server.as_ref().unwrap().state.tasks.spawn(async {
                    panic!("synthetic replay task panic");
                });
            }
            let result = std::panic::AssertUnwindSafe(replay.finish())
                .catch_unwind()
                .await
                .expect("a terminal finish error must not cause a secondary drop panic");
            let error = result.unwrap_err().to_string();
            assert!(
                error.contains(if task_failure { "task" } else { "unconsumed" }),
                "{error}"
            );
        }
    }

    #[tokio::test]
    async fn finish_waits_in_settlement_before_export() {
        let directory = tempfile::tempdir().unwrap();
        let tape = directory.path().join("gated-settlement.json");
        let recorder =
            RecordingServer::start("http://127.0.0.1:1", &tape, TransportOptions::default())
                .await
                .unwrap();
        let (release, released) = tokio::sync::oneshot::channel();
        recorder
            .server
            .state
            .tasks
            .spawn(async move { released.await.unwrap() });
        stop_listener(&recorder.server).await;
        let mut finish = Box::pin(recorder.finish());
        assert!(
            futures::poll!(&mut finish).is_pending(),
            "not just awaiting the listener"
        );
        assert!(!tape.exists());
        release.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(2), finish)
            .await
            .unwrap()
            .unwrap();
        assert!(tape.exists());
    }

    #[tokio::test]
    async fn settlement_awaits_descendants_admitted_after_its_first_poll() {
        let tasks = Arc::new(Tasks::default());
        let (admit, admission) = tokio::sync::oneshot::channel();
        let (started, child_started) = tokio::sync::oneshot::channel();
        let (release, released) = tokio::sync::oneshot::channel();
        let child_tasks = Arc::clone(&tasks);
        tasks.spawn(async move {
            admission.await.unwrap();
            child_tasks.spawn(async move {
                started.send(()).unwrap();
                released.await.unwrap();
            });
        });
        let settlement = tasks.settle();
        tokio::pin!(settlement);
        assert!(futures::poll!(&mut settlement).is_pending());
        admit.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(2), child_started)
            .await
            .unwrap()
            .unwrap();
        assert!(futures::poll!(&mut settlement).is_pending());
        release.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(2), settlement)
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn dropping_finish_closes_admission_and_aborts_owned_tasks() {
        let directory = tempfile::tempdir().unwrap();
        let tape = directory.path().join("cancelled-finish.json");
        let recorder =
            RecordingServer::start("http://127.0.0.1:1", &tape, TransportOptions::default())
                .await
                .unwrap();
        let address = recorder.server.address;
        let state = Arc::clone(&recorder.server.state);
        let weak = Arc::downgrade(&state);
        let (dropped, settled) = tokio::sync::oneshot::channel::<()>();
        recorder.server.state.tasks.spawn(async move {
            let _owned = (state, dropped);
            std::future::pending::<()>().await;
        });
        stop_listener(&recorder.server).await;
        let mut finish = Box::pin(recorder.finish());
        assert!(futures::poll!(&mut finish).is_pending());
        drop(finish);
        tokio::time::timeout(Duration::from_secs(2), async {
            assert!(settled.await.is_err());
            while weak.upgrade().is_some() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("cancelled finalization must not retain task/state cycles");
        assert!(tokio::net::TcpStream::connect(address).await.is_err());
        assert!(!tape.exists());
    }

    #[tokio::test]
    async fn recorder_task_panic_refuses_export_without_hanging() {
        let directory = tempfile::tempdir().unwrap();
        let tape = directory.path().join("panic.json");
        let recorder =
            RecordingServer::start("http://127.0.0.1:1", &tape, TransportOptions::default())
                .await
                .unwrap();
        recorder.server.state.tasks.spawn(async {
            panic!("synthetic transport task panic");
        });
        let (dropped, mut settled) = tokio::sync::oneshot::channel::<()>();
        recorder.server.state.tasks.spawn(async move {
            let _guard = dropped;
            std::future::pending::<()>().await;
        });
        let error = tokio::time::timeout(Duration::from_secs(2), recorder.finish())
            .await
            .expect("a panicked task must not strand settlement")
            .unwrap_err();
        assert!(error.to_string().contains("task"), "{error}");
        assert!(matches!(
            settled.try_recv(),
            Err(tokio::sync::oneshot::error::TryRecvError::Closed)
        ));
        assert!(!tape.exists());
    }

    #[tokio::test]
    async fn held_request_shutdown_settles_and_refuses_export() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let directory = tempfile::tempdir().unwrap();
        let tape = directory.path().join("held-request.json");
        let recorder =
            RecordingServer::start("http://127.0.0.1:1", &tape, TransportOptions::default())
                .await
                .unwrap();
        let address = recorder.server.address;
        let mut socket = tokio::net::TcpStream::connect(address).await.unwrap();
        socket.write_all(b"POST /__mimir_transport/echo HTTP/1.1\r\nHost: localhost\r\nContent-Length: 10\r\nExpect: 100-continue\r\n\r\n").await.unwrap();
        let mut interim = [0; 25];
        socket.read_exact(&mut interim).await.unwrap();
        assert_eq!(&interim, b"HTTP/1.1 100 Continue\r\n\r\n");
        let error = tokio::time::timeout(Duration::from_secs(7), recorder.finish())
            .await
            .expect("held request bodies need bounded, awaited shutdown")
            .unwrap_err();
        assert!(error.to_string().contains("settle"), "{error}");
        assert!(!tape.exists());
        assert!(tokio::net::TcpStream::connect(address).await.is_err());
        assert_eq!(
            socket.read_u8().await.unwrap_err().kind(),
            std::io::ErrorKind::UnexpectedEof
        );
    }

    #[tokio::test]
    async fn held_websocket_shutdown_settles_and_refuses_export() {
        let directory = tempfile::tempdir().unwrap();
        let tape = directory.path().join("held.json");
        let upstream = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let recorder = RecordingServer::start(
            format!("http://{}", upstream.local_addr().unwrap()),
            &tape,
            TransportOptions::default(),
        )
        .await
        .unwrap();
        let address = recorder.server.address;
        let connect = connect_async(recorder.endpoint().replace("http://", "ws://"));
        let accept = async {
            let (stream, _) = upstream.accept().await.unwrap();
            tokio_tungstenite::accept_async(stream).await.unwrap()
        };
        let (local, mut remote) = tokio::join!(connect, accept);
        let (mut local, _) = local.unwrap();
        let error = tokio::time::timeout(Duration::from_secs(7), recorder.finish())
            .await
            .expect("held sockets need bounded, awaited shutdown")
            .unwrap_err();
        assert!(error.to_string().contains("settle"), "{error}");
        assert!(!tape.exists());
        assert!(tokio::net::TcpStream::connect(address).await.is_err());
        for terminal in [
            tokio::time::timeout(Duration::from_secs(1), local.next()).await,
            tokio::time::timeout(Duration::from_secs(1), remote.next()).await,
        ] {
            assert!(matches!(terminal.unwrap(), None | Some(Err(_))));
        }
    }
}
