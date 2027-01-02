// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::body_params::apply_body_params;
use crate::openai_responses::{
    OpenAiResponsesStreamState, parse_byte_stream, parse_json_stream_event,
};
use crate::openai_responses_request::clamp_openai_prompt_cache_key;
#[cfg(test)]
use crate::openai_responses_request::message_item;
#[cfg(test)]
use crate::registry::ReasoningEffort;
use crate::registry::{HeaderSpec, ResolvedModel, ThinkingLevelMap};
use futures::{SinkExt, StreamExt};

use crate::*;
use mimir_types::*;
use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};
use tokio::sync::{Mutex, mpsc};

use tokio_tungstenite::{
    MaybeTlsStream, WebSocketStream, connect_async_tls_with_config,
    tungstenite::{
        Message as WsMessage,
        client::IntoClientRequest,
        http::{HeaderName, HeaderValue, Request as WsRequest},
    },
};
use url::Url;

// The ChatGPT backend gates model availability on the official client identity; others can get 404.
const ORIGINATOR: &str = "codex_cli_rs";
const CHATGPT_USER_AGENT: &str = "codex_cli_rs";
const SSE_BETA_HEADER: &str = "responses=experimental";
const REQUEST_COMPRESSION_ZSTD_LEVEL: i32 = 3;
// Covers only the wait for response headers, not generation.
const CHATGPT_RESPONSE_HEADER_TIMEOUT: Duration = Duration::from_secs(10);

const WEBSOCKET_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const WEBSOCKET_MAX_ATTEMPTS: u32 = 2;
const WEBSOCKET_RETRY_DELAY: Duration = Duration::from_millis(200);
// How long a session stays on HTTPS after WebSocket recovery fails.
const WEBSOCKET_SUPPRESSION_TTL: Duration = Duration::from_mins(5);
// Applies only until the server first responds; reasoning may then continue silently.
const WEBSOCKET_ACK_TIMEOUT: Duration = Duration::from_secs(30);
const SESSION_WEBSOCKET_CACHE_TTL: Duration = Duration::from_mins(5);
const SESSION_WEBSOCKET_MAX_AGE: Duration = Duration::from_mins(55);

const WEBSOCKET_BETA_HEADER: &str = "responses_websockets=2026-02-06";
const X_CHATGPT_TURN_STATE_HEADER: &str = "x-codex-turn-state";

#[derive(Debug, Clone)]
struct ChatGptWebSocketContinuation {
    request_body: serde_json::Value,
    response_id: String,
    response_items: Vec<serde_json::Value>,
}

type ChatGptWebSocket = WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>;

struct ChatGptWebSocketSession {
    socket: ChatGptWebSocket,
    continuation: Option<ChatGptWebSocketContinuation>,
    created_at: Instant,
    last_used: Instant,
}

impl ChatGptWebSocketSession {
    fn is_expired(&self, now: Instant) -> bool {
        now.saturating_duration_since(self.last_used) > SESSION_WEBSOCKET_CACHE_TTL
            || now.saturating_duration_since(self.created_at) > SESSION_WEBSOCKET_MAX_AGE
    }
}

#[derive(Default)]
struct ChatGptWebSocketPool {
    sessions: HashMap<String, ChatGptWebSocketSession>,
    turn_states: HashMap<String, ChatGptTurnState>,
    active: HashSet<String>,
    suppressed_until: HashMap<String, Instant>,
}

struct ChatGptTurnState {
    last_used: Instant,
    turn_id: String,
    value: Arc<OnceLock<String>>,
}

struct ChatGptWebSocketRun {
    client: reqwest::Client,
    ws_url: String,
    ws_headers: Vec<(String, String)>,
    websocket_body: serde_json::Value,
    full_body: serde_json::Value,
    use_cached_context: bool,
    session_key: Option<String>,
    active_session_key: Option<String>,
    session_created_at: Instant,
    existing_session: Option<ChatGptWebSocketSession>,
    websocket_pool: Arc<Mutex<ChatGptWebSocketPool>>,
    sse_req: reqwest::Request,
    turn_state: Option<Arc<OnceLock<String>>>,
    tx: mpsc::Sender<StreamEvent>,
}

struct ChatGptWebSocketOutcome {
    response_id: Option<String>,
    response_items: Vec<serde_json::Value>,
    socket: ChatGptWebSocket,
}

impl ChatGptWebSocketPool {
    fn turn_state(
        &mut self,
        session_key: Option<&str>,
        turn_id: Option<&str>,
    ) -> Option<Arc<OnceLock<String>>> {
        let (Some(session_key), Some(turn_id)) = (session_key, turn_id) else {
            return None;
        };
        let entry = self
            .turn_states
            .entry(session_key.to_string())
            .or_insert_with(|| ChatGptTurnState {
                last_used: Instant::now(),
                turn_id: turn_id.to_string(),
                value: Arc::new(OnceLock::new()),
            });
        if entry.turn_id != turn_id {
            *entry = ChatGptTurnState {
                last_used: Instant::now(),
                turn_id: turn_id.to_string(),
                value: Arc::new(OnceLock::new()),
            };
        }
        entry.last_used = Instant::now();
        Some(Arc::clone(&entry.value))
    }

    fn prune(&mut self, now: Instant) {
        self.sessions
            .retain(|key, session| self.active.contains(key) || !session.is_expired(now));
        self.turn_states.retain(|key, state| {
            self.active.contains(key)
                || Arc::strong_count(&state.value) > 1
                || now.saturating_duration_since(state.last_used) <= SESSION_WEBSOCKET_CACHE_TTL
        });
        self.suppressed_until
            .retain(|_, suppressed_until| *suppressed_until > now);
    }

    fn store_completed(
        &mut self,
        session_key: &str,
        outcome: ChatGptWebSocketOutcome,
        full_body: &serde_json::Value,
        use_cached_context: bool,
        created_at: Instant,
    ) {
        let continuation = use_cached_context
            .then(|| {
                outcome
                    .response_id
                    .map(|response_id| ChatGptWebSocketContinuation {
                        request_body: full_body.clone(),
                        response_id,
                        response_items: outcome.response_items,
                    })
            })
            .flatten();
        self.suppressed_until.remove(session_key);
        self.sessions.insert(
            session_key.to_string(),
            ChatGptWebSocketSession {
                socket: outcome.socket,
                continuation,
                created_at,
                last_used: Instant::now(),
            },
        );
    }

    fn suppress(&mut self, session_key: &str) {
        self.sessions.remove(session_key);
        self.suppressed_until.insert(
            session_key.to_string(),
            Instant::now() + WEBSOCKET_SUPPRESSION_TTL,
        );
    }

    fn release(&mut self, session_key: &str, discard_session: bool) {
        if discard_session {
            self.sessions.remove(session_key);
        }
        if let Some(state) = self.turn_states.get_mut(session_key) {
            state.last_used = Instant::now();
        }
        self.active.remove(session_key);
    }
}

pub(crate) struct ChatGptResponses {
    auth: Auth,
    account_id: Option<String>,
    base_url: String,
    default_model: String,
    headers: Vec<HeaderSpec>,
    cache_hints: ProviderCacheHintPolicy,
    thinking: bool,
    thinking_level_map: Option<ThinkingLevelMap>,
    body_params: serde_json::Map<String, serde_json::Value>,
    client: reqwest::Client,
    websocket_pool: Arc<Mutex<ChatGptWebSocketPool>>,
}

impl ChatGptResponses {
    pub(crate) fn from_resolved(resolved: &ResolvedModel) -> Self {
        Self {
            auth: resolved.auth.adapter_auth(),
            account_id: resolved.auth.account_id().map(str::to_string),
            base_url: resolved.base_url.clone(),
            default_model: resolved.api_model_id().to_string(),
            headers: resolved.headers.clone(),
            cache_hints: resolved.cache_hints,
            thinking: resolved.capabilities().thinking,
            thinking_level_map: resolved.model.thinking_level_map.clone(),
            body_params: resolved.model.body_params.clone(),
            client: reqwest::Client::new(),
            websocket_pool: Arc::new(Mutex::new(ChatGptWebSocketPool::default())),
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "ChatGPT transport setup is kept together to avoid hiding fallback ordering"
)]
#[async_trait::async_trait]
impl Provider for ChatGptResponses {
    fn name(&self) -> &str {
        "chatgpt"
    }

    fn context_window(&self, _model: &str) -> u64 {
        0
    }

    fn capabilities(&self, _model: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            vision: true,
            thinking: self.thinking,
            system_prompt: true,
            caching: self.cache_hints.enabled,
        }
    }

    fn cache_hint_policy(&self) -> ProviderCacheHintPolicy {
        self.cache_hints
    }

    async fn list_models(&self) -> Result<Vec<DiscoveredModel>> {
        let account_id = self.account_id.as_deref().ok_or_else(|| {
            MimirError::Auth("ChatGPT OAuth credential is missing account ID".to_string())
        })?;
        let mut request = self.client.get(chatgpt_models::models_url(&self.base_url));
        for header in &self.headers {
            if !is_chatgpt_owned_header(&header.name) {
                request = request.header(&header.name, &header.value);
            }
        }
        let response = request
            .header("accept", "application/json")
            .header("user-agent", CHATGPT_USER_AGENT)
            .header("authorization", chatgpt_auth_header(&self.auth)?)
            .header("chatgpt-account-id", account_id)
            .header("originator", ORIGINATOR)
            .send()
            .await?;
        let status = response.status();
        if !status.is_success() {
            let message = response.text().await.unwrap_or_else(|_| status.to_string());
            return Err(MimirError::ProviderStatus {
                status: status.as_u16(),
                message,
            });
        }
        Ok(chatgpt_models::parse_models(response.json().await?))
    }

    async fn complete(&self, mut request: CompletionRequest) -> Result<CompletionStream> {
        let model = if request.model.is_empty() {
            self.default_model.clone()
        } else {
            request.model.clone()
        };
        apply_cache_hint_policy(
            &mut request.options.cache_affinity,
            &mut request.options.local_cache_prompt,
            &mut request.options.prompt_cache_breakpoint,
            self.cache_hints,
        );
        let body = build_body(
            &request,
            &model,
            self.thinking_level_map.as_ref(),
            &self.body_params,
        );
        let url = resolve_chatgpt_url(&self.base_url);
        let auth_header = chatgpt_auth_header(&self.auth)?;
        let account_id = self.account_id.clone().ok_or_else(|| {
            MimirError::Auth("ChatGPT OAuth credential is missing account ID".to_string())
        })?;

        let (tx, rx) = mpsc::channel(256);
        let session_id = request
            .options
            .cache_affinity
            .provider_session_id
            .as_deref()
            .filter(|session_id| !session_id.trim().is_empty());

        let transport = request
            .options
            .openai
            .oauth_transport
            .unwrap_or(OpenAiOauthTransport::Auto);

        let session_key = session_id.map(str::to_string);
        let (turn_state, expired_session) = {
            let mut pool = self.websocket_pool.lock().await;
            let now = Instant::now();
            let expired = session_key
                .as_ref()
                .and_then(|key| pool.sessions.get(key))
                .is_some_and(|session| session.is_expired(now));
            // HTTPS-only sessions also own turn state, so prune on every request.
            pool.prune(now);
            (
                pool.turn_state(
                    session_key.as_deref(),
                    request.options.provider_turn_id.as_deref(),
                ),
                expired,
            )
        };
        let request_id = chatgpt_websocket_request_id();
        let use_cached_context = matches!(
            transport,
            OpenAiOauthTransport::Auto | OpenAiOauthTransport::WebSocketCached
        );

        let sse_req = build_sse_request(
            &self.client,
            &url,
            &auth_header,
            &account_id,
            &self.headers,
            session_id,
            &body,
        )?;
        let ws_url = resolve_chatgpt_websocket_url(&self.base_url)?;
        let ws_headers = websocket_headers(
            &auth_header,
            &account_id,
            &self.headers,
            session_id,
            &request_id,
        );

        let mut use_websocket = transport != OpenAiOauthTransport::Sse;
        let mut websocket_suppressed = false;
        let mut busy_session = false;
        let mut existing_session = None;
        let active_session_key = if let Some(key) = &session_key
            && use_websocket
        {
            let mut pool = self.websocket_pool.lock().await;
            if pool.active.contains(key) {
                busy_session = true;
                use_websocket = false;
                None
            } else if pool.suppressed_until.contains_key(key) {
                use_websocket = false;
                websocket_suppressed = true;
                None
            } else {
                existing_session = pool.sessions.remove(key);
                pool.active.insert(key.clone());
                Some(key.clone())
            }
        } else {
            None
        };
        let session_created_at = existing_session
            .as_ref()
            .map_or_else(Instant::now, |session| session.created_at);
        let websocket_reused = existing_session.is_some();
        let had_continuation = existing_session
            .as_ref()
            .and_then(|session| session.continuation.as_ref())
            .is_some();
        let websocket_body = if use_websocket {
            websocket_body_for_session(&body, existing_session.as_mut(), use_cached_context)
        } else {
            body.clone()
        };
        let continued = websocket_body.get("previous_response_id").is_some();
        let cache_decision = CacheDecision {
            transport: if use_websocket {
                mimir_types::CacheTransport::Websocket
            } else {
                mimir_types::CacheTransport::Sse
            },
            websocket_reused,
            continuation: if continued {
                mimir_types::CacheContinuation::Delta
            } else {
                mimir_types::CacheContinuation::Full
            },
            reset_reason: if busy_session {
                Some(mimir_types::CacheResetReason::BusySessionFallback)
            } else if expired_session {
                Some(mimir_types::CacheResetReason::ConnectionExpired)
            } else if websocket_suppressed {
                Some(mimir_types::CacheResetReason::WebsocketFallback)
            } else {
                (websocket_reused && had_continuation && !continued)
                    .then_some(mimir_types::CacheResetReason::RequestChangedOrHistoryNotAppendOnly)
            },
        };

        let client = self.client.clone();
        let websocket_pool = Arc::clone(&self.websocket_pool);
        Ok(CompletionStream::spawned(
            rx,
            move |transport_cancel| async move {
                let _ = tx.send(StreamEvent::CacheDecision(cache_decision)).await;
                if use_websocket {
                    Box::pin(run_with_websocket_fallback(
                        ChatGptWebSocketRun {
                            client,
                            ws_url,
                            ws_headers,
                            websocket_body,
                            full_body: body,
                            use_cached_context,
                            session_key,
                            active_session_key,
                            session_created_at,
                            existing_session,
                            websocket_pool,
                            sse_req,
                            turn_state: turn_state.clone(),
                            tx,
                        },
                        transport_cancel,
                    ))
                    .await;
                } else {
                    tokio::select! {
                        () = transport_cancel.cancelled() => {}
                        () = run_sse(client, sse_req, tx, turn_state) => {}
                    }
                }
            },
        ))
    }
}

fn build_body(
    request: &CompletionRequest,
    model: &str,
    thinking_level_map: Option<&ThinkingLevelMap>,
    body_params: &serde_json::Map<String, serde_json::Value>,
) -> serde_json::Value {
    let mut body = serde_json::json!({
        "model": model,
        "instructions": "Follow the developer instructions in the input.",
        "input": input_items(request, model),
        "store": false,
        "stream": true,
        "include": ["reasoning.encrypted_content"],
        "text": {
            "verbosity": request
                .options
                .openai
                .text_verbosity
                .unwrap_or(OpenAiTextVerbosity::Low)
                .as_str()
        },
        "tool_choice": match request.options.tool_choice {
            ToolChoice::Auto => "auto",
            ToolChoice::None => "none",
            ToolChoice::Required => "required",
        },
        "parallel_tool_calls": true,
    });
    if let Some(cache_key) = request
        .options
        .cache_affinity
        .prompt_cache_key
        .as_deref()
        .filter(|key| !key.trim().is_empty())
    {
        body["prompt_cache_key"] = serde_json::json!(clamp_openai_prompt_cache_key(cache_key));
    }

    if let Some(service_tier) = request.options.openai.service_tier {
        body["service_tier"] = serde_json::json!(service_tier.as_str());
    }
    if let Some(effort) = reasoning_effort(request, thinking_level_map) {
        body["reasoning"] = serde_json::json!({
            "effort": effort,
            "summary": request
                .options
                .openai
                .reasoning_summary
                .unwrap_or(OpenAiReasoningSummary::Auto)
                .as_str(),
        });
    }
    if !request.tools.is_empty() {
        let mut tools = crate::openai_responses_request::tool_definitions(&request.tools, None);
        for tool in &mut tools {
            tool["parameters"] = chatgpt_schema::supported_schema(&tool["parameters"]);
        }
        body["tools"] = serde_json::Value::Array(tools);
    }
    apply_body_params(
        &mut body,
        body_params,
        CHATGPT_RESPONSES_RESERVED_BODY_PARAMS,
    );
    body
}

const CHATGPT_RESPONSES_RESERVED_BODY_PARAMS: &[&str] = &[
    "model",
    "instructions",
    "input",
    "store",
    "stream",
    "tools",
    "tool_choice",
    "prompt_cache_key",
    // Continuation is host-owned, never an endpoint configuration default.
    "previous_response_id",
    "conversation",
];

fn input_items(request: &CompletionRequest, model: &str) -> Vec<serde_json::Value> {
    crate::openai_responses_request::input_items(
        request,
        model,
        crate::openai_responses_request::ResponsesConversion {
            include_system_prompt: true,
            developer_role: true,
        },
    )
}

fn reasoning_effort(
    request: &CompletionRequest,
    thinking_level_map: Option<&ThinkingLevelMap>,
) -> Option<serde_json::Value> {
    let effort = request.options.reasoning_effort?;
    thinking_level_map?.map(effort)
}

fn resolve_chatgpt_url(base_url: &str) -> String {
    let normalized = base_url.trim_end_matches('/');
    if normalized.ends_with("/codex/responses") {
        normalized.to_string()
    } else if normalized.ends_with("/codex") {
        format!("{normalized}/responses")
    } else {
        format!("{normalized}/codex/responses")
    }
}

fn resolve_chatgpt_websocket_url(base_url: &str) -> Result<String> {
    let mut url = Url::parse(&resolve_chatgpt_url(base_url))
        .map_err(|error| MimirError::Provider(error.to_string()))?;
    match url.scheme() {
        "https" => url.set_scheme("wss").map_err(|()| {
            MimirError::Provider("failed to build ChatGPT WebSocket URL".to_string())
        })?,
        "http" => url.set_scheme("ws").map_err(|()| {
            MimirError::Provider("failed to build ChatGPT WebSocket URL".to_string())
        })?,
        _ => {}
    }
    Ok(url.to_string())
}

fn chatgpt_auth_header(auth: &Auth) -> Result<String> {
    match auth {
        Auth::Bearer(token) | Auth::ApiKey(token) if !token.trim().is_empty() => {
            Ok(format!("Bearer {token}"))
        }
        Auth::Bearer(_) | Auth::ApiKey(_) | Auth::None => Err(MimirError::Auth(
            "No ChatGPT OAuth access token provided".to_string(),
        )),
    }
}

fn build_sse_request(
    client: &reqwest::Client,
    url: &str,
    auth_header: &str,
    account_id: &str,
    headers: &[HeaderSpec],
    session_id: Option<&str>,
    body: &serde_json::Value,
) -> Result<reqwest::Request> {
    let mut builder = client.post(url);
    for header in headers {
        if !is_chatgpt_owned_header(&header.name) {
            builder = builder.header(&header.name, &header.value);
        }
    }
    builder = builder
        .header("content-type", "application/json")
        .header("accept", "text/event-stream")
        .header("user-agent", CHATGPT_USER_AGENT)
        .header("authorization", auth_header)
        .header("chatgpt-account-id", account_id)
        .header("originator", ORIGINATOR)
        .header("openai-beta", SSE_BETA_HEADER);

    if let Some(session_id) = session_id {
        builder = builder
            .header("session-id", session_id)
            .header("thread-id", session_id)
            .header("x-client-request-id", uuid::Uuid::new_v4().to_string());
    }

    let body_bytes = serde_json::to_vec(body).map_err(MimirError::Json)?;
    let body_bytes =
        match zstd::stream::encode_all(body_bytes.as_slice(), REQUEST_COMPRESSION_ZSTD_LEVEL) {
            Ok(compressed) => {
                builder = builder.header("content-encoding", "zstd");
                compressed
            }
            Err(error) => {
                tracing::debug!(
                    error = %error,
                    "ChatGPT SSE request zstd compression failed; sending plain JSON"
                );
                body_bytes
            }
        };
    builder.body(body_bytes).build().map_err(MimirError::Http)
}

fn websocket_body_for_session(
    body: &serde_json::Value,
    session: Option<&mut ChatGptWebSocketSession>,
    use_cached_context: bool,
) -> serde_json::Value {
    if !use_cached_context {
        return body.clone();
    }
    let Some(session) = session else {
        return body.clone();
    };
    if let Some(cached_body) = session
        .continuation
        .as_ref()
        .and_then(|continuation| cached_websocket_body(body, continuation))
    {
        cached_body
    } else {
        session.continuation = None;
        body.clone()
    }
}

fn cached_websocket_body(
    body: &serde_json::Value,
    continuation: &ChatGptWebSocketContinuation,
) -> Option<serde_json::Value> {
    if request_body_without_input(body) != request_body_without_input(&continuation.request_body) {
        return None;
    }

    // Compare unfiltered input: stripping request-local instructions would leave old context on the server.
    let current_input = body.get("input")?.as_array()?;
    let previous_input = continuation.request_body.get("input")?.as_array()?;
    let baseline = previous_input
        .iter()
        .chain(continuation.response_items.iter())
        .collect::<Vec<_>>();
    if current_input.len() < baseline.len() {
        return None;
    }
    for (current, expected) in current_input.iter().zip(&baseline) {
        if !continuation_items_equal(current, expected) {
            return None;
        }
    }

    let mut cached = body.clone();
    let object = cached.as_object_mut()?;
    object.insert(
        "previous_response_id".to_string(),
        serde_json::Value::String(continuation.response_id.clone()),
    );
    let delta = current_input[baseline.len()..].to_vec();
    object.insert("input".to_string(), serde_json::Value::Array(delta));
    Some(cached)
}

fn continuation_items_equal(current: &serde_json::Value, expected: &serde_json::Value) -> bool {
    if current == expected {
        return true;
    }
    let mut current = current.clone();
    let mut expected = expected.clone();
    normalize_continuation_item(&mut current);
    normalize_continuation_item(&mut expected);
    current == expected
}

fn normalize_continuation_item(item: &mut serde_json::Value) {
    // ChatGPT adds fields to completed items that replay lacks; they must not force a full request.
    if item.get("type").and_then(serde_json::Value::as_str) == Some("function_call")
        && let Some(object) = item.as_object_mut()
    {
        if object.get("status").and_then(serde_json::Value::as_str) == Some("completed") {
            object.remove("status");
        }
        // Compare argument values so whitespace and key order do not discard the continuation.
        if let Some(arguments) = object
            .get("arguments")
            .and_then(serde_json::Value::as_str)
            .and_then(|text| serde_json::from_str::<serde_json::Value>(text).ok())
        {
            object.insert("arguments".to_string(), arguments);
        }
    }
    let Some(content) = item
        .get_mut("content")
        .and_then(serde_json::Value::as_array_mut)
    else {
        return;
    };
    for part in content {
        if part.get("type").and_then(serde_json::Value::as_str) == Some("output_text")
            && part
                .get("logprobs")
                .and_then(serde_json::Value::as_array)
                .is_some_and(Vec::is_empty)
            && let Some(object) = part.as_object_mut()
        {
            object.remove("logprobs");
        }
    }
}

fn request_body_without_input(body: &serde_json::Value) -> serde_json::Value {
    let mut copy = body.clone();
    if let Some(object) = copy.as_object_mut() {
        object.remove("input");
        object.remove("previous_response_id");
        // Tool choice governs this response's calls, not the cached tool definitions.
        object.remove("tool_choice");
    }
    copy
}

fn websocket_headers(
    auth_header: &str,
    account_id: &str,
    headers: &[HeaderSpec],
    session_id: Option<&str>,
    request_id: &str,
) -> Vec<(String, String)> {
    let mut values = headers
        .iter()
        .filter(|header| !is_chatgpt_owned_header(&header.name))
        .map(|header| (header.name.clone(), header.value.clone()))
        .collect::<Vec<_>>();
    set_header(&mut values, "authorization", auth_header);
    set_header(&mut values, "chatgpt-account-id", account_id);
    set_header(&mut values, "originator", ORIGINATOR);
    set_header(&mut values, "user-agent", CHATGPT_USER_AGENT);
    set_header(&mut values, "openai-beta", WEBSOCKET_BETA_HEADER);
    if let Some(session_id) = session_id {
        set_header(&mut values, "session-id", session_id);
        set_header(&mut values, "thread-id", session_id);
    }
    set_header(&mut values, "x-client-request-id", request_id);
    values
}

fn chatgpt_websocket_request_id() -> String {
    format!("mimir-{}", uuid::Uuid::new_v4())
}

#[expect(
    clippy::too_many_lines,
    reason = "the retry state machine keeps WebSocket failure, HTTP fallback, and cancellation ordering together"
)]
async fn run_with_websocket_fallback(
    run: ChatGptWebSocketRun,
    cancel: tokio_util::sync::CancellationToken,
) {
    let ChatGptWebSocketRun {
        client,
        ws_url,
        ws_headers,
        websocket_body,
        full_body,
        use_cached_context,
        session_key,
        mut active_session_key,
        mut session_created_at,
        mut existing_session,
        websocket_pool,
        sse_req,
        turn_state,
        tx,
    } = run;
    let operation = async {
        let mut attempt = 1;
        let mut attempt_body = websocket_body;
        let mut retried_missing_continuation = false;
        loop {
            let attempted_continuation = attempt_body.get("previous_response_id").is_some();
            let result = run_websocket(
                ws_url.clone(),
                ws_headers.clone(),
                attempt_body,
                existing_session.take(),
                turn_state.clone(),
                tx.clone(),
            )
            .await;

            match result {
                Ok(outcome) => {
                    if let Some(key) = &session_key {
                        websocket_pool.lock().await.store_completed(
                            key,
                            outcome,
                            &full_body,
                            use_cached_context,
                            session_created_at,
                        );
                    }
                    return;
                }
                Err(WebSocketFailure::Api(error))
                    if attempted_continuation
                        && error.is_previous_response_not_found()
                        && !retried_missing_continuation =>
                {
                    if let Some(key) = &session_key {
                        websocket_pool.lock().await.sessions.remove(key);
                    }
                    retried_missing_continuation = true;
                    attempt_body = full_body.clone();
                    existing_session = None;
                    session_created_at = Instant::now();
                    let _ = tx
                        .send(StreamEvent::CacheDecision(CacheDecision {
                            transport: mimir_types::CacheTransport::Websocket,
                            websocket_reused: false,
                            continuation: mimir_types::CacheContinuation::Full,
                            reset_reason: Some(
                                mimir_types::CacheResetReason::PreviousResponseNotFound,
                            ),
                        }))
                        .await;
                    continue;
                }
                Err(WebSocketFailure::Api(error)) => {
                    if let Some(key) = &session_key {
                        websocket_pool.lock().await.sessions.remove(key);
                    }
                    send_chatgpt_api_stream_error(&tx, &error).await;
                    return;
                }
                Err(failure) if failure.committed_output() => {
                    if let Some(key) = &session_key {
                        websocket_pool.lock().await.suppress(key);
                    }
                    send_websocket_stream_error(&tx, &failure.to_string()).await;
                    return;
                }
                Err(failure)
                    if attempt < WEBSOCKET_MAX_ATTEMPTS && !failure.fallback_immediately() =>
                {
                    tracing::warn!(
                        attempt,
                        max_attempts = WEBSOCKET_MAX_ATTEMPTS,
                        error = %failure,
                        "ChatGPT WebSocket stalled; reconnecting"
                    );
                }
                Err(failure) => {
                    tracing::warn!(
                        attempt,
                        error = %failure,
                        "ChatGPT WebSocket unavailable; falling back to HTTPS"
                    );
                    if let Some(key) = &session_key {
                        let mut pool = websocket_pool.lock().await;
                        pool.suppress(key);
                        if let Some(active_key) = active_session_key.take() {
                            pool.active.remove(&active_key);
                        }
                    }
                    let _ = tx
                        .send(StreamEvent::CacheDecision(CacheDecision {
                            transport: mimir_types::CacheTransport::Sse,
                            websocket_reused: false,
                            continuation: mimir_types::CacheContinuation::Full,
                            reset_reason: Some(mimir_types::CacheResetReason::WebsocketFallback),
                        }))
                        .await;
                    run_sse(client, sse_req, tx, turn_state).await;
                    return;
                }
            }

            attempt += 1;
            attempt_body = full_body.clone();
            session_created_at = Instant::now();
            let _ = tx
                .send(StreamEvent::CacheDecision(CacheDecision {
                    transport: mimir_types::CacheTransport::Websocket,
                    websocket_reused: false,
                    continuation: mimir_types::CacheContinuation::Full,
                    reset_reason: Some(mimir_types::CacheResetReason::WebsocketRetry),
                }))
                .await;
            tokio::time::sleep(WEBSOCKET_RETRY_DELAY).await;
        }
    };
    let cancelled = tokio::select! {
        () = cancel.cancelled() => true,
        () = operation => false,
    };
    if let Some(key) = active_session_key {
        websocket_pool.lock().await.release(&key, cancelled);
    }
}

struct BufferedStreamEvents {
    tx: mpsc::Sender<StreamEvent>,
    pending: Vec<StreamEvent>,
    semantic_output: bool,
}

impl BufferedStreamEvents {
    fn new(tx: mpsc::Sender<StreamEvent>) -> Self {
        Self {
            tx,
            pending: Vec::new(),
            semantic_output: false,
        }
    }

    fn semantic_output(&self) -> bool {
        self.semantic_output
    }

    async fn send(&mut self, event: StreamEvent) -> std::result::Result<(), ()> {
        if self.semantic_output || matches!(&event, StreamEvent::Error { .. }) {
            return self.tx.send(event).await.map_err(|_| ());
        }
        if !event.commits_output() {
            self.pending.push(event);
            return Ok(());
        }

        self.semantic_output = true;
        for pending in self.pending.drain(..) {
            self.tx.send(pending).await.map_err(|_| ())?;
        }
        self.tx.send(event).await.map_err(|_| ())
    }
}

fn websocket_receive_timeout(
    response_started: bool,
    response_deadline: tokio::time::Instant,
) -> Duration {
    if response_started {
        STREAM_IDLE_TIMEOUT
    } else {
        response_deadline.saturating_duration_since(tokio::time::Instant::now())
    }
}

fn is_response_acknowledgement(json: &serde_json::Value) -> bool {
    json.get("type")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|event_type| event_type.starts_with("response."))
}

async fn run_websocket(
    url: String,
    headers: Vec<(String, String)>,
    body: serde_json::Value,
    existing_session: Option<ChatGptWebSocketSession>,
    turn_state: Option<Arc<OnceLock<String>>>,
    tx: mpsc::Sender<StreamEvent>,
) -> std::result::Result<ChatGptWebSocketOutcome, WebSocketFailure> {
    let mut socket = if let Some(session) = existing_session {
        session.socket
    } else {
        connect_chatgpt_websocket(&url, &headers, turn_state.as_deref()).await?
    };
    tokio::time::timeout(
        WEBSOCKET_CONNECT_TIMEOUT,
        socket.send(WsMessage::Text(
            websocket_create_message_with_turn_state(body, turn_state.as_deref())
                .to_string()
                .into(),
        )),
    )
    .await
    .map_err(|_| WebSocketFailure::before_output("ChatGPT WebSocket request send timed out"))?
    .map_err(|error| WebSocketFailure::before_output(error.to_string()))?;

    let mut state = OpenAiResponsesStreamState::default();
    let mut events = BufferedStreamEvents::new(tx);
    let mut response_started = false;
    let response_deadline = tokio::time::Instant::now() + WEBSOCKET_ACK_TIMEOUT;

    loop {
        let timeout = websocket_receive_timeout(response_started, response_deadline);
        let message = tokio::time::timeout(timeout, socket.next())
            .await
            .map_err(|_| {
                websocket_failure(
                    if response_started {
                        "ChatGPT WebSocket stream timed out"
                    } else {
                        "ChatGPT WebSocket did not acknowledge the request before its deadline"
                    },
                    events.semantic_output(),
                )
            })?;
        let Some(message) = message else {
            return Err(websocket_failure(
                "ChatGPT WebSocket closed before completion",
                events.semantic_output(),
            ));
        };

        let text = match message {
            Ok(WsMessage::Text(text)) => text.to_string(),
            Ok(WsMessage::Binary(bytes)) => String::from_utf8_lossy(&bytes).into_owned(),
            Ok(WsMessage::Close(_)) => {
                return Err(websocket_failure(
                    "ChatGPT WebSocket closed before completion",
                    events.semantic_output(),
                ));
            }
            Ok(WsMessage::Ping(payload)) => {
                let timeout = websocket_receive_timeout(response_started, response_deadline);
                tokio::time::timeout(timeout, socket.send(WsMessage::Pong(payload)))
                    .await
                    .map_err(|_| {
                        websocket_failure(
                            "ChatGPT WebSocket Pong send timed out",
                            events.semantic_output(),
                        )
                    })?
                    .map_err(|error| {
                        websocket_failure(error.to_string(), events.semantic_output())
                    })?;
                continue;
            }
            Ok(WsMessage::Pong(_) | WsMessage::Frame(_)) => continue,
            Err(error) => {
                return Err(websocket_failure(
                    error.to_string(),
                    events.semantic_output(),
                ));
            }
        };

        let json = serde_json::from_str::<serde_json::Value>(&text).map_err(|error| {
            websocket_failure(
                format!("Invalid ChatGPT WebSocket JSON: {error}"),
                events.semantic_output(),
            )
        })?;
        capture_event_turn_state(&json, turn_state.as_deref());
        if let Some(error) = chatgpt_websocket_event_error(&json) {
            if error.is_websocket_connection_limit() && !events.semantic_output() {
                return Err(WebSocketFailure::before_output(error.to_string()));
            }
            return Err(WebSocketFailure::Api(error));
        }
        response_started |= is_response_acknowledgement(&json);
        let finished = parse_websocket_event(&json, &mut state, &mut events).await?;
        if finished {
            return Ok(ChatGptWebSocketOutcome {
                response_id: state.response_id.clone(),
                response_items: state.completed_items.clone(),
                socket,
            });
        }
    }
}

async fn parse_websocket_event(
    json: &serde_json::Value,
    state: &mut OpenAiResponsesStreamState,
    events: &mut BufferedStreamEvents,
) -> std::result::Result<bool, WebSocketFailure> {
    let parsed = parse_json_stream_event(json, state);
    for event in parsed.events {
        let committed_output = events.semantic_output();
        events.send(event).await.map_err(|()| {
            websocket_failure("ChatGPT WebSocket consumer closed", committed_output)
        })?;
    }
    Ok(parsed.terminal)
}

async fn connect_chatgpt_websocket(
    url: &str,
    headers: &[(String, String)],
    turn_state: Option<&OnceLock<String>>,
) -> std::result::Result<ChatGptWebSocket, WebSocketFailure> {
    let request = websocket_request_with_turn_state(url, headers, turn_state)
        .map_err(|error| WebSocketFailure::before_output(error.to_string()))?;
    let connect = connect_async_tls_with_config(request, None, false, None);
    match tokio::time::timeout(WEBSOCKET_CONNECT_TIMEOUT, connect).await {
        Ok(Ok((socket, response))) => {
            if let Some(turn_state) = turn_state
                && let Some(value) = response
                    .headers()
                    .get(X_CHATGPT_TURN_STATE_HEADER)
                    .and_then(|value| value.to_str().ok())
            {
                let _ = turn_state.set(value.to_string());
            }
            Ok(socket)
        }
        Ok(Err(error)) => {
            if matches!(
                &error,
                tokio_tungstenite::tungstenite::Error::Http(response)
                    if response.status().as_u16() == 426
            ) {
                Err(WebSocketFailure::Fallback(error.to_string()))
            } else {
                Err(WebSocketFailure::before_output(error.to_string()))
            }
        }
        Err(_) => Err(WebSocketFailure::before_output(format!(
            "ChatGPT WebSocket connect timed out after {:.1}s",
            WEBSOCKET_CONNECT_TIMEOUT.as_secs_f64()
        ))),
    }
}

fn websocket_create_message(mut body: serde_json::Value) -> serde_json::Value {
    if let serde_json::Value::Object(ref mut object) = body {
        object.insert(
            "type".to_string(),
            serde_json::Value::String("response.create".to_string()),
        );
        body
    } else {
        serde_json::json!({
            "type": "response.create",
            "input": body,
        })
    }
}

fn websocket_create_message_with_turn_state(
    body: serde_json::Value,
    turn_state: Option<&OnceLock<String>>,
) -> serde_json::Value {
    let mut message = websocket_create_message(body);
    if let Some(value) = turn_state.and_then(OnceLock::get)
        && let Some(object) = message.as_object_mut()
    {
        let metadata = object
            .entry("client_metadata")
            .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
        if let Some(metadata) = metadata.as_object_mut() {
            metadata.insert(
                X_CHATGPT_TURN_STATE_HEADER.to_string(),
                serde_json::Value::String(value.clone()),
            );
        }
    }
    message
}

fn websocket_request_with_turn_state(
    url: &str,
    headers: &[(String, String)],
    turn_state: Option<&OnceLock<String>>,
) -> Result<WsRequest<()>> {
    let mut request = websocket_request(url, headers)?;
    if let Some(value) = turn_state.and_then(OnceLock::get) {
        let value = HeaderValue::from_str(value)
            .map_err(|error| MimirError::Provider(error.to_string()))?;
        request
            .headers_mut()
            .insert(HeaderName::from_static(X_CHATGPT_TURN_STATE_HEADER), value);
    }
    Ok(request)
}

fn capture_event_turn_state(json: &serde_json::Value, turn_state: Option<&OnceLock<String>>) {
    let Some(turn_state) = turn_state else {
        return;
    };
    let Some(headers) = json.get("headers").and_then(serde_json::Value::as_object) else {
        return;
    };
    let value = headers.iter().find_map(|(name, value)| {
        name.eq_ignore_ascii_case(X_CHATGPT_TURN_STATE_HEADER)
            .then(|| value.as_str())
            .flatten()
    });
    if let Some(value) = value {
        let _ = turn_state.set(value.to_string());
    }
}

async fn send_websocket_stream_error(tx: &mpsc::Sender<StreamEvent>, message: &str) {
    crate::provider_http::send_stream_error(
        tx,
        crate::provider_http::stream_failure(message, true),
    )
    .await;
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ChatGptApiStreamError {
    code: Option<String>,
    message: String,
}

impl ChatGptApiStreamError {
    fn new(code: Option<String>, message: String) -> Self {
        Self { code, message }
    }

    fn is_websocket_connection_limit(&self) -> bool {
        self.code.as_deref() == Some("websocket_connection_limit_reached")
    }

    fn is_previous_response_not_found(&self) -> bool {
        self.code.as_deref() == Some("previous_response_not_found")
    }
}

impl std::fmt::Display for ChatGptApiStreamError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(code) = &self.code {
            write!(
                formatter,
                "ChatGPT error ({code}): {message}",
                message = self.message
            )
        } else {
            write!(
                formatter,
                "ChatGPT error: {message}",
                message = self.message
            )
        }
    }
}

fn chatgpt_websocket_event_error(json: &serde_json::Value) -> Option<ChatGptApiStreamError> {
    match json["type"].as_str()? {
        "error" => {
            let code = json["code"]
                .as_str()
                .or_else(|| json["error"]["code"].as_str())
                .map(str::to_string);
            let message = json["message"]
                .as_str()
                .or_else(|| json["error"]["message"].as_str())
                .map(str::to_string)
                .or_else(|| code.clone())
                .unwrap_or_else(|| json.to_string());
            Some(ChatGptApiStreamError::new(code, message))
        }
        "response.failed" => {
            let response_error = &json["response"]["error"];
            let code = response_error["code"].as_str().map(str::to_string);
            let message = response_error["message"]
                .as_str()
                .map_or_else(|| "ChatGPT response failed".to_string(), str::to_string);
            Some(ChatGptApiStreamError::new(code, message))
        }
        _ => None,
    }
}

async fn send_chatgpt_api_stream_error(
    tx: &mpsc::Sender<StreamEvent>,
    error: &ChatGptApiStreamError,
) {
    crate::provider_http::send_stream_error(
        tx,
        crate::provider_http::stream_failure(error.to_string(), false),
    )
    .await;
}

#[derive(Debug)]
enum WebSocketFailure {
    BeforeOutput(String),
    AfterOutput(String),
    Fallback(String),
    Api(ChatGptApiStreamError),
}

impl WebSocketFailure {
    fn before_output(message: impl Into<String>) -> Self {
        Self::BeforeOutput(message.into())
    }

    fn committed_output(&self) -> bool {
        matches!(self, Self::AfterOutput(_))
    }

    fn fallback_immediately(&self) -> bool {
        matches!(self, Self::Fallback(_))
    }
}

impl std::fmt::Display for WebSocketFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BeforeOutput(message) | Self::AfterOutput(message) | Self::Fallback(message) => {
                formatter.write_str(message)
            }
            Self::Api(error) => write!(formatter, "{error}"),
        }
    }
}

fn websocket_failure(message: impl Into<String>, committed_output: bool) -> WebSocketFailure {
    let message = message.into();
    if committed_output {
        WebSocketFailure::AfterOutput(message)
    } else {
        WebSocketFailure::BeforeOutput(message)
    }
}
fn is_chatgpt_owned_header(name: &str) -> bool {
    [
        "accept",
        "authorization",
        "chatgpt-account-id",
        "content-type",
        "openai-beta",
        "originator",
        "session-id",
        "user-agent",
        "x-client-request-id",
        X_CHATGPT_TURN_STATE_HEADER,
    ]
    .iter()
    .any(|header| header.eq_ignore_ascii_case(name))
}

fn set_header(headers: &mut Vec<(String, String)>, name: &str, value: &str) {
    if let Some((_, existing)) = headers
        .iter_mut()
        .find(|(header_name, _)| header_name.eq_ignore_ascii_case(name))
    {
        *existing = value.to_string();
    } else {
        headers.push((name.to_string(), value.to_string()));
    }
}

fn websocket_request(url: &str, headers: &[(String, String)]) -> Result<WsRequest<()>> {
    let mut request = url
        .into_client_request()
        .map_err(|error| MimirError::Provider(error.to_string()))?;
    for (name, value) in headers {
        let name = HeaderName::from_bytes(name.as_bytes())
            .map_err(|error| MimirError::Provider(error.to_string()))?;
        let value = HeaderValue::from_str(value)
            .map_err(|error| MimirError::Provider(error.to_string()))?;
        request.headers_mut().insert(name, value);
    }
    Ok(request)
}

async fn run_sse(
    client: reqwest::Client,
    mut req: reqwest::Request,
    tx: mpsc::Sender<StreamEvent>,
    turn_state: Option<Arc<OnceLock<String>>>,
) {
    if let Some(value) = turn_state.as_deref().and_then(OnceLock::get)
        && let Ok(value) = reqwest::header::HeaderValue::from_str(value)
    {
        req.headers_mut().insert(X_CHATGPT_TURN_STATE_HEADER, value);
    }
    let Some(response) = crate::provider_http::execute_stream_request_with_timeout(
        &client,
        req,
        &tx,
        "ChatGPT SSE",
        CHATGPT_RESPONSE_HEADER_TIMEOUT,
    )
    .await
    else {
        return;
    };
    if let Some(turn_state) = turn_state
        && let Some(value) = response
            .headers()
            .get(X_CHATGPT_TURN_STATE_HEADER)
            .and_then(|value| value.to_str().ok())
    {
        let _ = turn_state.set(value.to_string());
    }
    if !response.status().is_success() {
        crate::provider_http::send_http_error(
            &tx,
            response,
            crate::provider_http::provider_response_failure,
        )
        .await;
        return;
    }
    parse_byte_stream(response.bytes_stream(), tx, STREAM_IDLE_TIMEOUT).await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;

    #[test]
    fn chatgpt_tool_parameters_drop_keywords_chatgpt_models_reject() {
        let mut request = CompletionRequest::new("gpt-6.2-sol");
        request.tools.push(ToolDefinition {
            name: "agent".to_string(),
            description: "Launch a worker".to_string(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "depends_on": {"type": "array", "uniqueItems": true, "items": {"type": "string"}}
                }
            }),
        });

        let body = build_body(&request, "gpt-6.2-sol", None, &serde_json::Map::new());

        assert_eq!(
            body["tools"][0]["parameters"]["properties"]["depends_on"],
            serde_json::json!({"type": "array", "items": {"type": "string"}})
        );
        assert_eq!(
            request.tools[0].input_schema["properties"]["depends_on"]["uniqueItems"], true,
            "the tool's own schema is unchanged"
        );
    }

    #[test]
    fn builds_chatgpt_request_body_with_required_fields() {
        let mut request = CompletionRequest::new("gpt-5.5");
        request.instructions.stable = Some("system prompt".to_string());
        request.messages.push(Message::User(UserMessage {
            content: MessageContent::Text("hello".to_string()),

            details: serde_json::Value::Null,
        }));
        request.options.thinking_budget = Some(2_000);
        request.options.cache_affinity.prompt_cache_key = Some("cache-key".to_string());
        request.options.openai.reasoning_summary = Some(OpenAiReasoningSummary::Detailed);
        request.options.openai.text_verbosity = Some(OpenAiTextVerbosity::High);
        request.options.openai.service_tier = Some(OpenAiServiceTier::Priority);
        request.tools.push(ToolDefinition {
            name: "read_file".to_string(),
            description: "Read a file".to_string(),
            input_schema: serde_json::json!({ "type": "object" }),
        });

        request.temperature = Some(0.0);
        let map = ThinkingLevelMap::canonical();
        request.options.reasoning_effort = Some(ReasoningEffort::Low);

        let body = build_body(&request, "gpt-5.5", Some(&map), &serde_json::Map::new());

        assert_eq!(body["model"], "gpt-5.5");
        assert_eq!(
            body["instructions"],
            "Follow the developer instructions in the input."
        );
        assert_eq!(body["store"], false);
        assert_eq!(body["stream"], true);
        assert_eq!(body["text"]["verbosity"], "high");
        assert_eq!(body["tool_choice"], "auto");
        assert_eq!(body["parallel_tool_calls"], true);
        assert_eq!(body["prompt_cache_key"], "cache-key");
        assert_eq!(body["reasoning"]["effort"], "low");
        assert_eq!(body["reasoning"]["summary"], "detailed");
        assert_eq!(body["service_tier"], "priority");
        assert!(body["tools"][0].get("strict").is_none());
        assert_eq!(body["include"][0], "reasoning.encrypted_content");
        assert_eq!(body["input"][0]["role"], "developer");
        assert_eq!(body["input"][0]["content"][0]["text"], "system prompt");
        assert_eq!(body["input"][1]["role"], "user");

        assert!(body.get("max_output_tokens").is_none());

        assert!(body.get("temperature").is_none());
    }

    #[test]
    fn chatgpt_turn_state_is_first_writer_wins_and_replayed_on_websocket_requests() {
        let state = OnceLock::new();
        capture_event_turn_state(
            &serde_json::json!({
                "headers": { "X-Codex-Turn-State": "first" }
            }),
            Some(&state),
        );
        capture_event_turn_state(
            &serde_json::json!({
                "headers": { "x-codex-turn-state": "second" }
            }),
            Some(&state),
        );
        let request = websocket_request_with_turn_state(
            "wss://chatgpt.com/backend-api/codex/responses",
            &[],
            Some(&state),
        )
        .expect("websocket request");

        assert_eq!(state.get().map(String::as_str), Some("first"));
        assert_eq!(request.headers()[X_CHATGPT_TURN_STATE_HEADER], "first");
        let message = websocket_create_message_with_turn_state(
            serde_json::json!({"model": "gpt-5.6"}),
            Some(&state),
        );
        assert_eq!(
            message["client_metadata"][X_CHATGPT_TURN_STATE_HEADER],
            "first"
        );
    }

    #[test]
    fn inactive_turn_states_expire_but_active_operations_survive() {
        let mut pool = ChatGptWebSocketPool::default();
        let idle = pool.turn_state(Some("idle"), Some("turn")).unwrap();
        drop(idle);
        let leased = pool.turn_state(Some("leased"), Some("turn")).unwrap();
        let active = pool.turn_state(Some("active"), Some("turn")).unwrap();
        drop(active);
        pool.active.insert("active".into());
        let later = Instant::now() + SESSION_WEBSOCKET_CACHE_TTL + Duration::from_secs(1);
        pool.prune(later);
        assert!(!pool.turn_states.contains_key("idle"));
        assert!(pool.turn_states.contains_key("leased"));
        assert!(pool.turn_states.contains_key("active"));
        drop(leased);
        pool.active.clear();
        pool.prune(later);
        assert!(pool.turn_states.is_empty());
    }

    #[test]
    fn gpt_5_6_chatgpt_omits_unsupported_prompt_cache_breakpoint() {
        let mut request = CompletionRequest::new("gpt-5.6");
        request.instructions.stable = Some("stable contract".to_string());
        request.instructions.request_local = Some("current mode".to_string());
        request.messages.push(Message::user("current task"));
        request.options.prompt_cache_breakpoint = false;

        let body = build_body(
            &request,
            "gpt-5.6",
            Some(&ThinkingLevelMap::canonical()),
            &serde_json::Map::new(),
        );
        let input = body["input"].as_array().expect("input should be an array");

        assert_eq!(input[0]["role"], "developer");
        assert!(
            input[0]["content"][0]
                .get("prompt_cache_breakpoint")
                .is_none()
        );
        assert_eq!(input[1]["role"], "user");
        assert_eq!(input[2]["role"], "developer");
        assert_eq!(
            input[2],
            message_item(
                "developer",
                "input_text",
                &request.request_local_instructions().unwrap(),
            )
        );
        assert!(
            input[2]["content"][0]
                .get("prompt_cache_breakpoint")
                .is_none()
        );
        assert!(body.get("prompt_cache_options").is_none());
    }
    #[test]
    fn chatgpt_history_matches_expected_wire_payload() {
        let mut request = CompletionRequest::new("gpt-5.5");
        request.messages.push(Message::user("hello"));
        request.messages.push(Message::assistant_blocks(vec![
            ContentBlock::Text {
                text: "hi".to_string(),
                provider_metadata: ProviderMetadata::openai_responses(
                    "msg_provider_item_1",
                    Some(OpenAiResponsesPhase::FinalAnswer),
                ),
            },
            ContentBlock::ToolCall {
                raw_arguments: None,
                invocation: None,
                id: "call_1".to_string(),
                name: "read_file".to_string(),
                arguments: serde_json::json!({"path": "src/lib.rs"}),
                provider_data: serde_json::Value::Null,
                provider_metadata: ProviderMetadata::openai_responses("fc_provider_item_1", None),
            },
        ]));
        request
            .messages
            .push(Message::tool_result("call_1", "read_file", "done", false));

        let chatgpt = build_body(&request, "gpt-5.5", None, &serde_json::Map::new());
        assert_eq!(
            chatgpt["input"],
            serde_json::json!([
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": "hello"}]
                },
                {
                    "type": "message",
                    "id": "msg_provider_item_1",
                    "role": "assistant",
                    "status": "completed",
                    "phase": "final_answer",
                    "content": [{
                        "type": "output_text",
                        "text": "hi",
                        "annotations": []
                    }]
                },
                {
                    "type": "function_call",
                    "id": "fc_provider_item_1",
                    "call_id": "call_1",
                    "name": "read_file",
                    "arguments": "{\"path\":\"src/lib.rs\"}"
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "done"
                }
            ])
        );
    }

    #[test]
    fn gpt_5_6_chatgpt_supports_native_max_reasoning() {
        let mut request = CompletionRequest::new("gpt-5.6-terra");
        request.options.reasoning_effort = Some(ReasoningEffort::Max);
        let map = ThinkingLevelMap::from_effort_values(["low", "medium", "high", "xhigh", "max"]);

        let body = build_body(
            &request,
            "gpt-5.6-terra",
            Some(&map),
            &serde_json::Map::new(),
        );

        assert_eq!(body["reasoning"]["effort"], "max");
    }

    #[test]
    fn chatgpt_user_image_blocks_are_sent_as_input_images() {
        let mut request = CompletionRequest::new("gpt-5.5");
        request.messages.push(Message::user_blocks(vec![
            ContentBlock::DisplayText {
                text: "look [Image #1]".to_string(),
            },
            ContentBlock::ModelContext {
                text: "look [Image #1]".to_string(),
            },
            ContentBlock::Image {
                source: ImageSource {
                    source_type: "base64".to_string(),
                    media_type: Some("image/png".to_string()),
                    data: Some("abc123".to_string()),
                    url: None,

                    detail: Some(mimir_types::ImageDetail::High),
                },
            },
        ]));

        let body = build_body(&request, "gpt-5.5", None, &serde_json::Map::new());

        assert_eq!(body["input"][0]["content"][0]["type"], "input_text");
        assert_eq!(body["input"][0]["content"][0]["text"], "look [Image #1]");
        assert_eq!(body["input"][0]["content"][1]["type"], "input_image");
        assert_eq!(
            body["input"][0]["content"][1]["image_url"],
            "data:image/png;base64,abc123"
        );

        assert_eq!(body["input"][0]["content"][1]["detail"], "high");
    }

    #[test]
    fn chatgpt_body_params_cannot_inject_continuation() {
        let mut request = CompletionRequest::new("gpt-5.5");
        request.messages.push(Message::user("Full explicit input"));
        request.options.cache_affinity.prompt_cache_key = Some("shared-prefix".into());
        for conversation in [
            serde_json::json!("conv-config"),
            serde_json::json!({"id": "conv-config"}),
        ] {
            let params = serde_json::json!({
                "previous_response_id": "resp-config",
                "conversation": conversation,
                "prompt_cache_key": "config-cache"
            });
            let body = build_body(&request, "gpt-5.5", None, params.as_object().unwrap());
            assert!(body.get("previous_response_id").is_none());
            assert!(body.get("conversation").is_none());
            assert_eq!(body["prompt_cache_key"], "shared-prefix");
            assert_eq!(
                body["input"][0]["content"][0]["text"],
                "Full explicit input"
            );

            // No pooled session: cache affinity alone must not activate continuation.
            assert_eq!(websocket_body_for_session(&body, None, true), body);
            let continuation = ChatGptWebSocketContinuation {
                request_body: body.clone(),
                response_id: "resp-host".into(),
                response_items: Vec::new(),
            };
            request.messages.push(Message::user("Follow-up"));
            let next = build_body(&request, "gpt-5.5", None, params.as_object().unwrap());
            let cached = cached_websocket_body(&next, &continuation).unwrap();
            assert_eq!(cached["previous_response_id"], "resp-host");
            assert_eq!(cached["input"].as_array().unwrap().len(), 1);
            assert!(cached.get("conversation").is_none());
            request.messages.pop();
        }
    }

    #[test]
    fn clamps_chatgpt_prompt_cache_key_to_openai_limit() {
        let mut request = CompletionRequest::new("gpt-5.5");
        request.options.cache_affinity.prompt_cache_key = Some("a".repeat(80));

        let body = build_body(&request, "gpt-5.5", None, &serde_json::Map::new());

        assert_eq!(
            body["prompt_cache_key"].as_str().unwrap().chars().count(),
            64
        );
    }

    #[test]
    fn cached_websocket_body_uses_previous_response_id_and_input_delta() {
        let last_request_body = serde_json::json!({
            "model": "gpt-5.5",
            "input": [{"role": "user", "content": "one"}],
            "store": false
        });
        let last_response_item = serde_json::json!({
            "type": "message",
            "id": "msg-1",
            "content": [{"type": "output_text", "text": "two"}]
        });
        let continuation = ChatGptWebSocketContinuation {
            request_body: last_request_body.clone(),
            response_id: "resp-1".to_string(),
            response_items: vec![last_response_item.clone()],
        };
        let body = serde_json::json!({
            "model": "gpt-5.5",
            "input": [
                {"role": "user", "content": "one"},
                last_response_item,
                {"role": "user", "content": "three"}
            ],
            "store": false
        });

        let cached = cached_websocket_body(&body, &continuation).expect("body should extend cache");

        assert_eq!(cached["previous_response_id"], "resp-1");
        assert_eq!(cached["input"].as_array().unwrap().len(), 1);
        assert_eq!(cached["input"][0]["content"], "three");
    }

    #[test]
    fn cached_websocket_body_can_disable_tools_without_replacing_the_prefix() {
        let tool = serde_json::json!({
            "type": "function", "name": "read_file", "parameters": {"type": "object"}
        });
        let previous = serde_json::json!({
            "model": "gpt-5.6-luna",
            "tools": [tool],
            "tool_choice": "auto",
            "input": [{"role": "user", "content": "Do the work"}]
        });
        let continuation = ChatGptWebSocketContinuation {
            request_body: previous.clone(),
            response_id: "resp-work".to_string(),
            response_items: Vec::new(),
        };
        let mut closing = previous;
        closing["tool_choice"] = serde_json::json!("none");
        closing["input"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "role": "user", "content": "Summarize the verified outcome"
            }));

        let cached = cached_websocket_body(&closing, &continuation).unwrap();
        assert_eq!(cached["previous_response_id"], "resp-work");
        assert_eq!(cached["tool_choice"], "none");
        assert_eq!(cached["tools"], closing["tools"]);
        assert_eq!(cached["input"].as_array().unwrap().len(), 1);

        closing["tools"] = serde_json::json!([]);
        assert!(cached_websocket_body(&closing, &continuation).is_none());
    }

    #[test]
    fn cached_websocket_body_rejects_replacing_request_local_context() {
        let previous_user = message_item("user", "input_text", "one");
        let previous_context = message_item(
            "developer",
            "input_text",
            &format!("{REQUEST_LOCAL_CONTEXT_PREFIX} (current request only):\nold"),
        );
        let last_response_item = serde_json::json!({
            "type": "message",
            "id": "msg-1",
            "content": [{"type": "output_text", "text": "two"}]
        });
        let continuation = ChatGptWebSocketContinuation {
            request_body: serde_json::json!({
                "model": "gpt-5.5",
                "input": [previous_user.clone(), previous_context],
                "store": false
            }),
            response_id: "resp-1".to_string(),
            response_items: vec![last_response_item.clone()],
        };
        let current_user = message_item("user", "input_text", "three");
        let current_context = message_item(
            "developer",
            "input_text",
            &format!("{REQUEST_LOCAL_CONTEXT_PREFIX} (current request only):\nnew"),
        );
        let body = serde_json::json!({
            "model": "gpt-5.5",
            "input": [
                previous_user,
                last_response_item,
                current_user,
                current_context
            ],
            "store": false
        });

        // Chaining would retain `old` on the server although the canonical input contains only `new`.
        assert!(cached_websocket_body(&body, &continuation).is_none());

        // Appending would retain an extra copy of the old block.
        let mut repeated = body;
        repeated["input"][3] = continuation.request_body["input"][1].clone();
        assert!(cached_websocket_body(&repeated, &continuation).is_none());
    }

    #[test]
    fn cached_websocket_body_reconstructs_retained_developer_history_exactly() {
        let user = message_item("user", "input_text", "one");
        let context = message_item(
            "developer",
            "input_text",
            &format!("{REQUEST_LOCAL_CONTEXT_PREFIX}: explicitly retained history"),
        );
        let response = message_item("assistant", "output_text", "two");
        let continuation = ChatGptWebSocketContinuation {
            request_body: serde_json::json!({
                "model": "gpt-5.5",
                "input": [user.clone(), context.clone()],
                "store": false
            }),
            response_id: "resp-1".to_string(),
            response_items: vec![response.clone()],
        };
        let next = message_item("user", "input_text", "three");
        let body = serde_json::json!({
            "model": "gpt-5.5",
            "input": [user, context, response, next.clone()],
            "store": false
        });
        let cached = cached_websocket_body(&body, &continuation)
            .expect("explicitly retained input remains append-only");
        let mut server_input = continuation.request_body["input"]
            .as_array()
            .unwrap()
            .clone();
        server_input.extend(continuation.response_items);
        server_input.extend(cached["input"].as_array().unwrap().iter().cloned());
        assert_eq!(server_input, *body["input"].as_array().unwrap());
        assert_eq!(cached["input"], serde_json::json!([next]));
    }

    #[test]
    fn cached_websocket_body_accepts_cosmetic_function_call_differences() {
        let previous_user = message_item("user", "input_text", "one");
        let current_call = serde_json::json!({
            "type": "function_call",
            "id": "fc-1",
            "call_id": "call-1",
            "name": "read_file",
            "arguments": r#"{"path":"a b","range":[1,2]}"#
        });
        let mut server_call = current_call.clone();
        server_call["status"] = serde_json::json!("completed");
        server_call["arguments"] = serde_json::json!(r#"{ "range": [1, 2], "path": "a b" }"#);
        let continuation = ChatGptWebSocketContinuation {
            request_body: serde_json::json!({
                "model": "gpt-5.5",
                "input": [previous_user.clone()],
                "store": false
            }),
            response_id: "resp-1".to_string(),
            response_items: vec![server_call],
        };
        let mut body = serde_json::json!({
            "model": "gpt-5.5",
            "input": [previous_user, current_call, {"type": "function_call_output", "call_id": "call-1", "output": "ok"}],
            "store": false
        });

        let cached = cached_websocket_body(&body, &continuation)
            .expect("status and JSON formatting are cosmetic");
        assert_eq!(cached["previous_response_id"], "resp-1");
        assert_eq!(cached["input"].as_array().map(Vec::len), Some(1));

        body["input"][1]["arguments"] = serde_json::json!(r#"{"path":"ab","range":[1,2]}"#);
        assert!(cached_websocket_body(&body, &continuation).is_none());
    }

    #[test]
    fn cached_websocket_body_rejects_removing_request_local_context() {
        let previous_user = message_item("user", "input_text", "one");
        let previous_context = message_item(
            "developer",
            "input_text",
            &format!("{REQUEST_LOCAL_CONTEXT_PREFIX} (current request only):\nold"),
        );
        let last_response_item = serde_json::json!({
            "type": "message",
            "id": "msg-1",
            "content": [{"type": "output_text", "text": "two"}]
        });
        let continuation = ChatGptWebSocketContinuation {
            request_body: serde_json::json!({
                "model": "gpt-5.5",
                "input": [previous_user.clone(), previous_context],
                "store": false
            }),
            response_id: "resp-1".to_string(),
            response_items: vec![last_response_item.clone()],
        };
        let body = serde_json::json!({
            "model": "gpt-5.5",
            "input": [
                previous_user,
                last_response_item,
                message_item("user", "input_text", "three")
            ],
            "store": false
        });

        assert!(cached_websocket_body(&body, &continuation).is_none());
    }

    #[test]
    fn sse_request_uses_required_chatgpt_headers_and_session_identity() {
        let client = reqwest::Client::new();
        let request = build_sse_request(
            &client,
            "https://chatgpt.com/backend-api/codex/responses",
            "Bearer token",
            "acct-1",
            &[HeaderSpec {
                name: "openai-beta".to_string(),
                value: "caller-value".to_string(),
            }],
            Some("session-1"),
            &serde_json::json!({ "model": "gpt-5.5" }),
        )
        .unwrap();
        let headers = request.headers();

        assert_eq!(headers["authorization"], "Bearer token");
        assert_eq!(headers["chatgpt-account-id"], "acct-1");
        assert_eq!(headers["originator"], "codex_cli_rs");
        assert_eq!(headers["openai-beta"], SSE_BETA_HEADER);
        assert_eq!(headers["accept"], "text/event-stream");
        assert_eq!(headers["user-agent"], "codex_cli_rs");
        assert_eq!(headers["session-id"], "session-1");
        assert_eq!(headers["thread-id"], "session-1");
        assert_ne!(headers["x-client-request-id"], "session-1");
        assert_eq!(headers["content-encoding"], "zstd");
        let compressed = request
            .body()
            .and_then(reqwest::Body::as_bytes)
            .expect("zstd request body should be buffered");
        let decoded = zstd::stream::decode_all(compressed).expect("body should decompress");
        let json: serde_json::Value =
            serde_json::from_slice(&decoded).expect("body should be JSON");
        assert_eq!(json["model"], "gpt-5.5");
    }

    #[test]
    fn builds_websocket_url_and_headers() {
        assert_eq!(
            resolve_chatgpt_websocket_url("https://chatgpt.com/backend-api").unwrap(),
            "wss://chatgpt.com/backend-api/codex/responses"
        );

        let request = websocket_request(
            "wss://chatgpt.com/backend-api/codex/responses",
            &websocket_headers(
                "Bearer token",
                "acct-1",
                &[],
                Some("session-1"),
                "request-1",
            ),
        )
        .unwrap();

        assert_eq!(request.headers()["authorization"], "Bearer token");
        assert_eq!(request.headers()["chatgpt-account-id"], "acct-1");
        assert_eq!(request.headers()["originator"], "codex_cli_rs");
        assert_eq!(request.headers()["openai-beta"], WEBSOCKET_BETA_HEADER);

        assert_eq!(request.headers()["user-agent"], "codex_cli_rs");
        assert_eq!(request.headers()["session-id"], "session-1");
        assert_eq!(request.headers()["thread-id"], "session-1");
        assert_eq!(request.headers()["x-client-request-id"], "request-1");
        assert_eq!(request.headers()["upgrade"], "websocket");
        assert_eq!(request.headers()["connection"], "Upgrade");
        assert_eq!(request.headers()["sec-websocket-version"], "13");
        assert!(request.headers().contains_key("sec-websocket-key"));
    }

    #[test]
    fn websocket_failure_preserves_semantic_output_boundary() {
        assert!(!websocket_failure("connect failed", false).committed_output());
        assert!(websocket_failure("stream failed", true).committed_output());
    }

    #[test]
    fn websocket_acknowledgement_ends_fast_recovery_deadline() {
        let now = tokio::time::Instant::now();
        let deadline = now + WEBSOCKET_ACK_TIMEOUT;

        assert!(!is_response_acknowledgement(&serde_json::json!({
            "type": "codex.rate_limits"
        })));
        assert!(is_response_acknowledgement(&serde_json::json!({
            "type": "response.created"
        })));
        assert!(websocket_receive_timeout(false, deadline) <= WEBSOCKET_ACK_TIMEOUT);
        assert_eq!(
            websocket_receive_timeout(true, deadline),
            STREAM_IDLE_TIMEOUT,
            "response-scoped events switch to ordinary idle tracking"
        );
    }

    #[tokio::test]
    async fn websocket_events_remain_replayable_until_semantic_output() {
        let (tx, mut rx) = mpsc::channel(4);
        let mut events = BufferedStreamEvents::new(tx);

        events
            .send(StreamEvent::MessageStart {
                id: "response-1".to_string(),
                model: "gpt-test".to_string(),
            })
            .await
            .expect("buffering should succeed");
        assert!(
            rx.try_recv().is_err(),
            "protocol start must remain buffered"
        );

        events
            .send(StreamEvent::Error {
                failure: crate::provider_http::stream_failure("transport failed", true),
            })
            .await
            .expect("stream errors should pass through");
        assert!(matches!(rx.recv().await, Some(StreamEvent::Error { .. })));

        events
            .send(StreamEvent::TextDelta {
                index: 0,
                text: "ready".to_string(),
            })
            .await
            .expect("committing output should flush buffered events");

        assert!(matches!(
            rx.recv().await,
            Some(StreamEvent::MessageStart { .. })
        ));
        assert!(matches!(
            rx.recv().await,
            Some(StreamEvent::TextDelta { text, .. }) if text == "ready"
        ));
        assert!(events.semantic_output());
    }

    #[tokio::test]
    async fn websocket_parser_drains_large_terminal_event_without_deadlock() {
        let (tx, mut rx) = mpsc::channel(256);
        let mut events = BufferedStreamEvents::new(tx);
        let mut state = OpenAiResponsesStreamState::default();

        for index in 0..10 {
            let event = serde_json::json!({
                "type": "response.output_item.added",
                "output_index": index,
                "item": {
                    "type": "function_call",
                    "id": format!("fc-{index}"),
                    "call_id": format!("call-{index}"),
                    "name": "read_file",
                    "arguments": "{}"
                }
            });
            assert!(
                !parse_websocket_event(&event, &mut state, &mut events)
                    .await
                    .expect("tool event should parse")
            );
        }

        let finished = tokio::time::timeout(
            Duration::from_secs(1),
            parse_websocket_event(
                &serde_json::json!({
                    "type": "response.completed",
                    "response": { "id": "response-1", "usage": {} }
                }),
                &mut state,
                &mut events,
            ),
        )
        .await
        .expect("terminal parsing should not block on its internal channel")
        .expect("terminal event should parse");

        assert!(finished);
        drop(events);
        let mut event_count = 0;
        while rx.try_recv().is_ok() {
            event_count += 1;
        }
        assert!(
            event_count > 16,
            "test must exceed the parser channel capacity"
        );
    }

    #[test]
    fn extracts_chatgpt_websocket_api_errors_before_shared_parser() {
        let connection_limit = chatgpt_websocket_event_error(&serde_json::json!({
            "type": "error",
            "error": {
                "code": "websocket_connection_limit_reached",
                "message": "too many WebSocket connections"
            }
        }))
        .expect("connection limit should be recognized");

        assert!(connection_limit.is_websocket_connection_limit());
        assert_eq!(
            connection_limit.to_string(),
            "ChatGPT error (websocket_connection_limit_reached): too many WebSocket connections"
        );

        let failed = chatgpt_websocket_event_error(&serde_json::json!({
            "type": "response.failed",
            "response": {
                "error": {
                    "code": "usage_limit_reached",
                    "message": "usage limit"
                }
            }
        }))
        .expect("response.failed should be recognized");

        assert_eq!(failed.code.as_deref(), Some("usage_limit_reached"));
        assert_eq!(failed.message, "usage limit");

        let missing = chatgpt_websocket_event_error(&serde_json::json!({
            "type": "error",
            "code": "previous_response_not_found",
            "message": "continuation expired"
        }))
        .expect("expired continuation should be recognized");
        assert!(missing.is_previous_response_not_found());
    }

    #[tokio::test]
    async fn dropping_stream_releases_websocket_session_without_disabling_cache() {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("test listener should bind");
        let address = listener
            .local_addr()
            .expect("test listener should have an address");

        let provider = ChatGptResponses {
            auth: Auth::Bearer("test-token".to_string()),
            account_id: Some("test-account".to_string()),
            base_url: format!("http://{address}"),
            default_model: String::new(),
            headers: Vec::new(),
            cache_hints: ProviderCacheHintPolicy::chatgpt_responses(),
            thinking: false,
            thinking_level_map: None,
            body_params: serde_json::Map::new(),
            client: reqwest::Client::new(),
            websocket_pool: Arc::new(Mutex::new(ChatGptWebSocketPool::default())),
        };
        let session_key = "drop-active-session".to_string();
        let mut request = CompletionRequest::new("gpt-test");
        request.options.cache_affinity.provider_session_id = Some(session_key.clone());
        request.options.openai.oauth_transport = Some(OpenAiOauthTransport::WebSocketCached);

        let stream = provider
            .complete(request)
            .await
            .expect("test completion should start");
        assert!(
            provider
                .websocket_pool
                .lock()
                .await
                .active
                .contains(&session_key)
        );

        drop(stream);
        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                if !provider
                    .websocket_pool
                    .lock()
                    .await
                    .active
                    .contains(&session_key)
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("cancelled WebSocket session should be released promptly");

        drop(listener);
    }
}
