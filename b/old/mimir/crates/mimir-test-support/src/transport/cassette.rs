// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::{HashMap, HashSet},
    io::{Read, Write},
};

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use regex::Regex;
use serde::{Deserialize, Serialize};

use super::{Result, TransportError};

pub(crate) const CASSETTE_VERSION: u32 = 1;

// Only these exact named rules are relocated to env::temp_dir().
const SANDBOX_ROOT_PATTERN: &str =
    r"/tmp/mimir-(?:repository|recording|replay)(?:-[A-Za-z0-9._-]+)?";
const WORKFLOW_TEMP_PATTERN: &str = r"/tmp/mimir-vcr-(?:plan|delegation)-[A-Za-z0-9]+";

#[derive(Clone, Debug)]
pub struct TransportOptions {
    pub relevant_headers: Vec<String>,
    /// Presence is matched; the secret value is never recorded.
    pub secret_headers: Vec<String>,
    /// Removed before forwarding upstream.
    pub lane_header: String,
    pub normalization_rules: Vec<NormalizationRule>,
}

impl Default for TransportOptions {
    fn default() -> Self {
        Self {
            relevant_headers: vec![
                "accept".into(),
                "content-type".into(),
                "content-encoding".into(),
                "openai-beta".into(),
                "originator".into(),
                "user-agent".into(),
                "session-id".into(),
                "session_id".into(),
                "thread-id".into(),
                "x-client-request-id".into(),
                "x-codex-turn-state".into(),
                "x-prompt-cache-key".into(),
                "prompt-cache-key".into(),
                "x-stainless-helper-method".into(),
                "sec-websocket-protocol".into(),
            ],
            secret_headers: vec![
                "authorization".into(),
                "cookie".into(),
                "set-cookie".into(),
                "x-api-key".into(),
                "api-key".into(),
                "chatgpt-account-id".into(),
            ],
            lane_header: "x-mimir-cassette-lane".into(),
            normalization_rules: vec![
                NormalizationRule::new("provider-id", r"\b(?:resp|msg|call|fc)_[A-Za-z0-9]{20,}\b"),
                NormalizationRule::new("sandbox-root", SANDBOX_ROOT_PATTERN),
            ],
        }
    }
}

/// `new` maps each distinct match to a stable per-lane token; `replace` uses one fixed value.
#[derive(Clone, Debug)]
pub struct NormalizationRule {
    pub name: String,
    pub pattern: String,
    pub replacement: Option<String>,
}

impl NormalizationRule {
    #[must_use]
    pub fn new(name: impl Into<String>, pattern: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            pattern: pattern.into(),
            replacement: None,
        }
    }

    #[must_use]
    pub fn replace(
        name: impl Into<String>,
        pattern: impl Into<String>,
        replacement: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            pattern: pattern.into(),
            replacement: Some(replacement.into()),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct Cassette {
    pub version: u32,
    pub upstream: String,
    pub normalization: Vec<NormalizationManifest>,
    pub interactions: Vec<Interaction>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct NormalizationManifest {
    pub name: String,
    pub pattern: String,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replacement: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct Interaction {
    pub lane: String,
    pub sequence: usize,
    pub request: RecordedRequest,
    pub response: RecordedResponse,
    pub transport: Transport,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Transport {
    Http,
    WebSocket,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub(crate) struct RecordedRequest {
    pub method: String,
    pub endpoint: String,
    pub query: Option<String>,
    pub headers: Vec<RecordedHeader>,
    pub body: RecordedBody,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub(crate) struct RecordedResponse {
    pub status: u16,
    pub headers: Vec<RecordedHeader>,
    pub body: RecordedBody,
    pub outcome: Outcome,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub websocket: Vec<WsEvent>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub(crate) struct RecordedHeader {
    pub name: String,
    pub value: String,
}

#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub(crate) struct RecordedBody {
    /// Decoded and sanitized; only binary chunks use base64.
    pub chunks: Vec<RecordedChunk>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original_content_encoding: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "encoding", content = "data", rename_all = "snake_case")]
pub(crate) enum RecordedChunk {
    Utf8(String),
    Base64(String),
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Outcome {
    Complete,
    ClientCancelled,
    UpstreamError,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub(crate) struct WsEvent {
    pub direction: Direction,
    pub message: WsMessage,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Direction {
    Client,
    Server,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub(crate) enum WsMessage {
    Text(String),
    Binary(String),
    Ping(String),
    Pong(String),
    Close(Option<RecordedClose>),
    Disconnect(WsDisconnect),
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum WsDisconnect {
    Eof,
    Reset,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub(crate) struct RecordedClose {
    pub code: u16,
    pub reason: String,
}

#[derive(Clone, Debug)]
pub(crate) struct Normalizer {
    rules: Vec<CompiledRule>,
    lanes: HashMap<String, LaneValues>,
}

#[derive(Clone, Debug)]
struct CompiledRule {
    name: String,
    regex: Regex,

    replacement: Option<String>,
}

#[derive(Clone, Debug, Default)]
struct LaneValues {
    by_value: Vec<HashMap<String, String>>,
    identities: HashMap<String, String>,
    secrets: HashSet<String>,
}

impl Normalizer {
    pub fn new(rules: &[NormalizationRule]) -> Result<Self> {
        Self::with_temp_dir(rules, &std::env::temp_dir())
    }

    fn with_temp_dir(rules: &[NormalizationRule], temp_dir: &std::path::Path) -> Result<Self> {
        let rules = rules
            .iter()
            .map(|rule| {
                let canonical_temp_rule = matches!(
                    (
                        rule.name.as_str(),
                        rule.pattern.as_str(),
                        rule.replacement.as_deref(),
                    ),
                    ("sandbox-root", SANDBOX_ROOT_PATTERN, None)
                        | (
                            "workflow-temp-dir",
                            WORKFLOW_TEMP_PATTERN,
                            Some("/tmp/<workflow-temp>")
                        )
                );
                let (pattern, replacement) = if canonical_temp_rule {
                    let root = temp_dir.to_string_lossy();
                    let relocated = format!(
                        "{}/{}",
                        regex::escape(root.trim_end_matches('/')),
                        rule.pattern.strip_prefix("/tmp/").unwrap(),
                    );
                    if let Some(replacement) = &rule.replacement {
                        // Require a text boundary so /tmp inside an unrelated absolute path is not treated as the root.
                        (
                            format!(r#"(^|[\s"'`=:(]|\\+n)(?:{}|{relocated})"#, rule.pattern),
                            Some(format!("${{1}}{replacement}")),
                        )
                    } else {
                        (relocated, None)
                    }
                } else {
                    (rule.pattern.clone(), rule.replacement.clone())
                };
                Ok(CompiledRule {
                    name: rule.name.clone(),
                    // Keep the real path, not /tmp: restored tool arguments must access the sandbox.
                    regex: Regex::new(&pattern).map_err(|error| {
                        TransportError::Configuration(format!(
                            "invalid normalization rule {:?}: {error}",
                            rule.name
                        ))
                    })?,
                    replacement,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            rules,
            lanes: HashMap::new(),
        })
    }

    pub fn identity(&mut self, lane: &str, value: &str) -> String {
        let values = &mut self.lanes.entry(lane.to_string()).or_default().identities;
        if let Some(token) = values.get(value) {
            return token.clone();
        }
        let token = format!("<wire-id:{}>", values.len() + 1);
        values.insert(value.to_string(), token.clone());
        token
    }

    pub fn secret(&mut self, lane: &str, value: &str) {
        if !value.is_empty() {
            self.lanes
                .entry(lane.to_string())
                .or_default()
                .secrets
                .insert(value.to_string());
        }
    }

    pub fn scrub(&mut self, lane: &str, bytes: &[u8]) -> Result<Vec<u8>> {
        let text = checked_utf8(bytes)?;
        Ok(self.scrub_text(lane, text).into_bytes())
    }

    pub fn scrub_request(&mut self, lane: &str, bytes: &[u8]) -> Result<Vec<u8>> {
        let text = checked_utf8(bytes)?;
        self.learn_request_identities(lane, &text);
        let scrubbed = self.scrub_text(lane, text);
        let Ok(mut value) = serde_json::from_str::<serde_json::Value>(&scrubbed) else {
            return Ok(scrubbed.into_bytes());
        };
        sort_all_objects(&mut value);
        serde_json::to_vec(&value)
            .map_err(|error| TransportError::UnsafeRecording(error.to_string()))
    }

    fn learn_request_identities(&mut self, lane: &str, text: &str) {
        let Ok(value) = serde_json::from_str::<serde_json::Value>(text) else {
            return;
        };
        for key in ["prompt_cache_key", "session_id", "conversation_id"] {
            if let Some(id) = value.get(key).and_then(serde_json::Value::as_str)
                && !id.trim().is_empty()
            {
                self.identity(lane, id);
            }
        }
    }

    pub fn scrub_response(&mut self, lane: &str, bytes: &[u8]) -> Result<Vec<u8>> {
        self.scrub(lane, bytes)
    }

    pub fn restore_response(&mut self, lane: &str, bytes: &[u8]) -> Result<Vec<u8>> {
        let text = checked_utf8(bytes)?;
        Ok(self.restore_text(lane, text).into_bytes())
    }

    fn scrub_text(&mut self, lane: &str, mut text: String) -> String {
        if let Some(lane_values) = self.lanes.get(lane) {
            let mut identities = lane_values.identities.iter().collect::<Vec<_>>();
            identities.sort_by_key(|(value, _)| std::cmp::Reverse(value.len()));
            for (value, token) in identities {
                text = text.replace(value, token);
            }
            let mut secrets = lane_values.secrets.iter().collect::<Vec<_>>();
            secrets.sort_by_key(|value| std::cmp::Reverse(value.len()));
            for secret in secrets {
                text = text.replace(secret, "<redacted>");
            }
        }
        let lane_values = self.lanes.entry(lane.to_string()).or_default();
        lane_values
            .by_value
            .resize_with(self.rules.len(), HashMap::new);
        for (rule_index, rule) in self.rules.iter().enumerate() {
            if let Some(replacement) = &rule.replacement {
                text = rule
                    .regex
                    .replace_all(&text, replacement.as_str())
                    .into_owned();
                continue;
            }
            let values = &mut lane_values.by_value[rule_index];
            // Restored unseen IDs are lane-qualified; map them back to the cassette token before the regex.
            for (value, token) in values.iter().filter(|(value, _)| value.starts_with('<')) {
                text = text.replace(value, token);
            }
            text = rule
                .regex
                .replace_all(&text, |captures: &regex::Captures<'_>| {
                    let value = captures.get(0).expect("whole regex match").as_str();
                    if let Some(token) = values.get(value) {
                        return token.clone();
                    }
                    let token = format!("<{}:{}>", rule.name, values.len() + 1);
                    values.insert(value.to_string(), token.clone());
                    token
                })
                .into_owned();
        }
        scrub_known_secrets(&text)
    }

    fn restore_text(&mut self, lane: &str, mut text: String) -> String {
        let lane_values = self.lanes.entry(lane.to_string()).or_default();
        restore_tokens(&mut text, "wire-id", &mut lane_values.identities, lane);
        lane_values
            .by_value
            .resize_with(self.rules.len(), HashMap::new);
        for (rule_index, rule) in self.rules.iter().enumerate() {
            if rule.replacement.is_none() {
                restore_tokens(
                    &mut text,
                    &rule.name,
                    &mut lane_values.by_value[rule_index],
                    lane,
                );
            }
        }
        text
    }
}

fn checked_utf8(bytes: &[u8]) -> Result<String> {
    String::from_utf8(bytes.to_vec()).map_err(|_| {
        TransportError::UnsafeRecording(
            "non-UTF-8 body cannot be safely inspected; refusing candidate export".into(),
        )
    })
}

fn sort_all_objects(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(object) => {
            let mut entries = std::mem::take(object).into_iter().collect::<Vec<_>>();
            entries.sort_by(|(left, _), (right, _)| left.cmp(right));
            for (key, mut value) in entries {
                sort_all_objects(&mut value);
                object.insert(key, value);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                sort_all_objects(item);
            }
        }
        _ => {}
    }
}

fn restore_tokens(text: &mut String, name: &str, values: &mut HashMap<String, String>, lane: &str) {
    let token_pattern = format!(r"<{}:(\d+)>", regex::escape(name));
    let token_regex = Regex::new(&token_pattern).expect("escaped token name is a valid regex");
    let mut observed = token_regex
        .captures_iter(text)
        .map(|captures| {
            let token = captures
                .get(0)
                .expect("whole token match")
                .as_str()
                .to_string();
            let index = captures[1]
                .parse::<usize>()
                .expect("token index is numeric");
            (token, index)
        })
        .collect::<Vec<_>>();
    observed.sort();
    observed.dedup();

    let mut substitutions = Vec::new();
    for (token, index) in observed {
        if let Some(actual) = values
            .iter()
            .find_map(|(value, candidate)| (candidate == &token).then(|| value.clone()))
        {
            if actual != token {
                substitutions.push((token, actual));
            }
            continue;
        }
        for reserved in 1..=index {
            let placeholder = format!("<{name}:{reserved}>");
            if !values.values().any(|value| value == &placeholder) {
                values.insert(format!("<{name}:{reserved}@{lane}>"), placeholder);
            }
        }
        substitutions.push((token, format!("<{name}:{index}@{lane}>")));
    }
    substitutions.sort_by_key(|(token, _)| std::cmp::Reverse(token.len()));
    for (token, actual) in substitutions {
        *text = text.replace(&token, &actual);
    }
}

pub(crate) fn manifests(options: &TransportOptions) -> Vec<NormalizationManifest> {
    options
        .normalization_rules
        .iter()
        .map(|rule| NormalizationManifest {
            name: rule.name.clone(),
            pattern: rule.pattern.clone(),

            replacement: rule.replacement.clone(),
        })
        .collect()
}

pub(crate) fn scrub_upstream_url(raw: &str, options: &TransportOptions) -> Result<String> {
    let mut url = reqwest::Url::parse(raw)
        .map_err(|error| TransportError::Configuration(format!("invalid upstream URL: {error}")))?;
    if !url.username().is_empty() {
        url.set_username("<redacted>").map_err(|()| {
            TransportError::Configuration("cannot sanitize upstream userinfo".into())
        })?;
    }
    if url.password().is_some() {
        url.set_password(Some("<redacted>")).map_err(|()| {
            TransportError::Configuration("cannot sanitize upstream password".into())
        })?;
    }
    if let Some(query) = url.query().map(str::to_owned) {
        let mut normalizer = Normalizer::new(&options.normalization_rules)?;
        let query = scrub_query(Some(&query), &mut normalizer, "upstream")?
            .expect("present query remains present");
        url.set_query(Some(&query));
    }
    Ok(url.to_string().trim_end_matches('/').to_string())
}

pub(crate) fn decode_body(bytes: &[u8], encoding: Option<&str>) -> Result<Vec<u8>> {
    let Some(encoding) = encoding.map(str::trim).filter(|value| !value.is_empty()) else {
        return Ok(bytes.to_vec());
    };
    match encoding.to_ascii_lowercase().as_str() {
        "identity" => Ok(bytes.to_vec()),
        "zstd" => zstd::stream::decode_all(bytes).map_err(TransportError::Decode),
        "gzip" => {
            let mut reader = flate2::read::GzDecoder::new(bytes);
            let mut output = Vec::new();
            reader
                .read_to_end(&mut output)
                .map_err(TransportError::Decode)?;
            Ok(output)
        }
        "deflate" => {
            let mut reader = flate2::read::ZlibDecoder::new(bytes);
            let mut output = Vec::new();
            reader
                .read_to_end(&mut output)
                .map_err(TransportError::Decode)?;
            Ok(output)
        }
        other => Err(TransportError::UnsafeRecording(format!(
            "unsupported content-encoding {other:?}; refusing to persist undecoded bytes"
        ))),
    }
}

pub(crate) fn encode_body(bytes: &[u8], encoding: Option<&str>) -> Result<Vec<u8>> {
    match encoding.map(str::trim).filter(|value| !value.is_empty()) {
        None | Some("identity") => Ok(bytes.to_vec()),
        Some(value) if value.eq_ignore_ascii_case("zstd") => {
            zstd::stream::encode_all(bytes, 3).map_err(TransportError::Decode)
        }
        Some(value) if value.eq_ignore_ascii_case("gzip") => {
            let mut encoder =
                flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
            encoder.write_all(bytes).map_err(TransportError::Decode)?;
            encoder.finish().map_err(TransportError::Decode)
        }
        Some(value) if value.eq_ignore_ascii_case("deflate") => {
            let mut encoder =
                flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
            encoder.write_all(bytes).map_err(TransportError::Decode)?;
            encoder.finish().map_err(TransportError::Decode)
        }
        Some(other) => Err(TransportError::UnsafeRecording(format!(
            "unsupported content-encoding {other:?}"
        ))),
    }
}

pub(crate) fn recorded_body(
    decoded: &[u8],
    original_lengths: &[usize],
    original_content_encoding: Option<String>,
) -> RecordedBody {
    let lengths = redistributed_lengths(decoded.len(), original_lengths);
    let mut offset = 0;
    let chunks = lengths
        .into_iter()
        .map(|length| {
            let end = offset + length;
            let bytes = &decoded[offset..end];
            offset = end;
            String::from_utf8(bytes.to_vec()).map_or_else(
                |_| RecordedChunk::Base64(BASE64.encode(bytes)),
                RecordedChunk::Utf8,
            )
        })
        .collect();
    RecordedBody {
        chunks,
        original_content_encoding,
    }
}

pub(crate) fn body_bytes(body: &RecordedBody) -> Result<Vec<Vec<u8>>> {
    body.chunks
        .iter()
        .map(|chunk| match chunk {
            RecordedChunk::Utf8(text) => Ok(text.as_bytes().to_vec()),
            RecordedChunk::Base64(bytes) => BASE64.decode(bytes).map_err(|error| {
                TransportError::Cassette(format!("invalid base64 body chunk: {error}"))
            }),
        })
        .collect()
}

pub(crate) fn relevant_headers(
    headers: &http::HeaderMap,
    options: &TransportOptions,
) -> Vec<RecordedHeader> {
    let mut selected = Vec::new();
    for (name, value) in headers {
        let name_text = name.as_str().to_ascii_lowercase();
        let secret = options
            .secret_headers
            .iter()
            .any(|candidate| candidate.eq_ignore_ascii_case(&name_text));
        let relevant = secret
            || options
                .relevant_headers
                .iter()
                .any(|candidate| candidate.eq_ignore_ascii_case(&name_text));
        if relevant {
            selected.push(RecordedHeader {
                name: name_text.clone(),
                value: if secret {
                    "<redacted>".into()
                } else {
                    value.to_str().map_or_else(
                        |_| format!("base64:{}", BASE64.encode(value.as_bytes())),
                        str::to_owned,
                    )
                },
            });
        }
    }
    selected
}

pub(crate) fn response_headers(
    headers: &http::HeaderMap,
    options: &TransportOptions,
) -> Vec<RecordedHeader> {
    let mut selected = relevant_headers(headers, options);
    for name in ["content-type", "content-encoding", "retry-after"] {
        if !selected.iter().any(|header| header.name == name) {
            for value in headers.get_all(name) {
                selected.push(RecordedHeader {
                    name: name.into(),
                    value: value.to_str().unwrap_or("<non-utf8>").to_string(),
                });
            }
        }
    }
    selected
}

pub(crate) fn lane_keys(
    headers: &http::HeaderMap,
    body: &[u8],
    options: &TransportOptions,
) -> Vec<String> {
    let mut keys = Vec::new();
    if let Some(value) = headers
        .get(&options.lane_header)
        .and_then(|value| value.to_str().ok())
        .filter(|value| !value.is_empty())
    {
        keys.push(format!("explicit:{value}"));
    }
    for name in [
        "session-id",
        "session_id",
        "thread-id",
        "x-prompt-cache-key",
        "prompt-cache-key",
    ] {
        if let Some(value) = headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .filter(|value| !value.is_empty())
        {
            keys.push(format!("wire:{value}"));
        }
    }
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(body) else {
        return keys;
    };
    for key in ["prompt_cache_key", "session_id", "conversation_id"] {
        if let Some(value) = value
            .get(key)
            .and_then(serde_json::Value::as_str)
            .filter(|value| !value.is_empty())
        {
            keys.push(format!("wire:{value}"));
        }
    }
    if let Some(previous) = value
        .get("previous_response_id")
        .and_then(serde_json::Value::as_str)
        .filter(|value| !value.is_empty())
    {
        keys.push(format!("response:{previous}"));
    }
    // Prompt content must never join distinct strongly identified sessions into one lane.
    if keys.is_empty()
        && let Some(initial) = initial_user_content(&value)
    {
        keys.push(format!("initial-user:{initial}"));
    }
    keys.sort();
    keys.dedup();
    keys
}

/// Response IDs are lane aliases, not prompt-equality edges.
pub(crate) fn response_ids(body: &[u8]) -> Vec<String> {
    fn collect(text: &str, ids: &mut Vec<String>) {
        let Ok(value) = serde_json::from_str::<serde_json::Value>(text) else {
            return;
        };
        if let Some(id) = value
            .get("response")
            .unwrap_or(&value)
            .get("id")
            .and_then(serde_json::Value::as_str)
            .filter(|id| !id.is_empty())
        {
            ids.push(id.to_owned());
        }
    }
    let Ok(text) = std::str::from_utf8(body) else {
        return Vec::new();
    };
    let mut ids = Vec::new();
    collect(text, &mut ids);
    let mut data = String::new();
    for line in text.lines().chain(std::iter::once("")) {
        if line.is_empty() {
            collect(&data, &mut ids);
            data.clear();
        } else if let Some(value) = line.strip_prefix("data:") {
            data.push_str(value.strip_prefix(' ').unwrap_or(value));
            data.push('\n');
        }
    }
    ids.sort();
    ids.dedup();
    ids
}

fn initial_user_content(value: &serde_json::Value) -> Option<String> {
    for key in ["messages", "input", "contents"] {
        let Some(items) = value.get(key).and_then(serde_json::Value::as_array) else {
            continue;
        };
        if let Some(item) = items.iter().find(|item| {
            item.get("role")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|role| role.eq_ignore_ascii_case("user"))
        }) {
            return serde_json::to_string(item.get("content").unwrap_or(item)).ok();
        }
    }
    None
}

pub(crate) fn scrub_query(
    raw: Option<&str>,
    normalizer: &mut Normalizer,
    lane: &str,
) -> Result<Option<String>> {
    raw.map(|raw| {
        raw.split('&')
            .map(|part| {
                let (key, value) = part.split_once('=').unwrap_or((part, ""));
                let decoded_key = percent_decode(key)
                    .to_ascii_lowercase()
                    .replace(['_', '-'], "");
                if matches!(
                    decoded_key.as_str(),
                    "authorization"
                        | "accesstoken"
                        | "refreshtoken"
                        | "apikey"
                        | "key"
                        | "token"
                        | "password"
                        | "secret"
                        | "clientsecret"
                        | "accountid"
                        | "email"
                ) {
                    normalizer.secret(lane, value);
                    Ok(format!("{key}=<redacted>"))
                } else {
                    let scrubbed = normalizer.scrub(lane, value.as_bytes())?;
                    Ok(format!("{key}={}", String::from_utf8_lossy(&scrubbed)))
                }
            })
            .collect::<Result<Vec<_>>>()
            .map(|parts| parts.join("&"))
    })
    .transpose()
}

fn percent_decode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut output = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%'
            && index + 2 < bytes.len()
            && let (Some(high), Some(low)) = (hex(bytes[index + 1]), hex(bytes[index + 2]))
        {
            output.push((high << 4) | low);
            index += 3;
        } else {
            output.push(if bytes[index] == b'+' {
                b' '
            } else {
                bytes[index]
            });
            index += 1;
        }
    }
    String::from_utf8_lossy(&output).into_owned()
}

fn hex(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn redistributed_lengths(new_len: usize, original: &[usize]) -> Vec<usize> {
    if original.is_empty() {
        return if new_len == 0 {
            Vec::new()
        } else {
            vec![new_len]
        };
    }
    let total = original.iter().sum::<usize>();
    if total == 0 {
        return vec![0; original.len()];
    }
    let mut consumed = 0;
    let mut output = Vec::with_capacity(original.len());
    for (index, length) in original.iter().enumerate() {
        let next = if index + 1 == original.len() {
            new_len
        } else {
            ((consumed + length) * new_len) / total
        };
        output.push(next.saturating_sub(output.iter().sum()));
        consumed += length;
    }
    output
}

fn scrub_known_secrets(text: &str) -> String {
    const FIELDS: &str = r"authorization|access[_-]?token|refresh[_-]?token|api[_-]?key|cookie|set[_-]?cookie|account[_-]?id|email|password|client[_-]?secret|secret";
    let normal = Regex::new(&format!(
        r#"(?i)(\"(?:{FIELDS})\"\s*:\s*)\"(?:\\.|[^\"\\])*\""#
    ))
    .expect("static secret-field regex");
    let mut scrubbed = normal.replace_all(text, "$1\"<redacted>\"").into_owned();
    let escaped = Regex::new(&format!(
        r#"(?i)(\\\"(?:{FIELDS})\\\"\s*:\s*\\\")(?:\\\\.|[^\"\\])*(\\\")"#
    ))
    .expect("static escaped secret-field regex");
    scrubbed = escaped
        .replace_all(&scrubbed, "$1<redacted>$2")
        .into_owned();
    let bearer =
        Regex::new(r"(?i)\bBearer[ \t]+[A-Za-z0-9._~+/=-]{8,}").expect("static bearer regex");
    scrubbed = bearer
        .replace_all(&scrubbed, "Bearer <redacted>")
        .into_owned();
    let api_key = Regex::new(r"\bsk-[A-Za-z0-9_-]{8,}\b").expect("static API-key regex");
    scrubbed = api_key.replace_all(&scrubbed, "<redacted>").into_owned();

    let wrapped =
        Regex::new(r"base64:([A-Za-z0-9+/]+={0,2})").expect("static base64 wrapper regex");
    wrapped
        .replace_all(&scrubbed, |captures: &regex::Captures<'_>| {
            let encoded = captures.get(1).expect("base64 capture").as_str();
            let Ok(decoded) = BASE64.decode(encoded) else {
                return captures[0].to_string();
            };
            let Ok(decoded) = String::from_utf8(decoded) else {
                return captures[0].to_string();
            };
            format!("base64:{}", BASE64.encode(scrub_known_secrets(&decoded)))
        })
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_normalization_uses_actual_fixture_temp_root() {
        let rules = TransportOptions::default().normalization_rules;
        for family in ["repository", "recording", "replay"] {
            let root = std::env::temp_dir().join(format!("mimir-{family}-fixture"));
            let path = root.join("project/file.txt").display().to_string();
            let mut normalizer = Normalizer::new(&rules).unwrap();
            let request =
                serde_json::json!({"path": path, "prompt": "ordinary prompt"}).to_string();
            let scrubbed = normalizer
                .scrub_request("lane", request.as_bytes())
                .unwrap();
            let value: serde_json::Value = serde_json::from_slice(&scrubbed).unwrap();
            assert_eq!(value["path"], "<sandbox-root:1>/project/file.txt");
            assert_eq!(value["prompt"], "ordinary prompt");
            let restored = normalizer
                .restore_response("lane", b"<sandbox-root:1>/project/file.txt")
                .unwrap();
            assert_eq!(String::from_utf8(restored).unwrap(), path);
        }
    }

    #[test]
    fn fixture_root_relocation_preserves_manifest_bijection_and_restored_paths() {
        let options = TransportOptions::default();
        assert_eq!(manifests(&options)[1].name, "sandbox-root");
        assert_eq!(
            manifests(&options)[1].pattern,
            r"/tmp/mimir-(?:repository|recording|replay)(?:-[A-Za-z0-9._-]+)?"
        );
        assert!(manifests(&options)[1].replacement.is_none());
        let mut recording =
            Normalizer::with_temp_dir(&options.normalization_rules, std::path::Path::new("/tmp"))
                .unwrap();
        let mut replay = Normalizer::with_temp_dir(
            &options.normalization_rules,
            std::path::Path::new("/mnt/storage/task[237]+/tmp/"),
        )
        .unwrap();
        let recorded = recording.scrub("lane", b"/tmp/mimir-recording-a/file /tmp/mimir-recording-b/file /tmp/mimir-recording-a/file").unwrap();
        let actual = replay.scrub("lane", b"/mnt/storage/task[237]+/tmp/mimir-replay-x/file /mnt/storage/task[237]+/tmp/mimir-replay-y/file /mnt/storage/task[237]+/tmp/mimir-replay-x/file").unwrap();
        assert_eq!(actual, recorded);
        assert_eq!(
            String::from_utf8(actual.clone()).unwrap(),
            "<sandbox-root:1>/file <sandbox-root:2>/file <sandbox-root:1>/file"
        );
        let restored = replay.restore_response("lane", &recorded).unwrap();
        assert_eq!(
            String::from_utf8(restored).unwrap(),
            "/mnt/storage/task[237]+/tmp/mimir-replay-x/file /mnt/storage/task[237]+/tmp/mimir-replay-y/file /mnt/storage/task[237]+/tmp/mimir-replay-x/file"
        );
        let other_lane = replay
            .scrub("other", b"/mnt/storage/task[237]+/tmp/mimir-replay-y/file")
            .unwrap();
        assert_eq!(
            String::from_utf8(other_lane).unwrap(),
            "<sandbox-root:1>/file"
        );
    }

    #[test]
    fn workflow_temp_rule_relocates_only_its_canonical_fixture_family() {
        let options = TransportOptions {
            normalization_rules: vec![NormalizationRule::replace(
                "workflow-temp-dir",
                r"/tmp/mimir-vcr-(?:plan|delegation)-[A-Za-z0-9]+",
                "/tmp/<workflow-temp>",
            )],
            ..TransportOptions::default()
        };
        assert_eq!(
            manifests(&options)[0].pattern,
            r"/tmp/mimir-vcr-(?:plan|delegation)-[A-Za-z0-9]+"
        );
        let root = std::path::Path::new("/mnt/storage/task[254]+/tmp/");
        let mut normalizer = Normalizer::with_temp_dir(&options.normalization_rules, root).unwrap();
        assert_eq!(
            normalizer
                .scrub_request(
                    "lane",
                    br#"{"cwd":"/mnt/storage/task[254]+/tmp/mimir-vcr-plan-Ab12","child":"/mnt/storage/task[254]+/tmp/mimir-vcr-delegation-Cd34/file","recorded":"/tmp/mimir-vcr-plan-Z8DDMI"}"#,
                )
                .unwrap(),
            br#"{"child":"/tmp/<workflow-temp>/file","cwd":"/tmp/<workflow-temp>","recorded":"/tmp/<workflow-temp>"}"#
        );
        assert_eq!(
            normalizer
                .scrub(
                    "lane",
                    br"first\n/tmp/mimir-vcr-plan-Ab12 next:/mnt/storage/task[254]+/tmp/mimir-vcr-delegation-Cd34",
                )
                .unwrap(),
            br"first\n/tmp/<workflow-temp> next:/tmp/<workflow-temp>"
        );
        let unchanged = b"/mnt/storage/task[254]+/tmp/mimir-vcr-other-Ab12 /mnt/storage/task254/tmp/mimir-vcr-plan-Ab12 /mnt/storage/other/tmp/mimir-vcr-plan-Ab12 /tmp/mimir-vcr-other-Ab12";
        assert_eq!(normalizer.scrub("lane", unchanged).unwrap(), unchanged);
        let custom = [NormalizationRule::replace(
            "workflow-temp-dir",
            r"/explicit/workflow-[0-9]+",
            "<custom>",
        )];
        let mut normalizer = Normalizer::with_temp_dir(&custom, root).unwrap();
        assert_eq!(
            normalizer
                .scrub(
                    "lane",
                    b"/explicit/workflow-17 /mnt/storage/task[254]+/tmp/mimir-vcr-plan-Ab12"
                )
                .unwrap(),
            b"<custom> /mnt/storage/task[254]+/tmp/mimir-vcr-plan-Ab12"
        );
    }

    #[test]
    fn fixture_root_relocation_does_not_normalize_other_roots_or_custom_rules() {
        let rules = TransportOptions::default().normalization_rules;
        let root = std::path::Path::new("/mnt/storage/task[237]+/tmp");
        let mut normalizer = Normalizer::with_temp_dir(&rules, root).unwrap();
        let unchanged = b"ordinary prompt /mnt/storage/task[237]+/tmp/project/file /mnt/storage/task[237]+/tmp/mimir-production/file /mnt/storage/task237/tmp/mimir-replay-x/file /mnt/storage/other/tmp/mimir-replay-x/file /tmp/mimir-replay-x/file mimir-replay-x /mnt/storage/task[237]+/tmp-sibling/mimir-replay-x";
        assert_eq!(normalizer.scrub("lane", unchanged).unwrap(), unchanged);
        let rules = [NormalizationRule::new(
            "sandbox-root",
            r"/explicit/sandbox-[0-9]+",
        )];
        let mut normalizer = Normalizer::with_temp_dir(&rules, root).unwrap();
        assert_eq!(
            normalizer
                .scrub(
                    "lane",
                    b"/explicit/sandbox-17 /mnt/storage/task[237]+/tmp/mimir-replay-x"
                )
                .unwrap(),
            b"<sandbox-root:1> /mnt/storage/task[237]+/tmp/mimir-replay-x"
        );
    }

    #[test]
    fn normalizes_ids_bijectively_and_scrubs_nested_base64() {
        let mut normalizer =
            Normalizer::new(&TransportOptions::default().normalization_rules).unwrap();
        let encoded = BASE64.encode(br#"{"api_key":"secret"}"#);
        let input = format!(
            r#"{{"id":"resp_abcdefghijklmnopqrstuvwxyz1","again":"resp_abcdefghijklmnopqrstuvwxyz1","other":"resp_abcdefghijklmnopqrstuvwxyz2","wrapped":"base64:{encoded}"}}"#
        );
        let scrubbed =
            String::from_utf8(normalizer.scrub("root", input.as_bytes()).unwrap()).unwrap();
        assert!(scrubbed.contains("<provider-id:1>"));
        assert!(scrubbed.contains("<provider-id:2>"));
        assert_eq!(scrubbed.matches("<provider-id:1>").count(), 2);
        assert!(!scrubbed.contains("secret"));
    }

    #[test]
    fn scrub_request_learns_body_identity_fields_per_lane() {
        let mut normalizer =
            Normalizer::new(&TransportOptions::default().normalization_rules).unwrap();
        let body = r#"{"model":"m","prompt_cache_key":"mimir-run-abc123","store":false,"input":"raw text"}"#;
        let scrubbed =
            String::from_utf8(normalizer.scrub_request("lane-a", body.as_bytes()).unwrap())
                .unwrap();
        assert!(scrubbed.contains("<wire-id:1>"), "{scrubbed}");
        assert!(!scrubbed.contains("mimir-run-abc123".trim_end_matches("abc123")));

        let other = String::from_utf8(normalizer.scrub_request("lane-b", body.as_bytes()).unwrap())
            .unwrap();
        assert!(other.contains("<wire-id:1>"), "{other}");

        let nested = r#"{"messages":[{"content":"session_id inside text"}]}"#;
        let unchanged = String::from_utf8(
            normalizer
                .scrub_request("lane-a", nested.as_bytes())
                .unwrap(),
        )
        .unwrap();
        assert!(unchanged.contains("session_id inside text"), "{unchanged}");
    }

    #[test]
    fn explicit_replacement_does_not_consume_bijective_counters() {
        let rules = vec![
            NormalizationRule::replace("clock", r"tick-\d+", "<clock>"),
            NormalizationRule::new("identity", r"id-\d+"),
        ];
        let mut normalizer = Normalizer::new(&rules).unwrap();
        let scrubbed = normalizer
            .scrub("root", b"tick-1 id-7 tick-2 id-8 id-7")
            .unwrap();
        assert_eq!(
            String::from_utf8(scrubbed).unwrap(),
            "<clock> <identity:1> <clock> <identity:2> <identity:1>"
        );
        let next = normalizer.scrub("root", b"tick-3 id-9").unwrap();
        assert_eq!(String::from_utf8(next).unwrap(), "<clock> <identity:3>");

        let options = TransportOptions {
            normalization_rules: rules,
            ..TransportOptions::default()
        };
        assert_eq!(
            manifests(&options)[0].replacement.as_deref(),
            Some("<clock>")
        );
        assert_eq!(manifests(&options)[1].replacement, None);
    }

    #[test]
    fn default_normalization_does_not_rewrite_source_symbols() {
        let mut normalizer =
            Normalizer::new(&TransportOptions::default().normalization_rules).unwrap();
        let source = b"response_content call_provider message_history";
        assert_eq!(normalizer.scrub("root", source).unwrap(), source);
    }

    #[test]
    fn natural_session_lane_is_available_without_an_http_body() {
        let mut headers = http::HeaderMap::new();
        headers.insert("session-id", http::HeaderValue::from_static("session-root"));
        assert_eq!(
            lane_keys(&headers, &[], &TransportOptions::default()),
            vec!["wire:session-root"]
        );
    }

    #[test]
    fn prompt_lane_is_only_a_fallback_for_missing_strong_identity() {
        let options = TransportOptions::default();
        let mut headers = http::HeaderMap::new();
        let body = br#"{"messages":[{"role":"user","content":"same"}]}"#;
        assert_eq!(
            lane_keys(&headers, body, &options),
            vec!["initial-user:\"same\""]
        );
        headers.insert("session-id", "header-session".parse().unwrap());
        assert_eq!(
            lane_keys(&headers, body, &options),
            vec!["wire:header-session"]
        );
        headers.insert("x-mimir-cassette-lane", "explicit-session".parse().unwrap());
        assert_eq!(
            lane_keys(&headers, body, &options),
            vec!["explicit:explicit-session", "wire:header-session"]
        );
        for field in ["prompt_cache_key", "session_id", "conversation_id"] {
            let mut body: serde_json::Value = serde_json::from_slice(body).unwrap();
            body[field] = "body-session".into();
            assert_eq!(
                lane_keys(
                    &http::HeaderMap::new(),
                    body.to_string().as_bytes(),
                    &options
                ),
                vec!["wire:body-session"],
                "{field}"
            );
        }
        assert_eq!(
            lane_keys(&http::HeaderMap::new(), br#"{"previous_response_id":"previous","input":[{"role":"user","content":"same"}]}"#, &options),
            vec!["response:previous"]
        );
    }

    #[test]
    fn utf8_recording_chunks_stay_reviewable() {
        let body = recorded_body(b"data: hello\n\n", &[6, 7], None);
        assert!(matches!(body.chunks[0], RecordedChunk::Utf8(_)));
        assert!(matches!(body.chunks[1], RecordedChunk::Utf8(_)));
    }

    #[test]
    fn zstd_is_decoded_before_scrubbing() {
        let compressed =
            zstd::stream::encode_all(&br#"{"authorization":"secret"}"#[..], 3).unwrap();
        let decoded = decode_body(&compressed, Some("zstd")).unwrap();
        let mut normalizer = Normalizer::new(&[]).unwrap();
        let scrubbed = normalizer.scrub("root", &decoded).unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&scrubbed).unwrap()["authorization"],
            "<redacted>"
        );
    }

    fn wire_string(value: &str) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({ "value": value })).unwrap()
    }

    fn wire_value(bytes: &[u8]) -> String {
        serde_json::from_slice::<serde_json::Value>(bytes).unwrap()["value"]
            .as_str()
            .unwrap()
            .to_string()
    }

    #[test]
    fn runtime_artifact_recovery_hint_values_normalize_between_runs() {
        let mut options = TransportOptions::default();
        options.normalization_rules.extend([
            NormalizationRule::new(
                "uuid",
                r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b",
            ),
            NormalizationRule::new("sandbox-root", r"/tmp/\.tmp[A-Za-z0-9]+"),
            NormalizationRule::replace(
                "artifact-digest",
                r"tool-output/[0-9a-f]{2}/[0-9a-f]{64}|\b[0-9a-f]{64}\b",
                "<artifact-digest>",
            ),
            NormalizationRule::replace(
                "artifact-bytes",
                r"`, \d+ bytes\)",
                "`, <artifact-size> bytes)",
            ),
            NormalizationRule::new("sandbox-session-dir", r"--tmp-\.tmp[A-Za-z0-9]+"),
            NormalizationRule::new(
                "session-stamp",
                r"sessions/[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}-[0-9]{2}-[0-9]{2}-[0-9]{3}Z_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
            ),
        ]);
        let hint = |digest: &str, bytes: usize, tmp: &str, stamp: &str, uuid: &str| {
            let bucket = &digest[..2];
            format!(
                "Full raw tool output artifact: `artifacts/tool-output/{bucket}/{digest}.txt` (sha256 `{digest}`, {bytes} bytes). Recovery: use `read_file` with the absolute path `/tmp/{tmp}/.mimir/agent/sessions/--tmp-{tmp}-repository--/artifacts/sessions/{stamp}_{uuid}/artifacts/tool-output/{bucket}/{digest}.txt` and a bounded line range."
            )
        };
        let recorded_hint = hint(
            "156e50acf1f3dccb2507a690f0b24d17d7d8119c1dc04f8711a0d35b22d59ad5",
            39_240,
            ".tmpVyTHbG",
            "2026-09-15T23-36-08-883Z",
            "6a96e1ed-e057-471d-a5de-9f81c72b3d40",
        );
        let replayed_hint = hint(
            "df55a22ebfabd78dc3c85497b533dc9197ce18336d8284ed1b329ffe10ee3f5d",
            39_230,
            ".tmpZyawoy",
            "2026-09-16T03-00-14-013Z",
            "76abe6d4-dc9d-4822-8488-2a738e29e21a",
        );
        assert_ne!(recorded_hint, replayed_hint);

        let mut recording = Normalizer::new(&options.normalization_rules).unwrap();
        let recorded = recording
            .scrub_request("lane", &wire_string(&recorded_hint))
            .unwrap();
        let recorded_text = wire_value(&recorded);
        assert!(
            recorded_text.contains("<artifact-digest>.txt"),
            "{recorded_text:?}"
        );
        assert!(
            recorded_text.contains("sha256 `<artifact-digest>`"),
            "{recorded_text:?}"
        );
        assert!(
            recorded_text.contains("<artifact-size> bytes"),
            "{recorded_text:?}"
        );
        assert!(
            recorded_text.contains(
                "`artifacts/<artifact-digest>.txt` (sha256 `<artifact-digest>`, <artifact-size> bytes)",
            ),
            "{recorded_text:?}"
        );
        assert!(
            recorded_text.contains("absolute path `<sandbox-root:1>/.mimir"),
            "{recorded_text:?}"
        );
        assert!(
            recorded_text.contains("sessions/<sandbox-session-dir:1>-repository--/artifacts/"),
            "{recorded_text:?}"
        );
        assert!(
            recorded_text.contains("<session-stamp:1>/artifacts/"),
            "{recorded_text:?}"
        );

        let mut replay = Normalizer::new(&options.normalization_rules).unwrap();
        let actual = replay
            .scrub_request("lane", &wire_string(&replayed_hint))
            .unwrap();
        assert_eq!(actual, recorded);
    }

    #[test]
    fn learned_paths_child_handles_and_provider_ids_restore_in_responses() {
        let mut options = TransportOptions::default();
        options
            .normalization_rules
            .push(NormalizationRule::new("child-handle", r"child-\d+"));
        let provider_recorded = "resp_abcdefghijklmnopqrstuvwxyz123456";
        let provider_replay = "resp_zyxwvutsrqponmlkjihgfedcba654321";
        let mut recording =
            Normalizer::with_temp_dir(&options.normalization_rules, std::path::Path::new("/tmp"))
                .unwrap();
        let expected_request = recording
            .scrub_request(
                "lane",
                format!(
                    "path=/tmp/mimir-recording-a/repository child=child-17 provider={provider_recorded}"
                )
                .as_bytes(),
            )
            .unwrap();
        let recorded_response = recording
            .scrub_response(
                "lane",
                format!("continue /tmp/mimir-recording-a/repository child-17 {provider_recorded}")
                    .as_bytes(),
            )
            .unwrap();

        let mut replay =
            Normalizer::with_temp_dir(&options.normalization_rules, std::path::Path::new("/tmp"))
                .unwrap();
        let actual_request = replay
            .scrub_request(
                "lane",
                format!(
                    "path=/tmp/mimir-replay-z/repository child=child-991 provider={provider_replay}"
                )
                .as_bytes(),
            )
            .unwrap();
        assert_eq!(actual_request, expected_request);
        let restored = replay.restore_response("lane", &recorded_response).unwrap();
        let restored = String::from_utf8(restored).unwrap();
        assert_eq!(
            restored,
            format!("continue /tmp/mimir-replay-z/repository child-991 {provider_replay}")
        );
    }

    #[test]
    fn replay_generated_identities_are_lane_unique_and_match_canonical_tokens() {
        let mut normalizer =
            Normalizer::new(&TransportOptions::default().normalization_rules).unwrap();
        let recorded = br#"{"id":"<provider-id:1>"}"#;
        let left = normalizer.restore_response("left", recorded).unwrap();
        let right = normalizer.restore_response("right", recorded).unwrap();
        assert_ne!(left, right);
        for (lane, restored) in [("left", left), ("right", right)] {
            assert_eq!(normalizer.scrub_request(lane, &restored).unwrap(), recorded);
            assert_eq!(
                normalizer.restore_response(lane, recorded).unwrap(),
                restored
            );
            let next = normalizer
                .scrub_response(lane, b"resp_abcdefghijklmnopqrstuvwxyz")
                .unwrap();
            assert_eq!(next, b"<provider-id:2>");
        }
    }

    #[test]
    fn response_identity_extraction_handles_json_and_multiline_sse() {
        assert_eq!(
            response_ids(br#"{"id":"first","output":[{"id":"not-a-response"}]}"#),
            vec!["first"]
        );
        assert_eq!(response_ids(b"event: response.completed\r\ndata: {\"response\":\r\ndata: {\"id\":\"second\"}}\r\n\r\ndata: [DONE]\r\n\r\n"), vec!["second"]);
        assert!(response_ids(br#"{"id":""}"#).is_empty());
    }

    #[test]
    fn unsupported_encoding_is_refused() {
        let error = decode_body(b"secret", Some("br")).unwrap_err();
        assert!(error.to_string().contains("refusing"));
    }
}
