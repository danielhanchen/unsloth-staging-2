// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use mimir_provider::registry::ProviderCredential;
use rand::RngCore;
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{future::Future, net::TcpListener as StdTcpListener, time::Duration};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
};

use tokio_util::sync::CancellationToken;
use url::Url;

const CALLBACK_BIND_ADDR: &str = "127.0.0.1:1455";

const CLIENT_ID: &str = "app_EMoamEEZ73f0CkXaXp7hrann";
const AUTHORIZE_URL: &str = "https://auth.openai.com/oauth/authorize";
const TOKEN_URL: &str = "https://auth.openai.com/oauth/token";
const REDIRECT_URI: &str = "http://localhost:1455/auth/callback";
const DEVICE_USER_CODE_URL: &str = "https://auth.openai.com/api/accounts/deviceauth/usercode";
const DEVICE_TOKEN_URL: &str = "https://auth.openai.com/api/accounts/deviceauth/token";
const DEVICE_VERIFICATION_URI: &str = "https://auth.openai.com/codex/device";
const DEVICE_REDIRECT_URI: &str = "https://auth.openai.com/deviceauth/callback";
const DEVICE_CODE_TIMEOUT_SECONDS: u64 = 15 * 60;
const DEFAULT_DEVICE_INTERVAL: Duration = Duration::from_secs(5);
const MINIMUM_DEVICE_INTERVAL: Duration = Duration::from_secs(1);
const SLOW_DOWN_INTERVAL_INCREMENT: Duration = Duration::from_secs(5);
const SCOPE: &str = "openid profile email offline_access";
const JWT_CLAIM_PATH: &str = "https://api.openai.com/auth";
const ORIGINATOR: &str = "mimir";
const RANDOM_BYTES: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthorizationFlow {
    pub verifier: String,
    pub state: String,
    pub url: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthorizationInput {
    pub code: Option<String>,
    pub state: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceCodeInfo {
    pub user_code: String,
    pub verification_uri: String,
    pub interval: Duration,
    pub expires_in: Duration,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceCodeSession {
    pub info: DeviceCodeInfo,
    device: DeviceAuthInfo,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DeviceAuthInfo {
    device_auth_id: String,
    user_code: String,
    interval: Duration,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DeviceTokenSuccess {
    authorization_code: String,
    code_verifier: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DevicePollStatus {
    Pending,
    SlowDown,
    Failed(String),
}

#[derive(Deserialize)]
struct DeviceCodeResponse {
    device_auth_id: String,
    user_code: String,
    interval: Option<Value>,
}

#[derive(Deserialize)]
struct TokenResponse {
    access_token: String,
    refresh_token: String,
    expires_in: u64,
}

#[must_use]
pub fn create_authorization_flow() -> AuthorizationFlow {
    let verifier = random_base64_url(RANDOM_BYTES);
    let challenge = pkce_challenge(&verifier);
    let state = random_base64_url(16);
    authorization_flow_for_parts(verifier, &challenge, state)
}

fn authorization_flow_for_parts(
    verifier: String,
    challenge: &str,
    state: String,
) -> AuthorizationFlow {
    let mut url = Url::parse(AUTHORIZE_URL).expect("constant URL should parse");
    url.query_pairs_mut()
        .append_pair("response_type", "code")
        .append_pair("client_id", CLIENT_ID)
        .append_pair("redirect_uri", REDIRECT_URI)
        .append_pair("scope", SCOPE)
        .append_pair("code_challenge", challenge)
        .append_pair("code_challenge_method", "S256")
        .append_pair("state", &state)
        .append_pair("id_token_add_organizations", "true")
        .append_pair("codex_cli_simplified_flow", "true")
        .append_pair("originator", ORIGINATOR);
    AuthorizationFlow {
        verifier,
        state,
        url: url.to_string(),
    }
}

#[must_use]
pub fn parse_authorization_input(input: &str) -> AuthorizationInput {
    let value = input.trim();
    if value.is_empty() {
        return AuthorizationInput {
            code: None,
            state: None,
        };
    }

    if let Ok(url) = Url::parse(value) {
        return AuthorizationInput {
            code: url
                .query_pairs()
                .find_map(|(key, value)| (key == "code").then(|| value.into_owned())),
            state: url
                .query_pairs()
                .find_map(|(key, value)| (key == "state").then(|| value.into_owned())),
        };
    }

    if let Some((code, state)) = value.split_once('#') {
        return AuthorizationInput {
            code: Some(code.to_string()),
            state: Some(state.to_string()),
        };
    }

    if value.contains("code=") {
        let parsed = url::form_urlencoded::parse(value.as_bytes()).collect::<Vec<_>>();
        return AuthorizationInput {
            code: parsed
                .iter()
                .find_map(|(key, value)| (key == "code").then(|| value.to_string())),
            state: parsed
                .iter()
                .find_map(|(key, value)| (key == "state").then(|| value.to_string())),
        };
    }

    AuthorizationInput {
        code: Some(value.to_string()),
        state: None,
    }
}

pub fn bind_browser_callback_listener() -> Result<TcpListener, String> {
    let listener = StdTcpListener::bind(CALLBACK_BIND_ADDR).map_err(|error| {
        format!("Failed to bind ChatGPT OAuth callback on {CALLBACK_BIND_ADDR}: {error}")
    })?;
    listener
        .set_nonblocking(true)
        .map_err(|error| format!("Failed to prepare ChatGPT OAuth callback listener: {error}"))?;
    TcpListener::from_std(listener)
        .map_err(|error| format!("Failed to create ChatGPT OAuth callback listener: {error}"))
}

/// Accepts one callback only; fails on timeout or cancellation.
pub async fn wait_for_browser_callback_on_listener(
    listener: TcpListener,
    timeout: Duration,
    cancellation: &CancellationToken,
) -> Result<AuthorizationInput, String> {
    let read = async {
        let (mut stream, _) = listener
            .accept()
            .await
            .map_err(|error| format!("ChatGPT OAuth callback accept failed: {error}"))?;
        let mut buffer = vec![0_u8; 4096];
        let read = stream
            .read(&mut buffer)
            .await
            .map_err(|error| format!("ChatGPT OAuth callback read failed: {error}"))?;
        let request = std::str::from_utf8(&buffer[..read])
            .map_err(|error| format!("ChatGPT OAuth callback was not UTF-8: {error}"))?;
        let input = parse_callback_request(request)?;
        let body = "ChatGPT login complete. You can return to your terminal.";
        let response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/plain; charset=utf-8\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = stream.write_all(response.as_bytes()).await;
        Ok(input)
    };
    tokio::select! {
        () = cancellation.cancelled() => Err("Login cancelled".to_string()),
        result = tokio::time::timeout(timeout, read) => {
            result.map_err(|_| "Timed out waiting for ChatGPT OAuth callback".to_string())?
        }
    }
}
pub fn authorization_code_from_input(
    input: &str,
    expected_state: Option<&str>,
) -> Result<String, String> {
    let parsed = parse_authorization_input(input);
    authorization_code_from_parsed_input(parsed, expected_state)
}

/// The state is compared only when both the input and the caller provide one.
pub fn authorization_code_from_parsed_input(
    input: AuthorizationInput,
    expected_state: Option<&str>,
) -> Result<String, String> {
    if let (Some(actual), Some(expected)) = (input.state.as_deref(), expected_state)
        && actual != expected
    {
        return Err("ChatGPT OAuth callback state did not match".to_string());
    }
    input
        .code
        .filter(|code| !code.trim().is_empty())
        .ok_or_else(|| "ChatGPT OAuth callback did not include an authorization code".to_string())
}

pub async fn exchange_browser_authorization_input_with_cancellation(
    client: &reqwest::Client,
    input: &str,
    verifier: &str,
    expected_state: Option<&str>,
    cancellation: &CancellationToken,
) -> Result<ProviderCredential, String> {
    let code = authorization_code_from_input(input, expected_state)?;
    exchange_authorization_code_with_cancellation(
        client,
        &code,
        verifier,
        REDIRECT_URI,
        cancellation,
    )
    .await
}

pub async fn exchange_browser_authorization_callback_with_cancellation(
    client: &reqwest::Client,
    input: AuthorizationInput,
    verifier: &str,
    expected_state: Option<&str>,
    cancellation: &CancellationToken,
) -> Result<ProviderCredential, String> {
    let code = authorization_code_from_parsed_input(input, expected_state)?;
    exchange_authorization_code_with_cancellation(
        client,
        &code,
        verifier,
        REDIRECT_URI,
        cancellation,
    )
    .await
}
fn parse_callback_request(request: &str) -> Result<AuthorizationInput, String> {
    let request_line = request
        .lines()
        .next()
        .ok_or_else(|| "ChatGPT OAuth callback request was empty".to_string())?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default();
    let target = parts.next().unwrap_or_default();
    if method != "GET" || target.is_empty() {
        return Err("ChatGPT OAuth callback was not a GET request".to_string());
    }
    let url = format!("http://localhost:1455{target}");
    Ok(parse_authorization_input(&url))
}

pub async fn refresh_token(
    client: &reqwest::Client,
    refresh_token: &str,
) -> Result<ProviderCredential, String> {
    let body = form_body(&[
        ("grant_type", "refresh_token"),
        ("refresh_token", refresh_token),
        ("client_id", CLIENT_ID),
    ]);
    let response = client
        .post(TOKEN_URL)
        .header("content-type", "application/x-www-form-urlencoded")
        .body(body)
        .send()
        .await
        .map_err(|error| format!("ChatGPT token refresh error: {error}"))?;
    read_token_response(response, "refresh").await
}

pub async fn exchange_authorization_code_with_cancellation(
    client: &reqwest::Client,
    code: &str,
    verifier: &str,
    redirect_uri: &str,
    cancellation: &CancellationToken,
) -> Result<ProviderCredential, String> {
    let body = form_body(&[
        ("grant_type", "authorization_code"),
        ("client_id", CLIENT_ID),
        ("code", code),
        ("code_verifier", verifier),
        ("redirect_uri", redirect_uri),
    ]);
    let response = await_with_login_cancellation(
        client
            .post(TOKEN_URL)
            .header("content-type", "application/x-www-form-urlencoded")
            .body(body)
            .send(),
        cancellation,
    )
    .await?
    .map_err(|error| format!("ChatGPT token exchange error: {error}"))?;
    read_token_response(response, "exchange").await
}

async fn await_with_login_cancellation<T>(
    future: impl Future<Output = T>,
    cancellation: &CancellationToken,
) -> Result<T, String> {
    tokio::pin!(future);
    tokio::select! {
        () = cancellation.cancelled() => Err("Login cancelled".to_string()),
        output = &mut future => Ok(output),
    }
}

pub async fn start_device_code_session_with_cancellation(
    client: &reqwest::Client,
    cancellation: &CancellationToken,
) -> Result<DeviceCodeSession, String> {
    let device = start_device_auth(client, cancellation).await?;
    let info = DeviceCodeInfo {
        user_code: device.user_code.clone(),
        verification_uri: DEVICE_VERIFICATION_URI.to_string(),
        interval: device.interval,
        expires_in: Duration::from_secs(DEVICE_CODE_TIMEOUT_SECONDS),
    };
    Ok(DeviceCodeSession { info, device })
}
async fn start_device_auth(
    client: &reqwest::Client,
    cancellation: &CancellationToken,
) -> Result<DeviceAuthInfo, String> {
    let response = await_with_login_cancellation(
        client
            .post(DEVICE_USER_CODE_URL)
            .json(&serde_json::json!({ "client_id": CLIENT_ID }))
            .send(),
        cancellation,
    )
    .await?
    .map_err(|error| format!("ChatGPT device code request error: {error}"))?;

    if !response.status().is_success() {
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        return Err(format!(
            "ChatGPT device code request failed with status {status}{suffix}",
            suffix = body_suffix(&body)
        ));
    }

    let json: DeviceCodeResponse = response
        .json()
        .await
        .map_err(|error| format!("Invalid ChatGPT device code response: {error}"))?;
    let interval = json
        .interval
        .as_ref()
        .and_then(interval_duration)
        .unwrap_or(DEFAULT_DEVICE_INTERVAL)
        .max(MINIMUM_DEVICE_INTERVAL);

    Ok(DeviceAuthInfo {
        device_auth_id: json.device_auth_id,
        user_code: json.user_code,
        interval,
    })
}
async fn read_token_response(
    response: reqwest::Response,
    operation: &str,
) -> Result<ProviderCredential, String> {
    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        return Err(format!(
            "ChatGPT token {operation} failed ({status}): {body}"
        ));
    }

    let token: TokenResponse = response
        .json()
        .await
        .map_err(|error| format!("ChatGPT token {operation} response missing fields: {error}"))?;
    let account_id = extract_account_id(&token.access_token)
        .ok_or_else(|| "Failed to extract accountId from token".to_string())?;
    Ok(ProviderCredential::oauth(
        token.access_token,
        token.refresh_token,
        now_unix_millis().saturating_add(token.expires_in.saturating_mul(1000)),
        Some(account_id),
    ))
}

async fn poll_device_auth(
    client: &reqwest::Client,
    device: &DeviceAuthInfo,
    cancellation: &CancellationToken,
) -> Result<DeviceTokenSuccess, DevicePollStatus> {
    let response = await_with_login_cancellation(
        client
            .post(DEVICE_TOKEN_URL)
            .json(&serde_json::json!({
                "device_auth_id": device.device_auth_id,
                "user_code": device.user_code,
            }))
            .send(),
        cancellation,
    )
    .await
    .map_err(DevicePollStatus::Failed)?
    .map_err(|error| {
        DevicePollStatus::Failed(format!("ChatGPT device auth polling error: {error}"))
    })?;

    let status = response.status();
    if status.is_success() {
        #[derive(Deserialize)]
        struct DeviceTokenResponse {
            authorization_code: String,
            code_verifier: String,
        }
        return response
            .json::<DeviceTokenResponse>()
            .await
            .map(|json| DeviceTokenSuccess {
                authorization_code: json.authorization_code,
                code_verifier: json.code_verifier,
            })
            .map_err(|error| {
                DevicePollStatus::Failed(format!(
                    "Invalid ChatGPT device auth token response: {error}"
                ))
            });
    }

    if status.as_u16() == 403 || status.as_u16() == 404 {
        return Err(DevicePollStatus::Pending);
    }

    let body = response.text().await.unwrap_or_default();
    match error_code(&body).as_deref() {
        Some("deviceauth_authorization_pending") => Err(DevicePollStatus::Pending),
        Some("slow_down") => Err(DevicePollStatus::SlowDown),
        _ => Err(DevicePollStatus::Failed(format!(
            "ChatGPT device auth failed with status {status}{suffix}",
            suffix = body_suffix(&body)
        ))),
    }
}

pub async fn poll_device_code_session_with_cancellation(
    client: &reqwest::Client,
    session: &DeviceCodeSession,
    sleep: impl Fn(Duration) -> std::pin::Pin<Box<dyn Future<Output = ()> + Send>>,
    cancellation: &CancellationToken,
) -> Result<ProviderCredential, String> {
    let success = poll_device_flow(client, &session.device, sleep, cancellation).await?;
    exchange_authorization_code_with_cancellation(
        client,
        &success.authorization_code,
        &success.code_verifier,
        DEVICE_REDIRECT_URI,
        cancellation,
    )
    .await
}
async fn poll_device_flow(
    client: &reqwest::Client,
    device: &DeviceAuthInfo,
    sleep: impl Fn(Duration) -> std::pin::Pin<Box<dyn Future<Output = ()> + Send>>,
    cancellation: &CancellationToken,
) -> Result<DeviceTokenSuccess, String> {
    let mut interval = device.interval.max(MINIMUM_DEVICE_INTERVAL);
    let deadline = std::time::Instant::now() + Duration::from_secs(DEVICE_CODE_TIMEOUT_SECONDS);
    let mut saw_slow_down = false;
    loop {
        if cancellation.is_cancelled() {
            return Err("Login cancelled".to_string());
        }
        if std::time::Instant::now() >= deadline {
            return Err(if saw_slow_down {
                "Device flow timed out after one or more slow_down responses".to_string()
            } else {
                "Device flow timed out".to_string()
            });
        }
        match poll_device_auth(client, device, cancellation).await {
            Ok(success) => return Ok(success),
            Err(DevicePollStatus::Pending) => {}
            Err(DevicePollStatus::SlowDown) => {
                saw_slow_down = true;
                interval = interval.saturating_add(SLOW_DOWN_INTERVAL_INCREMENT);
            }
            Err(DevicePollStatus::Failed(message)) => return Err(message),
        }
        sleep_or_cancel(sleep(interval), cancellation).await?;
    }
}

async fn sleep_or_cancel(
    future: std::pin::Pin<Box<dyn Future<Output = ()> + Send>>,
    cancellation: &CancellationToken,
) -> Result<(), String> {
    tokio::select! {
        () = cancellation.cancelled() => Err("Login cancelled".to_string()),
        () = future => Ok(()),
    }
}
/// Extracts `ChatGPT` account ID from a JWT access token.
#[must_use]
pub fn extract_account_id(access_token: &str) -> Option<String> {
    let mut parts = access_token.split('.');
    let _header = parts.next()?;
    let payload = parts.next()?;
    parts.next()?;
    let decoded = URL_SAFE_NO_PAD.decode(payload).ok()?;
    let json: Value = serde_json::from_slice(&decoded).ok()?;
    json.get(JWT_CLAIM_PATH)?
        .get("chatgpt_account_id")?
        .as_str()
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

fn pkce_challenge(verifier: &str) -> String {
    URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()))
}

fn random_base64_url(bytes: usize) -> String {
    let mut data = vec![0_u8; bytes];
    rand::rng().fill_bytes(&mut data);
    URL_SAFE_NO_PAD.encode(data)
}

fn form_body(params: &[(&str, &str)]) -> String {
    params
        .iter()
        .map(|(key, value)| {
            format!(
                "{}={}",
                urlencoding::encode(key),
                urlencoding::encode(value)
            )
        })
        .collect::<Vec<_>>()
        .join("&")
}
fn interval_duration(value: &Value) -> Option<Duration> {
    let seconds = match value {
        Value::Number(number) => number.as_f64()?,
        Value::String(value) => value.trim().parse::<f64>().ok()?,
        _ => return None,
    };
    seconds
        .is_finite()
        .then(|| Duration::from_secs_f64(seconds.max(0.0)))
}

fn error_code(body: &str) -> Option<String> {
    let json: Value = serde_json::from_str(body).ok()?;
    let error = json.get("error")?;
    if let Some(code) = error.as_str() {
        return Some(code.to_string());
    }
    error
        .get("code")
        .and_then(Value::as_str)
        .map(str::to_string)
}

fn body_suffix(body: &str) -> String {
    if body.trim().is_empty() {
        String::new()
    } else {
        format!(": {body}")
    }
}

fn now_unix_millis() -> u64 {
    let Ok(duration) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) else {
        return 0;
    };
    duration
        .as_secs()
        .saturating_mul(1000)
        .saturating_add(u64::from(duration.subsec_millis()))
}
