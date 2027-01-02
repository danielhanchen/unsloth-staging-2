// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Anonymous use is rate-limited per `session_id`, so we send the Mimir session.

use reqwest::header::{HeaderMap, HeaderValue};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::ToolContext;
use crate::tool_primitives::http::{NetworkPolicy, request};

const ENDPOINT: &str = "https://search.parallel.ai/mcp";
const API_KEY: &str = "PARALLEL_API_KEY";

#[derive(Debug, Deserialize)]
pub(crate) struct Page {
    pub url: String,
    pub title: Option<String>,
    pub publish_date: Option<String>,
    #[serde(default)]
    pub excerpts: Vec<String>,
    pub full_content: Option<String>,
}

#[derive(Deserialize)]
struct Pages {
    #[serde(default)]
    results: Vec<Page>,
}

pub(crate) async fn search(
    objective: &str,
    queries: &[String],
    ctx: &ToolContext,
) -> Result<Vec<Page>, String> {
    call(
        "web_search",
        json!({"objective": objective, "search_queries": queries}),
        ctx,
    )
    .await
}

pub(crate) async fn fetch(url: &str, ctx: &ToolContext) -> Result<Page, String> {
    call(
        "web_fetch",
        json!({"urls": [url], "full_content": true}),
        ctx,
    )
    .await?
    .into_iter()
    .find(|page| {
        page.full_content
            .as_deref()
            .is_some_and(|text| !text.trim().is_empty())
    })
    .ok_or_else(|| "Parallel could not read the page".into())
}

async fn call(tool: &str, mut arguments: Value, ctx: &ToolContext) -> Result<Vec<Page>, String> {
    let mut session: String = format!("mimir-{}", ctx.session_id);
    session.truncate(100);
    arguments["session_id"] = session.into();
    let body = json!({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": tool, "arguments": arguments},
    });
    let mut headers = HeaderMap::new();
    headers.insert(
        reqwest::header::ACCEPT,
        HeaderValue::from_static("application/json, text/event-stream"),
    );
    if let Some(key) = std::env::var(API_KEY)
        .ok()
        .filter(|key| !key.trim().is_empty())
    {
        let mut value = HeaderValue::from_str(&format!("Bearer {}", key.trim()))
            .map_err(|_| format!("{API_KEY} is not a valid header value"))?;
        value.set_sensitive(true);
        headers.insert(reqwest::header::AUTHORIZATION, value);
    }
    let response = request(
        reqwest::Method::POST,
        ENDPOINT,
        headers,
        Some(body),
        NetworkPolicy::PublicOnly,
        ctx,
    )
    .await?;
    match response.status {
        200..=299 => {}
        402 | 429 => {
            return Err(format!(
                "Parallel rate-limited the request (HTTP {}); retry shortly, or set {API_KEY} for higher limits",
                response.status
            ));
        }
        // Do not echo response bodies: they can reflect credentials.
        status => return Err(format!("Parallel returned HTTP {status}")),
    }
    parse(&response.body)
}

fn parse(body: &[u8]) -> Result<Vec<Page>, String> {
    let text = String::from_utf8_lossy(body);
    let reply: Value = text
        .lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .chain(std::iter::once(text.as_ref()))
        .find_map(|candidate| serde_json::from_str(candidate.trim()).ok())
        .ok_or("Invalid Parallel response")?;
    if let Some(error) = reply.get("error") {
        let message = error
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("request failed");
        return Err(format!("Parallel: {}", super::bounded(message, 300)));
    }
    let result = reply.get("result").ok_or("Invalid Parallel response")?;
    let content = result
        .get("content")
        .and_then(Value::as_array)
        .and_then(|content| content.iter().find_map(|part| part.get("text")?.as_str()))
        .ok_or("Parallel returned no content")?;
    if result.get("isError").and_then(Value::as_bool) == Some(true) {
        return Err(format!("Parallel: {}", super::bounded(content, 300)));
    }
    serde_json::from_str::<Pages>(content)
        .map(|pages| pages.results)
        .map_err(|_| "Invalid Parallel result".into())
}
