// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use reqwest::header::{HeaderMap, HeaderValue};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{MAX_RESULTS, SearchRequest, SearchResult, WebSearchProvider};
use crate::ToolContext;
use crate::tool_primitives::http::{NetworkPolicy, request};
use crate::web::parallel;

pub(super) async fn search(
    provider: WebSearchProvider,
    request: &SearchRequest,
    ctx: &ToolContext,
) -> Result<Vec<SearchResult>, String> {
    match provider {
        WebSearchProvider::Parallel => {
            let pages = parallel::search(&request.objective, &request.queries, ctx).await?;
            Ok(pages
                .into_iter()
                .map(|page| {
                    result(
                        page.url,
                        page.title,
                        page.excerpts.join("\n…\n"),
                        page.publish_date,
                    )
                })
                .collect())
        }
        WebSearchProvider::Exa => {
            let body = json!({"query": request.objective, "type": "auto", "numResults": MAX_RESULTS,
                "contents": {"highlights": {"maxCharacters": 1200}}});
            let key = api_key("EXA_API_KEY", provider)?;
            let response = keyed(
                provider,
                "https://api.exa.ai/search",
                "x-api-key",
                &key,
                body,
                ctx,
            )
            .await?;
            parse_exa(&response)
        }
        // Firecrawl runs a keyword search; the first query is the primary one.
        WebSearchProvider::Firecrawl => {
            let body = json!({"query": request.queries[0], "limit": MAX_RESULTS,
                "sources": ["web"], "timeout": 20000});
            let key = api_key("FIRECRAWL_API_KEY", provider)?;
            let response = keyed(
                provider,
                "https://api.firecrawl.dev/v2/search",
                "authorization",
                &format!("Bearer {key}"),
                body,
                ctx,
            )
            .await?;
            parse_firecrawl(&response)
        }
    }
}

fn api_key(variable: &str, provider: WebSearchProvider) -> Result<String, String> {
    std::env::var(variable)
        .ok()
        .map(|key| key.trim().to_string())
        .filter(|key| !key.is_empty())
        .ok_or_else(|| {
            format!("Web search is set to {provider}, which needs {variable}. Ask the user to set it, or to choose another provider in /settings.")
        })
}

async fn keyed(
    provider: WebSearchProvider,
    url: &str,
    header: &'static str,
    secret: &str,
    body: Value,
    ctx: &ToolContext,
) -> Result<Vec<u8>, String> {
    let mut value = HeaderValue::from_str(secret)
        .map_err(|_| format!("The {provider} API key is not a valid header value"))?;
    value.set_sensitive(true);
    let mut headers = HeaderMap::new();
    headers.insert(header, value);
    let response = request(
        reqwest::Method::POST,
        url,
        headers,
        Some(body),
        NetworkPolicy::PublicOnly,
        ctx,
    )
    .await?;
    // Do not echo response bodies: they can reflect credentials.
    match response.status {
        200..=299 => Ok(response.body),
        401 | 403 => Err(format!(
            "{provider} rejected the API key (HTTP {})",
            response.status
        )),
        402 | 429 => Err(format!(
            "{provider} rate-limited the search or the account is out of credits (HTTP {})",
            response.status
        )),
        status => Err(format!("{provider} returned HTTP {status}")),
    }
}

fn result(
    url: String,
    title: Option<String>,
    excerpt: String,
    published: Option<String>,
) -> SearchResult {
    SearchResult {
        title: title
            .filter(|title| !title.trim().is_empty())
            .unwrap_or_else(|| "(no title)".into()),
        url,
        published: published.filter(|date| !date.trim().is_empty()),
        excerpt,
    }
}

#[derive(Deserialize)]
struct ExaResponse {
    results: Vec<ExaResult>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ExaResult {
    url: String,
    title: Option<String>,
    #[serde(default)]
    highlights: Vec<String>,
    text: Option<String>,
    published_date: Option<String>,
}

fn parse_exa(body: &[u8]) -> Result<Vec<SearchResult>, String> {
    let response: ExaResponse =
        serde_json::from_slice(body).map_err(|_| "Invalid Exa search response".to_string())?;
    Ok(response
        .results
        .into_iter()
        .map(|found| {
            let excerpt = if found.highlights.is_empty() {
                found.text.unwrap_or_default()
            } else {
                found.highlights.join("\n…\n")
            };
            result(found.url, found.title, excerpt, found.published_date)
        })
        .collect())
}

#[derive(Deserialize)]
struct FirecrawlResponse {
    success: bool,
    data: Option<FirecrawlData>,
}
#[derive(Deserialize)]
struct FirecrawlData {
    web: Vec<FirecrawlResult>,
}
#[derive(Deserialize)]
struct FirecrawlResult {
    url: String,
    title: Option<String>,
    description: Option<String>,
}

fn parse_firecrawl(body: &[u8]) -> Result<Vec<SearchResult>, String> {
    let response: FirecrawlResponse = serde_json::from_slice(body)
        .map_err(|_| "Invalid Firecrawl search response".to_string())?;
    if !response.success {
        return Err("Firecrawl search was unsuccessful".into());
    }
    let data = response
        .data
        .ok_or("Firecrawl response omitted search data")?;
    Ok(data
        .web
        .into_iter()
        .map(|found| {
            result(
                found.url,
                found.title,
                found.description.unwrap_or_default(),
                None,
            )
        })
        .collect())
}
