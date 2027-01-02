// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod document;
pub(crate) mod parallel;
mod store;

use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use reqwest::header::{HeaderMap, HeaderValue};
use tokio::sync::Semaphore;

use crate::ToolContext;
use crate::tool_primitives::http::{self, NetworkPolicy};
pub(crate) use document::Document;
use document::Unextracted;

/// Per web tool call, within the caller's deadline.
const BUDGET: Duration = Duration::from_secs(30);

pub(crate) struct WebState {
    documents: Mutex<store::DocumentStore>,
    pub(crate) requests: Semaphore,
}

impl Default for WebState {
    fn default() -> Self {
        Self {
            documents: Mutex::new(store::DocumentStore::default()),
            requests: Semaphore::new(4),
        }
    }
}

pub(crate) fn budgeted(ctx: &ToolContext) -> ToolContext {
    let mut context = ctx.clone();
    let deadline = tokio::time::Instant::now() + BUDGET;
    context.invocation_deadline = Some(crate::InvocationDeadline::new(
        ctx.invocation_deadline
            .map_or(deadline, |old| old.instant().min(deadline)),
    ));
    context
}

pub(crate) fn check(ctx: &ToolContext, operation: &str) -> Result<(), String> {
    if ctx.cancel_token.is_cancelled() {
        return Err(format!("{operation} cancelled"));
    }
    if ctx
        .invocation_deadline
        .is_some_and(|deadline| deadline.remaining().is_zero())
    {
        return Err(format!("{operation} deadline exceeded"));
    }
    Ok(())
}

pub(crate) fn bounded(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        return text.to_string();
    }
    let mut result: String = text.chars().take(limit.saturating_sub(1)).collect();
    result.push('…');
    result
}

pub(crate) fn recall(url: &str, ctx: &ToolContext) -> Option<Arc<Document>> {
    ctx.tool_runtime.web.documents.lock().get(url)
}

pub(crate) async fn read(url: &str, ctx: &ToolContext) -> Result<Arc<Document>, String> {
    let document = fetch(url, ctx).await?;
    Ok(ctx
        .tool_runtime
        .web
        .documents
        .lock()
        .insert(url.to_string(), document))
}

async fn fetch(url: &str, ctx: &ToolContext) -> Result<Document, String> {
    let url = raw_source(http::validate_url(url)?);
    let context = budgeted(ctx);
    let result = match direct(url.as_str(), &context).await {
        Ok(document) => Ok(document),
        Err(Unextracted::Unreadable(reason)) => remote(&url, &reason, &context).await,
        Err(Unextracted::Failed(error)) => Err(error),
    };
    check(&context, "Fetch")?;
    let mut document = result?;
    document.bound();
    Ok(document)
}

/// GitHub file pages wrap the file in site chrome.
fn raw_source(url: reqwest::Url) -> reqwest::Url {
    if url.host_str() != Some("github.com") {
        return url;
    }
    let segments: Vec<&str> = url
        .path_segments()
        .map(Iterator::collect)
        .unwrap_or_default();
    match segments.as_slice() {
        [owner, repository, "blob", rest @ ..] if !rest.is_empty() => {
            reqwest::Url::parse(&format!(
                "https://raw.githubusercontent.com/{owner}/{repository}/{}",
                rest.join("/")
            ))
            .unwrap_or(url)
        }
        _ => url,
    }
}

/// Reads from this machine, so local development servers are reachable too.
async fn direct(url: &str, ctx: &ToolContext) -> Result<Document, Unextracted> {
    let mut headers = HeaderMap::new();
    // Sites that publish Markdown for agents serve it for this preference.
    headers.insert(
        reqwest::header::ACCEPT,
        HeaderValue::from_static("text/markdown, text/html;q=0.9, text/plain;q=0.8, */*;q=0.5"),
    );
    let response = http::request(
        reqwest::Method::GET,
        url,
        headers,
        None,
        NetworkPolicy::Any,
        ctx,
    )
    .await
    .map_err(Unextracted::Failed)?;
    match response.status {
        200..=299 => {}
        403 | 429 | 503 => {
            return Err(Unextracted::Unreadable(format!(
                "the site refused a direct request (HTTP {})",
                response.status
            )));
        }
        status => {
            return Err(Unextracted::Failed(format!(
                "HTTP status {status} fetching source"
            )));
        }
    }
    let mime = response
        .content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if mime == "application/pdf" || response.body.starts_with(b"%PDF-") {
        return Err(Unextracted::Unreadable("the source is a PDF".into()));
    }
    let text = response.text();
    let looks_html = text
        .trim_start()
        .get(..15)
        .is_some_and(|prefix| prefix.to_ascii_lowercase().starts_with("<!doctype html"))
        || text.trim_start().to_ascii_lowercase().starts_with("<html");
    if mime.contains("html") || (mime.is_empty() && looks_html) {
        return document::html_document(&text, &response.final_url, ctx);
    }
    let textual = mime.starts_with("text/")
        || mime.contains("json")
        || mime.contains("xml")
        || mime.contains("javascript")
        || mime == "application/yaml"
        || mime.is_empty();
    if !textual || response.body.contains(&0) {
        return Err(Unextracted::Failed(format!(
            "Unsupported binary content type: {mime}"
        )));
    }
    if text.trim().is_empty() {
        return Err(Unextracted::Failed(
            "Source returned an empty document".into(),
        ));
    }
    Ok(Document {
        final_url: response.final_url,
        title: None,
        text,
        warnings: vec![],
    })
}

async fn remote(url: &reqwest::Url, reason: &str, ctx: &ToolContext) -> Result<Document, String> {
    if !http::is_public(url).await {
        return Err(format!("Could not read {url}: {reason}"));
    }
    let page = parallel::fetch(url.as_str(), ctx).await.map_err(|error| {
        format!("Could not read {url}: {reason}; reading it through Parallel failed: {error}")
    })?;
    Ok(Document {
        final_url: page.url,
        title: page.title,
        text: page.full_content.unwrap_or_default(),
        warnings: vec![format!("Read through Parallel because {reason}")],
    })
}
