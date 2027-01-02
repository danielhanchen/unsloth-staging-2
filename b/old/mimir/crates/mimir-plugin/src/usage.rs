// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#![expect(
    clippy::derivable_impls,
    reason = "generated contract values cannot carry derives from this native service module"
)]

use std::{future::Future, pin::Pin, sync::Arc};

use mimir_runtime::ServiceKey;

pub const USAGE_QUERY_SERVICE: ServiceKey<UsageQueryService> = ServiceKey::new("mimir.usage-query");
pub use crate::carrier::bindings::mimir::usage::aggregate_usage::{
    DailyUsage as UsageDay, ModelUsage as UsageModel, QueryRequest as UsageQueryRequest,
    Scope as UsageScope, Snapshot as UsageQueryResponse, Totals as UsageTotals,
};

impl PartialEq for UsageQueryRequest {
    fn eq(&self, other: &Self) -> bool {
        self.scope == other.scope
            && self.start_date == other.start_date
            && self.end_date == other.end_date
            && self.as_of == other.as_of
            && self.timezone_offset_minutes == other.timezone_offset_minutes
    }
}
impl Eq for UsageQueryRequest {}

impl PartialEq for UsageTotals {
    fn eq(&self, other: &Self) -> bool {
        self.input_tokens == other.input_tokens
            && self.output_tokens == other.output_tokens
            && self.reasoning_tokens == other.reasoning_tokens
            && self.cache_read_tokens == other.cache_read_tokens
            && self.cache_write_tokens == other.cache_write_tokens
            && self.requests == other.requests
            && self.sessions == other.sessions
            && self.active_days == other.active_days
    }
}
impl Eq for UsageTotals {}

impl PartialEq for UsageModel {
    fn eq(&self, other: &Self) -> bool {
        self.provider == other.provider && self.model == other.model && self.totals == other.totals
    }
}
impl Eq for UsageModel {}

impl PartialEq for UsageDay {
    fn eq(&self, other: &Self) -> bool {
        self.date == other.date && self.tokens == other.tokens && self.requests == other.requests
    }
}
impl Eq for UsageDay {}

impl PartialEq for UsageQueryResponse {
    fn eq(&self, other: &Self) -> bool {
        self.totals == other.totals && self.models == other.models && self.daily == other.daily
    }
}
impl Eq for UsageQueryResponse {}

impl Default for UsageTotals {
    fn default() -> Self {
        Self {
            input_tokens: 0,
            output_tokens: 0,
            reasoning_tokens: 0,
            cache_read_tokens: 0,
            cache_write_tokens: 0,
            requests: 0,
            sessions: 0,
            active_days: 0,
        }
    }
}

impl Default for UsageModel {
    fn default() -> Self {
        Self {
            provider: String::new(),
            model: String::new(),
            totals: UsageTotals::default(),
        }
    }
}

impl Default for UsageDay {
    fn default() -> Self {
        Self {
            date: String::new(),
            tokens: 0,
            requests: 0,
        }
    }
}

impl Default for UsageQueryResponse {
    fn default() -> Self {
        Self {
            totals: UsageTotals::default(),
            models: Vec::new(),
            daily: Vec::new(),
        }
    }
}

type QueryFuture = Pin<Box<dyn Future<Output = Result<UsageQueryResponse, String>> + Send>>;
type QueryFn = dyn Fn(String, UsageQueryRequest, tokio_util::sync::CancellationToken) -> QueryFuture
    + Send
    + Sync;

/// Authorization is checked by plugin identity on every query.
#[derive(Clone)]
pub struct UsageQueryService {
    query: Arc<QueryFn>,
}

impl UsageQueryService {
    pub fn new<F, Fut>(query: F) -> Self
    where
        F: Fn(String, UsageQueryRequest, tokio_util::sync::CancellationToken) -> Fut
            + Send
            + Sync
            + 'static,
        Fut: Future<Output = Result<UsageQueryResponse, String>> + Send + 'static,
    {
        Self {
            query: Arc::new(move |plugin_id, request, cancellation| {
                Box::pin(query(plugin_id, request, cancellation))
            }),
        }
    }

    /// The caller must keep this future until it settles; cancellation is cooperative.
    pub async fn query(
        &self,
        plugin_id: String,
        request: UsageQueryRequest,
        cancellation: tokio_util::sync::CancellationToken,
    ) -> Result<UsageQueryResponse, String> {
        (self.query)(plugin_id, request, cancellation).await
    }
}
