// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::{MimirError, Result};

use std::time::Duration;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{Agent, ExecutionController, events::AgentControl};

use super::{context_events::record_completed_model_turn, request};
#[derive(Clone, Copy)]

pub(super) enum RetryRequest {
    Unchanged,
    Rebuild,
}

#[derive(Clone, Copy)]
pub(super) struct RetryPlan {
    pub(super) request: RetryRequest,
    pub(super) attempt: u32,
    pub(super) max_retries: u32,
    /// The server loads its model, which uses up none of the retries.
    pub(super) loading: bool,
}

/// How long a request waits for a server that says it is loading its model.
pub(super) const LOADING_LIMIT: Duration = Duration::from_mins(10);
const LOADING_POLL: Duration = Duration::from_secs(2);

impl RetryPlan {
    pub(super) fn wait_delay(&self, error: &MimirError) -> Duration {
        if self.loading {
            return error
                .retry_after()
                .map_or(LOADING_POLL, |delay| delay.min(Duration::from_secs(30)));
        }
        match self.request {
            RetryRequest::Unchanged => request::stream_retry_wait_duration(error, self.attempt),
            RetryRequest::Rebuild => request::assistant_retry_wait_duration(error, self.attempt),
        }
    }
}

pub(super) fn retry_plan(
    error: &MimirError,
    semantic_output: bool,
    retry_count: u32,
    stream_retry_count: u32,
    loading: bool,
) -> Option<RetryPlan> {
    if !error.is_retryable() {
        return None;
    }
    if loading {
        return Some(RetryPlan {
            request: RetryRequest::Unchanged,
            attempt: stream_retry_count,
            max_retries: request::STREAM_ATTEMPT_MAX_RETRIES,
            loading,
        });
    }
    if matches!(error, MimirError::ProviderStream { .. }) {
        // The failed attempt committed nothing, so replaying it repeats no tool side effects.
        return request::can_retry_stream(stream_retry_count).then_some(RetryPlan {
            request: RetryRequest::Unchanged,
            attempt: stream_retry_count.saturating_add(1),
            max_retries: request::STREAM_ATTEMPT_MAX_RETRIES,
            loading,
        });
    }
    if semantic_output {
        return None;
    }
    request::can_retry_assistant(retry_count).then_some(RetryPlan {
        request: RetryRequest::Rebuild,
        attempt: retry_count.saturating_add(1),
        max_retries: request::ASSISTANT_RETRY_MAX_RETRIES,
        loading,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "retry handling needs explicit cancellation, event, turn, and attempt state"
)]
pub(super) async fn handle_failed_provider_attempt(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    turn: u32,
    model: &str,
    retry_count: &mut u32,
    stream_retry_count: &mut u32,
    retry_plan: Option<RetryPlan>,
    error: MimirError,
) -> Result<RetryRequest> {
    if error.is_context_limit() || retry_plan.is_none() {
        let failed_response = request::provider_error_response(model, &error);
        record_completed_model_turn(agent, event_tx, turn, &failed_response).await?;
        return Err(error);
    }
    let retry_plan = retry_plan.expect("retry plan checked above");

    match retry_plan.request {
        RetryRequest::Unchanged => *stream_retry_count = retry_plan.attempt,
        RetryRequest::Rebuild => *retry_count = retry_plan.attempt,
    }
    wait_for_retry(
        agent,
        event_tx,
        control_rx,
        run_cancel,
        graceful_cancel,
        retry_plan,
        &error,
    )
    .await?;
    Ok(retry_plan.request)
}

async fn wait_for_retry(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    retry_plan: RetryPlan,
    error: &MimirError,
) -> Result<()> {
    match request::wait_before_provider_retry(
        agent,
        event_tx,
        control_rx,
        run_cancel,
        graceful_cancel,
        retry_plan.attempt,
        retry_plan.max_retries,
        retry_plan.wait_delay(error),
        error,
    )
    .await
    {
        Ok(()) => Ok(()),
        Err(request::ModelAttemptError::Cancelled { .. }) => Err(MimirError::Cancelled),
        Err(request::ModelAttemptError::Boundary { .. }) => {
            unreachable!("retry waits do not carry execution grants")
        }
        Err(
            request::ModelAttemptError::Fatal(error)
            | request::ModelAttemptError::Failed { error, .. },
        ) => Err(error),
    }
}

pub(super) fn retry_refusal_reason(
    execution: &ExecutionController,
    error: &MimirError,
    retry_plan: RetryPlan,
) -> Option<String> {
    let delay = retry_plan.wait_delay(error);
    (!execution.retry_fits(delay)).then(|| {
        format!(
            "Skipped provider retry {}: its {}ms delay plus the minimum attempt allowance would cross the hard deadline.",
            retry_plan.attempt,
            delay.as_millis(),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_loading_server_uses_up_no_retries() {
        let error = |body: &str| MimirError::ProviderStatus {
            status: 503,
            message: body.into(),
        };
        let failure = mimir_types::classify_provider_http_failure(503, "Loading model", None);
        let loading = MimirError::ProviderStream { failure };
        let spent = request::STREAM_ATTEMPT_MAX_RETRIES;
        let plan = retry_plan(&loading, false, 0, spent, loading.is_model_loading()).unwrap();
        assert_eq!(plan.attempt, spent);
        assert_eq!(plan.wait_delay(&loading), LOADING_POLL);
        // Past the limit, and for every other refusal, the budget holds.
        assert!(retry_plan(&loading, false, 0, spent, false).is_none());
        assert!(!error("Service Unavailable").is_model_loading());
    }
}
