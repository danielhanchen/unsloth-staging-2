// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

pub use mimir_types::{ExecutionBudgetSource, ExecutionTerminalCause};

#[derive(Debug, Clone)]
pub struct ExecutionWindow {
    started: Instant,
    started_at: String,
    total: Duration,
    source: ExecutionBudgetSource,
}

impl PartialEq for ExecutionWindow {
    fn eq(&self, other: &Self) -> bool {
        self.started == other.started
            && self.started_at == other.started_at
            && self.total == other.total
            && self.source == other.source
    }
}

impl Eq for ExecutionWindow {}

impl ExecutionWindow {
    /// Panics when `total` is zero or `source` is unbounded.
    #[must_use]
    pub fn new(total: Duration, source: ExecutionBudgetSource) -> Self {
        assert!(!total.is_zero(), "execution windows must be positive");
        assert_ne!(
            source,
            ExecutionBudgetSource::InteractiveUnbounded,
            "bounded windows require a bounded budget source"
        );
        Self {
            started: Instant::now(),
            started_at: utc_now(),
            total,
            source,
        }
    }

    /// Returns `None` when the deadline has already been reached; panics when `source` is unbounded.
    #[must_use]
    pub fn ending_at(deadline: Instant, source: ExecutionBudgetSource) -> Option<Self> {
        assert_ne!(
            source,
            ExecutionBudgetSource::InteractiveUnbounded,
            "bounded windows require a bounded budget source"
        );
        let started = Instant::now();
        let total = deadline.checked_duration_since(started)?;
        if total.is_zero() {
            return None;
        }
        Some(Self {
            started,
            started_at: utc_now(),
            total,
            source,
        })
    }

    #[must_use]
    pub const fn total(&self) -> Duration {
        self.total
    }

    #[must_use]
    pub fn deadline(&self) -> Instant {
        self.started + self.total
    }

    #[must_use]
    pub fn remaining(&self) -> Duration {
        self.deadline().saturating_duration_since(Instant::now())
    }

    #[must_use]
    pub const fn source(&self) -> ExecutionBudgetSource {
        self.source
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ExecutionSnapshot {
    pub elapsed_ms: u64,
    pub remaining_ms: Option<u64>,
    pub hard_deadline_reached: bool,
    pub model_calls: u32,
    pub tool_calls: u32,

    pub budget_source: ExecutionBudgetSource,
    pub finalization_reserve_active: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ExecutionSummary {
    pub budget_source: ExecutionBudgetSource,
    pub budget_limit_ms: Option<u64>,
    pub started_at: String,
    pub deadline_at: Option<String>,
    pub consumed_ms: u64,
    pub terminal_cause: ExecutionTerminalCause,
    pub model_calls: u32,
    pub tool_calls: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CheckpointAdmission {
    Unbounded,
    /// The checkpoint must finish by the run's hard deadline.
    Granted(RunnerGrant),
    InsufficientTime,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExecutionBoundary {
    HardDeadline,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RunnerGrant {
    pub(crate) deadline: Instant,
}

const CHECKPOINT_MIN_ALLOWANCE: Duration = Duration::from_secs(5);
/// Time a retry must leave for provider setup and useful response progress.
const PROVIDER_ATTEMPT_ALLOWANCE: Duration = Duration::from_secs(5);

/// Tail reserved for goal integration, verification, and reporting.
const FINALIZATION_RESERVE: Duration = Duration::from_secs(30);

#[derive(Debug)]
pub struct ExecutionController {
    provider_turn_id: String,
    started: Instant,
    started_at: String,
    total: Option<Duration>,
    source: ExecutionBudgetSource,
    model_calls: AtomicU32,
    tool_calls: AtomicU32,
    by_owner: CancellationToken,
}

impl ExecutionController {
    #[must_use]
    pub fn new(window: Option<&ExecutionWindow>) -> Self {
        match window {
            Some(window) => Self {
                provider_turn_id: uuid::Uuid::new_v4().to_string(),
                started: window.started,
                started_at: window.started_at.clone(),
                total: Some(window.total),
                source: window.source,
                model_calls: AtomicU32::new(0),
                tool_calls: AtomicU32::new(0),
                by_owner: CancellationToken::new(),
            },
            None => Self {
                provider_turn_id: uuid::Uuid::new_v4().to_string(),
                started: Instant::now(),
                started_at: utc_now(),
                total: None,
                source: ExecutionBudgetSource::InteractiveUnbounded,
                model_calls: AtomicU32::new(0),
                tool_calls: AtomicU32::new(0),
                by_owner: CancellationToken::new(),
            },
        }
    }

    /// Owner cancellation, unlike a cancel request, is recorded as `ParentCancelled`.
    #[must_use]
    pub(crate) fn cancelled_by_owner(mut self, by_owner: CancellationToken) -> Self {
        self.by_owner = by_owner;
        self
    }

    #[must_use]
    pub(crate) fn cancelled_cause(&self) -> ExecutionTerminalCause {
        if self.by_owner.is_cancelled() {
            ExecutionTerminalCause::ParentCancelled
        } else {
            ExecutionTerminalCause::UserCancelled
        }
    }

    #[must_use]
    pub(crate) fn provider_turn_id(&self) -> &str {
        &self.provider_turn_id
    }

    #[must_use]
    pub(crate) fn grant(&self) -> Option<RunnerGrant> {
        self.total.map(|total| RunnerGrant {
            deadline: self.started + total,
        })
    }

    #[must_use]
    pub(crate) fn checkpoint_grant(&self) -> CheckpointAdmission {
        let Some(grant) = self.grant() else {
            return CheckpointAdmission::Unbounded;
        };
        if Instant::now()
            .checked_add(CHECKPOINT_MIN_ALLOWANCE)
            .is_some_and(|needed_until| needed_until <= grant.deadline)
        {
            CheckpointAdmission::Granted(grant)
        } else {
            CheckpointAdmission::InsufficientTime
        }
    }

    #[must_use]
    pub(crate) fn retry_fits(&self, delay: Duration) -> bool {
        self.grant().is_none_or(|grant| {
            Instant::now()
                .checked_add(delay.saturating_add(PROVIDER_ATTEMPT_ALLOWANCE))
                .is_some_and(|needed_until| needed_until <= grant.deadline)
        })
    }

    #[must_use]
    pub fn snapshot(&self) -> ExecutionSnapshot {
        self.snapshot_at(Instant::now())
    }

    pub fn record_model_call(&self) {
        self.model_calls.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_tool_calls(&self, count: usize) {
        let count = u32::try_from(count).unwrap_or(u32::MAX);
        self.tool_calls.fetch_add(count, Ordering::Relaxed);
    }

    #[must_use]
    pub fn finish(&self, cause: ExecutionTerminalCause) -> ExecutionSummary {
        self.finish_at(Instant::now(), cause)
    }

    pub(crate) fn snapshot_at(&self, now: Instant) -> ExecutionSnapshot {
        let elapsed = now.checked_duration_since(self.started).unwrap_or_default();
        let model_calls = self.model_calls.load(Ordering::Relaxed);
        let tool_calls = self.tool_calls.load(Ordering::Relaxed);
        let Some(total) = self.total else {
            return ExecutionSnapshot {
                elapsed_ms: duration_ms(elapsed),
                remaining_ms: None,
                hard_deadline_reached: false,
                model_calls,
                tool_calls,

                budget_source: self.source,
                finalization_reserve_active: false,
            };
        };
        ExecutionSnapshot {
            elapsed_ms: duration_ms(elapsed),
            remaining_ms: Some(duration_ms(total.saturating_sub(elapsed))),
            hard_deadline_reached: elapsed >= total,
            model_calls,
            tool_calls,

            budget_source: self.source,
            finalization_reserve_active: total.saturating_sub(elapsed) <= FINALIZATION_RESERVE,
        }
    }

    pub(crate) fn finish_at(
        &self,
        now: Instant,
        cause: ExecutionTerminalCause,
    ) -> ExecutionSummary {
        let snapshot = self.snapshot_at(now);
        ExecutionSummary {
            budget_source: self.source,
            budget_limit_ms: self.total.map(duration_ms),
            started_at: self.started_at.clone(),
            deadline_at: self
                .total
                .and_then(|total| display_deadline(&self.started_at, total)),
            consumed_ms: snapshot.elapsed_ms,
            terminal_cause: cause,
            model_calls: self.model_calls.load(Ordering::Relaxed),
            tool_calls: self.tool_calls.load(Ordering::Relaxed),
        }
    }
}

fn duration_ms(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

fn utc_now() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

fn display_deadline(started_at: &str, total: Duration) -> Option<String> {
    let started = chrono::DateTime::parse_from_rfc3339(started_at).ok()?;
    let total = chrono::Duration::from_std(total).ok()?;
    Some(
        (started + total)
            .with_timezone(&chrono::Utc)
            .to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
    )
}
