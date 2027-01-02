// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::collections::{BTreeMap, HashSet};

use chrono::{DateTime, Datelike, Duration, FixedOffset, NaiveDate, TimeZone, Utc};
use mimir_types::{MimirError, Result, Usage};

use super::{
    DailyUsage, ModelUsage, UsagePeriods, UsageQuery, UsageQueryModel, UsageQueryResult,
    UsageQueryScope, UsageRecord, UsageService, UsageSnapshot, UsageSource, UsageTotals,
};

pub(super) struct Fact<'a> {
    pub completed_at: DateTime<Utc>,
    pub root: &'a str,
    pub provider: &'a str,
    pub model: &'a str,
    tokens: UsageTotals,
}

impl<'a> Fact<'a> {
    pub fn new(
        completed_at: DateTime<Utc>,
        root: &'a str,
        provider: &'a str,
        model: &'a str,
        source: UsageSource,
        usage: &Usage,
        reported: bool,
    ) -> Self {
        let mut tokens = UsageTotals {
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
            reasoning_tokens: usage.reasoning_tokens,
            cache_read_tokens: usage.cache_read_tokens,
            cache_write_tokens: usage.cache_write_tokens,
            cache_read_reported_requests: u64::from(reported),
            cache_reported_input_tokens: if reported { usage.input_tokens } else { 0 },
            requests: 1,
            ..UsageTotals::default()
        };
        if source.is_conversation() {
            tokens.conversation = tokens.cache();
        }
        Self {
            completed_at,
            root,
            provider,
            model,
            tokens,
        }
    }
}

/// Weeks start on Monday in `timezone`; `root_session_id` includes completed child requests of that root.
#[must_use]
pub fn aggregate_usage<Tz: TimeZone>(
    records: &[UsageRecord],
    now: DateTime<Utc>,
    timezone: &Tz,
    root_session_id: &str,
) -> UsageSnapshot {
    let mut accumulator = SnapshotAccumulator::new(root_session_id, now, timezone);
    let mut seen = HashSet::new();
    for record in records.iter().filter(|record| record.completed_at <= now) {
        if seen.insert(record.id.as_str()) {
            accumulator.record(&Fact::new(
                record.completed_at,
                &record.root_session_id,
                &record.provider,
                &record.model,
                record.source,
                &record.usage,
                record.usage.cache_read_reported(),
            ));
        }
    }
    accumulator.finish()
}

pub(super) struct SnapshotAccumulator<'a, Tz: TimeZone> {
    root: &'a str,
    now: DateTime<Utc>,
    timezone: &'a Tz,
    today: NaiveDate,
    activity_start: NaiveDate,
    overview: PeriodAccumulator,
    models: BTreeMap<(String, String), PeriodAccumulator>,
    activity: BTreeMap<NaiveDate, DailyUsage>,
    session_activity: BTreeMap<NaiveDate, DailyUsage>,
}

impl<'a, Tz: TimeZone> SnapshotAccumulator<'a, Tz> {
    pub fn new(root: &'a str, now: DateTime<Utc>, timezone: &'a Tz) -> Self {
        let today = now.with_timezone(timezone).date_naive();
        Self {
            root,
            now,
            timezone,
            today,
            activity_start: today - Duration::days(364),
            overview: PeriodAccumulator::default(),
            models: BTreeMap::new(),
            activity: BTreeMap::new(),
            session_activity: BTreeMap::new(),
        }
    }

    pub fn record(&mut self, fact: &Fact<'_>) {
        if fact.completed_at > self.now {
            return;
        }
        let date = fact.completed_at.with_timezone(self.timezone).date_naive();
        let membership = PeriodMembership {
            session: fact.root == self.root,
            week: date.iso_week() == self.today.iso_week(),
            month: date.year() == self.today.year() && date.month() == self.today.month(),
        };
        self.overview.record(fact, membership, date);
        self.models
            .entry((fact.provider.to_owned(), fact.model.to_owned()))
            .or_default()
            .record(fact, membership, date);
        if date >= self.activity_start {
            record_activity(&mut self.activity, fact, date);
            if membership.session {
                record_activity(&mut self.session_activity, fact, date);
            }
        }
    }

    pub fn finish(self) -> UsageSnapshot {
        UsageSnapshot {
            overview: self.overview.finish(),
            models: self
                .models
                .into_iter()
                .map(|((provider, model), periods)| ModelUsage {
                    provider,
                    model,
                    periods: periods.finish(),
                })
                .collect(),
            activity: activity_series(
                self.activity,
                self.activity_start,
                UsageService::MAX_DAILY_BUCKETS,
            ),
            session_activity: activity_series(
                self.session_activity,
                self.activity_start,
                UsageService::MAX_DAILY_BUCKETS,
            ),
        }
    }
}

pub(super) struct QueryAccumulator {
    query: UsageQuery,
    timezone: FixedOffset,
    daily_len: usize,
    totals: TotalsAccumulator,
    models: BTreeMap<(String, String), TotalsAccumulator>,
    daily: BTreeMap<NaiveDate, DailyUsage>,
}

impl QueryAccumulator {
    pub fn new(query: UsageQuery) -> Result<Self> {
        let timezone = FixedOffset::east_opt(i32::from(query.timezone_offset_minutes) * 60)
            .ok_or_else(|| MimirError::Config("Usage timezone offset is invalid".to_string()))?;
        if query.scope == UsageQueryScope::CurrentRoot && query.root_session_id.trim().is_empty() {
            return Err(MimirError::Config(
                "Current-root usage requires an invoking root session".to_string(),
            ));
        }
        if query.end_date > query.as_of.with_timezone(&timezone).date_naive() {
            return Err(MimirError::Config(
                "Usage query cannot include dates after as-of".to_string(),
            ));
        }
        let daily_len = if let Some(start) = query.start_date {
            usize::try_from(query.end_date.signed_duration_since(start).num_days() + 1)
                .ok()
                .filter(|days| (1..=UsageService::MAX_DAILY_BUCKETS).contains(days))
                .ok_or_else(|| {
                    MimirError::Config(format!(
                        "Usage date range must contain 1 to {} days",
                        UsageService::MAX_DAILY_BUCKETS
                    ))
                })?
        } else {
            0
        };
        Ok(Self {
            query,
            timezone,
            daily_len,
            totals: TotalsAccumulator::default(),
            models: BTreeMap::new(),
            daily: BTreeMap::new(),
        })
    }

    pub fn record(&mut self, fact: &Fact<'_>) {
        if fact.completed_at > self.query.as_of
            || self.query.scope == UsageQueryScope::CurrentRoot
                && fact.root != self.query.root_session_id
        {
            return;
        }
        let date = fact.completed_at.with_timezone(&self.timezone).date_naive();
        if date > self.query.end_date || self.query.start_date.is_some_and(|start| date < start) {
            return;
        }
        self.totals.record(fact, date);
        self.models
            .entry((fact.provider.to_owned(), fact.model.to_owned()))
            .or_default()
            .record(fact, date);
        if self.query.start_date.is_some() {
            record_activity(&mut self.daily, fact, date);
        }
    }

    pub fn finish(self) -> UsageQueryResult {
        UsageQueryResult {
            totals: self.totals.finish(),
            models: self
                .models
                .into_iter()
                .map(|((provider, model), totals)| UsageQueryModel {
                    provider,
                    model,
                    totals: totals.finish(),
                })
                .collect(),
            daily: self.query.start_date.map_or_else(Vec::new, |start| {
                activity_series(self.daily, start, self.daily_len)
            }),
        }
    }
}

fn record_activity(
    activity: &mut BTreeMap<NaiveDate, DailyUsage>,
    fact: &Fact<'_>,
    date: NaiveDate,
) {
    let day = activity.entry(date).or_insert(DailyUsage {
        date,
        ..DailyUsage::default()
    });
    day.tokens = day
        .tokens
        .saturating_add(fact.tokens.input_tokens)
        .saturating_add(fact.tokens.output_tokens)
        .saturating_add(fact.tokens.reasoning_tokens);
    day.requests = day.requests.saturating_add(1);
}

fn activity_series(
    mut activity: BTreeMap<NaiveDate, DailyUsage>,
    start: NaiveDate,
    count: usize,
) -> Vec<DailyUsage> {
    start
        .iter_days()
        .take(count)
        .map(|date| {
            activity.remove(&date).unwrap_or(DailyUsage {
                date,
                ..DailyUsage::default()
            })
        })
        .collect()
}

#[derive(Clone, Copy)]
struct PeriodMembership {
    session: bool,
    week: bool,
    month: bool,
}

#[derive(Default)]
struct PeriodAccumulator {
    overall: TotalsAccumulator,
    session: TotalsAccumulator,
    week: TotalsAccumulator,
    month: TotalsAccumulator,
}

impl PeriodAccumulator {
    fn record(&mut self, fact: &Fact<'_>, periods: PeriodMembership, date: NaiveDate) {
        self.overall.record(fact, date);
        if periods.session {
            self.session.record(fact, date);
        }
        if periods.week {
            self.week.record(fact, date);
        }
        if periods.month {
            self.month.record(fact, date);
        }
    }

    fn finish(self) -> UsagePeriods {
        UsagePeriods {
            overall: self.overall.finish(),
            session: self.session.finish(),
            week: self.week.finish(),
            month: self.month.finish(),
        }
    }
}

#[derive(Default)]
struct TotalsAccumulator {
    totals: UsageTotals,
    roots: HashSet<Box<str>>,
    dates: HashSet<NaiveDate>,
}

impl TotalsAccumulator {
    fn record(&mut self, fact: &Fact<'_>, date: NaiveDate) {
        let usage = &fact.tokens;
        self.totals.input_tokens = self.totals.input_tokens.saturating_add(usage.input_tokens);
        self.totals.output_tokens = self
            .totals
            .output_tokens
            .saturating_add(usage.output_tokens);
        self.totals.reasoning_tokens = self
            .totals
            .reasoning_tokens
            .saturating_add(usage.reasoning_tokens);
        self.totals.cache_read_tokens = self
            .totals
            .cache_read_tokens
            .saturating_add(usage.cache_read_tokens);
        self.totals.cache_write_tokens = self
            .totals
            .cache_write_tokens
            .saturating_add(usage.cache_write_tokens);
        self.totals.cache_read_reported_requests = self
            .totals
            .cache_read_reported_requests
            .saturating_add(usage.cache_read_reported_requests);
        self.totals.cache_reported_input_tokens = self
            .totals
            .cache_reported_input_tokens
            .saturating_add(usage.cache_reported_input_tokens);
        self.totals.requests = self.totals.requests.saturating_add(usage.requests);
        self.totals.conversation.add(usage.conversation);
        if !self.roots.contains(fact.root) {
            self.roots.insert(fact.root.into());
        }
        self.dates.insert(date);
    }

    fn finish(mut self) -> UsageTotals {
        self.totals.sessions = self.roots.len() as u64;
        self.totals.active_days = self.dates.len() as u64;
        self.totals
    }
}
