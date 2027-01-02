// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_memory::{UsagePeriods, UsageSnapshot, UsageTotals};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StatsTab {
    #[default]
    Overview,
    Models,
}

impl StatsTab {
    pub const fn next(self) -> Self {
        match self {
            Self::Overview => Self::Models,
            Self::Models => Self::Overview,
        }
    }

    pub const fn previous(self) -> Self {
        self.next()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StatsPeriod {
    #[default]
    Overall,
    Session,
    Week,
    Month,
}

impl StatsPeriod {
    pub const ALL: [Self; 4] = [Self::Overall, Self::Session, Self::Week, Self::Month];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Overall => "All time",
            Self::Session => "Session",
            Self::Week => "This week",
            Self::Month => "This month",
        }
    }

    pub const fn next(self) -> Self {
        match self {
            Self::Overall => Self::Session,
            Self::Session => Self::Week,
            Self::Week => Self::Month,
            Self::Month => Self::Overall,
        }
    }

    pub const fn totals(self, periods: &UsagePeriods) -> &UsageTotals {
        match self {
            Self::Overall => &periods.overall,
            Self::Session => &periods.session,
            Self::Week => &periods.week,
            Self::Month => &periods.month,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct StatsOverlay {
    pub snapshot: Option<UsageSnapshot>,
    pub error: Option<String>,
    pub tab: StatsTab,
    pub period: StatsPeriod,
    pub model_index: usize,
}

impl StatsOverlay {
    pub fn loading() -> Self {
        Self::default()
    }

    pub fn select_next_tab(&mut self) {
        self.tab = self.tab.next();
        self.model_index = 0;
    }

    pub fn select_previous_tab(&mut self) {
        self.tab = self.tab.previous();
        self.model_index = 0;
    }

    pub fn select_period(&mut self, period: StatsPeriod) {
        self.period = period;
        self.model_index = 0;
    }

    pub fn select_next_period(&mut self) {
        self.select_period(self.period.next());
    }

    pub fn scroll_models(&mut self, rows: isize) {
        let count = self.snapshot.as_ref().map_or(0, |snapshot| {
            snapshot
                .models
                .iter()
                .filter(|model| self.period.totals(&model.periods).requests > 0)
                .count()
        });
        let max_index = count.saturating_sub(1);
        self.model_index = self.model_index.saturating_add_signed(rows).min(max_index);
    }
}
