// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_agent::{HistoryCheckpointEvent, HistoryCheckpointPhase};
use mimir_memory::{SessionCompactionDisplay, SessionCompactionTrigger, SessionProjectionSnapshot};

#[derive(Debug, Clone, PartialEq)]
pub struct HistoryCheckpointNotice {
    pub checkpoint_id: Option<String>,
    pub trigger: SessionCompactionTrigger,
    pub phase: HistoryCheckpointPhase,
    pub reason: Option<String>,
    pub messages: Vec<mimir_types::Message>,
    pub before_request_tokens: Option<u64>,
    pub after_request_tokens: Option<u64>,

    pub measurement_basis: Option<mimir_memory::SessionCompactionMeasurementBasis>,
}

impl HistoryCheckpointNotice {
    #[must_use]
    pub fn from_event(event: &HistoryCheckpointEvent) -> Self {
        Self {
            checkpoint_id: event.checkpoint_id.clone(),
            trigger: event.trigger,
            phase: event.phase,
            reason: event.reason.clone(),
            messages: Vec::new(),
            before_request_tokens: None,
            after_request_tokens: None,

            measurement_basis: None,
        }
    }

    #[must_use]
    pub fn from_compaction(compaction: &SessionCompactionDisplay) -> Self {
        Self {
            checkpoint_id: Some(compaction.checkpoint_id.clone()),
            trigger: compaction.trigger,
            phase: HistoryCheckpointPhase::Applied,
            reason: None,
            messages: compaction.messages.clone(),
            before_request_tokens: compaction
                .measurement
                .as_ref()
                .map(|value| value.before_tokens),
            after_request_tokens: compaction
                .measurement
                .as_ref()
                .map(|value| value.after_tokens),
            measurement_basis: compaction.measurement.as_ref().map(|value| value.basis),
        }
    }

    #[must_use]
    pub const fn is_active(&self) -> bool {
        matches!(self.phase, HistoryCheckpointPhase::Running)
    }

    #[must_use]
    pub fn same_checkpoint(&self, other: &Self) -> bool {
        match (&self.checkpoint_id, &other.checkpoint_id) {
            (Some(left), Some(right)) => left == right,
            (None, Some(_)) => self.trigger == other.trigger && self.is_active(),
            // A new uncommitted operation must not overwrite a completed checkpoint.
            (Some(_), None) => false,
            (None, None) => {
                self.trigger == other.trigger && (self.is_active() || other.is_active())
            }
        }
    }

    pub fn merge_from(&mut self, mut newer: Self) {
        if newer.checkpoint_id.is_none() {
            newer.checkpoint_id.clone_from(&self.checkpoint_id);
        }
        if newer.messages.is_empty() {
            newer.messages.clone_from(&self.messages);
        }
        if newer.before_request_tokens.is_none() {
            newer.before_request_tokens = self.before_request_tokens;
        }
        if newer.after_request_tokens.is_none() {
            newer.after_request_tokens = self.after_request_tokens;
        }

        if newer.measurement_basis.is_none() {
            newer.measurement_basis = self.measurement_basis;
        }
        *self = newer;
    }

    #[must_use]
    pub const fn trigger_label(&self) -> &'static str {
        match self.trigger {
            SessionCompactionTrigger::Automatic => "Automatic",
            SessionCompactionTrigger::Manual => "Manual",
            SessionCompactionTrigger::PlanHandoff => "Plan handoff",
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct HistoryCheckpointState {
    latest: Option<HistoryCheckpointNotice>,
    projection_identity: Option<(String, u64, mimir_memory::SessionLeafTarget)>,
}

impl HistoryCheckpointState {
    pub fn apply(&mut self, event: &HistoryCheckpointEvent) -> bool {
        let notice = HistoryCheckpointNotice::from_event(event);
        if self.latest.as_ref() == Some(&notice) {
            return false;
        }
        self.latest = Some(notice);
        true
    }

    pub fn apply_measurement(
        &mut self,
        measurement: &mimir_agent::events::HistoryCheckpointMeasurement,
    ) -> bool {
        let Some(notice) = self.latest.as_mut().filter(|notice| {
            notice.checkpoint_id.as_deref() == Some(measurement.checkpoint_id.as_str())
                && notice.phase == HistoryCheckpointPhase::Applied
        }) else {
            return false;
        };
        let changed = notice.before_request_tokens != Some(measurement.before_request_tokens)
            || notice.after_request_tokens != Some(measurement.after_request_tokens);
        notice.before_request_tokens = Some(measurement.before_request_tokens);
        notice.after_request_tokens = Some(measurement.after_request_tokens);

        notice.measurement_basis = Some(measurement.basis);
        changed
    }

    pub fn restore(&mut self, projection: &SessionProjectionSnapshot) {
        let identity = (
            projection.session_id.clone(),
            projection.generation,
            projection.active_leaf.clone(),
        );
        if self.projection_identity.as_ref() == Some(&identity) {
            return;
        }
        self.projection_identity = Some(identity);
        self.latest = projection
            .display_items
            .iter()
            .rev()
            .find_map(|entry| match &entry.item {
                mimir_memory::SessionDisplayItem::Compaction(compaction) => {
                    Some(HistoryCheckpointNotice::from_compaction(compaction))
                }
                _ => None,
            });
    }

    #[must_use]
    pub const fn latest(&self) -> Option<&HistoryCheckpointNotice> {
        self.latest.as_ref()
    }

    #[must_use]
    pub fn active(&self) -> Option<&HistoryCheckpointNotice> {
        self.latest.as_ref().filter(|notice| notice.is_active())
    }
}
