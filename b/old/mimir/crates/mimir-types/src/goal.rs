// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    num::NonZeroU32,
    sync::{Arc, Mutex},
};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(transparent)]
pub struct GoalId(String);

impl GoalId {
    #[must_use]
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum GoalPhase {
    Active,
    Paused,
    Blocked,
    Complete,
    Cleared,
}

impl GoalPhase {
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Complete | Self::Cleared)
    }
}

/// User goal controls. Admission is owned here, below frontend adapters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GoalControlAction {
    Start,
    Edit,
    Pause,
    Resume,
    Clear,
}

impl GoalControlAction {
    #[must_use]
    pub fn refusal(self, record: Option<&GoalRecord>) -> Option<&'static str> {
        let Some(record) = record else {
            return if self == Self::Start {
                None
            } else {
                Some("No goal exists in this session")
            };
        };
        match self {
            Self::Start if !record.phase.is_terminal() => {
                Some("A nonterminal goal already exists; inspect, resume or clear it")
            }
            Self::Edit if record.phase.is_terminal() => Some("A terminal goal cannot be edited"),
            Self::Pause if record.phase != GoalPhase::Active => {
                Some("Only an active goal can be paused")
            }
            Self::Resume if !matches!(record.phase, GoalPhase::Paused | GoalPhase::Blocked) => {
                Some("Only a paused or blocked goal can be resumed")
            }
            Self::Resume if record.cause == GoalCause::RoundLimit && record.rounds_exhausted() => {
                Some("The goal used all its rounds; raise its round limit before resuming")
            }
            Self::Clear if record.phase == GoalPhase::Cleared => Some("Goal is already cleared"),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum GoalCause {
    Started,
    Edited,
    Resumed,
    NaturalContinuation,
    ReviewGap,
    ReviewAccepted,
    UserPaused,
    UserInput,
    Manual,
    TimeLimit,
    RoundLimit,
    NoProgress,
    RuntimeFailure,
    Restart,
    Blocked,
    ReviewUnavailable,
    Cleared,
    AlternativeAccepted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GoalStop {
    Pause,
    Block,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct GoalRequirement {
    pub requirement: String,
    pub evidence: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct GoalCompletion {
    pub checklist: Vec<GoalRequirement>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limitations: Option<String>,
    /// RFC 3339.
    pub completed_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct GoalCriterion {
    pub text: String,
    /// Absent while the criterion is unmet or not yet reviewed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
}

impl GoalCriterion {
    #[must_use]
    pub fn unmet(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            evidence: None,
        }
    }

    #[must_use]
    pub const fn is_met(&self) -> bool {
        self.evidence.is_some()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoalTerms {
    objective: String,
    done_when: Vec<String>,
    max_rounds: Option<NonZeroU32>,
}

impl GoalTerms {
    pub fn new(
        objective: impl Into<String>,
        done_when: impl IntoIterator<Item = String>,
        max_rounds: Option<NonZeroU32>,
    ) -> Result<Self, &'static str> {
        let objective = objective.into().trim().to_string();
        if objective.is_empty() {
            return Err("Goal objective must not be empty");
        }
        let done_when = done_when
            .into_iter()
            .map(|criterion| criterion.trim().to_string())
            .collect::<Vec<_>>();
        if done_when.iter().any(String::is_empty) {
            return Err("Done-when criteria must not be empty");
        }
        Ok(Self {
            objective,
            done_when,
            max_rounds,
        })
    }

    #[must_use]
    pub fn objective(&self) -> &str {
        &self.objective
    }

    #[must_use]
    pub fn done_when(&self) -> &[String] {
        &self.done_when
    }

    #[must_use]
    pub const fn max_rounds(&self) -> Option<NonZeroU32> {
        self.max_rounds
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoalVerdict {
    done_when: Vec<GoalCriterion>,
    gap: Option<String>,
}

impl GoalVerdict {
    /// An unmet criterion always leaves a gap, so acceptance implies every criterion is met.
    #[must_use]
    pub fn new(done_when: Vec<GoalCriterion>, gap: Option<String>) -> Self {
        let gap = gap.or_else(|| {
            done_when
                .iter()
                .find(|criterion| !criterion.is_met())
                .map(|criterion| format!("Not yet met: {}", criterion.text))
        });
        Self { done_when, gap }
    }

    #[must_use]
    pub fn done_when(&self) -> &[GoalCriterion] {
        &self.done_when
    }

    /// The most important open gap; `None` accepts the goal.
    #[must_use]
    pub fn gap(&self) -> Option<&str> {
        self.gap.as_deref()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct GoalRecord {
    pub id: GoalId,
    pub revision: u64,
    pub objective: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub done_when: Vec<GoalCriterion>,
    pub phase: GoalPhase,
    pub cause: GoalCause,
    pub reason: Option<String>,
    /// The latest review's open gap, kept until it is resolved or the objective changes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review_gap: Option<String>,
    pub work_rounds_started: u32,
    /// Absent for no limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_rounds: Option<NonZeroU32>,
    pub completion: Option<GoalCompletion>,
    /// RFC 3339.
    pub started_at: String,
    /// A path the model can take itself if the user agrees.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alternative: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub accepted_alternatives: Vec<String>,
}

impl GoalRecord {
    /// Whether the round in progress is the last one the limit allows.
    #[must_use]
    pub fn rounds_exhausted(&self) -> bool {
        self.max_rounds
            .is_some_and(|max| self.work_rounds_started >= max.get())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct GoalChange {
    pub goal: GoalRecord,
    /// Indexes into `goal.done_when` of criteria this change's review newly found met.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub newly_met: Vec<usize>,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum GoalEvent {
    Started,
    Edited,
    Paused,
    Resumed,
    Cleared,
    Blocked,
    CriteriaMet,
    RoundLimit,
    Verified,
    AlternativeAccepted,
}

impl GoalChange {
    /// `None` for bookkeeping: round starts and reviews that meet no new criterion.
    #[must_use]
    pub fn event(&self) -> Option<GoalEvent> {
        let goal = &self.goal;
        Some(match (goal.phase, goal.cause) {
            (_, GoalCause::Started) => GoalEvent::Started,
            (_, GoalCause::Edited) => GoalEvent::Edited,
            (_, GoalCause::Cleared) => GoalEvent::Cleared,
            (GoalPhase::Complete, _) => GoalEvent::Verified,
            (GoalPhase::Blocked, _) => GoalEvent::Blocked,
            (GoalPhase::Paused, GoalCause::RoundLimit) => GoalEvent::RoundLimit,
            (GoalPhase::Paused, _) => GoalEvent::Paused,
            (GoalPhase::Active, GoalCause::Resumed) => GoalEvent::Resumed,
            (GoalPhase::Active, GoalCause::AlternativeAccepted) => GoalEvent::AlternativeAccepted,
            (GoalPhase::Active, GoalCause::ReviewGap) if !self.newly_met.is_empty() => {
                GoalEvent::CriteriaMet
            }
            _ => return None,
        })
    }
}

#[derive(Debug, Default)]
struct GoalControllerState {
    record: Option<GoalRecord>,
    pending: Vec<GoalChange>,
}

#[derive(Debug, Clone, Default)]
pub struct GoalController(Arc<Mutex<GoalControllerState>>);

impl GoalController {
    #[must_use]
    pub fn new(record: GoalRecord) -> Self {
        let change = GoalChange {
            goal: record.clone(),
            newly_met: Vec::new(),
        };
        Self(Arc::new(Mutex::new(GoalControllerState {
            record: Some(record),
            pending: vec![change],
        })))
    }

    #[must_use]
    pub fn restored(record: GoalRecord) -> Self {
        Self(Arc::new(Mutex::new(GoalControllerState {
            record: Some(record),
            pending: Vec::new(),
        })))
    }

    #[must_use]
    pub fn snapshot(&self) -> Option<GoalRecord> {
        self.0
            .lock()
            .expect("goal controller mutex poisoned")
            .record
            .clone()
    }

    /// Every transition goes through here so stale revisions are rejected in one place.
    fn change(
        &self,
        expected_revision: u64,
        mutate: impl FnOnce(&mut GoalRecord) -> Result<(), String>,
    ) -> Result<GoalRecord, String> {
        let mut state = self.0.lock().expect("goal controller mutex poisoned");
        let current = state
            .record
            .as_ref()
            .ok_or_else(|| "goal state is unavailable".to_string())?;
        if current.revision != expected_revision {
            return Err(format!(
                "stale goal revision {expected_revision}; current revision is {}",
                current.revision
            ));
        }
        let mut snapshot = current.clone();
        mutate(&mut snapshot)?;
        snapshot.revision = snapshot.revision.saturating_add(1);
        let newly_met = snapshot
            .done_when
            .iter()
            .enumerate()
            .filter(|(_, criterion)| {
                criterion.is_met()
                    && !current
                        .done_when
                        .iter()
                        .any(|before| before.is_met() && before.text == criterion.text)
            })
            .map(|(index, _)| index)
            .collect();
        state.pending.push(GoalChange {
            goal: snapshot.clone(),
            newly_met,
        });
        state.record = Some(snapshot.clone());
        Ok(snapshot)
    }

    pub fn start_round(&self, expected_revision: u64) -> Result<GoalRecord, String> {
        self.change(expected_revision, |record| {
            if record.phase != GoalPhase::Active {
                return Err("Only an active goal can start another work round".to_string());
            }
            record.work_rounds_started = record.work_rounds_started.saturating_add(1);
            record.cause = GoalCause::NaturalContinuation;
            record.reason = None;
            Ok(())
        })
    }

    pub fn edit(&self, expected_revision: u64, terms: GoalTerms) -> Result<GoalRecord, String> {
        self.change(expected_revision, move |record| {
            if let Some(reason) = GoalControlAction::Edit.refusal(Some(record)) {
                return Err(reason.to_string());
            }
            let remains_stopped = matches!(record.phase, GoalPhase::Paused | GoalPhase::Blocked);
            // A criterion kept word for word keeps its last verdict; the open gap belonged to the old terms.
            let done_when = terms
                .done_when
                .into_iter()
                .map(|text| {
                    record
                        .done_when
                        .iter()
                        .find(|criterion| criterion.text == text)
                        .cloned()
                        .unwrap_or_else(|| GoalCriterion::unmet(text))
                })
                .collect::<Vec<_>>();
            if record.objective != terms.objective
                || record
                    .done_when
                    .iter()
                    .map(|c| &c.text)
                    .ne(done_when.iter().map(|c| &c.text))
            {
                record.review_gap = None;
            }
            record.objective = terms.objective;
            record.done_when = done_when;
            record.max_rounds = terms.max_rounds;
            if !remains_stopped {
                record.phase = GoalPhase::Active;
                record.reason = None;
            }
            record.cause = GoalCause::Edited;
            record.completion = None;
            Ok(())
        })
    }

    pub fn pause(
        &self,
        expected_revision: u64,
        cause: GoalCause,
        reason: Option<String>,
    ) -> Result<GoalRecord, String> {
        self.change(expected_revision, move |record| {
            if let Some(reason) = GoalControlAction::Pause.refusal(Some(record)) {
                return Err(reason.to_string());
            }
            record.phase = GoalPhase::Paused;
            record.cause = cause;
            record.reason = reason;
            Ok(())
        })
    }

    pub fn ask_user(
        &self,
        expected_revision: u64,
        stop: GoalStop,
        need: String,
        alternative: Option<String>,
    ) -> Result<GoalRecord, String> {
        self.change(expected_revision, move |record| {
            if record.phase != GoalPhase::Active {
                return Err("Only an active goal can wait for the user".to_string());
            }
            (record.phase, record.cause) = match stop {
                GoalStop::Pause => (GoalPhase::Paused, GoalCause::UserInput),
                GoalStop::Block => (GoalPhase::Blocked, GoalCause::Blocked),
            };
            record.reason = Some(need);
            record.alternative = alternative;
            Ok(())
        })
    }

    pub fn resume(&self, expected_revision: u64) -> Result<GoalRecord, String> {
        self.change(expected_revision, |record| {
            resume(record)?;
            record.cause = GoalCause::Resumed;
            Ok(())
        })
    }

    pub fn accept_alternative(&self, expected_revision: u64) -> Result<GoalRecord, String> {
        self.change(expected_revision, |record| {
            let alternative = record
                .alternative
                .clone()
                .ok_or_else(|| "The goal has no proposed alternative".to_string())?;
            resume(record)?;
            record.accepted_alternatives.push(alternative);
            record.cause = GoalCause::AlternativeAccepted;
            Ok(())
        })
    }

    /// Fails on unavailable state, a stale revision, an inactive goal, or a verdict on different criteria.
    pub fn review(
        &self,
        expected_revision: u64,
        verdict: GoalVerdict,
        completion: GoalCompletion,
    ) -> Result<GoalRecord, String> {
        self.change(expected_revision, move |record| {
            if record.phase != GoalPhase::Active {
                return Err("Only an active goal can be reviewed".to_string());
            }
            if record
                .done_when
                .iter()
                .map(|criterion| &criterion.text)
                .ne(verdict.done_when.iter().map(|criterion| &criterion.text))
            {
                return Err("The review judged different criteria".to_string());
            }
            record.done_when = verdict.done_when;
            if let Some(gap) = verdict.gap {
                record.cause = GoalCause::ReviewGap;
                record.review_gap = Some(gap);
            } else {
                record.phase = GoalPhase::Complete;
                record.cause = GoalCause::ReviewAccepted;
                record.reason = None;
                record.review_gap = None;
                record.completion = Some(completion);
            }
            Ok(())
        })
    }

    pub fn clear(&self, expected_revision: u64) -> Result<GoalRecord, String> {
        self.change(expected_revision, |record| {
            if let Some(reason) = GoalControlAction::Clear.refusal(Some(record)) {
                return Err(reason.to_string());
            }
            record.phase = GoalPhase::Cleared;
            record.cause = GoalCause::Cleared;
            record.review_gap = None;
            record.reason = None;
            record.alternative = None;
            record.completion = None;
            Ok(())
        })
    }

    #[must_use]
    pub fn pending_changes(&self) -> Vec<GoalChange> {
        self.0
            .lock()
            .expect("goal controller mutex poisoned")
            .pending
            .clone()
    }

    pub fn acknowledge_through(&self, revision: u64) {
        self.0
            .lock()
            .expect("goal controller mutex poisoned")
            .pending
            .retain(|change| change.goal.revision > revision);
    }
}

fn resume(record: &mut GoalRecord) -> Result<(), String> {
    if let Some(reason) = GoalControlAction::Resume.refusal(Some(record)) {
        return Err(reason.to_string());
    }
    record.phase = GoalPhase::Active;
    record.reason = None;
    record.alternative = None;
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct GoalContext {
    pub id: GoalId,
    #[serde(skip)]
    pub controller: GoalController,
}

impl GoalContext {
    #[must_use]
    pub fn new(id: GoalId) -> Self {
        Self::with_controller(id, GoalController::default())
    }

    #[must_use]
    pub const fn with_controller(id: GoalId, controller: GoalController) -> Self {
        Self { id, controller }
    }
}

impl PartialEq for GoalContext {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for GoalContext {}

#[cfg(test)]
mod tests {
    use super::*;

    fn record() -> GoalRecord {
        GoalRecord {
            id: GoalId::new("goal-test"),
            revision: 1,
            objective: "deliver".to_string(),
            done_when: Vec::new(),
            phase: GoalPhase::Active,
            cause: GoalCause::Started,
            reason: None,
            review_gap: None,
            work_rounds_started: 1,
            completion: None,
            max_rounds: None,
            started_at: "2026-09-28T10:00:00Z".to_string(),
            alternative: None,
            accepted_alternatives: Vec::new(),
        }
    }

    fn completion() -> GoalCompletion {
        GoalCompletion {
            checklist: vec![GoalRequirement {
                requirement: "deliver".into(),
                evidence: "cargo test passed".into(),
            }],
            limitations: None,
            completed_at: "2026-09-28T10:30:00Z".into(),
        }
    }

    #[test]
    fn user_control_admission_matches_native_phase_guards() {
        use GoalControlAction as Action;
        for (phase, expected) in [
            (GoalPhase::Active, [false, true, true, false, true]),
            (GoalPhase::Paused, [false, true, false, true, true]),
            (GoalPhase::Blocked, [false, true, false, true, true]),
            (GoalPhase::Complete, [true, false, false, false, true]),
            (GoalPhase::Cleared, [true, false, false, false, false]),
        ] {
            let mut source = record();
            source.phase = phase;
            for (index, action) in [
                Action::Start,
                Action::Edit,
                Action::Pause,
                Action::Resume,
                Action::Clear,
            ]
            .into_iter()
            .enumerate()
            {
                assert_eq!(
                    action.refusal(Some(&source)).is_none(),
                    expected[index],
                    "{phase:?} {action:?}"
                );
                let owner = GoalController::new(source.clone());
                let outcome = match action {
                    Action::Start => continue, // GoalRuntime owns start preparation.
                    Action::Edit => owner.edit(1, terms("edited")),
                    Action::Pause => owner.pause(1, GoalCause::UserPaused, None),
                    Action::Resume => owner.resume(1),
                    Action::Clear => owner.clear(1),
                };
                assert_eq!(
                    outcome.is_ok(),
                    expected[index],
                    "mutation disagrees: {phase:?} {action:?}"
                );
                if outcome.is_err() {
                    assert_eq!(owner.snapshot(), Some(source.clone()));
                }
            }
        }
        for action in [
            Action::Start,
            Action::Edit,
            Action::Pause,
            Action::Resume,
            Action::Clear,
        ] {
            assert_eq!(action.refusal(None).is_none(), action == Action::Start);
        }
    }

    fn terms(objective: &str) -> GoalTerms {
        GoalTerms::new(objective, Vec::new(), None).unwrap()
    }

    fn gap(text: &str) -> GoalVerdict {
        GoalVerdict::new(Vec::new(), Some(text.into()))
    }

    fn accept() -> GoalVerdict {
        GoalVerdict::new(Vec::new(), None)
    }

    #[test]
    fn review_gaps_keep_working_until_a_reviewed_completion() {
        let controller = GoalController::new(record());
        let gap = controller
            .review(1, gap("Verify the real entry point"), completion())
            .unwrap();
        assert_eq!(gap.phase, GoalPhase::Active);
        assert_eq!(gap.cause, GoalCause::ReviewGap);
        let round = controller.start_round(gap.revision).unwrap();
        assert_eq!(
            round.review_gap.as_deref(),
            Some("Verify the real entry point")
        );
        let encoded = serde_json::to_value(&round).unwrap();
        assert_eq!(encoded["reviewGap"], "Verify the real entry point");
        let restored = GoalController::restored(serde_json::from_value(encoded).unwrap());
        let complete = restored
            .review(round.revision, accept(), completion())
            .unwrap();
        assert_eq!(complete.phase, GoalPhase::Complete);
        assert!(complete.review_gap.is_none());
        assert_eq!(complete.completion, Some(completion()));
    }

    #[test]
    fn stale_verdicts_cannot_override_an_edit_or_a_stopped_goal() {
        let controller = GoalController::new(record());
        let edited = controller.edit(1, terms("deliver safely")).unwrap();
        assert!(controller.review(1, accept(), completion()).is_err());
        let paused = controller
            .pause(edited.revision, GoalCause::UserPaused, None)
            .unwrap();
        assert!(
            controller
                .review(paused.revision, accept(), completion())
                .is_err()
        );
        assert!(
            controller
                .review(paused.revision, gap("gap"), completion())
                .is_err()
        );
    }

    #[test]
    fn editing_stopped_goals_requires_an_explicit_resume() {
        for phase in [GoalPhase::Paused, GoalPhase::Blocked] {
            let mut stopped = record();
            stopped.phase = phase;
            stopped.reason = Some("waiting for user".to_string());
            let controller = GoalController::new(stopped);

            let edited = controller.edit(1, terms("deliver safely")).unwrap();

            assert_eq!(edited.phase, phase);
            assert_eq!(edited.reason.as_deref(), Some("waiting for user"));
            assert!(controller.resume(edited.revision).is_ok());
        }
    }

    #[test]
    fn a_goal_out_of_rounds_resumes_only_after_its_limit_is_raised() {
        let mut stopped = record();
        stopped.work_rounds_started = 2;
        stopped.max_rounds = NonZeroU32::new(2);
        stopped.phase = GoalPhase::Paused;
        stopped.cause = GoalCause::RoundLimit;
        assert!(GoalControlAction::Resume.refusal(Some(&stopped)).is_some());
        let controller = GoalController::new(stopped);
        assert!(controller.resume(1).is_err());
        let raised = controller
            .edit(
                1,
                GoalTerms::new("deliver", Vec::new(), NonZeroU32::new(3)).unwrap(),
            )
            .unwrap();
        assert!(GoalControlAction::Resume.refusal(Some(&raised)).is_none());
        assert!(controller.resume(raised.revision).is_ok());
    }

    #[test]
    fn a_goal_stopped_for_another_reason_in_its_last_round_resumes() {
        let mut last_round = record();
        last_round.work_rounds_started = 2;
        last_round.max_rounds = NonZeroU32::new(2);
        let controller = GoalController::new(last_round.clone());
        let blocked = controller
            .ask_user(
                1,
                GoalStop::Block,
                "The gated model needs a token".into(),
                Some("Test against the public mirror".into()),
            )
            .unwrap();
        let resumed = controller.accept_alternative(blocked.revision).unwrap();
        assert_eq!(resumed.phase, GoalPhase::Active);
        assert_eq!(resumed.work_rounds_started, 2);

        for cause in [GoalCause::UserPaused, GoalCause::Manual, GoalCause::Restart] {
            let mut paused = last_round.clone();
            paused.phase = GoalPhase::Paused;
            paused.cause = cause;
            assert_eq!(
                GoalControlAction::Resume.refusal(Some(&paused)),
                None,
                "{cause:?}"
            );
            assert!(GoalController::new(paused).resume(1).is_ok(), "{cause:?}");
        }
    }

    #[test]
    fn accepting_the_proposed_alternative_resumes_on_changed_terms() {
        let controller = GoalController::new(record());
        assert!(controller.accept_alternative(1).is_err());
        let blocked = controller
            .ask_user(
                1,
                GoalStop::Block,
                "The gated model needs a token".into(),
                Some("Test against the public mirror".into()),
            )
            .unwrap();
        assert_eq!(blocked.phase, GoalPhase::Blocked);
        assert_eq!(
            blocked.alternative.as_deref(),
            Some("Test against the public mirror")
        );
        let resumed = controller.accept_alternative(blocked.revision).unwrap();
        assert_eq!(resumed.phase, GoalPhase::Active);
        assert_eq!(resumed.cause, GoalCause::AlternativeAccepted);
        assert_eq!(
            resumed.accepted_alternatives,
            ["Test against the public mirror"]
        );
        assert!(resumed.alternative.is_none() && resumed.reason.is_none());

        let paused = controller
            .ask_user(
                resumed.revision,
                GoalStop::Pause,
                "Pick a format".into(),
                None,
            )
            .unwrap();
        assert_eq!(paused.cause, GoalCause::UserInput);
        assert!(controller.accept_alternative(paused.revision).is_err());
        let plain = controller.resume(paused.revision).unwrap();
        assert_eq!(plain.cause, GoalCause::Resumed);
        assert_eq!(
            plain.accepted_alternatives,
            ["Test against the public mirror"]
        );
    }
}
