// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::collections::{BTreeSet, HashMap};

use mimir_types::{
    DelegationAttemptRecord, DelegationAttemptRef, DelegationOperationKind, DelegationStep,
    SubagentBrief, SubagentRunStatus, Usage,
};

use serde::Deserialize;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DelegationOperation {
    Launch,
    Continue { worker: String },
    Replace { worker: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub(crate) struct DeliveryStep {
    pub(crate) index: usize,
    pub(crate) title: String,
}

impl DeliveryStep {
    pub(crate) fn new(index: usize, title: String) -> Result<Self, String> {
        if index == 0 {
            return Err("step.index must be 1 or greater".to_string());
        }
        let title = if title.trim().len() == title.len() {
            title
        } else {
            title.trim().to_owned()
        };
        if title.is_empty() {
            return Err("step.title must not be empty".to_string());
        }
        Ok(Self { index, title })
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
pub(crate) struct DelegationRelations {
    #[serde(default)]
    pub(crate) step: Option<DeliveryStep>,
    #[serde(default)]
    pub(crate) reviews: Option<String>,

    #[serde(default)]
    pub(crate) depends_on: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AttemptHandoff {
    pub(crate) assignment_id: String,
    pub(crate) attempt: u32,
    pub(crate) operation: DelegationOperation,
    pub(crate) predecessor: Option<DelegationAttemptRef>,
    pub(crate) step: Option<DeliveryStep>,
    pub(crate) reviews: Option<DelegationAttemptRef>,
    pub(crate) depends_on: Vec<DelegationAttemptRef>,
}

#[derive(Debug, Clone)]
pub(crate) struct DelegationAttemptSnapshot {
    pub(crate) reference: DelegationAttemptRef,
    pub(crate) agent: String,
    pub(crate) description: String,
    pub(crate) brief: SubagentBrief,
    pub(crate) status: SubagentRunStatus,
    pub(crate) result: Option<String>,
    pub(crate) changed_files: Vec<String>,
    pub(crate) error: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct AssignmentRecord {
    pub(crate) id: String,
    pub(crate) attempts: Vec<DelegationAttemptRecord>,
}

pub(super) const MAX_DEPENDENCIES: usize = 32;

#[derive(Debug, Default)]
pub(crate) struct AssignmentLedger {
    assignments: HashMap<String, AssignmentRecord>,
    worker_assignments: HashMap<String, String>,
}

impl AssignmentLedger {
    pub(crate) fn begin(
        &mut self,
        worker: &str,
        agent: &str,
        description: &str,
        brief: &SubagentBrief,
        operation: DelegationOperation,
        relations: DelegationRelations,
    ) -> Result<AttemptHandoff, String> {
        let step = relations
            .step
            .map(|step| DeliveryStep::new(step.index, step.title))
            .transpose()?;
        if relations.depends_on.len() > MAX_DEPENDENCIES {
            return Err(format!(
                "An attempt may depend on at most {MAX_DEPENDENCIES} subagents"
            ));
        }
        let unique_dependencies = relations.depends_on.iter().collect::<BTreeSet<_>>();
        if unique_dependencies.len() != relations.depends_on.len() {
            return Err("depends_on must not contain duplicate handles".to_string());
        }
        if !matches!(operation, DelegationOperation::Launch) && relations.reviews.is_some() {
            return Err("reviews is valid only for a fresh launch assignment".to_string());
        }
        if let Some(reviewed_worker) = relations.reviews.as_deref()
            && relations
                .depends_on
                .iter()
                .any(|dependency| dependency == reviewed_worker)
        {
            return Err("A review target must not also appear in depends_on".to_string());
        }

        let mut dependencies = Vec::with_capacity(relations.depends_on.len());
        for dependency in &relations.depends_on {
            if dependency == worker {
                return Err("An attempt cannot depend on its own worker handle".to_string());
            }
            dependencies.push(self.require_known_dependency(dependency)?);
        }
        let requested_review = relations
            .reviews
            .as_deref()
            .map(|worker| self.require_completed(worker, "review target"))
            .transpose()?;

        let (assignment_id, predecessor, reviews) = match &operation {
            DelegationOperation::Launch => (new_assignment_id(), None, requested_review),
            DelegationOperation::Continue { worker: previous }
            | DelegationOperation::Replace { worker: previous } => {
                let previous_attempt = self.relation_attempt(previous, "predecessor")?;
                (
                    previous_attempt.assignment_id.clone(),
                    Some(attempt_reference(previous_attempt)),
                    previous_attempt.reviews.clone(),
                )
            }
        };
        let assignment = self
            .assignments
            .entry(assignment_id.clone())
            .or_insert_with(|| AssignmentRecord {
                id: assignment_id.clone(),
                attempts: Vec::new(),
            });
        if let Some(active) = assignment.attempts.last()
            && !active.status.is_terminal()
        {
            return Err(format!(
                "Assignment '{}' already has a queued or running attempt on worker '{}'",
                assignment.id, active.worker_id
            ));
        }
        let attempt = u32::try_from(assignment.attempts.len())
            .unwrap_or(u32::MAX)
            .saturating_add(1);
        let handoff = AttemptHandoff {
            assignment_id: assignment_id.clone(),
            attempt,
            operation,
            predecessor,
            step,
            reviews,
            depends_on: dependencies,
        };
        assignment.attempts.push(DelegationAttemptRecord {
            assignment_id: handoff.assignment_id.clone(),
            attempt: handoff.attempt,
            worker_id: worker.to_string(),
            agent: agent.to_string(),
            description: description.to_string(),
            brief: brief.clone(),
            operation: operation_kind(&handoff.operation),
            predecessor: handoff.predecessor.clone(),
            step: handoff.step.as_ref().map(delegation_step),
            reviews: handoff.reviews.clone(),
            depends_on: handoff.depends_on.clone(),
            status: SubagentRunStatus::Queued,
            result: None,
            changed_files: Vec::new(),
            usage: Usage::default(),
            error: None,
            stop_requested_by: None,
        });
        self.worker_assignments
            .insert(worker.to_string(), assignment_id);
        Ok(handoff)
    }

    pub(crate) fn durable(&self, worker: &str) -> Option<DelegationAttemptRecord> {
        self.current_attempt(worker).cloned()
    }

    pub(crate) fn restore(&mut self, records: Vec<DelegationAttemptRecord>) {
        self.clear();
        for record in records {
            self.worker_assignments
                .insert(record.worker_id.clone(), record.assignment_id.clone());
            self.assignments
                .entry(record.assignment_id.clone())
                .or_insert_with(|| AssignmentRecord {
                    id: record.assignment_id.clone(),
                    attempts: Vec::new(),
                })
                .attempts
                .push(record);
        }
    }

    pub(crate) fn dependencies(&self, worker: &str) -> Vec<DelegationAttemptRef> {
        self.current_attempt(worker)
            .map(|attempt| attempt.depends_on.clone())
            .unwrap_or_default()
    }

    pub(crate) fn relation(
        &self,
        reference: &DelegationAttemptRef,
    ) -> Option<DelegationAttemptSnapshot> {
        self.attempt_by_reference(reference).map(attempt_snapshot)
    }

    pub(crate) fn current_snapshot(&self, worker: &str) -> Option<DelegationAttemptSnapshot> {
        self.current_attempt(worker).map(attempt_snapshot)
    }

    pub(crate) fn review_target(&self, worker: &str) -> Option<DelegationAttemptSnapshot> {
        let reference = self.current_attempt(worker)?.reviews.as_ref()?;
        self.relation(reference)
    }

    pub(crate) fn clear(&mut self) {
        self.assignments.clear();
        self.worker_assignments.clear();
    }

    fn require_known_dependency(&self, worker: &str) -> Result<DelegationAttemptRef, String> {
        let attempt = self.relation_attempt(worker, "dependency")?;
        if attempt.status.is_terminal() && attempt.status != SubagentRunStatus::Completed {
            return Err(format!(
                "Dependency subagent '{worker}' already ended {} and cannot gate a new attempt",
                attempt.status.as_str()
            ));
        }
        Ok(attempt_reference(attempt))
    }

    fn require_completed(
        &self,
        worker: &str,
        relation: &str,
    ) -> Result<DelegationAttemptRef, String> {
        let attempt = self.relation_attempt(worker, relation)?;
        if attempt.status != SubagentRunStatus::Completed {
            return Err(format!(
                "The {relation} subagent '{worker}' must complete successfully before this attempt can start"
            ));
        }
        Ok(attempt_reference(attempt))
    }

    fn relation_attempt(
        &self,
        worker: &str,
        relation: &str,
    ) -> Result<&DelegationAttemptRecord, String> {
        let assignment_id = self
            .worker_assignments
            .get(worker)
            .ok_or_else(|| format!("Unknown {relation} subagent '{worker}'"))?;
        self.assignments
            .get(assignment_id)
            .and_then(|assignment| {
                assignment
                    .attempts
                    .iter()
                    .rev()
                    .find(|attempt| attempt.worker_id == worker)
            })
            .ok_or_else(|| format!("Missing attempt state for {relation} subagent '{worker}'"))
    }

    pub(crate) fn attempt_by_reference(
        &self,
        reference: &DelegationAttemptRef,
    ) -> Option<&DelegationAttemptRecord> {
        let assignment = self.worker_assignments.get(&reference.worker_id)?;
        self.assignments
            .get(assignment)?
            .attempts
            .iter()
            .find(|attempt| {
                attempt.worker_id == reference.worker_id && attempt.attempt == reference.attempt
            })
    }

    pub(crate) fn current_attempt(&self, worker: &str) -> Option<&DelegationAttemptRecord> {
        let assignment = self.worker_assignments.get(worker)?;
        self.assignments
            .get(assignment)?
            .attempts
            .iter()
            .rev()
            .find(|attempt| attempt.worker_id == worker)
    }

    pub(crate) fn current_attempt_mut(
        &mut self,
        worker: &str,
    ) -> Option<&mut DelegationAttemptRecord> {
        let assignment = self.worker_assignments.get(worker)?.clone();
        self.assignments
            .get_mut(&assignment)?
            .attempts
            .iter_mut()
            .rev()
            .find(|attempt| attempt.worker_id == worker)
    }

    #[cfg(test)]
    pub(crate) fn insert_test_attempt(&mut self, record: DelegationAttemptRecord) {
        self.worker_assignments
            .insert(record.worker_id.clone(), record.assignment_id.clone());
        self.assignments
            .entry(record.assignment_id.clone())
            .or_insert_with(|| AssignmentRecord {
                id: record.assignment_id.clone(),
                attempts: Vec::new(),
            })
            .attempts
            .push(record);
    }
}

fn attempt_reference(attempt: &DelegationAttemptRecord) -> DelegationAttemptRef {
    DelegationAttemptRef {
        worker_id: attempt.worker_id.clone(),
        attempt: attempt.attempt,
    }
}

fn attempt_snapshot(attempt: &DelegationAttemptRecord) -> DelegationAttemptSnapshot {
    DelegationAttemptSnapshot {
        reference: attempt_reference(attempt),
        agent: attempt.agent.clone(),
        description: attempt.description.clone(),
        brief: attempt.brief.clone(),
        status: attempt.status,
        result: attempt.result.clone(),
        changed_files: attempt.changed_files.clone(),
        error: attempt.error.clone(),
    }
}

const fn operation_kind(operation: &DelegationOperation) -> DelegationOperationKind {
    match operation {
        DelegationOperation::Launch => DelegationOperationKind::Launch,
        DelegationOperation::Continue { .. } => DelegationOperationKind::Continue,
        DelegationOperation::Replace { .. } => DelegationOperationKind::Replace,
    }
}

fn delegation_step(step: &DeliveryStep) -> DelegationStep {
    DelegationStep {
        index: step.index,
        title: step.title.clone(),
    }
}

fn new_assignment_id() -> String {
    format!("assignment-{}", mimir_memory::new_session_id())
}
