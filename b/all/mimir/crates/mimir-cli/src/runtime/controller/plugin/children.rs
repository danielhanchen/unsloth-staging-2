// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::subagents::runs::{AttemptDelivery, AttemptRefusal, ControlSource};

use super::{super::SessionController, SessionError, api};

/// Never claims the completion its parent is still owed.
pub(super) fn outcome(
    controller: &SessionController,
    handle: &str,
    attempt: u32,
) -> Result<Option<api::ChildOutcome>, SessionError> {
    let record = known(controller, handle, attempt)?
        .attempt_outcome(handle, attempt)
        .map_err(SessionError::NotFound)?;
    record
        .map(|record| {
            Ok(api::ChildOutcome {
                handle: record.worker_id,
                attempt: record.attempt,
                status: crate::agent::guest_presentation_codec::status_to_wit(record.status),
                result: record.result,
                error: record.error,
                changed_files: record.changed_files,
                usage: crate::agent::guest_interception_codec::usage_to_wit(&record.usage)
                    .map_err(SessionError::Failed)?,
            })
        })
        .transpose()
}

pub(super) fn steer(
    controller: &SessionController,
    handle: &str,
    attempt: u32,
    text: String,
    source: api::ControlSource,
) -> Result<api::ChildControl, SessionError> {
    if text.trim().is_empty() {
        return Err(SessionError::Invalid("guidance is empty".into()));
    }
    let runs = known(controller, handle, attempt)?;
    runs.steer(handle, attempt, text, control_source(source))
        .map(|delivery| control(&delivery))
        .map_err(SessionError::Failed)
}

pub(super) fn stop(
    controller: &SessionController,
    handle: &str,
    attempt: u32,
    source: api::ControlSource,
) -> Result<api::ChildControl, SessionError> {
    known(controller, handle, attempt)?
        .stop(handle, attempt, control_source(source))
        .map(|delivery| control(&delivery))
        .map_err(SessionError::Failed)
}

fn known(
    controller: &SessionController,
    handle: &str,
    attempt: u32,
) -> Result<crate::subagents::runs::SubagentRuns, SessionError> {
    if attempt == 0 {
        return Err(SessionError::Invalid("attempts start at 1".into()));
    }
    let runs = controller.subagents();
    if runs.child(handle).is_none() {
        return Err(SessionError::NotFound(format!(
            "this session has no child '{handle}'"
        )));
    }
    Ok(runs)
}

const fn control_source(source: api::ControlSource) -> ControlSource {
    match source {
        api::ControlSource::Parent => ControlSource::Parent,
        api::ControlSource::User => ControlSource::User,
    }
}

fn control(delivery: &AttemptDelivery) -> api::ChildControl {
    match delivery.refused {
        None => api::ChildControl::Accepted,
        Some(AttemptRefusal::AttemptChanged) => {
            api::ChildControl::AttemptChanged(delivery.snapshot.attempt)
        }
        Some(AttemptRefusal::Terminal) => api::ChildControl::Terminal,
        Some(AttemptRefusal::Finalizing) => api::ChildControl::Finalizing,
    }
}
