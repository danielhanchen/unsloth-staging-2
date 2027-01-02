// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{super::SessionController, SessionError, api};

pub(super) async fn snapshot(
    controller: &SessionController,
    selection: api::ContextSelection,
) -> Result<api::ContextSnapshot, SessionError> {
    if selection.max_messages > 4096 || selection.max_bytes > 4 * 1024 * 1024 {
        return Err(SessionError::Invalid(
            "context selection exceeds 4096 messages or 4 MiB".into(),
        ));
    }
    controller
        .lifecycle
        .lock()
        .expect("session lifecycle mutex poisoned")
        .ensure_active()
        .map_err(|_| SessionError::Closed)?;
    // Unlike controller.projection(), this never flushes pending cancellations.
    let projection = controller
        .memory
        .resume_session(&controller.session_id)
        .await
        .map_err(|error| {
            SessionError::Failed(format!("failed to read inference context: {error}"))
        })?;
    let revision = projection.revision();
    let selected = mimir_agent::select_context_messages(
        &projection.model_messages,
        mimir_agent::ContextSelection {
            max_messages: selection.max_messages,
            max_bytes: selection.max_bytes,
        },
    )
    .map_err(SessionError::Invalid)?;
    let messages = selected
        .messages
        .iter()
        .map(crate::agent::guest_interception_codec::message_to_wit)
        .collect::<Result<Vec<_>, _>>()
        .map_err(SessionError::Failed)?;
    controller
        .lifecycle
        .lock()
        .expect("session lifecycle mutex poisoned")
        .ensure_active()
        .map_err(|_| SessionError::Closed)?;
    Ok(api::ContextSnapshot {
        session_id: controller.session_id.clone(),
        revision: api::ContextRevision {
            generation: revision.generation,
            leaf: revision.active_leaf.entry_id().map(str::to_string),
        },
        messages,
        omitted_messages: selected.omitted_messages,
        incomplete_messages: selected.incomplete_messages,
        bytes: selected.bytes,
    })
}
