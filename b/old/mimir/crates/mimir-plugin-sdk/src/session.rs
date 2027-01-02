// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::{
    CallContext,
    raw::session_control::{self, Notice, SessionError},
};

impl SessionError {
    #[must_use]
    pub fn message(&self) -> String {
        match self {
            Self::Closed => "session has closed".into(),
            Self::NotReady => "session is not ready yet".into(),
            Self::Cancelled => "session operation cancelled".into(),
            Self::NotFound(message)
            | Self::Busy(message)
            | Self::Invalid(message)
            | Self::Failed(message) => message.clone(),
        }
    }
}

impl From<SessionError> for String {
    fn from(error: SessionError) -> Self {
        error.message()
    }
}

/// `Ok(false)` means no live session to notify; a session still starting is an error.
pub fn notify_current(context: &CallContext, notice: &Notice) -> Result<bool, SessionError> {
    let session = match session_control::current(context) {
        Ok(Some(session)) => session,
        Ok(None) | Err(SessionError::Closed) => return Ok(false),
        Err(error) => return Err(error),
    };
    match session.notify(notice) {
        Ok(()) => Ok(true),
        Err(SessionError::Closed) => Ok(false),
        Err(error) => Err(error),
    }
}
