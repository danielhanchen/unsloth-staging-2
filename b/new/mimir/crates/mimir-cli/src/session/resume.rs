// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::path::Path;

use mimir_memory::{JsonlSessionStore, SessionDiscovery, SessionListRequest, SessionListing};
use tokio_util::sync::CancellationToken;

use super::SessionListItem;
use crate::headless::ResumeRequest;

const PAGE_SIZE: usize = 500;

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum StartupSession {
    Open(SessionListItem),
    Pick(Option<String>),
}

/// `--resume` matches an ID, its UUID part or a unique title in any folder, else searches.
pub(crate) async fn resolve(
    request: ResumeRequest,
    discovery: &SessionDiscovery,
    cwd: &Path,
) -> Result<StartupSession, String> {
    match request {
        ResumeRequest::Latest => {
            let folder = discovery
                .root()
                .join(mimir_memory::sanitize_session_cwd(cwd));
            let listing = JsonlSessionStore::with_cwd(folder, cwd)
                .sessions(CancellationToken::new())
                .await
                .map_err(|error| format!("Could not read saved sessions: {error}"))?;
            listing
                .sessions
                .into_iter()
                .max_by_key(|session| session.updated_at)
                .map(StartupSession::Open)
                .ok_or_else(|| format!("No saved session to continue in {}", cwd.display()))
        }
        ResumeRequest::Pick(None) => Ok(StartupSession::Pick(None)),
        ResumeRequest::Pick(Some(value)) => {
            let sessions = list_all_sessions(discovery, &CancellationToken::new())
                .await?
                .sessions;
            Ok(match_session(&sessions, &value)
                .cloned()
                .map_or(StartupSession::Pick(Some(value)), StartupSession::Open))
        }
    }
}

pub(crate) async fn list_all_sessions(
    discovery: &SessionDiscovery,
    cancellation: &CancellationToken,
) -> Result<SessionListing, String> {
    let mut listing = SessionListing::default();
    let mut cursor = None;
    loop {
        let first = cursor.is_none();
        let page = discovery
            .list(
                SessionListRequest {
                    cwd: None,
                    cursor,
                    limit: PAGE_SIZE,
                },
                cancellation,
            )
            .await
            .map_err(|error| format!("Could not read saved sessions: {error}"))?;
        if first {
            listing.diagnostics = page.diagnostics;
        }
        listing.sessions.extend(
            page.sessions
                .into_iter()
                .filter(|session| session.message_count > 0),
        );
        match page.next_cursor {
            Some(next) => cursor = Some(next),
            None => return Ok(listing),
        }
    }
}

fn match_session<'a>(sessions: &'a [SessionListItem], value: &str) -> Option<&'a SessionListItem> {
    let value = value.trim();
    let by_id = sessions.iter().find(|session| {
        session.id == value
            || session
                .id
                .rsplit_once('_')
                .is_some_and(|(_, uuid)| uuid.eq_ignore_ascii_case(value))
    });
    by_id.or_else(|| {
        let mut titled = sessions
            .iter()
            .filter(|session| session.title.trim().eq_ignore_ascii_case(value));
        let first = titled.next()?;
        titled.next().is_none().then_some(first)
    })
}
