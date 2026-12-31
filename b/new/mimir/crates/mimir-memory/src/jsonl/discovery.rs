// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{
    ContainedDir, HashMap, JsonlSessionStore, MimirError, Path, PathBuf, Result,
    SessionFileDiagnostic, SessionInfo, SessionListing, is_valid_session_id,
};
use std::{
    collections::VecDeque,
    ffi::OsString,
    time::{Duration, Instant},
};
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

const DEFAULT_PAGE_SIZE: usize = 50;
const MAX_PAGE_SIZE: usize = 500;
const MAX_INVENTORIES: usize = 8;
const MAX_METADATA_BYTES: usize = 32 * 1024 * 1024;
const INVENTORY_LIFETIME: Duration = Duration::from_secs(300);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionListRequest {
    pub cwd: Option<PathBuf>,
    pub cursor: Option<String>,
    pub limit: usize,
}

impl Default for SessionListRequest {
    fn default() -> Self {
        Self {
            cwd: None,
            cursor: None,
            limit: DEFAULT_PAGE_SIZE,
        }
    }
}

/// First pages read durable metadata; continuations reuse an immutable inventory for at most five minutes.
#[derive(Debug)]
pub struct SessionDiscovery {
    root: PathBuf,
    inventories: Mutex<VecDeque<SessionInventory>>,
    metadata_budget: usize,
}

#[derive(Debug)]
struct SessionInventory {
    id: Uuid,
    cwd: Option<PathBuf>,
    created: Instant,
    bytes: usize,
    listing: SessionListing,
}

impl SessionDiscovery {
    #[must_use]
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            inventories: Mutex::new(VecDeque::new()),
            metadata_budget: MAX_METADATA_BYTES,
        }
    }

    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// New inventories are serialized to bound concurrent scan memory.
    pub async fn list(
        &self,
        request: SessionListRequest,
        cancellation: &CancellationToken,
    ) -> Result<SessionListing> {
        if request.limit == 0 || request.limit > MAX_PAGE_SIZE {
            return Err(MimirError::Config(format!(
                "Session page limit must be between 1 and {MAX_PAGE_SIZE}"
            )));
        }
        let cursor = request.cursor.as_deref().map(decode_cursor).transpose()?;
        let mut inventories = self.inventories.lock().await;
        inventories.retain(|inventory| inventory.created.elapsed() < INVENTORY_LIFETIME);
        if let Some((id, start)) = cursor {
            let inventory = inventories
                .iter()
                .find(|inventory| inventory.id == id)
                .ok_or_else(stale_cursor)?;
            if inventory.cwd != request.cwd {
                return Err(MimirError::Config(
                    "Session cursor does not match the cwd filter".into(),
                ));
            }
            if start == 0 || start >= inventory.listing.sessions.len() {
                return Err(stale_cursor());
            }
            return Ok(inventory.page(start, request.limit));
        }

        let mut listing = scan_sessions_root(
            &self.root,
            request.cwd.as_deref(),
            None,
            self.metadata_budget,
            cancellation,
        )
        .await?;
        isolate_duplicate_ids(&mut listing);
        listing.sessions.sort_by(|left, right| {
            right
                .updated_at
                .cmp(&left.updated_at)
                .then_with(|| left.path.cmp(&right.path))
        });
        listing.diagnostics.sort_by(|left, right| {
            left.path
                .cmp(&right.path)
                .then_with(|| left.message.cmp(&right.message))
        });
        let bytes = listing_bytes(&listing)
            + request.cwd.as_ref().map_or(0, PathBuf::capacity)
            + std::mem::size_of::<SessionInventory>();
        if bytes > self.metadata_budget {
            return Err(metadata_budget_error());
        }
        if listing.sessions.len() <= request.limit {
            return Ok(listing);
        }
        let inventory = SessionInventory {
            id: Uuid::new_v4(),
            cwd: request.cwd,
            created: Instant::now(),
            bytes,
            listing,
        };
        let page = inventory.page(0, request.limit);
        while inventories.len() >= MAX_INVENTORIES
            || inventories
                .iter()
                .map(|inventory| inventory.bytes)
                .sum::<usize>()
                + bytes
                > self.metadata_budget
        {
            inventories.pop_front();
        }
        inventories.push_back(inventory);
        Ok(page)
    }
}

impl SessionInventory {
    fn page(&self, start: usize, limit: usize) -> SessionListing {
        let end = start.saturating_add(limit).min(self.listing.sessions.len());
        SessionListing {
            sessions: self.listing.sessions[start..end].to_vec(),
            diagnostics: self.listing.diagnostics.clone(),
            next_cursor: (end < self.listing.sessions.len())
                .then(|| format!("m2:{}:{end}", self.id)),
        }
    }
}

fn stale_cursor() -> MimirError {
    MimirError::Config("Session cursor is stale or invalid; restart listing".into())
}

fn decode_cursor(value: &str) -> Result<(Uuid, usize)> {
    if value.len() > 80 {
        return Err(stale_cursor());
    }
    let (id, offset) = value
        .strip_prefix("m2:")
        .and_then(|value| value.split_once(':'))
        .ok_or_else(stale_cursor)?;
    Ok((
        Uuid::parse_str(id).map_err(|_| stale_cursor())?,
        offset.parse().map_err(|_| stale_cursor())?,
    ))
}

fn metadata_budget_error() -> MimirError {
    MimirError::Config(
        "Session inventory exceeds the 32 MiB metadata budget; use a cwd filter".into(),
    )
}

fn session_bytes(session: &SessionInfo) -> usize {
    session.id.capacity()
        + session.title.capacity()
        + session.model.as_ref().map_or(0, String::capacity)
        + session.path.as_ref().map_or(0, PathBuf::capacity)
        + session.cwd.as_ref().map_or(0, PathBuf::capacity)
}

fn diagnostic_bytes(diagnostic: &SessionFileDiagnostic) -> usize {
    diagnostic.path.capacity() + diagnostic.message.capacity()
}

fn listing_bytes(listing: &SessionListing) -> usize {
    listing.sessions.capacity() * std::mem::size_of::<SessionInfo>()
        + listing.diagnostics.capacity() * std::mem::size_of::<SessionFileDiagnostic>()
        + listing.sessions.iter().map(session_bytes).sum::<usize>()
        + listing
            .diagnostics
            .iter()
            .map(diagnostic_bytes)
            .sum::<usize>()
}

struct ScanBudget(usize);

impl ScanBudget {
    fn charge(&mut self, bytes: usize) -> Result<()> {
        self.0 = self
            .0
            .checked_sub(bytes)
            .ok_or_else(metadata_budget_error)?;
        Ok(())
    }

    fn diagnostic(
        &mut self,
        listing: &mut SessionListing,
        diagnostic: SessionFileDiagnostic,
    ) -> Result<()> {
        self.charge(
            2 * std::mem::size_of::<SessionFileDiagnostic>() + diagnostic_bytes(&diagnostic),
        )?;
        listing.diagnostics.push(diagnostic);
        Ok(())
    }
}

impl JsonlSessionStore {
    /// Malformed data or duplicate matching ids are errors.
    pub async fn discover_session(
        sessions_root: impl AsRef<Path>,
        session_id: &str,
        cwd: Option<&Path>,
    ) -> Result<Option<SessionInfo>> {
        crate::validate_session_id(session_id)?;
        let mut listing = scan_sessions_root(
            sessions_root.as_ref(),
            cwd,
            Some(session_id),
            usize::MAX,
            &CancellationToken::new(),
        )
        .await?;
        listing.diagnostics.sort_by(|left, right| {
            left.path
                .cmp(&right.path)
                .then_with(|| left.message.cmp(&right.message))
        });
        if let Some(diagnostic) = listing.diagnostics.iter().find(|diagnostic| {
            diagnostic.path.extension().and_then(|value| value.to_str()) != Some("jsonl")
                || diagnostic.path.file_stem().and_then(|value| value.to_str()) == Some(session_id)
        }) {
            return Err(MimirError::Config(format!(
                "Session lookup cannot establish uniqueness because '{}': {}",
                diagnostic.path.display(),
                diagnostic.message
            )));
        }
        listing.sessions.retain(|session| session.id == session_id);
        listing
            .sessions
            .sort_by(|left, right| left.path.cmp(&right.path));
        match listing.sessions.as_slice() {
            [] => Ok(None),
            [session] => Ok(Some(session.clone())),
            sessions => Err(MimirError::Config(ambiguous_message(session_id, sessions))),
        }
    }
}

async fn scan_sessions_root(
    root_path: &Path,
    cwd_filter: Option<&Path>,
    id_filter: Option<&str>,
    max_metadata_bytes: usize,
    cancellation: &CancellationToken,
) -> Result<SessionListing> {
    let mut listing = SessionListing::default();
    let mut budget = ScanBudget(max_metadata_bytes);
    let Some(root) = ContainedDir::open(root_path, false)? else {
        return Ok(listing);
    };
    let mut root_names = match cwd_filter {
        Some(cwd) => vec![OsString::from(crate::sanitize_session_cwd(cwd))],
        None => root.entry_names("")?,
    };
    root_names.sort();
    for root_name in root_names {
        let display_root = root_path.join(&root_name);
        let child = match root.open_child(&root_name) {
            Ok(child) => child,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                budget.diagnostic(
                    &mut listing,
                    SessionFileDiagnostic {
                        path: display_root,
                        message: format!("Malformed session cwd root: {error}"),
                    },
                )?;
                continue;
            }
        };
        scan_cwd_root(
            &child,
            &root_name,
            cwd_filter,
            id_filter,
            &mut listing,
            &mut budget,
            cancellation,
        )
        .await?;
    }
    Ok(listing)
}

async fn scan_cwd_root(
    root: &ContainedDir,
    root_name: &OsString,
    cwd_filter: Option<&Path>,
    id_filter: Option<&str>,
    listing: &mut SessionListing,
    budget: &mut ScanBudget,
    cancellation: &CancellationToken,
) -> Result<()> {
    let mut names = match root.entry_names("") {
        Ok(names) => names,
        Err(error) => {
            budget.diagnostic(
                listing,
                SessionFileDiagnostic {
                    path: root.display_path().to_path_buf(),
                    message: format!("Malformed session cwd root: {error}"),
                },
            )?;
            return Ok(());
        }
    };
    names.sort();
    let store = JsonlSessionStore::new(root.display_path());
    for name in names {
        let relative = PathBuf::from(&name);
        if relative.extension().and_then(|value| value.to_str()) != Some("jsonl") {
            continue;
        }
        let id = relative
            .file_stem()
            .and_then(|value| value.to_str())
            .unwrap_or_default();
        if !is_valid_session_id(id) || id_filter.is_some_and(|selected| selected != id) {
            continue;
        }
        if cancellation.is_cancelled() {
            return Err(MimirError::Cancelled);
        }
        let path = root.display_path().join(&name);
        let result = read_discovered_session(&store, id, root_name, cancellation).await;
        match result {
            Ok(session) if cwd_filter.is_none_or(|cwd| session.cwd.as_deref() == Some(cwd)) => {
                budget.charge(2 * std::mem::size_of::<SessionInfo>() + session_bytes(&session))?;
                listing.sessions.push(session);
            }
            Ok(_) => {}
            Err(MimirError::Cancelled) => return Err(MimirError::Cancelled),
            Err(error) => budget.diagnostic(
                listing,
                SessionFileDiagnostic {
                    path,
                    message: error.to_string(),
                },
            )?,
        }
    }
    Ok(())
}

async fn read_discovered_session(
    store: &JsonlSessionStore,
    id: &str,
    root_name: &OsString,
    cancellation: &CancellationToken,
) -> Result<SessionInfo> {
    let session = store
        .indexed_session(id, cancellation)
        .await?
        .ok_or_else(|| MimirError::Config(format!("Session '{id}' disappeared during discovery")))?
        .info;
    let cwd = session
        .cwd
        .as_deref()
        .ok_or_else(|| MimirError::Config(format!("Session '{id}' header cwd is empty")))?;
    if crate::sanitize_session_cwd(cwd) != root_name.to_string_lossy() {
        return Err(MimirError::Config(format!(
            "Session '{id}' header cwd '{}' does not match containing cwd root '{}'",
            cwd.display(),
            root_name.to_string_lossy()
        )));
    }
    Ok(session)
}

fn isolate_duplicate_ids(listing: &mut SessionListing) {
    let mut by_id = HashMap::<String, Vec<SessionInfo>>::new();
    for session in listing.sessions.drain(..) {
        by_id.entry(session.id.clone()).or_default().push(session);
    }
    for (id, mut sessions) in by_id {
        sessions.sort_by(|left, right| left.path.cmp(&right.path));
        if sessions.len() == 1 {
            listing.sessions.push(sessions.pop().expect("one session"));
        } else {
            listing.diagnostics.push(SessionFileDiagnostic {
                path: sessions[0]
                    .path
                    .clone()
                    .unwrap_or_else(|| PathBuf::from(&id)),
                message: ambiguous_message(&id, &sessions),
            });
        }
    }
}

fn ambiguous_message(id: &str, sessions: &[SessionInfo]) -> String {
    let paths = sessions
        .iter()
        .filter_map(|session| session.path.as_ref())
        .map(|path| path.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    format!("Session id '{id}' is ambiguous across: {paths}")
}
