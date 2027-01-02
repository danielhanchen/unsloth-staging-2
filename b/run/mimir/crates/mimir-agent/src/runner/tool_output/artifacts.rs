// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::HashSet,
    io::{Error, ErrorKind, Write as _},
    path::{Component, Path, PathBuf},
};

use mimir_memory::contained_fs::ContainedDir;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

use super::{TOOL_OUTPUT_PROJECTION_DETAILS_KEY, usize_to_u64};

use crate::{Agent, ArtifactFilesystem, ToolExecutionRuntime};

pub(super) const ARTIFACT_ROOT: &str = "artifacts/tool-output";

pub(super) const ARTIFACT_FAULT_PUBLICATION_LOCK: u8 = 1;
pub(super) const ARTIFACT_FAULT_PUBLICATION_OPEN: u8 = 2;
pub(super) const ARTIFACT_FAULT_REMOVE: u8 = 3;
pub(crate) fn open_artifact_filesystem(
    path: &Path,
    session_id: &str,
) -> std::io::Result<ArtifactFilesystem> {
    let root = ContainedDir::open(path, true)?
        .ok_or_else(|| artifact_path_error("artifact root could not be created"))?;
    let file = root.open_lock(ARTIFACT_LIFECYCLE_LOCK)?;
    fs2::FileExt::lock_shared(&file)?;
    root.ensure_still_named()?;
    ensure_session_marker(&root, &file, session_id)?;
    root.ensure_still_named()?;
    drop(file);
    Ok(ArtifactFilesystem::new(root))
}

#[derive(Clone, Copy)]
enum SessionMarkerState {
    Ready,
    Missing,
}

fn ensure_session_marker(
    root: &ContainedDir,
    lock: &std::fs::File,
    session_id: &str,
) -> std::io::Result<()> {
    match session_marker_state(root, session_id)? {
        SessionMarkerState::Ready => Ok(()),
        SessionMarkerState::Missing => {
            fs2::FileExt::unlock(lock)?;
            fs2::FileExt::lock_exclusive(lock)?;
            initialize_session_marker(root, session_id)
        }
    }
}

fn initialize_session_marker(root: &ContainedDir, session_id: &str) -> std::io::Result<()> {
    if matches!(
        session_marker_state(root, session_id)?,
        SessionMarkerState::Ready
    ) {
        return Ok(());
    }
    let mut marker = root.create_new(ARTIFACT_SESSION_MARKER)?;
    marker.write_all(session_id.as_bytes())?;
    marker.flush()?;
    marker.sync_data()?;
    root.validate_mutable_file(&marker)?;
    root.sync()
}

fn session_marker_state(
    root: &ContainedDir,
    session_id: &str,
) -> std::io::Result<SessionMarkerState> {
    match root.read(ARTIFACT_SESSION_MARKER) {
        Ok(marker) if marker == session_id.as_bytes() => Ok(SessionMarkerState::Ready),
        Ok(_) => Err(artifact_path_error(
            "artifact root belongs to a different session",
        )),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(SessionMarkerState::Missing),
        Err(error) => Err(error),
    }
}

const ARTIFACT_LIFECYCLE_LOCK: &str = ".lifecycle.lock";
pub(super) const ARTIFACT_SESSION_MARKER: &str = ".session-id";
pub(crate) fn recover_pending_artifact_deletions(
    artifact_sessions_dir: &Path,
    transcript_dir: &Path,
) -> std::io::Result<usize> {
    let Some(artifact_sessions) = ContainedDir::open(artifact_sessions_dir, false)? else {
        return Ok(0);
    };
    let transcripts = ContainedDir::open(transcript_dir, false)?;
    let mut recovered = 0usize;
    for name in artifact_sessions.entry_names("")? {
        let Some((session_id, filesystem)) = recovery_candidate(&artifact_sessions, &name)? else {
            continue;
        };
        recovered = recovered.saturating_add(usize::from(recover_artifact_session(
            &filesystem,
            transcripts.as_ref(),
            &session_id,
        )?));
    }
    Ok(recovered)
}

fn recovery_candidate(
    artifact_sessions: &ContainedDir,
    name: &std::ffi::OsStr,
) -> std::io::Result<Option<(String, ArtifactFilesystem)>> {
    let Some(session_id) = name.to_str() else {
        return Ok(None);
    };
    if !mimir_memory::is_valid_session_id(session_id) {
        return Ok(None);
    }
    let Some(root) = open_recovery_root(artifact_sessions, name)? else {
        return Ok(None);
    };
    if !has_valid_recovery_markers(&root, session_id)? {
        return Ok(None);
    }
    Ok(Some((
        session_id.to_string(),
        ArtifactFilesystem::new(root),
    )))
}

fn open_recovery_root(
    artifact_sessions: &ContainedDir,
    name: &std::ffi::OsStr,
) -> std::io::Result<Option<ContainedDir>> {
    match artifact_sessions.open_child(name) {
        Ok(root) => Ok(Some(root)),
        Err(error) if is_ignorable_recovery_error(&error) => Ok(None),
        Err(error) => Err(error),
    }
}

fn is_ignorable_recovery_error(error: &Error) -> bool {
    matches!(
        error.kind(),
        ErrorKind::NotFound | ErrorKind::NotADirectory | ErrorKind::InvalidData
    )
}

fn has_valid_recovery_markers(root: &ContainedDir, session_id: &str) -> std::io::Result<bool> {
    let marker = match root.read(ARTIFACT_SESSION_MARKER) {
        Ok(marker) => marker,
        Err(error) if is_ignorable_recovery_error(&error) => return Ok(false),
        Err(error) => return Err(error),
    };
    let tombstone = match root.metadata(".delete-pending") {
        Ok(tombstone) => tombstone,
        Err(error) if error.kind() == ErrorKind::InvalidData => return Ok(false),
        Err(error) => return Err(error),
    };
    Ok(marker == session_id.as_bytes() && tombstone.is_some())
}

fn recover_artifact_session(
    filesystem: &ArtifactFilesystem,
    transcripts: Option<&ContainedDir>,
    session_id: &str,
) -> std::io::Result<bool> {
    let lifecycle = lock_artifact_lifecycle_blocking(filesystem, true)?;
    if transcript_exists(transcripts, session_id)? {
        remove_file_if_present(&filesystem.root, Path::new(".delete-pending"))?;
        return Ok(false);
    }
    drop(lifecycle);
    remove_root_if_present(&filesystem.root)
}

fn transcript_exists(
    transcripts: Option<&ContainedDir>,
    session_id: &str,
) -> std::io::Result<bool> {
    transcripts
        .map(|root| root.metadata(format!("{session_id}.jsonl")))
        .transpose()
        .map(|metadata| metadata.flatten().is_some())
}

fn remove_file_if_present(root: &ContainedDir, path: &Path) -> std::io::Result<()> {
    match root.remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

fn remove_root_if_present(root: &ContainedDir) -> std::io::Result<bool> {
    match root.remove_self() {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ArtifactCleanupOutcome {
    pub deleted: usize,
    pub preserved: usize,
}

/// One content-addressed copy of exact raw tool output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawOutputArtifact {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
    #[serde(default)]
    pub publication_id: String,
}

impl RawOutputArtifact {
    fn new(path: String, sha256: String, raw_output: &str) -> Self {
        Self {
            path,
            sha256,
            bytes: usize_to_u64(raw_output.len()),
            publication_id: uuid::Uuid::new_v4().to_string(),
        }
    }
}

/// Deterministic shell facts retained independently from reduced prose.
pub(crate) struct InFlightArtifact {
    _lifecycle_lock: std::fs::File,
    publications: HashSet<String>,
    owns_file: bool,
}

#[derive(Debug)]

pub(super) struct WrittenArtifact {
    pub(super) artifact: RawOutputArtifact,
    created: bool,
}

#[cfg(test)]
#[allow(dead_code, reason = "test helper uses the canonical runtime writer")]
pub(super) async fn write_raw_output_artifact(
    agent: &Agent,
    raw_output: &str,
) -> Option<RawOutputArtifact> {
    write_raw_output_artifact_with_runtime(&agent.runtime.tools, raw_output, true).await
}

pub(super) async fn write_raw_output_artifact_with_runtime(
    runtime: &ToolExecutionRuntime,
    raw_output: &str,
    durable: bool,
) -> Option<RawOutputArtifact> {
    let filesystem = runtime.artifact_filesystem.as_ref()?;
    let _lifecycle = runtime.artifact_lifecycle.lock().await;
    let publication_lock =
        match inject_artifact_fault_runtime(runtime, ARTIFACT_FAULT_PUBLICATION_LOCK) {
            Ok(()) => match lock_artifact_lifecycle(filesystem, false).await {
                Ok(lock) => lock,
                Err(error) => {
                    tracing::warn!(
                        target: "mimir_agent",
                        error = %error,
                        "failed to lock raw tool output publication; using bounded model projection"
                    );
                    return None;
                }
            },
            Err(error) => {
                tracing::warn!(
                    target: "mimir_agent",
                    error = %error,
                    "failed to lock raw tool output publication; using bounded model projection"
                );
                return None;
            }
        };
    if filesystem
        .root
        .metadata(".delete-pending")
        .ok()
        .flatten()
        .is_some()
    {
        return None;
    }
    let written = match inject_artifact_fault_runtime(runtime, ARTIFACT_FAULT_PUBLICATION_OPEN) {
        Ok(()) => {
            write_content_addressed_artifact_at_root(&filesystem.root, raw_output, durable).await
        }
        Err(error) => Err(error),
    };
    match written {
        Ok(written) => {
            let path = PathBuf::from(&written.artifact.path);
            let mut in_flight = runtime.in_flight_artifacts.lock();
            if let Some(publication) = in_flight.get_mut(&path) {
                publication
                    .publications
                    .insert(written.artifact.publication_id.clone());
                publication.owns_file |= written.created;
            } else {
                in_flight.insert(
                    path,
                    InFlightArtifact {
                        publications: HashSet::from([written.artifact.publication_id.clone()]),
                        _lifecycle_lock: publication_lock,
                        owns_file: written.created,
                    },
                );
            }
            Some(written.artifact)
        }
        Err(error) => {
            tracing::warn!(
                target: "mimir_agent",
                error = %error,
                "failed to write raw tool output artifact; using bounded model projection"
            );
            None
        }
    }
}

fn lock_artifact_lifecycle_blocking(
    filesystem: &ArtifactFilesystem,
    exclusive: bool,
) -> std::io::Result<std::fs::File> {
    filesystem.root.ensure_still_named()?;
    let file = filesystem.root.open_lock(ARTIFACT_LIFECYCLE_LOCK)?;
    if exclusive {
        fs2::FileExt::lock_exclusive(&file)?;
    } else {
        fs2::FileExt::lock_shared(&file)?;
    }
    filesystem.root.validate_mutable_file(&file)?;
    Ok(file)
}

async fn lock_artifact_lifecycle(
    filesystem: &ArtifactFilesystem,
    exclusive: bool,
) -> std::io::Result<std::fs::File> {
    let filesystem = filesystem.clone();
    tokio::task::spawn_blocking(move || lock_artifact_lifecycle_blocking(&filesystem, exclusive))
        .await
        .map_err(|error| Error::other(format!("artifact lifecycle lock task failed: {error}")))?
}

struct TemporaryArtifact {
    root: ContainedDir,
    path: PathBuf,
}

impl TemporaryArtifact {
    fn new(root: &ContainedDir, path: PathBuf) -> Self {
        Self {
            root: root.clone(),
            path,
        }
    }
}

impl Drop for TemporaryArtifact {
    fn drop(&mut self) {
        let _ = self.root.remove_file(&self.path);
    }
}

/// `durable` keeps the file through a power loss. Without it a torn file is only
/// not named any more, as its hash is compared first.
async fn write_content_addressed_artifact_at_root(
    artifact_dir: &ContainedDir,
    raw_output: &str,
    durable: bool,
) -> std::io::Result<WrittenArtifact> {
    let sha256 = sha256_hex(raw_output.as_bytes());
    let prefix = sha256.get(..2).unwrap_or("00");
    let extension = artifact_extension(raw_output.as_bytes());
    let relative_path = format!("{ARTIFACT_ROOT}/{prefix}/{sha256}.{extension}");
    let relative = Path::new(&relative_path);
    let parent = relative
        .parent()
        .ok_or_else(|| artifact_path_error("artifact path has no parent"))?;
    artifact_dir.create_dir_all(parent)?;
    if !durable {
        let created = artifact_dir.metadata(relative)?.is_none();
        if created || artifact_dir.read(relative)? != raw_output.as_bytes() {
            artifact_dir.write_cache(relative, raw_output.as_bytes())?;
        }
        return Ok(WrittenArtifact {
            artifact: RawOutputArtifact::new(relative_path, sha256, raw_output),
            created,
        });
    }
    let temporary_path = parent.join(format!(".{sha256}.{}.tmp", uuid::Uuid::new_v4()));
    let temporary = TemporaryArtifact::new(artifact_dir, temporary_path.clone());
    let file = artifact_dir.create_new(&temporary_path)?;
    let mut file = tokio::fs::File::from_std(file);
    file.write_all(raw_output.as_bytes()).await?;
    file.flush().await?;
    file.sync_data().await?;
    let file = file.into_std().await;
    artifact_dir.validate_mutable_file(&file)?;
    drop(file);

    let created = match artifact_dir.hard_link(&temporary_path, relative) {
        Ok(()) => true,
        Err(error) if error.kind() == ErrorKind::AlreadyExists => false,
        Err(error) => return Err(error),
    };
    drop(temporary);

    artifact_dir.ensure_still_named()?;

    let existing = artifact_dir.read(relative)?;
    if existing != raw_output.as_bytes() {
        return Err(artifact_path_error(
            "existing content-addressed artifact does not match its digest",
        ));
    }

    Ok(WrittenArtifact {
        artifact: RawOutputArtifact::new(relative_path, sha256, raw_output),
        created,
    })
}

fn artifact_path_error(message: &'static str) -> Error {
    Error::new(ErrorKind::InvalidData, message)
}

pub(super) fn artifact_hint(artifact: &RawOutputArtifact) -> String {
    format!(
        "Full raw tool output artifact: `{}` (sha256 `{}`, {} bytes). Recovery: resolve relative path `{}` against the current session artifact root instead of loading the whole file.",
        artifact.path, artifact.sha256, artifact.bytes, artifact.path
    )
}

const CHECKPOINT_ARTIFACTS_DETAILS_KEY: &str = "checkpoint_artifacts";

pub(crate) fn checkpoint_artifact_details(artifacts: &[RawOutputArtifact]) -> serde_json::Value {
    serde_json::json!({ CHECKPOINT_ARTIFACTS_DETAILS_KEY: artifacts })
}

pub(super) fn checkpoint_artifacts_from_details(
    details: &serde_json::Value,
) -> Vec<RawOutputArtifact> {
    details
        .get(CHECKPOINT_ARTIFACTS_DETAILS_KEY)
        .cloned()
        .and_then(|value| serde_json::from_value(value).ok())
        .unwrap_or_default()
}

pub(super) const SAVED_OUTPUT_HINT: &str = "The whole output is in `";

pub(super) fn runtime_artifact_hint(
    filesystem: &ArtifactFilesystem,
    artifact: &RawOutputArtifact,
) -> Option<String> {
    let relative = canonical_artifact_relative_path(artifact)?;
    let root = &filesystem.root;
    // Only compared with the stamp of a file that was read through the root, so
    // a plain look at the path is enough.
    let path = root.display_path().join(relative);
    let metadata = std::fs::symlink_metadata(&path).ok()?;
    let stamp = metadata
        .modified()
        .ok()
        .map(|modified| (metadata.len(), modified));
    if stamp.is_none() || filesystem.checked.lock().get(relative) != stamp.as_ref() {
        verified_artifact(root, artifact)?;
        if let Some(stamp) = stamp {
            filesystem
                .checked
                .lock()
                .insert(relative.to_path_buf(), stamp);
        }
    }
    Some(format!(
        "{SAVED_OUTPUT_HINT}{}`. To find the lines you need, use `search_contents_by_grep` with this file as `path`, or `read_file` with a line range.",
        path.display()
    ))
}

pub(crate) async fn mark_artifacts_durable(agent: &Agent, messages: &[mimir_types::Message]) {
    let referenced = artifact_references_from_messages(messages);
    if referenced.is_empty() {
        return;
    }
    let _lifecycle = agent.runtime.tools.artifact_lifecycle.lock().await;
    agent
        .runtime
        .tools
        .in_flight_artifacts
        .lock()
        .retain(|path, _lock| !referenced.contains(path));
}
pub(crate) async fn release_unpersisted_artifacts(
    agent: &Agent,
    messages: &[mimir_types::Message],
) {
    release_artifact_publications(
        &agent.runtime.tools,
        artifact_publications_from_messages(messages),
    )
    .await;
}

pub(in crate::runner) async fn release_unpersisted_artifact_publications(
    runtime: &ToolExecutionRuntime,
    artifacts: &[RawOutputArtifact],
) {
    let publications = artifacts
        .iter()
        .filter_map(|artifact| {
            canonical_artifact_relative_path(artifact)
                .map(|path| (path.to_path_buf(), artifact.publication_id.clone()))
        })
        .collect();
    release_artifact_publications(runtime, publications).await;
}

pub(crate) async fn release_session_artifact_publications(runtime: &ToolExecutionRuntime) {
    let publications = runtime
        .in_flight_artifacts
        .lock()
        .iter()
        .flat_map(|(path, artifact)| {
            artifact
                .publications
                .iter()
                .map(|id| (path.clone(), id.clone()))
        })
        .collect();
    release_artifact_publications(runtime, publications).await;
}

async fn release_artifact_publications(
    runtime: &ToolExecutionRuntime,
    publications: HashSet<(PathBuf, String)>,
) {
    if publications.is_empty() {
        return;
    }
    let Some(filesystem) = runtime.artifact_filesystem.as_ref() else {
        return;
    };
    let mut released = HashSet::new();
    let _lifecycle = runtime.artifact_lifecycle.lock().await;
    {
        let mut in_flight = runtime.in_flight_artifacts.lock();
        for (path, publication_id) in publications {
            let Some(publication) = in_flight.get_mut(&path) else {
                continue;
            };
            if !publication.publications.remove(&publication_id) {
                continue;
            }
            if publication.publications.is_empty() && publication.owns_file {
                released.insert(path);
            }
        }
        in_flight.retain(|_, publication| !publication.publications.is_empty());
    }
    if released.is_empty() {
        return;
    }

    let result: mimir_types::Result<()> = async {
        let memory = runtime.memory.as_ref().ok_or_else(|| {
            mimir_types::MimirError::Config(
                "Artifact release requires an ordered session store".to_string(),
            )
        })?;
        let _cross_process = lock_artifact_lifecycle(filesystem, true).await?;
        let entries = memory.session_entries(&runtime.session_id).await?;
        let durable = entries
            .iter()
            .filter_map(mimir_memory::SessionEntry::message)
            .flat_map(|message| artifact_references_from_messages(std::slice::from_ref(message)))
            .collect::<HashSet<_>>();
        for path in released.difference(&durable) {
            remove_file_if_present(&filesystem.root, path)?;
        }
        Ok(())
    }
    .await;
    if let Err(error) = result {
        tracing::warn!(
            target: "mimir_agent",
            error = %error,
            "failed to release unpersisted raw tool output artifacts"
        );
    }
}

pub(crate) async fn recover_pending_artifact_deletion(agent: &Agent) -> mimir_types::Result<bool> {
    let Some(filesystem) = agent.runtime.tools.artifact_filesystem.as_ref() else {
        return Ok(false);
    };
    if filesystem.root.metadata(".delete-pending")?.is_none() {
        return Ok(false);
    }
    let Some(memory) = agent.integrations.memory.as_ref() else {
        return Ok(false);
    };

    let _lifecycle = agent.runtime.tools.artifact_lifecycle.lock().await;
    if !agent.runtime.tools.in_flight_artifacts.lock().is_empty() {
        return Ok(false);
    }
    let cross_process = lock_artifact_lifecycle(filesystem, true).await?;
    let transcript_present = !memory.session_entries(agent.session_id()).await?.is_empty();
    if transcript_present {
        remove_file_if_present(&filesystem.root, Path::new(".delete-pending"))?;
        return Ok(false);
    }

    drop(cross_process);
    remove_root_if_present(&filesystem.root)
        .map(|_| true)
        .map_err(Into::into)
}

pub(crate) async fn cleanup_artifacts(
    agent: &Agent,
) -> mimir_types::Result<ArtifactCleanupOutcome> {
    let Some(filesystem) = agent.runtime.tools.artifact_filesystem.as_ref() else {
        if agent.runtime.tools.tool_output_artifact_dir.is_some() {
            return Err(mimir_types::MimirError::Config(
                "Artifact root is not a safe real directory".to_string(),
            ));
        }
        return Ok(ArtifactCleanupOutcome::default());
    };
    let Some(memory) = agent.integrations.memory.as_ref() else {
        return Ok(ArtifactCleanupOutcome::default());
    };

    let _lifecycle = agent.runtime.tools.artifact_lifecycle.lock().await;
    if !agent.runtime.tools.in_flight_artifacts.lock().is_empty() {
        return Ok(ArtifactCleanupOutcome::default());
    }
    let _cross_process = lock_artifact_lifecycle(filesystem, true).await?;

    let entries = memory.session_entries(agent.session_id()).await?;
    let preserved = entries
        .iter()
        .filter_map(mimir_memory::SessionEntry::message)
        .flat_map(|message| artifact_references_from_messages(std::slice::from_ref(message)))
        .collect::<HashSet<_>>();

    inject_artifact_fault(agent, ARTIFACT_FAULT_REMOVE)?;
    prune_artifact_files(&filesystem.root, &preserved)
}

pub(crate) async fn delete_session(agent: &Agent) -> mimir_types::Result<()> {
    let memory = agent.integrations.memory.as_ref().ok_or_else(|| {
        mimir_types::MimirError::Config(
            "Session deletion requires an ordered session store".to_string(),
        )
    })?;
    let _lifecycle = agent.runtime.tools.artifact_lifecycle.lock().await;
    validate_artifact_deletion(agent)?;
    let cross_process = if let Some(filesystem) = agent.runtime.tools.artifact_filesystem.as_ref() {
        Some(lock_artifact_lifecycle(filesystem, true).await?)
    } else {
        None
    };
    if let Some(filesystem) = agent.runtime.tools.artifact_filesystem.as_ref() {
        create_delete_tombstone(&filesystem.root)?;
    }
    memory.delete_session(agent.session_id()).await?;
    inject_artifact_fault(agent, ARTIFACT_FAULT_REMOVE)?;
    drop(cross_process);
    if let Some(filesystem) = agent.runtime.tools.artifact_filesystem.as_ref() {
        remove_root_if_present(&filesystem.root)?;
    }
    Ok(())
}

fn validate_artifact_deletion(agent: &Agent) -> mimir_types::Result<()> {
    if agent.runtime.tools.tool_output_artifact_dir.is_some()
        && agent.runtime.tools.artifact_filesystem.is_none()
    {
        return Err(mimir_types::MimirError::Config(
            "Artifact root is not a safe real directory".to_string(),
        ));
    }
    if !agent.runtime.tools.in_flight_artifacts.lock().is_empty() {
        return Err(mimir_types::MimirError::AlreadyRunning);
    }
    Ok(())
}

fn create_delete_tombstone(root: &ContainedDir) -> mimir_types::Result<()> {
    match root.create_new(".delete-pending") {
        Ok(file) => {
            file.sync_data()?;
            root.validate_mutable_file(&file)?;
            root.sync()?;
            Ok(())
        }
        Err(error) if error.kind() == ErrorKind::AlreadyExists => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn inject_artifact_fault(agent: &Agent, expected: u8) -> std::io::Result<()> {
    inject_artifact_fault_runtime(&agent.runtime.tools, expected)
}

#[cfg_attr(
    not(test),
    expect(
        clippy::unnecessary_wraps,
        reason = "test builds inject filesystem errors through this same fallible call boundary"
    )
)]
fn inject_artifact_fault_runtime(
    runtime: &ToolExecutionRuntime,
    expected: u8,
) -> std::io::Result<()> {
    #[cfg(test)]
    if runtime
        .artifact_fault_once
        .compare_exchange(
            expected,
            0,
            std::sync::atomic::Ordering::SeqCst,
            std::sync::atomic::Ordering::SeqCst,
        )
        .is_ok()
    {
        return Err(std::io::Error::other(
            "injected artifact filesystem failure",
        ));
    }
    #[cfg(not(test))]
    let _ = (runtime, expected);
    Ok(())
}

fn artifact_references_from_messages(messages: &[mimir_types::Message]) -> HashSet<PathBuf> {
    messages
        .iter()
        .flat_map(artifacts_from_message)
        .filter_map(|artifact| canonical_artifact_relative_path(&artifact).map(Path::to_path_buf))
        .collect()
}

fn artifact_publications_from_messages(
    messages: &[mimir_types::Message],
) -> HashSet<(PathBuf, String)> {
    messages
        .iter()
        .flat_map(artifacts_from_message)
        .filter_map(|artifact| {
            let path = canonical_artifact_relative_path(&artifact)?.to_path_buf();
            (!artifact.publication_id.is_empty()).then_some((path, artifact.publication_id))
        })
        .collect()
}

fn artifacts_from_message(message: &mimir_types::Message) -> Vec<RawOutputArtifact> {
    match message {
        mimir_types::Message::ToolResult(result) => {
            projection_artifact(&result.details).into_iter().collect()
        }
        mimir_types::Message::User(user) => {
            let mut artifacts = checkpoint_artifacts_from_details(&user.details);
            artifacts.extend(projection_artifact(&user.details));
            artifacts
        }
        mimir_types::Message::Assistant(_) | mimir_types::Message::System(_) => Vec::new(),
    }
}

fn projection_artifact(details: &serde_json::Value) -> Option<RawOutputArtifact> {
    serde_json::from_value(
        details
            .get(TOOL_OUTPUT_PROJECTION_DETAILS_KEY)?
            .get("raw_artifact")?
            .clone(),
    )
    .ok()
}

fn prune_artifact_files(
    root: &ContainedDir,
    preserved: &HashSet<PathBuf>,
) -> mimir_types::Result<ArtifactCleanupOutcome> {
    let mut outcome = ArtifactCleanupOutcome::default();
    let prefixes = entry_names_if_present(root, Path::new(ARTIFACT_ROOT))?;
    for prefix in prefixes {
        let prefix_path = Path::new(ARTIFACT_ROOT).join(prefix);
        prune_artifact_prefix(root, &prefix_path, preserved, &mut outcome)?;
    }
    Ok(outcome)
}

fn entry_names_if_present(
    root: &ContainedDir,
    path: &Path,
) -> mimir_types::Result<Vec<std::ffi::OsString>> {
    match root.entry_names(path) {
        Ok(entries) => Ok(entries),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(Vec::new()),
        Err(error) => Err(error.into()),
    }
}

fn prune_artifact_prefix(
    root: &ContainedDir,
    prefix_path: &Path,
    preserved: &HashSet<PathBuf>,
    outcome: &mut ArtifactCleanupOutcome,
) -> mimir_types::Result<()> {
    for file in entry_names_if_present(root, prefix_path)? {
        prune_artifact_file(root, &prefix_path.join(file), preserved, outcome)?;
    }
    Ok(())
}

fn prune_artifact_file(
    root: &ContainedDir,
    relative: &Path,
    preserved: &HashSet<PathBuf>,
    outcome: &mut ArtifactCleanupOutcome,
) -> mimir_types::Result<()> {
    let temporary = is_canonical_temporary_artifact_file(relative);
    if !temporary && !is_canonical_artifact_file(relative) {
        return Ok(());
    }
    if !artifact_is_regular_file(root, relative)? {
        return Ok(());
    }
    if !temporary && preserved.contains(relative) {
        outcome.preserved = outcome.preserved.saturating_add(1);
        return Ok(());
    }
    root.remove_file(relative)?;
    outcome.deleted = outcome.deleted.saturating_add(1);
    Ok(())
}

fn artifact_is_regular_file(root: &ContainedDir, relative: &Path) -> mimir_types::Result<bool> {
    match root.metadata(relative) {
        Ok(Some(metadata)) => Ok(metadata.is_file()),
        Ok(None) => Ok(false),
        Err(error) if error.kind() == ErrorKind::InvalidData => Ok(false),
        Err(error) => Err(error.into()),
    }
}
fn is_canonical_temporary_artifact_file(relative: &Path) -> bool {
    let components = relative.components().collect::<Vec<_>>();
    if components.len() != 4
        || components[0] != Component::Normal("artifacts".as_ref())
        || components[1] != Component::Normal("tool-output".as_ref())
    {
        return false;
    }
    let (Component::Normal(prefix), Component::Normal(filename)) = (components[2], components[3])
    else {
        return false;
    };
    let (Some(prefix), Some(filename)) = (prefix.to_str(), filename.to_str()) else {
        return false;
    };
    let Some(rest) = filename.strip_prefix('.') else {
        return false;
    };
    let Some((digest, suffix)) = rest.split_once('.') else {
        return false;
    };
    digest.len() == 64
        && digest
            .bytes()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
        && prefix == &digest[..2]
        && suffix
            .strip_suffix(".tmp")
            .is_some_and(|id| uuid::Uuid::parse_str(id).is_ok())
}

fn is_canonical_artifact_file(relative: &Path) -> bool {
    let components = relative.components().collect::<Vec<_>>();
    if components.len() != 4
        || components[0] != Component::Normal("artifacts".as_ref())
        || components[1] != Component::Normal("tool-output".as_ref())
    {
        return false;
    }
    let (Component::Normal(prefix), Component::Normal(filename)) = (components[2], components[3])
    else {
        return false;
    };
    let Some(prefix) = prefix.to_str() else {
        return false;
    };
    let Some(filename) = filename.to_str() else {
        return false;
    };
    let Some((digest, extension)) = filename.rsplit_once('.') else {
        return false;
    };
    digest.len() == 64
        && digest
            .bytes()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
        && prefix == &digest[..2]
        && matches!(extension, "txt" | "json")
}

fn canonical_artifact_relative_path(artifact: &RawOutputArtifact) -> Option<&Path> {
    let digest = artifact.sha256.as_bytes();
    if digest.len() != 64
        || !digest
            .iter()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
    {
        return None;
    }

    let prefix = artifact.sha256.get(..2)?;
    let txt_path = format!("{ARTIFACT_ROOT}/{prefix}/{}.txt", artifact.sha256);
    let json_path = format!("{ARTIFACT_ROOT}/{prefix}/{}.json", artifact.sha256);
    if artifact.path != txt_path && artifact.path != json_path {
        return None;
    }

    Some(Path::new(&artifact.path))
}

pub(super) struct VerifiedArtifact {
    pub(super) path: PathBuf,
    pub(super) bytes: Vec<u8>,
}

pub(super) fn verified_artifact(
    root: &ContainedDir,
    artifact: &RawOutputArtifact,
) -> Option<VerifiedArtifact> {
    let relative = canonical_artifact_relative_path(artifact)?;
    let bytes = root.read(relative).ok()?;
    if usize_to_u64(bytes.len()) != artifact.bytes || sha256_hex(&bytes) != artifact.sha256 {
        return None;
    }
    let expected_path = format!(
        "{ARTIFACT_ROOT}/{}/{}.{}",
        &artifact.sha256[..2],
        artifact.sha256,
        artifact_extension(&bytes)
    );
    if artifact.path != expected_path {
        return None;
    }
    let path = root.display_path().join(relative);
    Some(VerifiedArtifact { path, bytes })
}

fn artifact_extension(bytes: &[u8]) -> &'static str {
    let is_json = std::str::from_utf8(bytes)
        .is_ok_and(|text| serde_json::from_str::<serde_json::Value>(text).is_ok());
    if is_json { "json" } else { "txt" }
}

pub(super) fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut output = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(output, "{byte:02x}");
    }
    output
}
