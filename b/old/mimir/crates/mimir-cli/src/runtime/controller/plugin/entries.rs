// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    borrow::Cow,
    collections::HashMap,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

use mimir_agent::{RestoredToolDisplaySource, ToolDisplayAvailability, ToolOutputProjection};
use mimir_memory::{SessionDisplayCut, SessionDisplayEntry, SessionDisplayItem, SessionLeafTarget};
use mimir_types::{DisplayContent, Message};

use super::{super::SessionController, SessionError, api};

const MAX_ENTRIES: u32 = 4096;
const MAX_BYTES: u32 = 4 * 1024 * 1024;
/// Room for any oversized-entry header, so every page can make progress.
const MIN_PAGE_BYTES: u32 = 1024;
const ARTIFACT_UNAVAILABLE: &str = "Full output unavailable: its saved artifact is missing or unreadable. Showing the bounded model projection.";

pub(super) async fn read(
    controller: &SessionController,
    selection: api::EntrySelection,
) -> Result<api::EntryPage, SessionError> {
    if !(1..=MAX_ENTRIES).contains(&selection.max_entries)
        || !(MIN_PAGE_BYTES..=MAX_BYTES).contains(&selection.max_bytes)
    {
        return Err(SessionError::Invalid(
            "entry selection requires 1..4096 entries and 1 KiB..4 MiB".into(),
        ));
    }
    let artifacts = artifact_root(controller, &selection.cut.journal);
    read_cut(controller, &selection.cut, |cut| {
        let entries = &cut.entries;
        // Pages fill away from their anchor: newest-first before it, oldest-first after it.
        let (range, forward) = match &selection.anchor {
            api::EntryAnchor::Latest => (0..entries.len(), false),
            api::EntryAnchor::Before(id) => {
                let index = entries
                    .iter()
                    .position(|entry| entry.entry_id == *id)
                    .ok_or_else(|| {
                        SessionError::NotFound("entry is not displayed on this cut".into())
                    })?;
                (0..index, false)
            }
            api::EntryAnchor::After(id) => {
                let positions = cut
                    .path
                    .iter()
                    .enumerate()
                    .map(|(index, id)| (*id, index))
                    .collect::<HashMap<_, _>>();
                let anchor = *positions
                    .get(id.as_str())
                    .ok_or_else(|| SessionError::NotFound("entry is not on this cut".into()))?;
                let first = entries
                    .iter()
                    .position(|entry| positions[entry.entry_id] > anchor)
                    .unwrap_or(entries.len());
                (first..entries.len(), true)
            }
        };
        let indexes: Box<dyn Iterator<Item = usize>> = if forward {
            Box::new(range.clone())
        } else {
            Box::new(range.clone().rev())
        };
        let mut selected = Vec::new();
        let mut bytes = 0;
        for index in indexes {
            if selected.len() == selection.max_entries as usize {
                break;
            }
            let entry = display_entry(&entries[index].materialize(), artifacts.as_deref())?;
            let size = json_size(&entry)?;
            let (entry, size) = if size > u64::from(selection.max_bytes) {
                let header_size = json_size(&serde_json::json!({ "id": entry.id, "bytes": size }))?;
                let header = api::EntryHeader {
                    id: entry.id,
                    bytes: size,
                };
                (api::PageEntry::Oversized(header), header_size)
            } else {
                (api::PageEntry::Entry(entry), size)
            };
            if bytes + size > u64::from(selection.max_bytes) {
                // Only an oversized header can fail to fit first; host entry IDs keep it far below the minimum budget.
                if selected.is_empty() {
                    return Err(SessionError::Failed(
                        "an entry header exceeds the page budget".into(),
                    ));
                }
                break;
            }
            bytes += size;
            selected.push((index, entry));
        }
        if !forward {
            selected.reverse();
        }
        let (low, high) = match (selected.first(), selected.last()) {
            (Some((first, _)), Some((last, _))) => (*first, last + 1),
            _ if forward => (range.start, range.start),
            _ => (range.end, range.end),
        };
        Ok(api::EntryPage {
            cut: selection.cut.clone(),
            entries: selected.into_iter().map(|(_, entry)| entry).collect(),
            bytes,
            older: low > 0,
            newer: high < entries.len(),
        })
    })
    .await
}

static CONTENT_PRODUCTION: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);
const CONTENT_CHUNK_BYTES: usize = 64 * 1024;

pub(super) async fn produce(
    controller: Arc<SessionController>,
    cut: api::JournalCut,
    id: String,
    output: tokio::sync::mpsc::Sender<String>,
    cancel: tokio_util::sync::CancellationToken,
) -> Result<(), SessionError> {
    let permit = tokio::select! {
        biased;
        () = cancel.cancelled() => return Err(SessionError::Cancelled),
        permit = CONTENT_PRODUCTION.acquire() => permit.expect("content admission stays open"),
    };
    let _cancel_on_drop = cancel.clone().drop_guard();
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let artifacts = artifact_root(&controller, &cut.journal);
        let entry =
            tokio::runtime::Handle::current().block_on(read_cut(&controller, &cut, |cut| {
                if cancel.is_cancelled() {
                    return Err(SessionError::Cancelled);
                }
                cut.entries
                    .iter()
                    .find(|entry| entry.entry_id == id)
                    .map(mimir_memory::SessionDisplayEntryRef::materialize)
                    .ok_or_else(|| {
                        SessionError::NotFound("entry is not displayed on this cut".into())
                    })
            }))?;
        if cancel.is_cancelled() {
            return Err(SessionError::Cancelled);
        }
        let entry = display_entry(&entry, artifacts.as_deref())?;
        let rows = mimir_plugin::session_control::public_rows::entry(&entry);
        drop(entry);
        let mut writer = ContentWriter {
            output,
            cancel,
            bytes: Vec::with_capacity(CONTENT_CHUNK_BYTES),
        };
        let result = serde_json::to_writer(&mut writer, &rows)
            .map_err(io::Error::other)
            .and_then(|()| writer.flush());
        if writer.cancel.is_cancelled() || writer.output.is_closed() {
            return Err(SessionError::Cancelled);
        }
        result.map_err(|error| {
            SessionError::Failed(format!("failed to encode public entry: {error}"))
        })?;
        ensure_readable(&controller, &cut.journal)
    })
    .await
    .map_err(|error| SessionError::Failed(format!("public entry worker failed: {error}")))?
}

struct ContentWriter {
    output: tokio::sync::mpsc::Sender<String>,
    cancel: tokio_util::sync::CancellationToken,
    bytes: Vec<u8>,
}

impl ContentWriter {
    fn send(&mut self) -> io::Result<()> {
        if self.cancel.is_cancelled() {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "content cancelled",
            ));
        }
        let end = match std::str::from_utf8(&self.bytes) {
            Ok(_) => self.bytes.len(),
            Err(error) if error.error_len().is_none() => error.valid_up_to(),
            Err(error) => return Err(io::Error::other(error)),
        };
        if end == 0 {
            return Ok(());
        }
        let remainder = self.bytes.split_off(end);
        let text = String::from_utf8(std::mem::replace(&mut self.bytes, remainder))
            .expect("validated UTF-8 prefix");
        mimir_types::metrics::PLUGIN_ENTRY_READ_BYTES.add(text.len());
        tokio::runtime::Handle::current().block_on(async {
            tokio::select! {
                biased;
                () = self.cancel.cancelled() => Err(io::Error::new(io::ErrorKind::BrokenPipe, "content cancelled")),
                result = self.output.send(text) => result.map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "content reader closed")),
            }
        })
    }
}

impl Write for ContentWriter {
    fn write(&mut self, mut bytes: &[u8]) -> io::Result<usize> {
        let length = bytes.len();
        while !bytes.is_empty() {
            let count = bytes.len().min(CONTENT_CHUNK_BYTES - self.bytes.len());
            self.bytes.extend_from_slice(&bytes[..count]);
            bytes = &bytes[count..];
            if self.bytes.len() == CONTENT_CHUNK_BYTES {
                self.send()?;
            }
        }
        Ok(length)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.send()?;
        if self.bytes.is_empty() {
            Ok(())
        } else {
            Err(io::Error::other("incomplete UTF-8 encoding"))
        }
    }
}

fn ensure_readable(
    controller: &SessionController,
    journal: &api::JournalRef,
) -> Result<(), SessionError> {
    ensure_active(controller)?;
    if let api::JournalRef::Child(handle) = journal
        && controller.subagents().child(handle).is_none()
    {
        return Err(SessionError::NotFound(format!(
            "this session has no child '{handle}'"
        )));
    }
    Ok(())
}

async fn read_cut<T>(
    controller: &SessionController,
    cut: &api::JournalCut,
    read: impl FnOnce(SessionDisplayCut<'_>) -> Result<T, SessionError>,
) -> Result<T, SessionError> {
    ensure_readable(controller, &cut.journal)?;
    let target = SessionLeafTarget::from_entry_id(cut.leaf.clone());
    let read = match &cut.journal {
        api::JournalRef::Root => {
            controller
                .memory
                .read_display_cut(&controller.session_id, target, read)
                .await
        }
        api::JournalRef::Child(handle) => {
            controller
                .child_journals()
                .read_display_cut(handle, target, read)
                .await
        }
    };
    let cut = read
        .map_err(|error| SessionError::Failed(format!("failed to read journal: {error}")))?
        .ok_or_else(|| SessionError::NotFound("cut is not an entry of this journal".into()))?;
    ensure_active(controller)?;
    cut
}

fn artifact_root(controller: &SessionController, journal: &api::JournalRef) -> Option<PathBuf> {
    let root = controller.tool_output_artifact_dir.as_deref()?;
    match journal {
        api::JournalRef::Root => Some(root.to_path_buf()),
        api::JournalRef::Child(handle) => {
            crate::session::subagent_tool_output_artifact_dir(root, handle).ok()
        }
    }
}

/// Prefers the verified raw artifact, then the persisted display, then the model projection with a notice.
fn public_message<'a>(message: &'a Message, artifacts: Option<&Path>) -> Cow<'a, Message> {
    let Message::ToolResult(result) = message else {
        return Cow::Borrowed(message);
    };
    if !result.display_content.is_empty() {
        return Cow::Borrowed(message);
    }
    let Some(projection) =
        ToolOutputProjection::from_details(&result.details, result.display_content_text())
    else {
        return Cow::Borrowed(message);
    };
    let restored = projection.restored_display_text(artifacts);
    let display = match restored.source {
        RestoredToolDisplaySource::RawArtifact | RestoredToolDisplaySource::PersistedDisplay => {
            vec![DisplayContent::text(restored.text)]
        }
        RestoredToolDisplaySource::ModelProjection
            if projection.display.availability == ToolDisplayAvailability::RawArtifactPreferred =>
        {
            vec![
                DisplayContent::text(restored.text),
                DisplayContent::text(ARTIFACT_UNAVAILABLE),
            ]
        }
        RestoredToolDisplaySource::ModelProjection => return Cow::Borrowed(message),
    };
    let mut result = result.clone();
    result.display_content = display;
    Cow::Owned(Message::ToolResult(result))
}

fn ensure_active(controller: &SessionController) -> Result<(), SessionError> {
    controller
        .lifecycle
        .lock()
        .expect("session lifecycle mutex poisoned")
        .ensure_active()
        .map_err(|_| SessionError::Closed)
}

/// `artifacts` is the artifact directory of the journal the entry was saved on.
pub(super) fn display_entry(
    entry: &SessionDisplayEntry,
    artifacts: Option<&Path>,
) -> Result<api::DisplayEntry, SessionError> {
    use crate::agent::{
        guest_interception_codec::{message_to_wit, usage_to_wit},
        guest_presentation_codec::subagent_to_wit,
    };
    let item = match &entry.item {
        SessionDisplayItem::Message(message) => api::DisplayItem::Message(
            message_to_wit(&public_message(message, artifacts)).map_err(SessionError::Failed)?,
        ),
        SessionDisplayItem::SubagentCompletions(completions) => {
            api::DisplayItem::SubagentCompletions(
                completions
                    .iter()
                    .map(|completion| {
                        Ok(api::SubagentCompletion {
                            run: subagent_to_wit(&completion.run),
                            changed_files: completion.changed_files.clone(),
                            omitted_changed_files: completion.omitted_changed_files as u64,
                            result_preview: completion.result_preview.clone(),
                            result_truncated: completion.result_truncated,
                            usage: usage_to_wit(&completion.usage).map_err(SessionError::Failed)?,
                        })
                    })
                    .collect::<Result<_, SessionError>>()?,
            )
        }
        SessionDisplayItem::PlanLifecycle(lifecycle) => {
            api::DisplayItem::PlanLifecycle(api::PlanLifecycle {
                plan_id: lifecycle.artifact.plan_id.clone(),
                name: lifecycle.artifact.display_name.clone(),
                status: super::plan_status(lifecycle.status),
                markdown: lifecycle.markdown.clone(),
                fingerprint: lifecycle.fingerprint.clone(),
            })
        }
        SessionDisplayItem::Compaction(compaction) => {
            use mimir_memory::{
                SessionCompactionMeasurementBasis as Basis, SessionCompactionTrigger as Trigger,
            };
            api::DisplayItem::Compaction(api::Compaction {
                trigger: match compaction.trigger {
                    Trigger::Automatic => api::CompactionTrigger::Automatic,
                    Trigger::Manual => api::CompactionTrigger::Manual,
                    Trigger::PlanHandoff => api::CompactionTrigger::PlanHandoff,
                },
                checkpoint_id: compaction.checkpoint_id.clone(),
                messages: compaction
                    .messages
                    .iter()
                    .map(|message| message_to_wit(&public_message(message, artifacts)))
                    .collect::<Result<_, _>>()
                    .map_err(SessionError::Failed)?,
                measurement: compaction.measurement.as_ref().map(|measurement| {
                    api::CompactionMeasurement {
                        basis: match measurement.basis {
                            Basis::AssembledRequest => api::CompactionBasis::AssembledRequest,
                            Basis::ProjectedMessages => api::CompactionBasis::ProjectedMessages,
                        },
                        before_tokens: measurement.before_tokens,
                        after_tokens: measurement.after_tokens,
                    }
                }),
            })
        }
        SessionDisplayItem::BranchSummary(summary) => {
            api::DisplayItem::BranchSummary(summary.clone())
        }
        SessionDisplayItem::PluginSnapshot(snapshot) => {
            api::DisplayItem::PluginSnapshot(plugin_snapshot(snapshot))
        }
        SessionDisplayItem::Goal(goal) => api::DisplayItem::GoalEvent(super::goal_event(goal)),
    };
    let answer = match &entry.item {
        SessionDisplayItem::Message(Message::ToolResult(result)) => {
            super::accepted_answer(&result.tool_name, &result.details)
        }
        _ => None,
    };
    Ok(api::DisplayEntry {
        id: entry.entry_id.clone(),
        at: entry.at.clone(),
        item,
        answer,
    })
}

fn plugin_snapshot(snapshot: &mimir_memory::PluginDisplaySnapshot) -> api::PluginSnapshot {
    use mimir_memory::{PluginSnapshotEmphasis as Emphasis, PluginSnapshotTone as Tone};
    api::PluginSnapshot {
        plugin_id: snapshot.plugin_id.clone(),
        title: snapshot.title.clone(),
        revision: snapshot.revision,
        lines: snapshot
            .lines
            .iter()
            .map(|line| {
                line.spans
                    .iter()
                    .map(|span| api::SnapshotSpan {
                        text: span.text.clone(),
                        tone: match span.tone {
                            Tone::Normal => api::SnapshotTone::Normal,
                            Tone::Muted => api::SnapshotTone::Muted,
                            Tone::Accent => api::SnapshotTone::Accent,
                            Tone::Success => api::SnapshotTone::Success,
                            Tone::Warning => api::SnapshotTone::Warning,
                            Tone::Error => api::SnapshotTone::Error,
                        },
                        emphasis: match span.emphasis {
                            Emphasis::Plain => api::SnapshotEmphasis::Plain,
                            Emphasis::Bold => api::SnapshotEmphasis::Bold,
                            Emphasis::Dim => api::SnapshotEmphasis::Dim,
                        },
                        italic: span.italic,
                        underline: span.underline,
                        link: span.link.clone(),
                    })
                    .collect()
            })
            .collect(),
        fallback: snapshot.fallback.clone(),
    }
}

fn json_size(value: &impl serde::Serialize) -> Result<u64, SessionError> {
    let mut size = JsonSize::default();
    serde_json::to_writer(&mut size, value)
        .map_err(|error| SessionError::Failed(format!("failed to size entry: {error}")))?;
    Ok(size.0)
}

#[derive(Default)]
struct JsonSize(u64);

impl Write for JsonSize {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        self.0 += u64::try_from(buffer.len()).map_err(io::Error::other)?;
        Ok(buffer.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
