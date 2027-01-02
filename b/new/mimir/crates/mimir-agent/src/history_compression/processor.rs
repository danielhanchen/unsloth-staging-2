// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use futures::{StreamExt, stream};
use mimir_memory::{
    JsonlSessionStore, ProjectedSessionEntry, RunLifecycleStatus, SessionAppendItem,
    SessionCompaction, SessionCompactionMeasurement, SessionCompactionMeasurementBasis,
    SessionCompactionTrigger, SessionProjectionSnapshot, SessionRevision,
    SessionRevisionAppendOutcome, TerminalRun,
};

use mimir_provider::{CompletionRequest, ProviderOptions};
use mimir_types::{Message, MimirError, Result, SubagentRunPresentation, SubagentRunStatus, Usage};
use serde::{Deserialize, Serialize};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent, ExecutionController, ToolOutputProjection,
    events::{
        ContextEvent, HistoryCheckpointEvent, HistoryCheckpointMeasurement, HistoryCheckpointPhase,
        SessionEvent,
    },
    execution::CheckpointAdmission,
    summary_runtime::SummaryRuntime,
};

const CHECKPOINT_HEADER: &str = "History processor:";
const SUBAGENTS: usize = 8;
const SUBAGENT_NAMES: usize = 24;
const COMMANDS: usize = 30;
const VIEWED_RANGES: usize = 10;
const VIEWED_LINES: u64 = 3_000;
const VIEWED_CHARS: usize = 60_000;
const MANUAL_TASK_DESCRIPTIONS: usize = 10;
const MANUAL_FULL_TASKS: usize = 5;
const CHANGE_BLOCKS: usize = 5;
const ARTIFACTS: usize = 50;
const TOOL_RESULTS: usize = 8;
const FIELD_CHARS: usize = 4_000;
const TASK_CHARS: usize = 1_500;
const COMMAND_CHARS: usize = 500;
const TOOL_RESULT_CHARS: usize = 1_400;
const TOOL_SUMMARY_MAX_TOKENS: u32 = 512;

const TOOL_SUMMARY_CONCURRENCY: usize = 4;
const TOOL_SUMMARY_TIMEOUT: Duration = Duration::from_secs(30);
/// A server that runs out of time this often in a row is too slow to ask about the other results.
const TOOL_SUMMARY_TIMEOUTS: usize = TOOL_SUMMARY_CONCURRENCY;
/// A preparation that ends sooner is not shown, to avoid flicker.
const PREPARATION_NOTICE_DELAY: Duration = Duration::from_millis(300);
const TOOL_SUMMARY_MAX_CHARS: usize = 2_000;
const TASK_SECTION_CHARS: usize = 40_000;
/// What is left of an older request that does not fit any more.
const SHORT_REQUEST_CHARS: usize = 200;
/// The start of an older answer that does not fit any more; a value it gave may stand nowhere else.
const SHORT_ANSWER_CHARS: usize = 100;

// Keeps one verbose task record from crowding out more recent actionable tasks.
const TASK_RECORD_CHARS: usize = 4_000;
/// The running task's request is what the work is checked against, so it gets more room.
const CURRENT_TASK_CHARS: usize = 16_000;
const COMMAND_SECTION_CHARS: usize = 40_000;
const VIEWED_SECTION_CHARS: usize = 60_000;
const CHANGE_SECTION_CHARS: usize = 12_000;
const ARTIFACT_SECTION_CHARS: usize = 8_000;
const SUBAGENT_SECTION_CHARS: usize = 12_000;

const TOOL_SECTION_CHARS: usize = 10_000;
const CONVERSATION_SUMMARY_TURN_CHARS: usize = 20_000;
const DROPPED_CALL_CHARS: usize = 400;
const CONVERSATION_SUMMARY_CHARS: usize = 4_000;
const DISCOVERIES: usize = 7;
const DISCOVERY_CHARS: usize = 500;
const CONVERSATION_SUMMARY_SYSTEM_PROMPT: &str = "You are a precise summarizer of a long-running conversation. You receive the summary produced by an earlier compression (possibly none) and the entries that are now dropping out of the verbatim history, oldest first. Produce a compact continuation of that summary: keep confirmed durable facts, replace superseded ones with the newest information, add what the new entries establish, and drop detail that no longer matters. Entries include the tool calls made. Keep the task state current so no work is repeated: files changed and how, commands and tests run with their results, causes found or ruled out, and what remains to do. Never invent, embellish, or editorialize; write plain prose without markdown headings. Then extract durable discoveries. Reply with exactly two sections and nothing else. First a line reading '## CONVERSATION SUMMARY' followed by the updated summary. Then a line reading '## DISCOVERIES FOR FUTURE STEPS' followed by three to seven one-line discoveries, each prefixed with '- ': non-obvious invariants, commands with their effective settings or timeouts, constraints, and pitfalls actually observed in the entries. If nothing concrete qualifies, omit the discoveries section.";
const TOOL_SUMMARY_SYSTEM_PROMPT: &str = "Compress only the observed tool response for later continuation. For tests or scripts, report success/failure and exact failing cases or reasons; for installations, report software and version or the failure reason; otherwise preserve the few facts useful later. Do not repeat or explain the tool call, speculate, or draw conclusions. Keep exact diagnostics, paths, artifact references, and unresolved actions when they matter. Return one compact line without labels such as command, response, or summary.";
const TRUNCATION_MARKER: &str = "...[truncated]";

pub(crate) const CHECKPOINT_ISSUE_UPDATES_KEY: &str = "checkpoint_issue_updates";
const UNRESOLVED_FOOTER: &str = "\n## UNRESOLVED WORK\nPreserve explicit pending items, failures, constraints, and user decisions shown above. Verify current files before editing.\n";
const ACTIVE_CHECKPOINT_FOOTER: &str = "Checkpoint code is abridged; copy edit_file strings only from rows still visible in tool output, and reread the affected path/range when they are gone.\n";
const ACTIVE_RECENT_TOOL_ROUNDS: usize = 1;
/// The newest tool round, once seen, stays verbatim only up to this share of the context window.
const ACTIVE_RECENT_ROUND_WINDOW_DIVISOR: u64 = 3;
/// Section budgets are sized for this window; smaller windows divide them.
const FULL_CHECKPOINT_WINDOW: u64 = 262_144;
/// Rounds a screenshot stays verbatim; older ones fold, and the checkpoint keeps their path.
const ACTIVE_IMAGE_ROUNDS: usize = 4;

const MIN_CHECKPOINT_SAVINGS_CHARS: usize = 30_000;
const MIN_CHECKPOINT_SAVINGS_CHARS_BIG: usize = 150_000;
const OVERSIZED_OBSERVATION_CHARS: usize = 300_000;

#[derive(Debug, Default)]
pub(crate) struct HistoryProcessor {
    preparation: parking_lot::Mutex<Option<PreparationTask>>,
    #[cfg(test)]
    post_run_gate: parking_lot::Mutex<Option<tokio::sync::oneshot::Receiver<()>>>,
}

pub(crate) struct ActiveCheckpointContext<'a> {
    pub(crate) event_tx: &'a crate::SessionEventEmitter,
    pub(crate) run_cancel: &'a CancellationToken,
    pub(crate) graceful_cancel: &'a CancellationToken,
    pub(crate) execution: &'a ExecutionController,
    pub(crate) cause: &'a str,

    pub(crate) cut: ActiveCut,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ActiveCut {
    /// The reply still has room: only a cut above the savings floor pays.
    Proactive,
    /// The reply has too little room: any saving counts.
    Pressed,
    /// The provider refused the request: any saving counts, and even an unseen newest round may fold.
    Refused,
}

#[derive(Debug)]
struct PreparationTask {
    cancellation: CancellationToken,
    handle: JoinHandle<Result<PreparedCheckpoint>>,
}

impl PreparationTask {
    #[cfg(test)]
    fn new(handle: JoinHandle<Result<PreparedCheckpoint>>) -> Self {
        Self {
            handle,
            cancellation: CancellationToken::new(),
        }
    }
}

impl Drop for PreparationTask {
    fn drop(&mut self) {
        self.cancellation.cancel();
        self.handle.abort();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CheckpointKind {
    Completed,
    Stopped,
    Active,
}

#[derive(Debug)]
struct PreparedCheckpoint {
    source_revision: SessionRevision,
    source_boundary: String,
    observation_messages: Vec<Message>,
    facts: CheckpointFacts,
    usage: Usage,
    kind: CheckpointKind,
    represented_observation_sequence: Option<u64>,
    status: Option<mimir_tools::status_update::StatusSnapshot>,
    timing: CheckpointTiming,
}

#[derive(Debug, Default, Clone, Copy)]
struct CheckpointTiming {
    load: Duration,
    background_wait: Option<Duration>,
    prepare: Duration,
    summary_jobs: SummaryJobTiming,
    final_summary: Option<Duration>,
}

#[derive(Debug, Default, Clone, Copy)]
struct SummaryJobTiming {
    count: usize,
    slowest: Duration,
    wall: Duration,
}

impl CheckpointTiming {
    fn log(
        &self,
        agent: &Agent,
        trigger: SessionCompactionTrigger,
        kind: CheckpointKind,
        result: &Result<crate::HistoryCompressionOutcome>,
        apply: Duration,
    ) {
        let outcome = match result {
            Ok(crate::HistoryCompressionOutcome::Applied { .. }) => "applied",
            Ok(_) => "session_changed",
            Err(MimirError::Cancelled) => "cancelled",
            Err(_) => "failed",
        };
        tracing::debug!(
            target: "mimir::compaction",
            session_id = %agent.session_id(),
            ?trigger,
            ?kind,
            %outcome,
            load_ms = self.load.as_millis(),
            background_wait_ms = self.background_wait.map(|wait| wait.as_millis()),
            prepare_ms = self.prepare.as_millis(),
            summary_jobs = self.summary_jobs.count,
            slowest_job_ms = self.summary_jobs.slowest.as_millis(),
            jobs_ms = self.summary_jobs.wall.as_millis(),
            final_summary_ms = self.final_summary.map(|call| call.as_millis()),
            apply_ms = apply.as_millis(),
            "checkpoint"
        );
    }
}

#[derive(Clone)]
struct CompressionCancellation {
    hard: CancellationToken,
    graceful: CancellationToken,
    shutdown: CancellationToken,
    deadline: Option<tokio::time::Instant>,
}

impl CompressionCancellation {
    fn new(
        hard: &CancellationToken,
        graceful: &CancellationToken,
        shutdown: &CancellationToken,
    ) -> Self {
        Self {
            hard: hard.clone(),
            graceful: graceful.clone(),
            shutdown: shutdown.clone(),
            deadline: None,
        }
    }

    fn is_cancelled(&self) -> bool {
        self.hard.is_cancelled()
            || self.graceful.is_cancelled()
            || self.shutdown.is_cancelled()
            || self.deadline_passed()
    }

    fn deadline_passed(&self) -> bool {
        self.deadline
            .is_some_and(|deadline| tokio::time::Instant::now() >= deadline)
    }

    async fn cancelled(&self) {
        tokio::select! {
            () = self.hard.cancelled() => {}
            () = self.graceful.cancelled() => {}
            () = self.shutdown.cancelled() => {}
            () = async {
                if let Some(deadline) = self.deadline { tokio::time::sleep_until(deadline).await; }
                else { std::future::pending::<()>().await; }
            } => {}
        }
    }

    fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            Err(MimirError::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// Whether an automatic checkpoint sends summary requests: in a small window they took longer than the work and did not help.
fn asks_for_summaries(agent: &Agent) -> bool {
    !agent.window().is_small()
}

async fn prepare_checkpoint<'a>(
    snapshot: Arc<SessionProjectionSnapshot>,
    load: Duration,
    terminal_run: TerminalRun,
    summary: impl Into<Option<&'a SummaryRuntime>>,
    cancellation: &CompressionCancellation,
    context_window: u64,
) -> Result<PreparedCheckpoint> {
    let summary = summary.into();
    let started = Instant::now();
    let (mut facts, usage, mut timing) =
        CheckpointFacts::from_snapshot(&snapshot, summary, cancellation).await?;
    facts.views_whole_or_none = !crate::context_analyzer::is_small_window(context_window);
    facts.quote_originals(
        &snapshot,
        &terminal_run.observation_messages,
        context_window,
    );
    cancellation.check()?;
    timing.load = load;
    timing.prepare = started.elapsed();
    Ok(PreparedCheckpoint {
        source_revision: snapshot.revision(),
        source_boundary: terminal_run.source_boundary,
        observation_messages: terminal_run.observation_messages,
        facts,
        usage,
        kind: if terminal_run.status == RunLifecycleStatus::Completed {
            CheckpointKind::Completed
        } else {
            CheckpointKind::Stopped
        },
        status: mimir_tools::status_update::latest_status_from_messages(&snapshot.model_messages),
        represented_observation_sequence: None,
        timing,
    })
}

enum PreparedCandidate {
    Ready(Box<PreparedCheckpoint>),
    BelowFloor(&'static str),
    NotEligible,
}

/// Manual compression bypasses the floor: the user explicitly requested the rewrite.
fn terminal_candidate(
    prepared: PreparedCheckpoint,
    current: &Arc<SessionProjectionSnapshot>,
    trigger: SessionCompactionTrigger,
    context_window: u64,
) -> PreparedCandidate {
    if trigger == SessionCompactionTrigger::Automatic {
        let calls = counts_calls(context_window, ActiveCut::Proactive);
        let candidate_chars = message_chars(
            std::iter::once(Message::user(
                prepared.facts.render_for(trigger, prepared.kind),
            ))
            .chain(prepared.observation_messages.iter().cloned()),
            calls,
        );
        let current_chars = message_chars(current.model_messages.iter().cloned(), calls);
        if !checkpoint_reducing(
            candidate_chars,
            current_chars,
            current.projected_entries.iter().any(|entry| {
                let message = entry.message();
                !prepared.observation_messages.contains(&message)
                    && message.model_text().chars().count() > OVERSIZED_OBSERVATION_CHARS
            }),
            checkpoint_savings_floor(context_window),
        ) {
            return PreparedCandidate::BelowFloor("insufficient final savings");
        }
    }
    PreparedCandidate::Ready(Box::new(prepared))
}

async fn prepare_active_checkpoint<'a>(
    snapshot: Arc<SessionProjectionSnapshot>,
    summary: impl Into<Option<&'a SummaryRuntime>>,
    cancellation: &CompressionCancellation,
    represented_observation_sequence: Option<u64>,
    cut: ActiveCut,
    context_window: u64,
) -> Result<Option<PreparedCheckpoint>> {
    let summary = summary.into();
    let (mut facts, raw_entries) = recover_checkpoint(&snapshot.projected_entries);
    facts.budget_divisor = checkpoint_budget_divisor(context_window);
    facts.views_whole_or_none = !crate::context_analyzer::is_small_window(context_window);
    let raw_start = snapshot
        .projected_entries
        .len()
        .saturating_sub(raw_entries.len());
    let carried = &snapshot.projected_entries[..raw_start];
    let finished = finished_carried_turns(carried, raw_entries);
    let checkpoint_follow_ups = retained_follow_ups(&carried[finished..]);
    facts.merge_retained_follow_ups(&checkpoint_follow_ups);
    let started = Instant::now();
    let calls = counts_calls(context_window, cut);
    let current_chars = message_chars(snapshot.model_messages.iter().cloned(), calls);

    // The model has not seen a new round yet; folded, it would be asked for again and again.
    let carried_rounds = complete_tool_rounds(carried);
    let raw_rounds = complete_tool_rounds(raw_entries);
    let newest_round = raw_rounds
        .last()
        .map(|(start, end)| &raw_entries[*start..=*end])
        .or_else(|| {
            carried_rounds
                .last()
                .map(|(start, end)| &carried[*start..=*end])
        });
    // A reply cut at the end of the window already answered the round before it.
    let replied = newest_round.is_some()
        && raw_entries[raw_rounds.last().map_or(0, |(_, end)| *end + 1)..]
            .iter()
            .any(|entry| matches!(entry.message(), Message::Assistant(_)));
    let unseen = cut != ActiveCut::Refused && !raw_rounds.is_empty() && !replied;
    let keep_newest = unseen
        || ((cut == ActiveCut::Proactive || !replied)
            && newest_round.is_some_and(|round| recent_round_fits(round, context_window)));
    let kept_carried_round = carried_rounds
        .last()
        .copied()
        .filter(|_| raw_rounds.is_empty() && keep_newest);
    let in_round = |index: usize, round: &(usize, usize)| (round.0..=round.1).contains(&index);
    let carried_folds = |texts: bool| {
        carried
            .iter()
            .enumerate()
            .filter(|(index, entry)| {
                match carried_rounds.iter().find(|round| in_round(*index, round)) {
                    Some(round) => Some(*round) != kept_carried_round,
                    None => texts && *index < finished && is_turn_text(entry),
                }
            })
            .map(|(_, entry)| entry.clone())
            .collect::<Vec<_>>()
    };
    let carried_folded = carried_folds(true);
    // While there is room, only tool rounds decide: the request may be about the long answer just before it.
    let carried_reason = carried_folds(cut != ActiveCut::Proactive);
    let folded = |carried: &[ProjectedSessionEntry], cut: Option<usize>| {
        carried
            .iter()
            .chain(cut.map_or(&[][..], |cut| &raw_entries[..=cut]))
            .cloned()
            .collect::<Vec<_>>()
    };
    let clears_floor = |cut: Option<usize>| {
        let dropped = folded(&carried_reason, cut);
        checkpoint_reducing(
            current_chars.saturating_sub(message_chars(
                dropped.iter().map(ProjectedSessionEntry::message),
                calls,
            )),
            current_chars,
            oversized_dropped_entry(&dropped),
            checkpoint_savings_floor(context_window),
        )
    };
    let keep_rounds = if keep_newest {
        ACTIVE_RECENT_TOOL_ROUNDS
    } else {
        0
    };
    // The latest screenshot stays verbatim only while that still leaves a worthwhile cut.
    let raw_cut = active_tool_round_cut(raw_entries, true, keep_rounds)
        .filter(|cut| clears_floor(Some(*cut)))
        .or_else(|| active_tool_round_cut(raw_entries, false, keep_rounds));
    let source_boundary = match (raw_cut, &snapshot.latest_compaction) {
        (Some(cut), _) => raw_entries[cut].entry_id().to_string(),
        (None, Some(latest)) if !carried_reason.is_empty() => {
            latest.compaction.source_boundary.clone()
        }
        _ => {
            tracing::debug!(target: "mimir_agent", reason = "no_eligible_history", "active checkpoint preparation skipped");
            return Ok(None);
        }
    };
    if cut == ActiveCut::Proactive && !clears_floor(raw_cut) {
        tracing::debug!(target: "mimir_agent", reason = "insufficient_possible_savings", "active checkpoint preparation skipped");
        return Ok(None);
    }
    let dropped = folded(&carried_folded, raw_cut);
    // One summary request per folded output solved more at 32k, with fewer uncached tokens, than one over all.
    let (mut usage, summary_jobs) = facts
        .ingest_messages(&dropped, summary, cancellation)
        .await?;
    let (conversation_usage, final_summary) = facts
        .roll_conversation_summary(&dropped, summary, cancellation)
        .await?;
    usage.merge(&conversation_usage);

    facts.ingest_subagents(&snapshot);
    facts.limit();

    let mut observation_messages = preserved_active_observations(
        carried,
        finished,
        &checkpoint_follow_ups,
        kept_carried_round,
    );
    let raw_kept = raw_cut.map_or(0, |cut| cut.saturating_add(1));
    // The tail keeps follow-ups the task has not finished acting on; a later checkpoint folds them.
    observation_messages.extend(
        raw_entries[raw_kept..]
            .iter()
            .map(ProjectedSessionEntry::message),
    );
    facts.quote_originals(&snapshot, &observation_messages, context_window);
    fit_checkpoint_budget(&mut facts, &observation_messages, context_window);
    let candidate_chars = message_chars(
        std::iter::once(Message::user(facts.render_for(
            SessionCompactionTrigger::Automatic,
            CheckpointKind::Active,
        )))
        .chain(observation_messages.iter().cloned()),
        calls,
    );
    // Overflow recovery accepts any reduction: a small cut still lets the retried request fit.
    let reducing = if cut == ActiveCut::Proactive {
        checkpoint_reducing(
            candidate_chars,
            current_chars,
            oversized_dropped_entry(&dropped),
            checkpoint_savings_floor(context_window),
        )
    } else {
        candidate_chars < current_chars
    };
    if !reducing {
        tracing::debug!(target: "mimir_agent", reason = "insufficient_final_savings", "active checkpoint skipped");
        return Ok(None);
    }
    cancellation.check()?;
    Ok(Some(PreparedCheckpoint {
        source_revision: snapshot.revision(),
        source_boundary,
        observation_messages,
        facts,
        usage,
        kind: CheckpointKind::Active,
        status: mimir_tools::status_update::latest_status_from_messages(
            &snapshot.projected_entries[..raw_start + raw_kept]
                .iter()
                .map(ProjectedSessionEntry::message)
                .collect::<Vec<_>>(),
        ),
        represented_observation_sequence,
        timing: CheckpointTiming {
            prepare: started.elapsed(),
            summary_jobs,
            final_summary,
            ..CheckpointTiming::default()
        },
    }))
}

/// Returns the entry index ending the last tool round to fold.
fn active_tool_round_cut(
    entries: &[ProjectedSessionEntry],
    keep_latest_image: bool,
    keep_rounds: usize,
) -> Option<usize> {
    let complete_rounds = complete_tool_rounds(entries);
    let default_cut = complete_rounds
        .len()
        .checked_sub(keep_rounds.saturating_add(1))?;
    let cut_round = complete_rounds
        .iter()
        .rposition(|(start, end)| keep_latest_image && round_has_images(entries, *start, *end))
        .filter(|visual_round| {
            *visual_round <= default_cut
                && visual_round.saturating_add(ACTIVE_IMAGE_ROUNDS) >= complete_rounds.len()
        })
        .and_then(|visual_round| visual_round.checked_sub(1))
        .unwrap_or(default_cut);
    complete_rounds.get(cut_round).map(|(_, end)| *end)
}

fn round_has_images(entries: &[ProjectedSessionEntry], start: usize, end: usize) -> bool {
    entries
        .iter()
        .take(end.saturating_add(1))
        .skip(start)
        .any(|entry| {
            matches!(
                entry.message(),
                Message::ToolResult(result) if result.has_model_images()
            )
        })
}

fn complete_tool_rounds(entries: &[ProjectedSessionEntry]) -> Vec<(usize, usize)> {
    let mut complete_rounds = Vec::new();
    let mut index = 0usize;
    while index < entries.len() {
        let message = entries[index].message();
        let Message::Assistant(_) = &message else {
            index = index.saturating_add(1);
            continue;
        };
        let calls = message
            .get_tool_call_blocks()
            .into_iter()
            .filter_map(|block| match block {
                mimir_types::ContentBlock::ToolCall { id, name, .. } => {
                    Some((id.as_str(), name.as_str()))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        if calls.is_empty() {
            index = index.saturating_add(1);
            continue;
        }
        let mut end = index;
        while let Some(Message::ToolResult(_)) = entries
            .get(end.saturating_add(1))
            .map(ProjectedSessionEntry::message)
        {
            end = end.saturating_add(1);
        }
        let results = entries
            .iter()
            .take(end.saturating_add(1))
            .skip(index.saturating_add(1))
            .filter_map(|entry| match entry.message() {
                Message::ToolResult(result) => Some((result.tool_call_id, result.tool_name)),
                Message::User(_) | Message::Assistant(_) | Message::System(_) => None,
            })
            .collect::<Vec<_>>();
        if calls.len() == results.len()
            && calls.iter().all(|call| {
                results
                    .iter()
                    .filter(|result| result.0 == call.0 && result.1 == call.1)
                    .count()
                    == 1
            })
        {
            complete_rounds.push((index, end));
        }
        index = end.saturating_add(1);
    }
    complete_rounds
}

#[derive(Debug)]
struct RetainedFollowUp {
    fact: FollowUpFact,
    removable_indices: Vec<usize>,
}

fn bounded_follow_up_prompt(prompt: &str, max_chars: usize) -> String {
    if prompt.chars().count() <= max_chars {
        return prompt.to_string();
    }
    let Some(delegated_task) = extract_last_tag(prompt, "delegated_task") else {
        return bounded(prompt, max_chars);
    };
    let open = "<delegated_task>\n";
    let close = "\n</delegated_task>";
    let wrapper_chars = open.chars().count() + close.chars().count();
    if max_chars <= wrapper_chars + TRUNCATION_MARKER.chars().count() {
        return bounded(prompt, max_chars);
    }
    let body_chars = max_chars - wrapper_chars;
    let delegated_task = mimir_types::text::truncate_middle_with_marker(
        delegated_task.trim(),
        body_chars,
        TRUNCATION_MARKER,
    );
    format!("{open}{delegated_task}{close}")
}

fn retained_follow_ups(entries: &[ProjectedSessionEntry]) -> Vec<RetainedFollowUp> {
    let mut retained = Vec::<RetainedFollowUp>::new();
    let mut pending = None;
    for (index, entry) in entries.iter().enumerate() {
        let message = entry.message();
        match &message {
            Message::User(_) => {
                pending = None;
                if let SemanticUserTurn::FollowUp(prompt) =
                    semantic_user_turn(&message.model_text())
                    && !prompt.is_empty()
                {
                    // Rendering bounds older follow-ups; the newest user instruction must survive whole.
                    retained.push(RetainedFollowUp {
                        fact: FollowUpFact {
                            prompt,
                            response: None,
                        },
                        removable_indices: vec![index],
                    });
                    pending = retained.len().checked_sub(1);
                }
            }
            Message::Assistant(_) => {
                let text = message.display_text();
                if !text.trim().is_empty()
                    && let Some(pending_index) = pending.take()
                {
                    retained[pending_index].fact.response =
                        Some(bounded(&sanitize_factual_text(text.trim()), TASK_CHARS));
                    if message.get_tool_call_blocks().is_empty() {
                        retained[pending_index].removable_indices.push(index);
                    }
                }
            }
            Message::ToolResult(_) | Message::System(_) => {}
        }
    }
    retained
}

/// Carried messages of turns that are over: kept, they would stand last, after the checkpoint that holds the current question.
fn finished_carried_turns(
    carried: &[ProjectedSessionEntry],
    raw_entries: &[ProjectedSessionEntry],
) -> usize {
    let is_request = |entry: &ProjectedSessionEntry| {
        preserved_active_user_message(entry).is_some_and(|message| {
            matches!(
                semantic_user_turn(&message.model_text()),
                SemanticUserTurn::Request(_)
            )
        })
    };
    if raw_entries.iter().any(is_request) {
        return carried.len();
    }
    let Some(request) = carried.iter().rposition(is_request) else {
        return 0;
    };
    // A follow-up folds into its task, so that task must be in the facts.
    let followed_up = carried[request + 1..]
        .iter()
        .any(|entry| preserved_active_user_message(entry).is_some());
    if followed_up { carried.len() } else { request }
}

/// A user message or the text of a reply, not an earlier checkpoint.
fn is_turn_text(entry: &ProjectedSessionEntry) -> bool {
    matches!(entry.message(), Message::Assistant(_))
        || preserved_active_user_message(entry).is_some()
}

/// Carried messages that stay: the user messages of the running turn and, when given, the one tool round kept verbatim.
fn preserved_active_observations(
    entries: &[ProjectedSessionEntry],
    finished: usize,
    retained_follow_ups: &[RetainedFollowUp],
    kept_round: Option<(usize, usize)>,
) -> Vec<Message> {
    entries
        .iter()
        .enumerate()
        .filter(|(index, _)| {
            !retained_follow_ups.iter().any(|follow_up| {
                index
                    .checked_sub(finished)
                    .is_some_and(|index| follow_up.removable_indices.contains(&index))
            })
        })
        .filter_map(|(index, entry)| {
            kept_round
                .is_some_and(|(start, end)| (start..=end).contains(&index))
                .then(|| entry.message())
                .or_else(|| preserved_active_user_message(entry).filter(|_| index >= finished))
        })
        .collect()
}

fn recent_round_fits(round: &[ProjectedSessionEntry], context_window: u64) -> bool {
    if context_window == 0 {
        return true;
    }
    let messages = round
        .iter()
        .map(ProjectedSessionEntry::message)
        .collect::<Vec<_>>();
    crate::context_analyzer::analyze_context(None, None, &messages, context_window).total_tokens
        <= context_window / ACTIVE_RECENT_ROUND_WINDOW_DIVISOR
}

fn checkpoint_budget_divisor(context_window: u64) -> usize {
    if context_window == 0 {
        return 1;
    }
    usize::try_from((FULL_CHECKPOINT_WINDOW / context_window).saturating_sub(1))
        .unwrap_or(1)
        .max(1)
}

/// A checkpoint and its kept round take at most this share, leaving room for several new rounds.
const ACTIVE_CHECKPOINT_WINDOW_DIVISOR: u64 = 8;
/// The most an active checkpoint's deterministic sections shrink to fit.
const MAX_CHECKPOINT_SHRINK: usize = 16;
/// The least room of the lists of commands and of viewed files.
const LISTED_CHARS: usize = 1_000;

/// The task, changes, conversation summary and discoveries keep their budgets.
fn fit_checkpoint_budget(
    facts: &mut CheckpointFacts,
    observation_messages: &[Message],
    context_window: u64,
) {
    if context_window == 0 {
        return;
    }
    let budget = context_window / ACTIVE_CHECKPOINT_WINDOW_DIVISOR;
    let mut kept =
        crate::context_analyzer::analyze_context(None, None, observation_messages, context_window)
            .total_tokens;
    if kept >= budget {
        // The share cannot be met; half of it keeps the list of what was done from shrinking to one row.
        kept = budget / 2;
    }
    while facts.shrink < MAX_CHECKPOINT_SHRINK {
        let rendered = Message::user(
            facts.render_for(SessionCompactionTrigger::Automatic, CheckpointKind::Active),
        );
        let checkpoint = crate::context_analyzer::analyze_context(
            None,
            None,
            std::slice::from_ref(&rendered),
            context_window,
        )
        .total_tokens;
        if checkpoint.saturating_add(kept) <= budget {
            return;
        }
        facts.shrink = facts.shrink.max(1).saturating_mul(2);
    }
}

fn preserved_active_user_message(entry: &ProjectedSessionEntry) -> Option<Message> {
    let message = entry.message();
    let Message::User(user) = &message else {
        return None;
    };
    if message.model_text().starts_with(CHECKPOINT_HEADER) {
        return None;
    }
    ToolOutputProjection::from_details(&user.details, message.model_text())
        .is_none()
        .then_some(message)
}

/// A written file is all in the call, so without calls a small window or a refused request would see nothing to save.
const fn counts_calls(context_window: u64, cut: ActiveCut) -> bool {
    crate::context_analyzer::is_small_window(context_window) || matches!(cut, ActiveCut::Refused)
}

/// Characters the messages put into a request, with their tool calls if `calls`.
fn message_chars(messages: impl IntoIterator<Item = Message>, calls: bool) -> usize {
    messages
        .into_iter()
        .map(|message| {
            let calls = calls
                .then(|| message.get_tool_call_blocks())
                .into_iter()
                .flatten()
                .map(|block| match block {
                    mimir_types::ContentBlock::ToolCall {
                        arguments,
                        raw_arguments,
                        ..
                    } => raw_arguments.as_ref().map_or_else(
                        || arguments.to_string().chars().count(),
                        |raw| raw.chars().count(),
                    ),
                    _ => 0,
                })
                .sum::<usize>();
            message.model_text().chars().count() + calls
        })
        .sum()
}

/// Character savings are not a measurement of cache invalidation or billing.
fn checkpoint_reducing(
    candidate_chars: usize,
    current_chars: usize,
    oversized: bool,
    floor_chars: usize,
) -> bool {
    tracing::debug!(target: "mimir_agent", projected_history_chars_saved = current_chars.saturating_sub(candidate_chars), savings_threshold_chars = if current_chars >= OVERSIZED_OBSERVATION_CHARS { floor_chars.max(MIN_CHECKPOINT_SAVINGS_CHARS_BIG) } else { floor_chars }, oversized_dropped_observation = oversized, "checkpoint savings decision");
    if candidate_chars >= current_chars {
        return false;
    }
    if oversized {
        return true;
    }
    let floor = if current_chars >= OVERSIZED_OBSERVATION_CHARS {
        floor_chars.max(MIN_CHECKPOINT_SAVINGS_CHARS_BIG)
    } else {
        floor_chars
    };
    current_chars - candidate_chars >= floor
}

/// One eighth of the window in chars (4 per token), capped at `MIN_CHECKPOINT_SAVINGS_CHARS`.
fn checkpoint_savings_floor(context_window: u64) -> usize {
    let proportional = context_window.saturating_div(2);
    usize::try_from(proportional)
        .unwrap_or(MIN_CHECKPOINT_SAVINGS_CHARS)
        .min(MIN_CHECKPOINT_SAVINGS_CHARS)
}

fn terminal_possible_savings(
    snapshot: &SessionProjectionSnapshot,
    run: &TerminalRun,
    window: u64,
) -> bool {
    let calls = counts_calls(window, ActiveCut::Proactive);
    let retained = message_chars(run.observation_messages.iter().cloned(), calls);
    let current = message_chars(snapshot.model_messages.iter().cloned(), calls);
    let oversized = snapshot.projected_entries.iter().any(|entry| {
        let message = entry.message();
        !run.observation_messages.contains(&message)
            && message.model_text().chars().count() > OVERSIZED_OBSERVATION_CHARS
    });
    checkpoint_reducing(
        retained,
        current,
        oversized,
        checkpoint_savings_floor(window),
    )
}

fn oversized_dropped_entry(entries: &[ProjectedSessionEntry]) -> bool {
    entries
        .iter()
        .any(|entry| entry.message().model_text().chars().count() > OVERSIZED_OBSERVATION_CHARS)
}

impl HistoryProcessor {
    pub(crate) const fn new() -> Self {
        Self {
            preparation: parking_lot::Mutex::new(None),
            #[cfg(test)]
            post_run_gate: parking_lot::Mutex::new(None),
        }
    }

    pub(crate) async fn settle(&self) {
        let task = self.preparation.lock().take();
        if let Some(mut task) = task {
            task.cancellation.cancel();
            let _ = (&mut task.handle).await;
        }
    }

    /// Call after the terminal run is durably recorded.
    pub(crate) async fn prepare_after_run(&self, agent: &Agent) -> Result<()> {
        #[cfg(test)]
        let gate = { self.post_run_gate.lock().take() };
        #[cfg(test)]
        if let Some(gate) = gate {
            let _ = gate.await;
        }
        let Some(memory) = agent.integrations.memory.as_ref() else {
            return Ok(());
        };
        let load_started = Instant::now();
        let snapshot = load_snapshot(memory, agent.session_id()).await?;
        let load = load_started.elapsed();
        if !crate::history_compression::checkpoint_input_pressure(
            projected_prompt_tokens(&snapshot, agent.window()),
            agent.window(),
        ) {
            return Ok(());
        }
        let Some(terminal_run) =
            checkpoint_eligible(&snapshot, SessionCompactionTrigger::Automatic)
        else {
            return Ok(());
        };

        if !terminal_possible_savings(&snapshot, &terminal_run, agent.window().tokens) {
            tracing::debug!(target: "mimir_agent", reason = "insufficient_possible_savings", "checkpoint preparation skipped");
            return Ok(());
        }
        let mut preparation = self.preparation.lock();
        if preparation.is_some() {
            return Ok(());
        }
        let summary = asks_for_summaries(agent).then(|| Arc::clone(&agent.runtime.summary));
        let shutdown = agent.runtime.cancel_token.clone();
        let context_window =
            agent.model_context_window(agent.model.model.as_deref().unwrap_or_default());
        let cancellation = CancellationToken::new();
        let task_cancel = cancellation.clone();
        *preparation = Some(PreparationTask {
            cancellation,
            handle: tokio::spawn(async move {
                let cancellation =
                    CompressionCancellation::new(&task_cancel, &task_cancel, &shutdown);
                prepare_checkpoint(
                    snapshot,
                    load,
                    terminal_run,
                    summary.as_deref(),
                    &cancellation,
                    context_window,
                )
                .await
            }),
        });
        Ok(())
    }

    /// Call before the next input is persisted.
    pub(crate) async fn process_before_run(
        &self,
        agent: &Agent,
        event_tx: &crate::SessionEventEmitter,
        run_cancel: &CancellationToken,
        graceful_cancel: &CancellationToken,
        execution: &ExecutionController,
        prospective_user_message: &Message,
    ) -> Result<()> {
        let Some(memory) = agent.integrations.memory.as_ref() else {
            return Ok(());
        };
        let snapshot = load_snapshot(memory, agent.session_id()).await?;
        let prospective_tokens = crate::context_analyzer::analyze_context(
            None,
            None,
            std::slice::from_ref(prospective_user_message),
            agent.window(),
        )
        .total_tokens;
        if !crate::history_compression::checkpoint_input_pressure(
            projected_prompt_tokens(&snapshot, agent.window()).saturating_add(prospective_tokens),
            agent.window(),
        ) {
            return Ok(());
        }
        let mut cancellation =
            CompressionCancellation::new(run_cancel, graceful_cancel, &agent.runtime.cancel_token);
        if run_cancel.is_cancelled() || agent.runtime.cancel_token.is_cancelled() {
            return Err(MimirError::Cancelled);
        }
        if graceful_cancel.is_cancelled() {
            return Ok(());
        }
        let deadline = match execution.checkpoint_grant() {
            CheckpointAdmission::Unbounded => None,
            CheckpointAdmission::Granted(grant) => Some(grant.deadline),
            CheckpointAdmission::InsufficientTime => return Ok(()),
        };
        cancellation.deadline = deadline;
        let processing = async {
            let preparation =
                self.prepared_checkpoint(agent, SessionCompactionTrigger::Automatic, &cancellation);
            let ready = |prepared: &_| matches!(prepared, PreparedCandidate::Ready(_));
            match announced(event_tx, None, None, &cancellation, ready, preparation).await? {
                PreparedCandidate::Ready(prepared) => {
                    match self
                        .apply(
                            agent,
                            event_tx,
                            *prepared,
                            SessionCompactionTrigger::Automatic,
                            &cancellation,
                            None,
                        )
                        .await
                    {
                        Ok(_) => Ok(()),
                        Err(MimirError::Cancelled)
                            if graceful_cancel.is_cancelled()
                                && !run_cancel.is_cancelled()
                                && !agent.runtime.cancel_token.is_cancelled() =>
                        {
                            Ok(())
                        }
                        Err(error) => Err(error),
                    }
                }
                PreparedCandidate::BelowFloor(reason) => {
                    emit_checkpoint(
                        event_tx,
                        SessionCompactionTrigger::Automatic,
                        HistoryCheckpointPhase::Skipped,
                        Some(reason.to_string()),
                        None,
                        true,
                    );
                    Ok(())
                }
                PreparedCandidate::NotEligible => {
                    emit_checkpoint(
                        event_tx,
                        SessionCompactionTrigger::Automatic,
                        HistoryCheckpointPhase::Skipped,
                        Some("no eligible history".into()),
                        None,
                        true,
                    );
                    Ok(())
                }
            }
        };
        let result = processing.await;
        if matches!(result, Err(MimirError::Cancelled))
            && deadline.is_some_and(|deadline| tokio::time::Instant::now() >= deadline)
        {
            emit_checkpoint(
                event_tx,
                SessionCompactionTrigger::Automatic,
                HistoryCheckpointPhase::Skipped,
                Some("checkpoint reached the hard deadline before the run".into()),
                None,
                true,
            );
            return Ok(());
        }
        result
    }

    /// Call only at a persisted complete tool-round boundary.
    pub(crate) async fn process_active_run(
        &self,
        agent: &Agent,
        context: ActiveCheckpointContext<'_>,
    ) -> Result<crate::HistoryCompressionOutcome> {
        let started = tokio::time::Instant::now();
        let diagnostics = ActiveCheckpointDiagnostics {
            started,
            execution: context.execution,
        };
        let deadline = match context.execution.checkpoint_grant() {
            CheckpointAdmission::Unbounded => None,
            CheckpointAdmission::Granted(grant) => Some(grant.deadline),
            CheckpointAdmission::InsufficientTime => {
                emit_checkpoint(
                    context.event_tx,
                    SessionCompactionTrigger::Automatic,
                    HistoryCheckpointPhase::Skipped,
                    Some(format!(
                        "{}: insufficient time before the hard deadline for a useful checkpoint",
                        context.cause
                    )),
                    Some(&diagnostics),
                    true,
                );
                return Ok(crate::HistoryCompressionOutcome::TimeUnavailable);
            }
        };
        let result = self
            .process_active_run_inner(agent, &context, &diagnostics, deadline)
            .await;
        if matches!(result, Err(MimirError::Cancelled))
            && deadline.is_some_and(|deadline| tokio::time::Instant::now() >= deadline)
        {
            emit_checkpoint(
                context.event_tx,
                SessionCompactionTrigger::Automatic,
                HistoryCheckpointPhase::Skipped,
                Some(format!(
                    "{}: checkpoint reached the hard deadline",
                    context.cause
                )),
                Some(&diagnostics),
                true,
            );
            return Ok(crate::HistoryCompressionOutcome::TimeUnavailable);
        }
        result
    }

    async fn process_active_run_inner(
        &self,
        agent: &Agent,
        context: &ActiveCheckpointContext<'_>,
        diagnostics: &ActiveCheckpointDiagnostics<'_>,
        deadline: Option<tokio::time::Instant>,
    ) -> Result<crate::HistoryCompressionOutcome> {
        let Some(memory) = agent.integrations.memory.as_ref() else {
            return Ok(crate::HistoryCompressionOutcome::NoCompletedHistory);
        };
        let mut cancellation = CompressionCancellation::new(
            context.run_cancel,
            context.graceful_cancel,
            &agent.runtime.cancel_token,
        );
        cancellation.deadline = deadline;
        cancellation.check()?;
        let represented_observation_sequence = agent
            .runtime
            .tools
            .tool_runtime
            .latest_runtime_observation_sequence();
        let preparation = async {
            let load_started = Instant::now();
            let snapshot = load_snapshot(memory, agent.session_id()).await?;
            let load = load_started.elapsed();
            if !snapshot
                .run_lifecycle
                .as_ref()
                .is_some_and(|run| run.status == RunLifecycleStatus::Started)
            {
                return Ok(None);
            }
            prepare_active_checkpoint(
                snapshot,
                asks_for_summaries(agent).then_some(&*agent.runtime.summary),
                &cancellation,
                represented_observation_sequence,
                context.cut,
                agent.model_context_window(agent.model.model.as_deref().unwrap_or_default()),
            )
            .await
            .map(|prepared| {
                prepared.map(|mut prepared| {
                    prepared.timing.load = load;
                    prepared
                })
            })
        };
        let prepared = announced(
            context.event_tx,
            Some(context.cause.to_string()),
            Some(diagnostics),
            &cancellation,
            Option::is_some,
            preparation,
        )
        .await?;
        let Some(prepared) = prepared else {
            emit_checkpoint(
                context.event_tx,
                SessionCompactionTrigger::Automatic,
                HistoryCheckpointPhase::Skipped,
                Some(format!(
                    "{}: no legal reducing complete tool-round cut",
                    context.cause
                )),
                Some(diagnostics),
                true,
            );
            return Ok(crate::HistoryCompressionOutcome::NoCompletedHistory);
        };
        self.apply(
            agent,
            context.event_tx,
            prepared,
            SessionCompactionTrigger::Automatic,
            &cancellation,
            Some(diagnostics),
        )
        .await
    }

    pub(crate) async fn record_measurement(
        agent: &Agent,
        event_tx: &crate::SessionEventEmitter,
        projection: &Arc<SessionProjectionSnapshot>,
        basis: SessionCompactionMeasurementBasis,
        cause: &str,
        request_tokens: (u64, u64),
        execution: Option<&ExecutionController>,
    ) -> Result<Arc<SessionProjectionSnapshot>> {
        let (before_request_tokens, after_request_tokens) = request_tokens;
        let checkpoint = projection.latest_compaction.as_ref().ok_or_else(|| {
            MimirError::Config(
                "Applied checkpoint projection has no checkpoint identity".to_string(),
            )
        })?;
        let checkpoint_id = checkpoint.entry_id.clone();
        let trigger = checkpoint.compaction.trigger;
        let measurement = SessionCompactionMeasurement {
            checkpoint_id: checkpoint_id.clone(),
            basis,
            before_tokens: before_request_tokens,
            after_tokens: after_request_tokens,
        };
        let memory = memory(agent)?;
        let outcome = match memory
            .append_entries_if_revision(
                agent.session_id(),
                &projection.revision(),
                &[SessionAppendItem::CompactionMeasurement(measurement)],
            )
            .await
        {
            Ok(outcome) => outcome,
            Err(error) => {
                tracing::warn!(
                    target: "mimir_agent",
                    session_id = agent.session_id(),
                    checkpoint_id,
                    error = %error,
                    "failed to persist checkpoint token measurement"
                );
                return Ok(Arc::clone(projection));
            }
        };
        if matches!(outcome, SessionRevisionAppendOutcome::Stale { .. }) {
            tracing::warn!(
                target: "mimir_agent",
                session_id = agent.session_id(),
                checkpoint_id,
                "session changed before checkpoint token measurement could be persisted"
            );
            return Ok(Arc::clone(projection));
        }
        let refreshed_projection = match load_snapshot(memory, agent.session_id()).await {
            Ok(projection) => projection,
            Err(error) => {
                tracing::warn!(
                    target: "mimir_agent",
                    session_id = agent.session_id(),
                    checkpoint_id,
                    error = %error,
                    "checkpoint token measurement persisted but refreshed projection could not be loaded"
                );
                Arc::clone(projection)
            }
        };
        if let Some(execution) = execution {
            emit(
                event_tx,
                &SessionEvent::Context(ContextEvent::CheckpointMeasurement(
                    HistoryCheckpointMeasurement {
                        checkpoint_id,
                        basis,
                        trigger,
                        cause: cause.to_string(),
                        before_request_tokens,
                        after_request_tokens,

                        execution: execution.snapshot(),
                    },
                )),
            );
        }
        Ok(refreshed_projection)
    }

    /// Call only while the agent is idle.
    pub(crate) async fn process_manual(
        &self,
        agent: &Agent,
        cancel: &CancellationToken,
    ) -> Result<crate::HistoryCompressionOutcome> {
        let cancellation =
            CompressionCancellation::new(cancel, cancel, &agent.runtime.cancel_token);
        cancellation.check()?;
        let before = load_snapshot(memory(agent)?, agent.session_id()).await?;
        let context_window =
            agent.model_context_window(agent.model.model.as_deref().unwrap_or_default());
        let before_tokens = projected_prompt_tokens(&before, agent.window());
        // `terminal_candidate` returns BelowFloor only for automatic checkpoints; manual compression forces the rewrite.
        let PreparedCandidate::Ready(prepared) = self
            .prepared_checkpoint(agent, SessionCompactionTrigger::Manual, &cancellation)
            .await?
        else {
            return Ok(crate::HistoryCompressionOutcome::NoCompletedHistory);
        };
        let event_tx = agent.event_emitter().new_activity();
        emit_checkpoint(
            &event_tx,
            SessionCompactionTrigger::Manual,
            HistoryCheckpointPhase::Running,
            None,
            None,
            false,
        );
        let outcome = self
            .apply(
                agent,
                &event_tx,
                *prepared,
                SessionCompactionTrigger::Manual,
                &cancellation,
                None,
            )
            .await?;
        let crate::HistoryCompressionOutcome::Applied {
            projection,
            used_prompt_tokens,
        } = outcome
        else {
            return Ok(outcome);
        };
        let projection = Self::record_measurement(
            agent,
            &event_tx,
            &projection,
            SessionCompactionMeasurementBasis::ProjectedMessages,
            "manual projected messages",
            (before_tokens, used_prompt_tokens),
            None,
        )
        .await?;

        let usage = projected_prompt_usage(&projection, agent.window());
        emit(
            &event_tx,
            &SessionEvent::Context(ContextEvent::Projection {
                projection: Arc::clone(&projection),
                usage,
                context_window,
            }),
        );
        Ok(crate::HistoryCompressionOutcome::Applied {
            used_prompt_tokens: projected_prompt_tokens(&projection, agent.window()),
            projection,
        })
    }

    /// The plan travels in the persisted checkpoint message, so it outlives request-local guidance.
    pub(crate) async fn process_plan_handoff(
        &self,
        agent: &Agent,
        accepted_plan: &str,
    ) -> Result<crate::HistoryCompressionOutcome> {
        let trigger = SessionCompactionTrigger::PlanHandoff;
        let snapshot = load_snapshot(memory(agent)?, agent.session_id()).await?;
        let Some(source_boundary) = snapshot
            .projected_entries
            .iter()
            .rev()
            .find(|entry| !matches!(entry, mimir_memory::ProjectedSessionEntry::Compaction(_)))
            .map(|entry| entry.entry_id().to_string())
        else {
            return Ok(crate::HistoryCompressionOutcome::NoCompletedHistory);
        };
        let event_tx = agent.event_emitter().new_activity();
        emit_checkpoint(
            &event_tx,
            trigger,
            HistoryCheckpointPhase::Running,
            None,
            None,
            false,
        );
        let compaction = SessionCompaction {
            trigger,
            source_revision: snapshot.revision(),
            source_boundary,
            usage: mimir_types::Usage::default(),
            messages: vec![Message::user(format!(
                "{PLAN_HANDOFF_NOTE}\n\n<accepted_plan>\n{}\n</accepted_plan>",
                accepted_plan.trim()
            ))],
        };
        let result = Self::commit(agent, &event_tx, compaction, None)
            .await
            .map(|projection| match projection {
                Some(projection) => {
                    finish_applied_checkpoint(agent, &event_tx, trigger, None, projection)
                }
                None => crate::HistoryCompressionOutcome::SessionChanged,
            });
        if let Err(error) = &result {
            emit_checkpoint(
                &event_tx,
                trigger,
                HistoryCheckpointPhase::Failed,
                Some(error.to_string()),
                None,
                true,
            );
        }
        result
    }

    /// Returns `None` and reports a skip when the session changed in a way `compaction` would hide.
    async fn commit(
        agent: &Agent,
        event_tx: &crate::SessionEventEmitter,
        compaction: SessionCompaction,
        diagnostics: Option<&ActiveCheckpointDiagnostics<'_>>,
    ) -> Result<Option<Arc<SessionProjectionSnapshot>>> {
        let trigger = compaction.trigger;
        let outcome = memory(agent)?
            .append_compaction(agent.session_id(), compaction)
            .await
            .map_err(MimirError::from)?;
        if matches!(outcome, SessionRevisionAppendOutcome::Stale { .. }) {
            emit_checkpoint(
                event_tx,
                trigger,
                HistoryCheckpointPhase::Skipped,
                Some("session revision or active leaf changed".to_string()),
                diagnostics,
                true,
            );
            return Ok(None);
        }
        let projection = load_snapshot(memory(agent)?, agent.session_id()).await?;
        agent
            .conversation
            .messages
            .lock()
            .clone_from(&projection.model_messages);
        agent.restore_status_state(&projection.model_messages);
        crate::runner::history::restore_session_projection(agent, &projection).await?;
        Ok(Some(projection))
    }

    async fn prepared_checkpoint(
        &self,
        agent: &Agent,
        trigger: SessionCompactionTrigger,
        cancellation: &CompressionCancellation,
    ) -> Result<PreparedCandidate> {
        let context_window =
            agent.model_context_window(agent.model.model.as_deref().unwrap_or_default());
        let task = self.preparation.lock().take();
        if let Some(mut task) = task {
            let wait_started = std::time::Instant::now();
            let joined = tokio::select! {
                result = &mut task.handle => result,
                () = cancellation.cancelled() => {
                    task.cancellation.cancel();
                            let _ = (&mut task.handle).await;
                    return Err(MimirError::Cancelled);
                }
            };
            tracing::debug!(target: "mimir_agent", preparation_reused = true, foreground_wait_ms = wait_started.elapsed().as_millis(), "checkpoint preparation settled");
            let result = joined
                .map_err(|error| {
                    MimirError::Other(anyhow::anyhow!("history preparation task failed: {error}"))
                })
                .and_then(std::convert::identity);
            match result {
                Ok(mut prepared) => {
                    prepared.timing.background_wait = Some(wait_started.elapsed());
                    let current = load_snapshot(memory(agent)?, agent.session_id()).await?;
                    // The prompt that starts this run is already queued.
                    if prepared.source_revision == current.revision()
                        || memory(agent)?.only_queued_input_since(
                            agent.session_id(),
                            &prepared.source_revision,
                            &current.revision(),
                        )
                    {
                        return Ok(terminal_candidate(
                            prepared,
                            &current,
                            trigger,
                            context_window,
                        ));
                    }
                    tracing::debug!(target: "mimir_agent", reason = "stale_preparation", "rebuilding checkpoint preparation");
                    // Run admission can advance the journal after background preparation, so a fresh checkpoint is built below.
                }
                Err(MimirError::Cancelled) => return Err(MimirError::Cancelled),
                Err(_) if trigger == SessionCompactionTrigger::Automatic => {
                    return Ok(PreparedCandidate::NotEligible);
                }
                Err(error) => return Err(error),
            }
        }

        cancellation.check()?;
        let load_started = Instant::now();
        let snapshot = load_snapshot(memory(agent)?, agent.session_id()).await?;
        let load = load_started.elapsed();
        cancellation.check()?;
        let Some(terminal_run) = checkpoint_eligible(&snapshot, trigger) else {
            tracing::debug!(target: "mimir_agent", reason = "no_eligible_history", "checkpoint preparation skipped");
            return Ok(PreparedCandidate::NotEligible);
        };
        if trigger == SessionCompactionTrigger::Automatic
            && !terminal_possible_savings(&snapshot, &terminal_run, agent.window().tokens)
        {
            tracing::debug!(target: "mimir_agent", reason = "insufficient_possible_savings", "checkpoint preparation skipped");
            return Ok(PreparedCandidate::BelowFloor(
                "insufficient possible savings",
            ));
        }
        let current = Arc::clone(&snapshot);
        let wait_started = std::time::Instant::now();
        let prepared = prepare_checkpoint(
            snapshot,
            load,
            terminal_run,
            (trigger == SessionCompactionTrigger::Manual || asks_for_summaries(agent))
                .then_some(&*agent.runtime.summary),
            cancellation,
            context_window,
        )
        .await?;
        tracing::debug!(target: "mimir_agent", preparation_reused = false, foreground_wait_ms = wait_started.elapsed().as_millis(), "checkpoint preparation completed");
        Ok(terminal_candidate(
            prepared,
            &current,
            trigger,
            context_window,
        ))
    }

    async fn apply(
        &self,
        agent: &Agent,
        event_tx: &crate::SessionEventEmitter,
        prepared: PreparedCheckpoint,
        trigger: SessionCompactionTrigger,
        cancellation: &CompressionCancellation,
        diagnostics: Option<&ActiveCheckpointDiagnostics<'_>>,
    ) -> Result<crate::HistoryCompressionOutcome> {
        let PreparedCheckpoint {
            source_revision,
            source_boundary,
            observation_messages,
            facts,
            usage,
            kind,
            represented_observation_sequence,
            status,
            timing,
        } = prepared;
        let apply_started = Instant::now();
        let result: Result<crate::HistoryCompressionOutcome> = async {
            cancellation.check()?;
            let mut messages = vec![Message::user_with_details(
                facts.render_for(trigger, kind),
                facts.message_details(trigger, status.as_ref()),
            )];
            if trigger == SessionCompactionTrigger::Automatic {
                messages.extend(observation_messages);
            }
            let compaction = SessionCompaction {
                trigger,
                source_revision,
                source_boundary,
                usage,
                messages,
            };

            cancellation.check()?;

            let Some(projection) = Self::commit(agent, event_tx, compaction, diagnostics).await?
            else {
                return Ok(crate::HistoryCompressionOutcome::SessionChanged);
            };
            if let Some(sequence) = represented_observation_sequence {
                agent
                    .runtime
                    .tools
                    .tool_runtime
                    .clear_runtime_observations_through(sequence);
            }
            Ok(finish_applied_checkpoint(
                agent,
                event_tx,
                trigger,
                diagnostics,
                projection,
            ))
        }
        .await;
        timing.log(agent, trigger, kind, &result, apply_started.elapsed());
        if let Err(error) = &result {
            emit_checkpoint(
                event_tx,
                trigger,
                HistoryCheckpointPhase::Failed,
                Some(error.to_string()),
                diagnostics,
                true,
            );
        }
        result
    }
}

const PLAN_HANDOFF_NOTE: &str = "The earlier conversation was cleared so the accepted plan below can be implemented in a fresh context.";

fn finish_applied_checkpoint(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    trigger: SessionCompactionTrigger,
    diagnostics: Option<&ActiveCheckpointDiagnostics<'_>>,
    projection: Arc<SessionProjectionSnapshot>,
) -> crate::HistoryCompressionOutcome {
    let duration_ms = diagnostics.map(|diagnostics| {
        u64::try_from(diagnostics.started.elapsed().as_millis()).unwrap_or(u64::MAX)
    });
    let checkpoint_id = projection
        .latest_compaction
        .as_ref()
        .map(|checkpoint| checkpoint.entry_id.clone());
    emit(
        event_tx,
        &SessionEvent::Context(ContextEvent::Checkpoint(HistoryCheckpointEvent {
            checkpoint_id,
            trigger,
            phase: HistoryCheckpointPhase::Applied,
            reason: None,
            duration_ms,
            execution: diagnostics.map(|value| value.execution.snapshot()),
        })),
    );
    let context_window =
        agent.model_context_window(agent.model.model.as_deref().unwrap_or_default());
    let usage = projected_prompt_usage(&projection, agent.window());
    emit(
        event_tx,
        &SessionEvent::Context(ContextEvent::Projection {
            projection: Arc::clone(&projection),
            usage,
            context_window,
        }),
    );

    crate::HistoryCompressionOutcome::Applied {
        projection,
        used_prompt_tokens: usage.used_prompt_tokens,
    }
}

fn projected_prompt_usage(
    snapshot: &SessionProjectionSnapshot,
    context_window: crate::context_analyzer::ContextWindow,
) -> crate::context_analyzer::PromptTokenUsage {
    crate::context_analyzer::reconcile_projected_prompt_tokens(
        &snapshot.model_messages,
        context_window,
    )
}

fn projected_prompt_tokens(
    snapshot: &SessionProjectionSnapshot,
    context_window: crate::context_analyzer::ContextWindow,
) -> u64 {
    projected_prompt_usage(snapshot, context_window).used_prompt_tokens
}

fn checkpoint_eligible(
    snapshot: &SessionProjectionSnapshot,
    trigger: SessionCompactionTrigger,
) -> Option<TerminalRun> {
    let terminal_run = snapshot.latest_terminal_run.clone()?;
    let latest_checkpoint = snapshot
        .latest_compaction
        .as_ref()
        .map(|entry| &entry.compaction);
    match latest_checkpoint {
        Some(checkpoint)
            if checkpoint.source_boundary == terminal_run.source_boundary
                && (trigger == SessionCompactionTrigger::Automatic
                    || checkpoint.trigger == SessionCompactionTrigger::Manual) =>
        {
            None
        }
        _ => Some(terminal_run),
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct CheckpointFacts {
    tasks: Vec<TaskFact>,

    issue_updates: Vec<String>,
    commands: Vec<CommandFact>,
    viewed_code: Vec<ViewedCodeFact>,
    changes: Vec<ChangeFact>,
    artifacts: Vec<crate::RawOutputArtifact>,
    subagents: Vec<SubagentFact>,
    subagent_entry_boundary: Option<String>,
    subagent_command_boundary: Option<String>,
    tool_outcomes: Vec<ToolOutcomeFact>,
    conversation_summary: Option<String>,
    narrative_carried_forward: bool,
    discoveries: Vec<String>,
    /// A large window shows the code of all viewed files or, if too many, of none, to leave room for the next. A small one shows the newest that fit.
    views_whole_or_none: bool,
    /// Divides section and outcome budgets to fit a small window; 0 and 1 keep the full budgets.
    budget_divisor: usize,
    /// Further divides the commands, viewed code, artifacts and tool results sections; 0 and 1 keep them.
    shrink: usize,
    /// Never recovered from an earlier checkpoint: each one chooses lines from the saved originals.
    evidence: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct TaskFact {
    request: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    follow_ups: Vec<FollowUpFact>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    outcome: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct FollowUpFact {
    prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    response: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct CommandFact {
    command: String,
    count: usize,
    exit_code: Option<i32>,
    timed_out: bool,
    outcome: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    failures: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct ViewedCodeFact {
    path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    start_line: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    end_line: Option<u64>,
    lines: u64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    content: String,
    /// The file was edited or written after this view; its code is not kept.
    #[serde(default, skip_serializing_if = "is_false")]
    changed_since_viewed: bool,
}

impl ViewedCodeFact {
    /// A view without a line range showed no rows, and is superseded by any later view.
    fn overlaps(&self, other: &Self) -> bool {
        self.path == other.path
            && match (
                self.start_line,
                self.end_line,
                other.start_line,
                other.end_line,
            ) {
                (Some(start), Some(end), Some(other_start), Some(other_end)) => {
                    start <= other_end && other_start <= end
                }
                _ => true,
            }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct ChangeFact {
    path: String,
    status: String,
    additions: Option<u64>,
    deletions: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct SubagentFact {
    agent_id: String,
    agent: String,
    description: String,
    status: SubagentRunStatus,
    #[serde(default, skip_serializing_if = "is_false")]
    continued: bool,
    result_preview: String,
    result_truncated: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    changed_files: Vec<String>,
    #[serde(default, skip_serializing_if = "is_zero")]
    omitted_changed_files: usize,
    /// Terminal runs with the same agent name collapse into one folded row with their combined count.
    #[serde(default = "default_subagent_count", skip_serializing_if = "is_one")]
    count: usize,
    #[serde(default, skip_serializing_if = "is_false")]
    folded: bool,
}

impl SubagentFact {
    fn from_run(run: &SubagentRunPresentation) -> Self {
        Self {
            agent_id: bounded(&run.agent_id, FIELD_CHARS),
            agent: bounded(&run.agent, FIELD_CHARS),
            description: bounded(&run.description, FIELD_CHARS),
            status: run.status,

            continued: run.continued,
            result_preview: String::new(),
            result_truncated: false,
            changed_files: Vec::new(),
            omitted_changed_files: 0,
            count: 1,
            folded: false,
        }
    }

    fn from_completion(completion: &mimir_types::PromptCommandSubagentCompletion) -> Self {
        Self {
            agent_id: bounded(completion.agent_id(), FIELD_CHARS),
            agent: bounded(completion.agent(), FIELD_CHARS),
            description: bounded(completion.description(), FIELD_CHARS),
            status: completion.status(),
            continued: completion.run.continued,
            result_preview: bounded(
                &sanitize_factual_text(completion.result_preview()),
                FIELD_CHARS,
            ),
            result_truncated: completion.result_truncated(),
            changed_files: completion
                .changed_files()
                .iter()
                .map(|path| bounded(path, FIELD_CHARS))
                .collect(),
            omitted_changed_files: completion.omitted_changed_files(),
            count: 1,
            folded: false,
        }
    }

    fn folded(fact: &Self) -> Self {
        Self {
            agent_id: String::new(),
            agent: fact.agent.clone(),
            description: String::new(),
            status: fact.status,
            continued: false,
            result_preview: bounded(&fact.result_preview, 256),
            result_truncated: fact.result_truncated || fact.result_preview.chars().count() > 256,
            changed_files: Vec::new(),
            omitted_changed_files: 0,
            count: fact.count,
            folded: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct ToolOutcomeFact {
    tool: String,
    failed: bool,
    outcome: String,
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "Serde skip predicates require a borrowed field"
)]
fn is_zero(value: &usize) -> bool {
    *value == 0
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "Serde skip predicates require a borrowed field"
)]
fn is_one(value: &usize) -> bool {
    *value == 1
}

const fn default_subagent_count() -> usize {
    1
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "Serde skip predicates require a borrowed field"
)]
const fn is_false(value: &bool) -> bool {
    !*value
}

struct CheckpointToolEvent<'a> {
    label: &'a str,
    text: String,
    retention: crate::ToolRetentionFacts,
    raw_artifact: Option<crate::RawOutputArtifact>,
}

impl<'a> CheckpointToolEvent<'a> {
    fn new(label: &'a str, projection: ToolOutputProjection) -> Self {
        let ToolOutputProjection {
            model_text,
            raw_artifact,
            retention,
            ..
        } = projection;
        Self {
            label,
            text: model_text,
            retention,
            raw_artifact,
        }
    }
}

enum CheckpointFactEvent<'a> {
    User(&'a Message),
    Assistant(&'a Message),
    Tool(Box<CheckpointToolEvent<'a>>),
}

impl<'a> CheckpointFactEvent<'a> {
    fn from_entry(entry: &'a ProjectedSessionEntry) -> Option<Self> {
        let message = match entry {
            ProjectedSessionEntry::Message(message)
            | ProjectedSessionEntry::BranchSummary(message)
            | ProjectedSessionEntry::Compaction(message) => &message.message,
        };
        match message {
            Message::User(user) => {
                let model_text = message.model_text();
                let text = sanitize_factual_text(&model_text);
                match ToolOutputProjection::from_details(&user.details, text) {
                    Some(projection) => Some(Self::Tool(Box::new(CheckpointToolEvent::new(
                        mimir_tools::tool_names::SHELL,
                        projection,
                    )))),
                    None => Some(Self::User(message)),
                }
            }
            Message::Assistant(_) => Some(Self::Assistant(message)),
            Message::ToolResult(result) => {
                let text = sanitize_factual_text(&result.display_content_text());
                let label = result
                    .presentation
                    .as_ref()
                    .and_then(|presentation| presentation.summary.as_deref())
                    .filter(|summary| !summary.trim().is_empty())
                    .unwrap_or(&result.tool_name);
                let projection = ToolOutputProjection::from_details(&result.details, text)?;
                Some(Self::Tool(Box::new(CheckpointToolEvent::new(
                    label, projection,
                ))))
            }
            Message::System(_) => None,
        }
    }
}

impl CheckpointFacts {
    fn message_details(
        &self,
        trigger: SessionCompactionTrigger,
        status: Option<&mimir_tools::status_update::StatusSnapshot>,
    ) -> serde_json::Value {
        let mut details = crate::runner::tool_output::checkpoint_artifact_details(&self.artifacts);
        details["history_checkpoint"] = serde_json::Value::Bool(true);
        details[mimir_tools::status_update::STATUS_SNAPSHOT_DETAILS_KEY] =
            serde_json::json!(status);
        details["subagent_ingestion_boundary"] = serde_json::json!({
            "entry": self.subagent_entry_boundary,
            "command": self.subagent_command_boundary,
        });
        details[CHECKPOINT_ISSUE_UPDATES_KEY] = serde_json::json!(self.issue_updates(trigger));
        details
    }

    fn issue_updates(&self, trigger: SessionCompactionTrigger) -> Vec<String> {
        if !self.issue_updates.is_empty() {
            return crate::history_compression::bounded_issue_updates(self.issue_updates.clone());
        }
        crate::history_compression::bounded_issue_updates(
            selected_tasks(&self.tasks, trigger)
                .into_iter()
                .flat_map(|task| {
                    std::iter::once(task.request).chain(
                        task.follow_ups
                            .into_iter()
                            .map(|follow_up| follow_up.prompt),
                    )
                }),
        )
    }

    async fn from_snapshot<'a>(
        snapshot: &SessionProjectionSnapshot,
        summary: impl Into<Option<&'a SummaryRuntime>>,
        cancellation: &CompressionCancellation,
    ) -> Result<(Self, Usage, CheckpointTiming)> {
        let summary = summary.into();
        let (mut facts, raw_entries) = recover_checkpoint(&snapshot.projected_entries);
        // An active checkpoint kept the turns after its cut verbatim, so its facts lack them. Its tool rounds are quoted anew.
        let carried = snapshot.projected_entries.len() - raw_entries.len();
        let turns = snapshot.projected_entries[..carried]
            .iter()
            .filter(|entry| {
                is_turn_text(entry) && entry.message().get_tool_call_blocks().is_empty()
            })
            .chain(raw_entries)
            .cloned()
            .collect::<Vec<_>>();
        let raw_entries = turns.as_slice();
        let (mut usage, summary_jobs) = facts
            .ingest_messages(raw_entries, summary, cancellation)
            .await?;
        let (conversation_usage, final_summary) = facts
            .roll_conversation_summary(raw_entries, summary, cancellation)
            .await?;
        usage.merge(&conversation_usage);
        facts.ingest_subagents(snapshot);
        facts.limit();
        let timing = CheckpointTiming {
            summary_jobs,
            final_summary,
            ..CheckpointTiming::default()
        };
        Ok((facts, usage, timing))
    }

    /// On failure, timeout or an invalid answer the previous narrative is kept as historical. Also returns how long a summary call took.
    async fn roll_conversation_summary<'a>(
        &mut self,
        dropped: &[ProjectedSessionEntry],
        summary: impl Into<Option<&'a SummaryRuntime>>,
        cancellation: &CompressionCancellation,
    ) -> Result<(Usage, Option<Duration>)> {
        let summary = summary.into();
        let turns: Vec<String> = dropped.iter().filter_map(dropped_turn_text).collect();
        // The deterministic task facts already capture trivially small deltas verbatim.
        let Some(summary) = summary.filter(|_| !short_turn_delta(&turns)) else {
            self.narrative_carried_forward |=
                self.conversation_summary.is_some() && !turns.is_empty();
            return Ok((Usage::default(), None));
        };
        cancellation.check()?;
        let prior = format!(
            "{}\nPrevious discoveries:\n{}\nObserved deterministic facts (newer facts take precedence):\n{}",
            self.conversation_summary.as_deref().unwrap_or_default(),
            self.discoveries.join("\n"),
            bounded(
                // The summarizer reads tasks chronologically; only the working model needs the current task last.
                &self.render_with(
                    SessionCompactionTrigger::Automatic,
                    CheckpointKind::Active,
                    false
                ),
                6000
            )
        );
        self.narrative_carried_forward = true;
        let started = Instant::now();
        let budget = summary.input_char_budget(
            TOOL_SUMMARY_MAX_TOKENS,
            &format!("{prior}\n{}", turns.join("\n")),
        );
        let input = conversation_summary_input(Some(&prior), &turns, budget);
        let request = CompletionRequest {
            model: String::new(),
            messages: vec![Message::user(input)],
            instructions: mimir_provider::CompletionInstructions {
                stable: Some(CONVERSATION_SUMMARY_SYSTEM_PROMPT.to_string()),
                request_local: None,
            },
            tools: Vec::new(),
            max_tokens: TOOL_SUMMARY_MAX_TOKENS,
            temperature: Some(0.0),
            stop_sequences: Vec::new(),
            options: ProviderOptions::default(),
        };
        let completion = summary
            .complete_with_timeout(request, TOOL_SUMMARY_TIMEOUT, cancellation.cancelled())
            .await;
        let call = started.elapsed();
        let usage = match completion {
            crate::summary_runtime::TimedSummaryCompletion::Completed(completion) => {
                summary
                    .record_usage(mimir_memory::UsageSource::Compaction, &completion.usage)
                    .await?;
                let (conversation_summary, discoveries) =
                    parse_conversation_summary_output(&completion.message.display_text());
                let valid = conversation_summary.is_some()
                    && matches!(
                        completion.stop_reason,
                        mimir_types::StopReason::EndTurn | mimir_types::StopReason::StopSequence
                    );
                tracing::debug!(target: "mimir_agent", outcome = if valid { "completed" } else { "empty_invalid_or_exhausted" }, elapsed_ms = started.elapsed().as_millis(), model = summary.model(), provider = summary.provider_name(), usage = ?completion.usage, "rolling summary completed");
                if valid {
                    self.conversation_summary = conversation_summary;
                    if let Some(discoveries) = discoveries {
                        self.discoveries = discoveries;
                    }
                    self.narrative_carried_forward = false;
                }
                completion.usage
            }
            crate::summary_runtime::TimedSummaryCompletion::Failed(failure) => {
                tracing::debug!(target: "mimir_agent", outcome = "failed", elapsed_ms = started.elapsed().as_millis(), model = summary.model(), error = %failure.error, usage = ?failure.usage, "rolling summary carried forward");
                match failure.usage {
                    Some(usage) => {
                        summary
                            .record_usage(mimir_memory::UsageSource::Compaction, &usage)
                            .await?;
                        usage
                    }
                    None => Usage::default(),
                }
            }
            crate::summary_runtime::TimedSummaryCompletion::TimedOut(usage) => {
                tracing::debug!(target: "mimir_agent", outcome = "timeout", elapsed_ms = started.elapsed().as_millis(), model = summary.model(), usage = ?usage, "rolling summary carried forward");
                match usage {
                    Some(usage) => {
                        summary
                            .record_usage(mimir_memory::UsageSource::Compaction, &usage)
                            .await?;
                        usage
                    }
                    None => Usage::default(),
                }
            }
        };
        cancellation.check()?;
        Ok((usage, Some(call)))
    }

    async fn ingest_messages<'a>(
        &mut self,
        entries: &[ProjectedSessionEntry],
        summary: impl Into<Option<&'a SummaryRuntime>>,
        cancellation: &CompressionCancellation,
    ) -> Result<(Usage, SummaryJobTiming)> {
        let summary = summary.into();
        let events = entries
            .iter()
            .filter_map(CheckpointFactEvent::from_entry)
            .collect::<Vec<_>>();
        let jobs = events
            .iter()
            .filter_map(|event| match event {
                CheckpointFactEvent::Tool(tool) => {
                    Some((tool.text.as_str(), summary_eligible(&tool.retention)))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        let started = Instant::now();
        let count = jobs.iter().filter(|(_, eligible)| *eligible).count();
        let (summaries, slowest) =
            summarize_jobs(summary, jobs, TOOL_SUMMARY_TIMEOUT, cancellation).await?;
        let timing = SummaryJobTiming {
            count,
            slowest,
            wall: started.elapsed(),
        };
        let mut usage = Usage::default();
        let mut summaries = summaries.into_iter().map(|(summary, call_usage)| {
            usage.merge(&call_usage);
            summary
        });

        for event in events {
            match event {
                CheckpointFactEvent::User(message) => {
                    if !message.display_text().trim().is_empty() {
                        self.ingest_user(&message.model_text());
                    }
                }
                CheckpointFactEvent::Assistant(message) => {
                    self.ingest_assistant(&message.display_text());
                }
                CheckpointFactEvent::Tool(tool) => self.ingest_tool(
                    tool.label,
                    &tool.text,
                    &tool.retention,
                    tool.raw_artifact.as_ref(),
                    summaries.next().flatten().as_deref(),
                ),
            }
        }
        cancellation.check()?;
        Ok((usage, timing))
    }

    fn quote_originals(
        &mut self,
        snapshot: &SessionProjectionSnapshot,
        kept: &[Message],
        context_window: u64,
    ) {
        let requests = self
            .tasks
            .iter()
            .flat_map(|task| {
                std::iter::once(&task.request)
                    .chain(task.follow_ups.iter().map(|follow_up| &follow_up.prompt))
            })
            .cloned()
            .collect::<Vec<_>>();
        self.evidence = super::evidence::render_evidence(
            &snapshot.display_items,
            kept,
            &requests,
            context_window,
        );
    }

    fn budget(&self, chars: usize) -> usize {
        chars / self.budget_divisor.max(1)
    }

    /// Characters for what the user wrote, about a fifth of a small window: unlike a file, it cannot be read again.
    fn request_room(&self) -> usize {
        let window = usize::try_from(FULL_CHECKPOINT_WINDOW).unwrap_or(usize::MAX)
            / self.budget_divisor.max(1).saturating_add(1);
        (window / 4 * 3)
            .min(TASK_SECTION_CHARS)
            .max(self.budget(TASK_SECTION_CHARS))
    }

    fn shrunk(&self, chars: usize) -> usize {
        self.budget(chars) / self.shrink.max(1)
    }

    /// Room for the list of what was done: some rows always stay, or the model starts over with the first file.
    fn listed(&self, chars: usize) -> usize {
        if self.evidence.is_empty() {
            self.shrunk(chars).max(self.budget(chars).min(LISTED_CHARS))
        } else {
            self.shrunk(chars)
        }
    }

    fn outcome(&self, response: &str) -> String {
        bounded(&one_line(response), self.budget(TOOL_RESULT_CHARS))
    }

    fn merge_retained_follow_ups(&mut self, retained: &[RetainedFollowUp]) {
        let Some(task) = self.tasks.last_mut() else {
            return;
        };
        task.follow_ups
            .extend(retained.iter().map(|retained| retained.fact.clone()));
    }

    fn ingest_user(&mut self, text: &str) {
        if text.starts_with(CHECKPOINT_HEADER) {
            return;
        }
        match semantic_user_turn(text) {
            SemanticUserTurn::Request(request) if !request.is_empty() => {
                if !self.issue_updates.is_empty() {
                    self.issue_updates.push(request.clone());
                }
                self.tasks.push(TaskFact {
                    request,
                    follow_ups: Vec::new(),
                    outcome: None,
                });
            }
            SemanticUserTurn::FollowUp(prompt) if !prompt.is_empty() => {
                if !self.issue_updates.is_empty() {
                    self.issue_updates.push(prompt.clone());
                }
                if let Some(task) = self.tasks.last_mut() {
                    task.follow_ups.push(FollowUpFact {
                        prompt,
                        response: None,
                    });
                } else {
                    self.tasks.push(TaskFact {
                        request: prompt,
                        follow_ups: Vec::new(),
                        outcome: None,
                    });
                }
            }
            SemanticUserTurn::Request(_) | SemanticUserTurn::FollowUp(_) => {}
        }
    }

    fn ingest_assistant(&mut self, text: &str) {
        let text = text.trim();
        if text.is_empty() {
            return;
        }
        let text = bounded(&sanitize_factual_text(text), TASK_CHARS);
        let Some(task) = self.tasks.last_mut() else {
            return;
        };
        if let Some(follow_up) = task
            .follow_ups
            .iter_mut()
            .rev()
            .find(|follow_up| follow_up.response.is_none())
        {
            follow_up.response = Some(text);
        } else {
            task.outcome = Some(text);
        }
    }

    fn ingest_tool(
        &mut self,
        name: &str,
        text: &str,
        retention: &crate::ToolRetentionFacts,
        raw_artifact: Option<&crate::RawOutputArtifact>,
        summary: Option<&str>,
    ) {
        if let Some(shell) = retention.shell.as_ref() {
            let command = normalize_command(&shell.command);
            if !command.is_empty() {
                self.merge_command(CommandFact {
                    command: bounded(&command, COMMAND_CHARS),
                    count: 1,
                    exit_code: shell.exit_code,
                    timed_out: shell.timed_out,
                    outcome: summary.map_or_else(|| self.outcome(text), ToOwned::to_owned),
                    failures: retention
                        .failure
                        .critical_lines
                        .iter()
                        .take(10)
                        .map(|line| bounded(&sanitize_factual_text(line), 250))
                        .collect(),
                });
            }
        }
        for read in &retention.source_reads {
            let lines = viewed_line_count(read.start_line, read.end_line, read.total_lines);
            self.merge_viewed(ViewedCodeFact {
                path: bounded(&read.path, FIELD_CHARS),
                start_line: read.start_line,
                end_line: read.end_line,
                lines,
                content: read_content(text, &read.path),
                changed_since_viewed: false,
            });
        }
        for change in &retention.file_changes {
            let path = bounded(&change.path, FIELD_CHARS);
            for viewed in self
                .viewed_code
                .iter_mut()
                .filter(|viewed| viewed.path == path)
            {
                viewed.content.clear();
                viewed.changed_since_viewed = true;
            }
            self.merge_change(ChangeFact {
                path,
                status: format!("{:?}", change.status),
                additions: change.additions,
                deletions: change.deletions,
            });
        }
        if let Some(artifact) = raw_artifact
            && !self
                .artifacts
                .iter()
                .any(|existing| existing.path == artifact.path)
        {
            self.artifacts.push(artifact.clone());
        }
        if retention.shell.is_none()
            && retention.file_changes.is_empty()
            && retention.source_reads.is_empty()
        {
            self.tool_outcomes.push(ToolOutcomeFact {
                tool: bounded(name, COMMAND_CHARS),
                failed: retention.failure.is_error,
                outcome: summary.map_or_else(|| self.outcome(text), ToOwned::to_owned),
            });
        }
    }

    fn ingest_subagents(&mut self, snapshot: &SessionProjectionSnapshot) {
        let start = self
            .subagent_entry_boundary
            .as_ref()
            .and_then(|id| {
                snapshot
                    .projected_entries
                    .iter()
                    .position(|entry| entry.entry_id() == id)
            })
            .map_or(0, |index| index + 1);
        for fact in snapshot.projected_entries[start..]
            .iter()
            .filter_map(|entry| {
                let Message::ToolResult(result) = entry.message() else {
                    return None;
                };
                let run = result.presentation.as_ref()?.subagent.as_ref()?;
                if result.tool_name == "agent" && run.background && !run.status.is_terminal() {
                    return Some(SubagentFact::from_run(run));
                }
                if !run.status.is_terminal()
                    || !matches!(result.tool_name.as_str(), "agent" | "get_subagent_result")
                {
                    return None;
                }
                let result_preview = sanitize_factual_text(&result.display_content_text());
                let result_truncated = result_preview.chars().count() > FIELD_CHARS;
                let mut fact = SubagentFact::from_run(run);
                fact.result_preview = bounded(&result_preview, FIELD_CHARS);
                fact.result_truncated = result_truncated;

                Some(fact)
            })
        {
            self.upsert_subagent(fact);
        }

        self.subagent_entry_boundary = snapshot
            .projected_entries
            .last()
            .map(|entry| entry.entry_id().to_string());
        let start = self
            .subagent_command_boundary
            .as_ref()
            .and_then(|id| {
                snapshot
                    .prompt_commands
                    .iter()
                    .position(|command| &command.command_id == id)
            })
            .map_or(0, |index| index + 1);
        for completion in snapshot.prompt_commands[start..]
            .iter()
            .flat_map(|command| &command.subagent_completions)
        {
            let fact = SubagentFact::from_completion(completion);
            self.upsert_subagent(fact);
        }
        self.subagent_command_boundary = snapshot
            .prompt_commands
            .last()
            .map(|command| command.command_id.clone());
    }

    fn upsert_subagent(&mut self, incoming: SubagentFact) {
        if let Some(index) = self
            .subagents
            .iter()
            .position(|existing| existing.agent_id == incoming.agent_id)
        {
            self.subagents.remove(index);
        }
        self.subagents.push(incoming);
    }

    fn merge_command(&mut self, mut incoming: CommandFact) {
        if let Some(index) = self
            .commands
            .iter()
            .position(|old| old.command == incoming.command)
        {
            let old = self.commands.remove(index);
            incoming.count = incoming.count.saturating_add(old.count);
        }
        self.commands.push(incoming);
    }

    fn merge_viewed(&mut self, incoming: ViewedCodeFact) {
        self.viewed_code.retain(|old| !old.overlaps(&incoming));
        self.viewed_code.push(incoming);
    }

    fn merge_change(&mut self, incoming: ChangeFact) {
        if let Some(index) = self
            .changes
            .iter()
            .position(|old| old.path == incoming.path)
        {
            self.changes.remove(index);
        }
        self.changes.push(incoming);
    }

    fn limit(&mut self) {
        retain_tail(&mut self.commands, COMMANDS);
        retain_tail(&mut self.viewed_code, VIEWED_RANGES);
        retain_tail(&mut self.changes, CHANGE_BLOCKS);
        retain_tail(&mut self.artifacts, ARTIFACTS);
        self.limit_subagents();
        retain_tail(&mut self.tool_outcomes, TOOL_RESULTS);
    }

    fn limit_subagents(&mut self) {
        let (mut active, terminal): (Vec<_>, Vec<_>) = std::mem::take(&mut self.subagents)
            .into_iter()
            .partition(|fact| !fact.status.is_terminal());
        let (mut folded, terminal): (Vec<_>, Vec<_>) =
            terminal.into_iter().partition(|fact| fact.folded);
        let remaining = SUBAGENTS.saturating_sub(active.len());
        let terminal_start = terminal.len().saturating_sub(remaining);
        folded.extend_from_slice(&terminal[..terminal_start]);
        let mut folded = fold_terminal_subagents(&folded);
        let dropped = folded.len().saturating_sub(SUBAGENT_NAMES);
        folded.drain(..dropped);
        active.extend(terminal.into_iter().skip(terminal_start));
        active.extend(folded);
        self.subagents = active;
    }

    #[cfg(test)]
    fn render(&self, trigger: SessionCompactionTrigger) -> String {
        self.render_for(trigger, CheckpointKind::Completed)
    }

    fn render_for(&self, trigger: SessionCompactionTrigger, kind: CheckpointKind) -> String {
        self.render_with(trigger, kind, kind == CheckpointKind::Active)
    }

    /// `current_task_last` puts the newest task right before the retained recent tool rounds.
    fn render_with(
        &self,
        trigger: SessionCompactionTrigger,
        kind: CheckpointKind,
        current_task_last: bool,
    ) -> String {
        let mut output = String::from(CHECKPOINT_HEADER);
        match kind {
            CheckpointKind::Completed => output.push_str("\nDeterministic facts from completed tasks. Continue from them without treating this as a new user request.\n"),
            CheckpointKind::Stopped => output.push_str("\nDeterministic facts from earlier tasks; the latest run stopped before it finished. Continue from them without treating this as a new user request.\n"),
            CheckpointKind::Active => output.push_str("\nDeterministic facts checkpointed during the active task. Continue the same task from these facts and the retained recent tool rounds.\n"),
        }
        let tasks = selected_tasks(&self.tasks, trigger);
        let current_chars = self
            .request_room()
            .clamp(TASK_RECORD_CHARS, CURRENT_TASK_CHARS);
        let (older, newest) = match tasks.split_last() {
            Some((newest, older)) => (
                older,
                serde_json::to_string(&bounded_task_record(newest, Some(current_chars))).ok(),
            ),
            None => (tasks.as_slice(), None),
        };
        let budget = self.budget(TASK_SECTION_CHARS);
        let current = if current_task_last {
            push_task_section(&mut output, older, None, budget, self.request_room());
            newest
        } else {
            push_task_section(&mut output, older, newest, budget, self.request_room());
            None
        };
        push_json_section(
            &mut output,
            "COMMANDS AND RESULTS",
            self.commands.iter(),
            self.listed(COMMAND_SECTION_CHARS),
        );
        let mut viewed = self.viewed_code.clone();
        // The newest views keep their code while it fits; the others keep their path and range.
        let mut lines = VIEWED_LINES
            / u64::try_from(
                self.budget_divisor
                    .max(1)
                    .saturating_mul(self.shrink.max(1)),
            )
            .unwrap_or(1);
        let encoded = |read: &ViewedCodeFact| {
            serde_json::to_string(read).map_or(usize::MAX, |line| line.chars().count() + 1)
        };
        let contents = viewed
            .iter_mut()
            .map(|read| std::mem::take(&mut read.content))
            .collect::<Vec<_>>();
        let bare = viewed.iter().map(encoded).sum::<usize>();
        let mut chars = self.shrunk(VIEWED_CHARS).saturating_sub(bare);
        let content = |content: &String| content.chars().count();
        if self.views_whole_or_none
            && (viewed.iter().map(|read| read.lines).sum::<u64>() > lines
                || contents.iter().map(content).sum::<usize>() > self.shrunk(VIEWED_CHARS))
        {
            chars = 0;
        }
        for (read, content) in viewed.iter_mut().zip(contents).rev() {
            let bare = encoded(read);
            read.content = content;
            let extra = encoded(read).saturating_sub(bare);
            if read.lines <= lines && extra <= chars {
                lines -= read.lines;
                chars -= extra;
            } else {
                read.content.clear();
            }
        }
        push_json_section(
            &mut output,
            "VIEWED CODE",
            viewed.iter(),
            self.listed(VIEWED_SECTION_CHARS),
        );
        push_json_section(
            &mut output,
            "CHANGES",
            self.changes.iter(),
            self.budget(CHANGE_SECTION_CHARS),
        );
        push_json_section(
            &mut output,
            "RAW ARTIFACTS",
            self.artifacts.iter(),
            self.shrunk(ARTIFACT_SECTION_CHARS),
        );
        push_subagent_section(&mut output, &self.subagents);
        push_json_section(
            &mut output,
            "TOOL RESULTS",
            self.tool_outcomes.iter(),
            self.shrunk(TOOL_SECTION_CHARS),
        );
        if self.narrative_carried_forward {
            output.push_str("\nHistorical narrative carried forward; newest material is not incorporated. Newer explicit user decisions and deterministic facts take precedence.\n");
        }
        push_conversation_summary_section(&mut output, self.conversation_summary.as_deref());
        push_discoveries_section(&mut output, &self.discoveries);

        output.push_str(UNRESOLVED_FOOTER);
        if kind == CheckpointKind::Active {
            output.push_str(ACTIVE_CHECKPOINT_FOOTER);
        }
        if let Some(line) = current {
            output.push_str("\n## CURRENT TASK\n");
            output.push_str(&line);
            output.push('\n');
        }
        // After the task: its outcome and the summary can be older than these.
        output.push_str(&self.evidence);
        output
    }

    fn recover(text: &str) -> Self {
        let mut facts = Self {
            narrative_carried_forward: text.contains("Historical narrative carried forward;"),
            ..Self::default()
        };
        let mut section = "";
        let mut summary_lines: Vec<&str> = Vec::new();
        for line in text.lines() {
            if line.starts_with("Historical narrative carried forward;") {
                continue;
            }
            if let Some(heading) = line.strip_prefix("## ") {
                if section != "CONVERSATION SUMMARY" || is_checkpoint_section_heading(heading) {
                    section = heading;
                } else {
                    // Model-generated headings inside the narrative summary are content, not section switches.
                    summary_lines.push(line);
                }
                continue;
            }
            match section {
                "CONVERSATION SUMMARY" => summary_lines.push(line),
                "DISCOVERIES FOR FUTURE STEPS" => {
                    if let Some(discovery) = discovery_line(line) {
                        facts.discoveries.push(discovery);
                    }
                }
                "SUBAGENTS" => {
                    if line.starts_with('{') {
                        parse_push(line, &mut facts.subagents);
                    }
                }
                _ => {
                    if line.is_empty() || (!line.starts_with('{') && !line.starts_with('"')) {
                        continue;
                    }
                    match section {
                        "PREVIOUS TASKS" | "CURRENT TASK" => parse_push(line, &mut facts.tasks),
                        "COMMANDS AND RESULTS" => parse_push(line, &mut facts.commands),
                        "VIEWED CODE" => parse_push(line, &mut facts.viewed_code),
                        "CHANGES" => parse_push(line, &mut facts.changes),
                        "RAW ARTIFACTS" => parse_push(line, &mut facts.artifacts),
                        "TOOL RESULTS" => parse_push(line, &mut facts.tool_outcomes),
                        _ => {}
                    }
                }
            }
        }
        let summary = summary_lines.join("\n");
        let summary = summary.trim();
        if !summary.is_empty() {
            facts.conversation_summary = Some(bounded(summary, CONVERSATION_SUMMARY_CHARS));
        }
        facts.discoveries.truncate(DISCOVERIES);
        facts
    }
}

/// Any other heading inside the conversation summary is model-generated and must not switch sections.
fn is_checkpoint_section_heading(heading: &str) -> bool {
    matches!(
        heading,
        "PREVIOUS TASKS"
            | "CURRENT TASK"
            | "COMMANDS AND RESULTS"
            | "VIEWED CODE"
            | "CHANGES"
            | "RAW ARTIFACTS"
            | "SUBAGENTS"
            | "TOOL RESULTS"
            | super::evidence::EVIDENCE_HEADING
            | "CONVERSATION SUMMARY"
            | "DISCOVERIES FOR FUTURE STEPS"
            | "UNRESOLVED WORK"
    )
}

fn recover_checkpoint(
    entries: &[ProjectedSessionEntry],
) -> (CheckpointFacts, &[ProjectedSessionEntry]) {
    let Some(checkpoint) = entries.iter().rev().find_map(|entry| {
        let ProjectedSessionEntry::Compaction(compaction) = entry else {
            return None;
        };
        compaction
            .message
            .model_text()
            .starts_with(CHECKPOINT_HEADER)
            .then_some(compaction)
    }) else {
        return (CheckpointFacts::default(), entries);
    };
    let mut facts = CheckpointFacts::recover(&checkpoint.message.model_text());
    if let Message::User(user) = &checkpoint.message {
        let boundary = &user.details["subagent_ingestion_boundary"];
        facts.subagent_entry_boundary = boundary["entry"].as_str().map(str::to_owned);
        facts.subagent_command_boundary = boundary["command"].as_str().map(str::to_owned);
        facts.issue_updates = user
            .details
            .get(CHECKPOINT_ISSUE_UPDATES_KEY)
            .and_then(serde_json::Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(serde_json::Value::as_str)
            .map(str::to_string)
            .collect();
    }
    let raw_start = entries
        .iter()
        .rposition(|entry| entry.entry_id() == checkpoint.entry_id)
        .map_or(entries.len(), |index| index.saturating_add(1));
    (facts, &entries[raw_start..])
}

fn parse_push<T: for<'de> Deserialize<'de>>(line: &str, output: &mut Vec<T>) {
    if let Ok(value) = serde_json::from_str(line) {
        output.push(value);
    }
}

fn answers(task: &mut TaskFact) -> impl Iterator<Item = &mut Option<String>> {
    task.follow_ups
        .iter_mut()
        .map(|follow_up| &mut follow_up.response)
        .chain(std::iter::once(&mut task.outcome))
}

/// The newest task's record is never evicted. Records past the budget keep the start of their answers, then only their requests, up to `request_room`.
fn push_task_section(
    output: &mut String,
    older: &[TaskFact],
    newest: Option<String>,
    max_chars: usize,
    request_room: usize,
) {
    let line_chars = |line: &String| line.chars().count().saturating_add(1);
    let mut used = newest.as_ref().map_or(0, line_chars);
    let mut lines = Vec::new();
    let line = |task: &TaskFact| serde_json::to_string(task).unwrap_or_default();
    let without_answers = |mut task: TaskFact| {
        answers(&mut task).for_each(|answer| *answer = None);
        task
    };
    let mut older_requests = older
        .iter()
        .map(|task| line_chars(&line(&without_answers(bounded_task_record(task, None)))))
        .sum::<usize>();
    for task in older.iter().rev() {
        let mut task = bounded_task_record(task, None);
        let mut record = line(&task);
        let bare = without_answers(task.clone());
        let bare_record = line(&bare);
        older_requests = older_requests.saturating_sub(line_chars(&bare_record));
        if used.saturating_add(line_chars(&record)) > max_chars {
            for answer in answers(&mut task) {
                *answer = answer.take().map(|text| {
                    let marker = TRUNCATION_MARKER.chars().count();
                    bounded(&text, SHORT_ANSWER_CHARS + marker)
                });
            }
            record = line(&task);
            // An answer never takes the room of an older request.
            if used
                .saturating_add(line_chars(&record))
                .saturating_add(older_requests)
                > request_room
            {
                (task, record) = (bare, bare_record);
            }
        }
        if used.saturating_add(line_chars(&record)) > request_room {
            task.follow_ups.clear();
            task.request = bounded(&task.request, SHORT_REQUEST_CHARS);
            record = line(&task);
        }
        used = used.saturating_add(line_chars(&record));
        if used > request_room {
            // An older request must not stay when a newer one, which may correct it, is gone.
            break;
        }
        lines.push(record);
    }
    lines.reverse();
    lines.extend(newest);
    if lines.is_empty() {
        return;
    }
    output.push_str("\n## PREVIOUS TASKS\n");
    for line in lines {
        output.push_str(&line);
        output.push('\n');
    }
}

/// The current task's newest follow-up is the latest user instruction: never shortened, outside the budget.
fn bounded_task_record(task: &TaskFact, current_chars: Option<usize>) -> TaskFact {
    let current = current_chars.is_some();
    let mut task = task.clone();
    let protected_chars = task
        .follow_ups
        .last()
        .filter(|_| current)
        .and_then(|follow_up| serde_json::to_string(&follow_up.prompt).ok())
        .map_or(0, |prompt| prompt.chars().count());
    let limit = current_chars
        .unwrap_or(TASK_RECORD_CHARS)
        .saturating_add(protected_chars);
    loop {
        let excess = task_record_chars(&task).saturating_sub(limit);
        if excess == 0 {
            break;
        }
        if task.follow_ups.len() > 1 {
            task.follow_ups.remove(0);
        } else if !shorten_longest_task_field(&mut task, current.then_some(excess)) {
            break;
        }
    }
    task
}

fn task_record_chars(task: &TaskFact) -> usize {
    serde_json::to_string(task).map_or(usize::MAX, |record| record.chars().count())
}

/// Halves the longest field. The current task's loses only the `excess`, from its middle, and its newest follow-up nothing.
fn shorten_longest_task_field(task: &mut TaskFact, excess: Option<usize>) -> bool {
    let newest_follow_up = task.follow_ups.len().checked_sub(1);
    let mut longest = (0usize, task.request.chars().count());
    if task
        .outcome
        .as_ref()
        .map_or(0, |outcome| outcome.chars().count())
        > longest.1
    {
        longest = (
            1,
            task.outcome
                .as_ref()
                .map_or(0, |outcome| outcome.chars().count()),
        );
    }
    for (index, follow_up) in task.follow_ups.iter().enumerate() {
        let prompt_slot = index.saturating_mul(2).saturating_add(2);
        let protected = excess.is_some() && Some(index) == newest_follow_up;
        if !protected && follow_up.prompt.chars().count() > longest.1 {
            longest = (prompt_slot, follow_up.prompt.chars().count());
        }
        let response_chars = follow_up
            .response
            .as_ref()
            .map_or(0, |response| response.chars().count());
        if response_chars > longest.1 {
            longest = (prompt_slot.saturating_add(1), response_chars);
        }
    }
    let is_follow_up_prompt = longest.0 >= 2 && (longest.0 - 2).is_multiple_of(2);

    let text = match longest.0 {
        0 => &mut task.request,
        1 => match task.outcome.as_mut() {
            Some(outcome) => outcome,
            None => return false,
        },
        slot => {
            let offset = slot.saturating_sub(2);
            let Some(follow_up) = task.follow_ups.get_mut(offset / 2) else {
                return false;
            };
            if offset.is_multiple_of(2) {
                &mut follow_up.prompt
            } else {
                match follow_up.response.as_mut() {
                    Some(response) => response,
                    None => return false,
                }
            }
        }
    };
    let chars = text.chars().count();
    if chars == 0 {
        return false;
    }
    if chars <= TRUNCATION_MARKER.chars().count().saturating_add(1) {
        text.clear();
    } else {
        *text = if let Some(excess) = excess {
            mimir_types::text::truncate_middle_with_marker(
                text,
                chars.saturating_sub(excess).max(chars / 2),
                TRUNCATION_MARKER,
            )
        } else if is_follow_up_prompt {
            bounded_follow_up_prompt(text, chars / 2)
        } else {
            bounded(text, chars / 2)
        };
    }
    true
}

fn push_json_section<'a, T: Serialize + 'a>(
    output: &mut String,
    heading: &str,
    values: impl IntoIterator<Item = &'a T>,
    max_chars: usize,
) {
    let lines = values
        .into_iter()
        .filter_map(|value| serde_json::to_string(value).ok())
        .collect::<Vec<_>>();
    let selected = select_bounded_lines(lines.into_iter().rev(), max_chars, true);
    let mut body = String::new();
    for line in selected.into_iter().rev() {
        body.push_str(&line);
        body.push('\n');
    }
    if !body.is_empty() {
        output.push_str("\n## ");
        output.push_str(heading);
        output.push('\n');
        output.push_str(&body);
    }
}

fn push_subagent_section(output: &mut String, subagents: &[SubagentFact]) {
    // Active run identity is lifecycle state and cannot be evicted by a text budget.
    let mut lines = subagents
        .iter()
        .filter(|fact| !fact.status.is_terminal())
        .filter_map(|fact| serde_json::to_string(fact).ok())
        .collect::<Vec<_>>();
    let used: usize = lines.iter().map(|line| line.chars().count() + 1).sum();
    lines.extend(select_bounded_lines(
        subagents
            .iter()
            .rev()
            .filter(|fact| fact.status.is_terminal())
            .filter_map(|fact| serde_json::to_string(fact).ok()),
        SUBAGENT_SECTION_CHARS.saturating_sub(used),
        true,
    ));
    if lines.is_empty() {
        return;
    }
    output.push_str("\n## SUBAGENTS\n");
    for line in lines {
        output.push_str(&line);
        output.push('\n');
    }
}

/// Facts are ordered by most recent occurrence, so the newest names survive the `SUBAGENT_NAMES` cap.
fn fold_terminal_subagents(older: &[SubagentFact]) -> Vec<SubagentFact> {
    let mut folded: Vec<SubagentFact> = Vec::new();
    for fact in older {
        let Some(index) = folded
            .iter()
            .position(|existing| existing.agent == fact.agent && existing.status == fact.status)
        else {
            folded.push(SubagentFact::folded(fact));
            continue;
        };
        let mut existing = folded.remove(index);
        existing.count = existing.count.saturating_add(fact.count);
        existing.status = fact.status;
        folded.push(existing);
    }
    folded
}

fn push_conversation_summary_section(output: &mut String, summary: Option<&str>) {
    let Some(text) = summary.map(str::trim).filter(|text| !text.is_empty()) else {
        return;
    };
    output.push_str("\n## CONVERSATION SUMMARY\n");
    output.push_str(text);
    output.push('\n');
}

fn push_discoveries_section(output: &mut String, discoveries: &[String]) {
    let items = discoveries
        .iter()
        .filter_map(|discovery| discovery_line(discovery))
        .collect::<Vec<_>>();
    if items.is_empty() {
        return;
    }
    output.push_str("\n## DISCOVERIES FOR FUTURE STEPS\n");
    for item in items {
        output.push_str("- ");
        output.push_str(&item);
        output.push('\n');
    }
}

fn select_bounded_lines(
    lines: impl IntoIterator<Item = String>,
    max_chars: usize,
    stop_on_overflow: bool,
) -> Vec<String> {
    let mut selected = Vec::new();
    let mut used = 0usize;
    for line in lines {
        let needed = line.chars().count().saturating_add(1);
        if used.saturating_add(needed) > max_chars {
            if stop_on_overflow {
                break;
            }
            continue;
        }
        used = used.saturating_add(needed);
        selected.push(line);
    }
    selected
}

fn selected_tasks(tasks: &[TaskFact], trigger: SessionCompactionTrigger) -> Vec<TaskFact> {
    if trigger == SessionCompactionTrigger::Automatic {
        return tasks.to_vec();
    }
    let keep_from = tasks.len().saturating_sub(MANUAL_TASK_DESCRIPTIONS);
    let full_from = tasks.len().saturating_sub(MANUAL_FULL_TASKS).max(keep_from);
    tasks[keep_from..]
        .iter()
        .enumerate()
        .map(|(offset, task)| {
            let mut task = task.clone();
            if keep_from.saturating_add(offset) < full_from {
                task.follow_ups.clear();
                task.outcome = None;
            }
            task
        })
        .collect()
}

enum SemanticUserTurn {
    Request(String),
    FollowUp(String),
}

fn semantic_user_turn(text: &str) -> SemanticUserTurn {
    if let Some(update) = extract_tag(text, "issue_update") {
        return SemanticUserTurn::FollowUp(
            extract_tag(update, "real_time_follow_up")
                .unwrap_or(update)
                .trim()
                .to_string(),
        );
    }
    if let Some(update) = extract_tag(text, "real_time_follow_up") {
        return SemanticUserTurn::FollowUp(update.trim().to_string());
    }
    if let Some(description) = extract_tag(text, "issue_description") {
        return SemanticUserTurn::Request(description.trim().to_string());
    }
    SemanticUserTurn::Request(text.trim().to_string())
}

fn extract_tag<'a>(text: &'a str, tag: &str) -> Option<&'a str> {
    tag_body(text, tag, opening_tag_ends(text, tag).first().copied()?)
}

fn extract_last_tag<'a>(text: &'a str, tag: &str) -> Option<&'a str> {
    tag_body(text, tag, opening_tag_ends(text, tag).last().copied()?)
}

fn opening_tag_ends(text: &str, tag: &str) -> Vec<usize> {
    let open = format!("<{tag}");
    text.match_indices(&open)
        .filter_map(|(index, _)| {
            let after = index + open.len();
            let rest = &text[after..];
            match rest.chars().next()? {
                '>' => Some(after + 1),
                ' ' => rest.find('>').map(|end| after + end + 1),
                _ => None,
            }
        })
        .collect()
}

fn tag_body<'a>(text: &'a str, tag: &str, start: usize) -> Option<&'a str> {
    let end = text[start..]
        .find(&format!("</{tag}>"))?
        .saturating_add(start);
    Some(text[start..end].trim_matches('\n'))
}

fn normalize_command(command: &str) -> String {
    command.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn summary_eligible(retention: &crate::ToolRetentionFacts) -> bool {
    retention.shell.is_some()
        || (retention.file_changes.is_empty() && retention.source_reads.is_empty())
}

/// Summarizes eligible jobs in order; also returns the slowest job's duration.
async fn summarize_jobs<'a, T: AsRef<str> + Send>(
    summary: impl Into<Option<&'a SummaryRuntime>>,
    jobs: Vec<(T, bool)>,
    timeout: Duration,
    cancellation: &CompressionCancellation,
) -> Result<(Vec<(Option<String>, Usage)>, Duration)> {
    let summary = summary.into();
    let timeouts = &AtomicUsize::new(0);
    let mut pending = Vec::with_capacity(jobs.len());
    for (text, eligible) in jobs {
        let cancellation = cancellation.clone();
        pending.push(async move {
            let started = Instant::now();
            let result = if eligible {
                let text = text.as_ref();
                let summary =
                    summary.filter(|_| timeouts.load(Ordering::Relaxed) < TOOL_SUMMARY_TIMEOUTS);
                let result = summarize_tool_response(summary, text, timeout, &cancellation).await;
                if started.elapsed() >= timeout {
                    timeouts.fetch_add(1, Ordering::Relaxed);
                } else if summary.is_some() && !short_response(text) {
                    timeouts.store(0, Ordering::Relaxed);
                }
                result.map(|(text, usage)| (Some(text), usage))
            } else {
                Ok((None, Usage::default()))
            };
            (result, started.elapsed())
        });
    }
    // Settle every summary: an early return would drop sibling usage and cleanup paths.
    let settled = stream::iter(pending)
        .buffered(TOOL_SUMMARY_CONCURRENCY)
        .collect::<Vec<_>>()
        .await;
    let slowest = settled
        .iter()
        .map(|(_, elapsed)| *elapsed)
        .max()
        .unwrap_or_default();
    let results = settled
        .into_iter()
        .map(|(result, _)| result)
        .collect::<Result<_>>()?;
    Ok((results, slowest))
}

async fn summarize_tool_response(
    summary: Option<&SummaryRuntime>,
    response: &str,
    timeout: Duration,
    cancellation: &CompressionCancellation,
) -> Result<(String, Usage)> {
    cancellation.check()?;
    if short_response(response) {
        return Ok((response.to_string(), Usage::default()));
    }
    let fallback = deterministic_response_summary(response);
    let Some(summary) = summary else {
        return Ok((fallback, Usage::default()));
    };
    let budget = summary.input_char_budget(TOOL_SUMMARY_MAX_TOKENS, response);
    let response = clip_summary_input(response, budget);
    let request = CompletionRequest {
        model: String::new(),
        messages: vec![Message::user(format!("Response:\n{response}"))],
        instructions: mimir_provider::CompletionInstructions {
            stable: Some(TOOL_SUMMARY_SYSTEM_PROMPT.to_string()),
            request_local: None,
        },
        tools: Vec::new(),
        max_tokens: TOOL_SUMMARY_MAX_TOKENS,
        temperature: Some(0.0),
        stop_sequences: Vec::new(),
        options: ProviderOptions::default(),
    };
    let completion = summary
        .complete_with_timeout(request, timeout, cancellation.cancelled())
        .await;
    let completion = match completion {
        crate::summary_runtime::TimedSummaryCompletion::Completed(completion) => {
            summary
                .record_usage(mimir_memory::UsageSource::Compaction, &completion.usage)
                .await?;
            completion
        }
        crate::summary_runtime::TimedSummaryCompletion::Failed(failure) => {
            let usage = match failure.usage {
                Some(usage) => {
                    summary
                        .record_usage(mimir_memory::UsageSource::Compaction, &usage)
                        .await?;
                    usage
                }
                None => Usage::default(),
            };
            cancellation.check()?;
            return Ok((fallback, usage));
        }
        crate::summary_runtime::TimedSummaryCompletion::TimedOut(usage) => {
            let usage = match usage {
                Some(usage) => {
                    summary
                        .record_usage(mimir_memory::UsageSource::Compaction, &usage)
                        .await?;
                    usage
                }
                None => Usage::default(),
            };
            cancellation.check()?;
            return Ok((fallback, usage));
        }
    };
    cancellation.check()?;
    let usage = completion.usage;
    let summary = one_line(completion.message.display_text().trim());
    if summary.is_empty() {
        Ok((fallback, usage))
    } else {
        Ok((bounded(&summary, TOOL_SUMMARY_MAX_CHARS), usage))
    }
}

fn clip_summary_input(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    if max_chars <= TRUNCATION_MARKER.chars().count() {
        return text.chars().take(max_chars).collect();
    }
    let keep = max_chars.saturating_sub(TRUNCATION_MARKER.chars().count());
    format!(
        "{}{TRUNCATION_MARKER}",
        text.chars().take(keep).collect::<String>()
    )
}

/// Tool output is left to the deterministic facts; hidden reasoning is never included.
fn dropped_turn_text(entry: &ProjectedSessionEntry) -> Option<String> {
    let message = match entry {
        ProjectedSessionEntry::Message(message)
        | ProjectedSessionEntry::BranchSummary(message)
        | ProjectedSessionEntry::Compaction(message) => &message.message,
    };
    match message {
        Message::User(user) => {
            let text = message.model_text();
            if message.display_text().trim().is_empty()
                || text.trim().is_empty()
                || text.starts_with(CHECKPOINT_HEADER)
                || ToolOutputProjection::from_details(&user.details, text.as_str()).is_some()
            {
                return None;
            }
            Some(text)
        }
        Message::Assistant(_) => {
            let mut text = message.display_text().trim().to_string();
            for block in message.get_tool_call_blocks() {
                let mimir_types::ContentBlock::ToolCall {
                    name,
                    arguments,
                    raw_arguments,
                    ..
                } = block
                else {
                    continue;
                };
                let arguments = raw_arguments
                    .clone()
                    .unwrap_or_else(|| arguments.to_string());
                if !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(&format!(
                    "Called {name}: {}",
                    bounded(&one_line(&arguments), DROPPED_CALL_CHARS)
                ));
            }
            (!text.is_empty()).then_some(text)
        }
        Message::ToolResult(_) | Message::System(_) => None,
    }
}

/// The whole input is bounded, and the newest turns win when the budget is tight.
fn conversation_summary_input(prior: Option<&str>, turns: &[String], budget: usize) -> String {
    let prior_block = prior
        .filter(|prior| !prior.trim().is_empty())
        .map(|prior| {
            format!(
                "\nSummary of the conversation produced by an earlier compression:\n{}\n",
                truncate_head_tail(prior, CONVERSATION_SUMMARY_TURN_CHARS.min(budget / 2))
            )
        })
        .unwrap_or_default();
    let header = "\nEntries that are now dropping out of the verbatim history, oldest first:\n";
    let mut remaining = budget
        .saturating_sub(prior_block.chars().count())
        .saturating_sub(header.chars().count());
    let mut kept: Vec<String> = Vec::new();
    for turn in turns.iter().rev() {
        let text = truncate_head_tail(turn, CONVERSATION_SUMMARY_TURN_CHARS);
        let needed = text.chars().count().saturating_add(2);
        if needed <= remaining {
            remaining = remaining.saturating_sub(needed);
            kept.push(text);
            continue;
        }
        if kept.is_empty() {
            // The newest turn alone would not fit: keep a clipped fragment of it.
            kept.push(truncate_head_tail(turn, remaining.saturating_sub(2)));
        }
        break;
    }
    let mut input = prior_block;
    input.push_str(header);
    for text in kept.into_iter().rev() {
        input.push('\n');
        input.push_str(&text);
        input.push('\n');
    }
    input
}

fn truncate_head_tail(text: &str, limit: usize) -> String {
    const MARKER: &str = "\n...\ntruncated\n...\n";
    let trimmed = text.trim();
    let total = trimmed.chars().count();
    if total <= limit {
        return trimmed.to_string();
    }
    let marker_chars = MARKER.chars().count();
    if limit <= marker_chars {
        return bounded(trimmed, limit);
    }
    let half = (limit - marker_chars) / 2;
    let head: String = trimmed.chars().take(half).collect();
    let tail: String = trimmed.chars().skip(total.saturating_sub(half)).collect();
    format!("{head}{MARKER}{tail}")
}

/// The prompt lets the model omit the discoveries; `None` keeps the earlier ones.
fn parse_conversation_summary_output(output: &str) -> (Option<String>, Option<Vec<String>>) {
    let mut summary: Option<Vec<&str>> = None;
    let mut discoveries: Vec<String> = Vec::new();
    let mut in_discoveries = false;
    for line in output.lines() {
        if matches_section_heading(line, "conversation summary") {
            if summary.is_none() {
                summary = Some(Vec::new());
                in_discoveries = false;
            }
            continue;
        }
        if matches_section_heading(line, "discoveries for future steps") {
            in_discoveries = true;
            continue;
        }
        if in_discoveries {
            if let Some(discovery) = discovery_line(line) {
                discoveries.push(discovery);
            }
        } else if let Some(lines) = summary.as_mut() {
            lines.push(line);
        }
    }
    discoveries.truncate(DISCOVERIES);
    let conversation_summary = summary
        .map(|lines| lines.join("\n"))
        .map(|text| text.trim().to_string())
        .filter(|text| !text.is_empty())
        .map(|text| bounded(&text, CONVERSATION_SUMMARY_CHARS));
    (conversation_summary, in_discoveries.then_some(discoveries))
}

fn discovery_line(line: &str) -> Option<String> {
    let item = line.trim();
    let item = item.trim_start_matches(['-', '*', '•']).trim();
    (!item.is_empty()).then(|| bounded(item, DISCOVERY_CHARS))
}

fn matches_section_heading(line: &str, title: &str) -> bool {
    let heading = line.trim().trim_start_matches('#').trim();
    let heading = heading.strip_suffix(':').unwrap_or(heading).trim();
    heading.eq_ignore_ascii_case(title)
}

/// Line counts are unusable here because turn wrappers already span several lines.
fn short_turn_delta(turns: &[String]) -> bool {
    turns.iter().map(|turn| turn.chars().count()).sum::<usize>() <= 100
}

fn short_response(response: &str) -> bool {
    response.chars().count() <= 100 && response.lines().count() <= 3
}

fn deterministic_response_summary(response: &str) -> String {
    bounded(&one_line(response), TOOL_RESULT_CHARS)
}

pub(super) fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn viewed_line_count(start: Option<u64>, end: Option<u64>, total_lines: u64) -> u64 {
    match (start, end) {
        (Some(start), Some(end)) => end.saturating_sub(start).saturating_add(1),
        _ => total_lines,
    }
}

/// Range notes, continuation hints, long-line lengths and sections of other paths are not code.
fn read_content(text: &str, path: &str) -> String {
    use mimir_tools::source_rows::{is_hidden_line, split_numbered_row};

    let marker = format!("--- {path} ---");
    text.lines()
        .skip_while(|line| *line != marker)
        .skip(1)
        .skip_while(|line| line.starts_with("[Lines: "))
        .map_while(|line| split_numbered_row(line).map(|(_, code)| code))
        .filter(|code| !is_hidden_line(code))
        .collect::<Vec<_>>()
        .join("\n")
}

fn sanitize_factual_text(text: &str) -> String {
    text.lines()
        .filter(|line| {
            let lower = line.to_ascii_lowercase();
            !lower.contains("content_fingerprint") && !lower.contains("content fingerprint")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub(super) fn bounded(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let kept = text
        .chars()
        .take(max_chars.saturating_sub(TRUNCATION_MARKER.chars().count()))
        .collect::<String>();
    format!("{kept}{TRUNCATION_MARKER}")
}

fn retain_tail<T>(values: &mut Vec<T>, limit: usize) {
    if values.len() > limit {
        values.drain(..values.len().saturating_sub(limit));
    }
}

fn memory(agent: &Agent) -> Result<&Arc<JsonlSessionStore>> {
    agent.integrations.memory.as_ref().ok_or_else(|| {
        MimirError::Config("History compression requires an ordered session store".to_string())
    })
}

async fn load_snapshot(
    memory: &JsonlSessionStore,
    session_id: &str,
) -> Result<Arc<SessionProjectionSnapshot>> {
    let revision = memory.session_revision(session_id).await?;
    memory
        .project_session(session_id, revision.active_leaf.to_target())
        .await
}

struct ActiveCheckpointDiagnostics<'a> {
    started: tokio::time::Instant,
    execution: &'a ExecutionController,
}

/// Reports an automatic preparation once it is slow or ready, and takes that back if it stops or fails. The caller reports one with nothing to apply.
async fn announced<T>(
    event_tx: &crate::SessionEventEmitter,
    cause: Option<String>,
    diagnostics: Option<&ActiveCheckpointDiagnostics<'_>>,
    cancellation: &CompressionCancellation,
    ready: impl FnOnce(&T) -> bool,
    preparation: impl Future<Output = Result<T>>,
) -> Result<T> {
    let report = |phase, reason, finished| {
        let trigger = SessionCompactionTrigger::Automatic;
        emit_checkpoint(event_tx, trigger, phase, reason, diagnostics, finished);
    };
    tokio::pin!(preparation);
    let quick = tokio::time::timeout(PREPARATION_NOTICE_DELAY, &mut preparation).await;
    let Ok(result) = quick else {
        report(HistoryCheckpointPhase::Running, cause, false);
        let result = preparation.await;
        match &result {
            // The caller names the deadline.
            Err(MimirError::Cancelled) if cancellation.deadline_passed() => {}
            Err(MimirError::Cancelled) => {
                report(
                    HistoryCheckpointPhase::Skipped,
                    Some("stopped".into()),
                    true,
                );
            }
            Err(error) => {
                report(
                    HistoryCheckpointPhase::Failed,
                    Some(error.to_string()),
                    true,
                );
            }
            Ok(_) => {}
        }
        return result;
    };
    if result.as_ref().is_ok_and(ready) {
        report(HistoryCheckpointPhase::Running, cause, false);
    }
    result
}

fn emit_checkpoint(
    event_tx: &crate::SessionEventEmitter,
    trigger: SessionCompactionTrigger,
    phase: HistoryCheckpointPhase,
    reason: Option<String>,
    diagnostics: Option<&ActiveCheckpointDiagnostics<'_>>,
    finished: bool,
) {
    let duration_ms = diagnostics.filter(|_| finished).map(|diagnostics| {
        u64::try_from(diagnostics.started.elapsed().as_millis()).unwrap_or(u64::MAX)
    });
    event_tx.emit(SessionEvent::Context(ContextEvent::Checkpoint(
        HistoryCheckpointEvent {
            checkpoint_id: None,
            trigger,
            phase,
            reason,
            duration_ms,
            execution: diagnostics.map(|value| value.execution.snapshot()),
        },
    )));
}

fn emit(event_tx: &crate::SessionEventEmitter, event: &SessionEvent) {
    event_tx.emit(event.clone());
}

#[cfg(test)]
mod tests {
    use super::*;

    use tokio::sync::mpsc;

    use std::sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    use async_trait::async_trait;
    use mimir_provider::{CompletionStream, Provider, ProviderCapabilities};
    use mimir_types::{ContentBlock, ProviderMetadata, StopReason, StreamEvent};

    #[derive(Clone)]
    #[expect(
        clippy::struct_excessive_bools,
        reason = "these flags represent independent capabilities or concurrent state, not mutually exclusive alternatives"
    )]
    struct SummaryCapture {
        requests: Arc<Mutex<Vec<CompletionRequest>>>,
        active: Arc<AtomicUsize>,
        max_active: Arc<AtomicUsize>,
        delay: Duration,
        text: &'static str,
        echo_request: bool,
        fail: bool,
        stream_failure: bool,
        stall_after_usage: bool,
    }

    #[async_trait]
    impl Provider for SummaryCapture {
        fn name(&self) -> &'static str {
            "summary-capture"
        }
        fn context_window(&self, _: &str) -> u64 {
            8_192
        }
        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }
        async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
            let text = if self.echo_request {
                request.messages[0].model_text().clone()
            } else {
                self.text.to_string()
            };
            let thinks = text.starts_with("Hmm");
            self.requests.lock().expect("capture lock").push(request);
            if self.fail {
                return Err(MimirError::Provider("summary provider failed".to_string()));
            }
            let active = self.active.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_active.fetch_max(active, Ordering::SeqCst);
            tokio::time::sleep(self.delay).await;
            self.active.fetch_sub(1, Ordering::SeqCst);
            let (tx, rx) = mpsc::channel(8);
            tx.send(StreamEvent::MessageStart {
                id: "summary-1".to_string(),
                model: "summary-model".to_string(),
            })
            .await
            .expect("summary stream receiver");
            tx.send(StreamEvent::ContentBlockStart {
                index: 0,
                block_type: if thinks { "thinking" } else { "text" }.to_string(),
                id: None,
                name: None,
                provider_data: serde_json::Value::Null,
            })
            .await
            .expect("summary stream receiver");
            if !text.is_empty() {
                let event = if thinks {
                    StreamEvent::ThinkingDelta {
                        index: 0,
                        thinking: text,
                        kind: mimir_types::ThinkingKind::Full,
                    }
                } else {
                    StreamEvent::TextDelta { index: 0, text }
                };
                tx.send(event).await.expect("summary stream receiver");
            }
            tx.send(StreamEvent::ContentBlockStop { index: 0 })
                .await
                .expect("summary stream receiver");
            tx.send(StreamEvent::MessageDelta {
                stop_reason: Some(StopReason::EndTurn),
                usage: Some(Usage {
                    input_tokens: 7,
                    output_tokens: 3,
                    ..Usage::default()
                }),
            })
            .await
            .expect("summary stream receiver");
            if self.stream_failure {
                tx.send(StreamEvent::Error {
                    failure: mimir_types::classify_provider_stream_failure(
                        "summary stream failed after usage",
                        false,
                        None,
                    ),
                })
                .await
                .expect("summary stream receiver");
                drop(tx);
            } else if self.stall_after_usage {
                tokio::spawn(async move {
                    std::future::pending::<()>().await;
                    drop(tx);
                });
            } else {
                tx.send(StreamEvent::MessageStop)
                    .await
                    .expect("summary stream receiver");
                drop(tx);
            }

            Ok(CompletionStream::new(rx))
        }
    }

    fn summary_capture(delay: Duration, text: &'static str) -> (SummaryRuntime, SummaryCapture) {
        let provider = SummaryCapture {
            requests: Arc::new(Mutex::new(Vec::new())),
            active: Arc::new(AtomicUsize::new(0)),
            max_active: Arc::new(AtomicUsize::new(0)),
            delay,
            text,
            echo_request: false,
            fail: false,
            stream_failure: false,
            stall_after_usage: false,
        };
        (
            SummaryRuntime::new(
                Arc::new(provider.clone()),
                "summary-model",
                Some(512),
                ProviderOptions::default(),
                "cache-scope".to_string(),
                "session".to_string(),
            ),
            provider,
        )
    }

    fn test_cancellation() -> CompressionCancellation {
        let token = CancellationToken::new();
        CompressionCancellation::new(&token, &token, &token)
    }

    async fn measurement_test_projection(
        memory: &JsonlSessionStore,
        session_id: &str,
    ) -> Arc<SessionProjectionSnapshot> {
        let root = memory
            .append_entries(
                session_id,
                mimir_memory::SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::user("old request"))],
            )
            .await
            .unwrap()
            .entry_ids
            .into_iter()
            .next()
            .unwrap();
        let revision = memory.session_revision(session_id).await.unwrap();
        memory
            .append_entries(
                session_id,
                mimir_memory::SessionAppendParent::Active,
                &[SessionAppendItem::Compaction(SessionCompaction {
                    trigger: SessionCompactionTrigger::Automatic,
                    source_revision: revision,
                    source_boundary: root,
                    usage: Usage::default(),
                    messages: vec![Message::user("checkpoint summary")],
                })],
            )
            .await
            .unwrap();
        memory
            .project_session(session_id, mimir_memory::SessionLeafTarget::Default)
            .await
            .unwrap()
    }

    #[test]
    fn a_small_window_asks_for_no_summaries() {
        for (window, asks) in [(8_192, false), (32_768, false), (65_536, true)] {
            let provider = mimir_test_support::CapturingProvider::with_context_window([], window);
            let agent = Agent::builder().provider(provider).build().unwrap();
            assert_eq!(asks_for_summaries(&agent), asks, "{window}");
        }
    }

    #[tokio::test]
    async fn stale_measurement_append_preserves_applied_checkpoint() {
        let memory = Arc::new(JsonlSessionStore::temporary());
        let projection = measurement_test_projection(&memory, "measurement-stale").await;
        memory
            .append_entries(
                "measurement-stale",
                mimir_memory::SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::assistant("advanced"))],
            )
            .await
            .unwrap();
        let (_, provider) = summary_capture(Duration::ZERO, "unused");
        let agent = Agent::builder()
            .provider(provider)
            .shared_memory(Arc::clone(&memory))
            .session_id("measurement-stale")
            .build()
            .unwrap();

        let returned = HistoryProcessor::record_measurement(
            &agent,
            &agent.event_emitter(),
            &projection,
            SessionCompactionMeasurementBasis::AssembledRequest,
            "test",
            (100, 10),
            None,
        )
        .await
        .expect("stale diagnostic append must not fail successful compression");

        assert!(Arc::ptr_eq(&returned, &projection));
        let current = memory
            .project_session(
                "measurement-stale",
                mimir_memory::SessionLeafTarget::Default,
            )
            .await
            .unwrap();
        assert!(
            current
                .display_items
                .iter()
                .filter_map(|entry| match &entry.item {
                    mimir_memory::SessionDisplayItem::Compaction(value) => Some(value),
                    _ => None,
                })
                .all(|value| value.measurement.is_none())
        );
    }

    #[tokio::test]
    async fn measurement_io_failure_preserves_applied_checkpoint() {
        let healthy = JsonlSessionStore::temporary();
        let projection = measurement_test_projection(&healthy, "measurement-io").await;
        let temp = tempfile::tempdir().unwrap();
        let blocked = temp.path().join("not-a-directory");
        std::fs::write(&blocked, b"block session root creation").unwrap();
        let broken = JsonlSessionStore::with_cwd(blocked.join("sessions"), "/workspace/app");
        let (_, provider) = summary_capture(Duration::ZERO, "unused");
        let agent = Agent::builder()
            .provider(provider)
            .memory(broken)
            .session_id("measurement-io")
            .build()
            .unwrap();

        let returned = HistoryProcessor::record_measurement(
            &agent,
            &agent.event_emitter(),
            &projection,
            SessionCompactionMeasurementBasis::AssembledRequest,
            "test",
            (100, 10),
            None,
        )
        .await
        .expect("measurement I/O failure must not fail successful compression");

        assert!(Arc::ptr_eq(&returned, &projection));
    }

    async fn checkpoint_race(
        temp: &tempfile::TempDir,
        trigger: SessionCompactionTrigger,
        before_source: &[SessionAppendItem],
    ) -> (
        Agent,
        Arc<JsonlSessionStore>,
        JsonlSessionStore,
        SessionCompaction,
    ) {
        let memory = Arc::new(JsonlSessionStore::with_cwd(temp.path(), "/workspace/app"));
        let mut items = vec![
            SessionAppendItem::Message(Message::user("request")),
            SessionAppendItem::Message(Message::assistant("answer")),
        ];
        items.extend_from_slice(before_source);
        let boundary = memory
            .append_entries("race", mimir_memory::SessionAppendParent::Active, &items)
            .await
            .unwrap()
            .entry_ids[1]
            .clone();
        let compaction = SessionCompaction {
            trigger,
            source_revision: memory.session_revision("race").await.unwrap(),
            source_boundary: boundary,
            usage: Usage::default(),
            messages: vec![Message::user("checkpoint summary")],
        };
        let (_, provider) = summary_capture(Duration::ZERO, "unused");
        let agent = Agent::builder()
            .provider(provider)
            .shared_memory(Arc::clone(&memory))
            .session_id("race")
            .build()
            .unwrap();
        let other = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        (agent, memory, other, compaction)
    }

    async fn assert_skipped(
        agent: &Agent,
        memory: &JsonlSessionStore,
        compaction: SessionCompaction,
    ) -> Arc<SessionProjectionSnapshot> {
        let before = memory
            .project_session("race", mimir_memory::SessionLeafTarget::Default)
            .await
            .unwrap();
        let committed = HistoryProcessor::commit(agent, &agent.event_emitter(), compaction, None)
            .await
            .unwrap();
        assert!(committed.is_none(), "the checkpoint must be skipped");
        let after = memory
            .project_session("race", mimir_memory::SessionLeafTarget::Default)
            .await
            .unwrap();
        assert!(after.latest_compaction.is_none());
        assert_eq!(after.revision(), before.revision());
        after
    }

    #[tokio::test]
    async fn checkpoint_skips_when_a_tool_finishes_after_its_source() {
        let start = mimir_types::ToolInvocationStart {
            tool_call_id: "ambient-1".into(),
            tool_name: "bash".into(),
            input: serde_json::json!({"command": "cargo test"}),
            invocation: mimir_types::ToolInvocation {
                id: "ambient-1".into(),
                start: mimir_types::ToolPresentation::new(
                    mimir_types::ToolDisplayKind::Generic,
                    "cargo test",
                ),
            },
        };
        let temp = tempfile::tempdir().unwrap();
        let (agent, memory, other, compaction) = checkpoint_race(
            &temp,
            SessionCompactionTrigger::Manual,
            &[SessionAppendItem::ToolStarted(start)],
        )
        .await;
        let Message::ToolResult(mut result) =
            Message::tool_result("ambient-1", "bash", "test result: ok", false)
        else {
            unreachable!()
        };
        result.invocation_id = Some("ambient-1".into());
        other
            .append_entries(
                "race",
                mimir_memory::SessionAppendParent::Active,
                &[SessionAppendItem::ToolFinished(result.clone())],
            )
            .await
            .unwrap();

        let after = assert_skipped(&agent, &memory, compaction).await;

        assert!(after.display_items.iter().any(|entry| matches!(
            &entry.item,
            mimir_memory::SessionDisplayItem::Message(Message::ToolResult(finished))
                if finished == &result
        )));
    }

    #[tokio::test]
    async fn plan_handoff_skips_when_another_writer_revises_the_plan() {
        let temp = tempfile::tempdir().unwrap();
        let (agent, memory, other, compaction) =
            checkpoint_race(&temp, SessionCompactionTrigger::PlanHandoff, &[]).await;
        other
            .append_entries(
                "race",
                mimir_memory::SessionAppendParent::Active,
                &[SessionAppendItem::PlanLifecycle(
                    mimir_memory::SessionPlanLifecycle {
                        artifact: mimir_types::PlanArtifactIdentity::new(
                            "plan-b",
                            "race-plan-b",
                            "Revised plan",
                        ),
                        status: mimir_memory::PlanLifecycleStatus::ReviewPending,
                        fingerprint: String::new(),
                        markdown: Some("plan B".into()),
                    },
                )],
            )
            .await
            .unwrap();

        let after = assert_skipped(&agent, &memory, compaction).await;

        assert_eq!(
            after.latest_plan_lifecycle.as_ref().map(|plan| plan.status),
            Some(mimir_memory::PlanLifecycleStatus::ReviewPending)
        );
    }

    #[tokio::test]
    async fn checkpoint_extends_input_queued_by_another_writer() {
        let temp = tempfile::tempdir().unwrap();
        let (agent, _, other, compaction) =
            checkpoint_race(&temp, SessionCompactionTrigger::Manual, &[]).await;
        let queued = crate::RunInput::new("follow-up").prompt_command(
            "prompt-follow-up",
            mimir_memory::PromptCommandStatus::Queued,
        );
        other
            .append_entries(
                "race",
                mimir_memory::SessionAppendParent::Active,
                &[SessionAppendItem::PromptCommand(queued)],
            )
            .await
            .unwrap();

        let projection = HistoryProcessor::commit(&agent, &agent.event_emitter(), compaction, None)
            .await
            .unwrap()
            .expect("queued input must not invalidate the checkpoint");

        assert!(projection.latest_compaction.is_some());
        assert_eq!(
            projection
                .pending_prompt_commands
                .iter()
                .map(|command| command.text.as_str())
                .collect::<Vec<_>>(),
            ["follow-up"]
        );
        let live = agent
            .conversation
            .messages
            .lock()
            .iter()
            .map(Message::display_text)
            .collect::<Vec<_>>();
        assert_eq!(live, ["checkpoint summary"]);
    }

    #[test]
    fn repeated_checkpoints_do_not_multiply_folded_counts() {
        let mut facts = CheckpointFacts::default();
        for index in 0..40 {
            facts.upsert_subagent(SubagentFact::from_run(&SubagentRunPresentation::new(
                format!("run-{index}"),
                "worker",
                "work",
                SubagentRunStatus::Completed,
            )));
        }
        facts.limit();
        let count: usize = facts.subagents.iter().map(|fact| fact.count).sum();
        for _ in 0..3 {
            facts = CheckpointFacts::recover(&facts.render(SessionCompactionTrigger::Automatic));
            facts.limit();
            assert_eq!(
                facts.subagents.iter().map(|fact| fact.count).sum::<usize>(),
                count
            );
        }
    }

    #[tokio::test]
    async fn hidden_subagent_context_does_not_become_task_history() {
        let message = Message::user_blocks(vec![
            ContentBlock::DisplayText {
                text: String::new(),
            },
            ContentBlock::ModelContext {
                text: "<subagent_completions><subagent_completion>done</subagent_completion></subagent_completions><session_workers_snapshot>running</session_workers_snapshot>".to_string(),
            },
        ]);
        let entry = ProjectedSessionEntry::Message(mimir_memory::ProjectedMessage {
            entry_id: "hidden-completion".to_string(),
            message,
        });
        let (summary, _) = summary_capture(Duration::ZERO, "unused");
        let mut facts = CheckpointFacts::default();

        facts
            .ingest_messages(&[entry], &summary, &test_cancellation())
            .await
            .expect("hidden subagent context should be ignored");

        assert!(facts.tasks.is_empty());
    }

    #[tokio::test]
    async fn checkpoint_uses_persisted_tool_summary_as_semantic_identity() {
        let projection = ToolOutputProjection {
            display: crate::ToolDisplayProjection {
                text: "completed".to_string(),
                availability: crate::ToolDisplayAvailability::CanonicalMessage,
            },
            model_text: "completed".to_string(),
            raw_artifact: None,
            reductions: Vec::new(),
            retention: crate::ToolRetentionFacts {
                shell: None,
                source_reads: Vec::new(),
                file_changes: Vec::new(),
                retrieval: None,
                failure: crate::ToolFailureFacts {
                    is_error: false,
                    retry_policy: "retryable".to_string(),
                    critical_lines: Vec::new(),
                },
            },
        };
        let entries = ["ue.blueprint", "ue.level"]
            .into_iter()
            .enumerate()
            .map(|(index, summary)| {
                let mut details = serde_json::Value::Null;
                projection.write_to_details(&mut details);
                let presentation = mimir_types::ToolPresentation::new(
                    mimir_tools::ToolDisplayKind::Mcp,
                    "Call remote tool",
                )
                .with_summary(summary);
                ProjectedSessionEntry::Message(mimir_memory::ProjectedMessage {
                    entry_id: format!("result-{index}"),
                    message: Message::ToolResult(mimir_types::ToolResultMessage {
                        tool_call_id: format!("call-{index}"),
                        tool_name: "mcp".into(),
                        invocation_id: Some(format!("invocation-{index}")),
                        presentation: Some(presentation),
                        display_content: vec![],
                        content: mimir_types::ToolResultContent::Text("completed".into()),
                        is_error: false,
                        details,
                        outcome: None,
                    }),
                })
            })
            .collect::<Vec<_>>();
        let (summary, _) = summary_capture(Duration::ZERO, "remote call completed");
        let mut facts = CheckpointFacts::default();

        let (_, jobs) = facts
            .ingest_messages(&entries, &summary, &test_cancellation())
            .await
            .expect("gateway results should ingest");

        assert_eq!(jobs.count, 2);
        assert_eq!(facts.tool_outcomes.len(), 2);
        assert_eq!(facts.tool_outcomes[0].tool, "ue.blueprint");
        assert_eq!(facts.tool_outcomes[1].tool, "ue.level");
    }

    #[tokio::test]
    async fn a_server_too_slow_for_summaries_is_not_asked_about_every_result() {
        let (runtime, provider) = summary_capture(Duration::from_secs(60), "late");
        let jobs = (0..40).map(|_| ("x".repeat(2_000), true)).collect();
        let (results, _) = summarize_jobs(
            &runtime,
            jobs,
            Duration::from_millis(20),
            &test_cancellation(),
        )
        .await
        .expect("timeouts fall back");
        assert_eq!(results.len(), 40);
        assert!(results.iter().all(|(result, _)| result.is_some()));
        assert!(
            provider.requests.lock().expect("capture lock").len()
                < TOOL_SUMMARY_TIMEOUTS + TOOL_SUMMARY_CONCURRENCY
        );
    }

    #[tokio::test]
    async fn summary_requests_use_model_clip_inputs_and_bound_concurrency() {
        let (runtime, provider) = summary_capture(Duration::from_millis(10), "captured facts");
        let jobs = (0..8).map(|_| ("x".repeat(2_000), true)).collect();
        let (results, slowest) =
            summarize_jobs(&runtime, jobs, Duration::from_secs(1), &test_cancellation())
                .await
                .expect("summaries should complete");
        assert!(slowest >= Duration::from_millis(10));
        assert!(
            results
                .iter()
                .all(|(result, _)| result.as_deref() == Some("captured facts"))
        );
        assert!(
            results
                .iter()
                .all(|(_, usage)| { usage.input_tokens == 7 && usage.output_tokens == 3 })
        );
        assert_eq!(
            provider.max_active.load(Ordering::SeqCst),
            TOOL_SUMMARY_CONCURRENCY
        );
        let requests = provider.requests.lock().expect("capture lock");
        assert_eq!(requests.len(), 8);
        assert!(
            requests
                .iter()
                .all(|request| request.model == "summary-model")
        );
        assert!(
            requests
                .iter()
                .all(|request| request.messages[0].model_text().chars().count()
                    <= runtime.input_char_budget(TOOL_SUMMARY_MAX_TOKENS, "") + 10)
        );
    }

    #[tokio::test]
    async fn summaries_of_text_full_of_numbers_fit_the_window() {
        let (runtime, provider) = summary_capture(Duration::ZERO, "captured facts");
        // About 25 tokens per line, so an 8,192 window holds 300 of them.
        let line = "[00012] step pack-12 ok in 34 ms, 345 files\n";
        let log = line.repeat(3_000);
        summarize_tool_response(
            Some(&runtime),
            &log,
            Duration::from_secs(1),
            &test_cancellation(),
        )
        .await
        .unwrap();
        let abandoned = [Message::user(log)];
        crate::branch_summary::summarize_branch(&runtime, &abandoned, 80_000, 512, None)
            .await
            .unwrap();
        let requests = provider.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        for request in requests.iter() {
            let lines = request.messages[0]
                .model_text()
                .matches("step pack")
                .count();
            assert!((200..300).contains(&lines), "{lines}");
        }
    }

    #[tokio::test]
    async fn concurrent_summary_results_preserve_job_order() {
        let (_, provider) = summary_capture(Duration::ZERO, "");
        let provider = SummaryCapture {
            echo_request: true,
            ..provider
        };
        let runtime = SummaryRuntime::new(
            Arc::new(provider.clone()),
            "summary-model",
            Some(512),
            ProviderOptions::default(),
            "cache-scope".to_string(),
            "session".to_string(),
        );
        let jobs = (0..8)
            .map(|index| (format!("job-{index} {}", "x".repeat(200)), true))
            .collect();
        let (results, _) =
            summarize_jobs(&runtime, jobs, Duration::from_secs(1), &test_cancellation())
                .await
                .expect("summaries should complete");
        for (index, (result, _)) in results.iter().enumerate() {
            assert!(
                result
                    .as_deref()
                    .is_some_and(|result| result.contains(&format!("job-{index}")))
            );
        }
    }

    #[tokio::test]
    async fn provider_error_uses_deterministic_fallback() {
        let (_, provider) = summary_capture(Duration::ZERO, "unused");
        let provider = SummaryCapture {
            fail: true,
            ..provider
        };
        let runtime = SummaryRuntime::new(
            Arc::new(provider),
            "summary-model",
            Some(512),
            ProviderOptions::default(),
            "cache-scope".to_string(),
            "session".to_string(),
        );
        let response = "provider failure detail ".repeat(100);
        assert_eq!(
            summarize_tool_response(
                Some(&runtime),
                &response,
                Duration::from_secs(1),
                &test_cancellation()
            )
            .await
            .expect("provider failures fall back"),
            (deterministic_response_summary(&response), Usage::default())
        );
    }

    #[tokio::test]
    async fn stream_failure_and_timeout_preserve_observed_summary_usage() {
        let temp = tempfile::tempdir().expect("usage journal tempdir");
        let journal = Arc::new(mimir_memory::UsageJournal::new(
            temp.path().join("usage.jsonl"),
        ));
        let response = "provider failure detail ".repeat(100);
        let fallback = deterministic_response_summary(&response);
        let expected_usage = Usage {
            input_tokens: 7,
            output_tokens: 3,
            total_tokens: 10,
            ..Usage::default()
        };

        for (stream_failure, stall_after_usage) in [(true, false), (false, true)] {
            let (_, provider) = summary_capture(Duration::ZERO, "unused");
            let provider = SummaryCapture {
                stream_failure,
                stall_after_usage,
                ..provider
            };
            let runtime = SummaryRuntime::new(
                Arc::new(provider),
                "summary-model",
                Some(512),
                ProviderOptions::default(),
                "cache-scope".to_string(),
                "session".to_string(),
            )
            .with_usage_recorder(crate::UsageRecorder::new(
                Some(Arc::clone(&journal)),
                "root-session".to_string(),
                "compaction-session".to_string(),
            ));

            assert_eq!(
                summarize_tool_response(
                    Some(&runtime),
                    &response,
                    Duration::from_millis(10),
                    &test_cancellation(),
                )
                .await
                .expect("summary failure should fall back"),
                (fallback.clone(), expected_usage.clone())
            );
        }

        let records = journal.load().await.expect("usage journal should load");
        assert_eq!(records.len(), 2);
        assert!(records.iter().all(|record| {
            record.source == mimir_memory::UsageSource::Compaction && record.usage == expected_usage
        }));
    }

    #[tokio::test]
    async fn checkpoint_rolls_conversation_summary_and_discoveries() {
        let (summary, provider) = summary_capture(
            Duration::ZERO,
            "## CONVERSATION SUMMARY\nFixed the clipboard paste bug by correcting the WebKit guard.\n\n## DISCOVERIES FOR FUTURE STEPS\n- cargo test -p mimir-agent needs 40s; use 60s timeouts.\n- The clipboard flag only affects WebKit rendering.",
        );
        let entries = vec![
            projected_message(
                "task",
                Message::user(
                    "<issue_description>fix clipboard paste in the WebKit composer: the guard rejects payloads above four kilobytes, which breaks pasting long log excerpts</issue_description>",
                ),
            ),
            projected_message(
                "answer",
                Message::assistant(
                    "Clipboard paste is fixed and verified. The guard now streams large payloads in bounded chunks.",
                ),
            ),
        ];
        let snapshot = active_snapshot("rolling-summary", entries);

        let (facts, usage, _) =
            CheckpointFacts::from_snapshot(&snapshot, &summary, &test_cancellation())
                .await
                .expect("summary checkpoint should prepare");

        let requests = provider.requests.lock().expect("capture lock");
        assert_eq!(requests.len(), 1);
        assert_eq!(
            requests[0].instructions.stable.as_deref(),
            Some(CONVERSATION_SUMMARY_SYSTEM_PROMPT)
        );
        assert_eq!(requests[0].temperature, Some(0.0));
        assert_eq!(requests[0].max_tokens, TOOL_SUMMARY_MAX_TOKENS);
        let input = requests[0].messages[0].model_text();
        assert!(
            input.contains(
                "Entries that are now dropping out of the verbatim history, oldest first:"
            )
        );
        assert!(input.contains("fix clipboard paste"));
        assert!(input.contains("Clipboard paste is fixed and verified."));
        drop(requests);

        assert_eq!(
            facts.conversation_summary.as_deref(),
            Some("Fixed the clipboard paste bug by correcting the WebKit guard.")
        );
        assert_eq!(
            facts.discoveries,
            [
                "cargo test -p mimir-agent needs 40s; use 60s timeouts.".to_string(),
                "The clipboard flag only affects WebKit rendering.".to_string(),
            ]
        );
        assert_eq!(usage.input_tokens, 7);
        assert_eq!(usage.output_tokens, 3);

        let rendered = facts.render(SessionCompactionTrigger::Automatic);
        assert!(rendered.contains("## CONVERSATION SUMMARY\nFixed the clipboard paste"));
        assert!(rendered.contains("## DISCOVERIES FOR FUTURE STEPS\n- cargo test"));
        assert!(rendered.contains("## UNRESOLVED WORK"));
        let recovered = CheckpointFacts::recover(&rendered);
        assert_eq!(recovered.conversation_summary, facts.conversation_summary);
        assert_eq!(recovered.discoveries, facts.discoveries);
    }

    #[test]
    fn a_checkpoint_quotes_what_an_earlier_one_dropped() {
        let checkpoint = ProjectedSessionEntry::Compaction(mimir_memory::ProjectedMessage {
            entry_id: "checkpoint".to_string(),
            message: Message::user(
                "History processor:\n\n## CURRENT TASK\n{\"request\":\"Name the code of each report.\"}\n",
            ),
        });
        let mut snapshot = active_snapshot("quoted-originals", vec![checkpoint]);
        Arc::get_mut(&mut snapshot)
            .expect("the only owner")
            .display_items = (0..30)
            .map(|index| {
                let text = format!(
                    "opening\nThe code of report {index} is K-{}\nend",
                    index * 37
                );
                super::super::evidence::tests::read(index, &text)
            })
            .collect();
        let (mut facts, _) = recover_checkpoint(&snapshot.projected_entries);
        facts.quote_originals(&snapshot, &[], 16_384);
        let rendered =
            facts.render_for(SessionCompactionTrigger::Automatic, CheckpointKind::Active);
        for index in 0..30 {
            assert!(rendered.contains(&format!("report {index} is K-{}\n", index * 37)));
        }
        // The next checkpoint reads its own quotes from the originals again.
        assert!(CheckpointFacts::recover(&rendered).evidence.is_empty());
    }

    #[tokio::test]
    async fn no_summary_is_asked_for_after_one_that_was_only_a_thought() {
        let response = "test passed ".repeat(30);
        for (text, sent) in [("Hmm, let me see", 1), ("All tests passed.", 2)] {
            let (summary, capture) = summary_capture(Duration::ZERO, text);
            for _ in 0..2 {
                let (line, _) = summarize_tool_response(
                    Some(&summary),
                    &response,
                    Duration::from_secs(1),
                    &test_cancellation(),
                )
                .await
                .expect("a line for the checkpoint");
                assert!(line.contains("passed"), "{line}");
            }
            assert_eq!(capture.requests.lock().expect("capture lock").len(), sent);
        }
    }

    #[test]
    fn a_summary_without_discoveries_is_kept() {
        assert_eq!(
            parse_conversation_summary_output("## CONVERSATION SUMMARY\nThe guard is fixed."),
            (Some("The guard is fixed.".to_string()), None)
        );
        assert_eq!(
            parse_conversation_summary_output("The guard is fixed."),
            (None, None)
        );
    }

    #[tokio::test]
    async fn conversation_summary_failure_and_empty_parse_stay_deterministic() {
        let prior = CheckpointFacts {
            conversation_summary: Some(
                "Earlier narrative preserved after a failed roll.".to_string(),
            ),
            discoveries: vec!["Earlier discovery".to_string()],
            ..CheckpointFacts::default()
        };
        let checkpoint = ProjectedSessionEntry::Compaction(mimir_memory::ProjectedMessage {
            entry_id: "checkpoint".to_string(),
            message: Message::user(prior.render(SessionCompactionTrigger::Automatic)),
        });
        let entries = vec![
            checkpoint,
            projected_message(
                "task",
                Message::user(
                    "next request: port the remaining clipboard helpers to the streaming path and verify the suite afterwards",
                ),
            ),
            projected_message(
                "answer",
                Message::assistant("next answer: the helpers are ported and the suite passes"),
            ),
        ];
        let snapshot = active_snapshot("summary-fallback", entries);

        let (_, provider) = summary_capture(Duration::ZERO, "unused");
        let failing = SummaryRuntime::new(
            Arc::new(SummaryCapture {
                fail: true,
                ..provider
            }),
            "summary-model",
            Some(512),
            ProviderOptions::default(),
            "cache-scope".to_string(),
            "session".to_string(),
        );
        let (facts, usage, _) =
            CheckpointFacts::from_snapshot(&snapshot, &failing, &test_cancellation())
                .await
                .expect("failed summary roll should keep deterministic facts");
        assert_eq!(facts.conversation_summary, prior.conversation_summary);
        assert!(facts.narrative_carried_forward);
        assert_eq!(facts.discoveries, prior.discoveries);
        assert_eq!(usage, Usage::default());

        let (empty, _) = summary_capture(Duration::ZERO, "");
        let (facts, usage, _) =
            CheckpointFacts::from_snapshot(&snapshot, &empty, &test_cancellation())
                .await
                .expect("empty summary roll should keep deterministic facts");
        assert_eq!(facts.conversation_summary, prior.conversation_summary);
        assert!(facts.narrative_carried_forward);
        assert_eq!(facts.discoveries, prior.discoveries);
        assert_eq!(
            usage,
            Usage {
                input_tokens: 7,
                output_tokens: 3,
                total_tokens: 10,
                ..Usage::default()
            }
        );

        let (plain, _) = summary_capture(Duration::ZERO, "just prose without sections");
        let (facts, _, _) = CheckpointFacts::from_snapshot(&snapshot, &plain, &test_cancellation())
            .await
            .expect("unparseable summary roll should keep deterministic facts");
        assert_eq!(facts.conversation_summary, prior.conversation_summary);
        assert!(facts.narrative_carried_forward);
        assert_eq!(facts.discoveries, prior.discoveries);
    }

    #[tokio::test]
    async fn cancelled_summary_preserves_usage_before_stream_completion() {
        let temp = tempfile::tempdir().unwrap();
        let journal = Arc::new(mimir_memory::UsageJournal::new(
            temp.path().join("usage.jsonl"),
        ));
        let (_, provider) = summary_capture(Duration::ZERO, "partial summary");
        let observed = Arc::new(tokio::sync::Notify::new());
        let resume = Arc::new(tokio::sync::Notify::new());
        let summary = SummaryRuntime::new(
            Arc::new(SummaryCapture {
                stall_after_usage: true,
                ..provider
            }),
            "summary-model",
            Some(512),
            ProviderOptions::default(),
            "cache".into(),
            "session".into(),
        )
        .with_usage_recorder(crate::UsageRecorder::new(
            Some(Arc::clone(&journal)),
            "root".into(),
            "session".into(),
        ))
        .with_usage_observation_handshake(Arc::clone(&observed), Arc::clone(&resume));
        let token = CancellationToken::new();
        let cancellation = CompressionCancellation::new(&token, &token, &token);
        let response = "result facts ".repeat(100);
        let pending = summarize_tool_response(
            Some(&summary),
            &response,
            Duration::from_secs(30),
            &cancellation,
        );
        tokio::pin!(pending);
        tokio::select! {
            () = observed.notified() => {},
            result = &mut pending => panic!("completed before usage observation: {result:?}"),
        }
        token.cancel();
        resume.notify_one();
        assert!(matches!(pending.await, Err(MimirError::Cancelled)));
        let records = journal.load().await.unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].usage.total_tokens, 10);
        assert_eq!(records[0].source, mimir_memory::UsageSource::Compaction);
    }

    #[tokio::test]
    async fn conversation_summary_usage_is_recorded_under_compaction() {
        let temp = tempfile::tempdir().expect("usage journal tempdir");
        let journal = Arc::new(mimir_memory::UsageJournal::new(
            temp.path().join("usage.jsonl"),
        ));
        let (summary, _) = summary_capture(
            Duration::ZERO,
            "## CONVERSATION SUMMARY\nkept\n## DISCOVERIES FOR FUTURE STEPS",
        );
        let summary = summary.with_usage_recorder(crate::UsageRecorder::new(
            Some(Arc::clone(&journal)),
            "root-session".to_string(),
            "compaction-session".to_string(),
        ));
        let entries = vec![
            projected_message(
                "task",
                Message::user(
                    "summarize this conversation once the migration work completes so the next session continues seamlessly",
                ),
            ),
            projected_message(
                "answer",
                Message::assistant("acknowledged, the migration summary is ready for review"),
            ),
        ];
        let snapshot = active_snapshot("summary-usage", entries);

        let (facts, usage, _) =
            CheckpointFacts::from_snapshot(&snapshot, &summary, &test_cancellation())
                .await
                .expect("summary roll should complete");

        assert_eq!(facts.conversation_summary.as_deref(), Some("kept"));
        assert_eq!(usage.total_tokens, 10);
        let records = journal.load().await.expect("usage journal should load");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].source, mimir_memory::UsageSource::Compaction);
        assert_eq!(records[0].usage.total_tokens, 10);
    }

    #[tokio::test]
    async fn active_checkpoint_rolls_summary_over_dropped_turns_only() {
        let prior = CheckpointFacts {
            conversation_summary: Some(
                "Earlier narrative: the clipboard work started.".to_string(),
            ),
            discoveries: vec!["WebKit guard is fragile".to_string()],
            ..CheckpointFacts::default()
        };
        let checkpoint = ProjectedSessionEntry::Compaction(mimir_memory::ProjectedMessage {
            entry_id: "checkpoint".to_string(),
            message: Message::user(
                prior.render_for(SessionCompactionTrigger::Automatic, CheckpointKind::Active),
            ),
        });
        let mut entries = vec![
            checkpoint,
            projected_message(
                "dropped-task",
                Message::user(
                    "please finish the paste fix by extending the WebKit guard to streamed payloads and add the regression test",
                ),
            ),
            projected_message(
                "dropped-answer",
                Message::assistant(
                    "The guard is corrected. The regression test now covers streamed payloads end to end.",
                ),
            ),
        ];
        append_large_tool_rounds(&mut entries, 0..2, "dropped output");
        let (summary, provider) = summary_capture(
            Duration::ZERO,
            "## CONVERSATION SUMMARY\nThe paste fix continued after the guard correction.\n\n## DISCOVERIES FOR FUTURE STEPS\n- Retained tool rounds stay verbatim.",
        );
        let snapshot = active_snapshot("active-rolling", entries);

        let prepared = prepare_active_checkpoint(
            snapshot,
            &summary,
            &test_cancellation(),
            None,
            ActiveCut::Refused,
            128_000,
        )
        .await
        .expect("forced active checkpoint preparation should succeed")
        .expect("forced active checkpoint should reduce history");

        assert_eq!(
            prepared.facts.conversation_summary.as_deref(),
            Some("The paste fix continued after the guard correction.")
        );
        assert_eq!(
            prepared.facts.discoveries,
            ["Retained tool rounds stay verbatim.".to_string()]
        );
        assert_eq!(prepared.usage.input_tokens, 7);
        assert!(prepared.timing.final_summary.is_some());
        assert!(prepared.timing.prepare >= prepared.timing.summary_jobs.wall);

        let requests = provider.requests.lock().expect("capture lock");
        let conversation: Vec<_> = requests
            .iter()
            .filter(|request| {
                request.instructions.stable.as_deref() == Some(CONVERSATION_SUMMARY_SYSTEM_PROMPT)
            })
            .collect();
        assert_eq!(conversation.len(), 1);
        let input = conversation[0].messages[0].model_text();
        assert!(input.contains("Summary of the conversation produced by an earlier compression:"));
        assert!(input.contains("Earlier narrative: the clipboard work started."));
        assert!(
            input.contains(
                "Entries that are now dropping out of the verbatim history, oldest first:"
            )
        );
        assert!(input.contains("please finish the paste fix"));
        assert!(input.contains("The guard is corrected."));
        // Dropped tool outputs are deterministic facts, not conversation turns.
        assert!(!input.contains("dropped output"));
    }

    #[tokio::test]
    async fn successive_checkpoints_roll_the_conversation_summary_forward() {
        let (first_summary, _) = summary_capture(
            Duration::ZERO,
            "## CONVERSATION SUMMARY\nFirst narrative.\n\n## DISCOVERIES FOR FUTURE STEPS\n- First discovery.",
        );
        let entries = vec![
            projected_message(
                "task",
                Message::user(
                    "first request: audit the clipboard module and list every path that rejects large payloads",
                ),
            ),
            projected_message(
                "answer",
                Message::assistant(
                    "first answer: three rejection sites found in the guard and composer",
                ),
            ),
        ];
        let snapshot = active_snapshot("rolling-first", entries);
        let (first, _, _) =
            CheckpointFacts::from_snapshot(&snapshot, &first_summary, &test_cancellation())
                .await
                .expect("first summary roll should complete");
        assert_eq!(
            first.conversation_summary.as_deref(),
            Some("First narrative.")
        );
        assert_eq!(first.discoveries, ["First discovery.".to_string()]);

        let (second_summary, _) = summary_capture(
            Duration::ZERO,
            "## CONVERSATION SUMMARY\nFirst narrative plus second work.\n\n## DISCOVERIES FOR FUTURE STEPS\n- Second discovery.",
        );
        let checkpoint = ProjectedSessionEntry::Compaction(mimir_memory::ProjectedMessage {
            entry_id: "checkpoint".to_string(),
            message: Message::user(first.render(SessionCompactionTrigger::Automatic)),
        });
        let entries = vec![
            checkpoint,
            projected_message(
                "task2",
                Message::user(
                    "second request: patch the composer rejection site first and report the outcome",
                ),
            ),
            projected_message(
                "answer2",
                Message::assistant(
                    "second answer: the composer site is patched and covered by tests",
                ),
            ),
        ];
        let snapshot = active_snapshot("rolling-second", entries);
        let (second, _, _) =
            CheckpointFacts::from_snapshot(&snapshot, &second_summary, &test_cancellation())
                .await
                .expect("second summary roll should complete");
        assert_eq!(
            second.conversation_summary.as_deref(),
            Some("First narrative plus second work.")
        );
        assert_eq!(second.discoveries, ["Second discovery.".to_string()]);
    }

    #[tokio::test]
    async fn trivial_turn_deltas_skip_the_summary_call() {
        let (summary, provider) =
            summary_capture(Duration::ZERO, "## CONVERSATION SUMMARY\nignored");
        let prior = CheckpointFacts {
            conversation_summary: Some("Prior narrative rolls forward.".to_string()),
            discoveries: vec!["Prior discovery".to_string()],
            ..CheckpointFacts::default()
        };
        let checkpoint = ProjectedSessionEntry::Compaction(mimir_memory::ProjectedMessage {
            entry_id: "checkpoint".to_string(),
            message: Message::user(prior.render(SessionCompactionTrigger::Automatic)),
        });
        let entries = vec![
            checkpoint,
            projected_message("task", Message::user("continue")),
            projected_message("answer", Message::assistant("done")),
        ];
        let snapshot = active_snapshot("trivial-delta", entries);

        let (facts, usage, timing) =
            CheckpointFacts::from_snapshot(&snapshot, &summary, &test_cancellation())
                .await
                .expect("trivial delta should prepare");

        assert!(provider.requests.lock().expect("capture lock").is_empty());
        assert_eq!(timing.summary_jobs.count, 0);
        assert_eq!(timing.final_summary, None);
        assert_eq!(
            facts.conversation_summary.as_deref(),
            Some("Prior narrative rolls forward.")
        );
        assert_eq!(facts.discoveries, ["Prior discovery".to_string()]);
        assert_eq!(usage, Usage::default());
    }

    #[tokio::test]
    async fn in_flight_cancellation_wakes_for_every_signal() {
        for signal in 0..3 {
            let hard = CancellationToken::new();
            let graceful = CancellationToken::new();
            let shutdown = CancellationToken::new();
            let cancellation = CompressionCancellation::new(&hard, &graceful, &shutdown);
            let waiting = tokio::spawn(async move {
                cancellation.cancelled().await;
                cancellation.check()
            });
            tokio::task::yield_now().await;
            match signal {
                0 => hard.cancel(),
                1 => graceful.cancel(),
                _ => shutdown.cancel(),
            }
            assert!(matches!(waiting.await, Ok(Err(MimirError::Cancelled))));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn before_run_checkpoint_uses_existing_hard_deadline() {
        let (_, provider) = summary_capture(Duration::ZERO, "unused");
        let agent = Agent::builder()
            .provider(provider)
            .memory(mimir_memory::JsonlSessionStore::temporary())
            .session_id("before-run-deadline")
            .build()
            .expect("agent should build");
        let processor = &agent.runtime.history_compression;
        let task_cancel = CancellationToken::new();
        let task_signal = task_cancel.clone();
        *processor.preparation.lock() = Some(PreparationTask {
            cancellation: task_cancel,
            handle: tokio::spawn(async move {
                task_signal.cancelled().await;
                Err(MimirError::Cancelled)
            }),
        });
        let run_cancel = CancellationToken::new();
        let graceful_cancel = CancellationToken::new();
        let event_tx = agent.event_emitter();
        let observed = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = Arc::clone(&observed);
        let _registration = agent.observation_broker().observe(
            crate::ObservationOwner::native("before-run-deadline"),
            move |observation| {
                let sink = Arc::clone(&sink);
                async move {
                    sink.lock().unwrap().push(observation.event);
                    Ok(())
                }
            },
        );
        let window = crate::ExecutionWindow::new(
            Duration::from_secs(10),
            crate::ExecutionBudgetSource::ConfiguredRoot,
        );
        let execution = ExecutionController::new(Some(&window));

        processor
            .process_before_run(
                &agent,
                &event_tx,
                &run_cancel,
                &graceful_cancel,
                &execution,
                &Message::user("next ".repeat(100_000)),
            )
            .await
            .expect("deadline exhaustion should skip prior checkpoint work");

        agent.observation_broker().drain().await;

        assert_eq!(execution.snapshot().elapsed_ms, 10_000);
        assert_eq!(
            reports(&observed.lock().unwrap()),
            [
                (HistoryCheckpointPhase::Running, None),
                (
                    HistoryCheckpointPhase::Skipped,
                    Some("checkpoint reached the hard deadline before the run".into())
                ),
            ]
        );
    }

    fn reports(events: &[SessionEvent]) -> Vec<(HistoryCheckpointPhase, Option<String>)> {
        events
            .iter()
            .filter_map(|event| match event {
                SessionEvent::Context(ContextEvent::Checkpoint(event)) => {
                    Some((event.phase, event.reason.clone()))
                }
                _ => None,
            })
            .collect()
    }

    #[tokio::test(start_paused = true)]
    async fn only_a_slow_preparation_is_announced_and_what_comes_to_nothing_is_taken_back() {
        use HistoryCheckpointPhase::{Failed, Running, Skipped};
        let (quick, slow) = (Duration::from_millis(100), Duration::from_secs(20));
        let failed = || Err(MimirError::Config("no summary".into()));
        let cases = [
            (quick, Ok(false), vec![]),
            (quick, Ok(true), vec![Running]),
            (quick, Err(MimirError::Cancelled), vec![]),
            (quick, failed(), vec![]),
            // The caller reports why nothing is applied.
            (slow, Ok(false), vec![Running]),
            (slow, Ok(true), vec![Running]),
            (slow, Err(MimirError::Cancelled), vec![Running, Skipped]),
            (slow, failed(), vec![Running, Failed]),
        ];
        for (time, outcome, expected) in cases {
            let name = format!("{outcome:?} after {time:?}");
            let broker = crate::SessionObservationBroker::default();
            let observed = Arc::new(Mutex::new(Vec::new()));
            let sink = Arc::clone(&observed);
            let owner = crate::ObservationOwner::native("announced");
            let _registration = broker.observe(owner, move |observation| {
                sink.lock().unwrap().push(observation.event);
                std::future::ready(Ok(()))
            });
            let event_tx = crate::SessionEventEmitter::activity(
                broker.clone(),
                "announced".into(),
                "test".into(),
            );
            let preparation = async {
                tokio::time::sleep(time).await;
                outcome
            };
            let cancellation = test_cancellation();
            let ready = |ready: &bool| *ready;
            let _ = announced(&event_tx, None, None, &cancellation, ready, preparation).await;
            broker.drain().await;
            let seen = reports(&observed.lock().unwrap());
            let phases = seen.into_iter().map(|(phase, _)| phase);
            assert_eq!(phases.collect::<Vec<_>>(), expected, "{name}");
        }
    }

    #[tokio::test]
    async fn failed_background_preparation_does_not_reject_automatic_processing() {
        let (_, provider) = summary_capture(Duration::ZERO, "unused");
        let agent = Agent::builder()
            .provider(provider)
            .memory(mimir_memory::JsonlSessionStore::temporary())
            .session_id("failed-background-preparation")
            .build()
            .expect("agent should build");
        let processor = &agent.runtime.history_compression;
        *processor.preparation.lock() = Some(PreparationTask::new(tokio::spawn(async {
            Err(MimirError::Config("background failure".to_string()))
        })));
        let cancellation = test_cancellation();

        assert!(matches!(
            processor
                .prepared_checkpoint(&agent, SessionCompactionTrigger::Automatic, &cancellation,)
                .await
                .expect("automatic preparation failures should be discarded"),
            PreparedCandidate::NotEligible
        ));
        assert!(matches!(
            processor
                .prepared_checkpoint(&agent, SessionCompactionTrigger::Automatic, &cancellation,)
                .await
                .expect("the next automatic processing attempt should proceed"),
            PreparedCandidate::NotEligible
        ));
    }

    #[test]
    fn checkpoint_floor_requires_minimum_savings() {
        let floor = MIN_CHECKPOINT_SAVINGS_CHARS;
        assert!(!checkpoint_reducing(1_000, 1_000, false, floor));
        assert!(!checkpoint_reducing(1_000, 1_000, true, floor));
        assert!(!checkpoint_reducing(1_000, 1_000 + floor - 1, false, floor));
        assert!(checkpoint_reducing(1_000, 1_000 + floor, false, floor));
        assert!(checkpoint_reducing(999, 1_000, true, floor));
        let big = 1_000 + OVERSIZED_OBSERVATION_CHARS;
        assert!(!checkpoint_reducing(
            big - MIN_CHECKPOINT_SAVINGS_CHARS_BIG + 1,
            big,
            false,
            floor
        ));
        assert!(checkpoint_reducing(
            big - MIN_CHECKPOINT_SAVINGS_CHARS_BIG,
            big,
            false,
            floor
        ));
    }

    #[test]
    fn checkpoint_savings_floor_scales_with_context_window() {
        assert_eq!(checkpoint_savings_floor(0), 0);
        assert_eq!(checkpoint_savings_floor(10_000), 5_000);
        assert_eq!(
            checkpoint_savings_floor(60_000),
            MIN_CHECKPOINT_SAVINGS_CHARS
        );
        assert_eq!(
            checkpoint_savings_floor(1_000_000),
            MIN_CHECKPOINT_SAVINGS_CHARS
        );
    }

    #[test]
    fn terminal_candidate_applies_floor_only_to_automatic_checkpoints() {
        let entries = vec![projected_message("m1", Message::user("x".repeat(20_000)))];
        let current = active_snapshot("candidate-floor", entries);
        let prepared = || PreparedCheckpoint {
            source_revision: current.revision(),
            source_boundary: "boundary".to_string(),
            observation_messages: Vec::new(),
            facts: CheckpointFacts::default(),
            usage: Usage::default(),
            kind: CheckpointKind::Completed,
            status: None,
            represented_observation_sequence: None,
            timing: CheckpointTiming::default(),
        };
        // Automatic checkpoints refuse a marginal rewrite that would kill the warm prompt prefix cache.
        assert!(matches!(
            terminal_candidate(
                prepared(),
                &current,
                SessionCompactionTrigger::Automatic,
                128_000
            ),
            PreparedCandidate::BelowFloor("insufficient final savings")
        ));
        assert!(matches!(
            terminal_candidate(
                prepared(),
                &current,
                SessionCompactionTrigger::Manual,
                128_000
            ),
            PreparedCandidate::Ready(_)
        ));
    }

    #[tokio::test]
    async fn active_checkpoint_savings_floor_gates_proactive_cuts() {
        // Cutting one of two large rounds keeps the other, so projected savings stay below the floor.
        let mut entries = Vec::new();
        append_large_tool_rounds(&mut entries, 0..2, "floor output");
        let (summary, _) = summary_capture(Duration::ZERO, "");
        let snapshot = active_snapshot("active-floor", entries);

        let forced = prepare_active_checkpoint(
            Arc::clone(&snapshot),
            &summary,
            &test_cancellation(),
            None,
            ActiveCut::Refused,
            128_000,
        )
        .await
        .expect("forced active checkpoint preparation should succeed")
        .expect("forced active checkpoint should reduce history");
        drop(forced);

        let proactive = prepare_active_checkpoint(
            snapshot,
            &summary,
            &test_cancellation(),
            None,
            ActiveCut::Proactive,
            128_000,
        )
        .await
        .expect("floor-gated active checkpoint preparation should succeed");
        assert!(proactive.is_none());
    }

    #[tokio::test]
    async fn a_round_the_model_replied_to_folds_when_there_is_no_room() {
        let mut entries = vec![projected_message("task", Message::user("active task"))];
        append_large_tool_rounds(&mut entries, 0..1, "seen output");
        for replied in [false, true] {
            if replied {
                entries.push(projected_message(
                    "cut",
                    Message::assistant("Now I see that"),
                ));
            }
            let (summary, _) = summary_capture(Duration::ZERO, "");
            let prepared = prepare_active_checkpoint(
                active_snapshot("replied-round", entries.clone()),
                &summary,
                &test_cancellation(),
                None,
                ActiveCut::Pressed,
                8_192,
            )
            .await
            .expect("active checkpoint preparation should succeed");
            assert_eq!(prepared.is_some(), replied);
            if let Some(prepared) = prepared {
                let kept = prepared.observation_messages;
                assert!(
                    matches!(kept.as_slice(), [Message::Assistant(_)]),
                    "{kept:?}"
                );
            }
        }
    }

    #[tokio::test]
    async fn written_files_count_as_checkpoint_savings() {
        let mut entries = vec![projected_message("task", Message::user("active task"))];
        for index in 0..8 {
            let call_id = format!("call-{index}");
            entries.push(projected_message(
                &call_id,
                Message::assistant_blocks(vec![ContentBlock::ToolCall {
                    raw_arguments: None,
                    invocation: None,
                    id: call_id.clone(),
                    name: "write_file".to_string(),
                    arguments: serde_json::json!({
                        "path": format!("out_{index}.txt"),
                        "content": "word ".repeat(1_800),
                    }),
                    provider_data: serde_json::Value::Null,
                    provider_metadata: ProviderMetadata::default(),
                }]),
            ));
            entries.push(projected_message(
                &format!("result-{index}"),
                Message::tool_result(&call_id, "write_file", "Wrote the file", false),
            ));
        }
        // From 64k on the start of a checkpoint counts text alone.
        for (window, boundary) in [(32_768, Some("result-6")), (131_072, None)] {
            let (summary, _) = summary_capture(Duration::ZERO, "");
            let prepared = prepare_active_checkpoint(
                active_snapshot("written-files", entries.clone()),
                &summary,
                &test_cancellation(),
                None,
                ActiveCut::Proactive,
                window,
            )
            .await
            .expect("active checkpoint preparation should succeed");
            let folded = prepared.map(|checkpoint| checkpoint.source_boundary);
            assert_eq!(folded.as_deref(), boundary);
        }
    }

    #[tokio::test]
    async fn panicked_background_preparation_does_not_reject_automatic_processing() {
        let (_, provider) = summary_capture(Duration::ZERO, "unused");
        let agent = Agent::builder()
            .provider(provider)
            .memory(mimir_memory::JsonlSessionStore::temporary())
            .session_id("panicked-background-preparation")
            .build()
            .expect("agent should build");
        let processor = &agent.runtime.history_compression;
        *processor.preparation.lock() = Some(PreparationTask::new(tokio::spawn(async {
            panic!("background preparation panic");
            #[expect(unreachable_code, reason = "the task intentionally panics")]
            Err(MimirError::Config("unreachable".to_string()))
        })));

        assert!(matches!(
            processor
                .prepared_checkpoint(
                    &agent,
                    SessionCompactionTrigger::Automatic,
                    &test_cancellation(),
                )
                .await
                .expect("automatic preparation panics should be discarded"),
            PreparedCandidate::NotEligible
        ));
    }

    #[tokio::test]
    async fn manual_processing_reports_background_preparation_failure() {
        let (_, provider) = summary_capture(Duration::ZERO, "unused");
        let agent = Agent::builder()
            .provider(provider)
            .memory(mimir_memory::JsonlSessionStore::temporary())
            .session_id("manual-background-failure")
            .build()
            .expect("agent should build");
        let processor = &agent.runtime.history_compression;
        *processor.preparation.lock() = Some(PreparationTask::new(tokio::spawn(async {
            Err(MimirError::Config("background failure".to_string()))
        })));

        assert!(matches!(
            processor
                .prepared_checkpoint(
                    &agent,
                    SessionCompactionTrigger::Manual,
                    &test_cancellation(),
                )
                .await,
            Err(MimirError::Config(message)) if message == "background failure"
        ));
    }

    #[tokio::test]
    async fn dropping_agent_aborts_background_preparation() {
        struct DropSignal(Option<tokio::sync::oneshot::Sender<()>>);

        impl Drop for DropSignal {
            fn drop(&mut self) {
                if let Some(tx) = self.0.take() {
                    let _ = tx.send(());
                }
            }
        }

        let (_, provider) = summary_capture(Duration::ZERO, "unused");
        let agent = Agent::builder()
            .provider(provider)
            .memory(mimir_memory::JsonlSessionStore::temporary())
            .session_id("agent-drop-preparation")
            .build()
            .expect("agent should build");
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (dropped_tx, dropped_rx) = tokio::sync::oneshot::channel();
        *agent.runtime.history_compression.preparation.lock() =
            Some(PreparationTask::new(tokio::spawn(async move {
                let _drop_signal = DropSignal(Some(dropped_tx));
                let _ = started_tx.send(());
                std::future::pending::<Result<PreparedCheckpoint>>().await
            })));
        started_rx
            .await
            .expect("background preparation should start");

        drop(agent);

        tokio::time::timeout(Duration::from_secs(1), dropped_rx)
            .await
            .expect("dropping the agent should promptly abort preparation")
            .expect("background preparation should be dropped");
    }

    #[tokio::test]
    async fn a_queued_prompt_keeps_the_background_preparation() {
        let (_, provider) = summary_capture(Duration::ZERO, "unused");
        let agent = Agent::builder()
            .provider(provider)
            .memory(mimir_memory::JsonlSessionStore::temporary())
            .session_id("queued-prompt")
            .build()
            .expect("agent should build");
        let store = memory(&agent).expect("the agent has a store");
        let append = async |item| {
            store
                .append_entries(
                    "queued-prompt",
                    mimir_memory::SessionAppendParent::Active,
                    &[item],
                )
                .await
                .expect("the entry should be stored");
        };
        append(SessionAppendItem::Message(Message::user("request"))).await;
        let source_revision = store.session_revision("queued-prompt").await.unwrap();
        let queued = crate::RunInput::new("next")
            .prompt_command("prompt-next", mimir_memory::PromptCommandStatus::Queued);
        let reused = async || {
            let prepared = PreparedCheckpoint {
                source_revision: source_revision.clone(),
                source_boundary: "background".to_string(),
                observation_messages: Vec::new(),
                facts: CheckpointFacts::default(),
                usage: Usage::default(),
                kind: CheckpointKind::Completed,
                status: None,
                represented_observation_sequence: None,
                timing: CheckpointTiming::default(),
            };
            let processor = &agent.runtime.history_compression;
            *processor.preparation.lock() =
                Some(PreparationTask::new(tokio::spawn(async { Ok(prepared) })));
            let candidate = processor
                .prepared_checkpoint(
                    &agent,
                    SessionCompactionTrigger::Manual,
                    &test_cancellation(),
                )
                .await
                .expect("the preparation should settle");
            matches!(candidate, PreparedCandidate::Ready(prepared) if prepared.source_boundary == "background")
        };

        append(SessionAppendItem::PromptCommand(queued)).await;
        assert!(reused().await);
        append(SessionAppendItem::Message(Message::user(
            "edited elsewhere",
        )))
        .await;
        assert!(!reused().await);
    }

    #[tokio::test]
    async fn cancelled_wait_settles_background_preparation() {
        let (_, provider) = summary_capture(Duration::ZERO, "unused");
        let agent = Agent::builder()
            .provider(provider)
            .memory(mimir_memory::JsonlSessionStore::temporary())
            .session_id("preparation-cancellation")
            .build()
            .expect("agent should build");
        let processor = &agent.runtime.history_compression;
        let task_cancel = CancellationToken::new();
        let task_signal = task_cancel.clone();
        *processor.preparation.lock() = Some(PreparationTask {
            cancellation: task_cancel,
            handle: tokio::spawn(async move {
                task_signal.cancelled().await;
                Err(MimirError::Cancelled)
            }),
        });
        let cancel = CancellationToken::new();
        cancel.cancel();
        let cancellation = CompressionCancellation::new(&cancel, &cancel, &cancel);

        assert!(matches!(
            processor
                .prepared_checkpoint(&agent, SessionCompactionTrigger::Automatic, &cancellation,)
                .await,
            Err(MimirError::Cancelled)
        ));
        assert!(processor.preparation.lock().is_none());
    }

    #[tokio::test]
    async fn timeout_empty_and_cancellation_are_deterministic() {
        let response = "failure detail ".repeat(200);
        let fallback = deterministic_response_summary(&response);
        let (slow, _) = summary_capture(Duration::from_millis(30), "late");
        assert_eq!(
            summarize_tool_response(
                Some(&slow),
                &response,
                Duration::from_millis(1),
                &test_cancellation()
            )
            .await
            .expect("timeout falls back"),
            (fallback.clone(), Usage::default())
        );
        let temp = tempfile::tempdir().expect("usage journal tempdir");
        let journal = Arc::new(mimir_memory::UsageJournal::new(
            temp.path().join("usage.jsonl"),
        ));
        let (empty, _) = summary_capture(Duration::ZERO, "");
        let empty = empty.with_usage_recorder(crate::UsageRecorder::new(
            Some(Arc::clone(&journal)),
            "root-session".to_string(),
            "compaction-session".to_string(),
        ));
        assert_eq!(
            summarize_tool_response(
                Some(&empty),
                &response,
                Duration::from_secs(1),
                &test_cancellation()
            )
            .await
            .expect("empty falls back"),
            (
                fallback,
                Usage {
                    input_tokens: 7,
                    output_tokens: 3,
                    total_tokens: 10,
                    ..Usage::default()
                }
            )
        );
        let token = CancellationToken::new();
        token.cancel();
        let cancelled = CompressionCancellation::new(&token, &token, &token);
        assert!(matches!(
            summarize_tool_response(Some(&empty), &response, Duration::from_secs(1), &cancelled)
                .await,
            Err(MimirError::Cancelled)
        ));

        let after_response_token = CancellationToken::new();
        let after_response_cancel = CompressionCancellation::new(
            &after_response_token,
            &after_response_token,
            &after_response_token,
        );
        let usage_observed = Arc::new(tokio::sync::Notify::new());
        let resume_completion = Arc::new(tokio::sync::Notify::new());
        let (after_response, _) = summary_capture(Duration::ZERO, "");
        let after_response = after_response
            .with_usage_recorder(crate::UsageRecorder::new(
                Some(Arc::clone(&journal)),
                "root-session".to_string(),
                "compaction-session".to_string(),
            ))
            .with_usage_observation_handshake(
                Arc::clone(&usage_observed),
                Arc::clone(&resume_completion),
            );
        let completion = summarize_tool_response(
            Some(&after_response),
            &response,
            Duration::from_secs(1),
            &after_response_cancel,
        );
        tokio::pin!(completion);
        tokio::select! {
            () = usage_observed.notified() => {}
            result = &mut completion => {
                panic!("summary completed before the usage observation handshake: {result:?}");
            }
        }
        after_response_token.cancel();
        resume_completion.notify_one();
        assert!(matches!(completion.await, Err(MimirError::Cancelled)));

        let records = journal.load().await.expect("usage journal should load");
        assert_eq!(records.len(), 2);
        assert!(
            records
                .iter()
                .all(|record| record.source == mimir_memory::UsageSource::Compaction)
        );
        assert_eq!(records[0].usage.total_tokens, 10);
        assert_eq!(records[1].usage.total_tokens, 10);
    }

    fn task(index: usize) -> TaskFact {
        TaskFact {
            request: format!("task-{index}"),
            follow_ups: vec![FollowUpFact {
                prompt: format!("update-{index}"),
                response: Some(format!("update-answer-{index}")),
            }],
            outcome: Some(format!("answer-{index}")),
        }
    }

    #[test]
    fn two_checkpoint_cycles_keep_older_actionable_facts_and_normalized_command() {
        let mut facts = CheckpointFacts::default();
        facts.tasks.push(TaskFact {
            request: "older task".to_string(),
            follow_ups: Vec::new(),
            outcome: Some("older actionable outcome".to_string()),
        });
        facts.merge_command(CommandFact {
            command: normalize_command("cargo   test -p demo"),
            count: 1,
            exit_code: Some(0),
            timed_out: false,
            outcome: "tests passed".to_string(),
            failures: Vec::new(),
        });
        let mut recovered =
            CheckpointFacts::recover(&facts.render(SessionCompactionTrigger::Automatic));
        recovered.tasks.push(TaskFact {
            request: "later task".to_string(),
            follow_ups: Vec::new(),
            outcome: Some("later outcome".to_string()),
        });
        recovered.merge_command(CommandFact {
            command: normalize_command(" cargo test   -p demo "),
            count: 1,
            exit_code: Some(0),
            timed_out: false,
            outcome: "tests passed again".to_string(),
            failures: Vec::new(),
        });
        let final_facts =
            CheckpointFacts::recover(&recovered.render(SessionCompactionTrigger::Automatic));
        assert_eq!(final_facts.tasks.len(), 2);
        assert_eq!(
            final_facts.tasks[0].outcome.as_deref(),
            Some("older actionable outcome")
        );
        assert_eq!(final_facts.commands[0].command, "cargo test -p demo");
        assert_eq!(final_facts.commands[0].count, 2);
        assert_eq!(final_facts.commands[0].outcome, "tests passed again");
    }

    #[test]
    fn the_newest_run_of_a_repeated_command_stays() {
        let mut facts = CheckpointFacts::default();
        let mut run = |command: &str, outcome: &str| {
            facts.merge_command(CommandFact {
                command: command.to_string(),
                count: 1,
                exit_code: Some(0),
                timed_out: false,
                outcome: outcome.to_string(),
                failures: Vec::new(),
            });
        };
        run("pytest", "2 failed");
        for index in 0..COMMANDS {
            run(&format!("command-{index}"), "done");
        }
        run("pytest", "all passed");
        facts.limit();
        let newest = facts.commands.last().expect("commands stay");
        assert_eq!((newest.command.as_str(), newest.count), ("pytest", 2));
        assert_eq!(newest.outcome, "all passed");
        assert_eq!(facts.commands.len(), COMMANDS);
    }

    #[test]
    fn checkpoint_recovery_skips_every_embedded_compaction_message() {
        let summary = Message::user_with_details(
            CheckpointFacts {
                tasks: vec![task(0)],
                ..CheckpointFacts::default()
            }
            .render(SessionCompactionTrigger::Automatic),
            serde_json::json!({"subagent_ingestion_boundary":{"entry":"prior-entry","command":"prior-command"}}),
        );
        assert!(!summary.model_text().contains("prior-entry"));
        let entries = vec![
            ProjectedSessionEntry::Compaction(mimir_memory::ProjectedMessage {
                entry_id: "checkpoint".to_string(),
                message: summary,
            }),
            ProjectedSessionEntry::Compaction(mimir_memory::ProjectedMessage {
                entry_id: "checkpoint".to_string(),
                message: Message::assistant("raw observation"),
            }),
            ProjectedSessionEntry::Message(mimir_memory::ProjectedMessage {
                entry_id: "incoming".to_string(),
                message: Message::user("incoming task"),
            }),
        ];

        let (facts, raw) = recover_checkpoint(&entries);

        assert_eq!(facts.tasks, [task(0)]);
        assert_eq!(
            facts.subagent_entry_boundary.as_deref(),
            Some("prior-entry")
        );
        assert_eq!(
            facts.subagent_command_boundary.as_deref(),
            Some("prior-command")
        );
        assert_eq!(raw.len(), 1);
        assert_eq!(raw[0].message(), Message::user("incoming task"));
    }

    #[test]
    fn manual_checkpoint_keeps_ten_descriptions_and_five_full_tasks() {
        let facts = CheckpointFacts {
            tasks: (0..12).map(task).collect(),
            ..CheckpointFacts::default()
        };
        let recovered = CheckpointFacts::recover(&facts.render(SessionCompactionTrigger::Manual));
        assert_eq!(recovered.tasks.len(), MANUAL_TASK_DESCRIPTIONS);
        assert_eq!(recovered.tasks[0].request, "task-2");
        assert!(
            recovered.tasks[..5]
                .iter()
                .all(|task| task.outcome.is_none())
        );
        assert!(
            recovered.tasks[5..]
                .iter()
                .all(|task| task.outcome.is_some())
        );
    }

    #[test]
    fn rendered_checkpoint_omits_persistence_metadata_and_keeps_footer() {
        let facts = CheckpointFacts {
            viewed_code: vec![ViewedCodeFact {
                path: "src/lib.rs".to_string(),
                start_line: Some(1),
                end_line: Some(2),
                lines: 2,
                content: "let value = 1;".to_string(),
                changed_since_viewed: false,
            }],
            changes: vec![ChangeFact {
                path: "src/lib.rs".to_string(),
                status: "Modified".to_string(),
                additions: Some(1),
                deletions: Some(0),
            }],
            ..CheckpointFacts::default()
        };
        let rendered = facts.render(SessionCompactionTrigger::Automatic);
        for forbidden in [
            "checkpoint_id",
            "source_revision",
            "run_id",
            "fingerprint",
            "duration_ms",
            "cwd",
            "replacements",
        ] {
            assert!(!rendered.contains(forbidden), "rendered {forbidden}");
        }
        assert!(rendered.ends_with(UNRESOLVED_FOOTER));
    }

    #[test]
    fn previous_tasks_keep_newest_records_in_chronological_order_under_pressure() {
        let facts = CheckpointFacts {
            tasks: (0..400)
                .map(|index| TaskFact {
                    request: format!("task-{index}-{}", "x".repeat(TASK_RECORD_CHARS)),
                    follow_ups: Vec::new(),
                    outcome: None,
                })
                .collect(),
            ..CheckpointFacts::default()
        };
        let recovered =
            CheckpointFacts::recover(&facts.render(SessionCompactionTrigger::Automatic));
        assert!(recovered.tasks.len() < 400);
        assert!(
            !recovered
                .tasks
                .iter()
                .any(|task| task.request.starts_with("task-0-"))
        );
        assert!(
            recovered
                .tasks
                .last()
                .is_some_and(|task| task.request.starts_with("task-399-"))
        );
        let indexes = recovered
            .tasks
            .iter()
            .map(|task| {
                task.request
                    .strip_prefix("task-")
                    .and_then(|request| request.split_once('-'))
                    .and_then(|(index, _)| index.parse::<usize>().ok())
                    .expect("task index should remain intact")
            })
            .collect::<Vec<_>>();
        assert!(indexes.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn oversized_previous_task_record_is_bounded() {
        let facts = CheckpointFacts {
            tasks: vec![
                TaskFact {
                    request: "request".repeat(TASK_RECORD_CHARS),
                    follow_ups: (0..3)
                        .map(|_| FollowUpFact {
                            prompt: "update".repeat(TASK_RECORD_CHARS),
                            response: None,
                        })
                        .collect(),
                    outcome: Some("answer".repeat(TASK_RECORD_CHARS)),
                },
                TaskFact {
                    request: "newer task".to_string(),
                    follow_ups: Vec::new(),
                    outcome: None,
                },
            ],
            ..CheckpointFacts::default()
        };
        let rendered = facts.render(SessionCompactionTrigger::Automatic);
        let record = rendered
            .lines()
            .find(|line| line.starts_with('{'))
            .expect("task record should render");
        assert!(record.chars().count() <= TASK_RECORD_CHARS);
        serde_json::from_str::<TaskFact>(record).expect("bounded task record remains valid JSON");
    }
    #[test]
    fn oversized_sections_keep_newest_failures_changes_and_footer() {
        let facts = CheckpointFacts {
            commands: (0..COMMANDS)
                .map(|index| CommandFact {
                    command: format!("command-{index}"),
                    count: 1,
                    exit_code: Some(1),
                    timed_out: false,
                    outcome: format!("outcome-{index}-{}", "x".repeat(3_500)),
                    failures: vec![format!("failure-{index}")],
                })
                .collect(),
            changes: (0..CHANGE_BLOCKS)
                .map(|index| ChangeFact {
                    path: format!("newest-{index}.rs"),
                    status: format!("modified-{index}-{}", "x".repeat(3_500)),
                    additions: Some(index as u64),
                    deletions: Some(0),
                })
                .collect(),
            ..CheckpointFacts::default()
        };

        let rendered = facts.render(SessionCompactionTrigger::Automatic);
        let recovered = CheckpointFacts::recover(&rendered);

        assert!(rendered.ends_with(UNRESOLVED_FOOTER));
        assert!(recovered.commands.last().is_some_and(|command| {
            command.command == format!("command-{}", COMMANDS - 1)
                && command.failures == [format!("failure-{}", COMMANDS - 1)]
        }));
        assert_eq!(
            recovered.changes.last().map(|change| change.path.as_str()),
            Some("newest-4.rs")
        );
    }
    fn projected_message(id: &str, message: Message) -> ProjectedSessionEntry {
        ProjectedSessionEntry::Message(mimir_memory::ProjectedMessage {
            entry_id: id.to_string(),
            message,
        })
    }

    fn active_snapshot(
        session_id: &str,
        entries: Vec<ProjectedSessionEntry>,
    ) -> Arc<SessionProjectionSnapshot> {
        let model_messages = entries.iter().map(ProjectedSessionEntry::message).collect();
        Arc::new(SessionProjectionSnapshot {
            session_id: session_id.to_string(),
            generation: 1,
            active_leaf: mimir_memory::SessionLeafTarget::Entry(
                entries
                    .last()
                    .map_or_else(|| "root".to_string(), |entry| entry.entry_id().to_string()),
            ),
            projected_entries: entries,
            latest_compaction: None,
            model_messages,
            display_items: Vec::new(),
            mode: None,

            branch_state: None,
            plan_lifecycle: None,
            latest_plan_lifecycle: None,
            pending_prompt_commands: Vec::new(),

            goal: None,
            prompt_commands: Vec::new(),
            run_lifecycles: Vec::new(),
            latest_terminal_run: None,
            run_lifecycle: None,
            file_context_records: Vec::new(),
            workspace_runtime_state: mimir_types::WorkspaceRuntimeState::default(),
            transcript_counts: mimir_memory::SessionTranscriptCounts::default(),
            usage: mimir_types::Usage::default(),
            updated_at: None,
        })
    }

    fn append_large_tool_rounds(
        entries: &mut Vec<ProjectedSessionEntry>,
        indexes: std::ops::Range<usize>,
        label: &str,
    ) {
        for index in indexes {
            let call_id = format!("call-{index}");
            entries.push(projected_message(
                &call_id,
                tool_call_message(&call_id, "shell"),
            ));
            entries.push(projected_message(
                &format!("result-{index}"),
                Message::tool_result(
                    &call_id,
                    "shell",
                    format!("{label} {index} {}", "x".repeat(12_000)),
                    false,
                ),
            ));
        }
    }

    fn active_checkpoint_entries(prepared: PreparedCheckpoint) -> Vec<ProjectedSessionEntry> {
        let checkpoint_message = Message::user(
            prepared
                .facts
                .render_for(SessionCompactionTrigger::Automatic, CheckpointKind::Active),
        );
        let checkpoint_messages = std::iter::once(checkpoint_message)
            .chain(prepared.observation_messages)
            .collect::<Vec<_>>();
        checkpoint_messages
            .into_iter()
            .map(|message| {
                ProjectedSessionEntry::Compaction(mimir_memory::ProjectedMessage {
                    entry_id: "checkpoint-1".to_string(),
                    message,
                })
            })
            .collect()
    }

    fn assert_answered_follow_up(facts: &CheckpointFacts, prompt: &str, response: &str) {
        assert_eq!(
            facts.tasks[0].follow_ups,
            [FollowUpFact {
                prompt: prompt.to_string(),
                response: Some(response.to_string()),
            }]
        );
    }

    #[tokio::test]
    async fn answered_realtime_follow_up_survives_two_active_checkpoints_for_finalization() {
        let prompt = "does the env flag affect clipboard access?";
        let response = "No, it only affects WebKit rendering.";
        let mut entries = vec![projected_message(
            "task",
            Message::user("<issue_description>fix clipboard paste</issue_description>"),
        )];
        append_large_tool_rounds(&mut entries, 0..2, "tool output");
        entries.extend([
            projected_message(
                "steering",
                Message::user(format!(
                    "<issue_update><real_time_follow_up>{prompt}</real_time_follow_up></issue_update>"
                )),
            ),
            projected_message(
                "steering-answer",
                Message::assistant_blocks(vec![
                    ContentBlock::Text {
                        text: response.to_string(),
                        provider_metadata: ProviderMetadata::default(),
                    },
                    ContentBlock::ToolCall {
                        raw_arguments: None,
                        invocation: None,
                        id: "call-2".to_string(),
                        name: "shell".to_string(),
                        arguments: serde_json::Value::Null,
                        provider_data: serde_json::Value::Null,
                        provider_metadata: ProviderMetadata::default(),
                    },
                ]),
            ),
            projected_message(
                "result-2",
                Message::tool_result(
                    "call-2",
                    "shell",
                    format!("tool output 2 {}", "x".repeat(12_000)),
                    false,
                ),
            ),
        ]);
        let (summary, _) = summary_capture(Duration::ZERO, "");

        let first = prepare_active_checkpoint(
            active_snapshot("steering-first", entries),
            &summary,
            &test_cancellation(),
            None,
            ActiveCut::Refused,
            128_000,
        )
        .await
        .expect("first active checkpoint should prepare")
        .expect("first active checkpoint should reduce history");
        // The follow-up is still in the retained tail, so it stays verbatim.
        assert!(first.facts.tasks[0].follow_ups.is_empty());
        let first_context = first
            .observation_messages
            .iter()
            .map(Message::model_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(first_context.contains("<real_time_follow_up>"));
        assert!(first_context.contains(response));
        let first_finalization_context = format!(
            "{}\n{first_context}",
            first
                .facts
                .render_for(SessionCompactionTrigger::Automatic, CheckpointKind::Active,)
        );
        assert_eq!(first_finalization_context.matches(prompt).count(), 1);
        assert_eq!(first_finalization_context.matches(response).count(), 1);

        let mut second_entries = active_checkpoint_entries(first);
        append_large_tool_rounds(&mut second_entries, 3..5, "later output");

        let second = prepare_active_checkpoint(
            active_snapshot("steering-second", second_entries),
            &summary,
            &test_cancellation(),
            None,
            ActiveCut::Refused,
            128_000,
        )
        .await
        .expect("second active checkpoint should prepare")
        .expect("second active checkpoint should reduce history");
        assert_answered_follow_up(&second.facts, prompt, response);

        let finalization_context = std::iter::once(Message::user(
            second
                .facts
                .render_for(SessionCompactionTrigger::Automatic, CheckpointKind::Active),
        ))
        .chain(second.observation_messages)
        .map(|message| message.model_text())
        .collect::<Vec<_>>()
        .join("\n");
        assert_eq!(finalization_context.matches(prompt).count(), 1);
        assert_eq!(finalization_context.matches(response).count(), 2);
        assert!(!finalization_context.contains("<real_time_follow_up>"));
        assert!(finalization_context.contains("\"follow_ups\""));
    }

    #[test]
    fn a_long_chat_in_a_small_window_keeps_what_the_user_said_first() {
        let turn = |index: usize| TaskFact {
            request: if index == 0 {
                "The deadline is 10 May.".to_string()
            } else {
                format!("Request {index}: {}", "read the report. ".repeat(10))
            },
            follow_ups: Vec::new(),
            outcome: Some(format!("Answer {index}: {}", "it says so. ".repeat(10))),
        };
        for window in [8_192, 16_384, 32_768] {
            let mut facts = CheckpointFacts {
                tasks: (0..20).map(turn).collect(),
                budget_divisor: checkpoint_budget_divisor(window),
                ..CheckpointFacts::default()
            };
            // Each checkpoint starts from the text of the one before it.
            for _ in 0..3 {
                facts =
                    CheckpointFacts {
                        budget_divisor: facts.budget_divisor,
                        ..CheckpointFacts::recover(&facts.render_for(
                            SessionCompactionTrigger::Automatic,
                            CheckpointKind::Active,
                        ))
                    };
            }
            assert_eq!(facts.tasks.len(), 20, "{window}");
            assert_eq!(facts.tasks[0].request, "The deadline is 10 May.");
            assert!(facts.tasks[18].outcome.is_some(), "{window}");
            // The start of every answer where there is room, never in place of a request.
            let answered = (0..20).filter(|index| {
                facts.tasks[*index]
                    .outcome
                    .as_ref()
                    .is_some_and(|text| text.starts_with(&format!("Answer {index}:")))
            });
            assert!(
                answered.count() >= if window == 8_192 { 12 } else { 20 },
                "{window}"
            );
        }
    }

    #[test]
    fn a_long_request_is_shortened_and_no_older_one_stands_without_the_newer() {
        let tasks = |sizes: &[usize]| {
            let task = |(index, size): (usize, &usize)| TaskFact {
                request: format!("Request {index} {}", "x".repeat(*size)),
                follow_ups: Vec::new(),
                outcome: None,
            };
            let facts = CheckpointFacts {
                tasks: sizes.iter().enumerate().map(task).collect(),
                budget_divisor: checkpoint_budget_divisor(8_192),
                ..CheckpointFacts::default()
            };
            CheckpointFacts::recover(
                &facts.render_for(SessionCompactionTrigger::Automatic, CheckpointKind::Active),
            )
            .tasks
        };
        let kept = tasks(&[10, 3_500, 3_500, 10]);
        assert_eq!(kept.len(), 4);
        assert!(kept[1].request.starts_with("Request 1 x"));
        assert!(kept[1].request.len() < 300);

        let kept = tasks(&[[10].as_slice(), &[300; 40]].concat());
        assert!((10..40).contains(&kept.len()));
        assert!(!kept[0].request.starts_with("Request 0"));
    }

    /// The last answer is long and the next request may be about it.
    #[tokio::test]
    async fn a_long_answer_stays_for_the_next_request_while_there_is_room() {
        let prepare = async |rounds: usize, cut: ActiveCut| {
            let mut entries = [
                Message::user(
                    CheckpointFacts::default()
                        .render_for(SessionCompactionTrigger::Automatic, CheckpointKind::Active),
                ),
                Message::user("tell a story"),
                Message::assistant("once upon a time ".repeat(10_000)),
            ]
            .map(|message| {
                ProjectedSessionEntry::Compaction(mimir_memory::ProjectedMessage {
                    entry_id: "checkpoint-1".to_string(),
                    message,
                })
            })
            .to_vec();
            entries.push(projected_message("q2", Message::user("shorten it")));
            append_large_tool_rounds(&mut entries, 0..rounds, "output");
            let mut snapshot = Arc::try_unwrap(active_snapshot("answer", entries)).unwrap();
            snapshot.latest_compaction = Some(mimir_memory::ProjectedCompaction {
                entry_id: "checkpoint-1".to_string(),
                compaction: SessionCompaction {
                    trigger: SessionCompactionTrigger::Automatic,
                    source_revision: snapshot.revision(),
                    source_boundary: "earlier-boundary".to_string(),
                    usage: Usage::default(),
                    messages: Vec::new(),
                },
            });
            let (summary, _) = summary_capture(Duration::ZERO, "");
            let cancellation = test_cancellation();
            let snapshot = Arc::new(snapshot);
            prepare_active_checkpoint(snapshot, &summary, &cancellation, None, cut, 131_072)
                .await
                .unwrap()
        };
        // Also when the only round that could fold is too small to pay.
        for rounds in [0, 1, 2] {
            assert!(prepare(rounds, ActiveCut::Proactive).await.is_none());
        }
        assert!(prepare(6, ActiveCut::Proactive).await.is_some());
        assert!(prepare(0, ActiveCut::Refused).await.is_some());
    }

    /// A checkpoint is made while the third of three questions runs, the next one in the fourth.
    #[tokio::test]
    async fn finished_questions_fold_with_their_answers_before_the_one_asked_now() {
        let ask =
            |text: &str| Message::user(format!("<issue_description>{text}</issue_description>"));
        let mut entries = vec![projected_message("q1", ask("question one"))];
        append_large_tool_rounds(&mut entries, 0..2, "tool output");
        entries.push(projected_message("a1", Message::assistant("answer one")));
        entries.push(projected_message("q2", ask("question two")));
        entries.push(projected_message("a2", Message::assistant("answer two")));
        entries.push(projected_message("q3", ask("question three")));
        append_large_tool_rounds(&mut entries, 2..3, "later output");
        let (summary, _) = summary_capture(Duration::ZERO, "");
        let prepare = async |entries| {
            prepare_active_checkpoint(
                active_snapshot("turns", entries),
                &summary,
                &test_cancellation(),
                None,
                ActiveCut::Pressed,
                32_768,
            )
            .await
            .unwrap()
            .expect("the checkpoint should reduce history")
        };
        let kept = |prepared: &PreparedCheckpoint| {
            prepared
                .observation_messages
                .iter()
                .filter(|message| matches!(message, Message::User(_)))
                .map(Message::model_text)
                .collect::<Vec<_>>()
        };
        let first_again = prepare(entries.clone()).await;
        let first = prepare(entries).await;
        assert_eq!(kept(&first).len(), 2, "{:?}", kept(&first));

        // The third question still runs: it stays, the finished one folds.
        let mut running = active_checkpoint_entries(first_again);
        append_large_tool_rounds(&mut running, 3..5, "third output");
        let second = prepare(running).await;
        assert_eq!(kept(&second), [ask("question three").model_text()]);

        // A fourth question runs: nothing older stands after the checkpoint.
        let mut entries = active_checkpoint_entries(first);
        append_large_tool_rounds(&mut entries, 3..4, "third output");
        entries.push(projected_message("a3", Message::assistant("answer three")));
        let terminal = active_snapshot("turns-over", entries.clone());
        entries.push(projected_message("q4", ask("question four")));
        append_large_tool_rounds(&mut entries, 4..7, "fourth output");
        let third = prepare(entries).await;
        assert!(kept(&third).is_empty());
        let tasks = |facts: &CheckpointFacts| {
            facts
                .tasks
                .iter()
                .map(|task| (task.request.clone(), task.outcome.clone()))
                .collect::<Vec<_>>()
        };
        let mut expected = ["one", "two", "three"]
            .map(|n| (format!("question {n}"), Some(format!("answer {n}"))))
            .to_vec();
        let (facts, ..) = CheckpointFacts::from_snapshot(&terminal, &summary, &test_cancellation())
            .await
            .unwrap();
        assert_eq!(tasks(&facts), expected);
        expected.push(("question four".to_string(), None));
        assert_eq!(tasks(&third.facts), expected);
    }

    #[tokio::test]
    async fn active_checkpoint_keeps_latest_follow_up_verbatim() {
        let follow_up = Message::user(format!(
            "<issue_update><real_time_follow_up>Start the live acceptance now. {}</real_time_follow_up></issue_update>",
            "Keep the pinned head and report what was not tested. ".repeat(60)
        ));
        let acknowledgement = Message::assistant("Starting the live acceptance.");
        let mut entries = vec![projected_message(
            "task",
            Message::user("<issue_description>ship the fix</issue_description>"),
        )];
        append_large_tool_rounds(&mut entries, 0..2, "tool output");
        entries.push(projected_message("follow-up", follow_up.clone()));
        entries.push(projected_message(
            "acknowledgement",
            acknowledgement.clone(),
        ));
        append_large_tool_rounds(&mut entries, 2..3, "live output");
        let (summary, _) = summary_capture(Duration::ZERO, "");

        let prepared = prepare_active_checkpoint(
            active_snapshot("verbatim-follow-up", entries),
            &summary,
            &test_cancellation(),
            None,
            ActiveCut::Refused,
            128_000,
        )
        .await
        .expect("active checkpoint should prepare")
        .expect("active checkpoint should reduce history");

        assert!(follow_up.model_text().chars().count() > TASK_CHARS);
        assert!(
            prepared.observation_messages.contains(&follow_up),
            "the newest follow-up stays verbatim and whole"
        );
        assert!(prepared.observation_messages.contains(&acknowledgement));
        assert!(prepared.facts.tasks[0].follow_ups.is_empty());
        let checkpoint = prepared
            .facts
            .render_for(SessionCompactionTrigger::Automatic, CheckpointKind::Active);
        let (_, current) = checkpoint
            .split_once("\n## CURRENT TASK\n")
            .expect("the active checkpoint ends with its current task");
        assert!(current.contains("ship the fix"));
    }

    #[test]
    fn retained_delegated_follow_up_preserves_authoritative_mandate_after_long_prior_attempt() {
        let mandate = format!(
            "## Objective\nImplement the current delegated assignment.\n{}\n## Constraints\n- Preserve existing edits.\n- Do not modify mimir-zg.",
            "supporting context ".repeat(200),
        );
        let prior_attempt = format!(
            "<delegated_task>stale delegated mandate</delegated_task>{}",
            "stale prior work ".repeat(400)
        );
        let prompt = format!(
            "<issue_update>\n<continuation_handoff>\n<prior_attempt>{prior_attempt}</prior_attempt>\n<delegated_task>{mandate}</delegated_task>\n</continuation_handoff>\n</issue_update>",
        );
        let entries = [projected_message("continuation", Message::user(prompt))];

        let retained = retained_follow_ups(&entries);

        assert_eq!(retained.len(), 1);
        let retained_prompt = &retained[0].fact.prompt;
        assert!(retained_prompt.contains("Implement the current delegated assignment."));
        assert!(retained_prompt.contains("- Do not modify mimir-zg."));
        assert!(
            retained_prompt.contains("stale prior work"),
            "folding keeps the newest follow-up whole"
        );

        let delegated = TaskFact {
            request: "r".repeat(1_300),
            follow_ups: vec![retained[0].fact.clone()],
            outcome: Some("o".repeat(1_300)),
        };
        let current = CheckpointFacts {
            tasks: vec![delegated.clone()],
            ..CheckpointFacts::default()
        };
        let recovered =
            CheckpointFacts::recover(&current.render(SessionCompactionTrigger::Automatic));
        assert_eq!(&recovered.tasks[0].follow_ups[0].prompt, retained_prompt);

        let superseded = CheckpointFacts {
            tasks: vec![
                delegated,
                TaskFact {
                    request: "newer task".to_string(),
                    follow_ups: Vec::new(),
                    outcome: None,
                },
            ],
            ..CheckpointFacts::default()
        };
        let recovered =
            CheckpointFacts::recover(&superseded.render(SessionCompactionTrigger::Automatic));
        let rendered_prompt = &recovered.tasks[0].follow_ups[0].prompt;
        assert!(rendered_prompt.contains("Implement the current delegated assignment."));
        assert!(rendered_prompt.contains("- Preserve existing edits."));
        assert!(rendered_prompt.contains("- Do not modify mimir-zg."));
        assert!(!rendered_prompt.contains("stale prior work"));
        assert!(!rendered_prompt.contains("stale delegated mandate"));
    }

    #[test]
    fn checkpoint_facts_round_trip_current_task() {
        let newest = format!(
            "Start the live acceptance now. {}",
            "Report what was not tested. ".repeat(300)
        );
        let facts = CheckpointFacts {
            tasks: vec![
                TaskFact {
                    request: "earlier task".to_string(),
                    follow_ups: Vec::new(),
                    outcome: Some("done".to_string()),
                },
                TaskFact {
                    request: "active request ".repeat(1_600),
                    follow_ups: vec![
                        FollowUpFact {
                            prompt: "older follow-up ".repeat(1_600),
                            response: Some("acknowledged".to_string()),
                        },
                        FollowUpFact {
                            prompt: newest.clone(),
                            response: None,
                        },
                    ],
                    outcome: None,
                },
            ],
            ..CheckpointFacts::default()
        };

        let rendered =
            facts.render_for(SessionCompactionTrigger::Automatic, CheckpointKind::Active);
        let current = rendered
            .find("\n## CURRENT TASK\n")
            .expect("an active checkpoint names its current task");
        assert!(
            current > rendered.find("\n## UNRESOLVED WORK\n").unwrap(),
            "the current task is the final section"
        );
        assert!(rendered[..current].contains("earlier task"));
        assert!(!rendered[..current].contains("active request"));

        let recovered = CheckpointFacts::recover(&rendered);
        assert_eq!(recovered.tasks.len(), 2);
        assert_eq!(recovered.tasks[0], facts.tasks[0]);
        let current_task = &recovered.tasks[1];
        assert_eq!(
            current_task
                .follow_ups
                .iter()
                .map(|follow_up| follow_up.prompt.as_str())
                .collect::<Vec<_>>(),
            [newest.as_str()],
            "older follow-ups are trimmed first; the newest is never shortened"
        );
        assert!(current_task.request.starts_with("active request"));
        assert!(current_task.request.chars().count() < facts.tasks[1].request.chars().count());
        assert_eq!(
            recovered.render_for(SessionCompactionTrigger::Automatic, CheckpointKind::Active),
            rendered
        );

        let terminal =
            recovered.render_for(SessionCompactionTrigger::Automatic, CheckpointKind::Stopped);
        assert!(!terminal.contains("## CURRENT TASK"));
        assert_eq!(CheckpointFacts::recover(&terminal).tasks, recovered.tasks);
    }

    /// The end of a request often holds the rules, and it cannot be read again.
    #[test]
    fn a_long_current_request_loses_only_what_has_no_room_and_from_its_middle() {
        for (window, chars, kept) in [
            (8_192, 5_000, 5_000),
            (32_768, 15_000, 15_000),
            (262_144, 15_000, 15_000),
            (262_144, 40_000, 15_500),
            (8_192, 40_000, 5_500),
        ] {
            let request = format!(
                "Fix x.rs. {} Do not touch \"y.rs\".",
                "log ".repeat(chars / 4)
            );
            let mut facts = CheckpointFacts {
                tasks: vec![TaskFact {
                    request: request.clone(),
                    follow_ups: Vec::new(),
                    outcome: None,
                }],
                budget_divisor: checkpoint_budget_divisor(window),
                ..CheckpointFacts::default()
            };
            let mut before = None;
            // Each checkpoint starts from the text of the one before it.
            for _ in 0..3 {
                facts.tasks = CheckpointFacts::recover(
                    &facts.render_for(SessionCompactionTrigger::Automatic, CheckpointKind::Active),
                )
                .tasks;
                let text = &facts.tasks[0].request;
                assert!(text.starts_with("Fix x.rs."), "{window}");
                assert!(text.ends_with("Do not touch \"y.rs\"."), "{window}");
                assert!(text.chars().count() >= kept, "{window}");
                assert!(text.chars().count() <= CURRENT_TASK_CHARS);
                assert_eq!(*text == request, kept == chars, "{window}");
                assert_eq!(before.replace(text.clone()).unwrap_or(text.clone()), *text);
            }
        }
    }

    #[test]
    fn oversized_ordinary_follow_up_keeps_existing_prefix_bounding() {
        let prompt = format!(
            "keep this current instruction {}",
            "details ".repeat(TASK_CHARS)
        );

        assert_eq!(
            bounded_follow_up_prompt(&prompt, TASK_CHARS),
            bounded(&prompt, TASK_CHARS)
        );
    }

    #[test]
    fn retained_identical_follow_ups_preserve_chronological_responses() {
        let mut facts = CheckpointFacts {
            tasks: vec![TaskFact {
                request: "active task".to_string(),
                follow_ups: Vec::new(),
                outcome: None,
            }],
            ..CheckpointFacts::default()
        };
        let retained = ["first answer", "newer answer"].map(|response| RetainedFollowUp {
            fact: FollowUpFact {
                prompt: "same question".to_string(),
                response: Some(response.to_string()),
            },
            removable_indices: Vec::new(),
        });

        facts.merge_retained_follow_ups(&retained);

        assert_eq!(facts.tasks[0].follow_ups.len(), 2);
        assert_eq!(
            facts.tasks[0].follow_ups[1].response.as_deref(),
            Some("newer answer")
        );
    }

    #[tokio::test]
    async fn handled_realtime_follow_up_is_rendered_as_answered_chronology() {
        let entries = vec![
            projected_message(
                "task",
                Message::user("<issue_description>fix clipboard paste</issue_description>"),
            ),
            projected_message(
                "steering",
                Message::user(
                    "<issue_update><real_time_follow_up>does the env flag affect clipboard access?</real_time_follow_up></issue_update>",
                ),
            ),
            projected_message(
                "steering-answer",
                Message::assistant("No, it only affects WebKit rendering."),
            ),
            projected_message(
                "final-answer",
                Message::assistant("Clipboard paste is fixed and verified."),
            ),
        ];
        let (summary, _) = summary_capture(Duration::ZERO, "");
        let mut facts = CheckpointFacts::default();

        facts
            .ingest_messages(&entries, &summary, &test_cancellation())
            .await
            .expect("answered steering should checkpoint");

        let rendered = facts.render(SessionCompactionTrigger::Automatic);
        assert!(rendered.contains("\"follow_ups\":[{\"prompt\":\"does the env flag affect clipboard access?\",\"response\":\"No, it only affects WebKit rendering.\"}]"));
        assert!(rendered.contains("\"outcome\":\"Clipboard paste is fixed and verified.\""));
        assert!(!rendered.contains("\"updates\""));
        assert_eq!(
            CheckpointFacts::recover(&rendered).render(SessionCompactionTrigger::Automatic),
            rendered,
            "repeated checkpoints must preserve handled steering chronology",
        );
    }

    #[tokio::test]
    async fn pasted_user_image_checkpoint_keeps_request_and_result_text() {
        use mimir_types::ImageSource;

        let entries = vec![
            projected_message(
                "task",
                Message::user_blocks(vec![
                    ContentBlock::Text {
                        text: "inspect [Image #1] for the layout bug".to_string(),
                        provider_metadata: ProviderMetadata::default(),
                    },
                    ContentBlock::Image {
                        source: ImageSource::session_artifact(
                            "artifacts/images/screenshot.png",
                            None,
                        ),
                    },
                ]),
            ),
            projected_message(
                "answer",
                Message::assistant("The screenshot shows an extra blank prompt row."),
            ),
        ];
        let (summary, _) = summary_capture(Duration::ZERO, "");
        let mut facts = CheckpointFacts::default();

        facts
            .ingest_messages(&entries, &summary, &test_cancellation())
            .await
            .expect("image-bearing history should checkpoint");

        assert_eq!(
            facts.tasks,
            [TaskFact {
                request: "inspect [Image #1] for the layout bug".to_string(),
                follow_ups: Vec::new(),
                outcome: Some("The screenshot shows an extra blank prompt row.".to_string()),
            }]
        );
        assert!(
            !facts
                .render(SessionCompactionTrigger::Automatic)
                .contains("artifacts/images/screenshot.png")
        );
    }

    fn tool_call_message(id: &str, name: &str) -> Message {
        Message::assistant_blocks(vec![ContentBlock::ToolCall {
            raw_arguments: None,
            invocation: None,
            id: id.to_string(),
            name: name.to_string(),
            arguments: serde_json::Value::Null,
            provider_data: serde_json::Value::Null,
            provider_metadata: ProviderMetadata::default(),
        }])
    }

    #[test]
    fn active_cut_skips_incomplete_tail_and_keeps_recent_complete_round() {
        let mut entries = vec![
            projected_message("task", Message::user("active task")),
            projected_message("call-1", tool_call_message("tool-1", "read_file")),
            projected_message(
                "result-1",
                Message::tool_result("tool-1", "read_file", "old result", false),
            ),
            projected_message("call-2", tool_call_message("tool-2", "shell")),
            projected_message(
                "result-2",
                Message::tool_result("tool-2", "shell", "recent result", false),
            ),
        ];
        assert_eq!(
            active_tool_round_cut(&entries, true, ACTIVE_RECENT_TOOL_ROUNDS),
            Some(2)
        );

        entries.push(projected_message(
            "call-3",
            tool_call_message("tool-3", "read_file"),
        ));
        assert_eq!(
            active_tool_round_cut(&entries, true, ACTIVE_RECENT_TOOL_ROUNDS),
            Some(2)
        );

        entries[2] = projected_message(
            "wrong-result",
            Message::tool_result("other-call", "read_file", "mismatched", false),
        );
        assert_eq!(
            active_tool_round_cut(&entries, true, ACTIVE_RECENT_TOOL_ROUNDS),
            None
        );
    }
    fn early_image_checkpoint_fixture() -> (Arc<SessionProjectionSnapshot>, crate::RawOutputArtifact)
    {
        use mimir_memory::{SessionLeafTarget, SessionTranscriptCounts};
        use mimir_types::{ImageSource, ToolResultContent};

        let artifact = crate::RawOutputArtifact {
            path: "artifacts/tool-output/ab/image-observation.txt".to_string(),
            sha256: "a".repeat(64),
            bytes: 20_000,
            publication_id: "image-observation".to_string(),
        };
        let projection = ToolOutputProjection {
            display: crate::ToolDisplayProjection {
                text: "image evidence ".repeat(1_000),
                availability: crate::ToolDisplayAvailability::CanonicalMessage,
            },
            model_text: "image evidence ".repeat(1_000),
            raw_artifact: Some(artifact.clone()),
            reductions: Vec::new(),
            retention: crate::ToolRetentionFacts {
                shell: None,
                source_reads: Vec::new(),
                file_changes: Vec::new(),
                retrieval: None,
                failure: crate::ToolFailureFacts {
                    is_error: false,
                    retry_policy: "none".to_string(),
                    critical_lines: Vec::new(),
                },
            },
        };
        let mut details = serde_json::Value::Null;
        projection.write_to_details(&mut details);
        let image_result = Message::tool_result_with_details(
            "tool-0",
            mimir_tools::tool_names::VIEW_IMAGE,
            ToolResultContent::Blocks(vec![
                ContentBlock::Text {
                    text: projection.model_text.clone(),
                    provider_metadata: ProviderMetadata::default(),
                },
                ContentBlock::Image {
                    source: ImageSource::local_path("artifacts/screenshot.png", None),
                },
            ]),
            false,
            details,
        );
        let mut entries = vec![
            projected_message("task", Message::user("inspect the screenshot")),
            projected_message(
                "call-0",
                tool_call_message("tool-0", mimir_tools::tool_names::VIEW_IMAGE),
            ),
            projected_message("result-0", image_result),
        ];
        for index in 1..5 {
            let call_id = format!("tool-{index}");
            entries.push(projected_message(
                &format!("call-{index}"),
                tool_call_message(&call_id, "shell"),
            ));
            entries.push(projected_message(
                &format!("result-{index}"),
                Message::tool_result(
                    &call_id,
                    "shell",
                    format!("textual observation {index} {}", "x".repeat(4_000)),
                    false,
                ),
            ));
        }
        let model_messages = entries.iter().map(ProjectedSessionEntry::message).collect();
        let snapshot = Arc::new(SessionProjectionSnapshot {
            session_id: "early-image".to_string(),
            generation: 1,
            active_leaf: SessionLeafTarget::Entry("result-4".to_string()),
            projected_entries: entries,
            latest_compaction: None,
            model_messages,
            display_items: Vec::new(),
            mode: None,

            branch_state: None,
            plan_lifecycle: None,
            latest_plan_lifecycle: None,
            pending_prompt_commands: Vec::new(),

            goal: None,
            prompt_commands: Vec::new(),
            run_lifecycles: Vec::new(),
            latest_terminal_run: None,
            run_lifecycle: None,
            file_context_records: Vec::new(),
            workspace_runtime_state: mimir_types::WorkspaceRuntimeState::default(),
            transcript_counts: SessionTranscriptCounts::default(),
            usage: mimir_types::Usage::default(),
            updated_at: None,
        });
        (snapshot, artifact)
    }

    #[tokio::test]
    async fn early_image_round_prepares_reducing_checkpoint_with_recovery_artifact() {
        let (snapshot, artifact) = early_image_checkpoint_fixture();
        let current_chars = message_chars(snapshot.model_messages.iter().cloned(), false);
        let (summary, _) = summary_capture(Duration::ZERO, "image evidence retained");

        let prepared = prepare_active_checkpoint(
            snapshot,
            &summary,
            &test_cancellation(),
            None,
            ActiveCut::Refused,
            128_000,
        )
        .await
        .expect("active checkpoint preparation should succeed")
        .expect("the early image must not permanently block a legal checkpoint");
        let checkpoint_text = prepared
            .facts
            .render_for(SessionCompactionTrigger::Automatic, CheckpointKind::Active);
        let recovery_details =
            crate::runner::tool_output::checkpoint_artifact_details(&prepared.facts.artifacts);
        let candidate_chars = message_chars(
            std::iter::once(Message::user_with_details(
                checkpoint_text,
                recovery_details.clone(),
            ))
            .chain(prepared.observation_messages.iter().cloned()),
            false,
        );

        assert!(candidate_chars < current_chars);
        assert_eq!(prepared.source_boundary, "result-3");
        assert_eq!(prepared.facts.artifacts, [artifact]);
        assert_eq!(
            recovery_details["checkpoint_artifacts"][0]["publication_id"],
            "image-observation"
        );
        assert!(prepared.facts.tool_outcomes.iter().any(|outcome| {
            outcome.tool == mimir_tools::tool_names::VIEW_IMAGE
                && outcome.outcome.contains("image evidence")
        }));
    }

    #[tokio::test]
    async fn a_screenshot_does_not_pin_away_the_savings_floor() {
        use mimir_types::{ImageSource, ToolResultContent};

        let mut entries = vec![projected_message("task", Message::user("validate the fix"))];
        for index in 0..8 {
            let call_id = format!("tool-{index}");
            let result = if index == 1 {
                Message::tool_result_with_details(
                    &call_id,
                    mimir_tools::tool_names::VIEW_IMAGE,
                    ToolResultContent::Blocks(vec![ContentBlock::Image {
                        source: ImageSource::local_path("artifacts/screenshot.png", None),
                    }]),
                    false,
                    serde_json::Value::Null,
                )
            } else {
                Message::tool_result(
                    &call_id,
                    "shell",
                    format!("log {index} {}", "x".repeat(20_000)),
                    false,
                )
            };
            entries.push(projected_message(
                &format!("call-{index}"),
                tool_call_message(
                    &call_id,
                    if index == 1 {
                        mimir_tools::tool_names::VIEW_IMAGE
                    } else {
                        "shell"
                    },
                ),
            ));
            entries.push(projected_message(&format!("result-{index}"), result));
        }
        let snapshot = Arc::new(SessionProjectionSnapshot {
            model_messages: entries.iter().map(ProjectedSessionEntry::message).collect(),
            projected_entries: entries,
            ..(*early_image_checkpoint_fixture().0).clone()
        });
        let (summary, _) = summary_capture(Duration::ZERO, "validation progress");

        let prepared = prepare_active_checkpoint(
            snapshot,
            &summary,
            &test_cancellation(),
            None,
            ActiveCut::Proactive,
            272_000,
        )
        .await
        .expect("active checkpoint preparation should succeed")
        .expect("a screenshot right after a checkpoint must not block compaction");

        assert_eq!(prepared.source_boundary, "result-6");
    }

    #[tokio::test]
    async fn one_new_round_after_a_checkpoint_folds_the_carried_round() {
        let carried = [
            Message::user(
                CheckpointFacts::default()
                    .render_for(SessionCompactionTrigger::Automatic, CheckpointKind::Active),
            ),
            Message::user("active task"),
            tool_call_message("tool-1", "shell"),
            Message::tool_result(
                "tool-1",
                "shell",
                format!("carried output {}", "x".repeat(12_000)),
                false,
            ),
        ];
        let mut entries = carried
            .into_iter()
            .map(|message| {
                ProjectedSessionEntry::Compaction(mimir_memory::ProjectedMessage {
                    entry_id: "checkpoint-1".to_string(),
                    message,
                })
            })
            .collect::<Vec<_>>();
        append_large_tool_rounds(&mut entries, 2..3, "new output");
        let mut snapshot =
            Arc::try_unwrap(active_snapshot("carried-round", entries)).expect("fresh snapshot");
        snapshot.latest_compaction = Some(mimir_memory::ProjectedCompaction {
            entry_id: "checkpoint-1".to_string(),
            compaction: SessionCompaction {
                trigger: SessionCompactionTrigger::Automatic,
                source_revision: snapshot.revision(),
                source_boundary: "earlier-boundary".to_string(),
                usage: Usage::default(),
                messages: Vec::new(),
            },
        });
        let (summary, _) = summary_capture(Duration::ZERO, "unused");

        let prepared = prepare_active_checkpoint(
            Arc::new(snapshot),
            &summary,
            &test_cancellation(),
            None,
            ActiveCut::Refused,
            32_768,
        )
        .await
        .expect("active checkpoint preparation should succeed")
        .expect("the carried round folds");

        assert_eq!(prepared.source_boundary, "earlier-boundary");
        let kept = prepared
            .observation_messages
            .iter()
            .map(Message::display_text)
            .collect::<Vec<_>>();
        assert_eq!(kept.len(), 3);
        assert_eq!(kept[0], "active task");
        assert!(kept[2].starts_with("new output 2"));
    }

    #[tokio::test]
    async fn a_carried_round_folds_once_a_reply_after_it_was_cut() {
        let carried = [
            Message::user(
                CheckpointFacts::default()
                    .render_for(SessionCompactionTrigger::Automatic, CheckpointKind::Active),
            ),
            Message::user("active task"),
            tool_call_message("tool-1", "shell"),
            Message::tool_result("tool-1", "shell", "seen output ".repeat(100), false),
        ];
        let mut entries = carried
            .into_iter()
            .map(|message| {
                ProjectedSessionEntry::Compaction(mimir_memory::ProjectedMessage {
                    entry_id: "checkpoint-1".to_string(),
                    message,
                })
            })
            .collect::<Vec<_>>();
        for replied in [false, true] {
            if replied {
                entries.push(projected_message("cut", Message::assistant("Now I see")));
            }
            let mut snapshot = Arc::try_unwrap(active_snapshot("cut-reply", entries.clone()))
                .expect("fresh snapshot");
            snapshot.latest_compaction = Some(mimir_memory::ProjectedCompaction {
                entry_id: "checkpoint-1".to_string(),
                compaction: SessionCompaction {
                    trigger: SessionCompactionTrigger::Automatic,
                    source_revision: snapshot.revision(),
                    source_boundary: "earlier-boundary".to_string(),
                    usage: Usage::default(),
                    messages: Vec::new(),
                },
            });
            let (summary, _) = summary_capture(Duration::ZERO, "");
            let prepared = prepare_active_checkpoint(
                Arc::new(snapshot),
                &summary,
                &test_cancellation(),
                None,
                ActiveCut::Pressed,
                8_192,
            )
            .await
            .expect("active checkpoint preparation should succeed");
            assert_eq!(prepared.is_some(), replied);
        }
    }

    #[tokio::test]
    async fn a_newest_round_too_large_for_the_window_folds_too() {
        let mut entries = vec![projected_message("task", Message::user("active task"))];
        entries.push(projected_message(
            "call-0",
            tool_call_message("call-0", "shell"),
        ));
        entries.push(projected_message(
            "result-0",
            Message::tool_result("call-0", "shell", "y".repeat(60_000), false),
        ));
        let (summary, _) = summary_capture(Duration::ZERO, "unused");
        let prepared = prepare_active_checkpoint(
            active_snapshot("oversized-round", entries.clone()),
            &summary,
            &test_cancellation(),
            None,
            ActiveCut::Refused,
            32_768,
        )
        .await
        .expect("active checkpoint preparation should succeed")
        .expect("the one oversized round folds");
        assert_eq!(prepared.source_boundary, "result-0");
        assert!(prepared.observation_messages.is_empty());

        let unchanged = prepare_active_checkpoint(
            active_snapshot("oversized-round", entries),
            &summary,
            &test_cancellation(),
            None,
            ActiveCut::Refused,
            272_000,
        )
        .await
        .expect("active checkpoint preparation should succeed");
        assert!(unchanged.is_none());
    }

    #[tokio::test]
    async fn a_round_the_model_has_not_seen_stays_whatever_its_size() {
        let mut entries = vec![projected_message("task", Message::user("active task"))];
        append_large_tool_rounds(&mut entries, 0..2, "seen");
        entries.push(projected_message(
            "call-2",
            tool_call_message("call-2", "shell"),
        ));
        entries.push(projected_message(
            "result-2",
            Message::tool_result("call-2", "shell", "y".repeat(60_000), false),
        ));
        let (summary, _) = summary_capture(Duration::ZERO, "unused");
        for (cut, boundary, kept) in [
            (ActiveCut::Proactive, "result-1", 2),
            (ActiveCut::Pressed, "result-1", 2),
            (ActiveCut::Refused, "result-2", 0),
        ] {
            let prepared = prepare_active_checkpoint(
                active_snapshot("unseen-round", entries.clone()),
                &summary,
                &test_cancellation(),
                None,
                cut,
                32_768,
            )
            .await
            .expect("active checkpoint preparation should succeed")
            .expect("the older rounds fold");
            assert_eq!(prepared.source_boundary, boundary);
            assert_eq!(prepared.observation_messages.len(), kept);
        }
    }

    #[test]
    fn a_shrunk_checkpoint_names_the_files_that_were_read() {
        let mut facts = CheckpointFacts {
            budget_divisor: checkpoint_budget_divisor(8_192),
            shrink: MAX_CHECKPOINT_SHRINK,
            ..CheckpointFacts::default()
        };
        for index in 0..10 {
            facts.viewed_code.push(ViewedCodeFact {
                path: format!("inbox/{index}.txt"),
                start_line: Some(1),
                end_line: Some(73),
                lines: 73,
                content: "row\n".repeat(73),
                changed_since_viewed: false,
            });
        }
        let rendered =
            facts.render_for(SessionCompactionTrigger::Automatic, CheckpointKind::Active);
        for index in 0..10 {
            assert!(rendered.contains(&format!("inbox/{index}.txt")));
        }
    }

    #[test]
    fn a_large_kept_round_leaves_the_list_of_commands() {
        let mut facts = CheckpointFacts {
            budget_divisor: checkpoint_budget_divisor(16_384),
            ..CheckpointFacts::default()
        };
        for index in 0..10 {
            facts.commands.push(CommandFact {
                command: format!("cat report_{index}.txt"),
                count: 1,
                exit_code: Some(0),
                timed_out: false,
                outcome: "read".to_string(),
                failures: Vec::new(),
            });
        }
        let kept = [Message::tool_result(
            "call",
            "shell",
            "y".repeat(20_000),
            false,
        )];
        fit_checkpoint_budget(&mut facts, &kept, 16_384);
        let rendered =
            facts.render_for(SessionCompactionTrigger::Automatic, CheckpointKind::Active);
        for index in 0..10 {
            assert!(rendered.contains(&format!("cat report_{index}.txt")));
        }
    }

    #[tokio::test]
    async fn small_windows_shrink_checkpoint_sections() {
        assert_eq!(checkpoint_budget_divisor(0), 1);
        assert_eq!(checkpoint_budget_divisor(131_072), 1);
        assert_eq!(checkpoint_budget_divisor(65_536), 3);
        assert_eq!(checkpoint_budget_divisor(32_768), 7);

        let mut full = CheckpointFacts::default();
        for index in 0..COMMANDS {
            full.commands.push(CommandFact {
                command: format!("pytest tests/case_{index}.py"),
                count: 1,
                exit_code: Some(1),
                timed_out: false,
                outcome: "o".repeat(TOOL_RESULT_CHARS),
                failures: Vec::new(),
            });
        }
        let small = CheckpointFacts {
            budget_divisor: checkpoint_budget_divisor(32_768),
            ..full.clone()
        };
        let render = |facts: &CheckpointFacts| {
            facts
                .render_for(SessionCompactionTrigger::Automatic, CheckpointKind::Active)
                .chars()
                .count()
        };
        assert!(render(&full) > COMMAND_SECTION_CHARS / 2);
        assert!(render(&small) < COMMAND_SECTION_CHARS / 7 + 1_000);

        let projection = ToolOutputProjection {
            display: crate::ToolDisplayProjection {
                text: String::new(),
                availability: crate::ToolDisplayAvailability::CanonicalMessage,
            },
            model_text: "collected 300 items\n".repeat(400),
            raw_artifact: None,
            reductions: Vec::new(),
            retention: crate::ToolRetentionFacts {
                shell: Some(crate::RetainedShellFacts {
                    command: "pytest".to_string(),
                    exit_code: Some(0),
                    timed_out: false,
                    timeout_seconds: None,
                    cwd: None,
                    new_cwd: None,
                    duration_ms: 0,
                }),
                source_reads: Vec::new(),
                file_changes: Vec::new(),
                retrieval: None,
                failure: crate::ToolFailureFacts {
                    is_error: false,
                    retry_policy: "none".to_string(),
                    critical_lines: Vec::new(),
                },
            },
        };
        let mut details = serde_json::Value::Null;
        projection.write_to_details(&mut details);
        let entry = projected_message(
            "result",
            Message::tool_result_with_details(
                "call",
                "shell",
                mimir_types::ToolResultContent::Text(projection.model_text.clone()),
                false,
                details,
            ),
        );
        let mut facts = CheckpointFacts {
            budget_divisor: 7,
            ..CheckpointFacts::default()
        };
        let (summary, _) = summary_capture(Duration::ZERO, "collected 300 items; all passed");
        let (_, jobs) = facts
            .ingest_messages(&[entry], &summary, &test_cancellation())
            .await
            .expect("tool output folds");
        assert_eq!(jobs.count, 1);
        assert_eq!(facts.commands.len(), 1);
        assert_eq!(facts.commands[0].outcome, "collected 300 items; all passed");
    }

    fn ingest_read(facts: &mut CheckpointFacts, path: &str, lines: (u64, u64), rows: &str) {
        let text = format!(
            "--- {path} ---\n[Lines: {}-{} of 99]\n{rows}",
            lines.0, lines.1
        );
        facts.ingest_tool(
            "read_file",
            &text,
            &crate::ToolRetentionFacts {
                shell: None,
                source_reads: vec![crate::RetainedSourceRead {
                    path: path.to_string(),
                    start_line: Some(lines.0),
                    end_line: Some(lines.1),
                    total_lines: 99,
                    content_fingerprint: String::new(),
                }],
                file_changes: Vec::new(),
                retrieval: None,
                failure: crate::ToolFailureFacts {
                    is_error: false,
                    retry_policy: String::new(),
                    critical_lines: Vec::new(),
                },
            },
            None,
            None,
        );
    }

    fn ingest_edit(facts: &mut CheckpointFacts, path: &str) {
        facts.ingest_tool(
            "edit_file",
            "Edited",
            &crate::ToolRetentionFacts {
                shell: None,
                source_reads: Vec::new(),
                file_changes: vec![crate::RetainedFileChange {
                    path: path.to_string(),
                    status: mimir_tools::FileChangeStatus::Updated,
                    additions: Some(1),
                    deletions: Some(1),
                    replacements: Some(1),
                }],
                retrieval: None,
                failure: crate::ToolFailureFacts {
                    is_error: false,
                    retry_policy: String::new(),
                    critical_lines: Vec::new(),
                },
            },
            None,
            None,
        );
    }

    #[test]
    fn the_newest_views_keep_their_code_when_not_all_fit() {
        let mut facts = CheckpointFacts::default();
        for index in 0..4 {
            facts.viewed_code.push(ViewedCodeFact {
                path: format!("src/part_{index}.rs"),
                start_line: Some(1),
                end_line: Some(100),
                lines: 100,
                content: format!("fn part_{index}() {{}}\n").repeat(1_500),
                changed_since_viewed: false,
            });
        }
        let rendered = facts.render(SessionCompactionTrigger::Automatic);
        let kept = CheckpointFacts::recover(&rendered)
            .viewed_code
            .into_iter()
            .map(|read| (read.path, !read.content.is_empty()))
            .collect::<Vec<_>>();
        let expected = [false, false, true, true];
        assert_eq!(kept.len(), expected.len());
        for (index, (view, expected)) in kept.into_iter().zip(expected).enumerate() {
            assert_eq!(view, (format!("src/part_{index}.rs"), expected));
        }

        // A large window shows all of them or none.
        facts.views_whole_or_none = true;
        let shown = |facts: &CheckpointFacts| {
            CheckpointFacts::recover(&facts.render(SessionCompactionTrigger::Automatic))
                .viewed_code
                .iter()
                .filter(|read| !read.content.is_empty())
                .count()
        };
        assert_eq!(shown(&facts), 0);
        facts.viewed_code.truncate(2);
        assert_eq!(shown(&facts), 2);
    }

    fn viewed(facts: &CheckpointFacts) -> Vec<(String, Option<u64>, String, bool)> {
        facts
            .viewed_code
            .iter()
            .map(|view| {
                (
                    view.path.clone(),
                    view.start_line,
                    view.content.clone(),
                    view.changed_since_viewed,
                )
            })
            .collect()
    }

    #[test]
    fn checkpoint_code_of_a_changed_file_is_dropped_until_it_is_viewed_again() {
        let mut facts = CheckpointFacts::default();
        ingest_read(&mut facts, "src/a.rs", (1, 1), "1\tlet a = 1;");
        ingest_read(&mut facts, "src/b.rs", (1, 1), "1\tlet b = 1;");
        ingest_edit(&mut facts, "src/a.rs");
        assert_eq!(
            viewed(&facts),
            [
                ("src/a.rs".to_string(), Some(1), String::new(), true),
                (
                    "src/b.rs".to_string(),
                    Some(1),
                    "let b = 1;".to_string(),
                    false
                ),
            ]
        );
        let rendered = facts.render(SessionCompactionTrigger::Automatic);
        assert!(
            rendered.contains("\"changed_since_viewed\":true"),
            "{rendered}"
        );
        assert!(!rendered.contains("let a = 1;"), "{rendered}");

        ingest_read(&mut facts, "src/a.rs", (1, 1), "1\tlet a = 2;");
        assert_eq!(
            viewed(&facts),
            [
                (
                    "src/b.rs".to_string(),
                    Some(1),
                    "let b = 1;".to_string(),
                    false
                ),
                (
                    "src/a.rs".to_string(),
                    Some(1),
                    "let a = 2;".to_string(),
                    false
                ),
            ]
        );
    }

    fn shell_call(id: &str, command: &str) -> Message {
        Message::assistant_blocks(vec![ContentBlock::ToolCall {
            raw_arguments: None,
            invocation: None,
            id: id.to_string(),
            name: "shell".to_string(),
            arguments: serde_json::json!({ "command": command }),
            provider_data: serde_json::Value::Null,
            provider_metadata: ProviderMetadata::default(),
        }])
    }

    #[test]
    fn dropped_turns_name_tool_calls_but_not_outputs() {
        let call = projected_message("call", shell_call("c", "pytest -q tests/test_a.py"));
        let result = projected_message(
            "result",
            Message::tool_result("c", "shell", "1 failed: test_a::test_zero", true),
        );
        assert_eq!(
            dropped_turn_text(&call).as_deref(),
            Some(r#"Called shell: {"command":"pytest -q tests/test_a.py"}"#)
        );
        assert_eq!(dropped_turn_text(&result), None);
    }

    /// A model that only makes tool calls writes no text, yet the summary must still roll.
    #[tokio::test]
    async fn tool_only_rounds_still_roll_the_conversation_summary() {
        let prior = CheckpointFacts {
            conversation_summary: Some("No edits have been made yet.".to_string()),
            ..CheckpointFacts::default()
        };
        let mut entries = vec![ProjectedSessionEntry::Compaction(
            mimir_memory::ProjectedMessage {
                entry_id: "checkpoint".to_string(),
                message: Message::user(
                    prior.render_for(SessionCompactionTrigger::Automatic, CheckpointKind::Active),
                ),
            },
        )];
        for index in 0..3 {
            let id = format!("call-{index}");
            entries.push(projected_message(
                &id,
                shell_call(
                    &id,
                    &format!("python -m pytest -q tests/test_case_{index}.py"),
                ),
            ));
            entries.push(projected_message(
                &format!("result-{index}"),
                Message::tool_result(
                    &id,
                    "shell",
                    format!("ok {index} {}", "x".repeat(12_000)),
                    false,
                ),
            ));
        }
        let (summary, provider) = summary_capture(
            Duration::ZERO,
            "## CONVERSATION SUMMARY\nRan the first two test files; both pass.\n\n## DISCOVERIES FOR FUTURE STEPS\n- Tests run with python -m pytest -q.",
        );
        let prepared = prepare_active_checkpoint(
            active_snapshot("tool-only", entries),
            &summary,
            &test_cancellation(),
            None,
            ActiveCut::Refused,
            32_768,
        )
        .await
        .expect("active checkpoint preparation should succeed")
        .expect("the older rounds fold");

        assert_eq!(
            prepared.facts.conversation_summary.as_deref(),
            Some("Ran the first two test files; both pass.")
        );
        let requests = provider.requests.lock().expect("capture lock");
        let conversation = requests
            .iter()
            .filter(|request| {
                request.instructions.stable.as_deref() == Some(CONVERSATION_SUMMARY_SYSTEM_PROMPT)
            })
            .collect::<Vec<_>>();
        assert_eq!(conversation.len(), 1);
        let input = conversation[0].messages[0].model_text();
        assert!(input.contains("No edits have been made yet."));
        assert!(
            input.contains(
                r#"Called shell: {"command":"python -m pytest -q tests/test_case_0.py"}"#
            )
        );
        assert!(
            !input.contains("ok 0 x"),
            "outputs are not conversation turns"
        );
    }

    #[test]
    fn active_checkpoints_shrink_deterministic_sections_to_their_share_of_the_window() {
        let mut facts = CheckpointFacts {
            conversation_summary: Some(
                "Fixed the zero-block product in blockmatrix.py.".to_string(),
            ),
            budget_divisor: checkpoint_budget_divisor(32_768),
            ..CheckpointFacts::default()
        };
        facts.changes.push(ChangeFact {
            path: "sympy/matrices/expressions/blockmatrix.py".to_string(),
            status: "modified".to_string(),
            additions: Some(3),
            deletions: Some(1),
        });
        for index in 0..COMMANDS {
            facts.commands.push(CommandFact {
                command: format!("python - <<'PY' {index} {}", "y".repeat(COMMAND_CHARS)),
                count: 1,
                exit_code: Some(0),
                timed_out: false,
                outcome: "o".repeat(TOOL_RESULT_CHARS),
                failures: Vec::new(),
            });
        }
        let tokens = |facts: &CheckpointFacts| {
            crate::context_analyzer::analyze_context(
                None,
                None,
                &[Message::user(facts.render_for(
                    SessionCompactionTrigger::Automatic,
                    CheckpointKind::Active,
                ))],
                32_768,
            )
            .total_tokens
        };
        let kept = [Message::tool_result(
            "c",
            "read_file",
            "z".repeat(12_000),
            false,
        )];
        let kept_tokens =
            crate::context_analyzer::analyze_context(None, None, &kept, 32_768).total_tokens;
        assert!(tokens(&facts) + kept_tokens > 32_768 / ACTIVE_CHECKPOINT_WINDOW_DIVISOR);

        fit_checkpoint_budget(&mut facts, &kept, 32_768);

        assert!(facts.shrink > 1);
        assert!(tokens(&facts) + kept_tokens <= 32_768 / ACTIVE_CHECKPOINT_WINDOW_DIVISOR);
        let rendered =
            facts.render_for(SessionCompactionTrigger::Automatic, CheckpointKind::Active);
        assert!(rendered.contains("Fixed the zero-block product in blockmatrix.py."));
        assert!(rendered.contains("sympy/matrices/expressions/blockmatrix.py"));

        let mut large = CheckpointFacts {
            commands: facts.commands.clone(),
            ..CheckpointFacts::default()
        };
        fit_checkpoint_budget(&mut large, &kept, 272_000);
        assert_eq!(large.shrink, 0);
    }
}
