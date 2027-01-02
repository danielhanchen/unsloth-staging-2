// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod leaf;
mod parse;
mod path;
mod projection;
mod reducers;
pub(crate) use reducers::next_plan_version;
mod schema;
mod snapshot;

pub(crate) mod summary;
mod transcript;
mod tree_rows;
mod validate;

pub(crate) const TREE_SESSION_VERSION: u8 = 11;

pub use leaf::{SessionLeafTarget, SessionRevision, SessionRevisionLeaf};
pub(crate) use parse::{is_torn, parse_entry_line, parse_tree};
pub(crate) use path::{SessionPathEntry, SessionPathIndex, latest_descendant, resolved_entry_id};
pub use projection::{ProjectedCompaction, ProjectedMessage, ProjectedSessionEntry};
pub(crate) use projection::{branch_messages_after_common_ancestor, project_entries};
pub(crate) use schema::SessionEntryPayload;
pub use schema::{
    MAX_PLUGIN_SNAPSHOT_LINES, MAX_PLUGIN_SNAPSHOT_SPANS, MAX_PLUGIN_SNAPSHOT_TEXT_BYTES,
    PlanLifecycleStatus, PluginDisplaySnapshot, PluginSnapshotAnchor, PluginSnapshotEmphasis,
    PluginSnapshotLine, PluginSnapshotSpan, PluginSnapshotTone, PromptCommandImage,
    PromptCommandStatus, RunLifecycleStatus, SessionBranchSummary, SessionBranchSummaryRef,
    SessionCompaction, SessionCompactionMeasurement, SessionCompactionMeasurementBasis,
    SessionCompactionRef, SessionCompactionTrigger, SessionEntry, SessionFileContextRecord,
    SessionFileContextSource, SessionForkOrigin, SessionHeader, SessionPlanLifecycle,
    SessionPromptCommand, SessionRunLifecycle,
};
pub(crate) use snapshot::SessionTotals;
pub(crate) use snapshot::display_entries_from_path;
pub use snapshot::{
    SessionCompactionDisplay, SessionControlSnapshot, SessionDisplayCut, SessionDisplayEntry,
    SessionDisplayEntryRef, SessionDisplayItem, SessionGoalEvent, SessionMoveOutcome,
    SessionProjectionSnapshot, SessionRequestState, SessionSelection, SessionTranscriptCounts,
    SessionTreeSnapshot, TerminalRun,
};
pub use transcript::SessionTranscript;
pub use tree_rows::{
    SessionTreeRow, SessionTreeRowContent, SessionTreeRowKind, SessionTreeToolInvocation,
};
pub(crate) use validate::{
    CanonicalEntryValidator, validate_branch_state, validate_branch_summary, validate_compaction,
    validate_file_context, validate_plan_lifecycle, validate_prompt_command,
    validate_run_lifecycle,
};
