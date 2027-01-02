// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod append;

#[doc(hidden)]
pub mod atomic_file;

#[doc(hidden)]
pub mod contained_fs;
mod delegation;
pub mod instructions;
mod jsonl;
mod lease;
mod paths;
mod session_search;
mod session_tree;
mod usage_journal;

#[doc(inline)]
pub use append::{
    SessionAppendError, SessionAppendItem, SessionAppendOutcome, SessionAppendParent,
    SessionAppendResult, SessionRevisionAppendOutcome,
};

#[doc(inline)]
pub use delegation::DelegationStore;
#[doc(inline)]
pub use jsonl::{
    JsonlSessionStore, SessionCheckpointError, SessionCheckpointOutcome, SessionCheckpointResult,
    SessionDiscovery, SessionFileDiagnostic, SessionListRequest, SessionListing,
};
#[doc(inline)]
pub use lease::SessionLease;
#[doc(inline)]
pub use paths::{
    AGENT_DIR_ENV, agent_dir, is_valid_session_id, new_session_id, sanitize_session_cwd,
    session_cwd, session_dir_for_cwd, sessions_root, validate_session_id, without_verbatim_prefix,
};
pub use session_search::{
    SessionSearch, SessionSearchCandidate, SessionSearchMatch, fields_match, fold, search_terms,
};
#[doc(inline)]
pub use session_tree::{
    MAX_PLUGIN_SNAPSHOT_LINES, MAX_PLUGIN_SNAPSHOT_SPANS, MAX_PLUGIN_SNAPSHOT_TEXT_BYTES,
    PlanLifecycleStatus, PluginDisplaySnapshot, PluginSnapshotAnchor, PluginSnapshotEmphasis,
    PluginSnapshotLine, PluginSnapshotSpan, PluginSnapshotTone, ProjectedCompaction,
    ProjectedMessage, ProjectedSessionEntry, PromptCommandImage, PromptCommandStatus,
    RunLifecycleStatus, SessionBranchSummary, SessionBranchSummaryRef, SessionCompaction,
    SessionCompactionDisplay, SessionCompactionMeasurement, SessionCompactionMeasurementBasis,
    SessionCompactionRef, SessionCompactionTrigger, SessionControlSnapshot, SessionDisplayCut,
    SessionDisplayEntry, SessionDisplayEntryRef, SessionDisplayItem, SessionEntry,
    SessionFileContextRecord, SessionFileContextSource, SessionForkOrigin, SessionGoalEvent,
    SessionHeader, SessionLeafTarget, SessionMoveOutcome, SessionPlanLifecycle,
    SessionProjectionSnapshot, SessionPromptCommand, SessionRequestState, SessionRevision,
    SessionRevisionLeaf, SessionRunLifecycle, SessionSelection, SessionTranscript,
    SessionTranscriptCounts, SessionTreeRow, SessionTreeRowContent, SessionTreeRowKind,
    SessionTreeSnapshot, SessionTreeToolInvocation, TerminalRun,
};
#[doc(inline)]
pub use usage_journal::{
    CacheTotals, DailyUsage, ModelUsage, UsageJournal, UsagePeriods, UsageQuery, UsageQueryModel,
    UsageQueryResult, UsageQueryScope, UsageRecord, UsageService, UsageSnapshot, UsageSource,
    UsageTotals, aggregate_usage, global_usage_journal_path,
};
