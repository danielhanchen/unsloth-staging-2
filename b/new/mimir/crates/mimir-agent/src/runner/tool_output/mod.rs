// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod artifacts;
mod projection;
mod retention;

const TOOL_OUTPUT_PROJECTION_DETAILS_KEY: &str = "tool_output_projection";

fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

pub use artifacts::{ArtifactCleanupOutcome, RawOutputArtifact};
pub use projection::{
    OutputReduction, OutputReductionKind, RestoredToolDisplay, RestoredToolDisplaySource,
    ToolDisplayAvailability, ToolDisplayProjection, ToolOutputProjection,
};
pub use retention::{
    RetainedFileChange, RetainedShellFacts, RetainedSourceRead, ToolFailureFacts,
    ToolRetentionFacts,
};

pub(in crate::runner) use artifacts::release_unpersisted_artifact_publications;
pub(crate) use artifacts::{
    InFlightArtifact, checkpoint_artifact_details, cleanup_artifacts, delete_session,
    mark_artifacts_durable, open_artifact_filesystem, recover_pending_artifact_deletion,
    recover_pending_artifact_deletions, release_session_artifact_publications,
    release_unpersisted_artifacts,
};
pub(in crate::runner) use projection::{
    clear_oldest_tool_output_for_pressure, hydrate_artifact_recovery_paths_from_filesystem,
    project_largest_file_read_for_pressure, project_tool_output_with_runtime,
    shorten_oldest_reply_for_pressure,
};
