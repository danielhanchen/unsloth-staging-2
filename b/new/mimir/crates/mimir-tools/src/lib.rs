// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#![warn(clippy::pedantic)]
#![expect(
    clippy::format_push_string,
    clippy::map_unwrap_or,
    clippy::missing_errors_doc,
    clippy::must_use_candidate,
    clippy::needless_pass_by_value,
    clippy::uninlined_format_args,
    reason = "mimir-tools has existing internal tool modules not yet pedantic-clean"
)]

pub mod ask_user;
mod boundary_signal;
pub mod host_config;

pub mod catalog;
mod context;
mod contract;
pub mod file_access;
pub mod file_context;
pub mod file_edit;
mod input_normalization;

pub mod file_read;
pub mod file_write;
pub mod glob_tool;
pub mod goal;
pub mod grep_tool;
mod output;
mod path_guidance;

pub mod prompt_context;
mod result;

mod retained_terminal;
mod runtime_state;
pub mod source_rows;

mod tool_updates;

mod runtime_observation;
pub mod shell;
pub mod skill_tool;
pub mod skills;
pub mod status_update;

#[cfg(test)]
pub(crate) mod test_support;
mod text;
pub mod tool_names;
pub mod tool_presentation;
pub mod tool_primitives;
pub mod view_image;
mod web;
pub mod web_fetch;
pub mod web_search;

#[doc(inline)]
pub use boundary_signal::{BoundarySignal, BoundaryUpdate, BoundaryUpdates};
#[doc(inline)]
pub use catalog::{
    CommittedTool, PinnedTool, ToolCatalog, ToolCatalogBatch, ToolCatalogError,
    ToolCatalogSnapshot, ToolCatalogView, ToolContribution, ToolDescriptor, ToolFilter,
    ToolFilterContribution, ToolGeneration, ToolInspection, ToolOwner, ToolSuppression,
};

pub use ask_user::SessionAgent;
#[doc(inline)]
pub use context::{
    Extensions, InvocationDeadline, ShellOutputDelta, ShellOutputStream, ToolContext,
};
#[doc(inline)]
pub use contract::{PermissionLevel, Tool, ToolContract, compact_contract, explicit_contract};
#[doc(inline)]
pub use file_context::{FileContextRecord, FileContextSource};
#[doc(inline)]
pub use output::{
    FileChangeContents, FileChangeFile, FileChangeHunk, FileChangeLine, FileChangeLineKind,
    FileChangeProfile, FileChangeStatus, FileReadEntry, FileReadProfile,
    MAX_FILE_CHANGE_CONTENT_BYTES, RetrievalAnchor, RetrievalProfile, ShellExecutionMetadata,
    ShellWaitOutcome, ToolOutputProfile,
};
pub use path_guidance::SavedOutputDir;
pub use result::{ToolResult, ToolRetryPolicy};

#[doc(inline)]
pub use tool_updates::{ToolUpdate, ToolUpdateEmitter};

#[doc(inline)]
pub use mimir_types::{ValidationOutcome, WorkspaceMutation, WorkspaceRuntimeState};
#[doc(inline)]
pub use retained_terminal::{RetainedTerminalSnapshot, RetainedTerminalStatus, TerminationReason};
#[doc(inline)]
pub use runtime_observation::{RuntimeObservation, RuntimeObservationKind};
#[doc(inline)]
pub use runtime_state::{ShellState, ToolRuntimeState};
#[doc(inline)]
pub use tool_presentation::{
    ToolDisplayKind, ToolLocation, ToolPresentation, ToolPresentationOverride, ToolPreviewPolicy,
    ToolResultState, ToolRowGroup, ToolRowStyle,
};
