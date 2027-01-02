// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod compaction;

mod delegation;
mod display_content;
mod error;
mod tool_presentation;

mod execution;

mod goal;
pub mod markdown;
mod message;
pub mod metrics;
pub mod mode;
mod plan;
pub mod proposed_plan;
mod runtime_context;
mod session;
mod stream;
mod subagents;
pub mod text;
mod usage;

pub use display_content::{
    DisplayContent, MAX_DISPLAY_BLOCKS, MAX_DISPLAY_BYTES, MAX_DISPLAY_FIELD_BYTES,
    MAX_DISPLAY_TEXT_BYTES, bounded_display_content,
};
pub use tool_presentation::{
    ToolDisplayKind, ToolInvocation, ToolInvocationStart, ToolLocation, ToolPresentation,
    ToolPresentationOverride, ToolPreviewPolicy, ToolResultState, ToolRowGroup, ToolRowStyle,
    ToolSemanticContent,
};

#[doc(inline)]
pub use compaction::ContextTokenBreakdown;

#[doc(inline)]
pub use delegation::{
    DelegationAttemptRecord, DelegationAttemptRef, DelegationOperationKind, DelegationStep,
    SubagentStopSource,
};
#[doc(inline)]
pub use error::{
    FailureDiagnostic, MimirError, ProviderFailure, RETRYABLE_PROVIDER_STATUSES, Result,
    classify_provider_http_failure, classify_provider_stream_failure, is_retryable_provider_status,
    retry_after_from_headers, says_model_is_loading,
};

#[doc(inline)]
pub use execution::{ExecutionBudgetSource, ExecutionTerminalCause};

#[doc(inline)]
pub use goal::*;
#[doc(inline)]
pub use message::{
    AssistantMessage, ContentBlock, IMAGE_SOURCE_TYPE_BASE64, IMAGE_SOURCE_TYPE_LOCAL_PATH,
    IMAGE_SOURCE_TYPE_SESSION_ARTIFACT, ImageDetail, ImageSource, Message, MessageContent,
    MessageMetadata, OpenAiResponsesMetadata, OpenAiResponsesPhase, ProviderMetadata,
    RequestTokenAnchor, Role, SystemMessage, TOOL_RESULT_MODEL_GUIDANCE_KEY, ThinkingKind,
    ToolOutcome, ToolResultContent, ToolResultMessage, USER_PLUGIN_NOTICES_KEY,
    USER_SELECTED_MENTION_RANGES_KEY, USER_SUBAGENT_COMPLETIONS_KEY, UserMessage,
};
#[doc(inline)]
pub use mode::SessionMode;
#[doc(inline)]
pub use plan::{
    AcceptedPlanContext, PlanArtifactIdentity, PlanDeliveryStage, PlanProposal, PlanTab,
    PluginNotice, PromptCommandLineRange, PromptCommandReference, PromptCommandReferenceKind,
    PromptCommandSkill, PromptCommandSubagentCompletion, PromptCommandSubagentMention,
    PromptCommandTextRange, PromptIntent, SubagentRunPresentation, SubagentRunStatus, TaskIntent,
};
#[doc(inline)]
pub use plan::{UserSubagentAction, UserSubagentActionKind};
#[doc(inline)]
pub use runtime_context::{
    MAX_WORKSPACE_FACTS, ValidationOutcome, WorkspaceMutation, WorkspaceRuntimeState,
};
#[doc(inline)]
pub use session::{SessionBranchState, SessionInfo};
#[doc(inline)]
pub use stream::{
    CacheContinuation, CacheDecision, CacheResetReason, CacheTransport, StopReason, StreamEvent,
    ToolDefinition,
};
#[doc(inline)]
pub use subagents::{SubagentBrief, SubagentRole};
#[doc(inline)]
pub use usage::Usage;

/// Keeps child-agent usage counted exactly once.
pub const SUBAGENT_USAGE_METADATA_KEY: &str = "mimir_subagent_usage";

/// One-use host bootstrap capability; never a guest or provider environment input.
pub const STUDIO_LOCAL_FD_ENV: &str = "MIMIR_STUDIO_LOCAL_FD";

/// Environment names that must not resolve provider auth or cross host execution boundaries.
#[must_use]
pub fn is_host_private_environment_key(name: &str) -> bool {
    name.eq_ignore_ascii_case(STUDIO_LOCAL_FD_ENV)
}
