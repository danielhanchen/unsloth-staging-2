// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Validates only the package format; selection, project trust and settings precedence stay in `mimir-cli`.

mod agent_runtime;

mod carrier;
mod foundation;
mod host_system;
mod log;

mod mcp_runtime;

mod model_runtime;

mod operation_runtime;
mod service_registry;
pub mod session_control;

mod state;

mod tui;

mod usage;

pub use agent_runtime::{
    AgentCapacitySnapshot, AgentRun, AgentRunBrief, AgentRunCallContext, AgentRunContinuation,
    AgentRunObservation, AgentRunOutcome, AgentRunRequest, AgentRunStatus, AgentRunUsage,
};

pub use carrier::{
    AGENT_RUNTIME_SERVICE, AgentInterceptionRegistration, AgentInterceptionService,
    AgentProfileRegistration, AgentRuntimeService, CarrierDiagnostic, CarrierStage,
    GuestAgentBackgroundHint, GuestAgentInterceptorCallback, GuestAgentIsolation,
    GuestAgentProfile, GuestAgentRequirements, GuestComponent, GuestHumanCommandCallback,
    GuestInterceptor, GuestMemoryLimit, GuestMemoryUsage, GuestModelStream, GuestModelStreamNext,
    GuestObservation, GuestObservationSource, GuestProvider, GuestProviderCallback,
    GuestProviderExecution, GuestToolExecutionNext, HUMAN_COMMANDS_SERVICE, HumanCommandArgument,
    HumanCommandAvailability, HumanCommandDescriptor, HumanCommandInvocation,
    HumanCommandRegistration, HumanCommandsService, InstanceFactory, PROVIDER_CATALOG_SERVICE,
    PluginRestart, PluginRuntime, PluginStatus, PluginStatusSink, ProviderCallContext,
    ProviderCatalogService, ProviderContributionRegistration, SessionObservationRegistration,
    SessionObservationService, TOOL_CATALOG_SERVICE, ToolCatalogDescriptor, ToolCatalogMutation,
    ToolCatalogRegistration, ToolCatalogService, agent_types, human_command_handler,
    human_commands, provider_catalog, provider_handler, session_observation, tool_catalog,
};

/// Shared value contracts, exported from their single WIT owners.
pub use carrier::bindings::mimir::{
    input::types as input_types, json::types as json_types,
    presentation::types as presentation_types,
};

pub use foundation::{
    DiagnosticSeverity, FoundationDiagnostic, FoundationHost, OperationSnapshot,
    PROMPT_CONTEXT_SERVICE,
};
pub use host_system::{
    FrontendStdio, HOST_SYSTEM_RECOVERY_LIMITATIONS, HOST_SYSTEM_SERVICE, HostSystemService,
};
pub use log::plugin_log_path;

pub use mcp_runtime::{
    MCP_RUNTIME_SERVICE, MCP_RUNTIME_STREAM_CAPACITY, McpCallContext, McpCapabilities, McpProgress,
    McpRequest, McpResponse, McpRuntimeService, McpServerDescriptor, McpTerminal,
};

pub use model_runtime::{
    MODEL_RUNTIME_SERVICE, MODEL_RUNTIME_STREAM_CAPACITY, ModelCallContext, ModelCapabilities,
    ModelDescriptor, ModelEventStream, ModelRuntimeService, ModelSettingsJson, ModelTerminal,
    NativeModelSettings,
};
pub use state::{
    PluginStateService, StateCursor, StateEntry, StateError, StateMutation, StateMutationResult,
    StateScope,
};

pub use tui::{
    Align, ColumnWidth, CompletionCandidate, CompletionHandler, CompletionRequest, ComposerDraft,
    ComposerEdit, ComposerRegistration, ContributionGeneration, ControlEvent, Decoration, Emphasis,
    FocusMarker, FocusTarget, HostFocus, HostFrame, HostInputState, HostRegion, HostSlot,
    HostSlotHeights, InputDisposition, InputHandlerId, InputKey, InputModifiers, InputOutcome,
    LayoutClass, MAX_SCENE_HEIGHT, MAX_SCENE_WIDTH, PanelRole, PointerAction, PreparedContent,
    PreparedHostFrame, PreparedRow, PreparedScene, PreparedSurface, Question, QuestionAnswer,
    QuestionChoice, QuestionHandle, ResponsiveScenes, SceneBlock, SceneBounds, SceneCallback,
    SceneColumn, SceneControl, SceneLine, SceneRect, SceneSnapshot, SceneSpan, SceneTab,
    SceneTable, SceneTableRow, Shortcut, SurfaceContribution, SurfaceFocus, SurfaceKind,
    SurfaceRefresh, TUI_BROKER_SERVICE, TabStrip, TabStyle, Tone, TuiBrokerError, TuiBrokerService,
    TuiDiagnostic, TuiInput, TuiInputHandler, TuiInputTarget, TuiOwner, TuiRegistration,
    ViewExtent, split_viewport, tab_strip,
};

pub use usage::{
    USAGE_QUERY_SERVICE, UsageDay, UsageModel, UsageQueryRequest, UsageQueryResponse,
    UsageQueryService, UsageScope, UsageTotals,
};

mod package;
pub use package::{
    CatalogScan, Diagnostic, DiagnosticStage, Frontend, INSTALL_RECEIPT_FILE_NAME, InstallReceipt,
    MANIFEST_FILE_NAME, Package, PackageCheck, PackageMetadata, PackageServices, PluginLifetime,
    SUPPORTED_MANIFEST_VERSION, valid_plugin_id,
};

pub use carrier::{ToolCallContext, ToolInvocation, subagent_run_from_wit};
