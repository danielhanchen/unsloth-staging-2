// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod app_state;
mod choice_index;
mod conversation;
pub(crate) use conversation::SubagentNotice;

mod history_checkpoint;
mod input_mode;
mod list_top;
mod overlay_input;
mod plan;
mod stats_state;
mod status;
mod text_editor;
mod transcript_state;
mod view_state;

mod overlay;
mod prompt;
mod scroll;
mod selection;

pub use app_state::AppState;
pub(crate) use choice_index::{
    clamp as clamp_choice_index, next as next_choice_index, previous as previous_choice_index,
};
#[cfg(test)]
pub(crate) use conversation::ThinkingPart;

#[cfg(test)]
pub(crate) use conversation::turns_from_messages;
pub(crate) use conversation::{
    DirectShellMessageDetails, SHOWN_MAX_CHARS, SHOWN_MAX_LINES, SubagentAnimationOwner,
    SubagentToolInput, ToolStartedUpdate, split_plan_blocks,
};
pub use conversation::{
    PlanCard, PluginNoticeRow, ShellTranscript, TextPart, ToolCall, ToolContextVisibility,
    ToolContextVisibilityState, ToolStatus, Turn, TurnPart, TurnRole,
};
pub use history_checkpoint::{HistoryCheckpointNotice, HistoryCheckpointState};
pub use input_mode::InputMode;
pub(crate) use list_top::ListTop;
pub(crate) use overlay::{
    AgentsAction, AgentsOverlay, AgentsRunMode, AgentsSection, ExtensionAction, ExtensionPage,
    ExtensionsOverlay, SubagentSetting,
};
pub use overlay::{
    LoginField, LoginOverlay, LoginStage, ModelChoice, ModelFocus, ModelInventory, ModelNotice,
    ModelOverlay, ModelPhase, OAuthLoginMethod, Overlay, ProviderEntry, ProviderKey, ProviderRow,
    ProviderStatus, SessionsOverlay, SettingsChange, SettingsOverlay, StatsOverlay, StatsPeriod,
    StatsTab, TreeActionTarget, TreeMode, TreeNavigationSelection, TreeOverlay, WarningsOverlay,
};
pub(crate) use overlay_input::{OverlayEffect, OverlayInputAction};
pub use plan::{PlanAction, PlanActionChooser, PlanControlFocus, PlanState};
pub use prompt::PromptComposer;
pub(crate) use prompt::{PromptAtomStyle, ReferenceToken, SubmittedPrompt};
pub(crate) use selection::{
    SelectionPoint, SelectionScrollDirection, SelectionSnapshot, TextSelection, TranscriptPoint,
    TranscriptSelectionSection, TranscriptSelectionSegment,
};
pub use stats_state::{CumulativeUsage, StatsState};
pub(crate) use status::ActiveTaskMetrics;
pub use status::StatusState;
pub use text_editor::TextEditor;
pub(crate) use text_editor::{TextEdit, TextEditKey, TextEditModifiers, normalize_paste_newlines};
pub use transcript_state::{ActiveRequest, PendingInput, TranscriptExpansion, TranscriptState};
pub(crate) use view_state::InputSurface;
pub use view_state::ViewState;

#[cfg(test)]
pub(crate) fn finished_tool_for_test(
    id: &str,
    name: &str,
    output: &str,
    is_error: bool,
    output_profile: mimir_tools::ToolOutputProfile,
    presentation: mimir_tools::ToolPresentation,
    duration: Option<std::time::Duration>,
) -> mimir_agent::FinishedTool {
    let duration = duration.unwrap_or_default();
    let mut details = serde_json::Value::Null;
    output_profile.write_to_details(&mut details);
    mimir_agent::ToolOutputProjection {
        display: mimir_agent::ToolDisplayProjection {
            text: output.to_string(),
            availability: mimir_agent::ToolDisplayAvailability::CanonicalMessage,
        },
        model_text: output.to_string(),
        raw_artifact: None,
        reductions: Vec::new(),
        retention: mimir_agent::ToolRetentionFacts {
            shell: None,
            source_reads: Vec::new(),
            file_changes: Vec::new(),
            retrieval: None,
            failure: mimir_agent::ToolFailureFacts {
                is_error,
                retry_policy: "none".to_string(),
                critical_lines: Vec::new(),
            },
        },
    }
    .write_to_details(&mut details);
    if let Some(map) = details.as_object_mut() {
        map.insert(
            "duration_ms".to_string(),
            serde_json::json!(u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)),
        );
        map.insert(
            "transcript_group_id".to_string(),
            serde_json::json!("test-tool-round"),
        );
    }
    mimir_agent::FinishedTool {
        invocation_id: id.to_string(),
        display_content: vec![],
        name: name.to_string(),
        id: id.to_string(),
        input: serde_json::Value::Null,
        result: output.to_string(),
        model_result: output.to_string(),
        is_error,
        outcome: if is_error {
            mimir_types::ToolOutcome::Failed
        } else {
            mimir_types::ToolOutcome::Completed
        },
        details,
        output_profile,
        presentation,
        duration,
    }
}
