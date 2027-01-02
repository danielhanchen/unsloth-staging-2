// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_plugin::presentation_types as wit;
use mimir_types as host;

pub(crate) fn output_profile_to_wit(
    profile: &mimir_tools::ToolOutputProfile,
) -> wit::ToolOutputProfile {
    use mimir_plugin::presentation_types as guest;
    use mimir_tools::ToolOutputProfile;

    match profile {
        ToolOutputProfile::Generic => guest::ToolOutputProfile::Generic,
        ToolOutputProfile::FileRead(profile) => {
            guest::ToolOutputProfile::FileRead(guest::FileReadProfile {
                files: profile
                    .files
                    .iter()
                    .map(|file| guest::FileReadEntry {
                        path: file.path.clone(),
                        start_line: file.start_line,
                        end_line: file.end_line,
                        total_lines: file.total_lines,
                        lines_returned: file.lines_returned,
                        requested_start_line: file.requested_start_line,
                        requested_end_line: file.requested_end_line,
                        content_fingerprint: file.content_fingerprint.clone(),
                    })
                    .collect(),
                content_fingerprint: profile.content_fingerprint.clone(),
            })
        }
        ToolOutputProfile::FileChange(profile) => {
            guest::ToolOutputProfile::FileChange(guest::FileChangeProfile {
                files: profile
                    .files
                    .iter()
                    .map(|file| guest::FileChangeFile {
                        path: file.path.clone(),
                        status: match file.status {
                            mimir_tools::FileChangeStatus::Created => "created",
                            mimir_tools::FileChangeStatus::Updated => "updated",
                            mimir_tools::FileChangeStatus::Deleted => "deleted",
                        }
                        .to_string(),
                        additions: file.additions,
                        deletions: file.deletions,
                        binary: file.binary,
                        partial: file.partial,
                        truncated: file.truncated,
                        unavailable: file.unavailable,
                        replacements: file.replacements,
                        complete: file.complete.as_ref().map(|complete| {
                            guest::FileChangeContents {
                                old_text: complete.old_text.clone(),
                                new_text: complete.new_text.clone(),
                            }
                        }),
                        hunks: file
                            .hunks
                            .iter()
                            .map(|hunk| guest::FileChangeHunk {
                                lines: hunk
                                    .lines
                                    .iter()
                                    .map(|line| guest::FileChangeLine {
                                        old_line: line.old_line,
                                        new_line: line.new_line,
                                        kind: match line.kind {
                                            mimir_tools::FileChangeLineKind::Context => "context",
                                            mimir_tools::FileChangeLineKind::Added => "added",
                                            mimir_tools::FileChangeLineKind::Removed => "removed",
                                        }
                                        .to_string(),
                                        content: line.content.clone(),
                                    })
                                    .collect(),
                            })
                            .collect(),
                    })
                    .collect(),
            })
        }
        ToolOutputProfile::Retrieval(profile) => {
            guest::ToolOutputProfile::Retrieval(guest::RetrievalProfile {
                subject: profile.subject.clone(),
                total: profile.total,
                shown: profile.shown,
                anchors: profile
                    .anchors
                    .iter()
                    .map(|anchor| guest::RetrievalAnchor {
                        label: anchor.label.clone(),
                        read_path: anchor.read_path.clone(),
                        start_line: anchor.start_line,
                        end_line: anchor.end_line,
                    })
                    .collect(),
            })
        }
    }
}

macro_rules! enum_codec {
    ($to_vis:vis $to:ident, $from:ident, $host:ident, $wire:ident, [$($variant:ident),+]) => {
        $to_vis fn $to(value: host::$host) -> wit::$wire {
            match value { $(host::$host::$variant => wit::$wire::$variant),+ }
        }
        fn $from(value: wit::$wire) -> host::$host {
            match value { $(wit::$wire::$variant => host::$host::$variant),+ }
        }
    };
}

enum_codec!(
    kind_to_wit,
    kind_from_wit,
    ToolDisplayKind,
    ToolDisplayKind,
    [
        Generic,
        Shell,
        FileRead,
        ImageView,
        FileChange,
        FileContentSearch,
        FilePathSearch,
        Status,
        Plan,
        Answer,
        UserRequest,
        Web,
        Agent,
        Mcp
    ]
);
enum_codec!(
    preview_to_wit,
    preview_from_wit,
    ToolPreviewPolicy,
    ToolPreviewPolicy,
    [Full, Compact]
);
enum_codec!(
    state_to_wit,
    state_from_wit,
    ToolResultState,
    ToolResultState,
    [Normal, Empty, NoMatches]
);
pub(crate) fn status_to_wit(value: host::SubagentRunStatus) -> wit::SubagentRunStatus {
    match value {
        host::SubagentRunStatus::Queued => wit::SubagentRunStatus::Queued,
        host::SubagentRunStatus::Running => wit::SubagentRunStatus::Running,
        host::SubagentRunStatus::Completed => wit::SubagentRunStatus::Completed,
        host::SubagentRunStatus::Failed => wit::SubagentRunStatus::Failed,
        host::SubagentRunStatus::Deadline => wit::SubagentRunStatus::Deadline,
        host::SubagentRunStatus::Stopped => wit::SubagentRunStatus::Stopped,
        host::SubagentRunStatus::Interrupted => wit::SubagentRunStatus::Interrupted,
    }
}

fn location_to_wit(value: &host::ToolLocation) -> wit::ToolLocation {
    wit::ToolLocation {
        path: value.path.clone(),
        line: value.line,
    }
}
fn location_from_wit(value: wit::ToolLocation) -> host::ToolLocation {
    host::ToolLocation {
        path: value.path,
        line: value.line,
    }
}

pub(crate) fn subagent_to_wit(
    value: &host::SubagentRunPresentation,
) -> wit::SubagentRunPresentation {
    wit::SubagentRunPresentation {
        attempt: value.attempt,
        agent_id: value.agent_id.clone(),
        agent: value.agent.clone(),
        model: value.model.clone(),
        description: value.description.clone(),
        status: status_to_wit(value.status),
        continued: value.continued,
        background: value.background,
        turns: value.turns,
        timeout_ms: value.timeout_ms,
        remaining_ms: value.remaining_ms,
        phase: value.phase.clone(),
        tool_uses: value.tool_uses,
        tokens: value.tokens,
        context_percent: value.context_percent,
        compactions: value.compactions,
        elapsed_ms: value.elapsed_ms,
    }
}

enum_codec!(
    semantic_to_wit,
    semantic_from_wit,
    ToolSemanticContent,
    ToolSemanticContent,
    [AnswerMarkdown, ReportMarkdown]
);

fn group_to_wit(value: &host::ToolRowGroup) -> wit::ToolRowGroup {
    wit::ToolRowGroup {
        key: value.key.clone(),
        label: value.label.clone(),
        item: value.item.clone(),
    }
}
fn group_from_wit(value: wit::ToolRowGroup) -> host::ToolRowGroup {
    host::ToolRowGroup {
        key: value.key,
        label: value.label,
        item: value.item,
    }
}

pub(crate) fn row_style_to_wit(value: &host::ToolRowStyle) -> wit::ToolRowStyle {
    wit::ToolRowStyle {
        title: value.title.clone(),
        quiet: value.quiet,
        group: value.group.as_ref().map(group_to_wit),
    }
}

pub(crate) fn presentation_to_wit(value: &host::ToolPresentation) -> wit::ToolPresentation {
    wit::ToolPresentation {
        title: value.title.clone(),
        running_title: value.running_title.clone(),
        display_kind: kind_to_wit(value.display_kind),
        summary: value.summary.clone(),
        locations: value.locations.iter().map(location_to_wit).collect(),
        result_state: state_to_wit(value.result_state),
        preview: preview_to_wit(value.preview),
        subagent: value.subagent.as_ref().map(subagent_to_wit),
        semantic_content: value.semantic_content.map(semantic_to_wit),
        quiet: value.quiet,
        group: value.group.as_ref().map(group_to_wit),
    }
}
pub(super) fn presentation_from_wit(value: wit::ToolPresentation) -> host::ToolPresentation {
    host::ToolPresentation {
        title: value.title,
        running_title: value.running_title,
        display_kind: kind_from_wit(value.display_kind),
        summary: value.summary,
        locations: value.locations.into_iter().map(location_from_wit).collect(),
        result_state: state_from_wit(value.result_state),
        preview: preview_from_wit(value.preview),
        subagent: value.subagent.map(mimir_plugin::subagent_run_from_wit),
        semantic_content: value.semantic_content.map(semantic_from_wit),
        quiet: value.quiet,
        group: value.group.map(group_from_wit),
    }
}
pub(super) fn overrides_to_wit(
    value: &host::ToolPresentationOverride,
) -> wit::ToolPresentationOverride {
    wit::ToolPresentationOverride {
        title: value.title.clone(),
        display_kind: value.display_kind.map(kind_to_wit),
        summary: value.summary.clone(),
        locations: value
            .locations
            .as_ref()
            .map(|values| values.iter().map(location_to_wit).collect()),
        result_state: value.result_state.map(state_to_wit),
        preview: value.preview.map(preview_to_wit),
        subagent: value.subagent.as_ref().map(subagent_to_wit),
    }
}
pub(super) fn overrides_from_wit(
    value: wit::ToolPresentationOverride,
) -> host::ToolPresentationOverride {
    host::ToolPresentationOverride {
        title: value.title,
        display_kind: value.display_kind.map(kind_from_wit),
        summary: value.summary,
        locations: value
            .locations
            .map(|values| values.into_iter().map(location_from_wit).collect()),
        result_state: value.result_state.map(state_from_wit),
        preview: value.preview.map(preview_from_wit),
        subagent: value.subagent.map(mimir_plugin::subagent_run_from_wit),
    }
}
pub(crate) fn invocation_to_wit(value: &host::ToolInvocation) -> wit::ToolInvocation {
    wit::ToolInvocation {
        id: value.id.clone(),
        start: presentation_to_wit(&value.start),
    }
}
pub(super) fn invocation_from_wit(value: wit::ToolInvocation) -> host::ToolInvocation {
    host::ToolInvocation {
        id: value.id,
        start: presentation_from_wit(value.start),
    }
}

pub(crate) fn display_to_wit(value: &host::DisplayContent) -> wit::DisplayContent {
    match value {
        host::DisplayContent::Text { text } => wit::DisplayContent::Text(text.clone()),
        host::DisplayContent::Image { source } => wit::DisplayContent::Image(wit::ImageSource {
            source_type: source.source_type.clone(),
            media_type: source.media_type.clone(),
            data: source.data.clone(),
            url: source.url.clone(),
            detail: source.detail.map(|detail| match detail {
                host::ImageDetail::Auto => wit::ImageDetail::Auto,
                host::ImageDetail::Low => wit::ImageDetail::Low,
                host::ImageDetail::High => wit::ImageDetail::High,
            }),
        }),
        host::DisplayContent::Audio { data, mime_type } => {
            wit::DisplayContent::Audio(wit::DisplayAudio {
                data: data.clone(),
                mime_type: mime_type.clone(),
            })
        }
        host::DisplayContent::ResourceText {
            uri,
            mime_type,
            text,
        } => wit::DisplayContent::ResourceText(wit::DisplayResourceText {
            uri: uri.clone(),
            mime_type: mime_type.clone(),
            text: text.clone(),
        }),
        host::DisplayContent::ResourceBlob {
            uri,
            mime_type,
            blob,
        } => wit::DisplayContent::ResourceBlob(wit::DisplayResourceBlob {
            uri: uri.clone(),
            mime_type: mime_type.clone(),
            blob: blob.clone(),
        }),
        host::DisplayContent::ResourceLink {
            uri,
            name,
            title,
            description,
            mime_type,
            size,
        } => wit::DisplayContent::ResourceLink(wit::DisplayResourceLink {
            uri: uri.clone(),
            name: name.clone(),
            title: title.clone(),
            description: description.clone(),
            mime_type: mime_type.clone(),
            size: *size,
        }),
    }
}
pub(super) fn display_from_wit(value: wit::DisplayContent) -> host::DisplayContent {
    match value {
        wit::DisplayContent::Text(text) => host::DisplayContent::Text { text },
        wit::DisplayContent::Image(source) => host::DisplayContent::Image {
            source: host::ImageSource {
                source_type: source.source_type,
                media_type: source.media_type,
                data: source.data,
                url: source.url,
                detail: source.detail.map(|detail| match detail {
                    wit::ImageDetail::Auto => host::ImageDetail::Auto,
                    wit::ImageDetail::Low => host::ImageDetail::Low,
                    wit::ImageDetail::High => host::ImageDetail::High,
                }),
            },
        },
        wit::DisplayContent::Audio(value) => host::DisplayContent::Audio {
            data: value.data,
            mime_type: value.mime_type,
        },
        wit::DisplayContent::ResourceText(value) => host::DisplayContent::ResourceText {
            uri: value.uri,
            mime_type: value.mime_type,
            text: value.text,
        },
        wit::DisplayContent::ResourceBlob(value) => host::DisplayContent::ResourceBlob {
            uri: value.uri,
            mime_type: value.mime_type,
            blob: value.blob,
        },
        wit::DisplayContent::ResourceLink(value) => host::DisplayContent::ResourceLink {
            uri: value.uri,
            name: value.name,
            title: value.title,
            description: value.description,
            mime_type: value.mime_type,
            size: value.size,
        },
    }
}
