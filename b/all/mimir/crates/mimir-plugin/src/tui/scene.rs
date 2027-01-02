// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{Error, InputHandlerId, SceneCallback};

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TuiOwner {
    Native(String),
    Guest {
        plugin_id: String,
        activation_id: String,
    },
}

impl TuiOwner {
    pub fn native(id: impl Into<String>) -> Self {
        Self::Native(id.into())
    }

    pub fn guest(plugin_id: impl Into<String>, activation_id: impl Into<String>) -> Self {
        Self::Guest {
            plugin_id: plugin_id.into(),
            activation_id: activation_id.into(),
        }
    }

    pub(super) fn order_key(&self) -> (u8, &str, &str) {
        match self {
            Self::Native(id) => (0, id, ""),
            Self::Guest {
                plugin_id,
                activation_id,
            } => (1, plugin_id, activation_id),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Tone {
    #[default]
    Normal,
    Muted,
    Accent,
    Success,
    Warning,
    Error,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Emphasis {
    #[default]
    Plain,
    Bold,
    Dim,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Decoration {
    pub italic: bool,
    pub underline: bool,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SceneSpan {
    pub text: String,
    pub tone: Tone,
    pub emphasis: Emphasis,
    pub decoration: Decoration,
    /// Validated absolute URL.
    pub link: Option<String>,
    /// Host only; guest spans use tone and emphasis.
    pub style: Option<ratatui_core::style::Style>,
}

impl SceneSpan {
    pub fn plain(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            ..Self::default()
        }
    }

    #[must_use]
    pub(crate) fn toned(text: impl Into<String>, tone: Tone) -> Self {
        Self {
            tone,
            ..Self::plain(text)
        }
    }

    #[must_use]
    pub(crate) fn restyled(&self, text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            tone: self.tone,
            emphasis: self.emphasis,
            decoration: self.decoration,
            link: self.link.clone(),
            style: self.style,
        }
    }

    pub(super) fn same_style(&self, other: &Self) -> bool {
        self.tone == other.tone
            && self.emphasis == other.emphasis
            && self.decoration == other.decoration
            && self.link == other.link
            && self.style == other.style
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneLine {
    pub spans: Vec<SceneSpan>,
    pub callback: Option<InputHandlerId>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneControl {
    pub id: String,
    pub handler: InputHandlerId,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Align {
    Start,
    End,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ColumnWidth {
    /// The widest cell; shrinks once fill columns have none left.
    Fit,
    Fixed(u16),
    Fill,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SceneColumn {
    pub width: ColumnWidth,
    pub align: Align,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneTableRow {
    /// One cell per column; cells never wrap.
    pub cells: Vec<Vec<SceneSpan>>,
    pub callback: Option<InputHandlerId>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneTable {
    pub columns: Vec<SceneColumn>,
    pub rows: Vec<SceneTableRow>,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TabStyle {
    #[default]
    Filled,
    Plain,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneTab {
    pub id: String,
    pub label: Vec<SceneSpan>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SceneBlock {
    Line(SceneLine),
    Paragraph(Vec<SceneSpan>),
    Markdown(String),
    Table(SceneTable),
    Tabs {
        control: SceneControl,
        style: TabStyle,
        items: Vec<SceneTab>,
        selected: String,
    },
    TextField {
        control: SceneControl,
        label: Vec<SceneSpan>,
        value: String,
        placeholder: String,
    },
    Progress {
        label: Vec<SceneSpan>,
        current: u64,
        total: Option<u64>,
    },
    Divider,
    Spacer(u16),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SceneBounds {
    pub min_width: u16,
    pub preferred_width: u16,
    pub min_height: u16,
    pub max_height: u16,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneSnapshot {
    pub bounds: SceneBounds,
    pub callbacks: Vec<SceneCallback>,
    pub header: Vec<SceneBlock>,
    pub blocks: Vec<SceneBlock>,
    pub footer: Vec<SceneBlock>,
}

impl SceneSnapshot {
    pub(super) fn all_blocks(&self) -> impl Iterator<Item = &SceneBlock> {
        self.header.iter().chain(&self.blocks).chain(&self.footer)
    }

    pub(super) fn callback(&self, handler: InputHandlerId) -> Option<&SceneCallback> {
        self.callbacks
            .iter()
            .find(|callback| callback.handler == handler)
    }

    pub(super) fn has_focusable_rows(&self) -> bool {
        let focusable = |handler: &Option<InputHandlerId>| {
            handler
                .and_then(|handler| self.callback(handler))
                .is_some_and(|callback| callback.focusable)
        };
        self.all_blocks().any(|block| match block {
            SceneBlock::Line(line) => focusable(&line.callback),
            SceneBlock::Table(table) => table.rows.iter().any(|row| focusable(&row.callback)),
            SceneBlock::Tabs { control, .. } => focusable(&Some(control.handler)),
            _ => false,
        })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResponsiveScenes {
    pub wide: SceneSnapshot,
    pub narrow: Option<SceneSnapshot>,
    pub tiny: Option<SceneSnapshot>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum PanelRole {
    Navigation,
    Inspection,
    Activity,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum HostSlot {
    AboveTranscript,
    BelowTranscript,
    AboveComposer,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum HostRegion {
    Header,
    ComposerStatus,
    Footer,
    WorkStatus,
    Subagents,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ViewExtent {
    Composer,
    #[default]
    Content,
    Terminal,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SurfaceKind {
    View {
        title: String,
        extent: ViewExtent,
    },
    Panel {
        role: PanelRole,
        fill_height: bool,
    },
    HostSlot {
        slot: HostSlot,
    },
    Inline {
        title: String,
        fallback: String,
        saveable: bool,
    },
    Overlay {
        modal: bool,
    },
    Replacement {
        region: HostRegion,
    },
    Hidden {
        region: HostRegion,
    },
}

const PANEL_PADDED_MIN_HEIGHT: u16 = 5;
/// Columns left of a row that hold its focus marker.
pub(super) const MARKER_WIDTH: u16 = 2;

impl SurfaceKind {
    #[must_use]
    pub fn content_area(&self, area: SceneRect) -> SceneRect {
        let wide = |padding: u16| if area.width >= 8 { padding } else { 0 };
        let (left, right, top, bottom) = match self {
            Self::View {
                extent: ViewExtent::Composer,
                ..
            } => {
                let (top, bottom) = match area.height {
                    0..=2 => (0, 0),
                    3..=6 => (1, 0),
                    _ => (2, 1),
                };
                (wide(2), wide(2), top, bottom)
            }
            Self::View { .. } => (wide(2), wide(2), 0, 0),
            Self::Overlay { .. } if area.width >= 8 && area.height >= 7 => (3, 3, 2, 2),
            Self::Overlay { .. } if area.width >= 8 && area.height >= 5 => (3, 3, 1, 1),
            Self::Panel { .. } => {
                let padded = u16::from(area.height >= PANEL_PADDED_MIN_HEIGHT);
                (wide(3), wide(2), padded, padded)
            }
            _ => (0, 0, 0, 0),
        };
        SceneRect {
            x: area.x.saturating_add(left),
            y: area.y.saturating_add(top),
            width: area.width.saturating_sub(left + right),
            height: area.height.saturating_sub(top + bottom),
        }
    }

    /// Measurement and drawing must share this width.
    #[must_use]
    pub(super) fn row_area(&self, scene: &SceneSnapshot, area: SceneRect) -> SceneRect {
        let content = self.content_area(area);
        // The border or rule, a blank column, then the marker's own columns.
        let chrome = u16::from(match self {
            Self::Overlay { .. } => area.width >= 8 && area.height >= 5,
            Self::Panel { .. } => content.x > area.x,
            _ => false,
        });
        let room = area.x.saturating_add(MARKER_WIDTH + 2 * chrome);
        let gutter = room.saturating_sub(content.x);
        if gutter == 0 || content.width <= gutter || !scene.has_focusable_rows() {
            return content;
        }
        SceneRect {
            x: content.x + gutter,
            width: content.width - gutter,
            ..content
        }
    }

    pub(super) fn horizontal_chrome(&self) -> u16 {
        match self {
            Self::Panel { .. } => 5,
            Self::Overlay { .. } => 6,
            _ => 0,
        }
    }

    pub(super) fn vertical_chrome(&self, content: u16) -> u16 {
        match self {
            Self::View {
                extent: ViewExtent::Composer,
                ..
            } => 3,
            Self::Overlay { .. } => 4,
            Self::Panel { .. } if content.saturating_add(2) >= PANEL_PADDED_MIN_HEIGHT => 2,
            _ => 0,
        }
    }

    pub(super) fn snapshot_span(span: SceneSpan) -> mimir_memory::PluginSnapshotSpan {
        mimir_memory::PluginSnapshotSpan {
            text: span.text,
            style: span.style,
            tone: match span.tone {
                Tone::Normal => mimir_memory::PluginSnapshotTone::Normal,
                Tone::Muted => mimir_memory::PluginSnapshotTone::Muted,
                Tone::Accent => mimir_memory::PluginSnapshotTone::Accent,
                Tone::Success => mimir_memory::PluginSnapshotTone::Success,
                Tone::Warning => mimir_memory::PluginSnapshotTone::Warning,
                Tone::Error => mimir_memory::PluginSnapshotTone::Error,
            },
            emphasis: match span.emphasis {
                Emphasis::Plain => mimir_memory::PluginSnapshotEmphasis::Plain,
                Emphasis::Bold => mimir_memory::PluginSnapshotEmphasis::Bold,
                Emphasis::Dim => mimir_memory::PluginSnapshotEmphasis::Dim,
            },
            italic: span.decoration.italic,
            underline: span.decoration.underline,
            link: span.link,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SurfaceContribution {
    pub stable_id: String,
    pub author_order: i32,
    pub kind: SurfaceKind,
    pub scenes: Option<ResponsiveScenes>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SurfaceRefresh {
    pub expected: ContributionGeneration,
    pub contribution: SurfaceContribution,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ContributionGeneration(pub(super) u64);

impl ContributionGeneration {
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    #[must_use]
    pub const fn from_raw(value: u64) -> Option<Self> {
        if value == 0 { None } else { Some(Self(value)) }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LayoutClass {
    Wide,
    Narrow,
    Tiny,
}

impl LayoutClass {
    #[must_use]
    pub const fn for_width(width: u16) -> Self {
        if width >= 100 {
            Self::Wide
        } else if width >= 48 {
            Self::Narrow
        } else {
            Self::Tiny
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SceneRect {
    pub x: u16,
    pub y: u16,
    pub width: u16,
    pub height: u16,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct InlineAnchor {
    /// Committed transcript turns when this block first appeared.
    pub turn: usize,
    /// Parts already visible in the then-progressing turn.
    pub part: usize,
    pub sequence: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HostFrame {
    /// Yields extension views to a native question or review decision.
    pub host_input: bool,
    pub header_height: u16,
    pub input_height: u16,
    pub composer_status_height: u16,
    pub footer_height: u16,
    pub inline_menu_height: u16,
    pub transcript_gap_height: u16,
    pub min_transcript_height: u16,
    pub transcript_turns: usize,
    pub progressing_parts: usize,
}

impl Default for HostFrame {
    fn default() -> Self {
        Self {
            host_input: false,
            header_height: 0,
            input_height: 0,
            composer_status_height: 0,
            footer_height: 0,
            inline_menu_height: 0,
            transcript_gap_height: 0,
            min_transcript_height: 1,
            transcript_turns: 0,
            progressing_parts: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PreparedHostFrame {
    pub header: SceneRect,
    pub messages: SceneRect,
    pub above_composer: SceneRect,
    pub inline_menu: SceneRect,
    pub composer_status: SceneRect,
    pub input: SceneRect,
    pub footer: SceneRect,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HostSlotHeights {
    pub above_transcript: u16,
    pub below_transcript: u16,
    pub above_composer: u16,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PreparedSurface {
    pub owner: TuiOwner,
    pub generation: ContributionGeneration,
    pub stable_id: String,
    pub kind: SurfaceKind,
    pub scene: SceneSnapshot,
    pub area: SceneRect,
    pub content: super::PreparedContent,
    /// Inline surfaces only; retained across scene refreshes.
    pub inline_anchor: Option<InlineAnchor>,
}

impl PreparedSurface {
    #[must_use]
    pub fn content_area(&self) -> SceneRect {
        self.kind.content_area(self.area)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PreparedScene {
    pub class: LayoutClass,
    pub host_view: SceneRect,
    pub host_slots: HostSlotHeights,
    pub frame: PreparedHostFrame,
    pub replaced_regions: std::collections::BTreeSet<HostRegion>,
    pub selected_view: Option<ViewExtent>,
    pub surfaces: Vec<PreparedSurface>,
    pub source_revision: u64,
    pub theme_revision: u64,
}

impl PreparedScene {
    #[must_use]
    pub fn native_region_visible(&self, region: HostRegion) -> bool {
        self.selected_view != Some(ViewExtent::Terminal)
            && !(self.selected_view == Some(ViewExtent::Composer)
                && matches!(region, HostRegion::ComposerStatus | HostRegion::Footer))
            && !self.replaced_regions.contains(&region)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TuiDiagnostic {
    pub owner: TuiOwner,
    pub stable_id: String,
    pub message: String,
}

#[derive(Debug, Error, Eq, PartialEq)]
pub enum TuiBrokerError {
    #[error("a scene commit must contain at least one surface")]
    InvalidBatchSize,
    #[error("surface identity is invalid: {0}")]
    InvalidIdentity(String),
    #[error("duplicate surface `{0}` in one atomic commit")]
    DuplicateSurface(String),
    #[error("scene for `{surface}` is invalid: {message}")]
    InvalidScene { surface: String, message: String },
    #[error("contribution generation space is exhausted")]
    GenerationExhausted,
    #[error("contribution generation {0} is not current for this owner")]
    StaleGeneration(u64),
    #[error("surface does not support saved snapshots")]
    SnapshotUnavailable,
    #[error("saving the snapshot failed: {0}")]
    SnapshotFailed(String),

    #[error("composer contribution is invalid: {0}")]
    InvalidInput(String),

    #[error("TUI Broker state is unavailable")]
    Unavailable,
}
