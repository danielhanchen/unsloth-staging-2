// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod contributions;
mod scene;
pub use scene::*;
mod layout;
mod validation;
use validation::validate_batch;

mod input;
pub use input::*;

mod composer;
pub use composer::*;
mod controls;
pub use controls::{
    FocusMarker, PreparedContent, PreparedRow, TabStrip, split_viewport, tab_strip,
};
mod question;
pub use question::{Question, QuestionAnswer, QuestionChoice, QuestionHandle};

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    future::Future,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use mimir_runtime::ServiceKey;
use thiserror::Error;
use unicode_width::UnicodeWidthStr;

pub const TUI_BROKER_SERVICE: ServiceKey<TuiBrokerService> = ServiceKey::new("mimir.tui-broker");

pub const MAX_SCENE_WIDTH: u16 = 512;
pub const MAX_SCENE_HEIGHT: u16 = 512;

type SnapshotFuture = Pin<Box<dyn Future<Output = Result<(), String>> + Send>>;
type SnapshotSaver =
    Arc<dyn Fn(mimir_memory::PluginDisplaySnapshot, InlineAnchor) -> SnapshotFuture + Send + Sync>;

#[derive(Clone)]
pub struct TuiBrokerService {
    inner: Arc<BrokerInner>,
}

struct BrokerInner {
    next_generation: AtomicU64,
    state: Mutex<BrokerState>,

    composer: Mutex<composer::ComposerState>,

    changes: tokio::sync::watch::Sender<u64>,
    snapshot_saver: Option<SnapshotSaver>,
}

#[derive(Default)]
struct BrokerState {
    contributions: BTreeMap<ContributionGeneration, StoredContribution>,
    current: HashMap<(TuiOwner, String), ContributionGeneration>,
    revision: u64,
    diagnostics: Vec<TuiDiagnostic>,

    selected_view: Option<ContributionGeneration>,
    input: input::InteractionState,
    preparation: Option<(u16, u16, u64, HostFrame)>,
    questions: BTreeMap<ContributionGeneration, question::QuestionState>,
    saved_snapshots: HashSet<ContributionGeneration>,
    next_inline_sequence: u64,
    markdown_renderer: Option<MarkdownRenderer>,

    pending_inline_boundaries: Vec<InlineAnchor>,
}

#[derive(Clone)]
struct StoredContribution {
    owner: TuiOwner,
    generation: ContributionGeneration,
    identity: ContributionGeneration,
    contribution: SurfaceContribution,
    publication: Arc<std::sync::atomic::AtomicBool>,
    inline_anchor: Option<InlineAnchor>,
}

impl Default for TuiBrokerService {
    fn default() -> Self {
        Self::new()
    }
}

/// Rows must fit the supplied width in display cells.
pub type MarkdownRenderer = fn(&str, u16) -> Vec<Vec<SceneSpan>>;

impl TuiBrokerService {
    #[must_use]
    pub fn new() -> Self {
        Self::from_snapshot_saver(None)
    }

    /// Call before publishing surfaces: its rows are authoritative for measurement, scrolling and saved projections.
    #[must_use]
    pub fn with_markdown_renderer(self, render: MarkdownRenderer) -> Self {
        self.inner
            .state
            .lock()
            .expect("new broker state")
            .markdown_renderer = Some(render);
        self
    }

    #[must_use]
    pub fn has_visible_progress(&self) -> bool {
        self.inner.state.lock().is_ok_and(|state| {
            state
                .input
                .prepared
                .iter()
                .any(|surface| surface.content.rows.iter().any(|row| row.indeterminate))
        })
    }

    #[must_use]
    pub fn with_snapshot_saver<F, Fut>(save: F) -> Self
    where
        F: Fn(mimir_memory::PluginDisplaySnapshot, InlineAnchor) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), String>> + Send + 'static,
    {
        Self::from_snapshot_saver(Some(Arc::new(move |snapshot, anchor| {
            Box::pin(save(snapshot, anchor))
        })))
    }

    fn from_snapshot_saver(snapshot_saver: Option<SnapshotSaver>) -> Self {
        let (changes, _) = tokio::sync::watch::channel(0);
        Self {
            inner: Arc::new(BrokerInner {
                next_generation: AtomicU64::new(1),
                state: Mutex::new(BrokerState::default()),

                composer: Mutex::new(composer::ComposerState::default()),
                changes,
                snapshot_saver,
            }),
        }
    }

    /// Saves one current inline revision exactly once as an inert session entry.
    pub async fn save_snapshot(
        &self,
        owner: &TuiOwner,
        generation: ContributionGeneration,
    ) -> Result<bool, TuiBrokerError> {
        let (snapshot, anchor, saver) = {
            let mut state = self
                .inner
                .state
                .lock()
                .map_err(|_| TuiBrokerError::Unavailable)?;
            if state.saved_snapshots.contains(&generation) {
                return Ok(false);
            }
            let stored = state
                .contributions
                .get(&generation)
                .filter(|stored| state.live(stored) && &stored.owner == owner)
                .ok_or(TuiBrokerError::StaleGeneration(generation.get()))?;
            let SurfaceKind::Inline {
                title,
                fallback,
                saveable: true,
            } = &stored.contribution.kind
            else {
                return Err(TuiBrokerError::SnapshotUnavailable);
            };
            let TuiOwner::Guest { plugin_id, .. } = owner else {
                return Err(TuiBrokerError::SnapshotUnavailable);
            };
            let rows = state
                .input
                .prepared
                .iter()
                .find(|surface| surface.generation == generation)
                .map(|surface| surface.content.rows.clone())
                .unwrap_or_default();
            let lines = rows
                .into_iter()
                .take(mimir_memory::MAX_PLUGIN_SNAPSHOT_LINES)
                .map(|row| mimir_memory::PluginSnapshotLine {
                    spans: row
                        .spans
                        .into_iter()
                        .take(mimir_memory::MAX_PLUGIN_SNAPSHOT_SPANS)
                        .map(SurfaceKind::snapshot_span)
                        .collect(),
                })
                .collect();
            let anchor = stored
                .inline_anchor
                .ok_or(TuiBrokerError::SnapshotUnavailable)?;
            let snapshot = mimir_memory::PluginDisplaySnapshot {
                plugin_id: plugin_id.clone(),
                title: title.clone(),
                revision: generation.get(),

                anchor: mimir_memory::PluginSnapshotAnchor {
                    turn: anchor.turn,
                    part: anchor.part,
                    sequence: anchor.sequence,
                },
                lines,
                fallback: fallback.clone(),
            };
            let saver = self
                .inner
                .snapshot_saver
                .clone()
                .ok_or(TuiBrokerError::SnapshotUnavailable)?;
            state.saved_snapshots.insert(generation);
            (snapshot, anchor, saver)
        };
        if let Err(error) = saver(snapshot, anchor).await {
            if let Ok(mut state) = self.inner.state.lock() {
                state.saved_snapshots.remove(&generation);
            }
            return Err(TuiBrokerError::SnapshotFailed(error));
        }
        Ok(true)
    }

    #[must_use]
    pub fn subscribe(&self) -> tokio::sync::watch::Receiver<u64> {
        self.inner.changes.subscribe()
    }

    /// `None` selects the host transcript.
    pub fn select_view(
        &self,
        generation: Option<ContributionGeneration>,
    ) -> Result<(), TuiBrokerError> {
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        if let Some(generation) = generation {
            let Some(stored) = state.contributions.get(&generation) else {
                return Err(TuiBrokerError::StaleGeneration(generation.get()));
            };
            let key = (stored.owner.clone(), stored.contribution.stable_id.clone());
            if state.current.get(&key).copied() != Some(generation)
                || !matches!(stored.contribution.kind, SurfaceKind::View { .. })
            {
                return Err(TuiBrokerError::StaleGeneration(generation.get()));
            }
        }
        if state.selected_view == generation {
            return Ok(());
        }
        state.selected_view = generation;
        let revision = bump_revision(&mut state);
        drop(state);
        self.inner.changes.send_replace(revision);
        Ok(())
    }

    /// The live selected view, including while native questions temporarily suspend it.
    #[must_use]
    pub fn selected_view_extent(&self) -> Option<ViewExtent> {
        let state = self.inner.state.lock().ok()?;
        let stored = state.contributions.get(&state.selected_view?)?;
        if !state.live(stored) {
            return None;
        }
        match stored.contribution.kind {
            SurfaceKind::View { extent, .. } => Some(extent),
            _ => None,
        }
    }

    #[must_use]
    pub fn snapshot(&self) -> Vec<(TuiOwner, ContributionGeneration, SurfaceContribution)> {
        let Ok(state) = self.inner.state.lock() else {
            return Vec::new();
        };
        let mut visible = state
            .contributions
            .values()
            .filter(|stored| state.live(stored))
            .cloned()
            .collect::<Vec<_>>();
        visible.sort_by(|left, right| {
            left.owner
                .order_key()
                .cmp(&right.owner.order_key())
                .then_with(|| {
                    left.contribution
                        .author_order
                        .cmp(&right.contribution.author_order)
                })
                .then_with(|| {
                    left.contribution
                        .stable_id
                        .cmp(&right.contribution.stable_id)
                })
                .then_with(|| left.generation.cmp(&right.generation))
        });
        visible
            .into_iter()
            .map(|stored| (stored.owner, stored.generation, stored.contribution))
            .collect()
    }

    #[must_use]
    pub fn prepared_inline_surfaces(&self) -> Vec<PreparedSurface> {
        self.inner.state.lock().map_or_else(
            |_| Vec::new(),
            |state| {
                state
                    .input
                    .prepared
                    .iter()
                    .filter(|surface| matches!(surface.kind, SurfaceKind::Inline { .. }))
                    .cloned()
                    .collect()
            },
        )
    }

    /// Drains first-publication boundaries so the host can split mutable stream parts.
    #[must_use]
    pub fn take_inline_boundaries(&self) -> Vec<InlineAnchor> {
        self.inner.state.lock().map_or_else(
            |_| Vec::new(),
            |mut state| std::mem::take(&mut state.pending_inline_boundaries),
        )
    }

    /// Call when the host changes branch incarnation.
    pub fn retire_inline_surfaces(&self) {
        let Ok(mut state) = self.inner.state.lock() else {
            return;
        };
        let retired = state
            .contributions
            .iter()
            .filter_map(|(generation, stored)| {
                matches!(stored.contribution.kind, SurfaceKind::Inline { .. }).then_some((
                    *generation,
                    stored.owner.clone(),
                    stored.contribution.stable_id.clone(),
                ))
            })
            .collect::<Vec<_>>();
        if retired.is_empty() {
            state.pending_inline_boundaries.clear();
            return;
        }
        for (generation, owner, stable_id) in retired {
            if let Some(stored) = state.contributions.remove(&generation) {
                stored.publication.store(false, Ordering::Release);
            }
            state.current.remove(&(owner, stable_id));
            state.saved_snapshots.remove(&generation);
        }
        state.pending_inline_boundaries.clear();
        state.reconcile_input();
        let revision = bump_revision(&mut state);
        drop(state);
        self.inner.changes.send_replace(revision);
    }

    /// Offscreen inline blocks stay cached but are excluded from input.
    pub fn place_inline_surfaces(
        &self,
        scene: &mut PreparedScene,
        placements: &[(ContributionGeneration, SceneRect)],
    ) {
        let placement = placements.iter().copied().collect::<HashMap<_, _>>();
        for surface in &mut scene.surfaces {
            if matches!(surface.kind, SurfaceKind::Inline { .. })
                && let Some(area) = placement.get(&surface.generation)
            {
                surface.area = *area;
            }
        }
        scene.surfaces.retain(|surface| {
            !matches!(surface.kind, SurfaceKind::Inline { .. })
                || placement.contains_key(&surface.generation)
        });
        if let Ok(mut state) = self.inner.state.lock()
            && state.revision == scene.source_revision
        {
            state.prepare_controls(&mut scene.surfaces);
        }
    }

    #[must_use]
    pub fn native_region_visible(&self, region: HostRegion) -> bool {
        let Ok(state) = self.inner.state.lock() else {
            return false;
        };
        !state.contributions.values().filter(|stored| state.live(stored)).any(|stored| {
            matches!(stored.contribution.kind, SurfaceKind::View { extent: ViewExtent::Terminal, .. }) && state.selected_view == Some(stored.generation)
                || matches!(stored.owner, TuiOwner::Guest { .. }) && matches!(stored.contribution.kind, SurfaceKind::Replacement { region: target } | SurfaceKind::Hidden { region: target } if target == region)
        })
    }

    #[must_use]
    pub fn revision(&self) -> u64 {
        self.inner.state.lock().map_or(0, |state| state.revision)
    }

    #[must_use]
    pub fn diagnostics(&self) -> Vec<TuiDiagnostic> {
        self.inner
            .state
            .lock()
            .map_or_else(|_| Vec::new(), |state| state.diagnostics.clone())
    }

    pub fn note_diagnostic(&self, diagnostic: TuiDiagnostic) {
        if let Ok(mut state) = self.inner.state.lock() {
            state.diagnostics.push(diagnostic);
            let revision = bump_revision(&mut state);
            drop(state);
            self.inner.changes.send_replace(revision);
        }
    }

    fn reserve_generations(
        &self,
        count: usize,
    ) -> Result<Vec<ContributionGeneration>, TuiBrokerError> {
        let count = u64::try_from(count).map_err(|_| TuiBrokerError::GenerationExhausted)?;
        let start = self
            .inner
            .next_generation
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |next| {
                next.checked_add(count)
            })
            .map_err(|_| TuiBrokerError::GenerationExhausted)?;
        Ok((0..count)
            .map(|offset| ContributionGeneration(start + offset))
            .collect())
    }

    fn withdraw(
        &self,
        owner: &TuiOwner,
        generation: ContributionGeneration,
    ) -> Result<(), TuiBrokerError> {
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        let Some(stored) = state.contributions.get(&generation) else {
            return Ok(());
        };
        if &stored.owner != owner {
            return Err(TuiBrokerError::StaleGeneration(generation.get()));
        }
        let stable_id = stored.contribution.stable_id.clone();
        let input_key = (owner.clone(), stable_id.clone());
        state.contributions.remove(&generation);
        state.questions.remove(&generation);
        state.input.controls.remove(&input_key);
        state.input.dismissed.remove(&input_key);
        if state
            .current
            .get(&(owner.clone(), stable_id.clone()))
            .copied()
            == Some(generation)
        {
            state.current.remove(&(owner.clone(), stable_id));
        }
        if state.selected_view == Some(generation) {
            state.selected_view = None;
        }
        let revision = bump_revision(&mut state);
        drop(state);
        self.inner.changes.send_replace(revision);
        Ok(())
    }
}

pub struct TuiRegistration {
    service: TuiBrokerService,
    owner: TuiOwner,
    generation: ContributionGeneration,
}

impl TuiRegistration {
    #[must_use]
    pub const fn generation(&self) -> ContributionGeneration {
        self.generation
    }

    pub fn retire(self) -> Result<(), TuiBrokerError> {
        self.service.withdraw(&self.owner, self.generation)
    }
}

fn bump_revision(state: &mut BrokerState) -> u64 {
    state.revision = state.revision.saturating_add(1);
    state.revision
}
