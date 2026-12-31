// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{
    Arc, BTreeMap, BTreeSet, BrokerState, ContributionGeneration, Ordering, PreparedSurface,
    StoredContribution, SurfaceKind, TuiBrokerError, TuiBrokerService, TuiOwner, bump_revision,
};
use async_trait::async_trait;

/// An Activation-local handler, never a global callback name.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct InputHandlerId(pub(crate) u32);

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneCallback {
    pub handler: InputHandlerId,
    pub enabled: bool,
    pub focusable: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InputKey {
    Character(char),
    Escape,
    Tab,
    BackTab,
    Enter,
    Backspace,
    Delete,
    Up,
    Down,
    Left,
    Right,
    Home,
    End,
    PageUp,
    PageDown,
    Function(u8),
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "these flags represent independent capabilities or concurrent state, not mutually exclusive alternatives"
)]
pub struct InputModifiers {
    pub control: bool,
    pub alt: bool,
    pub shift: bool,
    pub super_key: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PointerAction {
    Down,
    Up,
    Drag,
    Move,
    ScrollUp,
    ScrollDown,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TuiInput {
    Key {
        key: InputKey,
        modifiers: InputModifiers,
    },
    Pointer {
        x: u16,
        y: u16,
        action: PointerAction,
        button: u8,
        modifiers: InputModifiers,
    },
    Paste(String),
    Control(ControlEvent),
    Dismiss,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ControlEvent {
    Change { control: String, value: String },
    Selection { control: String, value: String },
    Submit { control: String, value: String },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InputDisposition {
    Consumed,
    Pass,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HostFocus {
    Composer,
    Overlay,
    UserRequest,
    PlanReview,
    PlanView,
    TranscriptExpansion,
    Goal,
}

#[derive(Clone, Copy, Debug, Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "these flags represent independent capabilities or concurrent state, not mutually exclusive alternatives"
)]
pub struct HostInputState {
    pub overlay: bool,
    pub user_request: bool,
    pub plan_review: bool,
    pub plan_view: bool,
    pub transcript_expansion: bool,
    pub goal: bool,
}

impl HostInputState {
    fn focus(self) -> HostFocus {
        if self.overlay {
            HostFocus::Overlay
        } else if self.user_request {
            HostFocus::UserRequest
        } else if self.plan_review {
            HostFocus::PlanReview
        } else if self.plan_view {
            HostFocus::PlanView
        } else if self.transcript_expansion {
            HostFocus::TranscriptExpansion
        } else if self.goal {
            HostFocus::Goal
        } else {
            HostFocus::Composer
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FocusTarget {
    Host(HostFocus),
    Surface {
        owner: TuiOwner,
        generation: ContributionGeneration,
        handler: Option<InputHandlerId>,
        control: Option<String>,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SurfaceFocus {
    Handler(InputHandlerId),
    Control(String),
}

#[derive(Clone)]
pub(super) enum RememberedFocus {
    Host(HostFocus),
    Surface {
        owner: TuiOwner,
        stable_id: String,
        handler: Option<InputHandlerId>,
        control: Option<String>,
    },
}

impl RememberedFocus {
    fn capture(state: &BrokerState, target: FocusTarget) -> Option<Self> {
        match target {
            FocusTarget::Host(host) => Some(Self::Host(host)),
            FocusTarget::Surface {
                owner,
                generation,
                handler,
                control,
            } => state
                .contributions
                .get(&generation)
                .map(|stored| Self::Surface {
                    owner,
                    stable_id: stored.contribution.stable_id.clone(),
                    handler,
                    control,
                }),
        }
    }

    fn resolve(&self, state: &BrokerState) -> Option<FocusTarget> {
        match self {
            Self::Host(host) => Some(FocusTarget::Host(*host)),
            Self::Surface {
                owner,
                stable_id,
                handler,
                control,
            } => state
                .current
                .get(&(owner.clone(), stable_id.clone()))
                .map(|generation| FocusTarget::Surface {
                    owner: owner.clone(),
                    generation: *generation,
                    handler: *handler,
                    control: control.clone(),
                }),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InputOutcome {
    Consumed,
    Native(HostFocus),
    Reserved,
}

/// Addresses a surface lifetime, independent of later scene refreshes.
#[derive(Clone, Debug)]
pub struct TuiInputTarget {
    generation: ContributionGeneration,
    identity: ContributionGeneration,
    stable_id: String,
}

impl TuiInputTarget {
    #[must_use]
    pub const fn generation(&self) -> ContributionGeneration {
        self.generation
    }
}

#[async_trait]
pub trait TuiInputHandler: Send + Sync {
    async fn input(
        &self,
        target: TuiInputTarget,
        handler: InputHandlerId,
        input: TuiInput,
    ) -> Result<InputDisposition, String>;
}

#[derive(Clone)]
pub(super) struct InputSource {
    pub gate: mimir_runtime::UseGate,
    pub handler: Arc<dyn TuiInputHandler>,
}

#[derive(Default)]
pub(super) struct InteractionState {
    pub sources: BTreeMap<TuiOwner, InputSource>,
    pub dismissed: BTreeSet<(TuiOwner, String)>,
    pub prepared: Vec<PreparedSurface>,
    pub focus: Option<FocusTarget>,
    pub remembered: BTreeMap<Option<(TuiOwner, String)>, RememberedFocus>,
    pub modal: Option<ContributionGeneration>,
    pub view: Option<(TuiOwner, String)>,
    pub host: HostInputState,
    pub controls: BTreeMap<(TuiOwner, String), super::controls::SurfaceState>,
}

impl BrokerState {
    fn input_target(&self, generation: ContributionGeneration) -> Option<TuiInputTarget> {
        self.contributions
            .get(&generation)
            .map(|stored| TuiInputTarget {
                generation,
                identity: stored.identity,
                stable_id: stored.contribution.stable_id.clone(),
            })
    }

    fn input_surface(
        &self,
        owner: &TuiOwner,
        target: &TuiInputTarget,
    ) -> Option<&StoredContribution> {
        self.current
            .get(&(owner.clone(), target.stable_id.clone()))
            .and_then(|generation| self.contributions.get(generation))
            .filter(|stored| {
                stored.identity == target.identity
                    && stored.publication.load(Ordering::Acquire)
                    && self
                        .input
                        .sources
                        .get(owner)
                        .is_none_or(|source| source.gate.is_accepting())
            })
    }

    pub(super) fn live(&self, stored: &StoredContribution) -> bool {
        stored.publication.load(Ordering::Acquire)
            && !self
                .input
                .dismissed
                .contains(&(stored.owner.clone(), stored.contribution.stable_id.clone()))
            && self
                .input
                .sources
                .get(&stored.owner)
                .is_none_or(|source| source.gate.is_accepting())
    }

    fn current_surface(&self, owner: &TuiOwner, generation: ContributionGeneration) -> bool {
        self.contributions
            .get(&generation)
            .is_some_and(|stored| &stored.owner == owner && self.live(stored))
    }

    fn targets(&self) -> Vec<FocusTarget> {
        if self.input.host.overlay && self.input.modal.is_none() {
            return vec![FocusTarget::Host(HostFocus::Overlay)];
        }
        let mut targets = Vec::new();
        for surface in &self.input.prepared {
            if !self.current_surface(&surface.owner, surface.generation)
                || self
                    .input
                    .modal
                    .is_some_and(|modal| surface.generation != modal)
            {
                continue;
            }
            let mut any = false;
            for (handler, control) in &surface.content.targets {
                if surface.scene.callbacks.iter().any(|callback| {
                    callback.handler == *handler && callback.enabled && callback.focusable
                }) {
                    let target = FocusTarget::Surface {
                        owner: surface.owner.clone(),
                        generation: surface.generation,
                        handler: Some(*handler),
                        control: control.clone(),
                    };
                    if !targets.contains(&target) {
                        targets.push(target);
                    }
                    any = true;
                }
            }
            if !any
                && matches!(
                    surface.kind,
                    SurfaceKind::Overlay { .. } | SurfaceKind::View { .. }
                )
            {
                targets.push(FocusTarget::Surface {
                    owner: surface.owner.clone(),
                    generation: surface.generation,
                    handler: None,
                    control: None,
                });
            }
        }
        let terminal_view = self.input.prepared.iter().any(|surface| {
            Some(surface.generation) == self.selected_view
                && matches!(
                    surface.kind,
                    SurfaceKind::View {
                        extent: super::ViewExtent::Terminal | super::ViewExtent::Composer,
                        ..
                    }
                )
        });
        if self.input.modal.is_none() && !terminal_view {
            targets.push(FocusTarget::Host(self.input.host.focus()));
        }
        targets
    }

    pub(super) fn reconcile_input(&mut self) {
        self.remap_input();
        self.input
            .prepared
            .retain(|surface| self.contributions.contains_key(&surface.generation));
        self.input
            .dismissed
            .retain(|key| self.current.contains_key(key));
        self.input.remembered.retain(|scope, target| {
            scope
                .as_ref()
                .is_none_or(|key| self.current.contains_key(key))
                && match target {
                    RememberedFocus::Host(_) => true,
                    RememberedFocus::Surface {
                        owner, stable_id, ..
                    } => self
                        .current
                        .contains_key(&(owner.clone(), stable_id.clone())),
                }
        });
        let modal = self
            .input
            .prepared
            .iter()
            .rev()
            .find(|surface| {
                self.current_surface(&surface.owner, surface.generation)
                    && matches!(surface.kind, SurfaceKind::Overlay { modal: true })
            })
            .map(|surface| surface.generation);
        let view = self
            .input
            .prepared
            .iter()
            .find(|surface| {
                Some(surface.generation) == self.selected_view
                    && self.current_surface(&surface.owner, surface.generation)
            })
            .map(|surface| (surface.owner.clone(), surface.stable_id.clone()));
        // Suspending the view beneath a modal must not reset that modal's focus.
        let changed_scope = self.input.modal != modal || modal.is_none() && self.input.view != view;
        if changed_scope
            && self.input.modal.is_none()
            && let Some(focus) = self.input.focus.take()
            && let Some(focus) = RememberedFocus::capture(self, focus)
        {
            self.input.remembered.insert(self.input.view.clone(), focus);
        }
        self.input.modal = modal;
        self.input.view.clone_from(&view);
        let targets = self.targets();
        if changed_scope {
            self.input.focus = if modal.is_none() {
                self.input
                    .remembered
                    .get(&view)
                    .and_then(|target| target.resolve(self))
                    .filter(|target| targets.contains(target))
            } else {
                None
            };
        }
        if self
            .input
            .focus
            .as_ref()
            .is_none_or(|focus| !targets.contains(focus))
        {
            self.input.focus = if modal.is_none() && view.is_none() {
                targets
                    .iter()
                    .find(|target| matches!(target, FocusTarget::Host(_)))
                    .cloned()
            } else {
                None
            }
            .or_else(|| targets.first().cloned());
        }
    }
}

impl TuiBrokerService {
    pub(crate) fn resolve_input(
        &self,
        owner: &TuiOwner,
        target: &TuiInputTarget,
        handler: InputHandlerId,
        input: &TuiInput,
    ) -> Result<Option<ContributionGeneration>, String> {
        let state = self
            .inner
            .state
            .lock()
            .map_err(|_| "TUI Broker unavailable".to_string())?;
        let Some(stored) = state.input_surface(owner, target) else {
            return Ok(None);
        };
        if !matches!(input, TuiInput::Dismiss) && !state.live(stored) {
            return Ok(None);
        }
        let Some(scenes) = &stored.contribution.scenes else {
            return Ok(None);
        };
        let class = state
            .preparation
            .map_or(super::LayoutClass::Wide, |(width, _, _, _)| {
                super::LayoutClass::for_width(width)
            });
        let scene = super::layout::select_scene(scenes, class);
        if !scene
            .callbacks
            .iter()
            .any(|callback| callback.handler == handler && callback.enabled)
        {
            return Ok(None);
        }
        let control = match input {
            TuiInput::Control(
                ControlEvent::Change { control, .. }
                | ControlEvent::Selection { control, .. }
                | ControlEvent::Submit { control, .. },
            ) => Some(control),
            _ => None,
        };
        if control.is_some_and(|id| {
            !scene
                .header
                .iter()
                .chain(&scene.blocks)
                .chain(&scene.footer)
                .any(|block| {
                    super::controls::block_control(block)
                        .is_some_and(|control| &control.id == id && control.handler == handler)
                })
        }) {
            return Ok(None);
        }
        Ok(Some(stored.generation))
    }

    fn prepare_input(&self) {
        let preparation = self
            .inner
            .state
            .lock()
            .ok()
            .and_then(|state| state.preparation);
        if let Some((width, height, theme, host)) = preparation {
            self.prepare(width, height, theme, host);
        }
    }

    #[must_use]
    pub fn host_focus(&self) -> HostFocus {
        self.inner
            .state
            .lock()
            .map_or(HostFocus::Composer, |state| state.input.host.focus())
    }

    pub(crate) fn check_current(
        &self,
        owner: &TuiOwner,
        generation: ContributionGeneration,
    ) -> Result<(), TuiBrokerError> {
        let state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        if state
            .contributions
            .get(&generation)
            .is_some_and(|stored| &stored.owner == owner)
            && state
                .input
                .sources
                .get(owner)
                .is_none_or(|source| source.gate.is_accepting())
        {
            Ok(())
        } else {
            Err(TuiBrokerError::StaleGeneration(generation.get()))
        }
    }

    pub(crate) fn references_handler(&self, owner: &TuiOwner, handler: InputHandlerId) -> bool {
        self.inner.state.lock().is_ok_and(|state| {
            state.contributions.values().any(|stored| {
                &stored.owner == owner
                    && stored
                        .contribution
                        .scenes
                        .iter()
                        .flat_map(|scenes| {
                            std::iter::once(&scenes.wide)
                                .chain(scenes.narrow.iter())
                                .chain(scenes.tiny.iter())
                        })
                        .any(|scene| {
                            scene
                                .callbacks
                                .iter()
                                .any(|callback| callback.handler == handler)
                        })
            })
        })
    }

    pub fn withdraw_surface(
        &self,
        owner: &TuiOwner,
        generation: ContributionGeneration,
    ) -> Result<(), TuiBrokerError> {
        self.withdraw(owner, generation)
    }

    pub(crate) fn dismiss_from_source(
        &self,
        owner: &TuiOwner,
        generation: ContributionGeneration,
    ) -> Result<(), TuiBrokerError> {
        self.check_current(owner, generation)?;
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        let stored = state
            .contributions
            .get(&generation)
            .ok_or(TuiBrokerError::StaleGeneration(generation.get()))?;
        let key = (owner.clone(), stored.contribution.stable_id.clone());
        let changed = match stored.contribution.kind {
            SurfaceKind::Overlay { .. } => state.input.dismissed.insert(key),
            SurfaceKind::View { .. } => {
                let selected = state.selected_view == Some(generation);
                if selected {
                    state.selected_view = None;
                }
                selected
            }
            _ => return Err(TuiBrokerError::StaleGeneration(generation.get())),
        };
        if changed {
            let revision = bump_revision(&mut state);
            drop(state);
            self.inner.changes.send_replace(revision);
        }
        Ok(())
    }

    pub(crate) fn bind_input_source(
        &self,
        owner: TuiOwner,
        gate: mimir_runtime::UseGate,
        handler: Arc<dyn TuiInputHandler>,
    ) -> Result<(), TuiBrokerError> {
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        let closing = gate.clone();
        let inner = Arc::downgrade(&self.inner);
        tokio::spawn(async move {
            closing.closed().await;
            if let Some(inner) = inner.upgrade()
                && let Ok(mut state) = inner.state.lock()
            {
                let revision = bump_revision(&mut state);
                inner.changes.send_replace(revision);
            }
        });
        state
            .input
            .sources
            .insert(owner, InputSource { gate, handler });
        Ok(())
    }

    pub fn set_host_input(&self, host: HostInputState) {
        self.prepare_input();
        if let Ok(mut state) = self.inner.state.lock() {
            state.input.host = host;
            state.reconcile_input();
        }
    }

    #[must_use]
    pub fn focus_target(&self) -> Option<FocusTarget> {
        self.prepare_input();
        let mut state = self.inner.state.lock().ok()?;
        state.reconcile_input();
        state.input.focus.clone()
    }

    pub fn focus(
        &self,
        owner: &TuiOwner,
        generation: ContributionGeneration,
        focus: &SurfaceFocus,
    ) -> Result<(), TuiBrokerError> {
        self.prepare_input();
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        state.reconcile_input();
        let target = state
            .targets()
            .into_iter()
            .find(|target| match target {
                FocusTarget::Surface {
                    owner: target_owner,
                    generation: target_generation,
                    handler,
                    control,
                } if target_owner == owner && *target_generation == generation => match focus {
                    SurfaceFocus::Handler(expected) => {
                        handler == &Some(*expected) && control.is_none()
                    }
                    SurfaceFocus::Control(expected) => control.as_ref() == Some(expected),
                },
                _ => false,
            })
            .ok_or(TuiBrokerError::StaleGeneration(generation.get()))?;
        state.input.focus = Some(target);
        state.reveal_focus();
        let revision = bump_revision(&mut state);
        drop(state);
        self.inner.changes.send_replace(revision);
        Ok(())
    }

    pub fn present(
        &self,
        owner: &TuiOwner,
        generation: ContributionGeneration,
    ) -> Result<(), TuiBrokerError> {
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        let stored = state
            .contributions
            .get(&generation)
            .ok_or(TuiBrokerError::StaleGeneration(generation.get()))?;
        if &stored.owner != owner
            || !matches!(
                stored.contribution.kind,
                SurfaceKind::Overlay { .. } | SurfaceKind::View { .. }
            )
            || !stored.publication.load(Ordering::Acquire)
            || state
                .input
                .sources
                .get(owner)
                .is_some_and(|source| !source.gate.is_accepting())
        {
            return Err(TuiBrokerError::StaleGeneration(generation.get()));
        }
        match stored.contribution.kind {
            SurfaceKind::View { .. } => state.selected_view = Some(generation),
            SurfaceKind::Overlay { .. } => {
                let key = (owner.clone(), stored.contribution.stable_id.clone());
                state.input.dismissed.remove(&key);
            }
            _ => unreachable!("presentation accepts only views and overlays"),
        }
        let revision = bump_revision(&mut state);
        drop(state);
        self.inner.changes.send_replace(revision);
        Ok(())
    }

    /// Host state changes before delivery, so even a failed callback cannot reopen the surface.
    pub async fn dismiss(
        &self,
        owner: &TuiOwner,
        generation: ContributionGeneration,
    ) -> Result<(), String> {
        self.prepare_input();
        let target = {
            let state = self
                .inner
                .state
                .lock()
                .map_err(|_| "TUI Broker unavailable".to_string())?;
            state
                .input_target(generation)
                .filter(|target| state.input_surface(owner, target).is_some())
                .ok_or_else(|| "stale TUI surface".to_string())?
        };
        self.dismiss_input(owner, target).await
    }

    async fn dismiss_input(&self, owner: &TuiOwner, target: TuiInputTarget) -> Result<(), String> {
        let callback = {
            let mut state = self
                .inner
                .state
                .lock()
                .map_err(|_| "TUI Broker unavailable".to_string())?;
            let Some(stored) = state.input_surface(owner, &target) else {
                return Ok(());
            };
            let generation = stored.generation;
            if &stored.owner != owner
                || !matches!(
                    stored.contribution.kind,
                    SurfaceKind::Overlay { .. } | SurfaceKind::View { .. }
                )
            {
                return Err("stale TUI surface".to_string());
            }
            let key = (owner.clone(), stored.contribution.stable_id.clone());
            if state.input.dismissed.contains(&key)
                || (matches!(stored.contribution.kind, SurfaceKind::View { .. })
                    && state.selected_view != Some(generation))
            {
                return Ok(());
            }
            if !state.current_surface(owner, generation) {
                return Err("retiring TUI surface".to_string());
            }
            let class = state
                .preparation
                .map_or(super::LayoutClass::Wide, |(width, _, _, _)| {
                    super::LayoutClass::for_width(width)
                });
            let handler = stored.contribution.scenes.as_ref().and_then(|scenes| {
                super::layout::select_scene(scenes, class)
                    .callbacks
                    .iter()
                    .find(|callback| callback.enabled)
                    .map(|callback| callback.handler)
            });
            let callback = state
                .input
                .sources
                .get(owner)
                .cloned()
                .zip(handler)
                .map(|(source, handler)| {
                    let borrow = source.gate.acquire().map_err(|error| error.to_string())?;
                    Ok::<_, String>((source, handler, borrow))
                })
                .transpose()?;
            if state.selected_view == Some(generation) {
                state.selected_view = None;
            } else {
                state.input.dismissed.insert(key);
            }
            let revision = bump_revision(&mut state);
            state.reconcile_input();
            self.inner.changes.send_replace(revision);
            callback
        };
        if let Some((source, handler, _borrow)) = callback {
            source
                .handler
                .input(target, handler, TuiInput::Dismiss)
                .await?;
        }
        Ok(())
    }

    /// One event has one address; errors and stale completion are terminal, never Pass.
    #[expect(
        clippy::too_many_lines,
        reason = "input dispatch is an ordered state machine for focus, questions, overlays, and guest handlers"
    )]
    pub async fn route_input(&self, input: TuiInput) -> Result<InputOutcome, String> {
        use super::controls::ControlInput;

        self.prepare_input();
        if matches!(&input, TuiInput::Key { key: InputKey::Character('c' | 'C'), modifiers } if modifiers.control)
        {
            return Ok(InputOutcome::Reserved);
        }
        let dismissal = {
            let mut state = self
                .inner
                .state
                .lock()
                .map_err(|_| "TUI Broker unavailable".to_string())?;
            state.reconcile_input();
            if state.input.host.user_request || state.input.host.plan_review {
                return Ok(InputOutcome::Native(state.input.host.focus()));
            }
            if matches!(
                &input,
                TuiInput::Key {
                    key: InputKey::Escape,
                    ..
                }
            ) && !(state.input.host.overlay && state.input.modal.is_none())
            {
                state
                    .input
                    .prepared
                    .iter()
                    .rev()
                    .find(|surface| {
                        state.current_surface(&surface.owner, surface.generation)
                            && matches!(surface.kind, SurfaceKind::Overlay { .. })
                            && state
                                .input
                                .modal
                                .is_none_or(|modal| modal == surface.generation)
                    })
                    .or_else(|| {
                        state
                            .input
                            .prepared
                            .iter()
                            .find(|surface| Some(surface.generation) == state.selected_view)
                    })
                    .filter(|surface| matches!(surface.owner, TuiOwner::Guest { .. }))
                    .and_then(|surface| {
                        state
                            .input_target(surface.generation)
                            .map(|target| (surface.owner.clone(), target))
                    })
            } else {
                None
            }
        };
        if self.route_question(&input)? {
            return Ok(InputOutcome::Consumed);
        }
        if let Some((owner, target)) = dismissal {
            self.dismiss_input(&owner, target).await?;
            return Ok(InputOutcome::Consumed);
        }
        let (source, address, handler, borrow, target, view, modal, dispatched, typed) = {
            let mut state = self
                .inner
                .state
                .lock()
                .map_err(|_| "TUI Broker unavailable".to_string())?;
            state.reconcile_input();
            if state.input.host.overlay && state.input.modal.is_none() {
                return Ok(InputOutcome::Native(HostFocus::Overlay));
            }
            let target = if let TuiInput::Pointer { x, y, action, .. } = &input {
                let surface = state.input.prepared.iter().rev().find(|surface| {
                    state.current_surface(&surface.owner, surface.generation)
                        && state
                            .input
                            .modal
                            .is_none_or(|modal| modal == surface.generation)
                        && *x >= surface.area.x
                        && *y >= surface.area.y
                        && *x < surface.area.x.saturating_add(surface.area.width)
                        && *y < surface.area.y.saturating_add(surface.area.height)
                });
                if let Some(surface) = surface {
                    let hit =
                        surface.content.hits.iter().find(|hit| {
                            hit.contains(*x, *y)
                                && surface.scene.callbacks.iter().any(|callback| {
                                    callback.handler == hit.handler && callback.enabled
                                })
                        });
                    let target = FocusTarget::Surface {
                        owner: surface.owner.clone(),
                        generation: surface.generation,
                        handler: hit.map(|hit| hit.handler),
                        control: hit.and_then(|hit| hit.control.clone()),
                    };
                    if *action == PointerAction::Down {
                        let targets = state.targets();
                        let focus = if targets.contains(&target) {
                            Some(target.clone())
                        } else {
                            targets.into_iter().find(|candidate| {
                                matches!(
                                    candidate,
                                    FocusTarget::Surface { owner, generation, .. }
                                        if *owner == surface.owner && *generation == surface.generation
                                )
                            })
                        };
                        if let Some(focus) = focus {
                            state.input.focus = Some(focus);
                            state.reveal_focus();
                        }
                    }
                    Some(target)
                } else if state.input.modal.is_some() {
                    None
                } else {
                    let target = FocusTarget::Host(state.input.host.focus());
                    if *action == PointerAction::Down {
                        state.input.focus = Some(target.clone());
                    }
                    Some(target)
                }
            } else {
                state.input.focus.clone()
            };
            let Some(target) = target else {
                return Ok(InputOutcome::Consumed);
            };
            if let FocusTarget::Host(host) = target {
                if matches!(&input, TuiInput::Key { key: InputKey::Tab, modifiers } if modifiers.control)
                {
                    cycle_focus(&mut state, false);
                    self.inner.changes.send_replace(bump_revision(&mut state));
                    return Ok(InputOutcome::Consumed);
                }
                return Ok(InputOutcome::Native(host));
            }
            let FocusTarget::Surface {
                ref owner,
                generation,
                handler,
                ..
            } = target
            else {
                unreachable!()
            };
            if matches!(
                &input,
                TuiInput::Key {
                    key: InputKey::Escape,
                    ..
                }
            ) && state.contributions.get(&generation).is_some_and(|stored| {
                matches!(stored.contribution.kind, SurfaceKind::Inline { .. })
            }) {
                state.input.focus = Some(FocusTarget::Host(HostFocus::Composer));
                self.inner.changes.send_replace(bump_revision(&mut state));
                return Ok(InputOutcome::Consumed);
            }

            if matches!(owner, TuiOwner::Native(_)) {
                return Ok(InputOutcome::Native(state.input.host.focus()));
            }
            if let TuiInput::Key {
                key: InputKey::Tab | InputKey::BackTab,
                modifiers,
            } = &input
            {
                cycle_focus(
                    &mut state,
                    modifiers.shift
                        || matches!(
                            input,
                            TuiInput::Key {
                                key: InputKey::BackTab,
                                ..
                            }
                        ),
                );
                self.inner.changes.send_replace(bump_revision(&mut state));
                return Ok(InputOutcome::Consumed);
            }
            let (dispatched, typed) = match state.control_input(&target, &input) {
                ControlInput::Consumed => {
                    self.inner.changes.send_replace(bump_revision(&mut state));
                    return Ok(InputOutcome::Consumed);
                }
                ControlInput::Event(event) => {
                    self.inner.changes.send_replace(bump_revision(&mut state));
                    (TuiInput::Control(event), true)
                }
                ControlInput::Unhandled => (input.clone(), false),
            };
            let Some(handler) = handler else {
                return Ok(InputOutcome::Consumed);
            };
            let Some(address) = state.input_target(generation) else {
                return Ok(InputOutcome::Consumed);
            };
            let source = state
                .input
                .sources
                .get(owner)
                .cloned()
                .ok_or_else(|| "TUI handler has no active source".to_string())?;
            let borrow = source.gate.acquire().map_err(|error| error.to_string())?;
            (
                source,
                address,
                handler,
                borrow,
                target,
                state.selected_view,
                state.input.modal,
                dispatched,
                typed,
            )
        };
        let generation = address.generation;
        let outcome = source.handler.input(address, handler, dispatched).await;
        drop(borrow);
        let outcome = outcome?;
        self.prepare_input();
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| "TUI Broker unavailable".to_string())?;
        state.reconcile_input();
        let FocusTarget::Surface { owner, .. } = &target else {
            unreachable!()
        };
        if typed
            || !state.current_surface(owner, generation)
            || state.selected_view != view
            || state.input.modal != modal
        {
            return Ok(InputOutcome::Consumed);
        }
        Ok(match outcome {
            InputDisposition::Consumed => InputOutcome::Consumed,
            InputDisposition::Pass => {
                let focus = state.input.focus.clone();
                let outcome = fallback(&mut state, generation, &input);
                if state.input.focus != focus {
                    self.inner.changes.send_replace(bump_revision(&mut state));
                }
                outcome
            }
        })
    }
}

fn cycle_focus(state: &mut BrokerState, backwards: bool) {
    let targets = state.targets();
    if targets.is_empty() {
        return;
    }
    let index = state
        .input
        .focus
        .as_ref()
        .and_then(|focus| targets.iter().position(|target| target == focus))
        .unwrap_or(0);
    let index = if backwards {
        (index + targets.len() - 1) % targets.len()
    } else {
        (index + 1) % targets.len()
    };
    state.input.focus = Some(targets[index].clone());
    state.reveal_focus();
}

/// An Esc passed back leaves a docked surface and stops: it would cancel the running turn.
fn fallback(
    state: &mut BrokerState,
    generation: ContributionGeneration,
    input: &TuiInput,
) -> InputOutcome {
    if let TuiInput::Key {
        key: InputKey::Tab | InputKey::BackTab,
        ..
    } = input
    {
        cycle_focus(
            state,
            matches!(
                input,
                TuiInput::Key {
                    key: InputKey::BackTab,
                    ..
                }
            ),
        );
        InputOutcome::Consumed
    } else if matches!(
        input,
        TuiInput::Key {
            key: InputKey::Escape,
            ..
        }
    ) && state.contributions.get(&generation).is_some_and(|stored| {
        matches!(
            stored.contribution.kind,
            SurfaceKind::Panel { .. } | SurfaceKind::HostSlot { .. }
        )
    }) {
        state.input.focus = Some(FocusTarget::Host(HostFocus::Composer));
        InputOutcome::Consumed
    } else if state.input.modal.is_some() || state.selected_view.is_some() {
        InputOutcome::Consumed
    } else {
        InputOutcome::Native(state.input.host.focus())
    }
}
