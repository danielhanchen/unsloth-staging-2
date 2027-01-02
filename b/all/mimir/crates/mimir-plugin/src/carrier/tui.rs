// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{
    Arc, Emphasis, GuestInterceptor, GuestStore, HashMap, HashSet, HostSlot, Ordering, PanelRole,
    Resource, ResponsiveScenes, SceneBlock, SceneBounds, SceneLine, SceneSnapshot, SceneSpan,
    SurfaceContribution, SurfaceKind, SurfaceRefresh, Tone, TuiBrokerService, TuiOwner,
    async_trait, bindings,
};
use crate::tui::{
    CompletionCandidate, CompletionHandler, CompletionRequest, ComposerDraft, ComposerEdit,
    ComposerRegistration, ContributionGeneration, InputDisposition, InputHandlerId, InputKey,
    InputModifiers, PointerAction, SceneCallback, Shortcut, TuiInput, TuiInputHandler,
    TuiInputTarget,
};
pub use bindings::mimir::tui::tui_broker as wit;

pub use bindings::mimir::tui::composer as composer_wit;

pub(super) mod callback {
    wasmtime::component::bindgen!({
        path: "../mimir-plugin-sdk/wit",
        world: "tui-callback",
        exports: { default: async | store },
        with: {
            "mimir:tui/tui-broker@9.0.0": super::wit,
            "mimir:plugin-core/plugin-runtime@3.0.0": super::super::bindings::mimir::plugin_core::plugin_runtime,
        },
    });
}

#[derive(Default)]
pub(super) struct Resources {
    pub has_handler_export: bool,

    pub has_completion_export: bool,
    completion_callbacks: HashSet<u32>,
    composer_registrations: HashMap<u32, ComposerRegistration>,
    callbacks: HashSet<u32>,
    surfaces: HashMap<u32, ContributionGeneration>,
    bound: bool,
}

impl GuestStore {
    fn tui_owner(&self) -> TuiOwner {
        TuiOwner::guest(
            self.plugin_id.clone(),
            self.activation().activation_id.clone(),
        )
    }

    fn tui_service(&self) -> Result<TuiBrokerService, String> {
        if !self.activation().gate.is_accepting() {
            return Err("TUI Activation is retiring".to_string());
        }
        self.activation()
            .tui_broker
            .clone()
            .ok_or_else(|| "TUI Broker unavailable".to_string())
    }

    fn tui_surface(
        &self,
        surface: &Resource<wit::SurfaceHandle>,
    ) -> Result<ContributionGeneration, String> {
        let generation = self
            .tui_resources
            .surfaces
            .get(&surface.rep())
            .copied()
            .ok_or_else(|| "unknown TUI surface resource".to_string())?;
        self.tui_service()?
            .check_current(&self.tui_owner(), generation)
            .map_err(|error| error.to_string())?;
        Ok(generation)
    }

    fn validate_tui_callbacks(&self, contributions: &[SurfaceContribution]) -> Result<(), String> {
        for contribution in contributions {
            for scene in contribution.scenes.iter().flat_map(|scenes| {
                std::iter::once(&scenes.wide)
                    .chain(scenes.narrow.iter())
                    .chain(scenes.tiny.iter())
            }) {
                if scene.callbacks.iter().any(|SceneCallback { handler, .. }| {
                    !self.tui_resources.callbacks.contains(&handler.0)
                }) {
                    let message = "TUI scene refers to a dropped handler resource".to_string();
                    self.activation()
                        .mount_failure
                        .report("tui", message.clone());
                    return Err(message);
                }
            }
        }
        Ok(())
    }

    fn bind_tui(&mut self) -> Result<(), String> {
        if self.tui_resources.bound {
            return Ok(());
        }
        let activation = self.activation().clone();
        let broker = self.tui_service()?;
        let owner = self.tui_owner();
        broker
            .bind_input_source(
                owner.clone(),
                activation.gate.clone(),
                Arc::new(activation.interceptor()),
            )
            .map_err(|error| error.to_string())?;
        activation
            .recovery_ledger
            .lock()
            .map_err(|_| "guest recovery ledger unavailable".to_string())?
            .push("TUI input and surfaces".to_string(), move || async move {
                broker
                    .retire_owner(&owner)
                    .map_err(|error| error.to_string())
            });
        self.tui_resources.bound = true;
        Ok(())
    }

    fn tui_handles(
        &mut self,
        registrations: Vec<crate::TuiRegistration>,
    ) -> Vec<Resource<wit::SurfaceHandle>> {
        registrations
            .into_iter()
            .map(|registration| {
                let rep = self.next_callback_rep();
                self.tui_resources
                    .surfaces
                    .insert(rep, registration.generation());
                Resource::new_own(rep)
            })
            .collect()
    }
}

impl wit::HostInputHandler for GuestStore {
    fn new(&mut self) -> Resource<wit::InputHandler> {
        if !self.tui_resources.has_handler_export {
            self.activation().mount_failure.report(
                "tui",
                "interactive TUI contribution requires the exact tui-input-handler export"
                    .to_string(),
            );
        }
        let rep = self.next_callback_rep();
        self.tui_resources.callbacks.insert(rep);
        Resource::new_own(rep)
    }

    /// The owned handle and every borrow passed to `input` share this rep.
    fn id(&mut self, handler: Resource<wit::InputHandler>) -> u64 {
        u64::from(handler.rep())
    }

    fn drop(&mut self, handler: Resource<wit::InputHandler>) -> wasmtime::Result<()> {
        self.tui_resources.callbacks.remove(&handler.rep());
        if let Some(activation) = &self.activation
            && let Some(broker) = &activation.tui_broker
            && broker.references_handler(&self.tui_owner(), InputHandlerId(handler.rep()))
        {
            activation.mount_failure.report(
                "tui",
                "TUI handler dropped while referenced by a current scene".to_string(),
            );
        }
        Ok(())
    }
}

pub(super) mod completion_callback {
    wasmtime::component::bindgen!({
        path: "../mimir-plugin-sdk/wit",
        world: "completion-callback",
        exports: { default: async | store },
        with: {
            "mimir:tui/composer@9.0.0": super::composer_wit,
            "mimir:plugin-core/plugin-runtime@3.0.0": super::super::bindings::mimir::plugin_core::plugin_runtime,
        },
    });
}

impl wit::HostSurfaceHandle for GuestStore {
    fn drop(&mut self, surface: Resource<wit::SurfaceHandle>) -> wasmtime::Result<()> {
        if let Some(generation) = self.tui_resources.surfaces.remove(&surface.rep())
            && let Some(broker) = &self.activation().tui_broker
        {
            broker.withdraw_surface(&self.tui_owner(), generation)?;
        }
        Ok(())
    }
}

impl composer_wit::Host for GuestStore {
    fn bind_shortcut(
        &mut self,
        binding: composer_wit::Shortcut,
        command: Resource<bindings::mimir::commands::human_commands::Registration>,
    ) -> Result<Resource<composer_wit::ShortcutRegistration>, String> {
        let command_name = self
            .commands
            .get(&command.rep())
            .filter(|registration| !registration.closing.is_closing())
            .ok_or("unknown or closed Human Command registration")?
            .name
            .clone();
        self.bind_tui()?;
        let registration = self
            .tui_service()?
            .register_shortcut(
                self.tui_owner(),
                Shortcut {
                    key: host_key(binding.key),
                    modifiers: host_modifiers(binding.modifiers),
                    command: format!("{}:{command_name}", self.plugin_id),
                },
            )
            .map_err(|error| error.to_string())?;
        Ok(self.composer_registration(registration))
    }

    fn register_completions(
        &mut self,
        trigger: String,
        provider: Resource<composer_wit::CompletionProvider>,
    ) -> Result<Resource<composer_wit::CompletionRegistration>, String> {
        if !self
            .tui_resources
            .completion_callbacks
            .contains(&provider.rep())
        {
            return Err("unknown completion provider resource".into());
        }
        self.bind_tui()?;
        let activation = self.activation().clone();
        let guest = activation.interceptor();
        let registration = self
            .tui_service()?
            .register_completion(
                self.tui_owner(),
                trigger,
                activation.gate,
                Arc::new(GuestCompletionHandler {
                    guest,
                    provider: provider.rep(),
                }),
            )
            .map_err(|error| error.to_string())?;
        Ok(self.completion_registration(registration))
    }

    fn snapshot(&mut self) -> Result<composer_wit::Draft, String> {
        self.bind_tui()?;
        self.tui_service()?
            .composer_draft()
            .map(guest_draft)
            .ok_or_else(|| "native composer is not attached".into())
    }

    fn edit(&mut self, edit: composer_wit::TextEdit) -> Result<composer_wit::Draft, String> {
        self.bind_tui()?;
        let edit = host_edit(edit);
        self.tui_service()?.edit_composer(edit).map(guest_draft)
    }
}

impl GuestStore {
    fn composer_registration(
        &mut self,
        registration: ComposerRegistration,
    ) -> Resource<composer_wit::ShortcutRegistration> {
        let rep = self.next_callback_rep();
        self.tui_resources
            .composer_registrations
            .insert(rep, registration);
        Resource::new_own(rep)
    }

    fn completion_registration(
        &mut self,
        registration: ComposerRegistration,
    ) -> Resource<composer_wit::CompletionRegistration> {
        let rep = self.next_callback_rep();
        self.tui_resources
            .composer_registrations
            .insert(rep, registration);
        Resource::new_own(rep)
    }
}

impl composer_wit::HostCompletionProvider for GuestStore {
    fn new(&mut self) -> Resource<composer_wit::CompletionProvider> {
        if !self.tui_resources.has_completion_export {
            self.activation().mount_failure.report(
                "tui",
                "completion provider requires the exact completion-handler export".into(),
            );
        }
        let rep = self.next_callback_rep();
        self.tui_resources.completion_callbacks.insert(rep);
        Resource::new_own(rep)
    }

    fn drop(
        &mut self,
        provider: Resource<composer_wit::CompletionProvider>,
    ) -> wasmtime::Result<()> {
        self.tui_resources
            .completion_callbacks
            .remove(&provider.rep());
        Ok(())
    }
}

impl composer_wit::HostShortcutRegistration for GuestStore {
    fn drop(
        &mut self,
        registration: Resource<composer_wit::ShortcutRegistration>,
    ) -> wasmtime::Result<()> {
        self.tui_resources
            .composer_registrations
            .remove(&registration.rep());
        Ok(())
    }
}

impl composer_wit::HostCompletionRegistration for GuestStore {
    fn drop(
        &mut self,
        registration: Resource<composer_wit::CompletionRegistration>,
    ) -> wasmtime::Result<()> {
        self.tui_resources
            .composer_registrations
            .remove(&registration.rep());
        Ok(())
    }
}

struct GuestCompletionHandler {
    guest: GuestInterceptor,
    provider: u32,
}

#[async_trait]
impl CompletionHandler for GuestCompletionHandler {
    async fn complete(
        &self,
        request: CompletionRequest,
    ) -> Result<Vec<CompletionCandidate>, String> {
        let expected_session_id = request.draft.session_id.clone();
        let expected_revision = request.draft.revision;
        let provider = self.provider;
        self.guest
            .endpoint()?
            .call(
                super::driver::Invocation {
                    point: "tui-completion",
                    ..Default::default()
                },
                move |bindings, accessor, context| {
                    Box::pin(async move {
                        let callback = bindings
                            .completion
                            .as_ref()
                            .ok_or_else(|| wasmtime::format_err!("completion export missing"))?;
                        let outcome = callback
                            .mimir_tui_completion_handler()
                            .call_complete(
                                accessor,
                                Resource::new_borrow(provider),
                                context,
                                guest_completion_request(request),
                            )
                            .await?;
                        Ok(outcome.map(|items| {
                            items
                                .into_iter()
                                .filter_map(|candidate| {
                                    host_completion_candidate(
                                        candidate,
                                        &expected_session_id,
                                        expected_revision,
                                    )
                                })
                                .collect()
                        }))
                    })
                },
            )
            .await
    }
}

fn host_modifiers(flags: wit::Modifiers) -> InputModifiers {
    InputModifiers {
        control: flags.contains(wit::Modifiers::CONTROL),
        alt: flags.contains(wit::Modifiers::ALT),
        shift: flags.contains(wit::Modifiers::SHIFT),
        super_key: flags.contains(wit::Modifiers::SUPER_KEY),
    }
}

fn host_key(key: wit::Key) -> InputKey {
    match key {
        wit::Key::Character(character) => InputKey::Character(character),
        wit::Key::Escape => InputKey::Escape,
        wit::Key::Tab => InputKey::Tab,
        wit::Key::BackTab => InputKey::BackTab,
        wit::Key::Enter => InputKey::Enter,
        wit::Key::Backspace => InputKey::Backspace,
        wit::Key::Delete => InputKey::Delete,
        wit::Key::Up => InputKey::Up,
        wit::Key::Down => InputKey::Down,
        wit::Key::Left => InputKey::Left,
        wit::Key::Right => InputKey::Right,
        wit::Key::Home => InputKey::Home,
        wit::Key::End => InputKey::End,
        wit::Key::PageUp => InputKey::PageUp,
        wit::Key::PageDown => InputKey::PageDown,
        wit::Key::Function(number) => InputKey::Function(number),
    }
}

fn guest_draft(draft: ComposerDraft) -> composer_wit::Draft {
    composer_wit::Draft {
        token: composer_wit::DraftToken {
            session_id: draft.session_id,
            revision: draft.revision,
        },
        text: draft.text,
        cursor: u32::try_from(draft.cursor).unwrap_or(u32::MAX),
    }
}

fn host_edit(edit: composer_wit::TextEdit) -> ComposerEdit {
    ComposerEdit {
        session_id: edit.token.session_id,
        revision: edit.token.revision,
        range: usize::try_from(edit.start).unwrap_or(usize::MAX)
            ..usize::try_from(edit.end).unwrap_or(usize::MAX),
        replacement: edit.replacement,
        cursor: usize::try_from(edit.cursor).unwrap_or(usize::MAX),
    }
}

fn guest_completion_request(
    request: CompletionRequest,
) -> completion_callback::exports::mimir::tui::completion_handler::Request {
    completion_callback::exports::mimir::tui::completion_handler::Request {
        draft: guest_draft(request.draft),
        query: request.query,
    }
}

fn host_completion_candidate(
    candidate: completion_callback::exports::mimir::tui::completion_handler::Candidate,
    expected_session_id: &str,
    expected_revision: u64,
) -> Option<CompletionCandidate> {
    let edit = host_edit(candidate.edit);
    if edit.session_id != expected_session_id || edit.revision != expected_revision {
        return None;
    }
    Some(CompletionCandidate {
        label: candidate.label,
        description: candidate.description,
        replacement: edit.replacement,
        range: edit.range,
        cursor: edit.cursor,
    })
}

impl wit::HostWithStore<GuestStore> for wasmtime::component::HasSelf<GuestStore> {
    async fn ask(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        question: wit::Question,
    ) -> Result<wit::QuestionAnswer, String> {
        let mut pending = accessor.with(|mut access| {
            let store = access.get();
            if !store.activation().publication.load(Ordering::Acquire) {
                return Err("questions require a published Activation".to_string());
            }
            store.bind_tui()?;
            store.tui_service()?.begin_question(
                store.tui_owner(),
                crate::tui::Question {
                    prompt: question.prompt,
                    choices: question
                        .choices
                        .into_iter()
                        .map(|choice| crate::tui::QuestionChoice {
                            label: choice.label,
                            description: choice.description,
                        })
                        .collect(),
                },
            )
        })?;
        pending
            .receive()
            .await
            .map(|answer| match answer {
                crate::tui::QuestionAnswer::Selected { index, label } => {
                    wit::QuestionAnswer::Selected(wit::SelectedAnswer { index, label })
                }
                crate::tui::QuestionAnswer::Custom(text) => wit::QuestionAnswer::Custom(text),
                crate::tui::QuestionAnswer::Cancelled => wit::QuestionAnswer::Cancelled,
            })
            .map_err(|_| "question closed".to_string())
    }

    async fn save(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        surface: Resource<wit::SurfaceHandle>,
    ) -> Result<bool, String> {
        let (broker, owner, generation) = accessor.with(|mut access| {
            let store = access.get();
            Ok::<_, String>((
                store.tui_service()?,
                store.tui_owner(),
                store.tui_surface(&surface)?,
            ))
        })?;
        broker
            .save_snapshot(&owner, generation)
            .await
            .map_err(|error| error.to_string())
    }
}

impl wit::Host for GuestStore {
    fn commit(
        &mut self,
        contributions: Vec<wit::Contribution>,
    ) -> Result<Vec<Resource<wit::SurfaceHandle>>, String> {
        let activation = self.activation().clone();
        let contributions = contributions
            .into_iter()
            .map(host_tui_contribution)
            .collect::<Result<Vec<_>, _>>()?;
        self.validate_tui_callbacks(&contributions)?;
        self.bind_tui()?;
        let registrations = self
            .tui_service()?
            .commit(self.tui_owner(), contributions, activation.publication)
            .map_err(|error| error.to_string())?;
        Ok(self.tui_handles(registrations))
    }

    fn refresh(&mut self, refreshes: Vec<wit::SceneRefresh>) -> Result<(), String> {
        if !self.activation().publication.load(Ordering::Acquire) {
            return Err("TUI refresh is only available after Activation".to_string());
        }
        let handles = refreshes
            .iter()
            .map(|refresh| refresh.surface.rep())
            .collect::<Vec<_>>();
        let refreshes = refreshes
            .into_iter()
            .map(|refresh| {
                Ok(SurfaceRefresh {
                    expected: self.tui_surface(&refresh.surface)?,
                    contribution: host_tui_contribution(refresh.contribution)?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        self.validate_tui_callbacks(
            &refreshes
                .iter()
                .map(|refresh| refresh.contribution.clone())
                .collect::<Vec<_>>(),
        )?;
        let registrations = self
            .tui_service()?
            .refresh(self.tui_owner(), refreshes)
            .map_err(|error| error.to_string())?;
        for (handle, registration) in handles.into_iter().zip(registrations) {
            self.tui_resources
                .surfaces
                .insert(handle, registration.generation());
        }
        Ok(())
    }

    fn focus(
        &mut self,
        surface: Resource<wit::SurfaceHandle>,
        target: wit::FocusTarget,
    ) -> Result<(), String> {
        let generation = self.tui_surface(&surface)?;
        let target = match target {
            wit::FocusTarget::Handler(handler) => {
                crate::SurfaceFocus::Handler(InputHandlerId(handler.rep()))
            }
            wit::FocusTarget::Control(control) => crate::SurfaceFocus::Control(control),
        };
        self.tui_service()?
            .focus(&self.tui_owner(), generation, &target)
            .map_err(|error| error.to_string())
    }

    fn present(&mut self, surface: Resource<wit::SurfaceHandle>) -> Result<(), String> {
        let generation = self.tui_surface(&surface)?;
        self.tui_service()?
            .present(&self.tui_owner(), generation)
            .map_err(|error| error.to_string())
    }

    fn dismiss(&mut self, surface: Resource<wit::SurfaceHandle>) -> Result<(), String> {
        let generation = self.tui_surface(&surface)?;
        // The source already knows it requested dismissal; do not re-enter its actor.
        self.tui_service()?
            .dismiss_from_source(&self.tui_owner(), generation)
            .map_err(|error| error.to_string())
    }
}

#[async_trait]
impl TuiInputHandler for GuestInterceptor {
    async fn input(
        &self,
        target: TuiInputTarget,
        handler: InputHandlerId,
        input: TuiInput,
    ) -> Result<InputDisposition, String> {
        self.endpoint()?
            .call(
                super::driver::Invocation {
                    point: "tui-input",
                    ..Default::default()
                },
                move |bindings, accessor, context| {
                    Box::pin(async move {
                        let surface_rep =
                            accessor.with(|mut access| -> Result<Option<u32>, String> {
                                let store = access.get();
                                let activation = store.activation();
                                let broker = activation
                                    .tui_broker
                                    .as_ref()
                                    .ok_or_else(|| "TUI Broker unavailable".to_string())?;
                                let owner = TuiOwner::guest(
                                    store.plugin_id.clone(),
                                    activation.activation_id.clone(),
                                );
                                let Some(generation) =
                                    broker.resolve_input(&owner, &target, handler, &input)?
                                else {
                                    return Ok(None);
                                };
                                if !store.tui_resources.callbacks.contains(&handler.0) {
                                    return Err("TUI handler resource dropped".into());
                                }
                                store
                                    .tui_resources
                                    .surfaces
                                    .iter()
                                    .find_map(|(rep, current)| {
                                        (*current == generation).then_some(*rep)
                                    })
                                    .map(Some)
                                    .ok_or_else(|| "TUI surface resource dropped".to_string())
                            });
                        let surface_rep = match surface_rep {
                            Ok(Some(rep)) => rep,
                            Ok(None) => return Ok(Ok(InputDisposition::Consumed)),
                            Err(error) => return Ok(Err(error)),
                        };
                        let callback = bindings
                            .tui
                            .as_ref()
                            .ok_or_else(|| wasmtime::format_err!("TUI input export missing"))?;
                        let outcome = callback
                            .mimir_tui_tui_input_handler()
                            .call_input(
                                accessor,
                                Resource::new_borrow(handler.0),
                                context,
                                Resource::new_borrow(surface_rep),
                                guest_input(input),
                            )
                            .await?;
                        Ok(outcome.map(|outcome| match outcome {
                            wit::Disposition::Consumed => InputDisposition::Consumed,
                            wit::Disposition::Pass => InputDisposition::Pass,
                        }))
                    })
                },
            )
            .await
    }
}

fn modifiers(input: InputModifiers) -> wit::Modifiers {
    let mut flags = wit::Modifiers::empty();
    if input.control {
        flags |= wit::Modifiers::CONTROL;
    }
    if input.alt {
        flags |= wit::Modifiers::ALT;
    }
    if input.shift {
        flags |= wit::Modifiers::SHIFT;
    }
    if input.super_key {
        flags |= wit::Modifiers::SUPER_KEY;
    }
    flags
}

fn guest_input(input: TuiInput) -> wit::InputEvent {
    match input {
        TuiInput::Key {
            key,
            modifiers: flags,
        } => wit::InputEvent::Key(wit::Keyboard {
            key: match key {
                InputKey::Character(character) => wit::Key::Character(character),
                InputKey::Escape => wit::Key::Escape,
                InputKey::Tab => wit::Key::Tab,
                InputKey::BackTab => wit::Key::BackTab,
                InputKey::Enter => wit::Key::Enter,
                InputKey::Backspace => wit::Key::Backspace,
                InputKey::Delete => wit::Key::Delete,
                InputKey::Up => wit::Key::Up,
                InputKey::Down => wit::Key::Down,
                InputKey::Left => wit::Key::Left,
                InputKey::Right => wit::Key::Right,
                InputKey::Home => wit::Key::Home,
                InputKey::End => wit::Key::End,
                InputKey::PageUp => wit::Key::PageUp,
                InputKey::PageDown => wit::Key::PageDown,
                InputKey::Function(number) => wit::Key::Function(number),
            },
            modifiers: modifiers(flags),
        }),
        TuiInput::Pointer {
            x,
            y,
            action,
            button,
            modifiers: flags,
        } => wit::InputEvent::Pointer(wit::Pointer {
            x,
            y,
            action: match action {
                PointerAction::Down => wit::PointerAction::Down,
                PointerAction::Up => wit::PointerAction::Up,
                PointerAction::Drag => wit::PointerAction::Drag,
                PointerAction::Move => wit::PointerAction::Move,
                PointerAction::ScrollUp => wit::PointerAction::ScrollUp,
                PointerAction::ScrollDown => wit::PointerAction::ScrollDown,
            },
            button,
            modifiers: modifiers(flags),
        }),
        TuiInput::Paste(text) => wit::InputEvent::Paste(text),
        TuiInput::Control(event) => wit::InputEvent::Control(match event {
            crate::ControlEvent::Change { control, value } => {
                wit::ControlEvent::Change(wit::ControlValue { control, value })
            }
            crate::ControlEvent::Selection { control, value } => {
                wit::ControlEvent::Selection(wit::ControlValue { control, value })
            }
            crate::ControlEvent::Submit { control, value } => {
                wit::ControlEvent::Submit(wit::ControlValue { control, value })
            }
        }),
        TuiInput::Dismiss => wit::InputEvent::Dismiss,
    }
}

fn host_tui_span(span: wit::Span) -> SceneSpan {
    SceneSpan {
        text: span.text,
        tone: match span.tone {
            wit::Tone::Normal => Tone::Normal,
            wit::Tone::Muted => Tone::Muted,
            wit::Tone::Accent => Tone::Accent,
            wit::Tone::Success => Tone::Success,
            wit::Tone::Warning => Tone::Warning,
            wit::Tone::Error => Tone::Error,
        },
        emphasis: match span.emphasis {
            wit::Emphasis::Plain => Emphasis::Plain,
            wit::Emphasis::Bold => Emphasis::Bold,
            wit::Emphasis::Dim => Emphasis::Dim,
        },
        decoration: crate::Decoration {
            italic: span.decoration.contains(wit::Decoration::ITALIC),
            underline: span.decoration.contains(wit::Decoration::UNDERLINE),
        },
        link: span.link,
        style: None,
    }
}

fn host_tui_spans(spans: Vec<wit::Span>) -> Vec<SceneSpan> {
    spans.into_iter().map(host_tui_span).collect()
}

fn host_tui_callback<T: 'static>(handler: Option<Resource<T>>) -> Option<InputHandlerId> {
    handler.map(|handler| InputHandlerId(handler.rep()))
}

fn host_tui_control(control: wit::Control) -> crate::SceneControl {
    crate::SceneControl {
        id: control.id,
        handler: InputHandlerId(control.handler.rep()),
    }
}

fn host_tui_table(table: wit::Table) -> crate::SceneTable {
    crate::SceneTable {
        columns: table
            .columns
            .into_iter()
            .map(|column| crate::SceneColumn {
                width: match column.width {
                    wit::ColumnWidth::Fit => crate::ColumnWidth::Fit,
                    wit::ColumnWidth::Fixed(width) => crate::ColumnWidth::Fixed(width),
                    wit::ColumnWidth::Fill => crate::ColumnWidth::Fill,
                },
                align: match column.align {
                    wit::Align::Start => crate::Align::Start,
                    wit::Align::End => crate::Align::End,
                },
            })
            .collect(),
        rows: table
            .rows
            .into_iter()
            .map(|row| crate::SceneTableRow {
                cells: row.cells.into_iter().map(host_tui_spans).collect(),
                callback: host_tui_callback(row.callback),
            })
            .collect(),
    }
}

fn host_tui_block(block: wit::Block) -> SceneBlock {
    match block {
        wit::Block::Line(line) => SceneBlock::Line(SceneLine {
            spans: host_tui_spans(line.spans),
            callback: host_tui_callback(line.callback),
        }),
        wit::Block::Paragraph(spans) => SceneBlock::Paragraph(host_tui_spans(spans)),
        wit::Block::Markdown(source) => SceneBlock::Markdown(source),
        wit::Block::Table(table) => SceneBlock::Table(host_tui_table(table)),
        wit::Block::Tabs(tabs) => SceneBlock::Tabs {
            control: host_tui_control(tabs.control),
            style: match tabs.style {
                wit::TabStyle::Filled => crate::TabStyle::Filled,
                wit::TabStyle::Plain => crate::TabStyle::Plain,
            },
            items: tabs
                .items
                .into_iter()
                .map(|tab| crate::SceneTab {
                    id: tab.id,
                    label: host_tui_spans(tab.label),
                })
                .collect(),
            selected: tabs.selected,
        },
        wit::Block::TextField(field) => SceneBlock::TextField {
            control: host_tui_control(field.control),
            label: host_tui_spans(field.label),
            value: field.value,
            placeholder: field.placeholder,
        },
        wit::Block::Progress(progress) => SceneBlock::Progress {
            label: host_tui_spans(progress.label),
            current: progress.current,
            total: progress.total,
        },
        wit::Block::Divider => SceneBlock::Divider,
        wit::Block::Spacer(rows) => SceneBlock::Spacer(rows),
    }
}

fn host_tui_scene(scene: wit::Scene) -> SceneSnapshot {
    SceneSnapshot {
        bounds: SceneBounds {
            min_width: scene.bounds.min_width,
            preferred_width: scene.bounds.preferred_width,
            min_height: scene.bounds.min_height,
            max_height: scene.bounds.max_height,
        },
        callbacks: scene
            .callbacks
            .into_iter()
            .map(|callback| SceneCallback {
                handler: InputHandlerId(callback.handler.rep()),
                enabled: callback.enabled,
                focusable: callback.focusable,
            })
            .collect(),
        header: scene.header.into_iter().map(host_tui_block).collect(),
        blocks: scene.blocks.into_iter().map(host_tui_block).collect(),
        footer: scene.footer.into_iter().map(host_tui_block).collect(),
    }
}

fn host_tui_region(region: wit::HostRegion) -> crate::HostRegion {
    match region {
        wit::HostRegion::Header => crate::HostRegion::Header,
        wit::HostRegion::ComposerStatus => crate::HostRegion::ComposerStatus,
        wit::HostRegion::Footer => crate::HostRegion::Footer,
        wit::HostRegion::WorkStatus => crate::HostRegion::WorkStatus,
        wit::HostRegion::Subagents => crate::HostRegion::Subagents,
    }
}

fn host_tui_contribution(contribution: wit::Contribution) -> Result<SurfaceContribution, String> {
    let kind = match contribution.surface {
        wit::Surface::View(view) => SurfaceKind::View {
            title: view.title,
            extent: match view.extent {
                wit::ViewExtent::Content => crate::ViewExtent::Content,
                wit::ViewExtent::Terminal => crate::ViewExtent::Terminal,
                wit::ViewExtent::Composer => crate::ViewExtent::Composer,
            },
        },
        wit::Surface::Panel(panel) => SurfaceKind::Panel {
            fill_height: panel.fill_height,
            role: match panel.role {
                wit::PanelRole::Navigation => PanelRole::Navigation,
                wit::PanelRole::Inspection => PanelRole::Inspection,
                wit::PanelRole::Activity => PanelRole::Activity,
            },
        },
        wit::Surface::HostSlot(slot) => SurfaceKind::HostSlot {
            slot: match slot {
                wit::HostSlot::AboveTranscript => HostSlot::AboveTranscript,
                wit::HostSlot::BelowTranscript => HostSlot::BelowTranscript,
                wit::HostSlot::AboveComposer => HostSlot::AboveComposer,
            },
        },
        wit::Surface::Inline(inline) => SurfaceKind::Inline {
            title: inline.title,
            fallback: inline.fallback,
            saveable: inline.saveable,
        },
        wit::Surface::Overlay(overlay) => SurfaceKind::Overlay {
            modal: overlay.modal,
        },
        wit::Surface::Replacement(region) => SurfaceKind::Replacement {
            region: host_tui_region(region),
        },
        wit::Surface::Hidden(region) => SurfaceKind::Hidden {
            region: host_tui_region(region),
        },
    };
    let scenes = host_tui_scenes(
        &contribution.stable_id,
        matches!(kind, SurfaceKind::Hidden { .. }),
        contribution.scenes,
    )?;
    Ok(SurfaceContribution {
        stable_id: contribution.stable_id,
        author_order: contribution.author_order,
        kind,
        scenes,
    })
}

fn host_tui_scenes(
    stable_id: &str,
    hidden: bool,
    scenes: Vec<wit::SizedScene>,
) -> Result<Option<ResponsiveScenes>, String> {
    if hidden {
        return if scenes.is_empty() {
            Ok(None)
        } else {
            Err(format!(
                "TUI surface `{stable_id}` is hidden and cannot carry scenes"
            ))
        };
    }
    let (mut wide, mut narrow, mut tiny) = (None, None, None);
    for sized in scenes {
        let (slot, name) = match sized.layout {
            wit::LayoutClass::Wide => (&mut wide, "wide"),
            wit::LayoutClass::Narrow => (&mut narrow, "narrow"),
            wit::LayoutClass::Tiny => (&mut tiny, "tiny"),
        };
        if slot.replace(host_tui_scene(sized.scene)).is_some() {
            return Err(format!(
                "TUI surface `{stable_id}` repeats its {name} scene"
            ));
        }
    }
    let wide = wide.ok_or_else(|| format!("TUI surface `{stable_id}` needs a wide scene"))?;
    Ok(Some(ResponsiveScenes { wide, narrow, tiny }))
}
