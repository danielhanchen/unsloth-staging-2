// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::{BTreeMap, HashMap},
    fmt,
    future::Future,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

use parking_lot::Mutex;

use super::TuiCommand;

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) struct CommandOwner {
    identity: Arc<str>,
    namespace: Option<Arc<str>>,
}

impl CommandOwner {
    pub(crate) fn native(identity: impl Into<Arc<str>>) -> Self {
        Self {
            identity: identity.into(),
            namespace: None,
        }
    }

    pub(crate) fn guest(plugin_id: impl Into<Arc<str>>, activation: &str) -> Self {
        let plugin_id = plugin_id.into();
        Self {
            identity: format!("{plugin_id}:{activation}").into(),
            namespace: Some(plugin_id),
        }
    }

    fn effective_name(&self, local_name: &str) -> String {
        self.namespace.as_ref().map_or_else(
            || local_name.to_string(),
            |namespace| format!("{namespace}:{local_name}"),
        )
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum CommandArgument {
    None,
    Optional {
        hint: String,
        handoff_to_prompt: bool,
    },
}

impl CommandArgument {
    pub(crate) fn optional(hint: impl Into<String>) -> Self {
        Self::Optional {
            hint: hint.into(),
            handoff_to_prompt: false,
        }
    }

    pub(crate) fn prompt(hint: impl Into<String>) -> Self {
        Self::Optional {
            hint: hint.into(),
            handoff_to_prompt: true,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CommandAvailability {
    IdleOnly,
    Any,
}

impl CommandAvailability {
    fn allows(self, busy: bool) -> bool {
        !busy || self == Self::Any
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CommandDescriptor {
    pub(crate) name: String,
    pub(crate) description: String,
    pub(crate) aliases: Vec<String>,
    pub(crate) argument: CommandArgument,
    pub(crate) order: i32,
    pub(crate) availability: CommandAvailability,
    // Native lifecycle actions may remain invocable without being suggested.
    suggest_while_busy: bool,
    pub(crate) terminal_only: bool,
}

impl CommandDescriptor {
    pub(crate) fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        argument: CommandArgument,
        order: i32,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            aliases: Vec::new(),
            argument,
            order,
            availability: CommandAvailability::IdleOnly,
            suggest_while_busy: true,
            terminal_only: false,
        }
    }

    pub(crate) fn terminal_only(mut self) -> Self {
        self.terminal_only = true;
        self
    }

    pub(crate) fn availability(mut self, availability: CommandAvailability) -> Self {
        self.availability = availability;
        self
    }

    pub(crate) fn explicit_while_busy(mut self) -> Self {
        self.availability = CommandAvailability::Any;
        self.suggest_while_busy = false;
        self
    }

    pub(crate) fn aliases(mut self, aliases: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.aliases = aliases.into_iter().map(Into::into).collect();
        self
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum CommandOutcome {
    Native(TuiCommand),
    Display(String),
    Handled,
    Submit {
        input: Box<mimir_agent::RunInput>,
        delivery: crate::runtime::controller::InputDelivery,
    },
}

type CommandFuture = Pin<Box<dyn Future<Output = Result<CommandOutcome, String>> + Send + 'static>>;
type CommandCallback = Arc<
    dyn Fn(CommandGeneration, String, mimir_plugin::HumanCommandInvocation) -> CommandFuture
        + Send
        + Sync
        + 'static,
>;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct CommandGeneration(u64);

impl CommandGeneration {
    pub(crate) const fn get(self) -> u64 {
        self.0
    }

    pub(crate) const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CommandContribution {
    generation: CommandGeneration,
}

impl CommandContribution {
    pub(crate) const fn generation(&self) -> CommandGeneration {
        self.generation
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum CommandRegistryError {
    InvalidDescriptor(String),
    Collision(String),
    Ambiguous {
        name: String,
        candidates: Vec<String>,
    },
    UnknownGeneration(CommandGeneration),
    WrongOwner(CommandGeneration),
    Retired(CommandGeneration),
}

impl fmt::Display for CommandRegistryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDescriptor(message) => {
                write!(formatter, "invalid command descriptor: {message}")
            }
            Self::Collision(name) => write!(formatter, "live command name `{name}` already exists"),
            Self::Ambiguous { name, candidates } => write!(
                formatter,
                "Command /{name} is ambiguous. Use {}.",
                candidates.join(" or ")
            ),
            Self::UnknownGeneration(generation) => {
                write!(formatter, "unknown command generation {}", generation.get())
            }
            Self::WrongOwner(generation) => write!(
                formatter,
                "command generation {} belongs to another owner",
                generation.get()
            ),
            Self::Retired(generation) => {
                write!(
                    formatter,
                    "command generation {} has retired",
                    generation.get()
                )
            }
        }
    }
}

impl std::error::Error for CommandRegistryError {}

#[derive(Clone)]

struct CommandEntry {
    scope: Option<u64>,
    owner: CommandOwner,
    generation: CommandGeneration,
    descriptor: CommandDescriptor,
    effective_aliases: Vec<String>,
    callback: CommandCallback,
    gate: Arc<UseGate>,

    activation_gate: Option<mimir_runtime::UseGate>,
    publication: Option<Arc<AtomicBool>>,

    predecessor: Option<CommandGeneration>,
}

impl CommandEntry {
    fn suggested_in_tui(&self, busy: bool) -> bool {
        self.descriptor.availability.allows(busy) && (!busy || self.descriptor.suggest_while_busy)
    }

    fn is_accepting(&self) -> bool {
        self.gate.is_accepting()
            && self
                .activation_gate
                .as_ref()
                .is_none_or(mimir_runtime::UseGate::is_accepting)
            && self
                .publication
                .as_ref()
                .is_none_or(|gate| gate.load(Ordering::Acquire))
    }

    fn acquire(&self) -> Option<(Arc<UseLease>, Option<Arc<mimir_runtime::UseLease>>)> {
        let lease = self.gate.acquire()?;
        let activation_lease = match &self.activation_gate {
            Some(gate) => Some(Arc::new(gate.acquire().ok()?)),
            None => None,
        };
        Some((lease, activation_lease))
    }
}

#[derive(Default)]
struct RegistryState {
    names: BTreeMap<(Option<u64>, String), CommandGeneration>,
    entries: HashMap<CommandGeneration, Arc<CommandEntry>>,
}

struct RegistryInner {
    next_generation: AtomicU64,
    state: Mutex<RegistryState>,
}

#[derive(Clone)]
pub(crate) struct HumanCommandRegistry {
    inner: Arc<RegistryInner>,
    session: Option<Arc<SessionCommands>>,
}

struct SessionCommands {
    scope: u64,
    id: Arc<str>,
    registry: std::sync::Weak<RegistryInner>,
}

impl Drop for SessionCommands {
    fn drop(&mut self) {
        let Some(registry) = self.registry.upgrade() else {
            return;
        };
        let mut state = registry.state.lock();
        state
            .names
            .retain(|(scope, _), _| *scope != Some(self.scope));
        state.entries.retain(|_, entry| {
            if entry.scope == Some(self.scope) {
                entry.gate.stop();
                false
            } else {
                true
            }
        });
    }
}

impl Default for HumanCommandRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for HumanCommandRegistry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.inner.state.lock();
        formatter
            .debug_struct("HumanCommandRegistry")
            .field("commands", &state.entries.len())
            .field(
                "session",
                &self.session.as_ref().map(|session| session.id.as_ref()),
            )
            .finish()
    }
}

impl HumanCommandRegistry {
    pub(crate) fn new() -> Self {
        Self {
            inner: Arc::new(RegistryInner {
                next_generation: AtomicU64::new(1),
                state: Mutex::new(RegistryState::default()),
            }),
            session: None,
        }
    }

    /// A session contributes locally and sees the process's runtime commands.
    pub(crate) fn for_session(&self, id: impl Into<Arc<str>>) -> Self {
        let session = Arc::new(SessionCommands {
            scope: self.inner.next_generation.fetch_add(1, Ordering::Relaxed),
            id: id.into(),
            registry: Arc::downgrade(&self.inner),
        });
        Self {
            inner: self.inner.clone(),
            session: Some(session),
        }
    }

    fn scope(&self) -> Option<u64> {
        self.session.as_ref().map(|session| session.scope)
    }

    pub(crate) fn add<F, Fut>(
        &self,
        owner: CommandOwner,
        descriptor: CommandDescriptor,
        callback: F,
    ) -> Result<CommandContribution, CommandRegistryError>
    where
        F: Fn(String) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<CommandOutcome, String>> + Send + 'static,
    {
        self.register(
            owner,
            descriptor,
            None,
            move |_, tail, _| callback(tail),
            None,
            None,
        )
    }

    pub(crate) fn register_guest<F, Fut>(
        &self,
        owner: CommandOwner,
        descriptor: CommandDescriptor,
        expected: Option<CommandGeneration>,
        callback: F,
        activation_gate: mimir_runtime::UseGate,
        publication: Arc<AtomicBool>,
    ) -> Result<CommandContribution, CommandRegistryError>
    where
        F: Fn(CommandGeneration, String, mimir_plugin::HumanCommandInvocation) -> Fut
            + Send
            + Sync
            + 'static,
        Fut: Future<Output = Result<CommandOutcome, String>> + Send + 'static,
    {
        self.register(
            owner,
            descriptor,
            expected,
            callback,
            Some(activation_gate),
            Some(publication),
        )
    }

    #[expect(
        clippy::needless_pass_by_value,
        reason = "the admission boundary accepts owned service and publication snapshots that are cloned into independently retained registrations"
    )]
    fn register<F, Fut>(
        &self,
        owner: CommandOwner,
        mut descriptor: CommandDescriptor,
        expected: Option<CommandGeneration>,
        callback: F,
        activation_gate: Option<mimir_runtime::UseGate>,
        publication: Option<Arc<AtomicBool>>,
    ) -> Result<CommandContribution, CommandRegistryError>
    where
        F: Fn(CommandGeneration, String, mimir_plugin::HumanCommandInvocation) -> Fut
            + Send
            + Sync
            + 'static,
        Fut: Future<Output = Result<CommandOutcome, String>> + Send + 'static,
    {
        validate_descriptor(&descriptor)?;
        descriptor.name = owner.effective_name(&descriptor.name);
        let effective_aliases = descriptor
            .aliases
            .iter()
            .map(|alias| owner.effective_name(alias))
            .collect::<Vec<_>>();
        descriptor.aliases.clone_from(&effective_aliases);

        let mut state = self.inner.state.lock();
        if let Some(expected) = expected {
            let entry = state
                .entries
                .get(&expected)
                .ok_or(CommandRegistryError::UnknownGeneration(expected))?;
            if entry.owner != owner || entry.scope != self.scope() {
                return Err(CommandRegistryError::WrongOwner(expected));
            }

            if entry.descriptor.name != descriptor.name
                || entry.effective_aliases != effective_aliases
            {
                return Err(CommandRegistryError::InvalidDescriptor(
                    "replacement must preserve the effective name and aliases".to_string(),
                ));
            }
            if !entry.gate.is_accepting()
                || state
                    .names
                    .get(&(entry.scope, entry.descriptor.name.clone()))
                    .copied()
                    != Some(expected)
            {
                return Err(CommandRegistryError::Retired(expected));
            }
        }
        for name in std::iter::once(&descriptor.name).chain(effective_aliases.iter()) {
            if state.names.iter().any(|((scope, registered), generation)| {
                registered == name
                    && (scope.is_none() || self.scope().is_none() || *scope == self.scope())
                    && Some(*generation) != expected
            }) {
                return Err(CommandRegistryError::Collision(name.clone()));
            }
        }

        if let Some(expected) = expected {
            state.names.retain(|_, generation| *generation != expected);
        }
        let generation =
            CommandGeneration(self.inner.next_generation.fetch_add(1, Ordering::Relaxed));
        let entry = Arc::new(CommandEntry {
            scope: self.scope(),
            owner: owner.clone(),
            generation,
            descriptor,
            effective_aliases,
            callback: Arc::new(move |generation, tail, invocation| {
                Box::pin(callback(generation, tail, invocation))
            }),
            gate: Arc::new(UseGate::new()),
            activation_gate,
            publication,

            predecessor: expected,
        });
        state
            .names
            .insert((entry.scope, entry.descriptor.name.clone()), generation);
        for alias in &entry.effective_aliases {
            state.names.insert((entry.scope, alias.clone()), generation);
        }
        state.entries.insert(generation, entry);
        drop(state);
        Ok(CommandContribution { generation })
    }

    pub(crate) fn snapshot(&self) -> CommandSnapshot {
        let state = self.inner.state.lock();
        let current = state
            .names
            .values()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        let entries = current
            .into_iter()
            .filter_map(|generation| state.entries.get(&generation).cloned())
            .filter(|entry| {
                entry.is_accepting() && (entry.scope.is_none() || entry.scope == self.scope())
            })
            .collect::<Vec<_>>();
        CommandSnapshot::new(
            entries,
            self.session.as_ref().map(|session| session.id.clone()),
        )
    }

    pub(crate) fn withdraw(
        &self,
        owner: &CommandOwner,
        generation: CommandGeneration,
    ) -> impl Future<Output = Result<(), CommandRegistryError>> + Send + use<> {
        let retired = self.retire_generation(owner, generation);
        async move {
            retired?.gate.drain().await;
            Ok(())
        }
    }

    fn retire_generation(
        &self,
        owner: &CommandOwner,
        generation: CommandGeneration,
    ) -> Result<Arc<CommandEntry>, CommandRegistryError> {
        let entry = {
            let mut state = self.inner.state.lock();
            let entry = state
                .entries
                .get(&generation)
                .cloned()
                .ok_or(CommandRegistryError::UnknownGeneration(generation))?;
            if &entry.owner != owner || entry.scope != self.scope() {
                return Err(CommandRegistryError::WrongOwner(generation));
            }
            if !entry.gate.stop() {
                return Err(CommandRegistryError::Retired(generation));
            }
            let was_current = state.names.values().any(|current| *current == generation);
            state.names.retain(|_, current| *current != generation);
            if was_current {
                let mut predecessor = entry.predecessor;
                while let Some(candidate) = predecessor {
                    let Some(previous) = state.entries.get(&candidate).cloned() else {
                        break;
                    };
                    if previous.is_accepting() {
                        state.names.insert(
                            (previous.scope, previous.descriptor.name.clone()),
                            previous.generation,
                        );
                        for alias in &previous.effective_aliases {
                            state
                                .names
                                .insert((previous.scope, alias.clone()), previous.generation);
                        }
                        break;
                    }
                    predecessor = previous.predecessor;
                }
            }
            for descendant in state.entries.values_mut() {
                if descendant.predecessor == Some(generation) {
                    Arc::make_mut(descendant).predecessor = entry.predecessor;
                }
            }

            state.entries.remove(&generation);

            entry
        };
        Ok(entry)
    }
}

fn validate_descriptor(descriptor: &CommandDescriptor) -> Result<(), CommandRegistryError> {
    if descriptor.description.trim().is_empty() {
        return Err(CommandRegistryError::InvalidDescriptor(
            "description cannot be empty".to_string(),
        ));
    }
    let mut names = std::collections::BTreeSet::new();
    for name in std::iter::once(&descriptor.name).chain(descriptor.aliases.iter()) {
        if !valid_local_name(name) {
            return Err(CommandRegistryError::InvalidDescriptor(format!(
                "name {name:?} must be lowercase ASCII letters, digits, or hyphens"
            )));
        }
        if !names.insert(name) {
            return Err(CommandRegistryError::InvalidDescriptor(format!(
                "duplicate name {name:?}"
            )));
        }
    }
    Ok(())
}

fn valid_local_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
}

#[derive(Clone)]
pub(crate) struct CommandSnapshot {
    session_id: Option<Arc<str>>,
    entries: Vec<(Arc<CommandEntry>, CommandDescriptor)>,
    names: BTreeMap<String, Vec<Arc<CommandEntry>>>,
}

impl fmt::Debug for CommandSnapshot {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CommandSnapshot")
            .field("commands", &self.entries.len())
            .finish_non_exhaustive()
    }
}

impl CommandSnapshot {
    fn new(entries: Vec<Arc<CommandEntry>>, session_id: Option<Arc<str>>) -> Self {
        let mut names = BTreeMap::<String, Vec<Arc<CommandEntry>>>::new();
        for entry in &entries {
            for name in std::iter::once(&entry.descriptor.name).chain(&entry.effective_aliases) {
                names
                    .entry(name.clone())
                    .or_default()
                    .push(Arc::clone(entry));
                if let Some((_, local_name)) = name.split_once(':') {
                    names
                        .entry(local_name.to_string())
                        .or_default()
                        .push(Arc::clone(entry));
                }
            }
        }
        // Native names and aliases retain priority over plugin short names.
        for candidates in names.values_mut() {
            if candidates
                .iter()
                .any(|entry| entry.owner.namespace.is_none())
            {
                candidates.retain(|entry| entry.owner.namespace.is_none());
            }
        }
        let mut entries = entries
            .into_iter()
            .map(|entry| {
                let display_name = |name: &str| {
                    let local_name = name.split_once(':').map_or(name, |(_, local)| local);
                    match names.get(local_name).map(Vec::as_slice) {
                        Some([candidate]) if candidate.generation == entry.generation => {
                            local_name.to_string()
                        }
                        _ => name.to_string(),
                    }
                };
                let mut descriptor = entry.descriptor.clone();
                descriptor.name = display_name(&descriptor.name);
                descriptor.aliases = descriptor
                    .aliases
                    .iter()
                    .map(|name| display_name(name))
                    .collect();
                (entry, descriptor)
            })
            .collect::<Vec<_>>();
        entries.sort_by(|(left_entry, left), (right_entry, right)| {
            left.order
                .cmp(&right.order)
                .then_with(|| left.name.cmp(&right.name))
                .then_with(|| left_entry.generation.0.cmp(&right_entry.generation.0))
        });
        Self {
            session_id,
            entries,
            names,
        }
    }

    pub(crate) fn argument_hint(&self, text: &str) -> Option<&str> {
        if text.contains(['\n', '\r', '\t']) {
            return None;
        }
        let name = text.strip_prefix('/')?.trim_end_matches(' ');
        let [entry] = self.names.get(name)?.as_slice() else {
            return None;
        };
        match &entry.descriptor.argument {
            CommandArgument::Optional { hint, .. } if !hint.trim().is_empty() => Some(hint),
            _ => None,
        }
    }

    pub(crate) fn descriptors(&self) -> impl Iterator<Item = &CommandDescriptor> {
        self.entries.iter().map(|(_, descriptor)| descriptor)
    }

    pub(crate) fn tui_menu_commands(
        &self,
        busy: bool,
    ) -> impl Iterator<Item = (CommandGeneration, &CommandDescriptor)> {
        self.entries
            .iter()
            .filter(move |(entry, _)| entry.suggested_in_tui(busy))
            .map(|(entry, descriptor)| (entry.generation, descriptor))
    }

    pub(crate) fn accept(
        &self,
        text: &str,
    ) -> Option<Result<AcceptedCommand, CommandRegistryError>> {
        let text = text.trim();
        let command = text.strip_prefix('/')?;
        let (name, tail) = command
            .split_once(char::is_whitespace)
            .map_or((command, ""), |(name, tail)| (name, tail.trim()));
        let candidates = self.names.get(name)?;
        let [entry] = candidates.as_slice() else {
            let mut candidates = candidates
                .iter()
                .map(|entry| format!("/{}", entry.descriptor.name))
                .collect::<Vec<_>>();
            candidates.sort();
            return Some(Err(CommandRegistryError::Ambiguous {
                name: name.to_string(),
                candidates,
            }));
        };
        let Some((lease, activation_lease)) = entry.acquire() else {
            return Some(Err(CommandRegistryError::Retired(entry.generation)));
        };
        Some(Ok(AcceptedCommand {
            entry: Arc::clone(entry),
            session_id: self.session_id.clone(),
            invocation_id: format!("command-{}", mimir_memory::new_session_id()).into(),
            name: name.to_string(),
            tail: tail.to_string(),
            _lease: lease,

            _activation_lease: activation_lease,
        }))
    }

    pub(crate) fn accept_generation(
        &self,
        generation: CommandGeneration,
        tail: impl Into<String>,
    ) -> Result<AcceptedCommand, CommandRegistryError> {
        let (entry, descriptor) = self
            .entries
            .iter()
            .find(|(entry, _)| entry.generation == generation)
            .ok_or(CommandRegistryError::UnknownGeneration(generation))?;
        let (lease, activation_lease) = entry
            .acquire()
            .ok_or(CommandRegistryError::Retired(generation))?;
        Ok(AcceptedCommand {
            entry: Arc::clone(entry),
            session_id: self.session_id.clone(),
            invocation_id: format!("command-{}", mimir_memory::new_session_id()).into(),
            name: descriptor.name.clone(),
            tail: tail.into(),
            _lease: lease,

            _activation_lease: activation_lease,
        })
    }
}

#[derive(Clone)]
pub(crate) struct AcceptedCommand {
    session_id: Option<Arc<str>>,
    invocation_id: Arc<str>,
    entry: Arc<CommandEntry>,
    name: String,
    tail: String,
    _lease: Arc<UseLease>,

    _activation_lease: Option<Arc<mimir_runtime::UseLease>>,
}

impl AcceptedCommand {
    pub(crate) fn is_available(&self, busy: bool) -> bool {
        self.entry.descriptor.availability.allows(busy)
    }

    pub(crate) fn invocation_id(&self) -> &str {
        &self.invocation_id
    }

    pub(crate) fn is_native(&self) -> bool {
        self.entry.owner.namespace.is_none()
    }

    pub(crate) fn accepts_arguments(&self) -> bool {
        !matches!(self.entry.descriptor.argument, CommandArgument::None)
    }

    pub(crate) fn is_terminal_only(&self) -> bool {
        self.entry.descriptor.terminal_only
    }

    /// Only non-submitting native goal actions bypass model admission.
    pub(crate) fn is_goal_control(&self) -> bool {
        self.is_native()
            && self.name == "goal"
            && matches!(
                super::core::parse_goal_command(&self.tail),
                Ok(super::GoalCommand::Show
                    | super::GoalCommand::Pause
                    | super::GoalCommand::Clear
                    | super::GoalCommand::Edit { .. }
                    | super::GoalCommand::EditTerms { .. })
            )
    }

    pub(crate) fn is_host_control(&self) -> bool {
        self.is_native() && self.name == "plugins"
    }

    pub(crate) async fn dispatch(self) -> Result<CommandOutcome, String> {
        self.dispatch_with_deadline(None).await
    }

    pub(crate) async fn dispatch_with_deadline(
        self,
        deadline: Option<tokio::time::Instant>,
    ) -> Result<CommandOutcome, String> {
        if matches!(self.entry.descriptor.argument, CommandArgument::None) && !self.tail.is_empty()
        {
            return Err(format!(
                "Usage: /{} (this command takes no arguments)",
                self.name
            ));
        }
        (self.entry.callback)(
            self.entry.generation,
            self.tail,
            mimir_plugin::HumanCommandInvocation {
                id: self.invocation_id,
                session_id: self.session_id,
                deadline,
            },
        )
        .await
    }
}

impl fmt::Debug for AcceptedCommand {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AcceptedCommand")
            .field("name", &self.entry.descriptor.name)
            .field("generation", &self.entry.generation)
            .field("tail", &self.tail)
            .finish_non_exhaustive()
    }
}

impl PartialEq for AcceptedCommand {
    fn eq(&self, other: &Self) -> bool {
        self.entry.generation == other.entry.generation && self.tail == other.tail
    }
}

impl Eq for AcceptedCommand {}

struct UseGate {
    accepting: AtomicBool,
    active: AtomicUsize,
    changed: tokio::sync::Notify,
}

impl UseGate {
    fn new() -> Self {
        Self {
            accepting: AtomicBool::new(true),
            active: AtomicUsize::new(0),
            changed: tokio::sync::Notify::new(),
        }
    }

    fn acquire(self: &Arc<Self>) -> Option<Arc<UseLease>> {
        if !self.accepting.load(Ordering::Acquire) {
            return None;
        }
        self.active.fetch_add(1, Ordering::AcqRel);
        if self.accepting.load(Ordering::Acquire) {
            Some(Arc::new(UseLease(Arc::clone(self))))
        } else {
            if self.active.fetch_sub(1, Ordering::AcqRel) == 1 {
                self.changed.notify_waiters();
            }
            None
        }
    }

    fn is_accepting(&self) -> bool {
        self.accepting.load(Ordering::Acquire)
    }

    fn stop(&self) -> bool {
        self.accepting.swap(false, Ordering::AcqRel)
    }

    async fn drain(&self) {
        loop {
            let changed = self.changed.notified();
            if self.active.load(Ordering::Acquire) == 0 {
                return;
            }
            changed.await;
        }
    }
}

struct UseLease(Arc<UseGate>);

impl Drop for UseLease {
    fn drop(&mut self) {
        if self.0.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.0.changed.notify_waiters();
        }
    }
}
