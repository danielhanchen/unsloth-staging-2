// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt,
    num::NonZeroU64,
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use mimir_types::SubagentRole;

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum AgentProfileOwner {
    BuiltIn(Arc<str>),
    UserFile(Arc<str>),
    ProjectFile(Arc<str>),
    Guest {
        plugin_id: Arc<str>,
        activation: Arc<str>,
    },
}

impl AgentProfileOwner {
    #[must_use]
    pub fn built_in(identity: impl Into<Arc<str>>) -> Self {
        Self::BuiltIn(identity.into())
    }

    #[must_use]
    pub fn user_file(path: impl Into<Arc<str>>) -> Self {
        Self::UserFile(path.into())
    }

    #[must_use]
    pub fn project_file(path: impl Into<Arc<str>>) -> Self {
        Self::ProjectFile(path.into())
    }

    #[must_use]
    pub fn guest(plugin_id: impl Into<Arc<str>>, activation: impl Into<Arc<str>>) -> Self {
        Self::Guest {
            plugin_id: plugin_id.into(),
            activation: activation.into(),
        }
    }

    #[must_use]
    pub const fn is_built_in(&self) -> bool {
        matches!(self, Self::BuiltIn(_))
    }

    #[must_use]
    pub const fn is_guest(&self) -> bool {
        matches!(self, Self::Guest { .. })
    }

    #[must_use]
    pub fn source(&self) -> Option<&str> {
        match self {
            Self::UserFile(path) | Self::ProjectFile(path) => Some(path),
            Self::BuiltIn(_) | Self::Guest { .. } => None,
        }
    }

    fn precedence(&self) -> u8 {
        match self {
            Self::BuiltIn(_) => 4,
            Self::ProjectFile(_) => 3,
            Self::UserFile(_) => 2,
            Self::Guest { .. } => 1,
        }
    }

    fn identity(&self) -> String {
        match self {
            Self::BuiltIn(id) => format!("builtin:{id}"),
            Self::UserFile(path) => format!("user:{path}"),
            Self::ProjectFile(path) => format!("project:{path}"),
            Self::Guest {
                plugin_id,
                activation,
            } => format!("guest:{plugin_id}:{activation}"),
        }
    }
}

/// Never-reused identity of one profile contribution.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct AgentProfileGeneration {
    owner: AgentProfileOwner,
    sequence: u64,
}

impl AgentProfileGeneration {
    #[must_use]
    pub const fn sequence(&self) -> u64 {
        self.sequence
    }

    #[must_use]
    pub const fn owner(&self) -> &AgentProfileOwner {
        &self.owner
    }
}

impl fmt::Display for AgentProfileGeneration {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}#{}", self.owner.identity(), self.sequence)
    }
}

/// Structural filter applied to the host's current Tool Catalog snapshot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AgentToolFilter {
    allowed: Option<BTreeSet<String>>,
    denied: BTreeSet<String>,
}

impl AgentToolFilter {
    #[must_use]
    pub fn all_except(denied: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            allowed: None,
            denied: denied.into_iter().map(Into::into).collect(),
        }
    }

    #[must_use]
    pub fn only(
        allowed: impl IntoIterator<Item = impl Into<String>>,
        denied: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        Self {
            allowed: Some(allowed.into_iter().map(Into::into).collect()),
            denied: denied.into_iter().map(Into::into).collect(),
        }
    }

    #[must_use]
    pub fn allowed(&self) -> Option<&BTreeSet<String>> {
        self.allowed.as_ref()
    }

    #[must_use]
    pub fn denied(&self) -> &BTreeSet<String> {
        &self.denied
    }

    #[must_use]
    pub fn allows(&self, tool_name: &str) -> bool {
        !self.denied.contains(tool_name)
            && self
                .allowed
                .as_ref()
                .is_none_or(|allowed| allowed.contains(tool_name))
    }

    #[must_use]
    pub fn effective<'a>(&self, installed: impl IntoIterator<Item = &'a str>) -> Vec<String> {
        installed
            .into_iter()
            .filter(|name| self.allows(name))
            .map(str::to_string)
            .collect()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AgentMcpScope {
    None,
    All,
    Named(BTreeSet<String>),
}

/// Profile hint interpreted by the host at admission time.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum AgentBackgroundHint {
    #[default]
    Either,
    PreferForeground,
    PreferBackground,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum AgentIsolation {
    #[default]
    SharedWorkspace,
    IsolatedWorkspace,
}

/// Capabilities that must all be available before a profile can launch.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct AgentProfileRequirements {
    pub tools: BTreeSet<String>,
    pub skills: BTreeSet<String>,
    pub mcp_servers: BTreeSet<String>,
    pub trusted_project: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AgentProfileDescriptor {
    pub name: String,
    pub description: String,
    pub instructions: String,
    pub tools: AgentToolFilter,
    pub mcp_servers: AgentMcpScope,
    pub model_class: Option<String>,
    pub reasoning_level: Option<String>,
    pub timeout_seconds: Option<NonZeroU64>,
    pub skills: Vec<String>,
    pub background: AgentBackgroundHint,
    pub isolation: AgentIsolation,
    pub requirements: AgentProfileRequirements,
    /// Host-only launch metadata for built-in report contracts.
    pub role: Option<SubagentRole>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AgentProfileContribution {
    generation: AgentProfileGeneration,
}

impl AgentProfileContribution {
    #[must_use]
    pub const fn generation(&self) -> &AgentProfileGeneration {
        &self.generation
    }
}

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum AgentProfileCatalogError {
    #[error("invalid Agent Profile: {0}")]
    Invalid(String),
    #[error("profile `{name}` already has a live contribution from owner `{owner}`")]
    Collision { name: String, owner: String },
    #[error("unknown Agent Profile generation {0}")]
    UnknownGeneration(AgentProfileGeneration),
    #[error("Agent Profile generation {generation} belongs to another owner")]
    WrongOwner { generation: AgentProfileGeneration },
}

#[derive(Clone, Debug)]
struct ProfileEntry {
    owner: AgentProfileOwner,
    generation: AgentProfileGeneration,
    descriptor: AgentProfileDescriptor,
    publication: Option<Arc<AtomicBool>>,
}

impl ProfileEntry {
    fn published(&self) -> bool {
        self.publication
            .as_ref()
            .is_none_or(|publication| publication.load(Ordering::Acquire))
    }
}

#[derive(Default)]
struct CatalogState {
    slots: BTreeMap<String, Vec<AgentProfileGeneration>>,
    entries: HashMap<AgentProfileGeneration, Arc<ProfileEntry>>,
}

struct CatalogInner {
    next_generation: AtomicU64,
    state: RwLock<CatalogState>,
}

#[derive(Clone)]
pub struct AgentProfileCatalog {
    inner: Arc<CatalogInner>,
}

impl Default for AgentProfileCatalog {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for AgentProfileCatalog {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self
            .inner
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        formatter
            .debug_struct("AgentProfileCatalog")
            .field("generations", &state.entries.len())
            .finish()
    }
}

impl AgentProfileCatalog {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(CatalogInner {
                next_generation: AtomicU64::new(1),
                state: RwLock::new(CatalogState::default()),
            }),
        }
    }

    pub fn add(
        &self,
        owner: AgentProfileOwner,
        descriptor: AgentProfileDescriptor,
    ) -> Result<AgentProfileContribution, AgentProfileCatalogError> {
        self.add_batch(owner, vec![descriptor], None)
            .map(|mut contributions| contributions.remove(0))
    }

    /// Atomically contributes one activation's profiles behind its publication gate.
    ///
    /// # Errors
    ///
    /// Returns a catalog error for invalid profile data, conflicting names, stale ownership, or unavailable registry state.
    pub fn add_guest_batch(
        &self,
        owner: AgentProfileOwner,
        descriptors: Vec<AgentProfileDescriptor>,
        publication: Arc<AtomicBool>,
    ) -> Result<Vec<AgentProfileContribution>, AgentProfileCatalogError> {
        if !owner.is_guest() {
            return Err(AgentProfileCatalogError::Invalid(
                "guest profile batches require a guest owner".to_string(),
            ));
        }
        self.add_batch(owner, descriptors, Some(publication))
    }

    #[expect(
        clippy::needless_pass_by_value,
        reason = "the admission boundary accepts owned service and publication snapshots that are cloned into independently retained registrations"
    )]
    fn add_batch(
        &self,
        owner: AgentProfileOwner,
        descriptors: Vec<AgentProfileDescriptor>,
        publication: Option<Arc<AtomicBool>>,
    ) -> Result<Vec<AgentProfileContribution>, AgentProfileCatalogError> {
        for descriptor in &descriptors {
            validate_descriptor(descriptor, owner.is_guest())?;
        }
        let mut requested = BTreeSet::new();
        for descriptor in &descriptors {
            let name = canonical_name(&descriptor.name);
            if !requested.insert(name.clone()) {
                return Err(AgentProfileCatalogError::Collision {
                    name,
                    owner: owner.identity(),
                });
            }
        }

        let mut state = self
            .inner
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for name in &requested {
            if state.slots.get(name).is_some_and(|generations| {
                generations
                    .iter()
                    .any(|generation| generation.owner == owner)
            }) {
                return Err(AgentProfileCatalogError::Collision {
                    name: name.clone(),
                    owner: owner.identity(),
                });
            }
        }

        let mut contributions = Vec::with_capacity(descriptors.len());
        for descriptor in descriptors {
            let generation = AgentProfileGeneration {
                owner: owner.clone(),
                sequence: self.inner.next_generation.fetch_add(1, Ordering::Relaxed),
            };
            let name = canonical_name(&descriptor.name);
            state.entries.insert(
                generation.clone(),
                Arc::new(ProfileEntry {
                    owner: owner.clone(),
                    generation: generation.clone(),
                    descriptor,
                    publication: publication.clone(),
                }),
            );
            state
                .slots
                .entry(name)
                .or_default()
                .push(generation.clone());
            contributions.push(AgentProfileContribution { generation });
        }
        Ok(contributions)
    }

    pub fn replace(
        &self,
        owner: AgentProfileOwner,
        expected: &AgentProfileGeneration,
        descriptor: AgentProfileDescriptor,
    ) -> Result<AgentProfileContribution, AgentProfileCatalogError> {
        validate_descriptor(&descriptor, owner.is_guest())?;
        let mut state = self
            .inner
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let old = state
            .entries
            .get(expected)
            .cloned()
            .ok_or_else(|| AgentProfileCatalogError::UnknownGeneration(expected.clone()))?;
        if old.owner != owner {
            return Err(AgentProfileCatalogError::WrongOwner {
                generation: expected.clone(),
            });
        }
        if canonical_name(&old.descriptor.name) != canonical_name(&descriptor.name) {
            return Err(AgentProfileCatalogError::Invalid(
                "replacement must preserve the profile name".to_string(),
            ));
        }
        let generation = AgentProfileGeneration {
            owner: owner.clone(),
            sequence: self.inner.next_generation.fetch_add(1, Ordering::Relaxed),
        };
        let name = canonical_name(&descriptor.name);
        let publication = old.publication.clone();
        state.entries.remove(expected);
        let slot = state
            .slots
            .get_mut(&name)
            .expect("live profile generation has a slot");
        let position = slot
            .iter()
            .position(|candidate| candidate == expected)
            .expect("live profile generation is present in its slot");
        slot[position] = generation.clone();
        state.entries.insert(
            generation.clone(),
            Arc::new(ProfileEntry {
                owner,
                generation: generation.clone(),
                descriptor,
                publication,
            }),
        );
        Ok(AgentProfileContribution { generation })
    }

    /// Atomically replaces all trusted file contributions while preserving built-ins and guests.
    ///
    /// # Errors
    ///
    /// Returns a catalog error for invalid profile data, conflicting names, stale ownership, or unavailable registry state.
    pub fn replace_file_profiles(
        &self,
        profiles: Vec<(AgentProfileOwner, AgentProfileDescriptor)>,
    ) -> Result<Vec<AgentProfileContribution>, AgentProfileCatalogError> {
        for (owner, descriptor) in &profiles {
            if !matches!(
                owner,
                AgentProfileOwner::UserFile(_) | AgentProfileOwner::ProjectFile(_)
            ) {
                return Err(AgentProfileCatalogError::Invalid(
                    "file profile replacement accepts only trusted file owners".to_string(),
                ));
            }
            validate_descriptor(descriptor, false)?;
        }
        let mut identities = BTreeSet::new();
        for (owner, descriptor) in &profiles {
            let identity = (owner.clone(), canonical_name(&descriptor.name));
            if !identities.insert(identity) {
                return Err(AgentProfileCatalogError::Collision {
                    name: descriptor.name.clone(),
                    owner: owner.identity(),
                });
            }
        }

        let mut state = self
            .inner
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let retired = state
            .entries
            .iter()
            .filter(|(_, entry)| {
                matches!(
                    entry.owner,
                    AgentProfileOwner::UserFile(_) | AgentProfileOwner::ProjectFile(_)
                )
            })
            .map(|(generation, _)| generation.clone())
            .collect::<Vec<_>>();
        for generation in retired {
            remove_generation(&mut state, &generation);
        }

        let mut contributions = Vec::with_capacity(profiles.len());
        for (owner, descriptor) in profiles {
            let generation = AgentProfileGeneration {
                owner: owner.clone(),
                sequence: self.inner.next_generation.fetch_add(1, Ordering::Relaxed),
            };
            let name = canonical_name(&descriptor.name);
            state.entries.insert(
                generation.clone(),
                Arc::new(ProfileEntry {
                    owner,
                    generation: generation.clone(),
                    descriptor,
                    publication: None,
                }),
            );
            state
                .slots
                .entry(name)
                .or_default()
                .push(generation.clone());
            contributions.push(AgentProfileContribution { generation });
        }
        Ok(contributions)
    }

    pub fn withdraw(
        &self,
        owner: &AgentProfileOwner,
        generation: &AgentProfileGeneration,
    ) -> Result<(), AgentProfileCatalogError> {
        let mut state = self
            .inner
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = state
            .entries
            .get(generation)
            .ok_or_else(|| AgentProfileCatalogError::UnknownGeneration(generation.clone()))?;
        if &entry.owner != owner {
            return Err(AgentProfileCatalogError::WrongOwner {
                generation: generation.clone(),
            });
        }
        remove_generation(&mut state, generation);
        Ok(())
    }

    /// Trusted owners (built-ins and file profiles) are never inherited.
    pub fn inherit_guest_profiles(&self, source: &Self) -> Result<(), AgentProfileCatalogError> {
        for pinned in source.snapshot().profiles() {
            if !pinned.owner().is_guest() {
                continue;
            }
            self.add(pinned.owner().clone(), pinned.descriptor().clone())?;
        }
        Ok(())
    }

    #[must_use]
    pub fn snapshot(&self) -> AgentProfileSnapshot {
        let state = self
            .inner
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut profiles = state
            .slots
            .values()
            .filter_map(|generations| effective_entry(&state, generations))
            .map(|entry| PinnedAgentProfile { entry })
            .collect::<Vec<_>>();
        profiles.sort_by(|left, right| left.name().cmp(right.name()));
        AgentProfileSnapshot { profiles }
    }
}

fn remove_generation(state: &mut CatalogState, generation: &AgentProfileGeneration) {
    let Some(entry) = state.entries.remove(generation) else {
        return;
    };
    let name = canonical_name(&entry.descriptor.name);
    if let Some(slot) = state.slots.get_mut(&name) {
        slot.retain(|candidate| candidate != generation);
        if slot.is_empty() {
            state.slots.remove(&name);
        }
    }
}

fn effective_entry(
    state: &CatalogState,
    generations: &[AgentProfileGeneration],
) -> Option<Arc<ProfileEntry>> {
    generations
        .iter()
        .filter_map(|generation| state.entries.get(generation))
        .filter(|entry| entry.published())
        .min_by(|left, right| {
            right
                .owner
                .precedence()
                .cmp(&left.owner.precedence())
                .then_with(|| left.owner.identity().cmp(&right.owner.identity()))
                .then_with(|| right.generation.sequence.cmp(&left.generation.sequence))
        })
        .cloned()
}

#[derive(Clone, Debug, Default)]
pub struct AgentProfileSnapshot {
    profiles: Vec<PinnedAgentProfile>,
}

impl AgentProfileSnapshot {
    pub fn profiles(&self) -> impl Iterator<Item = &PinnedAgentProfile> {
        self.profiles.iter()
    }

    #[must_use]
    pub fn find(&self, name: &str) -> Option<PinnedAgentProfile> {
        self.profiles
            .iter()
            .find(|profile| profile.name().eq_ignore_ascii_case(name))
            .cloned()
    }
}

/// Immutable generation pin retained by an admitted run or continuation.
#[derive(Clone, Debug)]
pub struct PinnedAgentProfile {
    entry: Arc<ProfileEntry>,
}

impl PinnedAgentProfile {
    #[must_use]
    pub fn owner(&self) -> &AgentProfileOwner {
        &self.entry.owner
    }

    #[must_use]
    pub fn generation(&self) -> &AgentProfileGeneration {
        &self.entry.generation
    }

    #[must_use]
    pub fn descriptor(&self) -> &AgentProfileDescriptor {
        &self.entry.descriptor
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.entry.descriptor.name
    }
}

fn canonical_name(name: &str) -> String {
    name.to_ascii_lowercase()
}

fn validate_descriptor(
    descriptor: &AgentProfileDescriptor,
    guest: bool,
) -> Result<(), AgentProfileCatalogError> {
    if !valid_name(&descriptor.name) {
        return Err(AgentProfileCatalogError::Invalid(format!(
            "name {:?} must use lowercase kebab-case",
            descriptor.name
        )));
    }
    for (field, value) in [
        ("description", descriptor.description.as_str()),
        ("instructions", descriptor.instructions.as_str()),
    ] {
        if value.trim().is_empty() {
            return Err(AgentProfileCatalogError::Invalid(format!(
                "{field} must not be empty"
            )));
        }
    }
    if guest && descriptor.role.is_some() {
        return Err(AgentProfileCatalogError::Invalid(
            "guest profiles cannot claim a built-in role".to_string(),
        ));
    }
    if let Some(allowed) = descriptor.tools.allowed() {
        validate_names(allowed.iter(), "allowed tool")?;
    }
    validate_names(descriptor.tools.denied().iter(), "denied tool")?;
    for (field, value) in [
        ("model class", descriptor.model_class.as_deref()),
        ("reasoning level", descriptor.reasoning_level.as_deref()),
    ] {
        if value.is_some_and(|value| value.trim().is_empty()) {
            return Err(AgentProfileCatalogError::Invalid(format!(
                "{field} must not be empty"
            )));
        }
    }

    if descriptor.reasoning_level.as_deref().is_some_and(|value| {
        !matches!(
            value,
            "off" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max"
        )
    }) {
        return Err(AgentProfileCatalogError::Invalid(
            "reasoning level must be off, minimal, low, medium, high, xhigh, or max".to_string(),
        ));
    }

    validate_names(descriptor.skills.iter(), "skill")?;
    validate_names(descriptor.requirements.tools.iter(), "required tool")?;
    validate_names(descriptor.requirements.skills.iter(), "required skill")?;
    validate_names(
        descriptor.requirements.mcp_servers.iter(),
        "required MCP server",
    )?;
    if let AgentMcpScope::Named(servers) = &descriptor.mcp_servers {
        validate_names(servers.iter(), "MCP server")?;
    }
    Ok(())
}

fn validate_names<'a>(
    names: impl IntoIterator<Item = &'a String>,
    field: &str,
) -> Result<(), AgentProfileCatalogError> {
    if let Some(name) = names.into_iter().find(|name| name.trim().is_empty()) {
        return Err(AgentProfileCatalogError::Invalid(format!(
            "{field} name {name:?} must not be empty"
        )));
    }
    Ok(())
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('-')
        && !name.ends_with('-')
        && !name.contains("--")
        && name
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
}
