// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

use parking_lot::Mutex;

use crate::{PermissionLevel, Tool, ToolContract};

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ToolOwner(Arc<str>);

impl ToolOwner {
    #[must_use]
    pub fn new(value: impl Into<Arc<str>>) -> Self {
        Self(value.into())
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ToolOwner {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Never-reused identity assigned to every accepted catalog contribution.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ToolGeneration(u64);

impl ToolGeneration {
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    #[must_use]
    pub const fn from_raw(value: u64) -> Self {
        Self(value)
    }
}

impl fmt::Display for ToolGeneration {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

#[derive(Clone, Debug)]
pub struct ToolDescriptor {
    contract: ToolContract,
    validator: Arc<jsonschema::Validator>,
    normalization: crate::input_normalization::Policy,
    extra_options: crate::input_normalization::ExtraOptions,
    permission_level: PermissionLevel,
}

impl PartialEq for ToolDescriptor {
    fn eq(&self, other: &Self) -> bool {
        self.normalization == other.normalization
            && self.contract == other.contract
            && self.permission_level == other.permission_level
    }
}

impl ToolDescriptor {
    fn from_tool(tool: &dyn Tool) -> Result<Self, ToolCatalogError> {
        let contract = tool.contract();
        if contract.name.trim().is_empty() || contract.name != tool.name() {
            return Err(ToolCatalogError::InvalidDescriptor(format!(
                "tool contract name `{}` does not match implementation name `{}`",
                contract.name,
                tool.name()
            )));
        }

        let validator = jsonschema::validator_for(&contract.schema).map_err(|error| {
            ToolCatalogError::InvalidDescriptor(format!(
                "tool `{}` has an invalid input schema: {error}",
                contract.name
            ))
        })?;
        Ok(Self {
            validator: Arc::new(validator),
            normalization: normalization(tool),
            contract,
            permission_level: tool.permission_level(),
            extra_options: extra_options(tool),
        })
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.contract.name
    }

    #[must_use]
    pub fn contract(&self) -> &ToolContract {
        &self.contract
    }

    /// Keeps only repairs that leave the input fully valid; returns one description per applied repair.
    #[must_use]
    pub fn normalize_input(&self, input: serde_json::Value) -> (serde_json::Value, Vec<String>) {
        crate::input_normalization::normalize_with_extras(
            &self.validator,
            &self.contract.schema,
            input,
            self.normalization,
            self.extra_options,
        )
    }

    pub fn validate_input(&self, input: &serde_json::Value) -> Result<(), String> {
        self.validator.validate(input).map_err(|error| {
            crate::input_normalization::diagnostics::describe(
                &error,
                &self.contract,
                self.normalization.rejection_hint(input),
            )
        })
    }

    #[must_use]
    pub const fn permission_level(&self) -> PermissionLevel {
        self.permission_level
    }
}

fn normalization(tool: &dyn Tool) -> crate::input_normalization::Policy {
    use crate::input_normalization::Policy;
    use std::any::TypeId;

    let kind = tool.type_id();
    if kind == TypeId::of::<crate::file_edit::EditFileTool>() {
        Policy::Edit
    } else if kind == TypeId::of::<crate::file_read::ReadFileTool>() {
        Policy::Read
    } else if kind == TypeId::of::<crate::file_write::WriteFileTool>() {
        Policy::Write
    } else {
        Policy::Schema
    }
}

/// Tools of other owners keep their schemas as strict as they wrote them.
fn extra_options(tool: &dyn Tool) -> crate::input_normalization::ExtraOptions {
    use crate::input_normalization::ExtraOptions;
    use crate::tool_names::{EDIT_FILE, GLOB, GREP, READ_FILE, SHELL, WRITE_FILE};

    if ![EDIT_FILE, GLOB, GREP, READ_FILE, SHELL, WRITE_FILE].contains(&tool.name()) {
        return ExtraOptions::Reject;
    }
    match tool.permission_level() {
        PermissionLevel::None | PermissionLevel::ReadOnly => ExtraOptions::Plain,
        PermissionLevel::Write | PermissionLevel::Execute => ExtraOptions::Remarks,
    }
}

#[derive(Clone)]
pub struct ToolFilter {
    predicate: Arc<dyn Fn(&ToolDescriptor) -> bool + Send + Sync>,
}

impl ToolFilter {
    /// `true` retains a descriptor; `false` can only hide it.
    #[must_use]
    pub fn new(predicate: impl Fn(&ToolDescriptor) -> bool + Send + Sync + 'static) -> Self {
        Self {
            predicate: Arc::new(predicate),
        }
    }

    #[must_use]
    pub fn deny_names(names: impl IntoIterator<Item = impl Into<String>>) -> Self {
        let names = names.into_iter().map(Into::into).collect::<BTreeSet<_>>();
        Self::new(move |descriptor| !names.contains(descriptor.name()))
    }

    fn allows(&self, descriptor: &ToolDescriptor) -> bool {
        (self.predicate)(descriptor)
    }
}

impl fmt::Debug for ToolFilter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("ToolFilter(..)")
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ToolCatalogError {
    DuplicateName(String),
    DuplicateMutation(String),
    GenerationExhausted,
    UnknownGeneration(ToolGeneration),
    StaleGeneration {
        expected: ToolGeneration,
        current: Option<ToolGeneration>,
    },
    StaleInspection {
        name: String,
        expected: Option<ToolGeneration>,
        current: Option<ToolGeneration>,
    },

    WrongOwner {
        generation: ToolGeneration,
        owner: ToolOwner,
    },
    InvalidDescriptor(String),
    /// A replacement changed the permission category of the tool it replaces.
    PolicyFloor {
        name: String,
    },
}

impl fmt::Display for ToolCatalogError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateName(name) => write!(formatter, "live tool `{name}` already exists"),
            Self::DuplicateMutation(name) => {
                write!(formatter, "activation stages tool `{name}` more than once")
            }
            Self::GenerationExhausted => formatter.write_str("tool generation identity exhausted"),
            Self::UnknownGeneration(generation) => {
                write!(formatter, "unknown tool generation {generation}")
            }
            Self::StaleGeneration { expected, current } => write!(
                formatter,
                "stale tool generation {expected}; current generation is {}",
                current.map_or_else(|| "none".to_string(), |value| value.to_string())
            ),
            Self::StaleInspection {
                name,
                expected,
                current,
            } => write!(
                formatter,
                "stale inspection for `{name}`: expected {}, current generation is {}",
                expected.map_or_else(|| "vacant".to_string(), |value| value.to_string()),
                current.map_or_else(|| "vacant".to_string(), |value| value.to_string())
            ),

            Self::WrongOwner { generation, owner } => write!(
                formatter,
                "owner `{owner}` does not own tool generation {generation}"
            ),
            Self::InvalidDescriptor(reason) => {
                write!(formatter, "invalid tool descriptor: {reason}")
            }
            Self::PolicyFloor { name } => {
                write!(
                    formatter,
                    "replacement for `{name}` changes its permission category"
                )
            }
        }
    }
}

impl std::error::Error for ToolCatalogError {}

#[derive(Clone, Debug)]
pub struct ToolInspection {
    generation: ToolGeneration,
    descriptor: ToolDescriptor,
}

impl ToolInspection {
    #[must_use]
    pub const fn generation(&self) -> ToolGeneration {
        self.generation
    }

    #[must_use]
    pub fn descriptor(&self) -> &ToolDescriptor {
        &self.descriptor
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolContribution {
    name: String,
    owner: ToolOwner,
    generation: ToolGeneration,
}

impl ToolContribution {
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub fn owner(&self) -> &ToolOwner {
        &self.owner
    }

    #[must_use]
    pub const fn generation(&self) -> ToolGeneration {
        self.generation
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolSuppression {
    name: String,
    owner: ToolOwner,
    generation: ToolGeneration,
}

impl ToolSuppression {
    #[must_use]
    pub const fn generation(&self) -> ToolGeneration {
        self.generation
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolFilterContribution {
    owner: ToolOwner,
    generation: ToolGeneration,
}

impl ToolFilterContribution {
    #[must_use]
    pub const fn generation(&self) -> ToolGeneration {
        self.generation
    }
}

struct ToolEntry {
    owner: ToolOwner,
    generation: ToolGeneration,
    descriptor: ToolDescriptor,
    tool: Arc<dyn Tool>,
    predecessor: Option<ToolGeneration>,
    /// The slot's permission category; replacements must keep it.
    floor: PermissionLevel,
    gate: Arc<LeaseGate>,
}

struct ToolTombstone {
    owner: ToolOwner,
    name: String,
    predecessor: Option<ToolGeneration>,
}

enum ToolRecord {
    Live(Arc<ToolEntry>),
    Retired(ToolTombstone),
}

struct SuppressionEntry {
    owner: ToolOwner,
    name: String,
    gate: Arc<LeaseGate>,
    publication: Option<Arc<AtomicBool>>,
}

struct FilterEntry {
    owner: ToolOwner,
    filter: ToolFilter,
    gate: Arc<LeaseGate>,
}

#[derive(Default)]
struct CatalogState {
    current: BTreeMap<String, ToolGeneration>,
    entries: HashMap<ToolGeneration, ToolRecord>,
    suppressions: HashMap<ToolGeneration, Arc<SuppressionEntry>>,
    filters: HashMap<ToolGeneration, Arc<FilterEntry>>,
}

fn effective_entry<'a>(state: &'a CatalogState, name: &str) -> Option<&'a Arc<ToolEntry>> {
    let mut generation = state.current.get(name).copied()?;
    loop {
        match state.entries.get(&generation)? {
            ToolRecord::Live(entry) => {
                if entry.gate.is_accepting() && entry.tool.is_available() {
                    return Some(entry);
                }
                generation = entry.predecessor?;
            }
            ToolRecord::Retired(tombstone) => generation = tombstone.predecessor?,
        }
    }
}

struct ToolCatalogInner {
    next_generation: AtomicU64,
    state: Mutex<CatalogState>,
}

#[derive(Clone)]
pub struct ToolCatalog {
    inner: Arc<ToolCatalogInner>,
}

enum StagedToolMutation {
    Add {
        descriptor: ToolDescriptor,
        tool: Arc<dyn Tool>,
    },
    Takeover {
        expected: ToolGeneration,
        descriptor: ToolDescriptor,
        tool: Arc<dyn Tool>,
        pin_predecessor: bool,
    },
}

impl StagedToolMutation {
    fn descriptor(&self) -> &ToolDescriptor {
        match self {
            Self::Add { descriptor, .. } | Self::Takeover { descriptor, .. } => descriptor,
        }
    }
}

/// One owner-scoped Tool Catalog mutation set published under a single lock.
pub struct ToolCatalogBatch {
    catalog: ToolCatalog,
    owner: ToolOwner,
    names: BTreeSet<String>,
    mutations: Vec<StagedToolMutation>,

    checks: Vec<(String, Option<ToolGeneration>)>,
}

impl ToolCatalogBatch {
    /// Revalidates one exact-name inspection when this batch commits.
    pub fn check(&mut self, name: impl Into<String>, expected: Option<ToolGeneration>) {
        self.checks.push((name.into(), expected));
    }

    /// # Panics
    ///
    /// Panics if a successful single-add batch produces no committed contribution.
    pub fn add(&mut self, tool: Arc<dyn Tool>) -> Result<(), ToolCatalogError> {
        let descriptor = ToolDescriptor::from_tool(tool.as_ref())?;
        self.stage_name(descriptor.name())?;
        self.mutations
            .push(StagedToolMutation::Add { descriptor, tool });
        Ok(())
    }

    /// # Panics
    ///
    /// Panics if a successful single-takeover batch produces no committed contribution.
    pub fn takeover(
        &mut self,
        expected: ToolGeneration,
        tool: Arc<dyn Tool>,
        pin_predecessor: bool,
    ) -> Result<(), ToolCatalogError> {
        let descriptor = ToolDescriptor::from_tool(tool.as_ref())?;
        self.stage_name(descriptor.name())?;
        self.mutations.push(StagedToolMutation::Takeover {
            expected,
            descriptor,
            tool,
            pin_predecessor,
        });
        Ok(())
    }

    fn stage_name(&mut self, name: &str) -> Result<(), ToolCatalogError> {
        if self.names.insert(name.to_string()) {
            Ok(())
        } else {
            Err(ToolCatalogError::DuplicateMutation(name.to_string()))
        }
    }

    /// # Panics
    ///
    /// Panics if a takeover predecessor disappears after validation while the catalog lock is held, indicating a catalog invariant violation.
    #[expect(
        clippy::too_many_lines,
        reason = "atomic catalog validation and publication share one lock and rollback boundary"
    )]
    pub fn commit(self) -> Result<Vec<CommittedTool>, ToolCatalogError> {
        let mut state = self.catalog.inner.state.lock();

        for (name, expected) in &self.checks {
            let current = effective_entry(&state, name).map(|entry| entry.generation);
            if current != *expected {
                return Err(ToolCatalogError::StaleInspection {
                    name: name.clone(),
                    expected: *expected,
                    current,
                });
            }
        }

        for mutation in &self.mutations {
            let name = mutation.descriptor().name();
            match mutation {
                StagedToolMutation::Add { .. } => {
                    if state.current.contains_key(name) {
                        return Err(ToolCatalogError::DuplicateName(name.to_string()));
                    }
                }
                StagedToolMutation::Takeover {
                    expected,
                    descriptor,
                    ..
                } => {
                    let current = state.current.get(name).copied();
                    if current != Some(*expected)
                        || effective_entry(&state, name).map(|entry| entry.generation)
                            != Some(*expected)
                    {
                        return Err(ToolCatalogError::StaleGeneration {
                            expected: *expected,
                            current: effective_entry(&state, name).map(|entry| entry.generation),
                        });
                    }
                    let Some(ToolRecord::Live(predecessor)) = state.entries.get(expected) else {
                        return Err(ToolCatalogError::StaleGeneration {
                            expected: *expected,
                            current,
                        });
                    };
                    if !predecessor.gate.is_accepting() {
                        return Err(ToolCatalogError::StaleGeneration {
                            expected: *expected,
                            current,
                        });
                    }
                    validate_floor(name, predecessor.floor, descriptor)?;
                }
            }
        }

        let generations = self
            .catalog
            .reserve_generations(self.mutations.len())?
            .into_iter();
        let mut committed = Vec::with_capacity(self.mutations.len());
        for (mutation, generation) in self.mutations.into_iter().zip(generations) {
            let (descriptor, tool, predecessor, floor, predecessor_pin) = match mutation {
                StagedToolMutation::Add { descriptor, tool } => {
                    let floor = descriptor.permission_level;
                    (descriptor, tool, None, floor, None)
                }
                StagedToolMutation::Takeover {
                    expected,
                    descriptor,
                    tool,
                    pin_predecessor,
                } => {
                    let ToolRecord::Live(predecessor) = state
                        .entries
                        .get(&expected)
                        .expect("takeover predecessor was revalidated while holding the lock")
                    else {
                        unreachable!("takeover predecessor changed while holding the lock")
                    };
                    let predecessor_pin = pin_predecessor.then(|| PinnedTool {
                        entry: Arc::clone(predecessor),
                        _lease: predecessor
                            .gate
                            .acquire()
                            .expect("revalidated predecessor accepts a pin"),
                    });
                    (
                        descriptor,
                        tool,
                        Some(expected),
                        predecessor.floor,
                        predecessor_pin,
                    )
                }
            };
            let name = descriptor.name().to_string();
            state.entries.insert(
                generation,
                ToolRecord::Live(Arc::new(ToolEntry {
                    owner: self.owner.clone(),
                    generation,
                    descriptor,
                    tool,
                    predecessor,
                    floor,
                    gate: Arc::new(LeaseGate::new()),
                })),
            );
            state.current.insert(name.clone(), generation);
            committed.push(CommittedTool {
                contribution: ToolContribution {
                    name,
                    owner: self.owner.clone(),
                    generation,
                },
                predecessor: predecessor_pin,
            });
        }
        Ok(committed)
    }
}

pub struct CommittedTool {
    contribution: ToolContribution,
    predecessor: Option<PinnedTool>,
}

impl CommittedTool {
    #[must_use]
    pub fn contribution(&self) -> &ToolContribution {
        &self.contribution
    }

    #[must_use]
    pub fn predecessor(&self) -> Option<&PinnedTool> {
        self.predecessor.as_ref()
    }

    #[must_use]
    pub fn into_parts(self) -> (ToolContribution, Option<PinnedTool>) {
        (self.contribution, self.predecessor)
    }
}

impl Default for ToolCatalog {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for ToolCatalog {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.inner.state.lock();
        formatter
            .debug_struct("ToolCatalog")
            .field("current_tools", &state.current.len())
            .field("generations", &state.entries.len())
            .field("suppressions", &state.suppressions.len())
            .field("filters", &state.filters.len())
            .finish()
    }
}

impl ToolCatalog {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(ToolCatalogInner {
                next_generation: AtomicU64::new(1),
                state: Mutex::new(CatalogState::default()),
            }),
        }
    }

    #[must_use]
    pub fn view(&self) -> ToolCatalogView {
        ToolCatalogView {
            catalog: self.clone(),
            filters: Vec::new(),
        }
    }

    #[must_use]
    pub fn inspect(&self, name: &str) -> Option<ToolInspection> {
        let state = self.inner.state.lock();
        let entry = effective_entry(&state, name)?;
        Some(ToolInspection {
            generation: entry.generation,
            descriptor: entry.descriptor.clone(),
        })
    }

    #[must_use]
    pub fn begin_batch(&self, owner: ToolOwner) -> ToolCatalogBatch {
        ToolCatalogBatch {
            catalog: self.clone(),
            owner,
            names: BTreeSet::new(),
            mutations: Vec::new(),

            checks: Vec::new(),
        }
    }

    /// # Panics
    ///
    /// Panics if a successful single-add batch produces no committed contribution.
    pub fn add(
        &self,
        owner: ToolOwner,
        tool: Arc<dyn Tool>,
    ) -> Result<ToolContribution, ToolCatalogError> {
        let mut batch = self.begin_batch(owner);
        batch.add(tool)?;
        Ok(batch
            .commit()?
            .pop()
            .expect("one staged add produces one commit")
            .contribution)
    }

    /// # Panics
    ///
    /// Panics if a successful single-takeover batch produces no committed contribution.
    pub fn takeover(
        &self,
        owner: ToolOwner,
        expected: ToolGeneration,
        tool: Arc<dyn Tool>,
    ) -> Result<ToolContribution, ToolCatalogError> {
        let mut batch = self.begin_batch(owner);
        batch.takeover(expected, tool, false)?;
        Ok(batch
            .commit()?
            .pop()
            .expect("one staged takeover produces one commit")
            .contribution)
    }

    pub async fn withdraw(
        &self,
        owner: &ToolOwner,
        generation: ToolGeneration,
    ) -> Result<(), ToolCatalogError> {
        let (gate, tombstone) = {
            let mut state = self.inner.state.lock();
            let record = state
                .entries
                .get(&generation)
                .ok_or(ToolCatalogError::UnknownGeneration(generation))?;
            let entry = match record {
                ToolRecord::Live(entry) => entry.clone(),
                ToolRecord::Retired(tombstone) => {
                    verify_owner(owner, generation, &tombstone.owner)?;
                    return Err(ToolCatalogError::StaleGeneration {
                        expected: generation,
                        current: state.current.get(&tombstone.name).copied(),
                    });
                }
            };
            verify_owner(owner, generation, &entry.owner)?;
            if !entry.gate.stop() {
                return Err(ToolCatalogError::StaleGeneration {
                    expected: generation,
                    current: state.current.get(entry.descriptor.name()).copied(),
                });
            }
            if state.current.get(entry.descriptor.name()).copied() == Some(generation) {
                let predecessor = live_predecessor(&state, entry.predecessor);
                match predecessor {
                    Some(predecessor) => {
                        state
                            .current
                            .insert(entry.descriptor.name().to_string(), predecessor);
                    }
                    None => {
                        state.current.remove(entry.descriptor.name());
                    }
                }
            }
            let tombstone = ToolTombstone {
                owner: entry.owner.clone(),
                name: entry.descriptor.name().to_string(),
                predecessor: entry.predecessor,
            };
            (entry.gate.clone(), tombstone)
        };
        gate.drain().await;
        self.inner
            .state
            .lock()
            .entries
            .insert(generation, ToolRecord::Retired(tombstone));
        Ok(())
    }

    pub fn suppress(
        &self,
        owner: ToolOwner,
        name: impl Into<String>,
        publication: Option<Arc<AtomicBool>>,
    ) -> Result<ToolSuppression, ToolCatalogError> {
        let name = name.into();
        let mut state = self.inner.state.lock();
        let generation = self.reserve_generations(1)?[0];
        state.suppressions.insert(
            generation,
            Arc::new(SuppressionEntry {
                owner: owner.clone(),
                name: name.clone(),
                gate: Arc::new(LeaseGate::new()),
                publication,
            }),
        );
        Ok(ToolSuppression {
            name,
            owner,
            generation,
        })
    }

    pub async fn withdraw_suppression(
        &self,
        owner: &ToolOwner,
        generation: ToolGeneration,
    ) -> Result<(), ToolCatalogError> {
        let gate = {
            let state = self.inner.state.lock();
            let entry = state
                .suppressions
                .get(&generation)
                .ok_or(ToolCatalogError::UnknownGeneration(generation))?;
            verify_owner(owner, generation, &entry.owner)?;
            if !entry.gate.stop() {
                return Err(ToolCatalogError::StaleGeneration {
                    expected: generation,
                    current: None,
                });
            }
            entry.gate.clone()
        };
        gate.drain().await;
        self.inner.state.lock().suppressions.remove(&generation);
        Ok(())
    }

    pub fn add_filter(
        &self,
        owner: ToolOwner,
        filter: ToolFilter,
    ) -> Result<ToolFilterContribution, ToolCatalogError> {
        let mut state = self.inner.state.lock();
        let generation = self.reserve_generations(1)?[0];
        state.filters.insert(
            generation,
            Arc::new(FilterEntry {
                owner: owner.clone(),
                filter,
                gate: Arc::new(LeaseGate::new()),
            }),
        );
        Ok(ToolFilterContribution { owner, generation })
    }

    pub async fn withdraw_filter(
        &self,
        owner: &ToolOwner,
        generation: ToolGeneration,
    ) -> Result<(), ToolCatalogError> {
        let gate = {
            let state = self.inner.state.lock();
            let entry = state
                .filters
                .get(&generation)
                .ok_or(ToolCatalogError::UnknownGeneration(generation))?;
            verify_owner(owner, generation, &entry.owner)?;
            if !entry.gate.stop() {
                return Err(ToolCatalogError::StaleGeneration {
                    expected: generation,
                    current: None,
                });
            }
            entry.gate.clone()
        };
        gate.drain().await;
        self.inner.state.lock().filters.remove(&generation);
        Ok(())
    }

    fn reserve_generations(&self, count: usize) -> Result<Vec<ToolGeneration>, ToolCatalogError> {
        let count = u64::try_from(count).map_err(|_| ToolCatalogError::GenerationExhausted)?;
        if count == 0 {
            return Ok(Vec::new());
        }
        let first = self
            .inner
            .next_generation
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                current.checked_add(count)
            })
            .map_err(|_| ToolCatalogError::GenerationExhausted)?;
        Ok((first..first + count).map(ToolGeneration).collect())
    }
}

fn verify_owner(
    requested: &ToolOwner,
    generation: ToolGeneration,
    actual: &ToolOwner,
) -> Result<(), ToolCatalogError> {
    if requested == actual {
        Ok(())
    } else {
        Err(ToolCatalogError::WrongOwner {
            generation,
            owner: requested.clone(),
        })
    }
}

fn live_predecessor(
    state: &CatalogState,
    mut generation: Option<ToolGeneration>,
) -> Option<ToolGeneration> {
    while let Some(candidate) = generation {
        match state.entries.get(&candidate)? {
            ToolRecord::Live(entry) => {
                if entry.gate.is_accepting() && entry.tool.is_available() {
                    return Some(candidate);
                }
                generation = entry.predecessor;
            }
            ToolRecord::Retired(tombstone) => generation = tombstone.predecessor,
        }
    }
    None
}

fn validate_floor(
    name: &str,
    floor: PermissionLevel,
    descriptor: &ToolDescriptor,
) -> Result<(), ToolCatalogError> {
    if descriptor.permission_level != floor {
        return Err(ToolCatalogError::PolicyFloor {
            name: name.to_string(),
        });
    }
    Ok(())
}

/// Immutable consumer view. Additional filters can only deny catalog entries.
#[derive(Clone)]
pub struct ToolCatalogView {
    catalog: ToolCatalog,
    filters: Vec<ToolFilter>,
}

impl fmt::Debug for ToolCatalogView {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ToolCatalogView")
            .field("catalog", &self.catalog)
            .field("local_filters", &self.filters.len())
            .finish()
    }
}

impl ToolCatalogView {
    #[must_use]
    pub fn filtered(mut self, filter: ToolFilter) -> Self {
        self.filters.push(filter);
        self
    }

    #[must_use]
    pub fn catalog(&self) -> &ToolCatalog {
        &self.catalog
    }

    /// Pins one coherent generation and policy set; `predicate` can only deny further tools.
    #[must_use]
    pub fn snapshot_where(&self, predicate: impl Fn(&dyn Tool) -> bool) -> ToolCatalogSnapshot {
        let (candidates, suppressions, filters, policy_leases) = {
            let state = self.catalog.inner.state.lock();
            let candidates = state
                .current
                .keys()
                .filter_map(|name| {
                    let entry = effective_entry(&state, name)?;
                    if !predicate(entry.tool.as_ref()) {
                        return None;
                    }
                    let entry = Arc::clone(entry);
                    let lease = entry.gate.acquire()?;
                    Some((
                        name.clone(),
                        PinnedTool {
                            entry,
                            _lease: lease,
                        },
                    ))
                })
                .collect::<Vec<_>>();
            let mut suppressions = BTreeSet::new();
            let mut filters = Vec::new();
            let mut policy_leases = Vec::new();
            for entry in state.suppressions.values() {
                if entry
                    .publication
                    .as_ref()
                    .is_none_or(|published| published.load(Ordering::Acquire))
                    && let Some(lease) = entry.gate.acquire()
                {
                    suppressions.insert(entry.name.clone());
                    policy_leases.push(lease);
                }
            }
            for entry in state.filters.values() {
                if let Some(lease) = entry.gate.acquire() {
                    filters.push(entry.filter.clone());
                    policy_leases.push(lease);
                }
            }
            (candidates, suppressions, filters, policy_leases)
        };

        let tools = candidates
            .into_iter()
            .filter(|(name, pinned)| {
                !suppressions.contains(name)
                    && filters
                        .iter()
                        .chain(self.filters.iter())
                        .all(|filter| filter.allows(pinned.descriptor()))
                    && pinned.tool().is_available()
            })
            .collect();
        ToolCatalogSnapshot {
            tools,
            policy_leases,
        }
    }

    #[must_use]
    pub fn snapshot(&self) -> ToolCatalogSnapshot {
        self.snapshot_where(|_| true)
    }
}

/// One response/direct-call pin to an exact implementation generation.
#[derive(Clone)]
pub struct PinnedTool {
    entry: Arc<ToolEntry>,
    _lease: Arc<Lease>,
}

impl fmt::Debug for PinnedTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PinnedTool")
            .field("name", &self.name())
            .field("owner", &self.owner())
            .field("generation", &self.generation())
            .finish()
    }
}

impl PinnedTool {
    #[must_use]
    pub fn name(&self) -> &str {
        self.entry.descriptor.name()
    }

    #[must_use]
    pub fn owner(&self) -> &ToolOwner {
        &self.entry.owner
    }

    #[must_use]
    pub fn generation(&self) -> ToolGeneration {
        self.entry.generation
    }

    #[must_use]
    pub fn descriptor(&self) -> &ToolDescriptor {
        &self.entry.descriptor
    }

    #[must_use]
    pub fn tool(&self) -> &dyn Tool {
        self.entry.tool.as_ref()
    }
}

/// Generation mapping retained from request preparation through result projection.
#[derive(Clone, Default)]
pub struct ToolCatalogSnapshot {
    tools: BTreeMap<String, PinnedTool>,
    policy_leases: Vec<Arc<Lease>>,
}

impl fmt::Debug for ToolCatalogSnapshot {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let generations = self
            .tools
            .iter()
            .map(|(name, tool)| (name, tool.generation()))
            .collect::<BTreeMap<_, _>>();
        formatter
            .debug_struct("ToolCatalogSnapshot")
            .field("tools", &generations)
            .finish_non_exhaustive()
    }
}

impl ToolCatalogSnapshot {
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&PinnedTool> {
        self.tools.get(name)
    }

    pub fn iter(&self) -> impl Iterator<Item = &PinnedTool> {
        self.tools.values()
    }

    #[must_use]
    pub fn definitions(&self) -> Vec<mimir_types::ToolDefinition> {
        self.tools
            .values()
            .map(|tool| tool.descriptor().contract().to_definition())
            .collect()
    }

    /// Interception may suppress tools but cannot add one or replace its advertised contract.
    pub fn reconcile_definitions(
        &self,
        advertised: &[mimir_types::ToolDefinition],
        effective: &[mimir_types::ToolDefinition],
    ) -> Result<Self, String> {
        let advertised = advertised
            .iter()
            .map(|definition| (definition.name.as_str(), definition))
            .collect::<BTreeMap<_, _>>();
        let mut tools = BTreeMap::new();
        for definition in effective {
            let Some(tool) = self.tools.get(&definition.name) else {
                return Err(format!(
                    "intercepted model request advertises unpinned tool {:?}",
                    definition.name
                ));
            };
            if advertised.get(definition.name.as_str()).copied() != Some(definition) {
                return Err(format!(
                    "intercepted model request changes the pinned contract for tool {:?}",
                    definition.name
                ));
            }
            if tools
                .insert(definition.name.clone(), tool.clone())
                .is_some()
            {
                return Err(format!(
                    "intercepted model request advertises duplicate tool {:?}",
                    definition.name
                ));
            }
        }
        Ok(Self {
            tools,
            policy_leases: self.policy_leases.clone(),
        })
    }

    #[must_use]
    pub fn names(&self) -> Vec<String> {
        self.tools.keys().cloned().collect()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }
}

struct LeaseGate {
    accepting: AtomicBool,
    active: AtomicUsize,
    notify: tokio::sync::Notify,
}

impl LeaseGate {
    fn new() -> Self {
        Self {
            accepting: AtomicBool::new(true),
            active: AtomicUsize::new(0),
            notify: tokio::sync::Notify::new(),
        }
    }

    fn is_accepting(&self) -> bool {
        self.accepting.load(Ordering::Acquire)
    }

    fn acquire(self: &Arc<Self>) -> Option<Arc<Lease>> {
        if !self.is_accepting() {
            return None;
        }
        self.active.fetch_add(1, Ordering::AcqRel);
        if !self.is_accepting() {
            self.release();
            return None;
        }
        Some(Arc::new(Lease { gate: self.clone() }))
    }

    fn stop(&self) -> bool {
        self.accepting.swap(false, Ordering::AcqRel)
    }

    fn release(&self) {
        if self.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.notify.notify_waiters();
        }
    }

    async fn drain(&self) {
        loop {
            let notified = self.notify.notified();
            if self.active.load(Ordering::Acquire) == 0 {
                return;
            }
            notified.await;
        }
    }
}

struct Lease {
    gate: Arc<LeaseGate>,
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.gate.release();
    }
}
