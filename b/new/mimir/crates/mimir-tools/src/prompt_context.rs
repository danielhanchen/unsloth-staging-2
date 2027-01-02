// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    fmt,
    path::Path,
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

const MAX_RETIRED_GENERATIONS_PER_KIND: usize = 1024;

/// Never-reused identity for one prompt or skill contribution.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct PromptGeneration(u64);

impl PromptGeneration {
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for PromptGeneration {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct PromptOwner {
    id: Arc<str>,
    guest_qualifier: Option<Arc<str>>,
}

impl PromptOwner {
    #[must_use]
    pub fn native(id: impl Into<Arc<str>>) -> Self {
        Self {
            id: id.into(),
            guest_qualifier: None,
        }
    }

    #[must_use]
    pub fn guest(plugin_id: impl Into<Arc<str>>, activation_owner: impl Into<Arc<str>>) -> Self {
        Self {
            id: activation_owner.into(),
            guest_qualifier: Some(plugin_id.into()),
        }
    }

    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    #[must_use]
    pub fn guest_qualifier(&self) -> Option<&str> {
        self.guest_qualifier.as_deref()
    }

    #[must_use]
    pub const fn is_guest(&self) -> bool {
        self.guest_qualifier.is_some()
    }

    fn effective_name(&self, local_name: &str) -> String {
        if let Some(qualifier) = &self.guest_qualifier {
            format!("{qualifier}:{local_name}")
        } else {
            local_name.to_string()
        }
    }
}

/// Host-controlled trust band. Lower bands render first.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum PromptLayer {
    Base,
    User,
    Project,
    Plugin,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum PromptStability {
    Stable,
    RequestLocal,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PromptSectionSpec {
    pub local_name: String,
    pub content: String,
    pub stability: PromptStability,
    pub layer: PromptLayer,
    pub order: i32,
}

/// An unlisted skill stays readable by its exact name and selectable by people.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum SkillListing {
    #[default]
    Listed,
    Unlisted,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SkillDescriptor {
    pub local_name: String,
    pub description: String,
    pub source_path: Option<String>,
    pub bundled: bool,
    pub listing: SkillListing,
    pub layer: PromptLayer,
    pub order: i32,
}

pub type SkillLoadResult = Result<String, String>;

#[derive(Clone, Debug)]
pub struct SkillLoadContext {
    cancellation: tokio_util::sync::CancellationToken,
    deadline: Option<tokio::time::Instant>,
}

impl SkillLoadContext {
    #[must_use]
    pub fn new(
        cancellation: tokio_util::sync::CancellationToken,
        deadline: Option<tokio::time::Instant>,
    ) -> Self {
        Self {
            cancellation,
            deadline,
        }
    }

    #[must_use]
    pub fn unbounded() -> Self {
        Self::new(tokio_util::sync::CancellationToken::new(), None)
    }

    #[must_use]
    pub fn with_deadline(mut self, deadline: tokio::time::Instant) -> Self {
        self.deadline = Some(deadline);
        self
    }

    #[must_use]
    pub fn cancellation(&self) -> &tokio_util::sync::CancellationToken {
        &self.cancellation
    }

    #[must_use]
    pub const fn deadline(&self) -> Option<tokio::time::Instant> {
        self.deadline
    }
}

pub type SkillBodyLoader = Arc<
    dyn Fn(
            Option<String>,
            SkillLoadContext,
        ) -> std::pin::Pin<Box<dyn Future<Output = SkillLoadResult> + Send>>
        + Send
        + Sync,
>;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum ContributionKind {
    Section,
    Skill,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PromptContribution {
    owner: PromptOwner,
    generation: PromptGeneration,
    kind: ContributionKind,
}

impl PromptContribution {
    #[must_use]
    pub fn owner(&self) -> &PromptOwner {
        &self.owner
    }

    #[must_use]
    pub const fn generation(&self) -> PromptGeneration {
        self.generation
    }
}

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum PromptRegistryError {
    #[error("prompt contribution name is invalid: {0}")]
    InvalidName(String),
    #[error("prompt contribution `{0}` already exists")]
    DuplicateName(String),
    #[error("guest contributions must use the plugin trust layer")]
    GuestTrustLayer,
    #[error("unknown prompt generation {0}")]
    UnknownGeneration(PromptGeneration),
    #[error("prompt generation {expected} is stale; current is {current:?}")]
    StaleGeneration {
        expected: PromptGeneration,
        current: Option<PromptGeneration>,
    },
    #[error("owner `{owner}` does not own prompt generation {generation}")]
    WrongOwner {
        owner: String,
        generation: PromptGeneration,
    },
}

#[derive(Clone, Debug)]
struct SectionRecord {
    owner: PromptOwner,
    generation: PromptGeneration,
    effective_name: Arc<str>,
    spec: PromptSectionSpec,
    publication: Option<Arc<AtomicBool>>,
}

fn is_published(publication: Option<&Arc<AtomicBool>>) -> bool {
    publication.is_none_or(|gate| gate.load(Ordering::Acquire))
}

struct SkillRecord {
    owner: PromptOwner,
    generation: PromptGeneration,
    effective_name: Arc<str>,
    descriptor: SkillDescriptor,
    loader: SkillBodyLoader,
    body: tokio::sync::OnceCell<Arc<str>>,
    publication: Option<Arc<AtomicBool>>,
}

#[derive(Clone, Debug)]
struct RetiredRecord {
    owner: PromptOwner,
    effective_name: Arc<str>,
}

impl fmt::Debug for SkillRecord {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SkillRecord")
            .field("owner", &self.owner)
            .field("generation", &self.generation)
            .field("effective_name", &self.effective_name)
            .finish_non_exhaustive()
    }
}

/// Plugin skills must include their plugin qualifier; already-pinned snapshots never change.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SkillPolicy {
    disabled: HashSet<String>,
}

impl SkillPolicy {
    #[must_use]
    pub fn from_disabled_names(names: impl IntoIterator<Item = impl AsRef<str>>) -> Self {
        Self {
            disabled: names
                .into_iter()
                .map(|name| canonical_skill_name(name.as_ref()))
                .collect(),
        }
    }

    #[must_use]
    pub fn is_enabled(&self, effective_name: &str) -> bool {
        !self
            .disabled
            .contains(&canonical_skill_name(effective_name))
    }
}

#[derive(Default)]
struct RegistryState {
    sections: HashMap<PromptGeneration, Arc<SectionRecord>>,
    skills: HashMap<PromptGeneration, Arc<SkillRecord>>,
    retired_sections: HashMap<PromptGeneration, RetiredRecord>,
    retired_section_order: VecDeque<PromptGeneration>,
    retired_skills: HashMap<PromptGeneration, RetiredRecord>,
    retired_skill_order: VecDeque<PromptGeneration>,
    current_sections: HashMap<String, PromptGeneration>,
    current_skills: HashMap<String, PromptGeneration>,
    staged_publications: HashMap<PromptOwner, Arc<AtomicBool>>,
    skill_policy: SkillPolicy,
}

impl RegistryState {
    fn retire_section(&mut self, generation: PromptGeneration, record: RetiredRecord) {
        retire_record(
            &mut self.retired_sections,
            &mut self.retired_section_order,
            generation,
            record,
        );
    }

    fn retire_skill(&mut self, generation: PromptGeneration, record: RetiredRecord) {
        retire_record(
            &mut self.retired_skills,
            &mut self.retired_skill_order,
            generation,
            record,
        );
    }
}

fn retire_record(
    records: &mut HashMap<PromptGeneration, RetiredRecord>,
    order: &mut VecDeque<PromptGeneration>,
    generation: PromptGeneration,
    record: RetiredRecord,
) {
    if records.len() >= MAX_RETIRED_GENERATIONS_PER_KIND
        && let Some(oldest) = order.pop_front()
    {
        records.remove(&oldest);
    }
    records.insert(generation, record);
    order.push_back(generation);
}

#[derive(Clone)]
pub struct PromptContextRegistry {
    state: Arc<RwLock<RegistryState>>,
    next_generation: Arc<AtomicU64>,
}

impl Default for PromptContextRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for PromptContextRegistry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PromptContextRegistry")
            .finish_non_exhaustive()
    }
}

impl PromptContextRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Arc::new(RwLock::new(RegistryState::default())),
            next_generation: Arc::new(AtomicU64::new(1)),
        }
    }

    /// Associates contributions created by `owner` with one activation commit gate.
    ///
    /// # Panics
    ///
    /// Panics if a prior registry mutation poisoned the registry lock.
    pub fn begin_activation(&self, owner: PromptOwner, publication: Arc<AtomicBool>) {
        self.state
            .write()
            .expect("prompt registry write lock")
            .staged_publications
            .insert(owner, publication);
    }

    /// Stops attaching the activation commit gate to new contributions from `owner`.
    ///
    /// # Panics
    ///
    /// Panics if a prior registry mutation poisoned the registry lock.
    pub fn end_activation(&self, owner: &PromptOwner) {
        self.state
            .write()
            .expect("prompt registry write lock")
            .staged_publications
            .remove(owner);
    }

    /// # Panics
    ///
    /// Panics if a prior registry mutation poisoned the registry lock.
    pub fn add_section(
        &self,
        owner: PromptOwner,
        spec: PromptSectionSpec,
    ) -> Result<PromptContribution, PromptRegistryError> {
        validate_name(&spec.local_name)?;
        validate_layer(&owner, spec.layer)?;
        let effective_name = owner.effective_name(&spec.local_name);
        let mut state = self.state.write().expect("prompt registry write lock");
        let publication = state.staged_publications.get(&owner).cloned();

        if state.current_sections.contains_key(&effective_name) {
            return Err(PromptRegistryError::DuplicateName(effective_name));
        }
        let generation = self.next_generation();
        state.sections.insert(
            generation,
            Arc::new(SectionRecord {
                owner: owner.clone(),
                generation,
                effective_name: effective_name.clone().into(),
                spec,
                publication,
            }),
        );
        state.current_sections.insert(effective_name, generation);
        Ok(PromptContribution {
            owner,
            generation,
            kind: ContributionKind::Section,
        })
    }

    /// # Panics
    ///
    /// Panics if a prior registry mutation poisoned the registry lock.
    pub fn replace_section(
        &self,
        owner: PromptOwner,
        expected: PromptGeneration,
        spec: PromptSectionSpec,
    ) -> Result<PromptContribution, PromptRegistryError> {
        validate_name(&spec.local_name)?;
        validate_layer(&owner, spec.layer)?;
        let effective_name = owner.effective_name(&spec.local_name);
        let mut state = self.state.write().expect("prompt registry write lock");
        let publication = state.staged_publications.get(&owner).cloned();

        let old = state
            .sections
            .get(&expected)
            .cloned()
            .ok_or(PromptRegistryError::UnknownGeneration(expected))?;
        verify_owner(&owner, expected, &old.owner)?;
        let current = state
            .current_sections
            .get(old.effective_name.as_ref())
            .copied();
        if current != Some(expected) || old.effective_name.as_ref() != effective_name {
            return Err(PromptRegistryError::StaleGeneration { expected, current });
        }
        let generation = self.next_generation();
        state.sections.insert(
            generation,
            Arc::new(SectionRecord {
                owner: owner.clone(),
                generation,
                effective_name: effective_name.clone().into(),
                spec,
                publication,
            }),
        );
        state.current_sections.insert(effective_name, generation);
        state.sections.remove(&expected);
        state.retire_section(
            expected,
            RetiredRecord {
                owner: old.owner.clone(),
                effective_name: old.effective_name.clone(),
            },
        );

        Ok(PromptContribution {
            owner,
            generation,
            kind: ContributionKind::Section,
        })
    }

    /// # Panics
    ///
    /// Panics if a prior registry mutation poisoned the registry lock.
    pub fn add_skill(
        &self,
        owner: PromptOwner,
        descriptor: SkillDescriptor,
        loader: SkillBodyLoader,
    ) -> Result<PromptContribution, PromptRegistryError> {
        validate_name(&descriptor.local_name)?;
        validate_layer(&owner, descriptor.layer)?;
        let effective_name = owner.effective_name(&descriptor.local_name);
        let canonical_name = canonical_skill_name(&effective_name);
        let mut state = self.state.write().expect("prompt registry write lock");
        let publication = state.staged_publications.get(&owner).cloned();

        if state.current_skills.contains_key(&canonical_name) {
            return Err(PromptRegistryError::DuplicateName(effective_name));
        }
        let generation = self.next_generation();
        state.skills.insert(
            generation,
            Arc::new(SkillRecord {
                owner: owner.clone(),
                generation,
                effective_name: effective_name.clone().into(),
                descriptor,
                loader,
                body: tokio::sync::OnceCell::new(),
                publication,
            }),
        );
        state.current_skills.insert(canonical_name, generation);
        Ok(PromptContribution {
            owner,
            generation,
            kind: ContributionKind::Skill,
        })
    }

    /// # Panics
    ///
    /// Panics if a prior registry mutation poisoned the registry lock.
    pub fn replace_skill(
        &self,
        owner: PromptOwner,
        expected: PromptGeneration,
        descriptor: SkillDescriptor,
        loader: SkillBodyLoader,
    ) -> Result<PromptContribution, PromptRegistryError> {
        validate_name(&descriptor.local_name)?;
        validate_layer(&owner, descriptor.layer)?;
        let effective_name = owner.effective_name(&descriptor.local_name);
        let canonical_name = canonical_skill_name(&effective_name);
        let mut state = self.state.write().expect("prompt registry write lock");
        let publication = state.staged_publications.get(&owner).cloned();

        let old = state
            .skills
            .get(&expected)
            .cloned()
            .ok_or(PromptRegistryError::UnknownGeneration(expected))?;
        verify_owner(&owner, expected, &old.owner)?;
        let current = state
            .current_skills
            .get(&canonical_skill_name(old.effective_name.as_ref()))
            .copied();
        if current != Some(expected) || old.effective_name.as_ref() != effective_name {
            return Err(PromptRegistryError::StaleGeneration { expected, current });
        }
        let generation = self.next_generation();
        state.skills.insert(
            generation,
            Arc::new(SkillRecord {
                owner: owner.clone(),
                generation,
                effective_name: effective_name.clone().into(),
                descriptor,
                loader,
                body: tokio::sync::OnceCell::new(),
                publication,
            }),
        );
        state.current_skills.insert(canonical_name, generation);
        state.skills.remove(&expected);
        state.retire_skill(
            expected,
            RetiredRecord {
                owner: old.owner.clone(),
                effective_name: old.effective_name.clone(),
            },
        );
        Ok(PromptContribution {
            owner,
            generation,
            kind: ContributionKind::Skill,
        })
    }

    /// # Panics
    ///
    /// Panics if a prior registry mutation poisoned the registry lock.
    pub fn withdraw(&self, contribution: &PromptContribution) -> Result<(), PromptRegistryError> {
        let mut state = self.state.write().expect("prompt registry write lock");
        match contribution.kind {
            ContributionKind::Section => {
                let Some(record) = state.sections.get(&contribution.generation).cloned() else {
                    let retired = state.retired_sections.get(&contribution.generation).ok_or(
                        PromptRegistryError::UnknownGeneration(contribution.generation),
                    )?;
                    verify_owner(&contribution.owner, contribution.generation, &retired.owner)?;
                    return Err(PromptRegistryError::StaleGeneration {
                        expected: contribution.generation,
                        current: state
                            .current_sections
                            .get(retired.effective_name.as_ref())
                            .copied(),
                    });
                };
                verify_owner(&contribution.owner, contribution.generation, &record.owner)?;
                let name = record.effective_name.clone();
                let current = state.current_sections.get(name.as_ref()).copied();
                if current != Some(contribution.generation) {
                    return Err(PromptRegistryError::StaleGeneration {
                        expected: contribution.generation,
                        current,
                    });
                }
                state.current_sections.remove(name.as_ref());
                state.sections.remove(&contribution.generation);
                state.retire_section(
                    contribution.generation,
                    RetiredRecord {
                        owner: record.owner.clone(),
                        effective_name: name,
                    },
                );
            }
            ContributionKind::Skill => {
                let Some(record) = state.skills.get(&contribution.generation).cloned() else {
                    let retired = state.retired_skills.get(&contribution.generation).ok_or(
                        PromptRegistryError::UnknownGeneration(contribution.generation),
                    )?;
                    verify_owner(&contribution.owner, contribution.generation, &retired.owner)?;
                    return Err(PromptRegistryError::StaleGeneration {
                        expected: contribution.generation,
                        current: state
                            .current_skills
                            .get(&canonical_skill_name(retired.effective_name.as_ref()))
                            .copied(),
                    });
                };
                verify_owner(&contribution.owner, contribution.generation, &record.owner)?;
                let name = record.effective_name.clone();
                let canonical_name = canonical_skill_name(name.as_ref());
                let current = state.current_skills.get(&canonical_name).copied();
                if current != Some(contribution.generation) {
                    return Err(PromptRegistryError::StaleGeneration {
                        expected: contribution.generation,
                        current,
                    });
                }
                state.current_skills.remove(&canonical_name);
                state.skills.remove(&contribution.generation);
                state.retire_skill(
                    contribution.generation,
                    RetiredRecord {
                        owner: record.owner.clone(),
                        effective_name: name,
                    },
                );
            }
        }
        Ok(())
    }

    /// # Panics
    ///
    /// Panics if a prior registry mutation poisoned the registry lock.
    #[must_use]
    pub fn snapshot(&self) -> PromptContextSnapshot {
        self.snapshot_selection(true)
    }

    /// Published contributions without skill enablement filtering, for management.
    ///
    /// # Panics
    ///
    /// Panics if a prior mutation poisoned the registry lock.
    #[must_use]
    pub fn inventory_snapshot(&self) -> PromptContextSnapshot {
        self.snapshot_selection(false)
    }

    /// Replaces host policy for future snapshots, retaining all exact generations.
    ///
    /// # Panics
    ///
    /// Panics if a prior mutation poisoned the registry lock.
    pub fn set_skill_policy(&self, policy: SkillPolicy) {
        self.state
            .write()
            .expect("prompt registry write lock")
            .skill_policy = policy;
    }

    fn snapshot_selection(&self, apply_policy: bool) -> PromptContextSnapshot {
        let state = self.state.read().expect("prompt registry read lock");
        let mut sections = state
            .current_sections
            .values()
            .filter_map(|generation| state.sections.get(generation).cloned())
            .filter(|record| is_published(record.publication.as_ref()))
            .collect::<Vec<_>>();
        sections.sort_by(|left, right| section_key(left).cmp(&section_key(right)));
        let published = state
            .current_skills
            .values()
            .filter_map(|generation| state.skills.get(generation).cloned())
            .filter(|record| is_published(record.publication.as_ref()))
            .collect::<Vec<_>>();
        // Names resolve against every published skill so enablement and listing never rename another skill.
        let mut names = short_skill_names(&published);
        let mut skills = published
            .into_iter()
            .filter(|record| !apply_policy || state.skill_policy.is_enabled(&record.effective_name))
            .map(|record| PinnedSkill {
                short_name: names
                    .remove(&record.generation)
                    .expect("every published skill has a short name"),
                record,
            })
            .collect::<Vec<_>>();
        skills.sort_by(|left, right| skill_key(&left.record).cmp(&skill_key(&right.record)));
        PromptContextSnapshot { sections, skills }
    }

    fn next_generation(&self) -> PromptGeneration {
        PromptGeneration(self.next_generation.fetch_add(1, Ordering::Relaxed))
    }
}

fn section_key(record: &SectionRecord) -> (PromptLayer, i32, &str, &str, PromptGeneration) {
    (
        record.spec.layer,
        record.spec.order,
        record.owner.id(),
        &record.spec.local_name,
        record.generation,
    )
}

fn skill_key(record: &SkillRecord) -> (PromptLayer, i32, &str, &str, PromptGeneration) {
    (
        record.descriptor.layer,
        record.descriptor.order,
        record.owner.id(),
        &record.descriptor.local_name,
        record.generation,
    )
}

/// Native names never change; a plugin skill is qualified only when another skill shares its name.
fn short_skill_names(records: &[Arc<SkillRecord>]) -> HashMap<PromptGeneration, Arc<str>> {
    let compact = |record: &SkillRecord| {
        record
            .owner
            .guest_qualifier()
            .map(|plugin| format!("{}:{}", plugin_label(plugin), record.descriptor.local_name))
    };
    let mut locals = HashMap::<String, usize>::new();
    let mut compacts = HashMap::<String, usize>::new();
    for record in records {
        *locals
            .entry(canonical_skill_name(&record.descriptor.local_name))
            .or_default() += 1;
        if let Some(compact) = compact(record) {
            *compacts.entry(canonical_skill_name(&compact)).or_default() += 1;
        }
    }
    records
        .iter()
        .map(|record| {
            let local = &record.descriptor.local_name;
            let name = compact(record)
                .and_then(|compact| {
                    if locals[&canonical_skill_name(local)] == 1 {
                        Some(Arc::from(local.as_str()))
                    } else {
                        (compacts[&canonical_skill_name(&compact)] == 1).then(|| compact.into())
                    }
                })
                .unwrap_or_else(|| Arc::clone(&record.effective_name));
            (record.generation, name)
        })
        .collect()
}

#[must_use]
pub fn plugin_label(plugin_id: &str) -> &str {
    plugin_id.rsplit('.').next().unwrap_or(plugin_id)
}

/// Local names cannot contain `:`, so only a plugin qualifier introduces one.
#[must_use]
pub fn skill_plugin_label(canonical_name: &str) -> Option<&str> {
    canonical_name
        .split_once(':')
        .map(|(plugin, _)| plugin_label(plugin))
}

fn canonical_skill_name(name: &str) -> String {
    name.to_ascii_lowercase()
}

fn validate_name(name: &str) -> Result<(), PromptRegistryError> {
    if name.is_empty()
        || name.len() > 128
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    {
        return Err(PromptRegistryError::InvalidName(name.to_string()));
    }
    Ok(())
}

fn validate_layer(owner: &PromptOwner, layer: PromptLayer) -> Result<(), PromptRegistryError> {
    if owner.is_guest() && layer != PromptLayer::Plugin {
        return Err(PromptRegistryError::GuestTrustLayer);
    }
    Ok(())
}

fn verify_owner(
    expected: &PromptOwner,
    generation: PromptGeneration,
    actual: &PromptOwner,
) -> Result<(), PromptRegistryError> {
    if expected == actual {
        Ok(())
    } else {
        Err(PromptRegistryError::WrongOwner {
            owner: expected.id().to_string(),
            generation,
        })
    }
}

#[derive(Clone, Debug, Default)]
pub struct PromptContextSnapshot {
    sections: Vec<Arc<SectionRecord>>,
    skills: Vec<PinnedSkill>,
}

impl PromptContextSnapshot {
    pub fn sections(
        &self,
        stability: PromptStability,
    ) -> impl Iterator<Item = PinnedPromptSection<'_>> {
        self.sections
            .iter()
            .filter(move |record| record.spec.stability == stability)
            .map(|record| PinnedPromptSection { record })
    }

    pub fn skills(&self) -> impl Iterator<Item = PinnedSkill> + '_ {
        self.skills.iter().cloned()
    }

    pub fn listed_skills(&self) -> impl Iterator<Item = PinnedSkill> + '_ {
        self.skills()
            .filter(|skill| skill.listing() == SkillListing::Listed)
    }

    #[must_use]
    pub fn find_skill_named(&self, name: &str) -> Option<PinnedSkill> {
        self.skills
            .iter()
            .find(|skill| skill.name().eq_ignore_ascii_case(name))
            .cloned()
    }

    #[must_use]
    pub fn find_short_name(&self, name: &str) -> Option<PinnedSkill> {
        self.skills
            .iter()
            .find(|skill| skill.short_name().eq_ignore_ascii_case(name))
            .cloned()
    }

    #[must_use]
    pub fn find_skill(&self, name: &str, source_path: Option<&Path>) -> Option<PinnedSkill> {
        self.skills
            .iter()
            .find(|skill| {
                let path_matches = match (source_path, skill.source_path()) {
                    (Some(selected), Some(registered)) => Path::new(registered) == selected,
                    (None, None) => true,
                    _ => false,
                };
                skill.name().eq_ignore_ascii_case(name) && path_matches
            })
            .cloned()
    }
}

#[derive(Clone, Copy)]
pub struct PinnedPromptSection<'a> {
    record: &'a Arc<SectionRecord>,
}

impl PinnedPromptSection<'_> {
    #[must_use]
    pub fn owner(&self) -> &PromptOwner {
        &self.record.owner
    }

    #[must_use]
    pub fn generation(&self) -> PromptGeneration {
        self.record.generation
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.record.effective_name
    }

    #[must_use]
    pub fn content(&self) -> &str {
        &self.record.spec.content
    }
}

#[derive(Clone, Debug)]
pub struct PinnedSkill {
    record: Arc<SkillRecord>,
    short_name: Arc<str>,
}

impl PinnedSkill {
    #[must_use]
    pub fn owner(&self) -> &PromptOwner {
        &self.record.owner
    }

    #[must_use]
    pub fn generation(&self) -> PromptGeneration {
        self.record.generation
    }

    /// Canonical identity: selections, policy and persistence use it.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.record.effective_name
    }

    /// The name people and the model see; unique within its snapshot.
    #[must_use]
    pub fn short_name(&self) -> &str {
        &self.short_name
    }

    #[must_use]
    pub fn description(&self) -> &str {
        &self.record.descriptor.description
    }

    #[must_use]
    pub fn listing(&self) -> SkillListing {
        self.record.descriptor.listing
    }

    #[must_use]
    pub fn source_path(&self) -> Option<&str> {
        self.record.descriptor.source_path.as_deref()
    }

    #[must_use]
    pub fn bundled(&self) -> bool {
        self.record.descriptor.bundled
    }

    pub async fn load_body(&self, context: SkillLoadContext) -> SkillLoadResult {
        let body = self
            .record
            .body
            .get_or_try_init(|| async {
                (self.record.loader)(None, context)
                    .await
                    .map(Arc::<str>::from)
            })
            .await?;
        Ok(body.to_string())
    }

    pub async fn load_document(
        &self,
        relative_path: &str,
        context: SkillLoadContext,
    ) -> SkillLoadResult {
        (self.record.loader)(Some(relative_path.to_owned()), context).await
    }
}
