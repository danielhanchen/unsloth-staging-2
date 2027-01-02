// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use crate::{foundation::opaque_path_id, valid_plugin_id};

mod durable;

pub use crate::carrier::bindings::mimir::state::plugin_state::{
    Entry as StateEntry, MutationResult as StateMutationResult, StateScope,
};

impl PartialEq for StateEntry {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key && self.revision == other.revision && self.value == other.value
    }
}
impl Eq for StateEntry {}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StateMutation {
    Put {
        key: Vec<u8>,
        expected_revision: Option<u64>,
        value: Vec<u8>,
    },
    Delete {
        key: Vec<u8>,
        expected_revision: u64,
    },
}

impl PartialEq for StateMutationResult {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Put(left), Self::Put(right)) => left == right,
            (Self::Deleted, Self::Deleted) => true,
            (Self::Put(_), Self::Deleted) | (Self::Deleted, Self::Put(_)) => false,
        }
    }
}
impl Eq for StateMutationResult {}

impl std::hash::Hash for StateScope {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        match self {
            Self::Memory => 0_u8,
            Self::TrustedProject => 1,
            Self::Global => 2,
        }
        .hash(state);
    }
}

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum StateError {
    #[error("plugin state key must not be empty")]
    InvalidKey,
    #[error(
        "plugin state revision conflict at batch operation {operation}; current revision is {current:?}"
    )]
    RevisionConflict {
        operation: u32,
        current: Option<u64>,
    },
    #[error("plugin state is unavailable: {0}")]
    Unavailable(String),
}

#[derive(Clone)]
pub struct PluginStateService {
    durable_root: Arc<PathBuf>,
    project_id: Arc<str>,
    memory: Arc<Mutex<HashMap<String, StoredNamespace>>>,
}

impl std::fmt::Debug for PluginStateService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PluginStateService")
            .finish_non_exhaustive()
    }
}

impl PluginStateService {
    pub fn new(durable_root: PathBuf, project_identity: impl AsRef<Path>) -> Self {
        Self {
            durable_root: Arc::new(durable_root),
            project_id: opaque_path_id("project", project_identity.as_ref()).into(),
            memory: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn get(
        &self,
        plugin_id: &str,
        scope: StateScope,
        key: &[u8],
    ) -> Result<Option<StateEntry>, StateError> {
        validate_key(key)?;
        self.with_namespace(plugin_id, scope, |namespace| {
            Ok(namespace.entries.get(key).map(|entry| StateEntry {
                key: key.to_vec(),
                revision: entry.revision,
                value: entry.value.clone(),
            }))
        })
    }

    pub fn put(
        &self,
        plugin_id: &str,
        scope: StateScope,
        key: Vec<u8>,
        expected_revision: Option<u64>,
        value: Vec<u8>,
    ) -> Result<u64, StateError> {
        let result = self.batch(
            plugin_id,
            scope,
            vec![StateMutation::Put {
                key,
                expected_revision,
                value,
            }],
        )?;
        let StateMutationResult::Put(revision) = result[0] else {
            unreachable!("put produces a put result")
        };
        Ok(revision)
    }

    pub fn delete(
        &self,
        plugin_id: &str,
        scope: StateScope,
        key: Vec<u8>,
        expected_revision: u64,
    ) -> Result<(), StateError> {
        self.batch(
            plugin_id,
            scope,
            vec![StateMutation::Delete {
                key,
                expected_revision,
            }],
        )?;
        Ok(())
    }

    /// The batch is atomic.
    pub fn batch(
        &self,
        plugin_id: &str,
        scope: StateScope,
        mutations: Vec<StateMutation>,
    ) -> Result<Vec<StateMutationResult>, StateError> {
        for mutation in &mutations {
            match mutation {
                StateMutation::Put { key, .. } | StateMutation::Delete { key, .. } => {
                    validate_key(key)?;
                }
            }
        }
        if mutations.is_empty() {
            return Ok(Vec::new());
        }

        self.with_namespace_mut(plugin_id, scope, |namespace| {
            let revision = namespace.revision.checked_add(1).ok_or_else(|| {
                StateError::Unavailable("namespace revision exhausted".to_string())
            })?;
            let mut candidate = namespace.clone();
            let mut results = Vec::with_capacity(mutations.len());

            for (index, mutation) in mutations.into_iter().enumerate() {
                let operation = u32::try_from(index).unwrap_or(u32::MAX);
                match mutation {
                    StateMutation::Put {
                        key,
                        expected_revision,
                        value,
                    } => {
                        let current = candidate.entries.get(&key).map(|entry| entry.revision);
                        if current != expected_revision {
                            return Err(StateError::RevisionConflict { operation, current });
                        }
                        candidate
                            .entries
                            .insert(key, StoredEntry { revision, value });
                        results.push(StateMutationResult::Put(revision));
                    }
                    StateMutation::Delete {
                        key,
                        expected_revision,
                    } => {
                        let current = candidate.entries.get(&key).map(|entry| entry.revision);
                        if current != Some(expected_revision) {
                            return Err(StateError::RevisionConflict { operation, current });
                        }
                        candidate.entries.remove(&key);
                        results.push(StateMutationResult::Deleted);
                    }
                }
            }

            candidate.revision = revision;
            Ok((candidate, results))
        })
    }

    /// Later writes never change what the cursor returns.
    pub fn cursor(
        &self,
        plugin_id: &str,
        scope: StateScope,
        prefix: &[u8],
    ) -> Result<StateCursor, StateError> {
        let entries = self.with_namespace(plugin_id, scope, |namespace| {
            Ok(namespace
                .entries
                .range::<[u8], _>((
                    std::ops::Bound::Included(prefix),
                    std::ops::Bound::Unbounded,
                ))
                .take_while(|(key, _)| key.starts_with(prefix))
                .map(|(key, entry)| StateEntry {
                    key: key.clone(),
                    revision: entry.revision,
                    value: entry.value.clone(),
                })
                .collect::<Vec<_>>())
        })?;
        Ok(StateCursor {
            entries: entries.into_iter(),
        })
    }

    /// Package removal never calls this.
    pub fn purge(&self, plugin_id: &str, scope: StateScope) -> Result<(), StateError> {
        if scope != StateScope::Memory {
            validate_plugin_id(plugin_id)?;
            return durable::purge(&self.durable_namespace_path(plugin_id, scope));
        }
        self.with_namespace_mut(plugin_id, scope, |namespace| {
            let revision = namespace.revision.checked_add(1).ok_or_else(|| {
                StateError::Unavailable("namespace revision exhausted".to_string())
            })?;
            Ok((
                StoredNamespace {
                    revision,
                    entries: BTreeMap::new(),
                },
                (),
            ))
        })
    }

    fn with_namespace<T>(
        &self,
        plugin_id: &str,
        scope: StateScope,
        operation: impl FnOnce(&StoredNamespace) -> Result<T, StateError>,
    ) -> Result<T, StateError> {
        validate_plugin_id(plugin_id)?;
        match scope {
            StateScope::Memory => {
                let session = self.memory.lock().expect("plugin memory state lock");
                operation(session.get(plugin_id).unwrap_or(&StoredNamespace::EMPTY))
            }
            StateScope::TrustedProject | StateScope::Global => {
                durable::read(&self.durable_namespace_path(plugin_id, scope), operation)
            }
        }
    }

    fn with_namespace_mut<T>(
        &self,
        plugin_id: &str,
        scope: StateScope,
        operation: impl FnOnce(&StoredNamespace) -> Result<(StoredNamespace, T), StateError>,
    ) -> Result<T, StateError> {
        validate_plugin_id(plugin_id)?;
        match scope {
            StateScope::Memory => {
                let mut session = self.memory.lock().expect("plugin memory state lock");
                let namespace = session.entry(plugin_id.to_string()).or_default();
                let (candidate, result) = operation(namespace)?;
                *namespace = candidate;
                Ok(result)
            }
            StateScope::TrustedProject | StateScope::Global => {
                durable::mutate(&self.durable_namespace_path(plugin_id, scope), operation)
            }
        }
    }

    fn durable_namespace_path(&self, plugin_id: &str, scope: StateScope) -> PathBuf {
        match scope {
            StateScope::Global => self.durable_root.join("global").join(plugin_id),
            StateScope::TrustedProject => self
                .durable_root
                .join("trusted-projects")
                .join(self.project_id.as_ref())
                .join(plugin_id),
            StateScope::Memory => unreachable!("memory state is never durable"),
        }
    }
}

/// Consistent snapshot of one prefix taken at scan start; later writes by any plugin are not visible.
pub struct StateCursor {
    entries: std::vec::IntoIter<StateEntry>,
}

impl StateCursor {
    /// The next page of at most `limit` entries; empty once the scan is exhausted.
    pub fn next(&mut self, limit: u32) -> Vec<StateEntry> {
        self.entries.by_ref().take(limit as usize).collect()
    }
}

fn validate_plugin_id(plugin_id: &str) -> Result<(), StateError> {
    if valid_plugin_id(plugin_id) {
        Ok(())
    } else {
        Err(StateError::Unavailable(
            "host supplied an invalid plugin identity".to_string(),
        ))
    }
}

fn validate_key(key: &[u8]) -> Result<(), StateError> {
    if key.is_empty() {
        Err(StateError::InvalidKey)
    } else {
        Ok(())
    }
}

#[derive(Clone, Debug, Default)]
struct StoredNamespace {
    revision: u64,
    entries: BTreeMap<Vec<u8>, StoredEntry>,
}

impl StoredNamespace {
    const EMPTY: Self = Self {
        revision: 0,
        entries: BTreeMap::new(),
    };
}

#[derive(Clone, Debug)]
struct StoredEntry {
    revision: u64,
    value: Vec<u8>,
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "the error adapter consumes the failed operation outcome and is used at owned error conversion boundaries"
)]
fn state_io(error: std::io::Error) -> StateError {
    StateError::Unavailable(error.to_string())
}
