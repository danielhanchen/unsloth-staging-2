// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    borrow::Borrow,
    collections::{HashMap, HashSet},
    hash::Hash,
};

use mimir_types::{MimirError, Result};

use super::{SessionEntry, SessionLeafTarget};

pub(crate) trait SessionPathEntry {
    fn id(&self) -> &str;
    fn parent_id(&self) -> Option<&str>;
    fn is_branch_entry(&self) -> bool;
}

impl SessionPathEntry for SessionEntry {
    fn id(&self) -> &str {
        Self::id(self)
    }

    fn parent_id(&self) -> Option<&str> {
        Self::parent_id(self)
    }

    fn is_branch_entry(&self) -> bool {
        Self::is_branch_entry(self)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct SessionPathIndex<K = String> {
    by_id: HashMap<K, usize>,
}

impl<K> SessionPathIndex<K>
where
    K: Borrow<str> + Eq + Hash,
{
    fn from_keys<E>(entries: &[E], keys: impl IntoIterator<Item = K>) -> Result<Self>
    where
        E: SessionPathEntry,
    {
        let mut by_id = HashMap::with_capacity(entries.len());
        for ((index, entry), key) in entries.iter().enumerate().zip(keys) {
            if by_id.insert(key, index).is_some() {
                return Err(MimirError::Config(format!(
                    "Session transcript contains duplicate entry id '{}'",
                    entry.id()
                )));
            }
        }
        Ok(Self { by_id })
    }

    pub(crate) fn entry<'a, E>(&self, entries: &'a [E], id: &str) -> Option<&'a E>
    where
        E: SessionPathEntry,
    {
        self.by_id.get(id).and_then(|index| entries.get(*index))
    }

    pub(crate) fn active_path_entries<'a, E>(
        &self,
        entries: &'a [E],
        target: &SessionLeafTarget,
    ) -> Result<Vec<&'a E>>
    where
        E: SessionPathEntry,
    {
        let Some(leaf_id) = resolved_entry_id(entries, target) else {
            return Ok(Vec::new());
        };

        let mut path = Vec::new();
        let mut current_id = Some(leaf_id.as_str());
        let mut seen = HashSet::new();
        while let Some(id) = current_id {
            if !seen.insert(id.to_string()) {
                return Err(MimirError::Config(format!(
                    "Session branch contains a parent cycle at '{id}'"
                )));
            }
            let entry = self.entry(entries, id).ok_or_else(|| {
                MimirError::Config(format!("Session branch references missing entry '{id}'"))
            })?;
            if !entry.is_branch_entry() {
                return Err(MimirError::Config(format!(
                    "Session branch references non-branch entry '{id}'"
                )));
            }
            path.push(entry);
            current_id = entry.parent_id();
        }
        path.reverse();
        Ok(path)
    }

    pub(crate) fn normalize_target<E>(
        &self,
        entries: &[E],
        target: &SessionLeafTarget,
    ) -> Result<SessionLeafTarget>
    where
        E: SessionPathEntry,
    {
        let path = self.active_path_entries(entries, target)?;
        Ok(SessionLeafTarget::from_path(
            path.last().map(|entry| entry.id()),
        ))
    }
}

impl<'a> SessionPathIndex<&'a str> {
    pub(crate) fn new<E>(entries: &'a [E]) -> Result<Self>
    where
        E: SessionPathEntry,
    {
        Self::from_keys(entries, entries.iter().map(SessionPathEntry::id))
    }
}

impl SessionPathIndex {
    pub(crate) fn new_owned<E>(entries: &[E]) -> Result<Self>
    where
        E: SessionPathEntry,
    {
        Self::from_keys(entries, entries.iter().map(|entry| entry.id().to_string()))
    }

    pub(crate) fn insert<E>(&mut self, entry: &E, index: usize)
    where
        E: SessionPathEntry,
    {
        self.by_id.insert(entry.id().to_string(), index);
    }
}

pub(crate) fn resolved_entry_id<E>(entries: &[E], target: &SessionLeafTarget) -> Option<String>
where
    E: SessionPathEntry,
{
    match target {
        SessionLeafTarget::Default => default_leaf_id(entries),
        SessionLeafTarget::Root => None,
        SessionLeafTarget::Entry(id) => {
            let id = id.trim();
            (!id.is_empty()).then(|| id.to_string())
        }
    }
}

pub(crate) fn default_leaf_id<E>(entries: &[E]) -> Option<String>
where
    E: SessionPathEntry,
{
    entries
        .iter()
        .rev()
        .find(|entry| entry.is_branch_entry())
        .map(SessionPathEntry::id)
        .filter(|id| !id.trim().is_empty())
        .map(ToString::to_string)
}

pub(crate) fn active_leaf_target(entries: &[SessionEntry]) -> SessionLeafTarget {
    let Some((index, target)) = entries
        .iter()
        .enumerate()
        .rev()
        .find_map(|(index, entry)| entry.active_leaf_target().map(|target| (index, target)))
    else {
        return SessionLeafTarget::from_owned(default_leaf_id(entries));
    };

    latest_descendant(entries, index.saturating_add(1), &target)
        .map(SessionLeafTarget::Entry)
        .unwrap_or(target)
}

pub(crate) fn latest_descendant<E>(
    entries: &[E],
    start_index: usize,
    target: &SessionLeafTarget,
) -> Option<String>
where
    E: SessionPathEntry,
{
    let mut active_ids = resolved_entry_id(entries, target)
        .into_iter()
        .collect::<HashSet<_>>();
    let mut latest = None;
    for entry in entries.iter().skip(start_index) {
        if !entry.is_branch_entry() {
            continue;
        }

        let extends_active_branch = match entry.parent_id() {
            Some(parent_id) => active_ids.contains(parent_id),
            None => matches!(target, SessionLeafTarget::Root),
        };
        if extends_active_branch {
            active_ids.insert(entry.id().to_string());
            latest = Some(entry.id().to_string());
        }
    }
    latest
}
