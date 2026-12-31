// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{GuestStore, Resource, StateError, bindings};
use crate::StateMutation;
use bindings::mimir::state::plugin_state as wit;

fn wit_state_error(error: StateError) -> wit::StateError {
    match error {
        StateError::InvalidKey => wit::StateError::InvalidKey,
        StateError::RevisionConflict { operation, current } => {
            wit::StateError::RevisionConflict(wit::RevisionConflict { operation, current })
        }
        StateError::Unavailable(message) => wit::StateError::Unavailable(message),
    }
}

fn host_state_mutation(mutation: wit::Mutation) -> StateMutation {
    match mutation {
        wit::Mutation::Put(put) => StateMutation::Put {
            key: put.key,
            expected_revision: put.expected_revision,
            value: put.value,
        },
        wit::Mutation::Delete(delete) => StateMutation::Delete {
            key: delete.key,
            expected_revision: delete.expected_revision,
        },
    }
}

impl wit::HostCursor for GuestStore {
    fn next(
        &mut self,
        cursor: Resource<wit::Cursor>,
        limit: u32,
    ) -> wasmtime::Result<Vec<wit::Entry>> {
        Ok(self
            .state_cursors
            .get_mut(&cursor.rep())
            .ok_or_else(|| wasmtime::Error::msg("unknown Plugin State cursor"))?
            .next(limit))
    }

    fn drop(&mut self, cursor: Resource<wit::Cursor>) -> wasmtime::Result<()> {
        self.state_cursors
            .remove(&cursor.rep())
            .map(|_| ())
            .ok_or_else(|| wasmtime::Error::msg("unknown Plugin State cursor"))
    }
}

impl wit::Host for GuestStore {
    fn get(
        &mut self,
        scope: wit::StateScope,
        key: Vec<u8>,
    ) -> Result<Option<wit::Entry>, wit::StateError> {
        self.activation()
            .plugin_state
            .as_ref()
            .expect("declared Plugin State service is available")
            .get(&self.plugin_id, scope, &key)
            .map_err(wit_state_error)
    }

    fn put(
        &mut self,
        scope: wit::StateScope,
        key: Vec<u8>,
        expected_revision: Option<u64>,
        value: Vec<u8>,
    ) -> Result<u64, wit::StateError> {
        self.activation()
            .plugin_state
            .as_ref()
            .expect("declared Plugin State service is available")
            .put(&self.plugin_id, scope, key, expected_revision, value)
            .map_err(wit_state_error)
    }

    fn delete(
        &mut self,
        scope: wit::StateScope,
        key: Vec<u8>,
        expected_revision: u64,
    ) -> Result<(), wit::StateError> {
        self.activation()
            .plugin_state
            .as_ref()
            .expect("declared Plugin State service is available")
            .delete(&self.plugin_id, scope, key, expected_revision)
            .map_err(wit_state_error)
    }

    fn batch(
        &mut self,
        scope: wit::StateScope,
        mutations: Vec<wit::Mutation>,
    ) -> Result<Vec<wit::MutationResult>, wit::StateError> {
        self.activation()
            .plugin_state
            .as_ref()
            .expect("declared Plugin State service is available")
            .batch(
                &self.plugin_id,
                scope,
                mutations.into_iter().map(host_state_mutation).collect(),
            )
            .map_err(wit_state_error)
    }

    fn scan(
        &mut self,
        scope: wit::StateScope,
        prefix: Vec<u8>,
    ) -> Result<Resource<wit::Cursor>, wit::StateError> {
        let cursor = self
            .activation()
            .plugin_state
            .as_ref()
            .expect("declared Plugin State service is available")
            .cursor(&self.plugin_id, scope, &prefix)
            .map_err(wit_state_error)?;
        let rep = self.next_state_cursor_rep;
        self.next_state_cursor_rep =
            self.next_state_cursor_rep.checked_add(1).ok_or_else(|| {
                wit::StateError::Unavailable("Plugin State cursor identity exhausted".to_string())
            })?;
        self.state_cursors.insert(rep, cursor);
        Ok(Resource::new_own(rep))
    }
}
