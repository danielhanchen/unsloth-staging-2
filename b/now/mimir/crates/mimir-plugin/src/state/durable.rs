// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! One `state.json` per plugin and scope, replaced whole under an exclusive `state.lock`.
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::Write,
    path::Path,
    time::Instant,
};

use fs2::FileExt;
use mimir_types::metrics;
use serde::{Deserialize, Serialize};

use super::{StateError, StoredEntry, StoredNamespace, state_io, validate_key};

pub(super) fn read<T>(
    directory: &Path,
    operation: impl FnOnce(&StoredNamespace) -> Result<T, StateError>,
) -> Result<T, StateError> {
    fs::create_dir_all(directory).map_err(state_io)?;
    let _lock = lock_namespace(directory)?;
    operation(&read_namespace(directory)?)
}

pub(super) fn mutate<T>(
    directory: &Path,
    operation: impl FnOnce(&StoredNamespace) -> Result<(StoredNamespace, T), StateError>,
) -> Result<T, StateError> {
    fs::create_dir_all(directory).map_err(state_io)?;
    let _lock = lock_namespace(directory)?;
    let (candidate, result) = operation(&read_namespace(directory)?)?;
    write_namespace(directory, &candidate)?;
    Ok(result)
}

/// Empties the namespace even when its file no longer decodes.
pub(super) fn purge(directory: &Path) -> Result<(), StateError> {
    fs::create_dir_all(directory).map_err(state_io)?;
    let _lock = lock_namespace(directory)?;
    let revision =
        read_namespace(directory).map_or(1, |namespace| namespace.revision.saturating_add(1));
    write_namespace(
        directory,
        &StoredNamespace {
            revision,
            entries: BTreeMap::new(),
        },
    )
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PersistedNamespace {
    revision: u64,
    entries: Vec<PersistedEntry>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PersistedEntry {
    #[serde(with = "b64")]
    key: Vec<u8>,
    revision: u64,
    #[serde(with = "b64")]
    value: Vec<u8>,
}

mod b64 {
    use base64::{Engine, engine::general_purpose::STANDARD};
    use serde::{Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&STANDARD.encode(bytes))
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<u8>, D::Error> {
        STANDARD
            .decode(String::deserialize(deserializer)?)
            .map_err(serde::de::Error::custom)
    }
}

fn lock_namespace(directory: &Path) -> Result<File, StateError> {
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(directory.join("state.lock"))
        .map_err(state_io)?;
    lock.lock_exclusive().map_err(state_io)?;
    Ok(lock)
}

fn read_namespace(directory: &Path) -> Result<StoredNamespace, StateError> {
    metrics::PLUGIN_STATE_READS.increment();
    let bytes = match fs::read(directory.join("state.json")) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(StoredNamespace::default());
        }
        Err(error) => return Err(state_io(error)),
    };
    metrics::PLUGIN_STATE_READ_BYTES.add(bytes.len());
    let persisted: PersistedNamespace = serde_json::from_slice(&bytes)
        .map_err(|error| StateError::Unavailable(error.to_string()))?;
    let mut entries = BTreeMap::new();
    for entry in persisted.entries {
        validate_key(&entry.key)?;
        let stored = StoredEntry {
            revision: entry.revision,
            value: entry.value,
        };
        if entries.insert(entry.key, stored).is_some() {
            return Err(StateError::Unavailable(
                "durable namespace contains duplicate keys".into(),
            ));
        }
    }
    Ok(StoredNamespace {
        revision: persisted.revision,
        entries,
    })
}

fn write_namespace(directory: &Path, namespace: &StoredNamespace) -> Result<(), StateError> {
    let persisted = PersistedNamespace {
        revision: namespace.revision,
        entries: namespace
            .entries
            .iter()
            .map(|(key, entry)| PersistedEntry {
                key: key.clone(),
                revision: entry.revision,
                value: entry.value.clone(),
            })
            .collect(),
    };
    let bytes = serde_json::to_vec(&persisted)
        .map_err(|error| StateError::Unavailable(error.to_string()))?;
    metrics::PLUGIN_STATE_WRITES.increment();
    metrics::PLUGIN_STATE_WRITTEN_BYTES.add(bytes.len());
    let mut temporary = tempfile::NamedTempFile::new_in(directory).map_err(state_io)?;
    temporary.write_all(&bytes).map_err(state_io)?;
    let fsync_started = Instant::now();
    temporary.as_file().sync_all().map_err(state_io)?;
    metrics::PLUGIN_STATE_FSYNC_MICROS.add_duration(fsync_started.elapsed());
    let temporary = temporary.into_temp_path();
    mimir_memory::atomic_file::replace(&temporary, &directory.join("state.json"))
        .map_err(state_io)?;
    let _ = temporary.keep();
    let fsync_started = Instant::now();
    let synced = mimir_memory::atomic_file::sync_parent(directory).map_err(state_io);
    metrics::PLUGIN_STATE_FSYNC_MICROS.add_duration(fsync_started.elapsed());
    synced
}
