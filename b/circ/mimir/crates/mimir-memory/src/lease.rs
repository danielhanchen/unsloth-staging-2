// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    fs::{File, OpenOptions, TryLockError},
    path::{Path, PathBuf},
};

use mimir_types::Result;

/// Only the holder may execute the conversation; dropping the lease or exiting the process releases it.
#[derive(Debug)]
pub struct SessionLease {
    _file: File,
    path: PathBuf,
}

impl SessionLease {
    /// Does not wait; `Ok(None)` means another owner holds the lease, including another lease in this process.
    pub fn try_acquire(dir: &Path, session_id: &str) -> Result<Option<Self>> {
        crate::validate_session_id(session_id)?;
        std::fs::create_dir_all(dir)?;
        let path = dir.join(format!("{session_id}.jsonl.owner"));
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path)?;
        match file.try_lock() {
            Ok(()) => Ok(Some(Self { _file: file, path })),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Error(error)) => Err(error.into()),
        }
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}
