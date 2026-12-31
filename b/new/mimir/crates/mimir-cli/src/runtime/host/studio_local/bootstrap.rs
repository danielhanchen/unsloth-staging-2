// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::StudioLocal;
use serde::Deserialize;
use std::io::Read;

const LIMIT: u64 = 16 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Bootstrap {
    origin: String,
    key: String,
    incarnation: String,
}

impl Bootstrap {
    /// Call only at process entry, before any other owner can wrap the inherited descriptors.
    pub(crate) fn from_env() -> Result<Option<Self>, String> {
        let Some(descriptor) = std::env::var_os(mimir_types::STUDIO_LOCAL_FD_ENV) else {
            return Ok(None);
        };
        Self::read(inherited_pipe(&descriptor)?).map(Some)
    }

    fn read(reader: impl Read) -> Result<Self, String> {
        let mut bytes = Vec::new();
        reader
            .take(LIMIT + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| "Studio local bootstrap pipe could not be read.")?;
        if bytes.len() as u64 > LIMIT {
            return Err("Studio local bootstrap exceeds its size limit.".into());
        }
        serde_json::from_slice(&bytes).map_err(|_| "Studio local bootstrap is invalid.".into())
    }

    pub(crate) fn connect(self) -> Result<StudioLocal, String> {
        StudioLocal::new(&self.origin, self.key, self.incarnation)
    }
}

/// Kept outside `Bootstrap` so no deserialized value is tied to unsafe code.
#[cfg(unix)]
fn inherited_pipe(descriptor: &std::ffi::OsStr) -> Result<std::fs::File, String> {
    use std::os::fd::FromRawFd;
    let fd = descriptor
        .to_str()
        .and_then(|text| text.parse::<i32>().ok())
        .ok_or("Studio local bootstrap descriptor is invalid.")?;
    // SAFETY: the launcher transfers ownership of this inherited FD, and
    // process entry runs before anything else could own it.
    Ok(unsafe { std::fs::File::from_raw_fd(fd) })
}

#[cfg(windows)]
fn inherited_pipe(descriptor: &std::ffi::OsStr) -> Result<std::fs::File, String> {
    use std::os::windows::io::FromRawHandle;
    let handle = descriptor
        .to_str()
        .and_then(|text| text.parse::<usize>().ok())
        .filter(|handle| *handle != 0)
        .ok_or("Studio local bootstrap handle is invalid.")?;
    // SAFETY: as above, for the handle this process inherited.
    Ok(unsafe { std::fs::File::from_raw_handle(handle as std::os::windows::io::RawHandle) })
}

#[cfg(not(any(unix, windows)))]
fn inherited_pipe(_descriptor: &std::ffi::OsStr) -> Result<std::fs::File, String> {
    Err("Studio local inherited-pipe bootstrap is unavailable on this platform.".into())
}
