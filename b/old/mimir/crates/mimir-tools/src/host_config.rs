// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use serde::Deserialize;
use std::path::{Path, PathBuf};

#[must_use]
pub fn path() -> Option<PathBuf> {
    std::env::var_os("MIMIR_HOST_CONFIG")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
}

pub(crate) fn agent_skill_directories(path: &Path) -> Result<Option<Vec<PathBuf>>, String> {
    #[derive(Deserialize)]
    struct Config {
        #[serde(rename = "agentSkillDirectories")]
        directories: Option<Vec<PathBuf>>,
    }

    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    serde_json::from_slice::<Config>(&bytes)
        .map(|config| config.directories)
        .map_err(|e| e.to_string())
}
