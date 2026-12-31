// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod manager;
mod repair;
mod visibility;

pub(super) use manager::ContextManager;
pub(super) use visibility::{write_canonical_tool_metadata, write_context_visibility_for_result};

pub(super) fn normalized_path(path: &str, working_dir: &std::path::Path) -> String {
    let resolved = mimir_tools::tool_primitives::fs::resolve_path(path, working_dir);
    let canonical = resolved.canonicalize().unwrap_or(resolved);
    canonical.to_string_lossy().replace('\\', "/")
}
