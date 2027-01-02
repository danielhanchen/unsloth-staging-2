// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! `disable-model-invocation: true` hides a skill from the model's skill list but keeps it readable by name.

pub mod bundled;
pub mod discovery;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SkillMeta {
    pub name: String,
    pub description: String,
    pub path: Option<String>,
    pub bundled: bool,
}

#[derive(Debug, Clone)]
pub struct LoadedSkill {
    pub meta: SkillMeta,
    pub listing: crate::prompt_context::SkillListing,
    /// Frontmatter stripped.
    pub content: String,
}
