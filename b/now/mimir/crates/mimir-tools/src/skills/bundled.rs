// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{LoadedSkill, SkillMeta};

pub struct BundledSkill {
    pub name: &'static str,
    pub description: &'static str,
    pub body: &'static str,
}

pub const BUNDLED_SKILLS: &[BundledSkill] = &[];

#[must_use]
pub fn load_bundled(skill: &BundledSkill) -> LoadedSkill {
    LoadedSkill {
        meta: SkillMeta {
            name: skill.name.to_string(),
            description: skill.description.to_string(),
            path: None,
            bundled: true,
        },
        listing: crate::prompt_context::SkillListing::Listed,
        content: skill.body.to_string(),
    }
}
