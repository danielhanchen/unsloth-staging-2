// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::path::PathBuf;
use std::time::SystemTime;

use mimir_memory::{PlanLifecycleStatus, SessionPlanLifecycle};
use mimir_types::{PlanArtifactIdentity, PlanProposal};

use super::markdown::sections_from_proposal;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanDocument {
    pub session_id: String,
    plan_id: String,
    pub slug: String,
    pub path: PathBuf,
    pub modified_at: Option<SystemTime>,
    pub markdown: String,
    pub proposal: PlanProposal,
    pub sections: Vec<PlanSection>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanSection {
    pub title: String,
    pub body: String,
}

impl PlanDocument {
    pub fn from_proposal(
        session_id: String,
        identity: PlanArtifactIdentity,
        path: PathBuf,
        modified_at: Option<SystemTime>,
        markdown: String,
        mut proposal: PlanProposal,
    ) -> color_eyre::Result<Self> {
        proposal.name = identity.display_name;
        let proposal = proposal.normalized();
        color_eyre::eyre::ensure!(
            proposal.is_reviewable(),
            "plan artifact '{}' has no content",
            path.display()
        );
        let sections = sections_from_proposal(&proposal);
        Ok(Self {
            session_id,
            plan_id: identity.plan_id,
            slug: identity.slug,
            path,
            modified_at,
            markdown,
            proposal,
            sections,
        })
    }

    pub fn lifecycle(&self, status: PlanLifecycleStatus) -> SessionPlanLifecycle {
        SessionPlanLifecycle {
            artifact: self.identity(),
            status,
            fingerprint: self.fingerprint(),
            markdown: Some(super::strip_frontmatter(&self.markdown).trim().to_string()),
        }
    }

    /// SHA-256 of the file content as last read or written.
    pub fn fingerprint(&self) -> String {
        mimir_tools::file_context::sha256_hex(self.markdown.as_bytes())
    }

    pub fn identity(&self) -> PlanArtifactIdentity {
        PlanArtifactIdentity::new(self.plan_id.clone(), self.slug.clone(), self.display_name())
    }

    pub fn selected_section(&self, selected: usize) -> Option<&PlanSection> {
        self.sections
            .get(selected)
            .or_else(|| self.sections.first())
    }

    pub fn display_name(&self) -> String {
        self.proposal.name.clone()
    }
}
