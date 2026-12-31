// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::path::{Path, PathBuf};

use super::PlanDocument;
use mimir_types::PlanArtifactIdentity;

/// Identifies a saved plan file, even while its content is unavailable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanArtifactSnapshot {
    session_id: String,
    identity: PlanArtifactIdentity,
    path: PathBuf,
}

impl PlanArtifactSnapshot {
    pub fn from_document(document: &PlanDocument) -> Self {
        Self {
            session_id: document.session_id.clone(),
            identity: document.identity(),
            path: document.path.clone(),
        }
    }

    pub fn from_identity(
        session_id: &str,
        plan_root: &Path,
        identity: &PlanArtifactIdentity,
    ) -> Self {
        Self {
            session_id: session_id.to_string(),
            identity: identity.clone(),
            path: plan_root.join(format!("{}.md", identity.slug)),
        }
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn identity(&self) -> &PlanArtifactIdentity {
        &self.identity
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}
