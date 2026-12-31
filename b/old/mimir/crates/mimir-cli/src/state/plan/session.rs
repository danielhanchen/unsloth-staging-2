// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::plan::{PlanArtifactSnapshot, PlanDocument};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct PlanSessionState {
    session_id: Option<String>,
    document: Option<PlanDocument>,
    tracked_artifact: Option<PlanArtifactSnapshot>,
    unavailable: Option<String>,
}

impl PlanSessionState {
    pub(crate) fn start_session(&mut self, session_id: &str) -> bool {
        let changed = self.session_id.as_deref() != Some(session_id);
        if changed {
            self.clear_document();
            self.session_id = Some(session_id.to_string());
        }
        changed
    }

    pub(crate) fn document(&self) -> Option<&PlanDocument> {
        self.document.as_ref()
    }

    pub(crate) fn has_document(&self) -> bool {
        self.document.is_some()
    }

    pub(crate) fn tracked_artifact(&self) -> Option<&PlanArtifactSnapshot> {
        self.tracked_artifact.as_ref()
    }

    pub(crate) fn set_document(&mut self, document: PlanDocument) -> bool {
        if let Some(session_id) = self.session_id.as_deref() {
            if session_id != document.session_id {
                self.clear_document();
                return false;
            }
        } else {
            self.session_id = Some(document.session_id.clone());
        }
        self.tracked_artifact = Some(PlanArtifactSnapshot::from_document(&document));
        self.document = Some(document);
        self.unavailable = None;
        true
    }

    pub(crate) fn track_artifact(&mut self, artifact: PlanArtifactSnapshot) {
        self.clear_document();
        self.tracked_artifact = Some(artifact);
    }

    pub(crate) fn mark_unavailable(&mut self, diagnostic: String) -> bool {
        self.document = None;
        let changed = self.unavailable.as_ref() != Some(&diagnostic);
        self.unavailable = Some(diagnostic);
        changed
    }

    pub(crate) fn clear_document(&mut self) {
        self.document = None;
        self.tracked_artifact = None;
        self.unavailable = None;
    }

    pub(crate) fn section_count(&self) -> usize {
        self.document
            .as_ref()
            .map(|document| document.sections.len())
            .unwrap_or_default()
    }
}
