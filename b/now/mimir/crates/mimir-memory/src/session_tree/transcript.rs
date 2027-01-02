// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::{Message, Result};
use std::path::PathBuf;

use super::leaf::SessionLeafTarget;
use super::path::{self, SessionPathIndex};
use super::projection::{
    ProjectedMessage, ProjectedSessionEntry, branch_messages_after_common_ancestor, project_entries,
};
use super::schema::{SessionEntry, SessionHeader};

#[derive(Debug, Clone, Default)]
pub struct SessionTranscript {
    pub header: Option<SessionHeader>,
    pub entries: Vec<SessionEntry>,
    pub path: Option<PathBuf>,
}

impl SessionTranscript {
    #[must_use]
    pub fn default_leaf_id(&self) -> Option<String> {
        path::default_leaf_id(&self.entries)
    }

    #[must_use]
    pub fn active_leaf_target(&self) -> SessionLeafTarget {
        path::active_leaf_target(&self.entries)
    }

    #[must_use]
    pub fn resolved_entry_id(&self, target: &SessionLeafTarget) -> Option<String> {
        match target {
            SessionLeafTarget::Default => self.default_leaf_id(),
            SessionLeafTarget::Root => None,
            SessionLeafTarget::Entry(id) => {
                let id = id.trim();
                (!id.is_empty()).then(|| id.to_string())
            }
        }
    }

    pub fn normalize_target(&self, target: &SessionLeafTarget) -> Result<SessionLeafTarget> {
        let index = SessionPathIndex::new(&self.entries)?;
        index.normalize_target(&self.entries, target)
    }

    pub fn active_path_entries(&self, target: &SessionLeafTarget) -> Result<Vec<&SessionEntry>> {
        let index = SessionPathIndex::new(&self.entries)?;
        index.active_path_entries(&self.entries, target)
    }

    pub fn active_model_messages(&self, target: &SessionLeafTarget) -> Result<Vec<Message>> {
        Ok(self
            .active_projection(target)?
            .into_iter()
            .map(|projected| projected.message)
            .collect())
    }

    pub fn active_projection(&self, target: &SessionLeafTarget) -> Result<Vec<ProjectedMessage>> {
        Ok(self
            .active_projected_entries(target)?
            .into_iter()
            .map(|entry| ProjectedMessage {
                entry_id: entry.entry_id().to_string(),
                message: entry.message(),
            })
            .collect())
    }

    pub fn active_projected_entries(
        &self,
        target: &SessionLeafTarget,
    ) -> Result<Vec<ProjectedSessionEntry>> {
        let path = self.active_path_entries(target)?;
        Ok(project_entries(&path))
    }

    /// The segment starts after the common ancestor of both leaves and ends at `from_leaf_id`.
    pub fn abandoned_branch_messages(
        &self,
        from_leaf_id: &str,
        to_target: &SessionLeafTarget,
    ) -> Result<Vec<Message>> {
        let from_path =
            self.active_path_entries(&SessionLeafTarget::Entry(from_leaf_id.to_string()))?;
        let to_path = self.active_path_entries(to_target)?;
        Ok(branch_messages_after_common_ancestor(&from_path, &to_path))
    }
}
