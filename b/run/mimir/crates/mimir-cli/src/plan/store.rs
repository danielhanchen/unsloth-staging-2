// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use mimir_types::{PlanArtifactIdentity, PlanProposal};

use super::artifact::PlanArtifactSnapshot;
use super::document::PlanDocument;
use super::frontmatter::{
    frontmatter_session_id, normalize_markdown, slug_for_prompt, timestamped_plan_slug,
};

#[derive(Debug, Clone)]
pub struct PlanStore {
    root: PathBuf,
    timestamp: String,
}

impl PlanStore {
    pub fn for_cwd(cwd: impl AsRef<Path>) -> Self {
        Self {
            root: cwd.as_ref().join(".mimir").join("plans"),
            timestamp: chrono::Utc::now().format("%Y-%m-%dt%H-%M-%S").to_string(),
        }
    }

    pub fn path_for_slug(&self, slug: &str) -> PathBuf {
        self.root.join(format!("{slug}.md"))
    }

    pub fn artifact_snapshot(
        &self,
        session_id: &str,
        identity: &PlanArtifactIdentity,
    ) -> PlanArtifactSnapshot {
        PlanArtifactSnapshot::from_identity(session_id, &self.root, identity)
    }

    pub fn save_proposed(
        &self,
        session_id: &str,
        markdown: &str,
    ) -> color_eyre::Result<PlanDocument> {
        let plan = parse_proposal(markdown)?;
        let plan_slug = slug_for_prompt(&plan.name);
        let scoped_slug = self.available_slug(&timestamped_plan_slug(&self.timestamp, &plan_slug));
        let path = self.path_for_slug(&scoped_slug);
        let identity = PlanArtifactIdentity::new(&scoped_slug, &scoped_slug, &plan.name);
        self.save_at(session_id, identity, path, markdown, plan)
    }

    fn available_slug(&self, base_slug: &str) -> String {
        if !self.path_for_slug(base_slug).exists() {
            return base_slug.to_string();
        }
        for suffix in 2.. {
            let candidate = format!("{base_slug}-{suffix}");
            if !self.path_for_slug(&candidate).exists() {
                return candidate;
            }
        }
        unreachable!("unbounded suffix search should return before usize overflow");
    }

    /// Overwrites the plan under review at its existing path.
    pub fn save_revision(
        &self,
        current: &PlanDocument,
        markdown: &str,
    ) -> color_eyre::Result<PlanDocument> {
        let plan = parse_proposal(markdown)?;
        self.save_at(
            &current.session_id,
            PlanArtifactIdentity {
                display_name: plan.name.clone(),
                ..current.identity()
            },
            current.path.clone(),
            markdown,
            plan,
        )
    }

    pub fn copy_for_session(
        &self,
        target_session_id: &str,
        source: &PlanDocument,
    ) -> color_eyre::Result<PlanDocument> {
        let snapshot = PlanArtifactSnapshot::from_document(source);
        let source = Self::load_artifact(&snapshot)?.ok_or_else(|| {
            color_eyre::eyre::eyre!("plan artifact '{}' is missing", source.path.display())
        })?;
        let plan_slug = slug_for_prompt(&source.display_name());
        let slug = self.available_slug(&timestamped_plan_slug(&self.timestamp, &plan_slug));
        let identity = PlanArtifactIdentity::new(&slug, &slug, source.display_name());
        let document = PlanDocument::from_proposal(
            target_session_id.to_string(),
            identity,
            self.path_for_slug(&slug),
            None,
            normalize_markdown(target_session_id, &source.markdown),
            source.proposal,
        )?;
        self.persist(document)
    }

    fn save_at(
        &self,
        session_id: &str,
        identity: PlanArtifactIdentity,
        path: PathBuf,
        markdown: &str,
        plan: PlanProposal,
    ) -> color_eyre::Result<PlanDocument> {
        let document = PlanDocument::from_proposal(
            session_id.to_string(),
            identity,
            path,
            None,
            normalize_markdown(session_id, markdown),
            plan,
        )?;
        self.persist(document)
    }

    fn persist(&self, mut document: PlanDocument) -> color_eyre::Result<PlanDocument> {
        std::fs::create_dir_all(&self.root)?;
        std::fs::write(&document.path, &document.markdown)?;
        document.modified_at = file_modified_at(&document.path);
        Ok(document)
    }

    pub fn load_artifact(
        artifact: &PlanArtifactSnapshot,
    ) -> Result<Option<PlanDocument>, PlanLoadError> {
        let path = artifact.path();
        let fail = |reason: String| PlanLoadError {
            path: path.to_path_buf(),
            reason,
        };
        let markdown = match std::fs::read_to_string(path) {
            Ok(markdown) => markdown,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(fail(format!("could not read file: {error}"))),
        };
        if frontmatter_session_id(&markdown).as_deref() != Some(artifact.session_id()) {
            return Err(fail("invalid session identity metadata".into()));
        }
        let proposal = PlanProposal::from_markdown(&markdown)
            .ok_or_else(|| fail("invalid body: the plan has no content".into()))?;
        PlanDocument::from_proposal(
            artifact.session_id().to_string(),
            artifact.identity().clone(),
            path.to_path_buf(),
            file_modified_at(path),
            markdown,
            proposal,
        )
        .map(Some)
        .map_err(|error| fail(format!("invalid body: {error}")))
    }
}

#[derive(Debug)]
pub struct PlanLoadError {
    path: PathBuf,
    reason: String,
}

impl std::fmt::Display for PlanLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "plan artifact '{}': {}",
            self.path.display(),
            self.reason
        )
    }
}

impl std::error::Error for PlanLoadError {}

fn parse_proposal(markdown: &str) -> color_eyre::Result<PlanProposal> {
    PlanProposal::from_markdown(markdown)
        .ok_or_else(|| color_eyre::eyre::eyre!("the proposed plan has no content"))
}

fn file_modified_at(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
}
