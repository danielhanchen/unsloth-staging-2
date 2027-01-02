// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

pub(crate) mod file;

use std::{
    collections::BTreeMap,
    path::{Component, Path},
    sync::Arc,
};

use mimir_tools::prompt_context::{
    PromptContextRegistry, PromptContribution, PromptLayer, PromptOwner, PromptSectionSpec,
    PromptStability, SkillDescriptor,
};

use crate::{config::ConfigStore, session::SessionConfig};

const INSTRUCTIONS_OWNER: &str = "mimir.instructions";
const SKILLS_OWNER: &str = "mimir.skills";

#[derive(Clone)]
pub(crate) struct NativePromptContext {
    registry: PromptContextRegistry,
    guideline: Option<NativeGuideline>,
    skills: BTreeMap<String, NativeSkill>,
}

#[derive(Clone)]
struct NativeGuideline {
    content: String,
    contribution: PromptContribution,
}

#[derive(Clone)]
struct NativeSkill {
    descriptor: SkillDescriptor,
    body: String,
    source_path: Option<String>,
    contribution: PromptContribution,
}

struct DiscoveredNativeSkill {
    descriptor: SkillDescriptor,
    body: String,
    source_path: Option<String>,
}

impl NativePromptContext {
    pub(crate) fn pending_skill_names(
        &self,
        cwd: &Path,
        trusted: bool,
    ) -> std::collections::HashSet<String> {
        mimir_tools::skills::discovery::discover_catalog(trusted.then_some(cwd))
            .skills()
            .iter()
            .filter_map(|skill| {
                let name = skill.meta.name.to_ascii_lowercase();
                let unchanged = self.skills.get(&name).is_some_and(|applied| {
                    applied.body == skill.content
                        && applied.source_path == skill.meta.path
                        && applied.descriptor.description == skill.meta.description
                        && applied.descriptor.listing == skill.listing
                });
                (!unchanged).then_some(name)
            })
            .collect()
    }

    pub(crate) fn for_session(session: &SessionConfig) -> Self {
        let mut context = Self {
            registry: PromptContextRegistry::new(),
            guideline: None,
            skills: BTreeMap::new(),
        };
        let store = ConfigStore::from_agent_dir(&session.agent_dir);
        for warning in context.refresh(&store, session) {
            tracing::warn!(%warning, "skill policy diagnostic");
        }
        context
    }

    pub(crate) fn registry(&self) -> PromptContextRegistry {
        self.registry.clone()
    }

    pub(crate) fn refresh(&mut self, store: &ConfigStore, session: &SessionConfig) -> Vec<String> {
        self.refresh_guideline(crate::agent::guideline_context(&session.cwd));
        let trusted = session.project_trusted_now();
        self.refresh_skills(&session.cwd, trusted);
        self.refresh_policy(store, &session.cwd, trusted)
    }

    /// Call at a quiescent configuration boundary; existing snapshots keep their skills.
    fn refresh_policy(
        &self,
        store: &ConfigStore,
        cwd: &Path,
        project_trusted: bool,
    ) -> Vec<String> {
        let catalog = store.load_skill_policy(cwd, project_trusted);
        self.registry.set_skill_policy(catalog.policy);
        catalog.warnings
    }

    fn refresh_guideline(&mut self, content: String) {
        if content.trim().is_empty() {
            if let Some(previous) = self.guideline.take() {
                self.registry
                    .withdraw(&previous.contribution)
                    .expect("tracked native guideline generation is current");
            }
            return;
        }

        if self
            .guideline
            .as_ref()
            .is_some_and(|previous| previous.content == content)
        {
            return;
        }

        let spec = PromptSectionSpec {
            local_name: "guidelines".to_string(),
            content: content.clone(),
            stability: PromptStability::Stable,
            layer: PromptLayer::Project,
            order: 0,
        };
        let owner = PromptOwner::native(INSTRUCTIONS_OWNER);
        let contribution = match self.guideline.take() {
            Some(previous) => self
                .registry
                .replace_section(owner, previous.contribution.generation(), spec)
                .expect("tracked native guideline generation is current"),
            None => self
                .registry
                .add_section(owner, spec)
                .expect("native guideline identity is valid"),
        };
        self.guideline = Some(NativeGuideline {
            content,
            contribution,
        });
    }

    fn refresh_skills(&mut self, cwd: &Path, project_trusted: bool) {
        let project_root = project_trusted.then_some(cwd);
        let discovered = mimir_tools::skills::discovery::discover_catalog(project_root)
            .skills()
            .iter()
            .cloned()
            .enumerate()
            .map(|(order, skill)| {
                let layer = if skill.meta.bundled {
                    PromptLayer::Base
                } else if skill
                    .meta
                    .path
                    .as_deref()
                    .is_some_and(|path| Path::new(path).starts_with(cwd))
                {
                    PromptLayer::Project
                } else {
                    PromptLayer::User
                };
                let descriptor = SkillDescriptor {
                    local_name: skill.meta.name.clone(),
                    description: skill.meta.description,
                    source_path: skill.meta.path.clone(),
                    bundled: skill.meta.bundled,
                    listing: skill.listing,
                    layer,
                    order: i32::try_from(order).unwrap_or(i32::MAX),
                };
                (
                    skill.meta.name.to_ascii_lowercase(),
                    DiscoveredNativeSkill {
                        descriptor,
                        body: skill.content,
                        source_path: skill.meta.path,
                    },
                )
            })
            .collect::<BTreeMap<_, _>>();

        let mut previous = std::mem::take(&mut self.skills);
        let mut current = BTreeMap::new();
        for (name, skill) in discovered {
            let native = match previous.remove(&name) {
                Some(previous)
                    if previous.descriptor == skill.descriptor
                        && previous.body == skill.body
                        && previous.source_path == skill.source_path =>
                {
                    previous
                }
                Some(previous) => {
                    let contribution = self
                        .registry
                        .replace_skill(
                            PromptOwner::native(SKILLS_OWNER),
                            previous.contribution.generation(),
                            skill.descriptor.clone(),
                            skill_loader(skill.body.clone(), skill.source_path.clone()),
                        )
                        .expect("tracked native skill generation is current");
                    NativeSkill {
                        descriptor: skill.descriptor,
                        body: skill.body,
                        source_path: skill.source_path,
                        contribution,
                    }
                }
                None => {
                    let contribution = self
                        .registry
                        .add_skill(
                            PromptOwner::native(SKILLS_OWNER),
                            skill.descriptor.clone(),
                            skill_loader(skill.body.clone(), skill.source_path.clone()),
                        )
                        .expect("discovery emits valid unique skill identities");
                    NativeSkill {
                        descriptor: skill.descriptor,
                        body: skill.body,
                        source_path: skill.source_path,
                        contribution,
                    }
                }
            };
            current.insert(name, native);
        }
        for removed in previous.into_values() {
            self.registry
                .withdraw(&removed.contribution)
                .expect("tracked native skill generation is current");
        }
        self.skills = current;
    }
}

fn skill_loader(
    body: String,
    source_path: Option<String>,
) -> mimir_tools::prompt_context::SkillBodyLoader {
    Arc::new(move |relative_path, _context| {
        let body = body.clone();
        let source_path = source_path.clone();
        Box::pin(async move {
            match relative_path {
                None => Ok(body),
                Some(relative_path) => {
                    read_skill_document(source_path.as_deref(), &relative_path).await
                }
            }
        })
    })
}

#[cfg(test)]
pub(crate) fn prompt_context_registry_for_session(
    session: &SessionConfig,
) -> PromptContextRegistry {
    NativePromptContext::for_session(session).registry()
}

async fn read_skill_document(
    source_path: Option<&str>,
    relative_path: &str,
) -> Result<String, String> {
    let relative = Path::new(relative_path);
    if relative.is_absolute()
        || relative.components().any(|component| {
            matches!(
                component,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return Err("read_skill path must stay inside the named skill directory.".to_string());
    }
    let root = source_path
        .and_then(|path| Path::new(path).parent())
        .ok_or_else(|| {
            "read_skill path is only available for directory-backed skills.".to_string()
        })?;
    let canonical_root = tokio::fs::canonicalize(root)
        .await
        .map_err(|error| format!("Failed to read skill doc: {error}"))?;
    let target = tokio::fs::canonicalize(root.join(relative))
        .await
        .map_err(|error| format!("Failed to read skill doc: {error}"))?;
    if !target.starts_with(canonical_root) {
        return Err("read_skill path must stay inside the named skill directory.".to_string());
    }
    tokio::fs::read_to_string(target)
        .await
        .map_err(|error| format!("Failed to read skill doc: {error}"))
}

/// `meta` keeps the canonical identity a selection submits; `label` is the name the model sees.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SkillChoice {
    pub(crate) meta: mimir_tools::skills::SkillMeta,
    pub(crate) label: String,
}

pub(crate) fn skill_choices(
    snapshot: &mimir_tools::prompt_context::PromptContextSnapshot,
) -> Vec<SkillChoice> {
    snapshot
        .skills()
        .map(|skill| SkillChoice {
            meta: mimir_tools::skills::SkillMeta {
                name: skill.name().to_string(),
                description: skill.description().to_string(),
                path: skill.source_path().map(str::to_string),
                bundled: skill.bundled(),
            },
            label: skill.short_name().to_string(),
        })
        .collect()
}
