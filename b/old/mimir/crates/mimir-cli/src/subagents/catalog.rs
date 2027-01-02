// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

use mimir_agent::profiles::AgentProfileOwner;

use crate::{session::SessionConfig, trust::ProjectResource};

use super::definition::{DefinitionValidation, NativeProfile, builtins, parse_definition};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CatalogRoots {
    pub(crate) user_agents_dir: PathBuf,
    pub(crate) project_agents_dir: Option<PathBuf>,
}

impl CatalogRoots {
    pub(crate) fn for_session(session: &SessionConfig) -> Self {
        let user_agents_dir = session.agent_dir.join("agents");
        let project_agents_dir = session
            .project_trusted_now()
            .then(|| ProjectResource::CustomAgents.path(&session.cwd));
        Self {
            user_agents_dir,
            project_agents_dir,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CatalogWarning {
    pub(crate) path: PathBuf,
    pub(crate) message: String,
}

impl std::fmt::Display for CatalogWarning {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}: {}", self.path.display(), self.message)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NativeProfileDiscovery {
    profiles: Vec<NativeProfile>,
    warnings: Vec<CatalogWarning>,
}

impl NativeProfileDiscovery {
    pub(crate) fn discover(
        session: &SessionConfig,
        known_tools: &[String],
        known_skills: &[String],
        known_mcp_servers: &[String],
    ) -> Self {
        Self::from_roots(
            CatalogRoots::for_session(session),
            known_tools,
            known_skills,
            known_mcp_servers,
        )
    }

    pub(crate) fn from_roots(
        roots: CatalogRoots,
        known_tools: &[String],
        known_skills: &[String],
        known_mcp_servers: &[String],
    ) -> Self {
        let known_tools = known_tools.iter().cloned().collect::<BTreeSet<_>>();
        let known_skills = known_skills.iter().cloned().collect::<BTreeSet<_>>();
        let known_mcp_servers = known_mcp_servers.iter().cloned().collect::<BTreeSet<_>>();
        let validation = DefinitionValidation {
            tools: &known_tools,
            skills: &known_skills,
            mcp_servers: &known_mcp_servers,
        };
        let mut warnings = Vec::new();
        let mut custom = BTreeMap::<String, NativeProfile>::new();

        for profile in load_directory(
            &roots.user_agents_dir,
            DefinitionScope::User,
            &validation,
            &mut warnings,
        ) {
            custom.insert(profile.1.name.clone(), profile);
        }
        if let Some(project_dir) = roots.project_agents_dir {
            for profile in load_directory(
                &project_dir,
                DefinitionScope::Project,
                &validation,
                &mut warnings,
            ) {
                custom.insert(profile.1.name.clone(), profile);
            }
        }

        let mut profiles = builtins().into_iter().collect::<Vec<_>>();
        profiles.extend(custom.into_values());
        Self { profiles, warnings }
    }

    pub(crate) fn profiles(&self) -> &[NativeProfile] {
        &self.profiles
    }

    pub(crate) fn warnings(&self) -> &[CatalogWarning] {
        &self.warnings
    }
}

#[derive(Debug, Clone, Copy)]
enum DefinitionScope {
    User,
    Project,
}

fn load_directory(
    directory: &Path,
    scope: DefinitionScope,
    validation: &DefinitionValidation<'_>,
    warnings: &mut Vec<CatalogWarning>,
) -> Vec<NativeProfile> {
    let entries = match fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Vec::new(),
        Err(error) => {
            warnings.push(CatalogWarning {
                path: directory.to_path_buf(),
                message: format!("could not read agent directory: {error}"),
            });
            return Vec::new();
        }
    };

    let mut paths = entries
        .filter_map(|entry| match entry {
            Ok(entry) => Some(entry.path()),
            Err(error) => {
                warnings.push(CatalogWarning {
                    path: directory.to_path_buf(),
                    message: format!("could not inspect directory entry: {error}"),
                });
                None
            }
        })
        .filter(|path| {
            path.is_file()
                && path
                    .extension()
                    .and_then(|extension| extension.to_str())
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("md"))
        })
        .collect::<Vec<_>>();
    paths.sort_unstable();

    let mut definitions = Vec::new();
    let mut names = BTreeSet::new();
    for path in paths {
        let markdown = match fs::read_to_string(&path) {
            Ok(markdown) => markdown,
            Err(error) => {
                warnings.push(CatalogWarning {
                    path: path.clone(),
                    message: format!("could not read agent definition: {error}"),
                });
                continue;
            }
        };
        let owner = match scope {
            DefinitionScope::User => AgentProfileOwner::user_file(path.display().to_string()),
            DefinitionScope::Project => AgentProfileOwner::project_file(path.display().to_string()),
        };
        match parse_definition(&path, owner, &markdown, validation) {
            Ok(profile) if names.insert(profile.1.name.clone()) => {
                definitions.push(profile);
            }
            Ok(profile) => warnings.push(CatalogWarning {
                path,
                message: format!(
                    "duplicate agent name '{}' in the same catalog; the first definition wins",
                    profile.1.name
                ),
            }),
            Err(message) => warnings.push(CatalogWarning { path, message }),
        }
    }
    definitions
}
