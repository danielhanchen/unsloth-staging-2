// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::BTreeMap,
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProjectResource {
    Settings,
    Hooks,
    RootMcp,
    MimirMcp,
    MimirSkills,
    AgentsSkills,
    CustomAgents,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProjectResourceKind {
    File,
    Directory,
}

impl ProjectResource {
    pub(crate) const ALL: [Self; 7] = [
        Self::Settings,
        Self::Hooks,
        Self::RootMcp,
        Self::MimirMcp,
        Self::MimirSkills,
        Self::AgentsSkills,
        Self::CustomAgents,
    ];

    pub(crate) fn path(self, cwd: &Path) -> PathBuf {
        let relative = match self {
            Self::Settings => ".mimir/settings.json",
            Self::Hooks => ".mimir/hooks.json",
            Self::RootMcp => ".mcp.json",
            Self::MimirMcp => ".mimir/mcp.json",
            Self::MimirSkills => mimir_tools::skills::discovery::PROJECT_MIMIR_SKILLS_DIR,
            Self::AgentsSkills => mimir_tools::skills::discovery::PROJECT_AGENTS_SKILLS_DIR,
            Self::CustomAgents => ".mimir/agents",
        };
        cwd.join(relative)
    }

    fn is_present(self, cwd: &Path) -> bool {
        let path = self.path(cwd);
        match self.kind() {
            ProjectResourceKind::File => path.is_file(),
            ProjectResourceKind::Directory => path.is_dir(),
        }
    }

    const fn kind(self) -> ProjectResourceKind {
        match self {
            Self::Settings | Self::Hooks | Self::RootMcp | Self::MimirMcp => {
                ProjectResourceKind::File
            }
            Self::MimirSkills | Self::AgentsSkills | Self::CustomAgents => {
                ProjectResourceKind::Directory
            }
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum DefaultProjectTrust {
    #[default]
    Ask,
    Always,
    Never,
}

impl DefaultProjectTrust {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim() {
            "ask" => Some(Self::Ask),
            "always" => Some(Self::Always),
            "never" => Some(Self::Never),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectTrustInteraction {
    Prompt,
    Headless,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectTrustEntry {
    pub path: PathBuf,
    pub trusted: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectTrustStore {
    path: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ProjectTrustUpdate {
    path: PathBuf,
    trusted: Option<bool>,
}

impl ProjectTrustStore {
    pub fn new(agent_dir: impl Into<PathBuf>) -> Self {
        Self {
            path: agent_dir.into().join("trust.json"),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn get(&self, cwd: &Path) -> io::Result<Option<ProjectTrustEntry>> {
        let data = read_trust_file(&self.path)?;
        let mut current = canonical_project_path(cwd);
        loop {
            let key = trust_key(&current);
            if let Some(trusted) = data.get(&key).copied() {
                return Ok(Some(ProjectTrustEntry {
                    path: current,
                    trusted,
                }));
            }

            if !current.pop() {
                return Ok(None);
            }
        }
    }

    pub fn set(&self, path: &Path, trusted: bool) -> io::Result<()> {
        self.set_many(&[ProjectTrustUpdate {
            path: path.to_path_buf(),
            trusted: Some(trusted),
        }])
    }

    fn set_many(&self, updates: &[ProjectTrustUpdate]) -> io::Result<()> {
        let mut data = read_trust_file(&self.path)?;
        for update in updates {
            let key = trust_key(&canonical_project_path(&update.path));
            if let Some(trusted) = update.trusted {
                data.insert(key, trusted);
            } else {
                data.remove(&key);
            }
        }
        write_trust_file(&self.path, &data)
    }
}

pub fn resolve_project_trust(
    cwd: &Path,
    store: &ProjectTrustStore,
    default_project_trust: DefaultProjectTrust,
    trust_override: Option<bool>,
    interaction: ProjectTrustInteraction,
) -> (bool, Vec<String>) {
    if let Some(trusted) = trust_override {
        return (trusted, Vec::new());
    }

    if !has_trust_requiring_project_resources(cwd) {
        return (true, Vec::new());
    }
    resolve_needed_trust(cwd, store, default_project_trust, interaction)
}

/// Trust for project resources that appear later; `None` unless launch trusted the folder without asking.
pub fn unneeded_trust_fallback(
    cwd: &Path,
    store: &ProjectTrustStore,
    default_project_trust: DefaultProjectTrust,
    trust_override: Option<bool>,
) -> Option<bool> {
    (trust_override.is_none() && !has_trust_requiring_project_resources(cwd)).then(|| {
        resolve_needed_trust(
            cwd,
            store,
            default_project_trust,
            ProjectTrustInteraction::Headless,
        )
        .0
    })
}

/// The fallback applies when the folder was trusted only because it had no resources that need trust.
pub(crate) fn trusted_now(cwd: &Path, trusted: bool, unneeded_fallback: Option<bool>) -> bool {
    match unneeded_fallback {
        Some(fallback) if has_trust_requiring_project_resources(cwd) => fallback,
        _ => trusted,
    }
}

fn resolve_needed_trust(
    cwd: &Path,
    store: &ProjectTrustStore,
    default_project_trust: DefaultProjectTrust,
    interaction: ProjectTrustInteraction,
) -> (bool, Vec<String>) {
    let mut warnings = Vec::new();
    match store.get(cwd) {
        Ok(Some(entry)) => return (entry.trusted, warnings),
        Ok(None) => {}
        Err(error) => warnings.push(format!(
            "failed to read project trust store {}: {error}",
            store.path().display()
        )),
    }

    match default_project_trust {
        DefaultProjectTrust::Always => return (true, warnings),
        DefaultProjectTrust::Never => return (false, warnings),
        DefaultProjectTrust::Ask => {}
    }

    if interaction == ProjectTrustInteraction::Headless {
        return (false, warnings);
    }

    match prompt_project_trust(cwd) {
        Ok(choice) => {
            if let Err(error) = save_project_trust_choice(cwd, store, &choice) {
                warnings.push(format!(
                    "failed to update project trust store {}: {error}",
                    store.path().display()
                ));
            }
            (choice.trusted, warnings)
        }
        Err(error) => {
            warnings.push(format!("failed to ask for project trust: {error}"));
            (false, warnings)
        }
    }
}

pub fn has_trust_requiring_project_resources(cwd: &Path) -> bool {
    let cwd = canonical_project_path(cwd);
    let global_agents_skills = dirs::home_dir()
        .map(|home| canonical_project_path(&home))
        .map(|home| ProjectResource::AgentsSkills.path(&home));
    ProjectResource::ALL.into_iter().any(|resource| {
        let path = resource.path(&cwd);
        resource.is_present(&cwd)
            && !(resource == ProjectResource::AgentsSkills
                && global_agents_skills.as_ref() == Some(&path))
    })
}

fn save_project_trust_choice(
    cwd: &Path,
    store: &ProjectTrustStore,
    choice: &ProjectTrustChoice,
) -> io::Result<()> {
    let trust_path = canonical_project_path(cwd);
    match choice.kind {
        ProjectTrustChoiceKind::Trust => store.set(&trust_path, true),
        ProjectTrustChoiceKind::TrustParent => {
            let Some(parent) = trust_path.parent() else {
                return store.set(&trust_path, true);
            };
            store.set_many(&[
                ProjectTrustUpdate {
                    path: parent.to_path_buf(),
                    trusted: Some(true),
                },
                ProjectTrustUpdate {
                    path: trust_path,
                    trusted: None,
                },
            ])
        }
        ProjectTrustChoiceKind::TrustSessionOnly | ProjectTrustChoiceKind::DistrustSessionOnly => {
            Ok(())
        }
        ProjectTrustChoiceKind::Distrust => store.set(&trust_path, false),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProjectTrustChoiceKind {
    Trust,
    TrustParent,
    TrustSessionOnly,
    Distrust,
    DistrustSessionOnly,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ProjectTrustChoice {
    kind: ProjectTrustChoiceKind,
    trusted: bool,
}

fn prompt_project_trust(cwd: &Path) -> io::Result<ProjectTrustChoice> {
    let cwd = canonical_project_path(cwd);
    let choices = project_trust_choices(&cwd);

    eprintln!("Trust project folder?");
    eprintln!("{}", display_path(&cwd));
    eprintln!(
        "This allows the agent to load executable and model-visible project resources (settings, hooks, MCP servers, skills, and custom agents)."
    );
    for (index, (label, _choice)) in choices.iter().enumerate() {
        eprintln!("  {}. {label}", index + 1);
    }
    eprint!("Select an option: ");
    io::stderr().flush()?;

    let mut answer = String::new();
    io::stdin().read_line(&mut answer)?;
    let selected = answer
        .trim()
        .parse::<usize>()
        .ok()
        .and_then(|index| index.checked_sub(1))
        .and_then(|index| choices.get(index))
        .map(|(_label, choice)| choice.clone());

    Ok(selected.unwrap_or(ProjectTrustChoice {
        kind: ProjectTrustChoiceKind::DistrustSessionOnly,
        trusted: false,
    }))
}

fn project_trust_choices(cwd: &Path) -> Vec<(String, ProjectTrustChoice)> {
    let parent = cwd.parent().map(Path::to_path_buf);
    let mut choices = vec![(
        "Trust this folder".to_string(),
        ProjectTrustChoice {
            kind: ProjectTrustChoiceKind::Trust,
            trusted: true,
        },
    )];
    if let Some(parent) = &parent {
        choices.push((
            format!("Trust parent folder ({})", display_path(parent)),
            ProjectTrustChoice {
                kind: ProjectTrustChoiceKind::TrustParent,
                trusted: true,
            },
        ));
    }
    choices.push((
        "Trust this session only".to_string(),
        ProjectTrustChoice {
            kind: ProjectTrustChoiceKind::TrustSessionOnly,
            trusted: true,
        },
    ));
    choices.push((
        "Do not trust".to_string(),
        ProjectTrustChoice {
            kind: ProjectTrustChoiceKind::Distrust,
            trusted: false,
        },
    ));
    choices.push((
        "Do not trust this session only".to_string(),
        ProjectTrustChoice {
            kind: ProjectTrustChoiceKind::DistrustSessionOnly,
            trusted: false,
        },
    ));
    choices
}

// Display only: storage and lookups keep the canonical (verbatim) path.
fn display_path(path: &Path) -> String {
    mimir_memory::without_verbatim_prefix(path.to_path_buf())
        .display()
        .to_string()
}

fn read_trust_file(path: &Path) -> io::Result<BTreeMap<String, bool>> {
    let contents = match fs::read_to_string(path) {
        Ok(contents) => contents,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        Err(error) => return Err(error),
    };

    let parsed =
        serde_json::from_str::<BTreeMap<String, Option<bool>>>(&contents).map_err(|error| {
            io::Error::other(format!(
                "failed to parse {} as path trust map: {error}",
                path.display()
            ))
        })?;
    Ok(parsed
        .into_iter()
        .filter_map(|(path, trusted)| trusted.map(|trusted| (path, trusted)))
        .collect())
}

fn write_trust_file(path: &Path, data: &BTreeMap<String, bool>) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut json = serde_json::to_vec_pretty(data).map_err(io::Error::other)?;
    json.push(b'\n');
    fs::write(path, json)
}

fn trust_key(path: &Path) -> String {
    path.display().to_string().replace('\\', "/")
}

fn canonical_project_path(path: &Path) -> PathBuf {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    fs::canonicalize(&absolute).unwrap_or(absolute)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_path_leaves_posix_paths_alone() {
        assert_eq!(
            display_path(Path::new("/home/u/project")),
            "/home/u/project"
        );
    }

    #[cfg(windows)]
    #[test]
    fn display_path_drops_windows_verbatim_prefix() {
        assert_eq!(display_path(Path::new(r"\\?\C:\a\b")), r"C:\a\b");
        assert_eq!(display_path(Path::new(r"\\?\UNC\s\sh\x")), r"\\s\sh\x");
    }

    #[cfg(windows)]
    #[test]
    fn trust_parent_choice_names_plain_windows_path() {
        let choices = project_trust_choices(Path::new(r"\\?\C:\a\b"));
        assert_eq!(choices[1].0, r"Trust parent folder (C:\a)");
    }
}
