// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{LoadedSkill, SkillMeta, bundled};
use serde::Deserialize;
use std::{
    collections::HashSet,
    ffi::OsString,
    fmt,
    path::{Path, PathBuf},
};

pub const MAX_SKILL_NAME_LEN: usize = 64;
pub const MAX_SKILL_DESCRIPTION_LEN: usize = 1024;

pub const PROJECT_MIMIR_SKILLS_DIR: &str = ".mimir/skills";
pub const PROJECT_AGENTS_SKILLS_DIR: &str = ".agents/skills";
const PROJECT_SKILL_DIRS: &[&str] = &[PROJECT_MIMIR_SKILLS_DIR, PROJECT_AGENTS_SKILLS_DIR];
const GLOBAL_SKILL_DIRS: &[&str] = &[".mimir/skills", ".agents/skills"];
const SKILL_FILE_NAME: &str = "SKILL.md";

/// Optional extra skill root with the `<name>/SKILL.md` layout.
pub const MIMIR_SKILLS_DIR_ENV: &str = "MIMIR_SKILLS_DIR";

#[must_use]
pub fn extra_skill_root() -> Option<PathBuf> {
    parse_extra_skill_root(std::env::var_os(MIMIR_SKILLS_DIR_ENV))
}

fn parse_extra_skill_root(value: Option<OsString>) -> Option<PathBuf> {
    value.filter(|value| !value.is_empty()).map(PathBuf::from)
}

#[derive(Debug, Clone, Default)]
pub struct SkillCatalog {
    skills: Vec<LoadedSkill>,
    shadowed: Vec<LoadedSkill>,
    warnings: Vec<SkillWarning>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillWarning {
    pub path: Option<PathBuf>,
    pub message: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SkillRootKind {
    Project,
    Extra,
    Global,
}

#[derive(Debug, Clone)]
struct SkillRoot {
    path: PathBuf,
    kind: SkillRootKind,
}

#[derive(Debug, Deserialize)]
struct DiskSkillFrontmatter {
    name: String,
    description: String,
    #[serde(default, rename = "disable-model-invocation")]
    disable_model_invocation: bool,
    #[serde(flatten)]
    _unused: serde_yaml::Mapping,
}

impl SkillCatalog {
    /// All valid definitions, including lower-precedence duplicates for management.
    pub fn definitions(&self) -> impl Iterator<Item = (&LoadedSkill, bool)> {
        self.skills
            .iter()
            .map(|skill| (skill, true))
            .chain(self.shadowed.iter().map(|skill| (skill, false)))
    }

    /// In precedence order.
    #[must_use]
    pub fn skills(&self) -> &[LoadedSkill] {
        &self.skills
    }

    #[must_use]
    pub fn warnings(&self) -> &[SkillWarning] {
        &self.warnings
    }

    #[must_use]
    pub fn find(&self, name: &str) -> Option<&LoadedSkill> {
        self.skills
            .iter()
            .find(|skill| skill.meta.name.eq_ignore_ascii_case(name))
    }
}

impl SkillWarning {
    fn new(path: Option<PathBuf>, message: impl Into<String>) -> Self {
        Self {
            path,
            message: message.into(),
        }
    }
}

impl fmt::Display for SkillWarning {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.path {
            Some(path) => write!(formatter, "{}: {}", path.display(), self.message),
            None => formatter.write_str(&self.message),
        }
    }
}

/// Pass `None` for `project_root` when project skills are not trusted.
#[must_use]
pub fn discover_catalog(project_root: Option<&Path>) -> SkillCatalog {
    discover_catalog_from(project_root, extra_skill_root().as_deref())
}

fn discover_catalog_from(project_root: Option<&Path>, extra_root: Option<&Path>) -> SkillCatalog {
    discover_sources(
        build_skill_roots(project_root, extra_root),
        crate::host_config::path(),
    )
}

fn discover_sources(roots: Vec<SkillRoot>, config: Option<PathBuf>) -> SkillCatalog {
    let host = config.map(|path| {
        crate::host_config::agent_skill_directories(&path)
            .map_err(|message| SkillWarning::new(Some(path), message))
    });
    let mut catalog = SkillCatalog::default();
    let managed = match host.transpose() {
        Ok(value) => value.flatten(),
        Err(warning) => {
            catalog.warnings.push(warning);
            Some(Vec::new())
        }
    };
    let mut seen_names = HashSet::new();

    for skill in bundled::BUNDLED_SKILLS {
        seen_names.insert(skill.name.to_lowercase());
        catalog.skills.push(bundled::load_bundled(skill));
    }

    for root in roots {
        if root.kind == SkillRootKind::Global
            && root.path.ends_with(".agents/skills")
            && let Some(directories) = &managed
        {
            scan_directories(
                directories
                    .iter()
                    .filter(|path| path.is_absolute())
                    .cloned(),
                root.kind,
                &mut catalog,
                &mut seen_names,
            );
            continue;
        }
        scan_skill_root(&root, &mut catalog, &mut seen_names);
    }

    catalog
}

fn build_skill_roots(project_root: Option<&Path>, extra_root: Option<&Path>) -> Vec<SkillRoot> {
    let mut roots = Vec::new();
    if let Some(project_root) = project_root {
        roots.extend(PROJECT_SKILL_DIRS.iter().map(|dir| SkillRoot {
            path: project_root.join(dir),
            kind: SkillRootKind::Project,
        }));
    }
    if let Some(extra_root) = extra_root {
        roots.push(SkillRoot {
            path: extra_root.to_path_buf(),
            kind: SkillRootKind::Extra,
        });
    }
    if let Some(home) = dirs::home_dir() {
        roots.extend(GLOBAL_SKILL_DIRS.iter().map(|dir| SkillRoot {
            path: home.join(dir),
            kind: SkillRootKind::Global,
        }));
    }
    roots
}

fn scan_skill_root(root: &SkillRoot, catalog: &mut SkillCatalog, seen_names: &mut HashSet<String>) {
    let Ok(entries) = std::fs::read_dir(&root.path) else {
        return;
    };

    let mut skill_dirs = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect::<Vec<_>>();
    skill_dirs.sort();

    scan_directories(skill_dirs, root.kind, catalog, seen_names);
}

fn scan_directories(
    directories: impl IntoIterator<Item = PathBuf>,
    kind: SkillRootKind,
    catalog: &mut SkillCatalog,
    seen_names: &mut HashSet<String>,
) {
    let mut seen_in_root = HashSet::new();
    for skill_dir in directories {
        let skill_file = skill_dir.join(SKILL_FILE_NAME);
        if !skill_file.is_file() {
            continue;
        }
        let loaded = match load_disk_skill(&skill_file) {
            Ok(loaded) => loaded,
            Err(message) => {
                catalog
                    .warnings
                    .push(SkillWarning::new(Some(skill_file), message));
                continue;
            }
        };

        let normalized_name = loaded.meta.name.to_lowercase();
        if !seen_in_root.insert(normalized_name.clone()) {
            catalog.warnings.push(SkillWarning::new(
                Some(skill_file),
                format!(
                    "duplicate skill `{}` ignored within {} skill root",
                    loaded.meta.name,
                    kind.label()
                ),
            ));
            catalog.shadowed.push(loaded);
            continue;
        }
        if seen_names.contains(&normalized_name) {
            catalog.warnings.push(SkillWarning::new(
                Some(skill_file),
                format!(
                    "duplicate skill `{}` ignored because a higher-precedence skill already exists",
                    loaded.meta.name
                ),
            ));
            catalog.shadowed.push(loaded);
            continue;
        }

        seen_names.insert(normalized_name);
        catalog.skills.push(loaded);
    }
}

fn load_disk_skill(skill_file: &Path) -> Result<LoadedSkill, String> {
    let content = std::fs::read_to_string(skill_file)
        .map_err(|error| format!("failed to read skill: {error}"))?;
    parse_disk_skill(skill_file, &content)
}

/// Applies exactly the discovery rules, without writing the document.
pub fn parse_disk_skill(skill_file: &Path, content: &str) -> Result<LoadedSkill, String> {
    let (frontmatter, body) = parse_skill_doc(content)?;
    validate_skill_doc(&frontmatter, skill_file)?;

    Ok(LoadedSkill {
        meta: SkillMeta {
            name: frontmatter.name,
            description: frontmatter.description,
            path: Some(skill_file.display().to_string()),
            bundled: false,
        },
        listing: if frontmatter.disable_model_invocation {
            crate::prompt_context::SkillListing::Unlisted
        } else {
            crate::prompt_context::SkillListing::Listed
        },
        content: body,
    })
}

fn parse_skill_doc(content: &str) -> Result<(DiskSkillFrontmatter, String), String> {
    let (yaml, body) = mimir_types::markdown::split_frontmatter(content).ok_or_else(|| {
        "SKILL.md must start with a YAML frontmatter block opened and closed by '---' lines"
            .to_string()
    })?;
    let yaml = yaml.trim();
    let body = body.trim_start_matches(['\n', '\r']).to_string();
    let frontmatter = serde_yaml::from_str::<DiskSkillFrontmatter>(yaml)
        .map_err(|error| format!("invalid skill frontmatter: {error}"))?;
    Ok((frontmatter, body))
}

fn validate_skill_doc(frontmatter: &DiskSkillFrontmatter, skill_file: &Path) -> Result<(), String> {
    if !is_kebab_case(&frontmatter.name) {
        return Err(
            "frontmatter `name` must be kebab-case ASCII lowercase, digits, and `-`".to_string(),
        );
    }
    if frontmatter.name.chars().count() > MAX_SKILL_NAME_LEN {
        return Err(format!(
            "frontmatter `name` exceeds {MAX_SKILL_NAME_LEN} characters"
        ));
    }
    if frontmatter.description.trim().is_empty() {
        return Err("frontmatter `description` is required".to_string());
    }
    if frontmatter.description.chars().count() > MAX_SKILL_DESCRIPTION_LEN {
        return Err(format!(
            "frontmatter `description` exceeds {MAX_SKILL_DESCRIPTION_LEN} characters"
        ));
    }
    let Some(parent_name) = skill_file
        .parent()
        .and_then(Path::file_name)
        .and_then(|name| name.to_str())
    else {
        return Err("SKILL.md must live in a named skill directory".to_string());
    };
    if parent_name != frontmatter.name {
        return Err(format!(
            "frontmatter `name` must match parent directory `{parent_name}`"
        ));
    }
    Ok(())
}

fn is_kebab_case(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.is_empty() || bytes.first() == Some(&b'-') || bytes.last() == Some(&b'-') {
        return false;
    }
    let mut previous_hyphen = false;
    for byte in bytes {
        let valid = byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'-';
        if !valid || (previous_hyphen && *byte == b'-') {
            return false;
        }
        previous_hyphen = *byte == b'-';
    }
    true
}

impl SkillRootKind {
    const fn label(self) -> &'static str {
        match self {
            Self::Project => "project",
            Self::Extra => "extra",
            Self::Global => "global",
        }
    }
}
