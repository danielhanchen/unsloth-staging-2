// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{io, path::Path};

use mimir_tools::prompt_context::SkillPolicy;
use serde_json::Value;

use super::{ConfigStore, DocumentSnapshot, JsonEntry};
use crate::trust::ProjectResource;

#[derive(Clone, Debug)]
pub(crate) struct SkillPolicyEntry {
    pub name: String,
    pub enabled: Option<bool>,
    pub diagnostic: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct SkillPolicyDocument {
    pub document: DocumentSnapshot,
    pub entries: Vec<SkillPolicyEntry>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct SkillPolicyCatalog {
    pub policy: SkillPolicy,
    /// Global first, then trusted workspace.
    pub documents: Vec<SkillPolicyDocument>,
    pub warnings: Vec<String>,
}

impl ConfigStore {
    pub(crate) fn load_skill_policy(
        &self,
        cwd: &Path,
        include_project: bool,
    ) -> SkillPolicyCatalog {
        let mut catalog = SkillPolicyCatalog::default();
        let mut paths = vec![self.settings_path()];
        if include_project {
            paths.push(ProjectResource::Settings.path(cwd));
        }
        for path in paths {
            match SkillPolicyDocument::read(&path) {
                Ok(document) => {
                    catalog
                        .warnings
                        .extend(document.entries.iter().filter_map(|entry| {
                            entry.diagnostic.as_ref().map(|message| {
                                format!("{}: skills.{}: {message}", path.display(), entry.name)
                            })
                        }));
                    catalog.documents.push(document);
                }
                Err(error) => catalog
                    .warnings
                    .push(format!("{}: {error}", path.display())),
            }
        }
        // A false in either scope wins: workspace true never re-enables a global denial.
        catalog.policy = SkillPolicy::from_disabled_names(
            catalog
                .documents
                .iter()
                .flat_map(|document| &document.entries)
                .filter(|entry| entry.enabled == Some(false))
                .map(|entry| entry.name.as_str()),
        );
        catalog
    }
}

impl SkillPolicyDocument {
    pub(crate) fn read(path: &Path) -> io::Result<Self> {
        let document = DocumentSnapshot::read(path)?;
        let mut entries = Vec::new();
        if let Some(value) = document.value().get("skills") {
            let skills = value
                .as_object()
                .ok_or_else(|| invalid("skills must be an object"))?;
            for (name, value) in skills {
                let parsed = parse_enabled(name, value);
                entries.push(SkillPolicyEntry {
                    name: name.clone(),
                    enabled: parsed.as_ref().ok().copied(),
                    diagnostic: parsed.err(),
                });
            }
        }
        Ok(Self { document, entries })
    }

    pub(crate) fn set_enabled(&self, name: &str, enabled: bool) -> io::Result<DocumentSnapshot> {
        validate_name(name).map_err(invalid)?;
        let mut aliases = self
            .entries
            .iter()
            .filter(|entry| entry.name.eq_ignore_ascii_case(name));
        let key = match (aliases.next(), aliases.next()) {
            (_, Some(_)) => {
                return Err(invalid(
                    "multiple skill policy keys have the same effective identity",
                ));
            }
            (Some(entry), None) => entry.name.clone(),
            (None, None) => name.to_owned(),
        };
        let entry = JsonEntry::new(self.document.clone(), "skills", key);
        entry
            .write(Some(entry.with_enabled(enabled)?))
            .map(|entry| entry.document().clone())
    }
}

fn parse_enabled(name: &str, value: &Value) -> Result<bool, String> {
    validate_name(name)?;
    let entry = value.as_object().ok_or("skill policy must be an object")?;
    entry.get("enabled").map_or(Ok(true), |value| {
        value
            .as_bool()
            .ok_or_else(|| "enabled must be a boolean".into())
    })
}

fn validate_name(name: &str) -> Result<(), String> {
    let valid_part = |part: &str| {
        !part.is_empty()
            && part.len() <= 128
            && part
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    };
    let mut parts = name.split(':');
    if !parts.next().is_some_and(valid_part)
        || !parts.next().is_none_or(valid_part)
        || parts.next().is_some()
    {
        return Err("invalid effective skill name".into());
    }
    Ok(())
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}
