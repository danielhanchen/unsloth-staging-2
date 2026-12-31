// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::path::{Path, PathBuf};

use mimir_hooks::{CommandFile, CommandPoint, CommandProcess};
use serde_json::Value;

use super::{ConfigStore, json_io::read_optional_json};
use crate::trust::ProjectResource;

#[derive(Clone, Debug)]
pub(crate) struct HookEntry {
    pub path: PathBuf,
    pub event: String,
    pub index: usize,
    pub definition: Value,
    pub trusted: bool,
    pub error: Option<String>,
    process: Option<CommandProcess>,
}

#[derive(Default)]
pub(crate) struct HookCatalog {
    pub entries: Vec<HookEntry>,
    pub warnings: Vec<String>,
    /// A trusted source failed parsing or command validation; trust warnings alone do not set this.
    pub(crate) invalid: bool,
}

impl HookCatalog {
    pub(crate) fn processes(&self) -> Vec<CommandProcess> {
        self.entries
            .iter()
            .filter(|entry| entry.trusted)
            .filter_map(|entry| entry.process.clone())
            .collect()
    }
}

impl ConfigStore {
    pub fn hooks_path(&self) -> PathBuf {
        self.agent_dir.join("hooks.json")
    }

    pub(crate) fn hook_catalog(&self, cwd: &Path, project_trusted: bool) -> HookCatalog {
        let mut catalog = HookCatalog::default();
        load_hooks_file(&self.hooks_path(), true, &mut catalog);
        let project_path = ProjectResource::Hooks.path(cwd);
        load_hooks_file(&project_path, project_trusted, &mut catalog);
        if !project_trusted && project_path.exists() {
            catalog.warnings.push(format!(
                "Skipping project hooks {} because the project is not trusted",
                project_path.display()
            ));
        }
        catalog
    }
}

#[cfg(test)]
pub(super) fn project_hooks_path(cwd: &Path) -> PathBuf {
    ProjectResource::Hooks.path(cwd)
}

fn load_hooks_file(path: &Path, trusted: bool, catalog: &mut HookCatalog) {
    let warnings_before = catalog.warnings.len();
    let Some(value) = read_optional_json(path, &mut catalog.warnings) else {
        catalog.invalid |= trusted && catalog.warnings.len() != warnings_before;
        return;
    };
    // An invalid file never contributes a partially accepted policy.
    let file = match serde_json::from_value::<CommandFile>(value.clone()) {
        Ok(file) => file,
        Err(error) => {
            catalog.invalid |= trusted;
            catalog
                .warnings
                .push(format!("Ignoring hooks file {}: {error}", path.display()));
            return;
        }
    };
    for (point, definitions) in file.hooks {
        let event = value["hooks"]
            .as_object()
            .and_then(|events| {
                events.keys().find(|key| {
                    serde_json::from_value::<CommandPoint>(Value::String((*key).clone())).ok()
                        == Some(point)
                })
            })
            .cloned()
            .unwrap_or_else(|| point.to_string());
        for (index, definition) in definitions.into_iter().enumerate() {
            let raw = value["hooks"][&event][index].clone();
            let result = CommandProcess::from_definition_with_source(
                point,
                definition,
                Some(path.display().to_string()),
            );
            let (process, error) = if let Ok(process) = result {
                (
                    raw.get("enabled")
                        .and_then(Value::as_bool)
                        .unwrap_or(true)
                        .then_some(process),
                    None,
                )
            } else {
                catalog.invalid |= trusted;
                let error = "invalid hook command, matcher or timeout".to_string();
                catalog
                    .warnings
                    .push(format!("{}: {error}", path.display()));
                (None, Some(error))
            };
            catalog.entries.push(HookEntry {
                path: path.to_path_buf(),
                event: event.clone(),
                index,
                definition: raw,
                trusted,
                error,
                process,
            });
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct HookEdit {
    /// As the project or agent folder spells it: trust is decided by the folder it starts with.
    path: PathBuf,
    document: super::DocumentSnapshot,
    event: String,
    index: Option<usize>,
}

impl HookEdit {
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn existing(
        store: &ConfigStore,
        cwd: &Path,
        trusted: bool,
        entry: &HookEntry,
    ) -> Result<Self, String> {
        let edit = Self::new(
            store,
            cwd,
            trusted,
            &entry.path,
            &entry.event,
            Some(entry.index),
        )?;
        if edit.document.value()["hooks"][&entry.event][entry.index] != entry.definition {
            return Err("hook changed since inventory was loaded; refresh before editing".into());
        }
        Ok(edit)
    }

    pub(crate) fn new(
        store: &ConfigStore,
        cwd: &Path,
        trusted: bool,
        path: &Path,
        event: &str,
        index: Option<usize>,
    ) -> Result<Self, String> {
        let document = super::DocumentSnapshot::read(path).map_err(|error| error.to_string())?;
        let is_at = |path: &Path| document.is_at(path).map_err(|error| error.to_string());
        let known =
            is_at(&store.hooks_path())? || (trusted && is_at(&ProjectResource::Hooks.path(cwd))?);
        if !known {
            return Err("hook target is not a trusted configuration source".into());
        }
        Ok(Self {
            path: path.to_path_buf(),
            document,
            event: event.into(),
            index,
        })
    }

    pub(crate) fn text(&self) -> String {
        let definition = self.index.map_or_else(|| serde_json::json!({"name":"new-hook","command":"echo ok","enabled":true,"timeoutSeconds":30}), |index| self.document.value()["hooks"][&self.event][index].clone());
        serde_json::to_string_pretty(
            &serde_json::json!({"event":self.event, "definition":definition}),
        )
        .expect("JSON value serializes")
    }

    pub(crate) fn save(&self, text: &str) -> Result<(), String> {
        let value: Value =
            serde_json::from_str(text).map_err(|_| "invalid hook JSON".to_string())?;
        let event = value["event"].as_str().ok_or("event is required")?;
        let point: CommandPoint = serde_json::from_value(Value::String(event.into()))
            .map_err(|_| "unknown hook event".to_string())?;
        let definition: mimir_hooks::CommandDefinition =
            serde_json::from_value(value["definition"].clone())
                .map_err(|_| "invalid hook definition".to_string())?;
        CommandProcess::from_definition_with_source(point, definition, None)
            .map_err(|_| "invalid command, matcher or timeout".to_string())?;
        self.change(Some((event, value["definition"].clone())))
    }

    pub(crate) fn set_enabled(&self, enabled: bool) -> Result<(), String> {
        let index = self.index.ok_or("save the hook before toggling it")?;
        let mut value = self.document.value()["hooks"][&self.event][index].clone();
        value
            .as_object_mut()
            .ok_or("hook must be an object")?
            .insert("enabled".into(), Value::Bool(enabled));
        self.change(Some((&self.event, value)))
    }

    pub(crate) fn remove(&self) -> Result<(), String> {
        self.change(None)
    }

    fn change(&self, replacement: Option<(&str, Value)>) -> Result<(), String> {
        self.document
            .update(|root| {
                let hooks = root
                    .entry("hooks")
                    .or_insert_with(|| serde_json::json!({}))
                    .as_object_mut()
                    .ok_or_else(|| std::io::Error::other("hooks must be an object"))?;
                if let Some(index) = self.index {
                    let definitions = hooks
                        .get_mut(&self.event)
                        .and_then(Value::as_array_mut)
                        .ok_or_else(|| std::io::Error::other("hook event disappeared"))?;
                    if index >= definitions.len() {
                        return Err(std::io::Error::other("hook disappeared"));
                    }
                    if let Some((event, value)) = &replacement
                        && *event == self.event
                    {
                        definitions[index] = value.clone();
                        return Ok(());
                    }
                    definitions.remove(index);
                }
                if let Some((event, value)) = replacement {
                    hooks
                        .entry(event)
                        .or_insert_with(|| serde_json::json!([]))
                        .as_array_mut()
                        .ok_or_else(|| std::io::Error::other("hook event must be an array"))?
                        .push(value);
                }
                Ok(())
            })
            .map_err(|error| error.to_string())?;
        Ok(())
    }
}
