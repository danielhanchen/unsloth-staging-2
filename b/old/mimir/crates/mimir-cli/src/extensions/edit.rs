// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{ExtensionScope, ExtensionTab, ExtensionTarget, plugins::PluginEdit};
use crate::{
    config::{ConfigStore, DocumentSnapshot, HookEdit, JsonEntry, SkillPolicyDocument},
    runtime::RuntimeHost,
    skills::file::SkillFile,
    trust::ProjectResource,
};
use std::path::Path;

#[derive(Clone, Debug)]
pub(crate) enum ExtensionEdit {
    Hook(HookEdit),
    Plugin(PluginEdit),
    Mcp(crate::mcp::McpEdit),
    CreateMcp(ExtensionScope),
    Skill(SkillFile),
    InstallPlugin,
    RemovePlugin(String),
}

impl ExtensionEdit {
    pub(crate) fn existing(
        target: &ExtensionTarget,
        scope: ExtensionScope,
        store: &ConfigStore,
        cwd: &Path,
        trusted: bool,
    ) -> Result<Self, String> {
        match target {
            ExtensionTarget::Hook { edit } => edit
                .clone()
                .map(Self::Hook)
                .ok_or("hook is read-only".into()),
            ExtensionTarget::Plugin { id, runtime } => {
                if *runtime && scope == ExtensionScope::Workspace {
                    return Err("runtime plugin policy is global only".into());
                }
                let document = DocumentSnapshot::read(&settings_path(store, cwd, scope, trusted)?)
                    .map_err(|error| error.to_string())?;
                Ok(Self::Plugin(PluginEdit(JsonEntry::new(
                    document,
                    "plugins",
                    id.clone(),
                ))))
            }
            ExtensionTarget::Mcp { edit, .. } => edit
                .clone()
                .map(Self::Mcp)
                .ok_or("server is read-only".into()),
            ExtensionTarget::Skill {
                path: Some(path), ..
            } => SkillFile::open(path, cwd, trusted)
                .map(Self::Skill)
                .map_err(|error| error.to_string()),
            _ => Err("this contribution is read-only".into()),
        }
    }

    pub(crate) fn new(
        tab: ExtensionTab,
        scope: ExtensionScope,
        store: &ConfigStore,
        cwd: &Path,
        trusted: bool,
    ) -> Result<Self, String> {
        if tab == ExtensionTab::Plugins {
            return Ok(Self::InstallPlugin);
        }
        require_scope(scope, trusted)?;
        match tab {
            ExtensionTab::Hooks => {
                let path = if scope == ExtensionScope::Global {
                    store.hooks_path()
                } else {
                    ProjectResource::Hooks.path(cwd)
                };
                HookEdit::new(store, cwd, trusted, &path, "PreToolUse", None).map(Self::Hook)
            }
            ExtensionTab::Skills => {
                Err("add a skill as <skills root>/<name>/SKILL.md, then refresh".into())
            }
            ExtensionTab::Mcp => Ok(Self::CreateMcp(scope)),
            ExtensionTab::Plugins => unreachable!(),
        }
    }

    pub(crate) fn text(&self) -> String {
        match self {
            Self::CreateMcp(_) => serde_json::to_string_pretty(&serde_json::json!({"name":"new-server","definition":{"command":"server-command","args":[],"enabled":true}})).expect("JSON serializes"),
            Self::Hook(edit) => edit.text(), Self::Plugin(edit) => edit.text(), Self::Mcp(edit) => edit.json(),
            Self::Skill(edit) => edit.content().into(),
            Self::InstallPlugin | Self::RemovePlugin(_) => String::new(),
        }
    }

    pub(crate) const fn help(&self) -> &'static str {
        match self {
            Self::RemovePlugin(_) => {
                "Remove package bytes globally. Configuration and private state are preserved; live mounts remain until Apply."
            }
            Self::Hook(_) => "Edit event and definition JSON. Save does not reload running hooks.",
            Self::Plugin(_) => {
                "Policy JSON: enabled, config, usage (global/current_session/denied), memoryLimitMiB, activationTimeoutSecs."
            }
            Self::Mcp(_) => "Edit source JSON. Removing an override may expose inherited settings.",
            Self::CreateMcp(_) => {
                "JSON: name and definition; creates a source definition or an inherited-name override."
            }
            Self::Skill(_) => {
                "Edit SKILL.md; references are preserved. Bundled and plugin skill bodies are read-only."
            }
            Self::InstallPlugin => {
                "Local package directory, HTTPS .tgz, or npm:name[@version]. Package installation is global."
            }
        }
    }

    pub(crate) async fn save(
        &self,
        runtime: &RuntimeHost,
        cwd: &Path,
        trusted: bool,
        text: &str,
    ) -> Result<(), String> {
        match self {
            Self::RemovePlugin(_) => Err("use confirmed removal, not Save".into()),
            Self::CreateMcp(scope) => {
                require_scope(*scope, trusted)?;
                let value: serde_json::Value =
                    serde_json::from_str(text).map_err(|_| "invalid MCP creation JSON")?;
                let inventory =
                    crate::mcp::inventory::load(runtime.config_store().agent_dir(), cwd, trusted);
                let edit = inventory.begin_add(
                    if *scope == ExtensionScope::Global {
                        crate::mcp::inventory::McpConfigScope::Global
                    } else {
                        crate::mcp::inventory::McpConfigScope::Workspace
                    },
                    value["name"].as_str().ok_or("name required")?,
                    trusted,
                )?;
                edit.save(&value["definition"].to_string(), trusted)
                    .map(|_| ())
            }
            Self::Hook(edit) => {
                ensure_skill_trust(edit.path(), cwd, trusted)?;
                edit.save(text)
            }
            Self::Plugin(edit) => edit.save(runtime.config_store(), cwd, trusted, text),
            Self::Mcp(edit) => edit.save(text, trusted).map(|_| ()),
            Self::Skill(edit) => {
                ensure_skill_trust(edit.path(), cwd, trusted)?;
                edit.edit(text).map_err(|error| error.to_string())
            }
            Self::InstallPlugin => super::plugins::install(runtime, text.trim(), None)
                .await
                .map(|_| ())
                .map_err(|error| error.to_string()),
        }
    }

    pub(crate) fn remove(&self, trusted: bool, cwd: &Path) -> Result<(), String> {
        match self {
            Self::Hook(edit) => {
                ensure_skill_trust(edit.path(), cwd, trusted)?;
                edit.remove()
            }
            Self::Mcp(edit) => edit.remove(trusted).map(|_| ()),
            Self::Skill(edit) => {
                ensure_skill_trust(edit.path(), cwd, trusted)?;
                edit.remove().map_err(|error| error.to_string())
            }
            _ => Err("this draft cannot be removed".into()),
        }
    }
}

pub(crate) fn set_enabled(
    target: &ExtensionTarget,
    scope: ExtensionScope,
    store: &ConfigStore,
    cwd: &Path,
    trusted: bool,
    enabled: bool,
) -> Result<(), String> {
    match target {
        ExtensionTarget::Hook { edit: Some(edit) } => {
            ensure_skill_trust(edit.path(), cwd, trusted)?;
            edit.set_enabled(enabled)
        }
        ExtensionTarget::Mcp {
            edit: Some(edit), ..
        } => edit.set_enabled(enabled, trusted).map(|_| ()),
        ExtensionTarget::Plugin { .. } => {
            let ExtensionEdit::Plugin(edit) =
                ExtensionEdit::existing(target, scope, store, cwd, trusted)?
            else {
                unreachable!()
            };
            edit.set_enabled(store, cwd, trusted, enabled)
        }
        ExtensionTarget::Skill { name, .. } => {
            SkillPolicyDocument::read(&settings_path(store, cwd, scope, trusted)?)
                .and_then(|document| document.set_enabled(name, enabled))
                .map(|_| ())
                .map_err(|error| error.to_string())
        }
        _ => Err("this entry cannot be toggled".into()),
    }
}

fn require_scope(scope: ExtensionScope, trusted: bool) -> Result<(), String> {
    if scope == ExtensionScope::Effective {
        return Err("select Global or Workspace before adding an entry".into());
    }
    if scope == ExtensionScope::Workspace && !trusted {
        return Err("workspace is not trusted".into());
    }
    Ok(())
}
fn settings_path(
    store: &ConfigStore,
    cwd: &Path,
    scope: ExtensionScope,
    trusted: bool,
) -> Result<std::path::PathBuf, String> {
    if scope == ExtensionScope::Workspace {
        require_scope(scope, trusted)?;
        Ok(ProjectResource::Settings.path(cwd))
    } else {
        Ok(store.settings_path())
    }
}
fn ensure_skill_trust(path: &Path, cwd: &Path, trusted: bool) -> Result<(), String> {
    if !trusted && super::inventory::scope(path, cwd) == ExtensionScope::Workspace {
        Err("workspace is not trusted".into())
    } else {
        Ok(())
    }
}
