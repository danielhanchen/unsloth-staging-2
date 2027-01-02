// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::path::{Path, PathBuf};

use super::{
    ExtensionDetail, ExtensionEntry, ExtensionInventory, ExtensionScope, ExtensionTab,
    ExtensionTarget,
};
use crate::{config::ConfigStore, runtime::ConfiguredHooksSnapshot};
use mimir_tools::prompt_context::PromptContextSnapshot;

pub(crate) struct SkillSnapshot {
    pub inventory: PromptContextSnapshot,
    pub applied: PromptContextSnapshot,
    pub pending: std::collections::HashSet<String>,
}

impl ExtensionInventory {
    pub(crate) fn hooks(
        &mut self,
        store: &ConfigStore,
        cwd: &Path,
        trusted: bool,
        snapshot: Option<&ConfiguredHooksSnapshot>,
    ) {
        let catalog = store.hook_catalog(cwd, trusted);
        for hook in &catalog.entries {
            let name = hook.definition["name"]
                .as_str()
                .filter(|name| !name.is_empty())
                .unwrap_or("Unnamed hook")
                .to_string();
            let edit = crate::config::HookEdit::existing(store, cwd, trusted, hook).ok();
            let enabled = hook
                .definition
                .get("enabled")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(true);
            let status = if !hook.trusted {
                "untrusted"
            } else if hook.error.is_some() {
                "invalid"
            } else if let Some(snapshot) = snapshot {
                let applied = snapshot.applied.iter().find(|applied| {
                    applied.path == hook.path
                        && applied.event == hook.event
                        && applied.index == hook.index
                });
                if snapshot.retiring {
                    "retiring"
                } else if applied.is_none_or(|applied| applied.definition != hook.definition) {
                    "pending apply"
                } else if enabled {
                    "applied"
                } else {
                    "disabled"
                }
            } else if enabled {
                "configured"
            } else {
                "disabled"
            };
            let mut details = vec![
                ExtensionDetail::Path("Path", hook.path.clone()),
                ExtensionDetail::Field("Event", hook.event.clone()),
            ];
            details.extend(hook.error.iter().cloned().map(ExtensionDetail::Issue));
            self.entries.push(ExtensionEntry {
                id: format!("hook:{}:{}:{}", hook.path.display(), hook.event, hook.index),
                tab: ExtensionTab::Hooks,
                scope: scope(&hook.path, cwd),
                name,
                description: hook.event.clone(),
                status: status.into(),
                details,
                enabled,
                editable: edit.is_some(),
                target: ExtensionTarget::Hook { edit },
            });
        }
        if let Some(snapshot) = snapshot {
            for hook in &snapshot.applied {
                if catalog.entries.iter().any(|entry| {
                    entry.path == hook.path
                        && entry.event == hook.event
                        && entry.index == hook.index
                }) {
                    continue;
                }
                self.entries.push(ExtensionEntry {
                    id: format!("hook:{}:{}:{}", hook.path.display(), hook.event, hook.index),
                    tab: ExtensionTab::Hooks,
                    scope: ExtensionScope::Effective,
                    name: "Removed hook".into(),
                    description: hook.event.clone(),
                    status: "pending removal".into(),
                    details: vec![
                        ExtensionDetail::Path("Path", hook.path.clone()),
                        ExtensionDetail::Field("Event", hook.event.clone()),
                    ],
                    target: ExtensionTarget::Diagnostic,
                    enabled: true,
                    editable: false,
                });
            }
        }
        for warning in catalog.warnings {
            self.diagnostic(ExtensionTab::Hooks, warning);
        }
    }

    pub(crate) fn skills(
        &mut self,
        store: &ConfigStore,
        cwd: &Path,
        trusted: bool,
        snapshot: Option<&SkillSnapshot>,
    ) {
        let policy = store.load_skill_policy(cwd, trusted);
        for warning in policy.warnings {
            self.diagnostic(ExtensionTab::Skills, warning);
        }
        // For untrusted projects, only discovery without the project determines the executable winners.
        let catalog = mimir_tools::skills::discovery::discover_catalog(Some(cwd));
        let effective = (!trusted).then(|| mimir_tools::skills::discovery::discover_catalog(None));
        for (skill, selected) in catalog.definitions() {
            let path = skill.meta.path.as_ref().map(PathBuf::from);
            let project = path
                .as_deref()
                .is_some_and(|path| scope(path, cwd) == ExtensionScope::Workspace);
            let selected = effective.as_ref().map_or(selected, |catalog| {
                catalog.skills().iter().any(|candidate| {
                    candidate.meta.path == skill.meta.path && candidate.meta.name == skill.meta.name
                })
            });
            let enabled = policy.policy.is_enabled(&skill.meta.name);
            let current = snapshot.and_then(|snapshot| {
                snapshot
                    .inventory
                    .find_skill(&skill.meta.name, path.as_deref())
            });
            let applied = current.as_ref().is_some_and(|current| {
                snapshot.is_some_and(|snapshot| {
                    snapshot
                        .applied
                        .skills()
                        .any(|applied| applied.generation() == current.generation())
                })
            });
            let pending = snapshot.is_some_and(|snapshot| {
                snapshot
                    .pending
                    .contains(&skill.meta.name.to_ascii_lowercase())
                    || current.as_ref().is_none_or(|current| {
                        enabled != applied || skill.meta.description != current.description()
                    })
            });
            let status = if project && !trusted {
                "untrusted"
            } else if !selected {
                "shadowed"
            } else if pending {
                "pending apply"
            } else if !enabled {
                "disabled"
            } else if skill.meta.bundled {
                "bundled"
            } else {
                "available"
            };
            let details = vec![path.clone().map_or_else(
                || ExtensionDetail::Field("Source", "bundled with Mimir".into()),
                |path| ExtensionDetail::Path("Path", path),
            )];
            self.entries.push(ExtensionEntry {
                id: format!(
                    "skill:{}:{}",
                    skill.meta.name,
                    skill.meta.path.as_deref().unwrap_or("bundled")
                ),
                tab: ExtensionTab::Skills,
                scope: path
                    .as_deref()
                    .map_or(ExtensionScope::Global, |path| scope(path, cwd)),
                name: skill.meta.name.clone(),
                description: skill.meta.description.clone(),
                status: status.into(),
                details,
                target: ExtensionTarget::Skill {
                    name: skill.meta.name.clone(),
                    path,
                },
                enabled,
                editable: !skill.meta.bundled && (!project || trusted),
            });
        }
        if let Some(snapshot) = snapshot {
            self.retained_skills(snapshot, &catalog, &policy.policy);
        }
        for warning in catalog.warnings() {
            self.diagnostic(ExtensionTab::Skills, warning.to_string());
        }
    }

    fn retained_skills(
        &mut self,
        snapshot: &SkillSnapshot,
        catalog: &mimir_tools::skills::discovery::SkillCatalog,
        policy: &mimir_tools::prompt_context::SkillPolicy,
    ) {
        for skill in snapshot.inventory.skills() {
            let enabled = snapshot
                .applied
                .skills()
                .any(|current| current.generation() == skill.generation());
            if skill.owner().is_guest() {
                self.entries.push(ExtensionEntry {
                    id: format!("skill:plugin:{}", skill.name()),
                    tab: ExtensionTab::Skills,
                    scope: ExtensionScope::Global,
                    name: skill.short_name().into(),
                    description: skill.description().into(),
                    status: if enabled != policy.is_enabled(skill.name()) {
                        "pending apply"
                    } else if enabled {
                        "available"
                    } else {
                        "disabled"
                    }
                    .into(),
                    details: vec![skill_source(&skill)],
                    target: ExtensionTarget::Skill {
                        name: skill.name().into(),
                        path: None,
                    },
                    enabled: policy.is_enabled(skill.name()),
                    editable: false,
                });
            } else if !catalog.definitions().any(|(source, _)| {
                source.meta.name.eq_ignore_ascii_case(skill.name())
                    && source.meta.path.as_deref() == skill.source_path()
            }) {
                self.entries.push(ExtensionEntry {
                    id: format!("skill:retained:{:?}", skill.generation()),
                    tab: ExtensionTab::Skills,
                    scope: ExtensionScope::Effective,
                    name: skill.short_name().into(),
                    description: skill.description().into(),
                    status: "pending removal".into(),
                    details: vec![skill_source(&skill)],
                    target: ExtensionTarget::Diagnostic,
                    enabled,
                    editable: false,
                });
            }
        }
    }

    pub(crate) fn diagnostic(&mut self, tab: ExtensionTab, message: String) {
        let id = format!("diagnostic:{tab:?}:{message}");
        if self.entries.iter().any(|entry| entry.id == id) {
            return;
        }
        let (title, rest) = first_clause(&message);
        self.entries.push(ExtensionEntry {
            id,
            tab,
            scope: ExtensionScope::Effective,
            name: title.into(),
            description: rest.into(),
            status: "warning".into(),
            details: vec![ExtensionDetail::Issue(message)],
            target: ExtensionTarget::Diagnostic,
            enabled: false,
            editable: false,
        });
    }
}

fn first_clause(message: &str) -> (&str, &str) {
    [": ", "; ", ". "]
        .into_iter()
        .filter_map(|separator| {
            message
                .find(separator)
                .filter(|index| *index > 0)
                .map(|index| (index, separator.len()))
        })
        .min()
        .map_or((message.trim(), ""), |(index, length)| {
            (message[..index].trim(), message[index + length..].trim())
        })
}

fn skill_source(skill: &mimir_tools::prompt_context::PinnedSkill) -> ExtensionDetail {
    if let Some(path) = skill.source_path() {
        ExtensionDetail::Path("Path", PathBuf::from(path))
    } else if let Some(plugin) = skill.owner().guest_qualifier() {
        ExtensionDetail::Field("Source", format!("plugin {plugin}"))
    } else if skill.bundled() {
        ExtensionDetail::Field("Source", "bundled with Mimir".into())
    } else {
        ExtensionDetail::Field("Source", "registered by Mimir".into())
    }
}

pub(super) fn scope(path: &Path, cwd: &Path) -> ExtensionScope {
    if path.starts_with(cwd.join(".mimir"))
        || path.starts_with(cwd.join(".agents"))
        || path == cwd.join(".mcp.json")
    {
        ExtensionScope::Workspace
    } else {
        ExtensionScope::Global
    }
}
