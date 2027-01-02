// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Untrusted project documents stay visible but are neither expanded nor merged.

use std::{
    collections::BTreeMap,
    fmt,
    path::{Path, PathBuf},
};

use serde_json::{Map, Value};

use super::{ConfigSource, LoadedConfig, MAX_SERVERS, ServerConfig, parse::parse_server};
use crate::trust::ProjectResource;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum McpConfigScope {
    Global,
    Workspace,
}

#[derive(Debug, Clone)]
pub(crate) struct McpConfigDocument {
    pub(crate) path: PathBuf,
    pub(crate) scope: McpConfigScope,
    pub(crate) trusted: bool,
    pub(crate) exists: bool,
    pub(crate) host_managed: bool,
    pub(crate) diagnostics: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum McpConfigState {
    Enabled,
    Disabled,
    Tombstoned,
    Invalid,
    TrustBlocked,
    LimitExceeded,
}

/// `state` is cumulative at this layer, even if a later layer shadows it.
#[derive(Clone)]
pub(crate) struct McpConfigEntry {
    pub(crate) name: String,
    pub(crate) document: usize,
    pub(crate) state: McpConfigState,
    pub(crate) diagnostics: Vec<String>,
    pub(super) raw: Value,
}

impl McpConfigEntry {
    /// Never exposes commands, arguments, endpoints, headers, environment or unknown values.
    pub(crate) fn redacted_definition(&self) -> Value {
        super::redaction::inspect(&self.raw)
    }
}

impl fmt::Debug for McpConfigEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("McpConfigEntry")
            .field("name", &self.name)
            .field("document", &self.document)
            .field("state", &self.state)
            .field("diagnostics", &self.diagnostics)
            .field("definition", &self.redacted_definition())
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone)]
pub(crate) struct McpEffectiveConfig {
    pub(crate) entry: usize,
    pub(crate) state: McpConfigState,
    /// Top-level field to entry index, including null removals.
    pub(crate) field_origins: BTreeMap<String, usize>,
    pub(crate) transport: Option<&'static str>,
}

pub(crate) struct McpConfigInventory {
    pub(crate) documents: Vec<McpConfigDocument>,
    pub(crate) entries: Vec<McpConfigEntry>,
    pub(crate) effective: BTreeMap<String, McpEffectiveConfig>,
    loaded: LoadedConfig,
    /// Private fingerprint; public revision tokens are random UUIDs.
    pub(in crate::mcp) revision: [u8; 32],
}

impl fmt::Debug for McpConfigInventory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("McpConfigInventory")
            .field("documents", &self.documents)
            .field("entries", &self.entries)
            .field("effective", &self.effective)
            .finish_non_exhaustive()
    }
}

impl McpConfigInventory {
    /// Invalid and trust-blocked records never contribute.
    pub(crate) fn contributes(&self, entry: usize) -> bool {
        self.entries
            .get(entry)
            .and_then(|record| self.effective.get(&record.name))
            .is_some_and(|effective| {
                effective.entry == entry
                    || effective
                        .field_origins
                        .values()
                        .any(|origin| *origin == entry)
            })
    }

    pub(in crate::mcp) fn loaded(&self) -> &LoadedConfig {
        &self.loaded
    }
    pub(in crate::mcp) fn into_loaded(self) -> LoadedConfig {
        self.loaded
    }
}

pub(crate) fn load(agent_dir: &Path, cwd: &Path, project_trusted: bool) -> McpConfigInventory {
    load_documents(documents(&ConfigSource {
        agent_dir: agent_dir.to_path_buf(),
        cwd: cwd.to_path_buf(),
        project_trusted,
        project_trust_fallback: None,
    }))
}

fn document(path: PathBuf, scope: McpConfigScope, trusted: bool) -> McpConfigDocument {
    McpConfigDocument {
        path,
        scope,
        trusted,
        host_managed: false,
        exists: false,
        diagnostics: Vec::new(),
    }
}

pub(super) fn documents(source: &ConfigSource) -> Vec<McpConfigDocument> {
    let host = mimir_tools::host_config::path();
    documents_with_host(source, host)
}

fn documents_with_host(source: &ConfigSource, host: Option<PathBuf>) -> Vec<McpConfigDocument> {
    let mut paths = Vec::with_capacity(5);
    if let Some(path) = host.filter(|path| path.is_absolute()) {
        let mut config = document(path, McpConfigScope::Global, true);
        config.host_managed = true;
        paths.push(config);
    }
    if let Some(home) = dirs::home_dir() {
        paths.push(document(
            home.join(".config/mcp/mcp.json"),
            McpConfigScope::Global,
            true,
        ));
    }
    paths.push(document(
        source.agent_dir.join("mcp.json"),
        McpConfigScope::Global,
        true,
    ));
    paths.push(document(
        ProjectResource::RootMcp.path(&source.cwd),
        McpConfigScope::Workspace,
        source.project_trusted,
    ));
    paths.push(document(
        ProjectResource::MimirMcp.path(&source.cwd),
        McpConfigScope::Workspace,
        source.project_trusted,
    ));
    paths
}

#[derive(Default)]
struct MergedServer {
    raw: Map<String, Value>,
    field_origins: BTreeMap<String, usize>,
    entry: usize,
    config: Option<ServerConfig>,
}

pub(super) fn load_documents(documents: Vec<McpConfigDocument>) -> McpConfigInventory {
    use sha2::{Digest, Sha256};
    let mut fingerprint = Sha256::new();
    let mut inventory = McpConfigInventory {
        documents,
        entries: Vec::new(),
        effective: BTreeMap::new(),
        loaded: LoadedConfig {
            servers: BTreeMap::new(),
            warnings: Vec::new(),
        },
        revision: [0; 32],
    };
    let mut merged = BTreeMap::<String, MergedServer>::new();
    for index in 0..inventory.documents.len() {
        let document = &mut inventory.documents[index];
        fingerprint.update(document.path.to_string_lossy().as_bytes());
        fingerprint.update([u8::from(document.trusted)]);
        let entries = read_document(document, &mut fingerprint);
        if document.trusted {
            inventory
                .loaded
                .warnings
                .extend(document.diagnostics.clone());
        }
        for (name, raw) in entries {
            let mut entry = McpConfigEntry {
                name,
                document: index,
                state: McpConfigState::TrustBlocked,
                diagnostics: Vec::new(),
                raw,
            };
            if !entry.raw.is_null() && !entry.raw.is_object() {
                entry.state = McpConfigState::Invalid;
                entry.diagnostics.push(format!(
                    "MCP server `{}` in {} must be an object",
                    entry.name,
                    document.path.display()
                ));
                if document.trusted {
                    inventory.loaded.warnings.extend(entry.diagnostics.clone());
                }
            } else if document.trusted {
                apply_entry(&mut entry, inventory.entries.len(), &mut merged);
            }
            inventory.entries.push(entry);
        }
    }
    let mut limit_reported = false;
    for (name, merged) in merged {
        let entry = &inventory.entries[merged.entry];
        let mut state = entry.state;
        inventory.loaded.warnings.extend(entry.diagnostics.clone());
        let transport = merged
            .config
            .as_ref()
            .map(|config| config.transport.label());
        if let Some(config) = merged.config {
            if inventory.loaded.servers.len() < MAX_SERVERS {
                inventory.loaded.servers.insert(name.clone(), config);
            } else {
                state = McpConfigState::LimitExceeded;
                if !limit_reported {
                    inventory.loaded.warnings.push(format!("MCP configuration exceeds the {MAX_SERVERS}-server limit; additional valid servers were ignored"));
                    limit_reported = true;
                }
            }
        }
        inventory.effective.insert(
            name,
            McpEffectiveConfig {
                entry: merged.entry,
                state,
                field_origins: merged.field_origins,
                transport,
            },
        );
    }
    inventory.revision = fingerprint.finalize().into();
    inventory
}

fn apply_entry(
    entry: &mut McpConfigEntry,
    index: usize,
    merged: &mut BTreeMap<String, MergedServer>,
) {
    if entry.raw.is_null() {
        merged.insert(
            entry.name.clone(),
            MergedServer {
                entry: index,
                ..MergedServer::default()
            },
        );
        entry.state = McpConfigState::Tombstoned;
        return;
    }
    let target = merged.entry(entry.name.clone()).or_default();
    target.entry = index;
    for field in entry
        .raw
        .as_object()
        .expect("object checked before merging")
        .keys()
    {
        target.field_origins.insert(field.clone(), index);
    }
    merge_definition(&mut target.raw, &entry.raw);
    match parse_server(&entry.name, &target.raw, &mut entry.diagnostics) {
        Ok(Some(config)) => {
            entry.state = McpConfigState::Enabled;
            target.config = Some(config);
        }
        Ok(None) => {
            entry.state = McpConfigState::Disabled;
            target.config = None;
        }
        Err(error) => {
            entry.state = McpConfigState::Invalid;
            entry.diagnostics.push(format!(
                "MCP server `{}` is unavailable: {error}",
                entry.name
            ));
            target.config = None;
        }
    }
}

/// A null server resets inheritance, a null field removes the inherited value; nested objects replace whole fields.
pub(super) fn merge_definition(target: &mut Map<String, Value>, definition: &Value) {
    if definition.is_null() {
        target.clear();
    } else if let Some(fields) = definition.as_object() {
        for (field, value) in fields {
            if value.is_null() {
                target.remove(field);
            } else {
                target.insert(field.clone(), value.clone());
            }
        }
    }
}

fn read_document(
    document: &mut McpConfigDocument,
    fingerprint: &mut sha2::Sha256,
) -> Map<String, Value> {
    use sha2::Digest;
    let text = match std::fs::read_to_string(&document.path) {
        Ok(text) => {
            document.exists = true;
            fingerprint.update([1]);
            fingerprint.update((text.len() as u64).to_le_bytes());
            fingerprint.update(text.as_bytes());
            text
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            fingerprint.update([0]);
            return Map::new();
        }
        Err(error) => {
            fingerprint.update([2]);
            fingerprint.update(error.to_string().as_bytes());
            document.diagnostics.push(format!(
                "Could not read MCP config {}: {error}",
                document.path.display()
            ));
            return Map::new();
        }
    };
    let root: Value = match serde_json::from_str(&text) {
        Ok(root) => root,
        Err(error) => {
            document.diagnostics.push(format!(
                "Invalid MCP config {}: {error}",
                document.path.display()
            ));
            return Map::new();
        }
    };
    if let Some(entries) = root.get("mcpServers").and_then(Value::as_object) {
        entries.clone()
    } else {
        document.diagnostics.push(format!(
            "MCP config {} must contain an `mcpServers` object",
            document.path.display()
        ));
        Map::new()
    }
}
