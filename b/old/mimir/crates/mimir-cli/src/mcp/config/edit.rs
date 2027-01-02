// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Drafts show raw definitions, including secrets; expanded values are never persisted.
use std::{io, path::Path};

use serde_json::{Map, Value};

use super::{
    inventory::{McpConfigInventory, McpConfigScope, McpConfigState, merge_definition},
    parse::{parse_server, validate_server_name},
};
use crate::config::{DocumentSnapshot, JsonEntry};

#[derive(Clone, Debug)]
pub(crate) struct McpEdit {
    entry: JsonEntry,
    scope: McpConfigScope,
    inherited: Vec<DocumentSnapshot>,
}

impl McpConfigInventory {
    /// An `entry` index is only meaningful in this inventory; session servers have no disk record to edit.
    pub(crate) fn begin_edit(
        &self,
        entry: usize,
        project_trusted: bool,
    ) -> Result<McpEdit, String> {
        let entry = self
            .entries
            .get(entry)
            .ok_or("MCP source record no longer exists; refresh the inventory")?;
        let draft = self.edit_at(entry.document, &entry.name, project_trusted)?;
        if draft.original() != Some(&entry.raw) {
            return Err(stale_error());
        }
        Ok(draft)
    }

    /// Never overwrites an existing record: use `begin_edit` for that.
    pub(crate) fn begin_add(
        &self,
        scope: McpConfigScope,
        name: &str,
        project_trusted: bool,
    ) -> Result<McpEdit, String> {
        validate_server_name(name)?;
        let document = self
            .documents
            .iter()
            .rposition(|document| document.scope == scope)
            .ok_or("MCP configuration scope is unavailable")?;
        let draft = self.edit_at(document, name, project_trusted)?;
        if draft.original().is_some() {
            return Err(
                "An MCP definition already exists in the selected source; edit it instead".into(),
            );
        }
        Ok(draft)
    }

    pub(crate) fn edit_at(
        &self,
        index: usize,
        name: &str,
        project_trusted: bool,
    ) -> Result<McpEdit, String> {
        let target = self
            .documents
            .get(index)
            .ok_or("MCP configuration source is unavailable")?;
        if target.host_managed {
            return Err("This MCP source is managed by the host application".into());
        }
        writable(target.scope, target.trusted && project_trusted)?;
        let document = read(&target.path)?;
        // Existing invalid names must stay editable and removable.
        if entries(document.value())?.is_none_or(|entries| !entries.contains_key(name)) {
            validate_server_name(name)?;
        }
        let inherited = self.documents[..index]
            .iter()
            .filter(|document| document.trusted)
            .map(|document| read(&document.path))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(McpEdit {
            entry: JsonEntry::new(document, "mcpServers", name),
            scope: target.scope,
            inherited,
        })
    }
}

impl McpEdit {
    pub(crate) fn json(&self) -> String {
        let raw = self
            .original()
            .cloned()
            .unwrap_or_else(|| Value::Object(Map::new()));
        serde_json::to_string_pretty(&raw).expect("JSON values serialize")
    }

    pub(crate) fn save(&self, text: &str, project_trusted: bool) -> Result<Self, String> {
        writable(self.scope, project_trusted)?;
        if text.len() > EDITOR_LIMIT {
            return Err(editor_limit());
        }
        let edited = serde_json::from_str(text).map_err(|error| {
            format!(
                "Invalid MCP JSON at line {}, column {}",
                error.line(),
                error.column()
            )
        })?;
        self.validate(&edited)?;
        // Encoding can greatly expand compact input: reject it before the write, never after a successful commit.
        bounded_editor_json(serde_json::to_string_pretty(&edited).expect("JSON values serialize"))?;
        self.write(Some(edited), project_trusted)
    }

    /// Disabling does not require a usable transport.
    pub(crate) fn set_enabled(&self, enabled: bool, project_trusted: bool) -> Result<Self, String> {
        writable(self.scope, project_trusted)?;
        let raw = self
            .entry
            .with_enabled(enabled)
            .map_err(|_| "Repair the invalid MCP definition before toggling it")?;
        if enabled {
            self.validate(&raw)?;
        }
        self.write(Some(raw), project_trusted)
    }

    /// A lower-priority definition may become effective again.
    pub(crate) fn remove(&self, project_trusted: bool) -> Result<Self, String> {
        if self.original().is_none() {
            return Err("No MCP definition exists in this source".into());
        }
        self.write(None, project_trusted)
    }

    fn original(&self) -> Option<&Value> {
        self.entry.value()
    }

    fn validate(&self, raw: &Value) -> Result<McpConfigState, String> {
        let name = self.entry.key();
        validate_server_name(name)?;
        if raw.is_null() {
            return Ok(McpConfigState::Tombstoned);
        }
        if !raw.is_object() {
            return Err("MCP definition must be an object or null".into());
        }
        let mut merged = Map::new();
        for document in &self.inherited {
            if let Some(value) = entries(document.value())?.and_then(|entries| entries.get(name)) {
                merge_definition(&mut merged, value);
            }
        }
        merge_definition(&mut merged, raw);
        parse_server(name, &merged, &mut Vec::new()).map(|config| {
            if config.is_some() { McpConfigState::Enabled } else { McpConfigState::Disabled }
        }).map_err(|_| {
            "Invalid MCP definition; check transport fields, timeouts, and environment references (values redacted)".into()
        })
    }

    fn write(&self, raw: Option<Value>, project_trusted: bool) -> Result<Self, String> {
        writable(self.scope, project_trusted)?;
        // The persistence owner protects retained inputs and target together, from revision checks through commit.
        let entry = self
            .entry
            .write_with_inputs(raw, &self.inherited)
            .map_err(|error| document_error(&error))?;
        Ok(Self {
            entry,
            ..self.clone()
        })
    }
}

const EDITOR_LIMIT: usize = 512 * 1024;

fn editor_limit() -> String {
    "MCP editor JSON exceeds the 512 KiB input, normalized, or encoded limit; reduce the definition before saving".into()
}

fn bounded_editor_json(json: String) -> Result<String, String> {
    if json.len() > EDITOR_LIMIT
        || serde_json::to_vec(&json)
            .expect("JSON strings serialize")
            .len()
            > EDITOR_LIMIT
    {
        Err(editor_limit())
    } else {
        Ok(json)
    }
}

fn entries(root: &Value) -> Result<Option<&Map<String, Value>>, String> {
    match root.get("mcpServers") {
        None => Ok(None),
        Some(Value::Object(entries)) => Ok(Some(entries)),
        Some(_) => Err("MCP document must contain an object-valued mcpServers field".into()),
    }
}

fn writable(scope: McpConfigScope, project_trusted: bool) -> Result<(), String> {
    if scope == McpConfigScope::Workspace && !project_trusted {
        Err("Workspace MCP configuration is read-only until the project is trusted".into())
    } else {
        Ok(())
    }
}

fn read(path: &Path) -> Result<DocumentSnapshot, String> {
    DocumentSnapshot::read(path).map_err(|error| document_error(&error))
}

fn stale_error() -> String {
    "MCP configuration changed; refresh before editing or saving".into()
}

fn document_error(error: &io::Error) -> String {
    match error.kind() {
        io::ErrorKind::WouldBlock => stale_error(),
        io::ErrorKind::ResourceBusy => {
            "MCP configuration is being saved by another process; retry after that writer finishes"
                .into()
        }
        io::ErrorKind::InvalidData => {
            "MCP configuration document is malformed; repair it before editing".into()
        }
        io::ErrorKind::InvalidInput => {
            "MCP configuration path is not a regular writable document".into()
        }
        io::ErrorKind::PermissionDenied => {
            "Permission denied for MCP configuration document".into()
        }
        _ => "Could not access MCP configuration document (details redacted)".into(),
    }
}
