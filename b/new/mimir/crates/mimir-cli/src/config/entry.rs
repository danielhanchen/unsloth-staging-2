// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::io;

use serde_json::{Map, Value};

use super::DocumentSnapshot;

#[derive(Clone, Debug)]
pub(crate) struct JsonEntry {
    document: DocumentSnapshot,
    section: &'static str,
    key: String,
}

impl JsonEntry {
    pub(crate) fn new(
        document: DocumentSnapshot,
        section: &'static str,
        key: impl Into<String>,
    ) -> Self {
        Self {
            document,
            section,
            key: key.into(),
        }
    }

    pub(crate) fn document(&self) -> &DocumentSnapshot {
        &self.document
    }

    pub(crate) fn key(&self) -> &str {
        &self.key
    }

    pub(crate) fn value(&self) -> Option<&Value> {
        self.document.value().get(self.section)?.get(&self.key)
    }

    pub(crate) fn with_enabled(&self, enabled: bool) -> io::Result<Value> {
        let mut fields = match self.value() {
            Some(Value::Object(fields)) => fields.clone(),
            None | Some(Value::Null) => Map::new(),
            Some(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{}.{} must be an object", self.section, self.key),
                ));
            }
        };
        fields.insert("enabled".into(), Value::Bool(enabled));
        Ok(Value::Object(fields))
    }

    /// A stale revision fails with `WouldBlock`; `None` removes the entry.
    pub(crate) fn write(&self, value: Option<Value>) -> io::Result<Self> {
        self.write_with_inputs(value, &[])
    }

    pub(crate) fn write_with_inputs(
        &self,
        value: Option<Value>,
        inputs: &[DocumentSnapshot],
    ) -> io::Result<Self> {
        let document = self.document.update_with_inputs(inputs, |root| {
            let entries = root
                .entry(self.section)
                .or_insert_with(|| Value::Object(Map::new()))
                .as_object_mut()
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("{} must be an object", self.section),
                    )
                })?;
            match value {
                Some(value) => entries.insert(self.key.clone(), value),
                None => entries.remove(&self.key),
            };
            Ok(())
        })?;
        Ok(Self {
            document,
            ..self.clone()
        })
    }
}
