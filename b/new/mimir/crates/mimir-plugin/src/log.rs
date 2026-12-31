// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    fmt::Write as _,
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    sync::Mutex,
};

use crate::FoundationDiagnostic;

const ROTATE_BYTES: u64 = 8 * 1024 * 1024;

#[must_use]
pub fn plugin_log_path(directory: &Path, plugin_id: &str) -> PathBuf {
    directory.join(format!("{plugin_id}.log"))
}

#[derive(Debug)]
pub(crate) struct PluginLogs {
    directory: PathBuf,
    writes: Mutex<()>,
}

impl PluginLogs {
    pub(crate) fn new(directory: PathBuf) -> Self {
        Self {
            directory,
            writes: Mutex::new(()),
        }
    }

    /// Best effort: logging never fails the plugin operation.
    pub(crate) fn append(&self, diagnostic: &FoundationDiagnostic) {
        let timestamp = chrono::Local::now().format("%Y-%m-%dT%H:%M:%S%.3f");
        let mut text = String::new();
        let message = diagnostic
            .message
            .strip_suffix('\n')
            .unwrap_or(&diagnostic.message);
        for line in message.split('\n') {
            let line = line.strip_suffix('\r').unwrap_or(line);
            let _ = writeln!(
                text,
                "{timestamp} {:<7} {} {line}",
                diagnostic.severity.as_str(),
                diagnostic.code,
            );
        }
        let path = plugin_log_path(&self.directory, &diagnostic.plugin_id);
        let _writes = self.writes.lock().expect("plugin log lock");
        if fs::metadata(&path).is_ok_and(|metadata| metadata.len() >= ROTATE_BYTES) {
            let _ = fs::rename(&path, path.with_extension("log.1"));
        }
        let _ = fs::create_dir_all(&self.directory).and_then(|()| {
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)?
                .write_all(text.as_bytes())
        });
    }
}
