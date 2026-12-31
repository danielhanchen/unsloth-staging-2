// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::valid_plugin_id;
use mimir_memory::atomic_file;
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::Write,
    path::{Component, Path, PathBuf},
};

#[derive(Deserialize, Serialize)]
#[serde(tag = "operation", rename_all = "lowercase", deny_unknown_fields)]
pub(super) enum Mutation {
    Install { replaces: bool },
    Remove,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Intent {
    id: String,
    destination: PathBuf,
    mutation: Mutation,
}

pub(super) struct Transaction {
    root: PathBuf,
    directory: PathBuf,
    intent: Intent,
}

impl Transaction {
    pub(super) fn begin(
        root: &Path,
        target: &Path,
        id: &str,
        mutation: Mutation,
    ) -> Result<Self, String> {
        let destination = target
            .strip_prefix(root)
            .map_err(|error| error.to_string())?
            .to_path_buf();
        let intent = Intent {
            id: id.into(),
            destination,
            mutation,
        };
        validate_intent(&intent)?;
        let directory = journal_path(root)?;
        fs::create_dir(&directory).map_err(|error| {
            format!(
                "cannot create package journal {}: {error}",
                directory.display()
            )
        })?;
        atomic_file::sync_parent(directory.parent().unwrap()).map_err(|error| error.to_string())?;
        checkpoint("opened");
        let bytes = serde_json::to_vec(&intent).map_err(|error| error.to_string())?;
        write_decision(&directory, "intent.json", &bytes)?;
        let transaction = Self {
            root: root.into(),
            directory,
            intent,
        };
        checkpoint("intent");
        Ok(transaction)
    }

    pub(super) fn candidate(&self) -> PathBuf {
        self.directory.join("candidate")
    }

    pub(super) fn publish(&self) -> Result<(), String> {
        let target = self.root.join(&self.intent.destination);
        if matches!(self.intent.mutation, Mutation::Install { .. }) {
            sync_directories(&self.candidate())?;
        }
        checkpoint("staged");
        match self.intent.mutation {
            Mutation::Install { replaces: true } | Mutation::Remove => {
                sync_directories(&target)?;
                move_directory(&target, &self.directory.join("previous"))?;
            }
            Mutation::Install { replaces: false } => {}
        }
        checkpoint("displaced");
        if matches!(self.intent.mutation, Mutation::Install { .. }) {
            move_directory(&self.candidate(), &target)?;
        }
        checkpoint("published");
        #[cfg(test)]
        if std::env::var("MIMIR_TEST_PUBLICATION_FAILURE").as_deref() == Ok("published") {
            return Err("injected package publication failure".into());
        }
        Ok(())
    }

    pub(super) fn commit(&self) -> Result<(), String> {
        write_decision(&self.directory, "committed", b"committed\n").map_err(|error| {
            if self.directory.join("committed").exists() {
                format!("package commit marker published but synchronization failed: {error}")
            } else {
                error
            }
        })?;
        checkpoint("committed");
        self.cleanup().map_err(|error| {
            format!("package mutation committed; temporary cleanup failed: {error}")
        })
    }

    pub(super) fn recover(&self) -> Result<(), String> {
        if !self.directory.exists() {
            return Ok(());
        }
        let target = self.root.join(&self.intent.destination);
        let previous = self.directory.join("previous");
        let discarded = self.directory.join("discarded");
        if self.directory.join("committed").exists() {
            match self.intent.mutation {
                Mutation::Install { .. } if !target.is_dir() => {
                    return Err(format!(
                        "committed package is unavailable; journal retained at {}",
                        self.directory.display()
                    ));
                }
                Mutation::Remove if target.exists() => {
                    return Err(format!(
                        "committed removal has conflicting bytes; journal retained at {}",
                        self.directory.display()
                    ));
                }
                _ => {}
            }
        } else if previous.exists() {
            if target.exists() {
                if discarded.exists() {
                    return Err(format!(
                        "package recovery found conflicting bytes at {}",
                        target.display()
                    ));
                }
                move_directory(&target, &discarded)?;
                checkpoint("rollback_discarded");
            }
            move_directory(&previous, &target)?;
            checkpoint("rollback_restored");
        } else {
            match self.intent.mutation {
                Mutation::Install { replaces: false }
                    if !self.candidate().exists() && target.exists() =>
                {
                    if discarded.exists() {
                        return Err(format!(
                            "package recovery found conflicting bytes at {}",
                            target.display()
                        ));
                    }
                    move_directory(&target, &discarded)?;
                    checkpoint("rollback_discarded");
                }
                Mutation::Install { replaces: true } | Mutation::Remove if !target.exists() => {
                    return Err(format!(
                        "previous package is unavailable; journal retained at {}",
                        self.directory.display()
                    ));
                }
                _ => {}
            }
        }
        self.cleanup()
    }

    fn cleanup(&self) -> Result<(), String> {
        for name in ["candidate", "previous", "discarded"] {
            let path = self.directory.join(name);
            if path.exists() {
                remove_private_tree(&path).map_err(|error| {
                    format!(
                        "cannot clean package journal {}: {error}",
                        self.directory.display()
                    )
                })?;
                atomic_file::sync_parent(&self.directory).map_err(|error| error.to_string())?;
            }
        }
        checkpoint("cleaned");
        for name in ["intent.json", "committed", ".decision.tmp"] {
            let path = self.directory.join(name);
            if path.exists() {
                fs::remove_file(path).map_err(|error| error.to_string())?;
                atomic_file::sync_parent(&self.directory).map_err(|error| error.to_string())?;
                if name == "intent.json" {
                    checkpoint("intent_removed");
                }
            }
        }
        fs::remove_dir(&self.directory).map_err(|error| error.to_string())?;
        atomic_file::sync_parent(self.directory.parent().unwrap())
            .map_err(|error| error.to_string())
    }
}

pub(super) fn recover_catalog(root: &Path) -> Result<(), String> {
    let directory = journal_path(root)?;
    if !directory.exists() {
        return Ok(());
    }
    let intent_path = directory.join("intent.json");
    if !intent_path.exists() {
        let entries = fs::read_dir(&directory)
            .map_err(|error| error.to_string())?
            .map(|entry| entry.map(|entry| entry.file_name()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| error.to_string())?;
        if entries
            .iter()
            .any(|name| name != "committed" && name != ".decision.tmp")
        {
            return Err(format!(
                "package journal metadata is missing; bytes retained at {}",
                directory.display()
            ));
        }
        for name in entries {
            fs::remove_file(directory.join(name)).map_err(|error| error.to_string())?;
        }
        fs::remove_dir(&directory).map_err(|error| error.to_string())?;
        return atomic_file::sync_parent(directory.parent().unwrap())
            .map_err(|error| error.to_string());
    }
    let intent: Intent =
        serde_json::from_slice(&fs::read(&intent_path).map_err(|error| error.to_string())?)
            .map_err(|error| format!("invalid package journal {}: {error}", directory.display()))?;
    validate_intent(&intent)
        .map_err(|error| format!("invalid package journal {}: {error}", directory.display()))?;
    Transaction {
        root: root.into(),
        directory,
        intent,
    }
    .recover()
}

fn validate_intent(intent: &Intent) -> Result<(), String> {
    let mut components = intent.destination.components();
    if !valid_plugin_id(&intent.id)
        || !matches!(components.next(), Some(Component::Normal(_)))
        || components.next().is_some()
    {
        return Err("invalid package journal identity or destination".into());
    }
    Ok(())
}

fn journal_path(root: &Path) -> Result<PathBuf, String> {
    let name = root
        .file_name()
        .ok_or("catalog needs a directory name")?
        .to_string_lossy();
    Ok(root
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .join(format!(".{name}.transaction")))
}

fn write_decision(directory: &Path, name: &str, bytes: &[u8]) -> Result<(), String> {
    let temporary = directory.join(".decision.tmp");
    let mut file = fs::File::create(&temporary).map_err(|error| error.to_string())?;
    file.write_all(bytes)
        .and_then(|()| file.sync_all())
        .map_err(|error| error.to_string())?;
    atomic_file::replace(&temporary, &directory.join(name)).map_err(|error| error.to_string())?;
    atomic_file::sync_parent(directory).map_err(|error| error.to_string())
}

fn remove_private_tree(path: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    fn clear_readonly(path: &Path) -> std::io::Result<()> {
        let metadata = fs::symlink_metadata(path)?;
        if metadata.file_type().is_symlink() {
            return Ok(());
        }
        if metadata.is_dir() {
            for entry in fs::read_dir(path)? {
                clear_readonly(&entry?.path())?;
            }
        }
        let mut permissions = metadata.permissions();
        if permissions.readonly() {
            permissions.set_readonly(false);
            fs::set_permissions(path, permissions)?;
        }
        Ok(())
    }
    #[cfg(windows)]
    clear_readonly(path)?;
    fs::remove_dir_all(path)
}

fn sync_directories(path: &Path) -> Result<(), String> {
    for entry in fs::read_dir(path).map_err(|error| error.to_string())? {
        let entry = entry.map_err(|error| error.to_string())?;
        let kind = entry.file_type().map_err(|error| error.to_string())?;
        if kind.is_dir() {
            sync_directories(&entry.path())?;
        }
    }
    atomic_file::sync_parent(path).map_err(|error| error.to_string())
}

fn move_directory(source: &Path, destination: &Path) -> Result<(), String> {
    #[cfg(not(windows))]
    fs::rename(source, destination).map_err(|error| error.to_string())?;
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::{MOVEFILE_WRITE_THROUGH, MoveFileExW};
        let source_wide: Vec<_> = source.as_os_str().encode_wide().chain(Some(0)).collect();
        let destination_wide: Vec<_> = destination
            .as_os_str()
            .encode_wide()
            .chain(Some(0))
            .collect();
        // SAFETY: both buffers contain NUL-terminated UTF-16 paths valid for this call.
        if unsafe {
            MoveFileExW(
                source_wide.as_ptr(),
                destination_wide.as_ptr(),
                MOVEFILE_WRITE_THROUGH,
            )
        } == 0
        {
            return Err(std::io::Error::last_os_error().to_string());
        }
    }
    atomic_file::sync_parent(source.parent().unwrap()).map_err(|error| error.to_string())?;
    atomic_file::sync_parent(destination.parent().unwrap()).map_err(|error| error.to_string())
}

fn checkpoint(point: &str) {
    #[cfg(test)]
    super::installation::interrupt_publication(point);
    #[cfg(not(test))]
    let _ = point;
}
