// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{
    CatalogScan, DiagnosticStage, Package, PluginRuntime, valid_plugin_id, validated_package,
};
use fs2::FileExt;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    fs,
    io::Write,
    path::{Path, PathBuf},
};

pub const INSTALL_RECEIPT_FILE_NAME: &str = ".mimir-install.json";

#[cfg(test)]
pub(super) fn interrupt_publication(point: &str) {
    if std::env::var("MIMIR_TEST_PUBLICATION_INTERRUPT").as_deref() == Ok(point) {
        std::process::exit(73);
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct InstallReceipt {
    pub requested: String,
    pub resolved: String,
    pub archive_sha256: Option<String>,
}

impl InstallReceipt {
    pub fn read(package: &Path) -> Result<Option<Self>, String> {
        match fs::read(package.join(INSTALL_RECEIPT_FILE_NAME)) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map(Some)
                .map_err(|e| format!("invalid install receipt: {e}")),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(format!("cannot read install receipt: {e}")),
        }
    }
}

pub(super) fn catalog_lock(root: &Path) -> Result<fs::File, String> {
    let parent = root
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| format!("cannot create catalog parent: {e}"))?;
    let name = root
        .file_name()
        .ok_or("catalog needs a directory name")?
        .to_string_lossy();
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(parent.join(format!(".{name}.lock")))
        .map_err(|e| format!("cannot open catalog lock: {e}"))?;
    file.lock_exclusive()
        .map_err(|e| format!("cannot lock catalog: {e}"))?;
    super::transaction::recover_catalog(root)?;
    Ok(file)
}

/// The caller holds the catalog lock; unknown or ambiguous identities are never claimed by name.
pub(super) fn installed_package_path(root: &Path, id: &str) -> Result<Option<PathBuf>, String> {
    let scan = CatalogScan::scan_locked(root);
    let mut paths = BTreeSet::new();
    for package in scan.packages {
        if package.id == id {
            paths.insert(package.package_path);
        }
    }
    for diagnostic in scan.diagnostics {
        if diagnostic.stage == DiagnosticStage::Catalog && diagnostic.package_path == root {
            return Err(diagnostic.message);
        }
        if diagnostic.plugin_id.as_deref() == Some(id) {
            paths.insert(
                fs::canonicalize(&diagnostic.package_path)
                    .map_err(|error| format!("cannot resolve installed package {id}: {error}"))?,
            );
        }
    }
    if paths.len() > 1 {
        return Err(format!("duplicate plugin identity in catalog: {id}"));
    }
    Ok(paths.pop_first())
}

pub(super) fn prepare_receipt(
    receipt: Option<&InstallReceipt>,
    staged: &Path,
) -> Result<(), String> {
    if let Some(receipt) = receipt {
        let bytes = serde_json::to_vec_pretty(receipt).map_err(|e| e.to_string())?;
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(staged.join(INSTALL_RECEIPT_FILE_NAME))
            .map_err(|e| format!("cannot create install receipt: {e}"))?;
        file.write_all(&bytes)
            .and_then(|()| file.sync_all())
            .map_err(|e| format!("cannot write install receipt: {e}"))?;
    }
    Ok(())
}

#[derive(Debug)]
pub struct PackageCheck {
    pub package: Package,
    pub imported_interfaces: Vec<String>,
    pub exported_interfaces: Vec<String>,
}

impl PluginRuntime {
    /// Does not instantiate or activate.
    pub fn check_package(&self, directory: &Path) -> Result<PackageCheck, String> {
        let package = validated_package(directory)?;
        let factory = self.compile(&package).map_err(|e| e.attributed())?;
        Ok(PackageCheck {
            imported_interfaces: factory.imported_interfaces(),
            exported_interfaces: factory.exported_interfaces(),
            package,
        })
    }

    /// Removes package bytes only; state and user configuration are untouched.
    pub fn remove_package(&self, id: &str, root: &Path) -> Result<(), String> {
        if !valid_plugin_id(id) {
            return Err("invalid plugin ID".into());
        }
        let root = std::path::absolute(root)
            .map_err(|error| format!("cannot resolve catalog path: {error}"))?;
        let _lock = catalog_lock(&root)?;
        let target = installed_package_path(&root, id)?
            .ok_or_else(|| format!("no installed package with identity {id}"))?;
        let root = fs::canonicalize(root).map_err(|error| error.to_string())?;
        let transaction = super::transaction::Transaction::begin(
            &root,
            &target,
            id,
            super::transaction::Mutation::Remove,
        )?;
        match transaction.publish().and_then(|()| transaction.commit()) {
            Ok(()) => Ok(()),
            Err(error) => {
                transaction
                    .recover()
                    .map_err(|recovery| format!("{error}; package recovery failed: {recovery}"))?;
                Err(error)
            }
        }
    }
}
