// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::runtime::{PluginSelectionPlan, RuntimeHost};
use color_eyre::eyre::{Result, eyre};
use mimir_plugin::{CatalogScan, Frontend, InstallReceipt, PluginLifetime};
use std::{collections::BTreeMap, io::Write, path::Path};

pub(crate) async fn install(
    runtime: &RuntimeHost,
    input: &str,
    sha256: Option<&str>,
) -> Result<()> {
    let package = crate::extensions::plugins::install(runtime, input, sha256).await?;
    println!(
        "Installed {} {} at {}.",
        package.id,
        package.version,
        package.package_path.display()
    );
    Ok(())
}

pub(crate) fn check(runtime: &RuntimeHost, directory: &Path) -> Result<()> {
    let checked = runtime
        .plugin_engine()?
        .check_package(directory)
        .map_err(|e| eyre!("{e}"))?;
    crate::runtime::check_configuration_schema(&checked.package).map_err(|e| eyre!("{e}"))?;
    println!(
        "Compatible: {} {}",
        checked.package.id, checked.package.version
    );
    println!("Imported contracts:");
    for name in checked.imported_interfaces {
        println!("  {name}");
    }
    println!("Exported callback contracts:");
    for name in checked.exported_interfaces {
        println!("  {name}");
    }
    println!(
        "Static compatibility only; runtime service availability depends on frontend and lifetime. No plugin code was activated."
    );
    Ok(())
}

pub(crate) fn list(runtime: &RuntimeHost, json: bool) -> Result<()> {
    let catalog = CatalogScan::scan(&runtime.config_store().agent_dir().join("plugins"));
    let mut enabled = BTreeMap::<String, Vec<&str>>::new();
    if json {
        for lifetime in [PluginLifetime::Session, PluginLifetime::Runtime] {
            for frontend in Frontend::ALL {
                let plan = PluginSelectionPlan::from_catalog(
                    runtime.config_store(),
                    Path::new("."),
                    false,
                    frontend,
                    lifetime,
                    &catalog,
                );
                for plugin in plan.selected() {
                    enabled
                        .entry(plugin.package.id.clone())
                        .or_default()
                        .push(frontend.as_str());
                }
            }
        }
    }
    let mut packages = Vec::new();
    if !json && catalog.packages.is_empty() && catalog.diagnostics.is_empty() {
        println!("No plugins installed.");
    }
    for package in catalog.packages {
        let check = runtime
            .plugin_engine()?
            .check_package(&package.package_path);
        if json {
            let lifetime = match package.lifetime {
                PluginLifetime::Session => "session",
                PluginLifetime::Runtime => "runtime",
            };
            let frontends = enabled.remove(&package.id).unwrap_or_default();
            packages.push(serde_json::json!({
                "id": package.id, "version": package.version.to_string(), "lifetime": lifetime,
                "enabled_frontends": frontends, "compatible": check.is_ok(),
            }));
            continue;
        }
        let compatibility = match check {
            Ok(_) => "compatible".to_string(),
            Err(error) => format!("incompatible: {error}"),
        };
        let provenance = match InstallReceipt::read(&package.package_path) {
            Ok(Some(receipt)) => format!(
                "{}{}",
                receipt.resolved,
                receipt
                    .archive_sha256
                    .map(|digest| format!(" sha256:{digest}"))
                    .unwrap_or_default()
            ),
            Ok(None) => "local (no receipt)".into(),
            Err(error) => format!("receipt error: {error}"),
        };
        let name = package
            .metadata
            .name
            .as_deref()
            .map(|name| format!(" ({name})"))
            .unwrap_or_default();
        println!(
            "{}{name} {} [{compatibility}] {provenance}",
            package.id, package.version
        );
        if let Some(description) = &package.metadata.description {
            println!("  {description}");
        }
    }
    let diagnostics = catalog
        .diagnostics
        .iter()
        .map(mimir_plugin::Diagnostic::attributed);
    if json {
        println!(
            "{}",
            serde_json::json!({
                "runtime_version": env!("CARGO_PKG_VERSION"),
                "packages": packages,
                "diagnostics": diagnostics.collect::<Vec<_>>(),
            })
        );
    } else {
        for message in diagnostics {
            println!("Invalid: {message}");
        }
    }
    Ok(())
}

pub(crate) fn remove(runtime: &RuntimeHost, id: &str) -> Result<()> {
    runtime
        .plugin_engine()?
        .remove_package(id, &runtime.config_store().agent_dir().join("plugins"))
        .map_err(|e| eyre!("{e}"))?;
    println!("Removed {id}. Configuration and plugin state were preserved.");
    Ok(())
}

pub(crate) async fn logs(runtime: &RuntimeHost, id: &str, follow: bool) -> Result<()> {
    if !mimir_plugin::valid_plugin_id(id) {
        return Err(eyre!("invalid plugin ID `{id}`"));
    }
    let path = mimir_plugin::plugin_log_path(
        &crate::runtime::plugin_log_directory(runtime.config_store().agent_dir()),
        id,
    );
    let mut stdout = std::io::stdout();
    // The open file keeps reading after rotation, so its last lines show before switching to the new file.
    let mut current: Option<(std::fs::File, u64)> = None;
    let interrupt = tokio::signal::ctrl_c();
    tokio::pin!(interrupt);
    loop {
        if let Some((file, _)) = &mut current {
            std::io::copy(file, &mut stdout)?;
        }
        match std::fs::metadata(&path) {
            Ok(metadata) => {
                let identity = file_identity(&metadata);
                if current.as_ref().is_none_or(|(_, open)| *open != identity) {
                    let mut file = std::fs::File::open(&path)?;
                    std::io::copy(&mut file, &mut stdout)?;
                    current = Some((file, identity));
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                if current.is_none() && !follow {
                    println!("No log for {id} at {}.", path.display());
                    return Ok(());
                }
            }
            Err(error) => return Err(error.into()),
        }
        stdout.flush()?;
        if !follow {
            return Ok(());
        }
        tokio::select! {
            biased;
            _ = &mut interrupt => return Ok(()),
            () = tokio::time::sleep(std::time::Duration::from_millis(250)) => {}
        }
    }
}

fn file_identity(metadata: &std::fs::Metadata) -> u64 {
    #[cfg(unix)]
    return std::os::unix::fs::MetadataExt::ino(metadata);
    #[cfg(not(unix))]
    return metadata
        .created()
        .ok()
        .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |since| since.as_nanos() as u64);
}
