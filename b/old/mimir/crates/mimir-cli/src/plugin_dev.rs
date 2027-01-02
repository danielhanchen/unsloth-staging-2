// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Running sessions reload installed plugins at their next idle moment, so an edit shows up between turns.

use std::{
    path::{Path, PathBuf},
    time::Duration,
};

use color_eyre::eyre::{Result, bail, eyre};
use notify::{RecursiveMode, Watcher};

use crate::runtime::RuntimeHost;

const TARGET: &str = "wasm32-wasip2";
const TEMPLATE_CARGO: &str = include_str!("../../mimir-plugin-sdk/template/Cargo.toml");
const TEMPLATE_MANIFEST: &str = include_str!("../../mimir-plugin-sdk/template/mimir-plugin.toml");
const TEMPLATE_LIB: &str = include_str!("../../mimir-plugin-sdk/template/src/lib.rs");
const LICENSE_HEADER: [&str; 3] = ["SPDX-License-Identifier", "Copyright", "Modified for"];

pub(crate) fn new_project(directory: &Path, sdk: Option<&Path>) -> Result<()> {
    if directory.exists() {
        bail!("{} already exists", directory.display());
    }
    let slug = directory
        .file_name()
        .and_then(|name| name.to_str())
        .map(slug)
        .filter(|slug| !slug.is_empty())
        .ok_or_else(|| eyre!("cannot derive a plugin name from {}", directory.display()))?;
    let mut cargo: toml::Table = toml::from_str(TEMPLATE_CARGO)?;
    cargo["package"]["name"] = slug.clone().into();
    if let Some(package) = cargo.get_mut("package").and_then(toml::Value::as_table_mut) {
        package.remove("license");
    }
    if let Some(sdk) = sdk {
        let sdk = sdk.canonicalize()?;
        let sdk_manifest: toml::Table =
            toml::from_str(&std::fs::read_to_string(sdk.join("Cargo.toml"))?)?;
        let package = sdk_manifest
            .get("package")
            .and_then(toml::Value::as_table)
            .ok_or_else(|| eyre!("SDK manifest has no package"))?;
        if package.get("name").and_then(toml::Value::as_str) != Some("mimir-plugin-sdk") {
            bail!("--sdk must point to the mimir-plugin-sdk package");
        }
        let version = package
            .get("version")
            .and_then(toml::Value::as_str)
            .ok_or_else(|| eyre!("SDK needs an explicit package version"))?;
        semver::Version::parse(version)?;
        let path = sdk
            .to_str()
            .ok_or_else(|| eyre!("SDK path must be valid UTF-8"))?;
        cargo["dependencies"]["mimir-plugin-sdk"] = toml::Value::Table(toml::Table::from_iter([
            ("version".into(), format!("={version}").into()),
            ("path".into(), path.into()),
        ]));
    }
    let cargo = toml::to_string_pretty(&cargo)?;
    let manifest = without_license_header(TEMPLATE_MANIFEST).replace(
        "id = \"example.counter\"",
        &format!("id = \"local.{slug}\"\nname = \"{slug}\""),
    );
    std::fs::create_dir_all(directory.join("src"))?;
    std::fs::write(directory.join("Cargo.toml"), cargo)?;
    std::fs::write(directory.join("mimir-plugin.toml"), manifest)?;
    std::fs::write(
        directory.join("src/lib.rs"),
        without_license_header(TEMPLATE_LIB),
    )?;
    std::fs::write(
        directory.join("README.md"),
        format!(
            "# {slug}\n\nRun `cargo generate-lockfile` once. Use `mimir plugin dev . --locked` to install and watch changes.\n"
        ),
    )?;
    std::fs::write(directory.join(".gitignore"), "/target\n")?;
    println!(
        "Created plugin local.{slug} in {}.\nGenerate and retain Cargo.lock, then run: mimir plugin dev {} --locked",
        directory.display(),
        directory.display()
    );
    if sdk.is_none() {
        println!(
            "The manifest pins the registry SDK. For unpublished SDKs, create a project with --sdk <extracted-package-or-source-path>."
        );
    }
    Ok(())
}

/// The template's own license header; a generated project is the user's to license.
fn without_license_header(template: &str) -> &str {
    let mut rest = template;
    while let Some((line, tail)) = rest.split_once('\n') {
        let comment = line.trim_start_matches(['/', '#', ' ']);
        if !LICENSE_HEADER.iter().any(|mark| comment.starts_with(mark)) {
            break;
        }
        rest = tail;
    }
    rest.trim_start_matches(['\r', '\n'])
}

pub(crate) async fn dev(runtime: &RuntimeHost, directory: &Path, locked: bool) -> Result<()> {
    let directory = directory.canonicalize()?;
    if !target_installed(&directory) {
        bail!("the {TARGET} target is missing; run `rustup target add {TARGET}`");
    }
    let (notify_change, mut changes) = tokio::sync::mpsc::unbounded_channel();
    let root = directory.clone();
    let mut watcher = notify::recommended_watcher(move |event: notify::Result<notify::Event>| {
        if let Ok(event) = event
            && !event.kind.is_access()
            && event.paths.iter().any(|path| is_source(&root, path))
        {
            let _ = notify_change.send(());
        }
    })?;
    // Watch everything but build output, which would add a watch per directory.
    watcher.watch(&directory, RecursiveMode::NonRecursive)?;
    for entry in std::fs::read_dir(&directory)? {
        let path = entry?.path();
        if path.is_dir() && is_source(&directory, &path) {
            watcher.watch(&path, RecursiveMode::Recursive)?;
        }
    }
    let interrupt = tokio::signal::ctrl_c();
    tokio::pin!(interrupt);
    loop {
        tokio::select! {
            biased;
            _ = &mut interrupt => return Ok(()),
            result = build_and_install(runtime, &directory, locked) => match result {
                Ok(id) => println!(
                    "Installed {id}; running sessions reload it when idle. Logs: mimir plugin logs -f {id}"
                ),
                Err(error) => eprintln!("{error}"),
            },
        }
        println!("Watching {} (Ctrl-C to stop)…", directory.display());
        tokio::select! {
            biased;
            _ = &mut interrupt => return Ok(()),
            change = changes.recv() => if change.is_none() { return Ok(()) },
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
        while changes.try_recv().is_ok() {}
    }
}

fn is_source(root: &Path, path: &Path) -> bool {
    let relative = path.strip_prefix(root).unwrap_or(path);
    !relative.starts_with("target") && !relative.starts_with(".git")
}

async fn build_and_install(
    runtime: &RuntimeHost,
    directory: &Path,
    locked: bool,
) -> Result<String> {
    let wasm = build(directory, locked).await?;
    let staged = tempfile::tempdir()?;
    let package =
        mimir_plugin::Package::stage_built(directory, &wasm, &staged.path().join("package"))
            .map_err(|error| eyre!(error))?;
    crate::runtime::check_configuration_schema(&package).map_err(|error| eyre!(error))?;
    let receipt = mimir_plugin::InstallReceipt {
        requested: directory.display().to_string(),
        resolved: directory.display().to_string(),
        archive_sha256: None,
    };
    let package = runtime
        .plugin_engine()?
        .install_with_receipt(
            &package.package_path,
            &runtime.config_store().agent_dir().join("plugins"),
            Some(&receipt),
        )
        .map_err(|error| eyre!(error))?;
    Ok(package.id)
}

/// Uses Cargo's own report so workspaces with several plugins and renamed crates resolve correctly.
async fn build(directory: &Path, locked: bool) -> Result<PathBuf> {
    let mut command = tokio::process::Command::new("cargo");
    command.args([
        "build",
        "--release",
        "--target",
        TARGET,
        "--message-format=json-render-diagnostics",
    ]);
    if locked {
        command.arg("--locked");
    }
    let output = command
        .current_dir(directory)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::inherit())
        .kill_on_drop(true)
        .output()
        .await?;
    if !output.status.success() {
        bail!("build failed; fix the errors above and save again");
    }
    let manifest = directory.join("Cargo.toml");
    component_artifact(&String::from_utf8_lossy(&output.stdout), &manifest)
        .ok_or_else(|| eyre!("{} built no cdylib component", manifest.display()))
}

fn component_artifact(messages: &str, manifest: &Path) -> Option<PathBuf> {
    messages
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|message| {
            message["reason"] == "compiler-artifact"
                && message["manifest_path"].as_str().map(Path::new) == Some(manifest)
        })
        .flat_map(|message| message["filenames"].as_array().cloned().unwrap_or_default())
        .filter_map(|file| file.as_str().map(PathBuf::from))
        .find(|file| {
            file.extension()
                .is_some_and(|extension| extension == "wasm")
        })
}

/// Run in the project so its `rust-toolchain.toml` applies.
fn target_installed(directory: &Path) -> bool {
    std::process::Command::new("rustc")
        .args(["--print", "target-libdir", "--target", TARGET])
        .current_dir(directory)
        .output()
        .is_ok_and(|output| {
            output.status.success()
                && Path::new(String::from_utf8_lossy(&output.stdout).trim()).is_dir()
        })
}

fn slug(name: &str) -> String {
    let slug = name
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() {
                character.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect::<String>()
        .trim_matches('-')
        .to_string();
    if slug.starts_with(|character: char| character.is_ascii_digit()) {
        format!("plugin-{slug}")
    } else {
        slug
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn new_projects_carry_no_template_license_header() {
        let temp = tempfile::tempdir().unwrap();
        let directory = temp.path().join("my-plugin");
        super::new_project(&directory, None).unwrap();
        for file in [
            "Cargo.toml",
            "mimir-plugin.toml",
            "src/lib.rs",
            "README.md",
            ".gitignore",
        ] {
            let text = std::fs::read_to_string(directory.join(file)).unwrap();
            for mark in ["SPDX", "Copyright", "Unsloth", "AGPL"] {
                assert!(!text.contains(mark), "{file} carries {mark}:\n{text}");
            }
        }
        let lib = std::fs::read_to_string(directory.join("src/lib.rs")).unwrap();
        assert!(lib.starts_with("use mimir_plugin_sdk::"), "{lib}");
        let cargo: toml::Table =
            toml::from_str(&std::fs::read_to_string(directory.join("Cargo.toml")).unwrap())
                .unwrap();
        assert_eq!(cargo["package"]["name"].as_str(), Some("my-plugin"));
        let manifest = std::fs::read_to_string(directory.join("mimir-plugin.toml")).unwrap();
        assert!(manifest.starts_with("manifest_version = 1"), "{manifest}");
        assert!(manifest.contains("id = \"local.my-plugin\""), "{manifest}");
    }
}
