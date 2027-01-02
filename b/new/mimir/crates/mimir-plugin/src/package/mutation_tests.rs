// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::*;

const ID: &str = "dev.example.selected";

fn package(path: &Path, id: &str, version: &str) {
    fs::create_dir_all(path).unwrap();
    fs::write(
        path.join(MANIFEST_FILE_NAME),
        format!(
            "manifest_version = 1\nid = {id:?}\nversion = {version:?}\nartifact = \"plugin.wasm\"\n"
        ),
    )
    .unwrap();
    fs::write(
        path.join("plugin.wasm"),
        mimir_test_support::guest("tool_catalog"),
    )
    .unwrap();
}

#[test]
fn built_package_rejects_artifact_escape_before_writing() {
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("source");
    package(&source, ID, "1.0.0");
    let manifest = fs::read_to_string(source.join(MANIFEST_FILE_NAME)).unwrap();
    for artifact in [
        "../escaped.wasm".to_string(),
        temp.path().join("absolute.wasm").display().to_string(),
    ] {
        fs::write(
            source.join(MANIFEST_FILE_NAME),
            manifest.replace("plugin.wasm", &artifact.replace('\\', "\\\\")),
        )
        .unwrap();
        let staged = temp.path().join("staged");
        assert!(Package::stage_built(&source, &source.join("plugin.wasm"), &staged).is_err());
        assert!(!temp.path().join("escaped.wasm").exists());
        assert!(!temp.path().join("absolute.wasm").exists());
        assert!(
            !staged.exists(),
            "invalid manifest cannot write staging bytes"
        );
    }
}

#[test]
fn built_package_preserves_assets_without_build_or_repository_bytes() {
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("source");
    package(&source, ID, "1.0.0");
    let manifest = fs::read_to_string(source.join(MANIFEST_FILE_NAME)).unwrap();
    fs::write(
        source.join(MANIFEST_FILE_NAME),
        manifest + "assets = [\"assets\", \"license.txt\"]\n",
    )
    .unwrap();
    fs::write(source.join("license.txt"), b"license").unwrap();
    fs::create_dir(source.join("assets")).unwrap();
    fs::write(source.join("assets/recipe.json"), b"asset").unwrap();
    fs::create_dir(source.join("target")).unwrap();
    fs::write(source.join("target/build-cache"), b"cache").unwrap();
    fs::create_dir(source.join(".git")).unwrap();
    fs::write(source.join(".git/config"), b"repository").unwrap();
    let staged = temp.path().join("staged");
    let built = temp.path().join("built.wasm");
    fs::write(&built, mimir_test_support::guest("tool_catalog")).unwrap();
    Package::stage_built(&source, &built, &staged).unwrap();
    assert_eq!(
        fs::read(staged.join("assets/recipe.json")).unwrap(),
        b"asset"
    );
    assert_eq!(
        fs::read(staged.join("plugin.wasm")).unwrap(),
        fs::read(built).unwrap()
    );
    assert_eq!(fs::read(staged.join("license.txt")).unwrap(), b"license");
    assert!(!staged.join("target").exists());
    assert!(!staged.join(".git").exists());
}

#[test]
fn regression_built_package_defaults_to_manifest_and_artifact() {
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("source");
    package(&source, ID, "1.0.0");
    for directory in ["src", "node_modules", ".cache", "assets"] {
        fs::create_dir(source.join(directory)).unwrap();
        fs::write(source.join(directory).join("unlisted"), b"not payload").unwrap();
    }
    let staged = temp.path().join("staged");
    Package::stage_built(&source, &source.join("plugin.wasm"), &staged).unwrap();
    let mut entries = fs::read_dir(&staged)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect::<Vec<_>>();
    entries.sort();
    assert_eq!(entries, [MANIFEST_FILE_NAME, "plugin.wasm"]);
}

#[cfg(unix)]
#[test]
fn regression_built_package_ignores_unlisted_symlinks_and_unreadable_cache() {
    use std::os::unix::fs::{PermissionsExt, symlink};

    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("source");
    package(&source, ID, "1.0.0");
    symlink("missing", source.join("result")).unwrap();
    fs::create_dir(source.join(".cache")).unwrap();
    fs::set_permissions(source.join(".cache"), fs::Permissions::from_mode(0o0)).unwrap();
    let staged = temp.path().join("staged");
    let result = Package::stage_built(&source, &source.join("plugin.wasm"), &staged);
    fs::set_permissions(source.join(".cache"), fs::Permissions::from_mode(0o700)).unwrap();
    result.unwrap();
    assert!(!staged.join("result").exists());
    assert!(!staged.join(".cache").exists());
}

#[test]
fn regression_built_package_rejects_unsafe_or_ambiguous_assets_before_writing() {
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("source");
    package(&source, ID, "1.0.0");
    fs::create_dir_all(source.join("assets/nested")).unwrap();
    fs::write(source.join("assets/nested/file"), b"asset").unwrap();
    let manifest = fs::read_to_string(source.join(MANIFEST_FILE_NAME)).unwrap();
    let declarations = [
        vec![""],
        vec!["."],
        vec![".."],
        vec!["../outside"],
        vec!["/absolute"],
        vec!["assets/../assets"],
        vec!["assets/./nested"],
        vec!["assets//nested"],
        vec!["assets/"],
        vec!["assets."],
        vec!["assets "],
        vec!["assets", "ASSETS"],
        vec!["assets\\nested"],
        vec!["C:relative"],
        vec!["*.json"],
        vec!["assets", "assets"],
        vec!["assets", "assets/nested"],
        vec!["assets/nested", "assets"],
        vec![MANIFEST_FILE_NAME],
        vec!["mimir-plugin.toml/child"],
        vec!["plugin.wasm"],
        vec!["plugin.wasm/child"],
        vec![INSTALL_RECEIPT_FILE_NAME],
        vec![".mimir-install.json/child"],
        vec!["missing"],
    ];
    for assets in declarations {
        let list = toml::Value::try_from(&assets).unwrap();
        fs::write(
            source.join(MANIFEST_FILE_NAME),
            format!("{manifest}assets = {list}\n"),
        )
        .unwrap();
        let staged = temp.path().join("staged");
        let result = Package::stage_built(&source, &source.join("plugin.wasm"), &staged);
        assert!(result.is_err(), "accepted assets {assets:?}");
        assert!(!staged.exists(), "wrote bytes for assets {assets:?}");
    }
    fs::write(
        source.join(MANIFEST_FILE_NAME),
        format!(
            "{}assets = [\"assets\"]\n",
            manifest.replace("plugin.wasm", "assets/plugin.wasm")
        ),
    )
    .unwrap();
    let staged = temp.path().join("staged");
    assert!(Package::stage_built(&source, &source.join("plugin.wasm"), &staged).is_err());
    assert!(!staged.exists(), "artifact ancestor cannot be an asset");
}

#[cfg(unix)]
#[test]
fn regression_built_package_rejects_declared_symlinks_before_writing() {
    use std::os::unix::fs::symlink;

    for asset in ["link", "link/file", "assets"] {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source");
        package(&source, ID, "1.0.0");
        fs::create_dir(source.join("real")).unwrap();
        fs::write(source.join("real/file"), b"asset").unwrap();
        symlink("real", source.join("link")).unwrap();
        fs::create_dir(source.join("assets")).unwrap();
        symlink("../real/file", source.join("assets/linked")).unwrap();
        let manifest = fs::read_to_string(source.join(MANIFEST_FILE_NAME)).unwrap();
        fs::write(
            source.join(MANIFEST_FILE_NAME),
            format!("{manifest}assets = [{asset:?}]\n"),
        )
        .unwrap();
        let staged = temp.path().join("staged");
        assert!(Package::stage_built(&source, &source.join("plugin.wasm"), &staged).is_err());
        assert!(!staged.exists());
    }
}

#[cfg(unix)]
#[test]
fn regression_built_package_normalizes_artifact_and_preserves_source_permissions() {
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("source");
    package(&source, ID, "1.0.0");
    let manifest = fs::read_to_string(source.join(MANIFEST_FILE_NAME)).unwrap();
    fs::write(
        source.join(MANIFEST_FILE_NAME),
        format!(
            "{}assets = [\"assets\"]\n",
            manifest.replace("plugin.wasm", "obsolete/../dist/plugin.wasm")
        ),
    )
    .unwrap();
    fs::create_dir(source.join("dist")).unwrap();
    fs::write(source.join("dist/plugin.wasm"), b"stale build").unwrap();
    fs::set_permissions(
        source.join("dist/plugin.wasm"),
        fs::Permissions::from_mode(0o0),
    )
    .unwrap();
    fs::create_dir(source.join("assets")).unwrap();
    fs::write(source.join("assets/file"), b"asset").unwrap();
    fs::set_permissions(
        source.join("assets/file"),
        fs::Permissions::from_mode(0o400),
    )
    .unwrap();
    let built = source.join("plugin.wasm");
    fs::set_permissions(&built, fs::Permissions::from_mode(0o444)).unwrap();
    let staged = temp.path().join("staged");
    let result = Package::stage_built(&source, &built, &staged);
    assert_eq!(
        fs::metadata(source.join("dist/plugin.wasm"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0
    );
    fs::set_permissions(
        source.join("dist/plugin.wasm"),
        fs::Permissions::from_mode(0o600),
    )
    .unwrap();
    let package = result.unwrap();
    assert_eq!(
        package.artifact,
        fs::canonicalize(staged.join("dist/plugin.wasm")).unwrap()
    );
    assert_eq!(
        fs::read(&package.artifact).unwrap(),
        mimir_test_support::guest("tool_catalog")
    );
    for (path, mode) in [
        (source.join("assets/file"), 0o400),
        (built, 0o444),
        (staged.join("assets/file"), 0o400),
        (package.artifact, 0o444),
    ] {
        assert_eq!(
            fs::metadata(path).unwrap().permissions().mode() & 0o777,
            mode
        );
    }
    assert!(!staged.join("obsolete").exists());
}

#[cfg(unix)]
#[test]
fn regression_unreadable_old_asset_does_not_block_remove_or_reinstall() {
    use std::os::unix::fs::PermissionsExt;

    let runtime = PluginRuntime::new(None).unwrap();
    for remove in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let catalog = temp.path().join("catalog");
        let selected = catalog.join("manual");
        let source = temp.path().join("source");
        package(&selected, ID, "1.0.0");
        package(&source, ID, "2.0.0");
        let asset = selected.join("unreadable");
        fs::write(&asset, b"old unrelated asset").unwrap();
        fs::set_permissions(&asset, fs::Permissions::from_mode(0o0)).unwrap();
        assert_eq!(
            fs::read(&asset).unwrap_err().kind(),
            std::io::ErrorKind::PermissionDenied,
            "run this regression as a non-root user"
        );
        let receipt = InstallReceipt {
            requested: "source".into(),
            resolved: "source".into(),
            archive_sha256: None,
        };
        let result = if remove {
            runtime.remove_package(ID, &catalog)
        } else {
            runtime
                .install_with_receipt(&source, &catalog, Some(&receipt))
                .map(|_| ())
        };
        if asset.exists() {
            fs::set_permissions(&asset, fs::Permissions::from_mode(0o600)).unwrap();
        }
        result.unwrap();
        assert!(!temp.path().join(".catalog.transaction").exists());
        if remove {
            assert!(!selected.exists());
        } else {
            assert_version(&selected, "2.0.0");
            assert_eq!(InstallReceipt::read(&selected).unwrap(), Some(receipt));
            assert!(!asset.exists());
        }
    }
}

#[cfg(unix)]
#[test]
fn unreadable_predecessor_keeps_permissions_through_crash_recovery() {
    use std::os::unix::fs::PermissionsExt;

    for point in ["staged", "displaced", "published", "committed"] {
        let temp = tempfile::tempdir().unwrap();
        let selected = temp.path().join("catalog/manual");
        package(&selected, ID, "1.0.0");
        package(&temp.path().join("source"), ID, "2.0.0");
        fs::write(selected.join("asset"), b"original").unwrap();
        fs::set_permissions(selected.join("asset"), fs::Permissions::from_mode(0o0)).unwrap();
        crash_at(temp.path(), "install", point);
        for _ in 0..2 {
            let scan = CatalogScan::scan(&temp.path().join("catalog"));
            assert!(scan.diagnostics.is_empty(), "{:?}", scan.diagnostics);
            assert_version(
                &selected,
                if point == "committed" {
                    "2.0.0"
                } else {
                    "1.0.0"
                },
            );
            if point != "committed" {
                assert_eq!(
                    fs::metadata(selected.join("asset"))
                        .unwrap()
                        .permissions()
                        .mode()
                        & 0o777,
                    0
                );
            }
            assert!(!temp.path().join(".catalog.transaction").exists());
        }
        if point != "committed" {
            fs::set_permissions(selected.join("asset"), fs::Permissions::from_mode(0o600)).unwrap();
            assert_eq!(fs::read(selected.join("asset")).unwrap(), b"original");
        }
    }
}

#[cfg(windows)]
#[test]
fn readonly_built_package_stages_declared_assets_without_source_changes() {
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("source");
    package(&source, ID, "1.0.0");
    let manifest = fs::read_to_string(source.join(MANIFEST_FILE_NAME)).unwrap();
    fs::write(
        source.join(MANIFEST_FILE_NAME),
        format!(
            "{}assets = [\"assets\"]\n",
            manifest.replace("plugin.wasm", "obsolete/../dist/plugin.wasm")
        ),
    )
    .unwrap();
    fs::create_dir(source.join("assets")).unwrap();
    fs::write(source.join("assets/file"), b"asset").unwrap();
    let paths = [MANIFEST_FILE_NAME, "plugin.wasm", "assets/file"];
    for name in paths {
        let path = source.join(name);
        let mut permissions = fs::metadata(&path).unwrap().permissions();
        permissions.set_readonly(true);
        fs::set_permissions(path, permissions).unwrap();
    }
    let staged = temp.path().join("staged");
    let result = Package::stage_built(&source, &source.join("plugin.wasm"), &staged);
    for name in paths {
        let path = source.join(name);
        let mut permissions = fs::metadata(&path).unwrap().permissions();
        assert!(permissions.readonly());
        permissions.set_readonly(false);
        fs::set_permissions(path, permissions).unwrap();
    }
    let package = result.unwrap();
    assert_eq!(
        fs::read(&package.artifact).unwrap(),
        mimir_test_support::guest("tool_catalog")
    );
    assert_eq!(fs::read(staged.join("assets/file")).unwrap(), b"asset");
    for name in [MANIFEST_FILE_NAME, "dist/plugin.wasm", "assets/file"] {
        let path = staged.join(name);
        let mut permissions = fs::metadata(&path).unwrap().permissions();
        assert!(permissions.readonly());
        permissions.set_readonly(false);
        fs::set_permissions(path, permissions).unwrap();
    }
    assert!(!staged.join("obsolete").exists());
}

#[cfg(windows)]
#[test]
fn regression_readonly_package_sources_and_old_assets_support_mutations() {
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("source");
    let catalog = temp.path().join("catalog");
    package(&source, ID, "1.0.0");
    fs::write(source.join("asset"), b"asset").unwrap();
    fs::write(source.join(INSTALL_RECEIPT_FILE_NAME), b"untrusted receipt").unwrap();
    let names = [
        MANIFEST_FILE_NAME,
        "plugin.wasm",
        "asset",
        INSTALL_RECEIPT_FILE_NAME,
    ];
    for name in names {
        let path = source.join(name);
        let mut permissions = fs::metadata(&path).unwrap().permissions();
        permissions.set_readonly(true);
        fs::set_permissions(path, permissions).unwrap();
    }
    let runtime = PluginRuntime::new(None).unwrap();
    let receipt = InstallReceipt {
        requested: "host".into(),
        resolved: "host".into(),
        archive_sha256: None,
    };
    let result = (|| -> Result<(), String> {
        let installed = runtime.install_with_receipt(&source, &catalog, Some(&receipt))?;
        assert_eq!(
            InstallReceipt::read(&installed.package_path).unwrap(),
            Some(receipt.clone())
        );
        for name in [MANIFEST_FILE_NAME, "plugin.wasm", "asset"] {
            assert!(
                fs::metadata(installed.package_path.join(name))
                    .unwrap()
                    .permissions()
                    .readonly()
            );
        }
        runtime.install_with_receipt(&source, &catalog, None)?;
        assert_eq!(InstallReceipt::read(&installed.package_path).unwrap(), None);
        runtime.remove_package(ID, &catalog)?;
        Ok(())
    })();
    for name in names {
        let path = source.join(name);
        let mut permissions = fs::metadata(&path).unwrap().permissions();
        assert!(permissions.readonly());
        permissions.set_readonly(false);
        fs::set_permissions(path, permissions).unwrap();
    }
    result.unwrap();
    assert!(!catalog.join(ID).exists());
    assert!(!temp.path().join(".catalog.transaction").exists());
}

#[cfg(windows)]
#[test]
fn regression_readonly_predecessor_keeps_attributes_through_crash_recovery() {
    for point in ["staged", "displaced", "published", "committed"] {
        let temp = tempfile::tempdir().unwrap();
        let selected = temp.path().join("catalog/manual");
        package(&selected, ID, "1.0.0");
        let source = temp.path().join("source");
        package(&source, ID, "2.0.0");
        fs::write(source.join("asset"), b"replacement").unwrap();
        let mut permissions = fs::metadata(source.join("asset")).unwrap().permissions();
        permissions.set_readonly(true);
        fs::set_permissions(source.join("asset"), permissions).unwrap();
        fs::write(selected.join("asset"), b"original").unwrap();
        let mut permissions = fs::metadata(selected.join("asset")).unwrap().permissions();
        permissions.set_readonly(true);
        fs::set_permissions(selected.join("asset"), permissions).unwrap();
        crash_at(temp.path(), "install", point);
        for _ in 0..2 {
            let scan = CatalogScan::scan(&temp.path().join("catalog"));
            assert!(scan.diagnostics.is_empty(), "{:?}", scan.diagnostics);
            assert_version(
                &selected,
                if point == "committed" {
                    "2.0.0"
                } else {
                    "1.0.0"
                },
            );
            assert_eq!(
                fs::read(selected.join("asset")).unwrap(),
                if point == "committed" {
                    b"replacement".as_slice()
                } else {
                    b"original".as_slice()
                }
            );
            assert!(
                fs::metadata(selected.join("asset"))
                    .unwrap()
                    .permissions()
                    .readonly()
            );
            assert!(!temp.path().join(".catalog.transaction").exists());
        }
        let mut permissions = fs::metadata(source.join("asset")).unwrap().permissions();
        assert!(permissions.readonly());
        permissions.set_readonly(false);
        fs::set_permissions(source.join("asset"), permissions).unwrap();
        PluginRuntime::new(None)
            .unwrap()
            .remove_package(ID, &temp.path().join("catalog"))
            .unwrap();
    }
}

#[test]
fn publication_crash_child() {
    let Ok(root) = std::env::var("MIMIR_TEST_PUBLICATION_ROOT") else {
        return;
    };
    let root = Path::new(&root);
    match std::env::var("MIMIR_TEST_PUBLICATION_ACTION").as_deref() {
        Ok("remove") => PluginRuntime::new(None)
            .unwrap()
            .remove_package(ID, &root.join("catalog"))
            .unwrap(),
        Ok("recover") => {
            let _ = CatalogScan::scan(&root.join("catalog"));
        }
        Ok("error") => {
            let error = PluginRuntime::new(None)
                .unwrap()
                .install_with_receipt(&root.join("source"), &root.join("catalog"), None)
                .unwrap_err();
            assert!(
                error.contains("injected package publication failure"),
                "{error}"
            );
        }
        _ => {
            PluginRuntime::new(None)
                .unwrap()
                .install_with_receipt(&root.join("source"), &root.join("catalog"), None)
                .unwrap();
        }
    }
}

#[test]
fn publication_error_uses_restart_recovery_and_releases_the_catalog() {
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("catalog");
    let selected = catalog.join("manual");
    package(&selected, ID, "1.0.0");
    fs::write(selected.join("asset"), b"previous").unwrap();
    package(&temp.path().join("source"), ID, "2.0.0");
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "package::mutation_tests::publication_crash_child",
            "--nocapture",
        ])
        .env("MIMIR_TEST_PUBLICATION_ROOT", temp.path())
        .env("MIMIR_TEST_PUBLICATION_ACTION", "error")
        .env("MIMIR_TEST_PUBLICATION_FAILURE", "published")
        .status()
        .unwrap();
    assert!(status.success());
    assert!(CatalogScan::scan(&catalog).diagnostics.is_empty());
    assert_version(&selected, "1.0.0");
    assert_eq!(fs::read(selected.join("asset")).unwrap(), b"previous");
    assert!(!temp.path().join(".catalog.transaction").exists());
    PluginRuntime::new(None)
        .unwrap()
        .install_with_receipt(&temp.path().join("source"), &catalog, None)
        .unwrap();
    assert_version(&selected, "2.0.0");
}

#[test]
fn interrupted_publication_restores_the_manual_package_on_discovery() {
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("catalog");
    let selected = catalog.join("manual");
    package(&selected, ID, "1.0.0");
    package(&temp.path().join("source"), ID, "2.0.0");
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "package::mutation_tests::publication_crash_child",
            "--nocapture",
        ])
        .env("MIMIR_TEST_PUBLICATION_ROOT", temp.path())
        .env("MIMIR_TEST_PUBLICATION_INTERRUPT", "displaced")
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(73));
    for _ in 0..2 {
        let scan = CatalogScan::scan(&catalog);
        assert!(scan.diagnostics.is_empty(), "{:?}", scan.diagnostics);
        assert_eq!(
            scan.packages.len(),
            1,
            "interrupted update retains its known-good package"
        );
        assert_eq!(
            scan.packages[0].package_path,
            fs::canonicalize(&selected).unwrap()
        );
        assert_version(&selected, "1.0.0");
    }
}

fn crash_at(root: &Path, action: &str, point: &str) {
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "package::mutation_tests::publication_crash_child",
            "--nocapture",
        ])
        .env("MIMIR_TEST_PUBLICATION_ROOT", root)
        .env("MIMIR_TEST_PUBLICATION_ACTION", action)
        .env("MIMIR_TEST_PUBLICATION_INTERRUPT", point)
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(73), "{action} at {point}");
}

#[test]
fn every_publication_crash_point_converges_on_repeated_discovery() {
    for action in ["install", "remove"] {
        for point in [
            "opened",
            "intent",
            "staged",
            "displaced",
            "published",
            "committed",
            "cleaned",
            "intent_removed",
        ] {
            let temp = tempfile::tempdir().unwrap();
            let catalog = temp.path().join("catalog");
            let selected = catalog.join("manual");
            package(&selected, ID, "1.0.0");
            package(&temp.path().join("source"), ID, "2.0.0");
            crash_at(temp.path(), action, point);
            let committed = matches!(point, "committed" | "cleaned" | "intent_removed");
            for _ in 0..2 {
                let scan = CatalogScan::scan(&catalog);
                assert!(
                    scan.diagnostics.is_empty(),
                    "{action}/{point}: {:?}",
                    scan.diagnostics
                );
                if action == "remove" && committed {
                    assert!(scan.packages.is_empty());
                } else {
                    assert_eq!(scan.packages.len(), 1, "{action}/{point}");
                    assert_version(
                        &selected,
                        if action == "install" && committed {
                            "2.0.0"
                        } else {
                            "1.0.0"
                        },
                    );
                }
                assert!(!temp.path().join(".catalog.transaction").exists());
            }
        }
    }
}

#[test]
fn new_install_and_interrupted_recovery_converge() {
    for point in [
        "opened",
        "intent",
        "staged",
        "displaced",
        "published",
        "committed",
        "cleaned",
        "intent_removed",
    ] {
        let temp = tempfile::tempdir().unwrap();
        let catalog = temp.path().join("catalog");
        package(&temp.path().join("source"), ID, "2.0.0");
        crash_at(temp.path(), "install", point);
        for _ in 0..2 {
            let scan = CatalogScan::scan(&catalog);
            assert!(
                scan.diagnostics.is_empty(),
                "{point}: {:?}",
                scan.diagnostics
            );
            assert_eq!(
                scan.packages.len(),
                usize::from(matches!(point, "committed" | "cleaned" | "intent_removed"))
            );
        }
    }
    for point in ["rollback_discarded", "rollback_restored", "cleaned"] {
        let temp = tempfile::tempdir().unwrap();
        let catalog = temp.path().join("catalog");
        let selected = catalog.join("manual");
        package(&selected, ID, "1.0.0");
        package(&temp.path().join("source"), ID, "2.0.0");
        crash_at(temp.path(), "install", "published");
        crash_at(temp.path(), "recover", point);
        for _ in 0..2 {
            assert!(CatalogScan::scan(&catalog).diagnostics.is_empty());
            assert_version(&selected, "1.0.0");
        }
    }
}

#[test]
fn fresh_mutations_recover_before_replacement_and_do_not_order_by_version() {
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("catalog");
    let selected = catalog.join("manual");
    let source = temp.path().join("source");
    package(&selected, ID, "2.0.0");
    package(&source, ID, "2.0.0");
    crash_at(temp.path(), "install", "displaced");
    let runtime = PluginRuntime::new(None).unwrap();
    for version in ["2.0.0", "1.0.0"] {
        package(&source, ID, version);
        fs::write(source.join("asset"), version).unwrap();
        let installed = runtime
            .install_with_receipt(&source, &catalog, None)
            .unwrap();
        assert_eq!(installed.package_path, fs::canonicalize(&selected).unwrap());
        assert_version(&selected, version);
        assert_eq!(fs::read_to_string(selected.join("asset")).unwrap(), version);
    }
    crash_at(temp.path(), "install", "published");
    runtime.remove_package(ID, &catalog).unwrap();
    assert!(CatalogScan::scan(&catalog).packages.is_empty());
}

#[test]
fn malformed_journal_retains_displaced_bytes_and_reports_catalog_failure() {
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("catalog");
    let selected = catalog.join("manual");
    package(&selected, ID, "1.0.0");
    package(&temp.path().join("source"), ID, "2.0.0");
    crash_at(temp.path(), "install", "displaced");
    let journal = temp.path().join(".catalog.transaction");
    let original = fs::read(journal.join("intent.json")).unwrap();
    fs::write(journal.join("intent.json"), b"not json").unwrap();
    for _ in 0..2 {
        let scan = CatalogScan::scan(&catalog);
        assert_eq!(scan.diagnostics.len(), 1);
        assert_eq!(scan.diagnostics[0].stage, DiagnosticStage::Catalog);
        assert!(
            scan.diagnostics[0]
                .message
                .contains("invalid package journal")
        );
        assert_version(&journal.join("previous"), "1.0.0");
        assert_version(&journal.join("candidate"), "2.0.0");
    }
    fs::write(journal.join("intent.json"), original).unwrap();
    assert!(CatalogScan::scan(&catalog).diagnostics.is_empty());
    assert_version(&selected, "1.0.0");
}

fn assert_version(path: &Path, version: &str) {
    assert_eq!(
        validated_package(path).unwrap().version.to_string(),
        version
    );
}

#[test]
fn discovery_waits_for_the_catalog_lock() {
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("catalog");
    package(&catalog.join("manual"), ID, "1.0.0");
    let lock = installation::catalog_lock(&catalog).unwrap();
    let (started, ready) = std::sync::mpsc::channel();
    let (send, receive) = std::sync::mpsc::channel();
    let scan = std::thread::spawn(move || {
        started.send(()).unwrap();
        send.send(CatalogScan::scan(&catalog)).unwrap();
    });
    ready.recv().unwrap();
    let blocked = matches!(
        receive.recv_timeout(std::time::Duration::from_millis(50)),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout)
    );
    drop(lock);
    scan.join().unwrap();
    assert!(
        blocked,
        "discovery cannot observe a publication while its catalog lock is held"
    );
    let catalog = receive.recv().unwrap();
    assert!(catalog.diagnostics.is_empty());
    assert_eq!(catalog.packages.len(), 1);
    assert_eq!(catalog.packages[0].id, ID);
}

#[test]
fn update_preserves_manual_path_and_unrelated_basename_collision() {
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("catalog");
    let selected = catalog.join("manually-placed");
    let unrelated = catalog.join(ID);
    let source = temp.path().join("source");
    package(&selected, ID, "1.0.0");
    package(&unrelated, "dev.example.unrelated", "3.0.0");
    package(&source, ID, "2.0.0");
    fs::write(unrelated.join("private"), b"unrelated bytes").unwrap();

    let updated = PluginRuntime::new(None)
        .unwrap()
        .install_with_receipt(&source, &catalog, None)
        .unwrap();

    assert_eq!(updated.package_path, fs::canonicalize(&selected).unwrap());
    assert_version(&selected, "2.0.0");
    assert_version(&unrelated, "3.0.0");
    assert_eq!(
        fs::read(unrelated.join("private")).unwrap(),
        b"unrelated bytes"
    );
    let scan = CatalogScan::scan(&catalog);
    assert_eq!(scan.packages.len(), 2);
    assert!(scan.diagnostics.is_empty());
}

#[test]
fn mutations_reject_duplicate_identities_including_invalid_artifacts() {
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("catalog");
    let first = catalog.join(ID);
    let duplicate = catalog.join("manual-duplicate");
    let source = temp.path().join("source");
    package(&first, ID, "1.0.0");
    package(&duplicate, ID, "1.1.0");
    package(&source, ID, "2.0.0");
    let runtime = PluginRuntime::new(None).unwrap();
    let first_manifest = fs::read(first.join(MANIFEST_FILE_NAME)).unwrap();
    let duplicate_manifest = fs::read(duplicate.join(MANIFEST_FILE_NAME)).unwrap();

    for invalid_artifact in [false, true] {
        if invalid_artifact {
            fs::remove_file(duplicate.join("plugin.wasm")).unwrap();
        }
        assert!(
            runtime
                .remove_package(ID, &catalog)
                .unwrap_err()
                .contains("duplicate")
        );
        assert!(
            runtime
                .install_with_receipt(&source, &catalog, None)
                .unwrap_err()
                .contains("duplicate")
        );
        assert_eq!(
            fs::read(first.join(MANIFEST_FILE_NAME)).unwrap(),
            first_manifest
        );
        assert_eq!(
            fs::read(duplicate.join(MANIFEST_FILE_NAME)).unwrap(),
            duplicate_manifest
        );
    }
}

#[test]
fn mutations_never_claim_an_unrelated_destination() {
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("catalog");
    let occupied = catalog.join(ID);
    let source = temp.path().join("source");
    package(&source, ID, "2.0.0");
    let runtime = PluginRuntime::new(None).unwrap();

    package(&occupied, "dev.example.unrelated", "3.0.0");
    fs::write(occupied.join("private"), b"unrelated bytes").unwrap();
    for malformed in [false, true] {
        if malformed {
            fs::write(occupied.join(MANIFEST_FILE_NAME), b"malformed manifest").unwrap();
        }
        let manifest = fs::read(occupied.join(MANIFEST_FILE_NAME)).unwrap();
        assert!(runtime.remove_package(ID, &catalog).is_err());
        assert!(
            runtime
                .install_with_receipt(&source, &catalog, None)
                .is_err()
        );
        assert_eq!(
            fs::read(occupied.join(MANIFEST_FILE_NAME)).unwrap(),
            manifest
        );
        assert_eq!(
            fs::read(occupied.join("private")).unwrap(),
            b"unrelated bytes"
        );
    }
}

#[test]
fn failed_update_preserves_manually_placed_package_bytes() {
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("catalog");
    let selected = catalog.join("manually-placed");
    let source = temp.path().join("source");
    package(&selected, ID, "1.0.0");
    package(&source, ID, "2.0.0");
    fs::write(selected.join("private"), b"keep me").unwrap();
    fs::write(source.join("plugin.wasm"), b"invalid component").unwrap();
    let original = fs::read(selected.join("plugin.wasm")).unwrap();

    assert!(
        PluginRuntime::new(None)
            .unwrap()
            .install_with_receipt(&source, &catalog, None)
            .is_err()
    );

    assert_version(&selected, "1.0.0");
    assert_eq!(fs::read(selected.join("plugin.wasm")).unwrap(), original);
    assert_eq!(fs::read(selected.join("private")).unwrap(), b"keep me");
    assert!(!catalog.join(ID).exists());
}

#[cfg(unix)]
#[test]
fn mutations_reject_symlinked_catalog_package_and_manifest() {
    use std::os::unix::fs::symlink;

    let temp = tempfile::tempdir().unwrap();
    let outside = temp.path().join("outside");
    let source = temp.path().join("source");
    package(&outside.join(ID), ID, "1.0.0");
    package(&source, ID, "2.0.0");
    let runtime = PluginRuntime::new(None).unwrap();

    let root_link = temp.path().join("root-link");
    symlink(&outside, &root_link).unwrap();
    let catalog = temp.path().join("catalog");
    fs::create_dir(&catalog).unwrap();
    symlink(outside.join(ID), catalog.join(ID)).unwrap();
    let manifest_catalog = temp.path().join("manifest-catalog");
    fs::create_dir_all(manifest_catalog.join(ID)).unwrap();
    symlink(
        outside.join(ID).join(MANIFEST_FILE_NAME),
        manifest_catalog.join(ID).join(MANIFEST_FILE_NAME),
    )
    .unwrap();

    for root in [&root_link, &catalog, &manifest_catalog] {
        assert!(runtime.remove_package(ID, root).is_err());
        assert!(runtime.install_with_receipt(&source, root, None).is_err());
        assert_version(&outside.join(ID), "1.0.0");
    }
    assert!(
        fs::symlink_metadata(catalog.join(ID))
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert!(
        fs::symlink_metadata(manifest_catalog.join(ID).join(MANIFEST_FILE_NAME))
            .unwrap()
            .file_type()
            .is_symlink()
    );
}

#[cfg(unix)]
#[test]
fn staging_failure_preserves_manual_package_and_cleans_transaction() {
    use std::os::unix::fs::symlink;

    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("catalog");
    let selected = catalog.join("manual");
    let source = temp.path().join("source");
    package(&selected, ID, "1.0.0");
    package(&source, ID, "2.0.0");
    fs::write(selected.join("private"), b"keep me").unwrap();
    symlink(selected.join("private"), source.join("extra-link")).unwrap();

    let error = PluginRuntime::new(None)
        .unwrap()
        .install_with_receipt(&source, &catalog, None)
        .unwrap_err();

    assert!(error.contains("ordinary file or directory"));
    assert_version(&selected, "1.0.0");
    assert_eq!(fs::read(selected.join("private")).unwrap(), b"keep me");
    assert!(!catalog.join(ID).exists());
    assert!(!temp.path().join(".catalog.transaction").exists());
}

#[test]
fn manifest_metadata_is_optional_and_descriptive() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("described");
    package(&path, ID, "1.0.0");
    assert_eq!(
        validated_package(&path).unwrap().metadata,
        PackageMetadata::default()
    );

    let mut manifest = fs::read_to_string(path.join(MANIFEST_FILE_NAME)).unwrap();
    manifest.push_str(
        "name = \"Selected\"\ndescription = \"Does things.\"\nauthors = [\"Ada\"]\n\
         homepage = \"https://example.com\"\nlicense = \"MIT\"\nkeywords = [\"demo\"]\n",
    );
    fs::write(path.join(MANIFEST_FILE_NAME), &manifest).unwrap();
    let metadata = validated_package(&path).unwrap().metadata;
    assert_eq!(metadata.name.as_deref(), Some("Selected"));
    assert_eq!(metadata.authors, ["Ada"]);
    assert_eq!(metadata.keywords, ["demo"]);

    fs::write(
        path.join(MANIFEST_FILE_NAME),
        manifest + "lifetme = \"runtime\"\n",
    )
    .unwrap();
    assert!(
        validated_package(&path).is_err(),
        "a misspelled key is rejected"
    );
}
