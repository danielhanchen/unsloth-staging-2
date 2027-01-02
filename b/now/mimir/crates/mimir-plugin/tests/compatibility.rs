// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_plugin::{CarrierStage, FoundationHost, Frontend, Package, PluginRuntime};
use mimir_runtime::Context;

use std::sync::Arc;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/compatibility");

fn package(root: &std::path::Path, id: &str, bytes: &[u8]) -> Package {
    let package_path = root.join(id);
    std::fs::create_dir_all(&package_path).unwrap();
    let artifact = package_path.join("plugin.wasm");
    std::fs::write(&artifact, bytes).unwrap();
    Package {
        lifetime: mimir_plugin::PluginLifetime::Session,
        id: id.into(),
        version: semver::Version::new(1, 0, 0),
        artifact,
        frontends: vec![Frontend::Headless],
        configuration: None,
        configuration_schema: None,
        manifest_path: package_path.join("mimir-plugin.toml"),
        package_path,
        metadata: mimir_plugin::PackageMetadata::default(),
        services: mimir_plugin::PackageServices::default(),
    }
}

async fn activate(bytes: &[u8], expected_failure: Option<&str>) {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let guest = Arc::new(
        runtime
            .compile(&package(temp.path(), "example.compatibility", bytes))
            .unwrap()
            .instantiate()
            .unwrap(),
    );
    let context = Context::new();
    context
        .mount(Arc::new(FoundationHost::new(
            temp.path().join("state"),
            Frontend::Headless,
            "compatibility",
            temp.path(),
            mimir_tools::prompt_context::PromptContextRegistry::new(),
        )))
        .await
        .unwrap();
    let mount = context.mount(guest).await.unwrap();
    let failure = mount.failure().await;
    if let Some(expected) = expected_failure {
        let diagnostics = failure.expect("invalid guest must fail activation");
        assert!(
            diagnostics
                .iter()
                .any(|diagnostic| diagnostic.message().contains(expected)),
            "{diagnostics:?}"
        );
    } else {
        assert!(failure.is_none(), "{failure:?}");
    }
    context.shutdown().await;
}

#[tokio::test]
async fn activation_rejects_undropped_borrow_handles() {
    let source = include_str!("../src/carrier_tests/testdata/valid_component.wat")
        .replace("      local.get 0\n      call $drop-context", "");
    activate(
        &wat::parse_str(source).unwrap(),
        Some("borrow handles still remain at the end of the call"),
    )
    .await;
}

#[tokio::test]
async fn current_major_lifecycle_callbacks_link_and_activate_across_patch_and_minor() {
    let source = include_str!("../src/carrier_tests/testdata/valid_component.wat");
    for version in ["3.0.1", "3.1.0"] {
        // The import remains the host's 3.0.0.
        let source = source.replace("lifecycle@3.0.0", &format!("lifecycle@{version}"));
        activate(&wat::parse_str(source).unwrap(), None).await;
    }
}

#[test]
fn frozen_guest_admission_depends_on_consumed_contracts_not_author_version() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let bytes = wat::parse_str(include_str!(
        "../src/carrier_tests/testdata/valid_component.wat"
    ))
    .unwrap();
    for version in ["0.1.0", "1.0.0", "999.0.0"] {
        let package = package(temp.path(), "example.compatibility", &bytes);
        std::fs::write(&package.manifest_path, format!(
            "manifest_version = 1\nid = 'example.compatibility'\nversion = '{version}'\nartifact = 'plugin.wasm'\n"
        )).unwrap();
        let checked = runtime.check_package(&package.package_path).unwrap();
        assert_eq!(checked.package.version.to_string(), version);
        assert_eq!(
            checked.imported_interfaces,
            ["mimir:plugin-core/plugin-runtime@3.0.0"]
        );
        assert_eq!(
            checked.exported_interfaces,
            ["mimir:plugin-core/lifecycle@3.0.0"]
        );
        assert_eq!(runtime.live_instance_count(), 0);
    }
}

#[test]
fn current_major_structural_failures_reject_before_initialization() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    for (name, expected) in [
        ("missing-lifecycle", "missing export"),
        ("unsupported-callback", "unsupported Mimir callback"),
        ("changed-callback-signature", "invalid export `get-handler`"),
        ("resource-identity", "invalid export `get-handler`"),
    ] {
        let source =
            std::fs::read_to_string(format!("{FIXTURES}/source/negative/{name}.wat")).unwrap();
        let error = runtime
            .compile(&package(
                temp.path(),
                name,
                &wat::parse_str(source).unwrap(),
            ))
            .unwrap_err();
        assert_eq!(error.stage, CarrierStage::Linking, "{name}: {error}");
        assert!(error.message.contains(expected), "{name}: {error}");
        assert_eq!(runtime.live_instance_count(), 0);
    }
}
