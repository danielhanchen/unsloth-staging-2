// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_plugin::{
    FoundationHost, Frontend, HumanCommandRegistration, HumanCommandsService, Package,
    PluginRuntime,
};
use mimir_runtime::{ActivationScope, Component, ComponentResult, ComponentSpec, Context};
use std::sync::{Arc, Mutex};
struct Commands(HumanCommandsService);
#[async_trait::async_trait]
impl Component for Commands {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(mimir_plugin::HUMAN_COMMANDS_SERVICE)
    }
    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(mimir_plugin::HUMAN_COMMANDS_SERVICE, self.0.clone())
            .await?;
        Ok(())
    }
}
#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "one real activation exercises callback concurrency and the lifetime of owned work through retirement"
)]
async fn sdk_services_share_state_and_recover_owned_work() {
    let temp = tempfile::tempdir().unwrap();
    let artifact = temp.path().join("plugin.wasm");
    std::fs::write(&artifact, mimir_test_support::guest("sdk_lifecycle")).unwrap();
    let package = Package {
        lifetime: mimir_plugin::PluginLifetime::Session,
        id: "example.services".into(),
        version: semver::Version::new(1, 0, 0),
        artifact,
        frontends: vec![Frontend::Headless],
        configuration: None,
        configuration_schema: None,
        package_path: temp.path().into(),
        manifest_path: temp.path().join("plugin.json"),
        metadata: mimir_plugin::PackageMetadata::default(),
        services: mimir_plugin::PackageServices::default(),
    };
    let runtime = PluginRuntime::new(None).unwrap();
    let guest = Arc::new(runtime.compile(&package).unwrap().instantiate().unwrap());
    let commands = Arc::new(Mutex::new(Vec::new()));
    let registered = commands.clone();
    let retired = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let retirements = retired.clone();
    let service = HumanCommandsService::new(move |_, _, handler, descriptor, _, guest, _, _| {
        let mut commands = registered.lock().unwrap();
        let generation = commands.len() as u64 + 1;
        commands.push((generation, descriptor.name, handler, guest));
        let registered = registered.clone();
        let retirements = retirements.clone();
        Ok(HumanCommandRegistration::new(generation, move || {
            registered
                .lock()
                .unwrap()
                .retain(|(id, _, _, _)| *id != generation);
            retirements.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            async { Ok(()) }
        }))
    });
    let context = Context::new();
    context
        .mount(Arc::new(FoundationHost::new(
            temp.path().join("state"),
            Frontend::Headless,
            "sdk-smoke",
            temp.path(),
            mimir_tools::prompt_context::PromptContextRegistry::new(),
        )))
        .await
        .unwrap();
    context.mount(Arc::new(Commands(service))).await.unwrap();
    let mount = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        context.mount(guest.clone()),
    )
    .await
    .unwrap()
    .unwrap();
    assert!(
        mount.failure().await.is_none(),
        "{:?}",
        mount.failure().await
    );
    let mounted = std::sync::Arc::new(mount);
    guest.bind_mount(&mounted);
    for evidence in ["sdk-native.txt", "sdk-process.txt"] {
        let native = std::fs::read_to_string(temp.path().join(evidence)).unwrap();
        assert_eq!(
            std::path::Path::new(native.trim())
                .canonicalize()
                .unwrap_or_else(|error| panic!("{evidence}: {native:?}: {error}")),
            temp.path().canonicalize().unwrap()
        );
    }
    let registered = commands.lock().unwrap().clone();
    assert_eq!(retired.load(std::sync::atomic::Ordering::SeqCst), 1);
    let command = |name: &'static str, tail: &'static str| {
        let (generation, _, callback, guest) = registered
            .iter()
            .find(|(_, n, _, _)| n == name)
            .unwrap()
            .clone();
        async move {
            guest
                .execute_accepted_command(
                    callback,
                    generation,
                    name.into(),
                    tail.into(),
                    mimir_plugin::HumanCommandInvocation {
                        id: format!("sdk-command-{name}").into(),
                        session_id: Some("sdk-test-session".into()),
                        deadline: Some(
                            tokio::time::Instant::now() + std::time::Duration::from_secs(2),
                        ),
                    },
                )
                .await
        }
    };
    assert!(
        matches!(command("wait", "").await.unwrap(), mimir_plugin::human_command_handler::Outcome::Display(value) if value == "1")
    );
    let (first, second) = tokio::join!(command("status", ""), command("status", ""));
    assert!(
        matches!(first.unwrap(), mimir_plugin::human_command_handler::Outcome::Display(value) if value == "1")
    );
    assert!(
        matches!(second.unwrap(), mimir_plugin::human_command_handler::Outcome::Display(value) if value == "1")
    );
    command("start", "normal").await.unwrap();
    command("wait", "").await.unwrap();
    assert!(
        matches!(command("status", "").await.unwrap(), mimir_plugin::human_command_handler::Outcome::Display(value) if value == "2")
    );
    command("start", "pending").await.unwrap();
    let wait = command("wait", "");
    tokio::pin!(wait);
    // Spawning alone would let status run before the stalled command.
    assert!(futures::poll!(wait.as_mut()).is_pending());
    command("status", "").await.unwrap();
    assert!(futures::poll!(wait.as_mut()).is_pending());
    let stopped = command("stop", "").await;
    stopped.unwrap();
    assert!(mounted.failure().await.is_none());
    assert!(wait.await.is_err());
    let mut activity = runtime.service_activity();
    tokio::time::timeout(
        std::time::Duration::from_secs(2),
        activity.wait_for(|count| *count == 0),
    )
    .await
    .unwrap()
    .unwrap();
    command("start", "pending").await.unwrap();
    let waiting = tokio::spawn(command("wait", ""));
    command("status", "").await.unwrap();
    waiting.abort();
    let _ = waiting.await;
    assert_eq!(
        *runtime.service_activity().borrow(),
        1,
        "cancelling a wait leaves the service running"
    );
    command("drop", "").await.unwrap();
    tokio::time::timeout(
        std::time::Duration::from_secs(2),
        activity.wait_for(|count| *count == 0),
    )
    .await
    .unwrap()
    .unwrap();
    command("start", "pending").await.unwrap();
    assert_eq!(*runtime.service_activity().borrow(), 1);
    tokio::time::timeout(std::time::Duration::from_secs(5), context.shutdown())
        .await
        .unwrap();
    assert_eq!(runtime.live_instance_count(), 0);
    assert!(commands.lock().unwrap().is_empty());
    assert_eq!(
        retired.load(std::sync::atomic::Ordering::SeqCst),
        registered.len() + 1
    );
    assert_eq!(*runtime.service_activity().borrow(), 0);
}
