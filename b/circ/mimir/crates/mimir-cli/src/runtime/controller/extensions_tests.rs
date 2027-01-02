// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::*;
use std::sync::Arc;

thread_local! {
    static SUBAGENTS_LOCK_BARRIER: std::cell::RefCell<Option<Arc<std::sync::Barrier>>> = const { std::cell::RefCell::new(None) };
}

// Thread-local, so parallel tests never inherit another test's barrier.
pub(super) fn before_subagents_lock() {
    SUBAGENTS_LOCK_BARRIER.with(|slot| {
        if let Some(barrier) = slot.borrow().as_ref() {
            barrier.wait();
            barrier.wait();
        }
    });
}

#[tokio::test]
async fn idle_reservation_obeys_exact_cancellation_lock_order() {
    let (controller, _temp) = fixture();
    let barrier = Arc::new(std::sync::Barrier::new(2));
    let (worker, cancellation_can_take_lifecycle) = {
        // Exact cancellation holds this mutex before taking lifecycle.
        let children = controller.subagents.lock().unwrap();
        let reserving = controller.clone();
        let rendezvous = barrier.clone();
        let worker = std::thread::spawn(move || {
            SUBAGENTS_LOCK_BARRIER.with(|slot| *slot.borrow_mut() = Some(rendezvous));
            drop(reserving.reserve_runtime_idle().unwrap());
            SUBAGENTS_LOCK_BARRIER.with(|slot| slot.borrow_mut().take());
        });
        barrier.wait();
        let can_take_lifecycle = controller.lifecycle.try_lock().is_ok();
        drop(children);
        (worker, can_take_lifecycle)
    };
    // The probe avoids an unrecoverable deadlock on the broken version.
    let cancellation = if cancellation_can_take_lifecycle {
        Some(controller.cancel_request("unknown").await)
    } else {
        None
    };
    barrier.wait();
    worker.join().unwrap();
    controller.shutdown().await.unwrap();
    assert!(
        cancellation_can_take_lifecycle,
        "reservation holds lifecycle while waiting for subagents: exact cancellation would deadlock"
    );
    assert!(!cancellation.unwrap().unwrap());
}

#[tokio::test]
async fn skill_body_edits_and_removal_stay_pending_until_apply() {
    let (controller, temp) = fixture();
    let directory = temp.path().join(".mimir/skills/projection-test");
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join("SKILL.md");
    let content =
        "---\nname: projection-test\ndescription: Test retained bodies\n---\n\nOriginal body\n";
    std::fs::write(&path, content).unwrap();
    controller.apply_extensions().await.unwrap();
    let row = |inventory: ExtensionInventory| {
        inventory
            .entries
            .into_iter()
            .find(|row| row.name == "projection-test")
            .unwrap()
    };
    assert_eq!(
        row(controller.extension_inventory().await).status,
        "available"
    );
    std::fs::write(&path, content.replace("Original", "Changed")).unwrap();
    assert_eq!(
        row(controller.extension_inventory().await).status,
        "pending apply"
    );
    controller.apply_extensions().await.unwrap();
    assert_eq!(
        row(controller.extension_inventory().await).status,
        "available"
    );
    std::fs::remove_file(&path).unwrap();
    assert_eq!(
        row(controller.extension_inventory().await).status,
        "pending removal"
    );
    controller.apply_extensions().await.unwrap();
    assert!(
        !controller
            .extension_inventory()
            .await
            .entries
            .iter()
            .any(|row| row.name == "projection-test")
    );
}

#[tokio::test]
async fn hook_projection_preserves_disabled_untrusted_and_revision_identity() {
    let (controller, temp) = fixture();
    let path = temp.path().join(".mimir/hooks.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(
        &path,
        serde_json::json!({"hooks": {"pre_tool_use": [
            {"name": "duplicate", "command": "echo first", "enabled": false},
            {"name": "duplicate", "command": "echo second", "enabled": false}
        ]}})
        .to_string(),
    )
    .unwrap();
    let rows = |inventory: ExtensionInventory| {
        inventory
            .entries
            .into_iter()
            .filter(|row| row.tab == ExtensionTab::Hooks && row.name == "duplicate")
            .collect::<Vec<_>>()
    };
    let pending = rows(controller.extension_inventory().await);
    assert_eq!(pending.len(), 2);
    assert_ne!(pending[0].id, pending[1].id);
    assert!(
        pending
            .iter()
            .all(|row| row.status == "pending apply" && !row.enabled)
    );
    controller.apply_extensions().await.unwrap();
    let applied = rows(controller.extension_inventory().await);
    assert!(
        applied
            .iter()
            .all(|row| row.status == "disabled" && !row.enabled)
    );
    assert_eq!(applied[0].id, pending[0].id);
    let edit = controller
        .extension_edit(&applied[0], ExtensionScope::Effective)
        .unwrap();
    let original = std::fs::read_to_string(&path).unwrap();
    std::fs::write(&path, format!("{original}\n")).unwrap();
    assert!(
        controller
            .save_extension(edit.clone(), edit.text())
            .await
            .is_err()
    );
    controller.config.lock().unwrap().settings.project_trusted = false;
    let untrusted = rows(controller.extension_inventory().await);
    assert!(
        untrusted
            .iter()
            .all(|row| row.status == "untrusted" && !row.editable)
    );
    assert_eq!(untrusted[0].id, applied[0].id);
}

#[tokio::test]
async fn skill_projection_preserves_shadowed_disabled_and_untrusted_rows() {
    let (controller, temp) = fixture();
    for directory in [
        ".mimir/skills/projection-duplicate",
        ".agents/skills/projection-duplicate",
    ] {
        let directory = temp.path().join(directory);
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(
            directory.join("SKILL.md"),
            "---\nname: projection-duplicate\ndescription: Duplicate source\n---\n\nBody\n",
        )
        .unwrap();
    }
    let settings = temp.path().join(".mimir/settings.json");
    std::fs::write(
        settings,
        serde_json::json!({"skills": {"projection-duplicate": {"enabled": false}}}).to_string(),
    )
    .unwrap();
    controller.apply_extensions().await.unwrap();
    let rows = |inventory: ExtensionInventory| {
        inventory
            .entries
            .into_iter()
            .filter(|row| row.name == "projection-duplicate")
            .collect::<Vec<_>>()
    };
    let applied = rows(controller.extension_inventory().await);
    assert_eq!(applied.len(), 2);
    assert_eq!(applied[0].status, "disabled");
    assert_eq!(applied[1].status, "shadowed");
    assert!(applied.iter().all(|row| !row.enabled));
    assert_ne!(applied[0].id, applied[1].id);
    controller.config.lock().unwrap().settings.project_trusted = false;
    let untrusted = rows(controller.extension_inventory().await);
    assert!(
        untrusted
            .iter()
            .all(|row| row.status == "untrusted" && !row.editable)
    );
    assert_eq!(untrusted[0].id, applied[0].id);
}

fn fixture() -> (std::sync::Arc<SessionController>, tempfile::TempDir) {
    let temp = tempfile::tempdir().unwrap();
    let mut config = crate::session::SessionConfig::with_id(temp.path(), "extensions");
    config.agent_dir = temp.path().join("agent");
    config.dir = temp.path().join("sessions");
    config.project_trusted = true;
    let runtime = crate::runtime::RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        crate::runtime::SessionFrontend::Tui,
    );
    let host = crate::runtime::SessionHost::for_test(config);
    (
        std::sync::Arc::new(SessionController::new(
            runtime,
            host,
            std::sync::Arc::new(std::sync::Mutex::new(
                tokio_util::sync::CancellationToken::new(),
            )),
        )),
        temp,
    )
}

#[tokio::test]
async fn mcp_commands_use_idle_admission_and_reload_only_mcp() {
    let (controller, temp) = fixture();
    let lease = controller.acquire_prompt().unwrap();
    assert!(controller.reload_mcp().await.is_err());
    assert!(controller.reconnect_mcp(None).await.is_err());
    assert!(!controller.prompt_cancel.lock().unwrap().is_cancelled());
    drop(lease);

    let hooks = temp.path().join(".mimir/hooks.json");
    std::fs::create_dir_all(hooks.parent().unwrap()).unwrap();
    std::fs::write(&hooks, "not JSON").unwrap();
    assert!(controller.apply_extensions().await.is_err());
    assert!(matches!(
        controller.reload_mcp().await.unwrap(),
        ExtensionOutcome::Applied { .. }
    ));
    assert!(matches!(
        controller.reconnect_mcp(None).await.unwrap(),
        ExtensionOutcome::Reconnected { .. }
    ));
}

#[tokio::test]
async fn inventory_opens_during_prompt_without_configuration_lock_or_cancellation() {
    let (controller, _temp) = fixture();
    let lease = controller.acquire_prompt().unwrap();
    let _boundary = controller.host_operation.lock().await;
    let inventory = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        controller.extension_inventory(),
    )
    .await
    .expect("inventory must not wait for prompt/configuration boundary");
    assert!(!inventory.entries.is_empty(), "bundled skill inventory");
    assert!(!controller.prompt_cancel.lock().unwrap().is_cancelled());
    assert!(controller.begin_extension_application().is_err());
    drop(lease);
}

#[tokio::test]
async fn application_admission_is_exclusive_and_reopens_on_drop() {
    let (controller, _temp) = fixture();
    let guard = controller.begin_extension_application().unwrap();
    assert!(controller.acquire_prompt().is_err());
    assert!(controller.begin_extension_application().is_err());
    drop(guard);
    assert!(controller.acquire_prompt().is_ok());
}

#[tokio::test]
async fn hook_save_while_busy_is_durable_but_does_not_cancel_or_apply() {
    let (controller, temp) = fixture();
    let edit = controller
        .extension_new(ExtensionTab::Hooks, ExtensionScope::Workspace)
        .unwrap();
    let lease = controller.acquire_prompt().unwrap();
    let message = controller
        .save_extension(edit.clone(), edit.text())
        .await
        .unwrap();
    assert!(matches!(
        message,
        crate::extensions::ExtensionOutcome::Saved { removed: false }
    ));
    assert!(temp.path().join(".mimir/hooks.json").exists());
    assert!(
        controller
            .apply_extensions()
            .await
            .unwrap_err()
            .contains("idle")
    );
    assert!(!controller.prompt_cancel.lock().unwrap().is_cancelled());
    drop(lease);
}

#[tokio::test]
async fn removal_confirmation_rejects_changed_hook_and_trust_revocation() {
    let (controller, temp) = fixture();
    let edit = controller
        .extension_new(ExtensionTab::Hooks, ExtensionScope::Workspace)
        .unwrap();
    controller
        .save_extension(edit.clone(), edit.text())
        .await
        .unwrap();
    let entry = controller
        .extension_inventory()
        .await
        .entries
        .into_iter()
        .find(|entry| entry.tab == ExtensionTab::Hooks)
        .unwrap();
    let confirmation = controller
        .extension_removal(&entry, ExtensionScope::Effective)
        .unwrap();
    let path = temp.path().join(".mimir/hooks.json");
    let original = std::fs::read_to_string(&path).unwrap();
    std::fs::write(&path, format!("{original}\n")).unwrap();
    assert!(controller.remove_extension(confirmation).await.is_err());
    let entry = controller
        .extension_inventory()
        .await
        .entries
        .into_iter()
        .find(|entry| entry.tab == ExtensionTab::Hooks)
        .unwrap();
    let confirmation = controller
        .extension_removal(&entry, ExtensionScope::Effective)
        .unwrap();
    controller.config.lock().unwrap().settings.project_trusted = false;
    assert!(
        controller
            .remove_extension(confirmation)
            .await
            .unwrap_err()
            .contains("trusted")
    );
    assert!(path.exists());
}

fn launched(agent: &std::path::Path, project: &std::path::Path) -> Arc<SessionController> {
    let store = crate::config::ConfigStore::from_agent_dir(agent);
    let (mut config, _) = crate::session::SessionConfig::for_cwd_with_launch_options(
        &store,
        project,
        None,
        crate::trust::ProjectTrustInteraction::Headless,
    );
    config.dir = agent.join("sessions");
    let runtime = crate::runtime::RuntimeHost::new(store, crate::runtime::SessionFrontend::Tui);
    let host = crate::runtime::SessionHost::for_test(config);
    Arc::new(SessionController::new(
        runtime,
        host,
        Arc::new(std::sync::Mutex::new(
            tokio_util::sync::CancellationToken::new(),
        )),
    ))
}

fn write_turn_hook(project: &std::path::Path, marker: &std::path::Path) {
    let command = if cfg!(windows) {
        format!("echo ran> {}", marker.display())
    } else {
        format!("echo ran > '{}'", marker.display())
    };
    let path = project.join(".mimir/hooks.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(
        &path,
        serde_json::json!({"hooks": {"turn_start": [{"name": "added", "command": command}]}})
            .to_string(),
    )
    .unwrap();
}

async fn apply_and_start_turn(
    controller: &SessionController,
    marker: &std::path::Path,
) -> (String, usize, bool) {
    let outcome = format!("{:?}", controller.apply_extensions().await);
    let guard = controller.host.lock().await;
    let host = guard.as_ref().unwrap();
    let applied = host.configured_hooks_snapshot().await.applied.len();
    mimir_agent::SessionEventEmitter::activity(
        host.observation_broker.clone(),
        host.session_config.id.clone(),
        "trust".into(),
    )
    .emit(mimir_agent::SessionEvent::Turn(
        mimir_agent::TurnEvent::Started { turn: 1 },
    ));
    drop(guard);
    for _ in 0..30 {
        if marker.exists() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    (outcome, applied, marker.exists())
}

#[tokio::test]
async fn hooks_added_to_a_folder_trusted_only_for_being_empty_are_skipped() {
    let temp = tempfile::tempdir().unwrap();
    let (agent, project) = (temp.path().join("agent"), temp.path().join("project"));
    std::fs::create_dir_all(&project).unwrap();
    let controller = launched(&agent, &project);
    assert!(controller.configuration().settings.project_trusted);

    let marker = temp.path().join("ran");
    write_turn_hook(&project, &marker);
    let (outcome, applied, ran) = apply_and_start_turn(&controller, &marker).await;
    assert_eq!(applied, 0, "{outcome}");
    assert!(!ran, "the added project hook ran");
    assert!(
        outcome.contains("because the project is not trusted"),
        "{outcome}"
    );

    let fresh = launched(&agent, &project);
    assert!(!fresh.configuration().settings.project_trusted);
    let (_, applied, ran) = apply_and_start_turn(&fresh, &marker).await;
    assert_eq!((applied, ran), (0, false));
}

#[tokio::test]
async fn hooks_added_to_an_explicitly_trusted_empty_folder_still_load() {
    let temp = tempfile::tempdir().unwrap();
    let (agent, project) = (temp.path().join("agent"), temp.path().join("project"));
    std::fs::create_dir_all(&project).unwrap();
    crate::trust::ProjectTrustStore::new(&agent)
        .set(&project, true)
        .unwrap();
    let controller = launched(&agent, &project);

    let marker = temp.path().join("ran");
    write_turn_hook(&project, &marker);
    let (outcome, applied, ran) = apply_and_start_turn(&controller, &marker).await;
    assert_eq!(applied, 1, "{outcome}");
    assert!(ran, "the trusted project hook did not run");
}
