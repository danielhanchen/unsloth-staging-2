// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::super::*;
use super::support::*;
use serde_json::json;

use tokio::io::AsyncWriteExt;

#[tokio::test]
async fn cached_append_rejects_corrupted_durable_file() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    write_test_message_entry(&memory, "session-a", Message::user("first"), None)
        .await
        .unwrap();
    memory.tree_snapshot("session-a").await.unwrap();
    let before_projection = memory
        .project_session("session-a", SessionLeafTarget::Default)
        .await
        .expect("hot projection should be readable before corruption");
    let before_revision = memory
        .session_revision("session-a")
        .await
        .expect("hot revision should be readable before corruption");

    let path = temp.path().join("session-a.jsonl");
    let before = tokio::fs::read(&path).await.unwrap();
    let mut file = tokio::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .await
        .unwrap();
    file.write_all(b"{not valid json\n").await.unwrap();
    file.flush().await.unwrap();
    drop(file);
    let corrupted_bytes = tokio::fs::read(&path).await.unwrap();

    let error = write_test_message_entry(
        &memory,
        "session-a",
        Message::assistant("must not append"),
        None,
    )
    .await
    .expect_err("cached appends must validate the durable JSONL after locking");
    assert!(error.to_string().contains("not valid JSON"));
    assert_eq!(
        tokio::fs::read(&path).await.unwrap(),
        corrupted_bytes,
        "rejected append must preserve the exact corrupted durable bytes"
    );
    assert_eq!(&corrupted_bytes[..before.len()], before);
    assert!(
        !String::from_utf8(corrupted_bytes)
            .unwrap()
            .contains("must not append")
    );

    let (after_projection, after_revision) = {
        let cached = memory.cached.lock();
        let session = cached
            .get("session-a")
            .expect("rejected append must retain the hot cached session");
        let active_leaf = session
            .normalize_target(&SessionLeafTarget::Default)
            .expect("hot cached leaf must remain valid");
        let projection = session
            .projection("session-a", active_leaf)
            .expect("rejected append must preserve the hot cached projection");
        let revision = projection.revision();
        (projection, revision)
    };
    assert_eq!(after_revision, before_revision);
    assert_eq!(after_projection.revision(), before_projection.revision());
    assert_eq!(
        after_projection.model_messages,
        before_projection.model_messages
    );
    assert_eq!(
        after_projection.display_items,
        before_projection.display_items
    );
}
#[tokio::test]
async fn invalid_session_id_is_rejected_before_disk_access() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    let error = write_test_message_entry(&memory, "../outside", Message::user("bad"), None)
        .await
        .expect_err("path-like session id should be rejected");

    assert!(error.to_string().contains("Invalid session id"));
    assert!(!temp.path().join("..").join("outside.jsonl").exists());
}
#[tokio::test]
async fn missing_active_leaf_returns_error() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    write_test_message_entry(&memory, "session-a", Message::user("root"), None)
        .await
        .unwrap();

    let error = memory
        .move_active_leaf(
            "session-a",
            SessionLeafTarget::Entry("missing-leaf".to_string()),
            None,
        )
        .await
        .expect_err("missing leaf should not silently produce an empty branch");

    assert!(error.to_string().contains("missing-leaf"));
}
#[tokio::test]
async fn parent_cycle_returns_error() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("session-a.jsonl");
    let content = [
        json!({
            "type": "session",
            "version": TREE_SESSION_VERSION,
            "id": "session-a",
            "timestamp": "2026-06-02T08:23:48.917Z",
            "cwd": "/workspace/app"
        }),
        json!({
            "type": "message",
            "id": "a",
            "parentId": "b",
            "timestamp": "2026-06-02T08:23:49.000Z",
            "payload": Message::user("a")
        }),
        json!({
            "type": "message",
            "id": "b",
            "parentId": "a",
            "timestamp": "2026-06-02T08:23:50.000Z",
            "payload": Message::assistant("b")
        }),
    ]
    .into_iter()
    .map(|value| value.to_string())
    .collect::<Vec<_>>()
    .join("\n");
    tokio::fs::write(&path, format!("{content}\n"))
        .await
        .unwrap();

    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let error = memory
        .move_active_leaf("session-a", SessionLeafTarget::Entry("a".to_string()), None)
        .await
        .expect_err("parent cycles should be rejected");

    assert!(error.to_string().contains("parentId"));
}
#[tokio::test]
async fn active_leaf_finalize_failure_keeps_the_durable_selection() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let root = write_test_message_entry(&memory, "session-a", Message::user("root"), None)
        .await
        .unwrap();
    let current =
        write_test_message_entry(&memory, "session-a", Message::assistant("current"), None)
            .await
            .unwrap();
    let path = memory.session_path("session-a");
    let bytes = tokio::fs::read(&path).await.unwrap();
    let revision = memory.session_revision("session-a").await.unwrap();

    memory.inject_mutation_fault(TestMutationFault::Finalize);
    let error = memory
        .move_active_leaf("session-a", SessionLeafTarget::Entry(root), None)
        .await
        .expect_err("failed finalization should roll back the leaf selection");

    assert_eq!(tokio::fs::read(path).await.unwrap(), bytes);
    assert_eq!(
        memory.session_revision("session-a").await.unwrap(),
        revision
    );
    assert!(error.to_string().contains(INJECTED_FINALIZE_ERROR));
    let reloaded = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    assert_eq!(
        reloaded.active_leaf_target("session-a").await.unwrap(),
        SessionLeafTarget::Entry(current)
    );
}

#[tokio::test]
async fn summarized_leaf_move_finalize_failure_commits_neither_move_nor_summary() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let root = write_test_message_entry(&memory, "session-a", Message::user("root"), None)
        .await
        .unwrap();
    let current = write_test_message_entry(
        &memory,
        "session-a",
        Message::assistant("current"),
        Some(&root),
    )
    .await
    .unwrap();
    let path = memory.session_path("session-a");
    let bytes = tokio::fs::read(&path).await.unwrap();
    let revision = memory.session_revision("session-a").await.unwrap();

    memory.inject_mutation_fault(TestMutationFault::Finalize);
    let error = memory
        .move_active_leaf(
            "session-a",
            SessionLeafTarget::Root,
            Some(SessionBranchSummary {
                summary: "branch facts".to_string(),
                source_leaf_id: current.clone(),
                target_leaf_id: None,
                message_count: 2,
                custom_prompt: None,
                usage: mimir_types::Usage::default(),
            }),
        )
        .await
        .expect_err("failed batch finalization should roll back the move and summary together");

    assert!(error.to_string().contains(INJECTED_FINALIZE_ERROR));
    assert_eq!(tokio::fs::read(path).await.unwrap(), bytes);
    assert_eq!(
        memory.session_revision("session-a").await.unwrap(),
        revision
    );
    assert_eq!(
        memory.active_leaf_target("session-a").await.unwrap(),
        SessionLeafTarget::Entry(current)
    );
}
#[tokio::test]
async fn untyped_jsonl_returns_error() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("session-a.jsonl");
    tokio::fs::write(
        &path,
        format!("{}\n", json!({ "role": "user", "content": "untyped" })),
    )
    .await
    .unwrap();

    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let error = memory
        .load("session-a")
        .await
        .expect_err("untyped JSONL should not be accepted");

    assert!(error.to_string().contains("typed entry kind"));
}
#[tokio::test]
async fn malformed_append_cases_reject_without_rewriting_or_cache_mutation() {
    let cases = [
        (
            "untyped_jsonl_append_rejects_without_rewriting",
            format!("{}\n", json!({ "role": "user", "content": "untyped" })),
            "typed entry kind",
        ),
        (
            "header_id_mismatch_append_rejects_without_rewriting",
            jsonl_lines([
                json!({
                    "type": "session",
                    "version": TREE_SESSION_VERSION,
                    "id": "other-session",
                    "timestamp": "2026-06-02T08:23:48.917Z",
                    "cwd": "/workspace/app"
                }),
                canonical_message("root", None, "root"),
            ]),
            "does not match session id",
        ),
        (
            "empty_existing_jsonl_append_rejects_without_rewriting",
            String::new(),
            "empty",
        ),
        (
            "header_after_entry_append_rejects_without_rewriting",
            jsonl_lines([canonical_message("root", None, "root"), canonical_header()]),
            "before the session header",
        ),
        (
            "duplicate_header_append_rejects_without_rewriting",
            jsonl_lines([canonical_header(), canonical_header()]),
            "duplicate session header",
        ),
        (
            "empty_entry_id_append_rejects_without_rewriting",
            jsonl_lines([canonical_header(), canonical_message("", None, "root")]),
            "empty id",
        ),
    ];

    for (name, raw, expected_error) in cases {
        append_message_rejects_without_rewriting(name, raw, expected_error).await;
    }
}

#[tokio::test]
async fn header_id_mismatch_branch_rejects_without_creating_target() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("source.jsonl");
    let raw = jsonl_lines([
        json!({
            "type": "session",
            "version": TREE_SESSION_VERSION,
            "id": "other-session",
            "timestamp": "2026-06-02T08:23:48.917Z",
            "cwd": "/workspace/app"
        }),
        canonical_message("root", None, "root"),
    ]);
    tokio::fs::write(&path, &raw).await.unwrap();

    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let error = memory
        .fork("source", "root", "target", SessionLeafTarget::Default)
        .await
        .expect_err("branching should reject header/session mismatch");

    assert!(error.to_string().contains("does not match session id"));
    assert_eq!(tokio::fs::read_to_string(path).await.unwrap(), raw);
    assert!(!temp.path().join("target.jsonl").exists());
}
#[tokio::test]
async fn the_latest_plan_counts_each_document_proposed_for_it() {
    use crate::{PlanLifecycleStatus as Status, SessionPlanLifecycle};
    let temp = tempfile::tempdir().unwrap();
    let store = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let lifecycle = |plan: &str, status, fingerprint: char| {
        SessionAppendItem::PlanLifecycle(SessionPlanLifecycle {
            artifact: mimir_types::PlanArtifactIdentity::new(plan, plan, plan),
            status,
            fingerprint: fingerprint.to_string().repeat(64),
            markdown: Some(format!("# {plan}")),
        })
    };
    let version = async |store: &JsonlSessionStore| {
        store
            .control_state("plans")
            .await
            .unwrap()
            .latest_plan_version
    };
    assert_eq!(version(&store).await, 0, "no plan yet");
    for (item, expected) in [
        (lifecycle("first", Status::ReviewPending, 'a'), 1),
        (lifecycle("first", Status::ReviewPending, 'b'), 2),
        (lifecycle("first", Status::ReviewPending, 'b'), 2),
        (lifecycle("first", Status::Accepted, 'b'), 2),
        (lifecycle("second", Status::ReviewPending, 'c'), 1),
        (lifecycle("second", Status::ReviewPending, 'd'), 2),
    ] {
        store
            .append_entries("plans", SessionAppendParent::Active, &[item])
            .await
            .unwrap();
        assert_eq!(version(&store).await, expected, "after each append");
    }
    let reopened = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    assert_eq!(version(&reopened).await, 2, "a cold read agrees");
    let target = reopened.active_leaf_target("plans").await.unwrap();
    let projection = reopened.project_session("plans", target).await.unwrap();
    assert_eq!(projection.control_state().latest_plan_version, 2);
}

#[tokio::test]
async fn sessions_counts_message_entries() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    memory
        .checkpoint(
            "session-a",
            &[Message::user("hello"), Message::assistant("hi")],
            &[],
        )
        .await
        .unwrap();

    let sessions = memory
        .sessions(CancellationToken::new())
        .await
        .unwrap()
        .sessions;

    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].id, "session-a");
    assert_eq!(sessions[0].title, "hello");
    assert_eq!(sessions[0].message_count, 2);
    assert_eq!(
        sessions[0].cwd.as_deref(),
        Some(Path::new("/workspace/app"))
    );
    assert_eq!(
        sessions[0].path.as_ref().unwrap(),
        &temp.path().join("session-a.jsonl")
    );
}
#[tokio::test]
async fn sessions_use_persisted_active_leaf_metadata() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("session-a.jsonl");
    let content = [
        json!({
            "type": "session",
            "version": TREE_SESSION_VERSION,
            "id": "session-a",
            "timestamp": "2026-06-02T08:23:48.000Z",
            "cwd": "/workspace/app"
        }),
        json!({
            "type": "message",
            "id": "root",
            "parentId": null,
            "timestamp": "2026-06-02T08:23:49.000Z",
            "payload": Message::user("selected title")
        }),
        json!({
            "type": "message",
            "id": "selected-leaf",
            "parentId": "root",
            "timestamp": "2026-06-02T08:23:50.000Z",
            "payload": Message::assistant("selected answer")
        }),
        json!({
            "type": "active_leaf",
            "id": "active",
            "parentId": null,
            "timestamp": "2026-06-02T08:23:51.000Z",
            "payload": "selected-leaf"
        }),
        json!({
            "type": "message",
            "id": "other-leaf",
            "parentId": "root",
            "timestamp": "2026-06-02T08:23:52.000Z",
            "payload": Message::user("wrong branch")
        }),
    ]
    .into_iter()
    .map(|value| value.to_string())
    .collect::<Vec<_>>()
    .join("\n");
    tokio::fs::write(&path, format!("{content}\n"))
        .await
        .unwrap();

    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let sessions = memory
        .sessions(CancellationToken::new())
        .await
        .unwrap()
        .sessions;

    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].message_count, 2);
    assert_eq!(sessions[0].title, "selected title");
    assert_eq!(
        sessions[0].updated_at.to_rfc3339(),
        "2026-06-02T08:23:50+00:00"
    );
    tokio::fs::write(temp.path().join("unrelated.jsonl"), "not a transcript\n")
        .await
        .unwrap();
    assert_eq!(
        memory.session_info("session-a").await.unwrap().as_ref(),
        Some(&sessions[0])
    );
    assert!(memory.session_info("missing").await.unwrap().is_none());
    assert!(memory.session_info("../session-a").await.is_err());
}
#[tokio::test]
async fn sessions_isolate_malformed_files_with_diagnostics() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    memory
        .checkpoint("valid", &[Message::user("valid session")], &[])
        .await
        .unwrap();
    tokio::fs::write(temp.path().join("broken.jsonl"), "{not-json\n")
        .await
        .unwrap();

    let listing = memory.sessions(CancellationToken::new()).await.unwrap();

    assert_eq!(listing.sessions.len(), 1);
    assert_eq!(listing.sessions[0].id, "valid");
    assert_eq!(listing.diagnostics.len(), 1);
    assert_eq!(
        listing.diagnostics[0]
            .path
            .file_name()
            .and_then(|name| name.to_str()),
        Some("broken.jsonl")
    );
    assert!(!listing.diagnostics[0].message.trim().is_empty());
}
#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "one table-driven test keeps listing invariants together"
)]
async fn session_listing_has_canonical_schema_and_invariant_parity() {
    let cases = [
        (
            "missing-source",
            json!({
                "type": "branch_summary",
                "id": "summary",
                "parentId": "root",
                "timestamp": "2026-06-02T08:23:50.000Z",
                "payload": {
                    "summary": "summary",
                    "targetLeafId": "root",
                    "messageCount": 1
                }
            }),
        ),
        (
            "invalid-target",
            json!({
                "type": "branch_summary",
                "id": "summary",
                "parentId": "root",
                "timestamp": "2026-06-02T08:23:50.000Z",
                "payload": {
                    "summary": "summary",
                    "sourceLeafId": "root",
                    "targetLeafId": "",
                    "messageCount": 1
                }
            }),
        ),
        (
            "missing-count",
            json!({
                "type": "branch_summary",
                "id": "summary",
                "parentId": "root",
                "timestamp": "2026-06-02T08:23:50.000Z",
                "payload": {
                    "summary": "summary",
                    "sourceLeafId": "root",
                    "targetLeafId": "root"
                }
            }),
        ),
        (
            "unknown-field",
            json!({
                "type": "branch_summary",
                "id": "summary",
                "parentId": "root",
                "timestamp": "2026-06-02T08:23:50.000Z",
                "payload": {
                    "summary": "summary",
                    "sourceLeafId": "root",
                    "targetLeafId": "root",
                    "messageCount": 1,
                    "unexpected": true
                }
            }),
        ),
        (
            "unknown-active-leaf",
            json!({
                "type": "active_leaf",
                "id": "selection",
                "parentId": null,
                "timestamp": "2026-06-02T08:23:50.000Z",
                "payload": "missing"
            }),
        ),
    ];

    for (session_id, malformed_entry) in cases {
        let temp = tempfile::tempdir().unwrap();
        let raw = jsonl_lines([
            json!({
                "type": "session",
                "version": TREE_SESSION_VERSION,
                "id": session_id,
                "timestamp": "2026-06-02T08:23:48.917Z",
                "cwd": "/workspace/app"
            }),
            canonical_message("root", None, "root"),
            malformed_entry,
        ]);
        let canonical_error = parse_tree(&raw)
            .expect_err("canonical loading should reject malformed entry")
            .to_string();
        tokio::fs::write(temp.path().join(format!("{session_id}.jsonl")), raw)
            .await
            .unwrap();

        let listing = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app")
            .sessions(CancellationToken::new())
            .await
            .unwrap();

        assert!(listing.sessions.is_empty(), "{session_id}");
        assert_eq!(listing.diagnostics.len(), 1, "{session_id}");
        assert_eq!(
            listing.diagnostics[0].message, canonical_error,
            "listing and canonical load diverged for {session_id}"
        );
    }
}
#[tokio::test]
async fn rejects_unsupported_mimir_versions_without_rewriting() {
    assert_eq!(TREE_SESSION_VERSION, 11);
    for version in [
        0,
        TREE_SESSION_VERSION - 1,
        TREE_SESSION_VERSION + 1,
        u8::MAX,
    ] {
        let temp = tempfile::tempdir().unwrap();
        let content = jsonl_lines([
            json!({
                "type": "session",
                "version": version,
                "id": "session-a",
                "timestamp": "2026-06-02T08:23:48.917Z",
                "cwd": "/workspace/app"
            }),
            canonical_message("root", None, "old"),
        ]);
        let path = temp.path().join("session-a.jsonl");
        tokio::fs::write(&path, &content).await.unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let error = memory
            .load_transcript("session-a")
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains(&format!("version {version} is not supported")));
        assert!(error.contains("expected Mimir version 11"));
        let listing = memory.sessions(CancellationToken::new()).await.unwrap();
        assert!(listing.sessions.is_empty());
        assert_eq!(listing.diagnostics.len(), 1);
        assert_eq!(listing.diagnostics[0].message, error);
        assert_eq!(tokio::fs::read_to_string(&path).await.unwrap(), content);
        append_message_rejects_without_rewriting("unsupported version", content, &error).await;
    }
}
#[tokio::test]
async fn session_write_lock_releases_and_recovers_across_stores() {
    let temp = tempfile::tempdir().unwrap();
    let holder = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let waiter = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let guard = holder.lock_session_write("session-a").await.unwrap();
    let append = tokio::spawn(async move {
        waiter
            .append_entries(
                "session-a",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::user("after release"))],
            )
            .await
    });

    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    assert!(!append.is_finished());
    drop(guard);
    tokio::time::timeout(std::time::Duration::from_secs(2), append)
        .await
        .expect("released advisory lock should unblock another store")
        .unwrap()
        .unwrap();

    assert!(
        holder
            .session_write_lock_path("session-a")
            .unwrap()
            .exists()
    );
    assert_eq!(
        JsonlSessionStore::with_cwd(temp.path(), "/workspace/app")
            .load_transcript("session-a")
            .await
            .unwrap()
            .entries
            .len(),
        1
    );
}
#[tokio::test]
async fn dot_header_transcript_is_neither_listed_nor_resumable() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    memory
        .append_entries(
            "valid",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(Message::user("malicious"))],
        )
        .await
        .unwrap();
    let valid_path = memory.session_path("valid");
    let malicious_path = temp.path().join("..jsonl");
    let content = tokio::fs::read_to_string(&valid_path)
        .await
        .unwrap()
        .replace("\"id\":\"valid\"", "\"id\":\".\"");
    tokio::fs::write(&malicious_path, content).await.unwrap();
    tokio::fs::remove_file(valid_path).await.unwrap();

    let listing = memory.sessions(CancellationToken::new()).await.unwrap();
    assert!(listing.sessions.is_empty());
    assert!(listing.diagnostics.is_empty());
    let error = memory
        .load_transcript(".")
        .await
        .expect_err("dot session id must be rejected before path access");
    assert!(error.to_string().contains("Invalid session id"));
    assert!(malicious_path.is_file());
}
#[tokio::test]
async fn hard_linked_jsonl_and_lock_targets_are_never_used_or_mutated() {
    let root = tempfile::tempdir().unwrap();
    let external = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(root.path(), "/workspace/app");
    memory
        .append_entries(
            "session-a",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(Message::user("initial"))],
        )
        .await
        .unwrap();
    let external_jsonl = external.path().join("external.jsonl");
    std::fs::hard_link(memory.session_path("session-a"), &external_jsonl).unwrap();
    let original_jsonl = std::fs::read(&external_jsonl).unwrap();

    let jsonl_error = memory
        .append_entries(
            "session-a",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(Message::user("do not append"))],
        )
        .await
        .expect_err("multiply-linked JSONL must be rejected");
    assert!(
        jsonl_error
            .source
            .to_string()
            .contains("multiple hard links")
    );
    assert_eq!(std::fs::read(&external_jsonl).unwrap(), original_jsonl);

    let external_lock = external.path().join("external.lock");
    std::fs::write(&external_lock, b"external-lock").unwrap();
    std::fs::hard_link(
        &external_lock,
        memory.session_write_lock_path("session-b").unwrap(),
    )
    .unwrap();
    let lock_error = memory
        .append_entries(
            "session-b",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(Message::user("do not lock"))],
        )
        .await
        .expect_err("multiply-linked lock must be rejected");
    assert!(
        lock_error
            .source
            .to_string()
            .contains("multiple hard links")
    );
    assert_eq!(std::fs::read(&external_lock).unwrap(), b"external-lock");
    assert!(!memory.session_path("session-b").exists());
}
#[tokio::test]
async fn a_torn_last_line_drops_only_that_line_and_appends_after_it() {
    let temp = tempfile::tempdir().unwrap();
    let raw = jsonl_lines([
        json!({
            "type": "session",
            "version": TREE_SESSION_VERSION,
            "id": "torn",
            "timestamp": "2026-06-02T08:23:48.917Z",
            "cwd": "/workspace/app"
        }),
        canonical_message("root", None, "first"),
        canonical_message("second", Some("root"), "second"),
    ]);
    let cut = canonical_message("third", Some("second"), "a reply cut off mid-write").to_string();
    let path = temp.path().join("torn.jsonl");
    let torn = &cut[..cut.len() / 2];
    tokio::fs::write(&path, format!("{raw}{torn}"))
        .await
        .unwrap();

    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let listing = memory.sessions(CancellationToken::new()).await.unwrap();
    assert!(listing.diagnostics.is_empty(), "{:?}", listing.diagnostics);
    assert_eq!(listing.sessions.len(), 1);
    assert_eq!(listing.sessions[0].id, "torn");
    let projection = memory
        .project_session("torn", SessionLeafTarget::Default)
        .await
        .expect("the whole entries before the torn line still load");
    assert_eq!(projection.model_messages.len(), 2);

    write_test_message_entry(&memory, "torn", Message::user("after the crash"), None)
        .await
        .unwrap();
    let bytes = tokio::fs::read_to_string(&path).await.unwrap();
    assert!(
        bytes.starts_with(&raw),
        "earlier lines are kept byte for byte"
    );
    assert!(!bytes.contains(torn), "the torn line is gone");
    let reopened = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app")
        .project_session("torn", SessionLeafTarget::Default)
        .await
        .expect("the appended entry starts on its own line");
    assert_eq!(reopened.model_messages.len(), 3);
}
#[tokio::test]
async fn a_malformed_line_before_the_end_still_rejects_the_session() {
    let temp = tempfile::tempdir().unwrap();
    let header = json!({
        "type": "session",
        "version": TREE_SESSION_VERSION,
        "id": "middle",
        "timestamp": "2026-06-02T08:23:48.917Z",
        "cwd": "/workspace/app"
    });
    let raw = format!(
        "{header}\n{{\"type\":\"message\",\"id\":\"x\n{}\n",
        canonical_message("root", None, "first")
    );
    assert!(parse_tree(&raw).is_err());
    tokio::fs::write(temp.path().join("middle.jsonl"), raw)
        .await
        .unwrap();
    let listing = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app")
        .sessions(CancellationToken::new())
        .await
        .unwrap();
    assert!(listing.sessions.is_empty());
    assert_eq!(listing.diagnostics.len(), 1);
}
