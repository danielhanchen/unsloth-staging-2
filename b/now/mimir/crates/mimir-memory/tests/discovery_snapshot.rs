// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_memory::{JsonlSessionStore, SessionDiscovery, SessionListRequest};
use std::path::Path;

async fn seed(root: &Path, cwd: &Path, ids: &[&str]) -> JsonlSessionStore {
    let store =
        JsonlSessionStore::with_cwd(root.join(mimir_memory::sanitize_session_cwd(cwd)), cwd);
    for id in ids {
        store.checkpoint(id, &[], &[]).await.unwrap();
    }
    store
}

#[tokio::test]
async fn later_pages_use_the_original_inventory_without_reading_the_files_again() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("sessions");
    let cwd = Path::new("/workspace/app");
    let ids: Vec<_> = (0..12).map(|index| format!("saved-{index:03}")).collect();
    let store = seed(
        &root,
        cwd,
        &ids.iter().map(String::as_str).collect::<Vec<_>>(),
    )
    .await;
    store.checkpoint("duplicate", &[], &[]).await.unwrap();
    seed(&root, Path::new("/workspace/other"), &["duplicate"]).await;
    std::fs::write(root.join("malformed-root"), "not a directory").unwrap();
    std::fs::write(store.session_path("malformed"), "not a journal").unwrap();
    let discovery = SessionDiscovery::new(&root);
    let complete = discovery
        .list(
            SessionListRequest {
                limit: 20,
                ..Default::default()
            },
            &tokio_util::sync::CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(complete.sessions.len(), 12);
    assert_eq!(complete.diagnostics.len(), 3);
    assert!(
        complete
            .diagnostics
            .iter()
            .any(|item| item.message.contains("ambiguous"))
    );
    let first = discovery
        .list(
            SessionListRequest {
                limit: 3,
                ..Default::default()
            },
            &tokio_util::sync::CancellationToken::new(),
        )
        .await
        .unwrap();
    std::fs::rename(&root, temp.path().join("retired-sessions")).unwrap();
    let mut sessions = first.sessions;
    let mut cursor = first.next_cursor;
    while let Some(value) = cursor {
        let page = discovery
            .list(
                SessionListRequest {
                    cursor: Some(value),
                    limit: 3,
                    ..Default::default()
                },
                &tokio_util::sync::CancellationToken::new(),
            )
            .await
            .expect("later pages must use the completed inventory even when its files disappear");
        assert_eq!(page.diagnostics, complete.diagnostics);
        sessions.extend(page.sessions);
        cursor = page.next_cursor;
    }
    assert_eq!(sessions, complete.sessions);
    let mut actual: Vec<_> = sessions.into_iter().map(|session| session.id).collect();
    actual.sort();
    assert_eq!(actual, ids);
    let fresh = discovery
        .list(
            SessionListRequest::default(),
            &tokio_util::sync::CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(fresh.sessions.is_empty());
    assert!(
        JsonlSessionStore::discover_session(&root, "saved-000", None)
            .await
            .unwrap()
            .is_none()
    );
}

#[tokio::test]
async fn cursors_are_bound_to_the_owner_root_and_exact_filter() {
    let a = tempfile::tempdir().unwrap();
    let b = tempfile::tempdir().unwrap();
    let cwd = Path::new("/workspace/app");
    seed(a.path(), cwd, &["a", "b", "c"]).await;
    seed(b.path(), cwd, &["a", "b", "c"]).await;
    let discovery = SessionDiscovery::new(a.path());
    let first = discovery
        .list(
            SessionListRequest {
                cwd: Some(cwd.into()),
                limit: 1,
                ..Default::default()
            },
            &tokio_util::sync::CancellationToken::new(),
        )
        .await
        .unwrap();
    let cursor = first.next_cursor.unwrap();
    let continuation = SessionListRequest {
        cwd: Some(cwd.into()),
        cursor: Some(cursor.clone()),
        limit: 1,
    };
    assert!(
        discovery
            .list(
                SessionListRequest {
                    cwd: None,
                    ..continuation.clone()
                },
                &tokio_util::sync::CancellationToken::new()
            )
            .await
            .unwrap_err()
            .to_string()
            .contains("filter")
    );
    for root in [a.path(), b.path()] {
        assert!(
            SessionDiscovery::new(root)
                .list(
                    continuation.clone(),
                    &tokio_util::sync::CancellationToken::new()
                )
                .await
                .unwrap_err()
                .to_string()
                .contains("stale")
        );
    }
    assert_eq!(
        discovery
            .list(continuation, &tokio_util::sync::CancellationToken::new())
            .await
            .unwrap()
            .sessions
            .len(),
        1
    );
    for cursor in [
        "m1:00".to_string(),
        "bad".into(),
        "x".repeat(1000),
        format!("{}:0", cursor.rsplit_once(':').unwrap().0),
        format!("{}:999", cursor.rsplit_once(':').unwrap().0),
    ] {
        assert!(
            discovery
                .list(
                    SessionListRequest {
                        cwd: Some(cwd.into()),
                        cursor: Some(cursor),
                        limit: 1
                    },
                    &tokio_util::sync::CancellationToken::new()
                )
                .await
                .is_err()
        );
    }
    for limit in [0, 501] {
        assert!(
            discovery
                .list(
                    SessionListRequest {
                        limit,
                        ..Default::default()
                    },
                    &tokio_util::sync::CancellationToken::new()
                )
                .await
                .is_err()
        );
    }
}

#[tokio::test]
async fn fresh_lookup_and_first_pages_observe_mutations_not_cached_listing_facts() {
    let root = tempfile::tempdir().unwrap();
    let cwd = Path::new("/workspace/app");
    let store = seed(root.path(), cwd, &["a", "b", "c"]).await;
    let discovery = SessionDiscovery::new(root.path());
    let first = discovery
        .list(
            SessionListRequest {
                limit: 1,
                ..Default::default()
            },
            &tokio_util::sync::CancellationToken::new(),
        )
        .await
        .unwrap();
    let before = discovery
        .list(
            SessionListRequest::default(),
            &tokio_util::sync::CancellationToken::new(),
        )
        .await
        .unwrap();
    store.delete_session("b").await.unwrap();
    store.checkpoint("new", &[], &[]).await.unwrap();
    store
        .append_entries(
            "c",
            mimir_memory::SessionAppendParent::Active,
            &[mimir_memory::SessionAppendItem::Message(
                mimir_types::Message::user("changed title"),
            )],
        )
        .await
        .unwrap();
    seed(root.path(), Path::new("/workspace/other"), &["a"]).await;
    assert!(
        JsonlSessionStore::discover_session(root.path(), "a", None)
            .await
            .unwrap_err()
            .to_string()
            .contains("ambiguous")
    );
    assert!(
        JsonlSessionStore::discover_session(root.path(), "b", None)
            .await
            .unwrap()
            .is_none()
    );
    let old = discovery
        .list(
            SessionListRequest {
                cursor: first.next_cursor,
                limit: 500,
                ..Default::default()
            },
            &tokio_util::sync::CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(old.sessions, before.sessions[1..]);
    let fresh = discovery
        .list(
            SessionListRequest::default(),
            &tokio_util::sync::CancellationToken::new(),
        )
        .await
        .unwrap();
    let mut ids: Vec<_> = fresh
        .sessions
        .iter()
        .map(|session| session.id.as_str())
        .collect();
    ids.sort_unstable();
    assert_eq!(ids, ["c", "new"]);
    assert_eq!(
        fresh
            .sessions
            .iter()
            .find(|session| session.id == "c")
            .unwrap()
            .title,
        "changed title"
    );
    assert_eq!(fresh.diagnostics.len(), 1);
    assert!(fresh.diagnostics[0].message.contains("ambiguous"));
}

#[tokio::test]
async fn concurrent_sequences_and_cursor_retries_do_not_mix_inventories() {
    let root = tempfile::tempdir().unwrap();
    let cwd_a = Path::new("/workspace/a");
    let cwd_b = Path::new("/workspace/b");
    seed(root.path(), cwd_a, &["a-1", "a-2", "a-3"]).await;
    seed(root.path(), cwd_b, &["b-1", "b-2", "b-3"]).await;
    let discovery = SessionDiscovery::new(root.path());
    let request_a = SessionListRequest {
        cwd: Some(cwd_a.into()),
        limit: 1,
        ..Default::default()
    };
    let request_b = SessionListRequest {
        cwd: Some(cwd_b.into()),
        limit: 1,
        ..Default::default()
    };
    let cancellation = tokio_util::sync::CancellationToken::new();
    let (a, b) = tokio::join!(
        discovery.list(request_a.clone(), &cancellation),
        discovery.list(request_b.clone(), &cancellation)
    );
    let a = a.unwrap();
    let b = b.unwrap();
    assert!(a.sessions[0].id.starts_with("a-"));
    assert!(b.sessions[0].id.starts_with("b-"));
    assert_ne!(a.next_cursor, b.next_cursor);
    let request_a = SessionListRequest {
        cursor: a.next_cursor,
        limit: 500,
        ..request_a
    };
    let request_b = SessionListRequest {
        cursor: b.next_cursor,
        limit: 500,
        ..request_b
    };
    let (a, b) = tokio::join!(
        discovery.list(request_a.clone(), &cancellation),
        discovery.list(request_b, &cancellation)
    );
    let a = a.unwrap();
    let b = b.unwrap();
    assert_eq!(a.sessions.len(), 2);
    assert!(
        a.sessions
            .iter()
            .all(|session| session.id.starts_with("a-"))
    );
    assert_eq!(b.sessions.len(), 2);
    assert!(
        b.sessions
            .iter()
            .all(|session| session.id.starts_with("b-"))
    );
    assert_eq!(
        discovery
            .list(request_a, &tokio_util::sync::CancellationToken::new())
            .await
            .unwrap(),
        a
    );
}

#[cfg(unix)]
#[tokio::test]
async fn fresh_inventories_preserve_symlink_containment_diagnostics() {
    let root = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let cwd = Path::new("/workspace/app");
    let store = seed(root.path(), cwd, &["a", "b"]).await;
    let other = seed(outside.path(), Path::new("/workspace/other"), &["outside"]).await;
    std::os::unix::fs::symlink(
        other.session_path("outside").parent().unwrap(),
        root.path().join("linked-root"),
    )
    .unwrap();
    std::os::unix::fs::symlink(other.session_path("outside"), store.session_path("linked"))
        .unwrap();
    let page = SessionDiscovery::new(root.path())
        .list(
            SessionListRequest::default(),
            &tokio_util::sync::CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(page.sessions.len(), 2);
    assert_eq!(page.diagnostics.len(), 2);
    assert!(
        page.diagnostics
            .iter()
            .any(|diagnostic| diagnostic.path.ends_with("linked-root"))
    );
    assert!(
        page.diagnostics
            .iter()
            .any(|diagnostic| diagnostic.path.ends_with("linked.jsonl"))
    );
}
