// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_memory::{
    JsonlSessionStore, SessionAppendItem, SessionAppendParent, SessionDiscovery, SessionListRequest,
};
use mimir_types::{Message, metrics};

#[tokio::test]
async fn indexed_discovery_is_bounded_and_does_not_wait_for_a_journal_writer() {
    let temp = tempfile::tempdir().unwrap();
    let cwd = std::path::Path::new("/workspace/app");
    let directory = temp.path().join(mimir_memory::sanitize_session_cwd(cwd));
    let store = JsonlSessionStore::with_cwd(&directory, cwd);
    for index in 0..64 {
        store
            .append_entries(
                &format!("saved-{index:03}"),
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::user(format!(
                    "fixture {index}"
                )))],
            )
            .await
            .unwrap();
    }
    let before = metrics::snapshot();
    let discovery = SessionDiscovery::new(temp.path());
    let first = discovery
        .list(
            SessionListRequest::default(),
            &tokio_util::sync::CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(first.sessions.len(), 50);
    assert!(first.diagnostics.is_empty());
    let gate = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(directory.join("saved-000.jsonl.lock"))
        .unwrap();
    fs2::FileExt::lock_exclusive(&gate).unwrap();
    let result = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        discovery.list(
            SessionListRequest::default(),
            &tokio_util::sync::CancellationToken::new(),
        ),
    )
    .await;
    fs2::FileExt::unlock(&gate).unwrap();
    let second = result
        .expect("a valid summary index must not wait for the transcript writer")
        .unwrap();
    assert_eq!(second.sessions, first.sessions);
    assert!(second.diagnostics.is_empty());
    let next = discovery
        .list(
            SessionListRequest {
                cursor: second.next_cursor,
                ..Default::default()
            },
            &tokio_util::sync::CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(next.sessions.len(), 14);
    assert!(next.next_cursor.is_none());
    assert_eq!(
        metrics::snapshot().jsonl_summary_bytes - before.jsonl_summary_bytes,
        0
    );
}
