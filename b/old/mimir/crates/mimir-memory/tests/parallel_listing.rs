// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_memory::JsonlSessionStore;
use mimir_types::{Message, MimirError, metrics};
use serde_json::json;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

static SCAN_TEST: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn fixture(entries: usize, title: &str) -> String {
    let mut source = json!({
        "type": "session", "version": 11, "id": "large",
        "timestamp": "2026-06-08T10:00:00Z", "cwd": "/workspace/app"
    })
    .to_string();
    source.push('\n');
    for index in 0..entries {
        let entry = json!({
            "type": "message", "id": format!("entry-{index}"),
            "parentId": index.checked_sub(1).map(|parent| format!("entry-{parent}")),
            "timestamp": "2026-06-08T10:00:01Z", "payload": Message::user(title)
        });
        source.push_str(&entry.to_string());
        source.push('\n');
    }
    source
}

async fn wait_for_partial_scan(before: u64, source_len: usize) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while metrics::snapshot().jsonl_summary_bytes - before < 131_072 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .unwrap();
    assert!(metrics::snapshot().jsonl_summary_bytes - before < source_len as u64);
}

#[tokio::test]
async fn cancellation_settles_an_active_index_repair_before_releasing_its_read_lock() {
    let _test = SCAN_TEST.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let store = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let source = fixture(32_768, "fixture");
    let path = store.session_path("large");
    std::fs::write(&path, &source).unwrap();
    let before = metrics::snapshot().jsonl_summary_bytes;
    let cancellation = CancellationToken::new();
    let token = cancellation.clone();
    let query = tokio::spawn(async move { store.sessions(token).await });
    wait_for_partial_scan(before, source.len()).await;
    cancellation.cancel();
    let outcome = tokio::time::timeout(Duration::from_secs(5), query)
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(outcome, Err(MimirError::Cancelled)));
    let bytes_at_completion = metrics::snapshot().jsonl_summary_bytes;
    assert!(bytes_at_completion - before < source.len() as u64);
    assert!(!temp.path().join("large.summary.json").exists());
    let writer = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(temp.path().join("large.jsonl.lock"))
        .unwrap();
    fs2::FileExt::try_lock_exclusive(&writer).unwrap();
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert_eq!(metrics::snapshot().jsonl_summary_bytes, bytes_at_completion);
    assert!(!temp.path().join("large.summary.json").exists());
    assert_eq!(std::fs::read_to_string(path).unwrap(), source);
}

#[tokio::test]
async fn replaced_journal_during_scan_is_diagnosed_without_publishing_a_stale_index() {
    let _test = SCAN_TEST.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let store = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let source = fixture(32_768, "original");
    let replacement = fixture(1, "replacement");
    let path = store.session_path("large");
    let replacement_path = temp.path().join("replacement");
    std::fs::write(&path, &source).unwrap();
    std::fs::write(&replacement_path, &replacement).unwrap();
    let before = metrics::snapshot().jsonl_summary_bytes;
    let reader = store.clone();
    let query = tokio::spawn(async move { reader.sessions(CancellationToken::new()).await });
    wait_for_partial_scan(before, source.len()).await;
    std::fs::rename(replacement_path, &path).unwrap();
    let listing = tokio::time::timeout(Duration::from_secs(10), query)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(listing.sessions.is_empty());
    assert_eq!(listing.diagnostics.len(), 1);
    assert!(
        listing.diagnostics[0]
            .message
            .contains("changed during listing")
    );
    assert!(!temp.path().join("large.summary.json").exists());
    assert_eq!(std::fs::read_to_string(path).unwrap(), replacement);
    let repaired = store.sessions(CancellationToken::new()).await.unwrap();
    assert!(repaired.diagnostics.is_empty());
    assert_eq!(repaired.sessions.len(), 1);
    assert_eq!(repaired.sessions[0].id, "large");
    assert_eq!(repaired.sessions[0].title, "replacement");
    assert_eq!(repaired.sessions[0].message_count, 1);
}
