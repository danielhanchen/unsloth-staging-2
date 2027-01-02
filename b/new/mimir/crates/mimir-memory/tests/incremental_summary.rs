// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_memory::{JsonlSessionStore, SessionAppendItem, SessionAppendParent, SessionLeafTarget};
use mimir_types::{Message, metrics};

#[tokio::test]
async fn cached_append_reduces_only_new_entries_and_publishes_branch_facts() {
    let temp = tempfile::tempdir().unwrap();
    let store = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let journal = store
        .append_entries(
            "saved",
            SessionAppendParent::Active,
            &(0..256)
                .map(|i| SessionAppendItem::Message(Message::user(format!("request {i}"))))
                .collect::<Vec<_>>(),
        )
        .await
        .unwrap();
    let before = metrics::snapshot();
    store
        .append_entries(
            "saved",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(Message::assistant("answer"))],
        )
        .await
        .unwrap();
    let reduced = metrics::snapshot().jsonl_summary_entries - before.jsonl_summary_entries;
    eprintln!("append entries=1 summary_entries={reduced}");
    let cold = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let info = cold.session_info("saved").await.unwrap().unwrap();
    assert_eq!(info.title, "request 0");
    assert_eq!(info.message_count, 257);
    assert_eq!(reduced, 1);
    store
        .move_active_leaf(
            "saved",
            SessionLeafTarget::entry(&journal.entry_ids[1]),
            None,
        )
        .await
        .unwrap();
    let info = cold.session_info("saved").await.unwrap().unwrap();
    assert_eq!(info.message_count, 2);
    store
        .append_entries(
            "saved",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(Message::assistant(
                "branch answer",
            ))],
        )
        .await
        .unwrap();
    let info = cold.session_info("saved").await.unwrap().unwrap();
    assert_eq!(info.title, "request 0");
    assert_eq!(info.message_count, 3);
    assert_eq!(
        cold.load("saved")
            .await
            .unwrap()
            .last()
            .unwrap()
            .display_text(),
        "branch answer"
    );
}
