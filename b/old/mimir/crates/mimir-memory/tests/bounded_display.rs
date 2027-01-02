// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_memory::{JsonlSessionStore, SessionAppendItem, SessionAppendParent, SessionLeafTarget};
use mimir_types::{Message, metrics};

#[tokio::test]
async fn selecting_three_public_entries_materializes_only_three_payloads() {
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
    let selected = store
        .read_display_cut("saved", SessionLeafTarget::Default, |cut| {
            cut.entries
                .iter()
                .rev()
                .take(3)
                .map(mimir_memory::SessionDisplayEntryRef::materialize)
                .collect::<Vec<_>>()
        })
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        selected
            .iter()
            .map(|entry| entry.entry_id.as_str())
            .collect::<Vec<_>>(),
        journal.entry_ids[253..]
            .iter()
            .rev()
            .map(String::as_str)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        selected
            .iter()
            .map(|entry| match &entry.item {
                mimir_memory::SessionDisplayItem::Message(message) => message.display_text(),
                item => panic!("unexpected public item {item:?}"),
            })
            .collect::<Vec<_>>(),
        ["request 255", "request 254", "request 253"]
    );
    let materialized = metrics::snapshot().jsonl_display_entries - before.jsonl_display_entries;
    eprintln!("selected entries=3 materialized={materialized}");
    assert_eq!(materialized, 3);
}
