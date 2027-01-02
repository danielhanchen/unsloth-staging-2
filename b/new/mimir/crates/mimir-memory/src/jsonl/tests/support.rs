// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::super::*;
use serde_json::json;

pub(super) fn jsonl_lines(lines: impl IntoIterator<Item = serde_json::Value>) -> String {
    format!(
        "{}\n",
        lines
            .into_iter()
            .map(|value| value.to_string())
            .collect::<Vec<_>>()
            .join("\n")
    )
}

pub(super) fn canonical_header() -> serde_json::Value {
    json!({
        "type": "session",
        "version": TREE_SESSION_VERSION,
        "id": "session-a",
        "timestamp": "2026-06-02T08:23:48.917Z",
        "cwd": "/workspace/app"
    })
}

pub(super) fn canonical_message(
    id: &str,
    parent_id: Option<&str>,
    text: &str,
) -> serde_json::Value {
    json!({
        "type": "message",
        "id": id,
        "parentId": parent_id,
        "timestamp": "2026-06-02T08:23:49.000Z",
        "payload": Message::user(text)
    })
}

pub(super) fn first_test_entry_id(outcome: SessionAppendOutcome) -> Result<String> {
    outcome
        .entry_ids
        .into_iter()
        .next()
        .ok_or_else(|| MimirError::Config("test append did not write an entry".to_string()))
}

pub(super) fn exact_string_copies(value: &serde_json::Value, expected: &str) -> usize {
    match value {
        serde_json::Value::String(value) => usize::from(value == expected),
        serde_json::Value::Array(values) => values
            .iter()
            .map(|value| exact_string_copies(value, expected))
            .sum(),
        serde_json::Value::Object(values) => values
            .values()
            .map(|value| exact_string_copies(value, expected))
            .sum(),
        _ => 0,
    }
}

pub(super) async fn write_test_message_entry(
    memory: &JsonlSessionStore,
    session_id: &str,
    message: Message,
    parent_id: Option<&str>,
) -> Result<String> {
    let parent = parent_id.map_or(SessionAppendParent::Active, |id| {
        SessionAppendParent::Target(SessionLeafTarget::entry(id))
    });
    first_test_entry_id(
        memory
            .append_entries(session_id, parent, &[SessionAppendItem::Message(message)])
            .await?,
    )
}

pub(super) async fn append_message_rejects_without_rewriting(
    case: &str,
    raw: String,
    expected_error: &str,
) {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("session-a.jsonl");
    tokio::fs::write(&path, &raw).await.unwrap();

    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let error = write_test_message_entry(&memory, "session-a", Message::user("new"), None)
        .await
        .expect_err(&format!(
            "case: {case}: append should reject noncanonical JSONL"
        ));

    assert!(
        error.to_string().contains(expected_error),
        "case: {case}; error: {error}"
    );
    assert_eq!(
        tokio::fs::read_to_string(path).await.unwrap(),
        raw,
        "case: {case} must preserve durable bytes"
    );
    assert!(
        !memory.cached.lock().contains_key("session-a"),
        "case: {case} must not populate the hot cache"
    );
}
