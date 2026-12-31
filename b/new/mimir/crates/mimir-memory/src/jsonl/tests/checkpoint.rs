// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::super::*;
use super::support::*;
use serde_json::json;

#[tokio::test]
async fn checkpoint_creates_tree_jsonl() {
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

    let content = tokio::fs::read_to_string(temp.path().join("session-a.jsonl"))
        .await
        .unwrap();
    let lines = content
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .collect::<Vec<_>>();

    assert_eq!(lines.len(), 3);
    assert_eq!(lines[0]["type"], "session");
    assert_eq!(lines[0]["version"], TREE_SESSION_VERSION);
    assert_eq!(lines[0]["id"], "session-a");
    assert_eq!(lines[0]["cwd"], "/workspace/app");
    assert_eq!(lines[1]["type"], "message");
    assert_eq!(lines[1]["parentId"], serde_json::Value::Null);
    assert_eq!(lines[1]["payload"]["role"], "user");
    assert_eq!(lines[2]["parentId"], lines[1]["id"]);
    assert_eq!(lines[2]["payload"]["role"], "assistant");
}
#[tokio::test]
async fn checkpoint_appends_only_new_messages() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    memory
        .checkpoint("session-a", &[Message::user("hello")], &[])
        .await
        .unwrap();
    memory
        .checkpoint(
            "session-a",
            &[Message::user("hello"), Message::assistant("hi")],
            &[],
        )
        .await
        .unwrap();

    let content = tokio::fs::read_to_string(temp.path().join("session-a.jsonl"))
        .await
        .unwrap();

    assert_eq!(content.lines().count(), 3);
    assert_eq!(content.matches("\"type\":\"session\"").count(), 1);
    assert_eq!(content.matches("\"type\":\"message\"").count(), 2);
}
#[tokio::test]
async fn checkpoint_finalize_failure_rolls_back_and_noop_skips_finalize() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let initial_messages = [Message::user("hello")];
    memory
        .checkpoint("session-a", &initial_messages, &[])
        .await
        .unwrap();
    let path = memory.session_path("session-a");
    let bytes = tokio::fs::read(&path).await.unwrap();
    let revision = memory.session_revision("session-a").await.unwrap();

    memory.inject_mutation_fault(TestMutationFault::Finalize);
    let noop = memory
        .checkpoint("session-a", &initial_messages, &[])
        .await
        .expect("no-op checkpoint should not finalize the file");
    assert_eq!(noop, SessionCheckpointOutcome::default());

    let error = memory
        .checkpoint(
            "session-a",
            &[Message::user("hello"), Message::assistant("durable tail")],
            &[],
        )
        .await
        .expect_err("injected finalize failure should be returned");
    assert_eq!(error.appended_messages, 0);
    assert_eq!(error.appended_file_contexts, 0);
    assert!(error.to_string().contains(INJECTED_FINALIZE_ERROR));
    assert_eq!(tokio::fs::read(path).await.unwrap(), bytes);
    assert_eq!(
        memory.session_revision("session-a").await.unwrap(),
        revision
    );

    {
        let cached = memory.cached.lock();
        let cached = cached.get("session-a").expect("session should stay cached");
        assert_eq!(cached.generation, 1);
        assert_eq!(cached.entries.len(), 1);
        assert_eq!(
            cached
                .active_projection(&cached.active_leaf)
                .unwrap()
                .iter()
                .map(|projected| projected.message.display_text())
                .collect::<Vec<_>>(),
            ["hello"]
        );
    }

    let reloaded = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app")
        .load_transcript("session-a")
        .await
        .unwrap();
    assert_eq!(reloaded.entries.len(), 1);
    assert_eq!(
        reloaded
            .active_projection(&SessionLeafTarget::Default)
            .unwrap()
            .iter()
            .map(|projected| projected.message.display_text())
            .collect::<Vec<_>>(),
        ["hello"]
    );
}
#[tokio::test]
async fn large_read_jsonl_persists_one_canonical_copy_without_artifact() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let raw = (0..3_000)
        .map(|line| format!("{line}\tlet value_{line} = {line};"))
        .collect::<Vec<_>>()
        .join("\n");
    let details = json!({
        "tool_output_projection": {
            "display_availability": "canonical_message",
            "raw_artifact": null,
            "reductions": [],
            "retention": {
                "shell": null,
                "source_reads": [{
                    "path": "src/lib.rs",
                    "start_line": 1,
                    "end_line": 3_000,
                    "total_lines": 3_000,
                    "content_fingerprint": "fingerprint"
                }],
                "file_changes": [],
                "retrieval": null,
                "failure": {
                    "is_error": false,
                    "retry_policy": "retryable",
                    "critical_lines": []
                },
            }
        }
    });
    memory
        .checkpoint(
            "session-a",
            &[
                Message::assistant_blocks(vec![mimir_types::ContentBlock::ToolCall {
                    raw_arguments: None,
                    invocation: None,
                    id: "read-1".to_string(),
                    name: "read_file".to_string(),
                    arguments: json!({ "paths": ["src/lib.rs"] }),
                    provider_data: serde_json::Value::Null,
                    provider_metadata: mimir_types::ProviderMetadata::default(),
                }]),
                Message::tool_result_with_details(
                    "read-1",
                    "read_file",
                    mimir_types::ToolResultContent::Text(raw.clone()),
                    false,
                    details,
                ),
            ],
            &[],
        )
        .await
        .unwrap();

    let jsonl = tokio::fs::read_to_string(memory.session_path("session-a"))
        .await
        .unwrap();
    let copies = jsonl
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .map(|value| exact_string_copies(&value, &raw))
        .sum::<usize>();
    assert_eq!(copies, 1);

    let restored = memory.load("session-a").await.unwrap();
    let result = restored
        .iter()
        .find_map(Message::as_tool_result)
        .expect("tool result should restore");
    assert_eq!(result.display_content_text(), raw);
    let projection = &result.details["tool_output_projection"];
    assert!(projection.get("model_text").is_none());
    assert!(projection.get("display_fallback").is_none());
    assert!(projection["raw_artifact"].is_null());
}
#[tokio::test]
async fn checkpoint_writes_messages_and_file_contexts_on_active_chain() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    let outcome = memory
        .checkpoint(
            "session-a",
            &[Message::user("hello")],
            &[
                SessionFileContextRecord {
                    path: "/workspace/app/src/lib.rs".to_string(),
                    content_fingerprint: "hash-a".to_string(),
                    source: crate::SessionFileContextSource::ReadTool,
                    observed_at: "2026-06-24T12:01:00.000Z".to_string(),
                    requires_reread: false,
                },
                SessionFileContextRecord {
                    path: "/workspace/app/src/main.rs".to_string(),
                    content_fingerprint: "hash-b".to_string(),
                    source: crate::SessionFileContextSource::FileMentioned,
                    observed_at: "2026-06-24T12:02:00.000Z".to_string(),
                    requires_reread: true,
                },
            ],
        )
        .await
        .unwrap();

    let messages = memory.load("session-a").await.unwrap();
    let transcript = memory.load_transcript("session-a").await.unwrap();
    let stored = tokio::fs::read_to_string(temp.path().join("session-a.jsonl"))
        .await
        .unwrap();

    assert_eq!(outcome.appended_messages, 1);
    assert_eq!(outcome.appended_file_contexts, 2);
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].display_text(), "hello");
    assert_eq!(transcript.entries.len(), 3);
    assert_eq!(
        transcript.entries[1].parent_id(),
        Some(transcript.entries[0].id())
    );
    assert_eq!(
        transcript.entries[2].parent_id(),
        Some(transcript.entries[1].id())
    );
    assert_eq!(
        transcript
            .entries
            .last()
            .and_then(SessionEntry::file_context)
            .map(|context| context.path.as_str()),
        Some("/workspace/app/src/main.rs")
    );
    assert_eq!(
        transcript.default_leaf_id().as_deref(),
        Some(transcript.entries[2].id())
    );
    assert!(stored.contains("\"type\":\"file_context\""));
    assert!(stored.contains("\"source\":\"read_tool\""));
    assert!(stored.contains("\"source\":\"file_mentioned\""));
    assert!(stored.contains("\"requiresReread\":true"));
}
#[tokio::test]
async fn checkpoint_rejects_active_projection_rewrite_without_mutating_hot_or_cold_state() {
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
    let path = memory.session_path("session-a");
    let before_bytes = tokio::fs::read(&path).await.unwrap();
    let before_revision = memory.session_revision("session-a").await.unwrap();
    let before_hot = memory.load("session-a").await.unwrap();

    let error = memory
        .checkpoint(
            "session-a",
            &[
                Message::user("hello after local truncation"),
                Message::assistant("hi"),
                Message::user("next"),
            ],
            &[],
        )
        .await
        .expect_err("checkpoint should reject active projection rewrites");

    assert!(error.to_string().contains("cannot rewrite"));
    assert_eq!(tokio::fs::read(&path).await.unwrap(), before_bytes);
    assert_eq!(
        memory.session_revision("session-a").await.unwrap(),
        before_revision
    );
    assert_eq!(memory.load("session-a").await.unwrap(), before_hot);
    {
        let cached = memory.cached.lock();
        let hot = cached
            .get("session-a")
            .expect("hot cache must remain present");
        assert_eq!(hot.generation, before_revision.generation);
    }

    let cold = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    assert_eq!(
        cold.session_revision("session-a").await.unwrap(),
        before_revision
    );
    assert_eq!(cold.load("session-a").await.unwrap(), before_hot);
}
#[tokio::test]
async fn checkpoint_keeps_entry_ids_outside_messages() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    memory
        .checkpoint("session-a", &[Message::user("hello")], &[])
        .await
        .unwrap();

    let content = tokio::fs::read_to_string(temp.path().join("session-a.jsonl"))
        .await
        .unwrap();
    let message = content
        .lines()
        .find(|line| line.contains("\"type\":\"message\""))
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .expect("message line should be stored");

    assert!(message["id"].as_str().is_some_and(|id| !id.is_empty()));
    assert!(message["message"].get("id").is_none());
}
#[tokio::test]
async fn malformed_checkpoint_input_and_message_count_cases_are_non_mutating() {
    for (name, messages) in [
        (
            "untyped_jsonl_checkpoint_rejects_without_rewriting",
            vec![Message::user("new")],
        ),
        (
            "untyped_jsonl_empty_checkpoint_rejects_without_rewriting",
            Vec::new(),
        ),
    ] {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("session-a.jsonl");
        let raw = format!("{}\n", json!({ "role": "user", "content": "untyped" }));
        tokio::fs::write(&path, &raw).await.unwrap();

        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let error = memory
            .checkpoint("session-a", &messages, &[])
            .await
            .expect_err(&format!(
                "case: {name}: malformed checkpoint must be rejected"
            ));

        assert!(
            error.to_string().contains("typed entry kind"),
            "case: {name} must report the malformed entry"
        );
        assert_eq!(
            tokio::fs::read_to_string(path).await.unwrap(),
            raw,
            "case: {name} must not rewrite durable bytes"
        );
        assert!(
            !memory.cached.lock().contains_key("session-a"),
            "case: {name} must not populate a cache from rejected bytes"
        );
    }
}
#[tokio::test]
async fn header_id_mismatch_empty_checkpoint_rejects_without_rewriting() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("session-a.jsonl");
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
        .checkpoint("session-a", &[], &[])
        .await
        .expect_err("empty checkpoint should reject header/session mismatch");

    assert!(error.to_string().contains("does not match session id"));
    assert_eq!(tokio::fs::read_to_string(path).await.unwrap(), raw);
}
