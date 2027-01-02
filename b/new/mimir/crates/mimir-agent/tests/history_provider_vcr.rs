// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Normal tests replay offline; capture writes candidates only.

use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use mimir_agent::{Agent, HistoryCompressionOutcome, RunInput};
use mimir_memory::{JsonlSessionStore, SessionLeafTarget};
use mimir_provider::ProviderOptions;
use mimir_test_support::native_vcr::{self, DEEPSEEK, GLM, ScenarioModel, provider};
use mimir_tools::{Tool, ToolCatalog, ToolContext, ToolOwner, ToolResult};
use mimir_types::StopReason;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

const COMPRESSION_SENTINEL: &str = "cobalt-archive-817";
const RESUME_SENTINEL: &str = "amber-session-429";
const COMPRESSION_SESSION: &str = "history-vcr-compression";
const RESUME_SESSION: &str = "history-vcr-resume";

struct ArchiveProbe(Arc<AtomicUsize>);

#[async_trait]
impl Tool for ArchiveProbe {
    fn name(&self) -> &'static str {
        "archive_probe"
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "record": {"type": "string", "enum": ["release-note"]}
            },
            "required": ["record"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, input: Value, _ctx: &ToolContext) -> ToolResult {
        assert_eq!(input, json!({"record": "release-note"}));
        self.0.fetch_add(1, Ordering::SeqCst);
        ToolResult::success(format!(
            "Verified release-note archive. Durable continuation code: {COMPRESSION_SENTINEL}."
        ))
    }
}

#[derive(Debug)]
struct CompressionEvidence {
    first_turns: u32,
    continuation: String,
    tool_calls: usize,
    compactions: usize,
    durable_sentinel: bool,
    projected_checkpoint: bool,
    projected_sentinel: bool,
}

async fn compression_exercise(
    endpoint: &str,
    record: bool,
) -> mimir_types::Result<CompressionEvidence> {
    let directory = tempfile::Builder::new()
        .prefix("mimir-replay-")
        .tempdir()
        .expect("temporary history directory");
    let sessions = directory.path().join("sessions");
    let memory = Arc::new(JsonlSessionStore::with_cwd(&sessions, directory.path()));
    let calls = Arc::new(AtomicUsize::new(0));

    let catalog = ToolCatalog::new();
    let _contribution = catalog
        .add(
            ToolOwner::new("history-provider-vcr"),
            Arc::new(ArchiveProbe(Arc::clone(&calls))),
        )
        .expect("archive tool contribution");
    let native = provider(endpoint, record, GLM);
    let agent = Agent::builder()
        .shared_provider(Arc::clone(&native))
        .shared_summary_provider(
            native,
            GLM.model,
            None,
            ProviderOptions {
                reasoning_effort: Some(GLM.reasoning),
                ..ProviderOptions::default()
            },
        )
        .execution_provider_id(GLM.provider)
        .model(GLM.model)
        .reasoning_effort(GLM.reasoning)
        .max_tokens(2048)
        .tool_catalog(catalog.view())
        .shared_memory(Arc::clone(&memory))
        .session_id(COMPRESSION_SESSION)
        .working_dir(directory.path())
        .role_prompt("You are exercising deterministic durable history. Follow exact output instructions and use only the requested tool.")
        .build()?;

    let first = agent
        .run(RunInput::new(
            "Call archive_probe exactly once with record release-note. After it returns, reply with exactly ARCHIVED and nothing else.",
        ))
        .await?;
    assert_eq!(first.stop_reason, StopReason::EndTurn);
    assert_eq!(first.text().trim(), "ARCHIVED");

    let outcome = agent.compress_history(&CancellationToken::new()).await?;
    let HistoryCompressionOutcome::Applied { projection, .. } = outcome else {
        panic!("completed provider run must produce an applied checkpoint: {outcome:?}");
    };
    let projected_text = projection
        .model_messages
        .iter()
        .map(mimir_types::Message::model_text)
        .collect::<Vec<_>>()
        .join("\n");

    let continued = agent
        .run(RunInput::continue_task(
            "Reply with only the durable continuation code recovered from the compressed history.",
        ))
        .await?;
    assert_eq!(continued.stop_reason, StopReason::EndTurn);

    let transcript = memory.load_transcript(COMPRESSION_SESSION).await?;
    Ok(CompressionEvidence {
        first_turns: first.turns,
        continuation: continued.text().trim().to_string(),
        tool_calls: calls.load(Ordering::SeqCst),
        compactions: transcript
            .entries
            .iter()
            .filter(|entry| entry.compaction().is_some())
            .count(),
        durable_sentinel: transcript.entries.iter().any(|entry| {
            entry
                .message()
                .is_some_and(|message| message.display_text().contains(COMPRESSION_SENTINEL))
        }),
        projected_checkpoint: projected_text.contains("History processor:"),
        projected_sentinel: projected_text.contains(COMPRESSION_SENTINEL),
    })
}

#[derive(Debug)]
struct ResumeEvidence {
    first_reply: String,
    continuation: String,
    restored_messages: usize,
    completed_runs: usize,
}

fn resume_agent(
    endpoint: &str,
    record: bool,
    memory: Arc<JsonlSessionStore>,
    working_dir: &Path,
) -> mimir_types::Result<Agent> {
    Agent::builder()
        .shared_provider(provider(endpoint, record, DEEPSEEK))
        .execution_provider_id(DEEPSEEK.provider)
        .model(DEEPSEEK.model)
        .reasoning_effort(DEEPSEEK.reasoning)
        .max_tokens(2048)
        .shared_memory(memory)
        .session_id(RESUME_SESSION)
        .working_dir(working_dir)
        .role_prompt("You are exercising deterministic durable history. Follow exact output instructions and preserve user-provided codes.")
        .build()
}

async fn resume_exercise(endpoint: &str, record: bool) -> mimir_types::Result<ResumeEvidence> {
    let directory = tempfile::Builder::new()
        .prefix("mimir-replay-")
        .tempdir()
        .expect("temporary history directory");
    let sessions = directory.path().join("sessions");

    let initial_store = Arc::new(JsonlSessionStore::with_cwd(&sessions, directory.path()));
    let initial = resume_agent(
        endpoint,
        record,
        Arc::clone(&initial_store),
        directory.path(),
    )?;
    let first = initial
        .run(RunInput::new(format!(
            "Remember the durable session code {RESUME_SENTINEL}. Reply with exactly STORED and nothing else."
        )))
        .await?;
    assert_eq!(first.stop_reason, StopReason::EndTurn);
    drop(initial);
    drop(initial_store);

    let reopened_store = Arc::new(JsonlSessionStore::with_cwd(&sessions, directory.path()));
    let projection = reopened_store
        .project_session(RESUME_SESSION, SessionLeafTarget::Default)
        .await?;
    let restored_messages = projection.model_messages.len();
    let reopened = resume_agent(
        endpoint,
        record,
        Arc::clone(&reopened_store),
        directory.path(),
    )?;
    reopened.restore_session_projection(&projection);
    let continued = reopened
        .run(RunInput::continue_task(
            "Reply with only the durable session code from the earlier run.",
        ))
        .await?;
    assert_eq!(continued.stop_reason, StopReason::EndTurn);

    let transcript = reopened_store.load_transcript(RESUME_SESSION).await?;
    Ok(ResumeEvidence {
        first_reply: first.text().trim().to_string(),
        continuation: continued.text().trim().to_string(),
        restored_messages,
        completed_runs: transcript
            .entries
            .iter()
            .filter_map(|entry| entry.run_lifecycle())
            .filter(|run| run.status == mimir_memory::RunLifecycleStatus::Completed)
            .count(),
    })
}

async fn scenario<T, F, Fut>(model: ScenarioModel, name: &str, exercise: F) -> T
where
    F: FnOnce(String, bool) -> Fut,
    Fut: Future<Output = T>,
{
    native_vcr::run(
        model,
        name,
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/recordings"),
        mimir_test_support::TransportOptions::default(),
        exercise,
    )
    .await
}

#[tokio::test]
async fn glm_compresses_completed_history_and_continues() {
    let evidence = scenario(GLM, "compression", |endpoint, record| async move {
        compression_exercise(&endpoint, record).await
    })
    .await
    .expect("GLM compression workflow");

    assert_eq!(
        evidence.first_turns, 2,
        "tool call must have a follow-up turn"
    );
    assert_eq!(
        evidence.tool_calls, 1,
        "the real tool must execute exactly once"
    );
    assert_eq!(evidence.compactions, 1, "one hard checkpoint must persist");
    assert!(
        evidence.durable_sentinel,
        "raw public history must be retained"
    );
    assert!(
        evidence.projected_checkpoint,
        "projection must contain checkpoint facts"
    );
    assert!(
        evidence.projected_sentinel,
        "checkpoint must retain the tool fact"
    );
    assert_eq!(evidence.continuation, COMPRESSION_SENTINEL);
}

#[tokio::test]
async fn deepseek_reopens_durable_session_and_continues() {
    let evidence = scenario(DEEPSEEK, "session-resume", |endpoint, record| async move {
        resume_exercise(&endpoint, record).await
    })
    .await
    .expect("DeepSeek session resume workflow");

    assert_eq!(evidence.first_reply, "STORED");
    assert!(
        evidence.restored_messages >= 2,
        "reopened projection must restore prior turns"
    );
    assert_eq!(evidence.completed_runs, 2, "both durable runs must finish");
    assert_eq!(evidence.continuation, RESUME_SENTINEL);
}
