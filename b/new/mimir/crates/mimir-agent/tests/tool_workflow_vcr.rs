// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{collections::HashSet, path::Path, sync::Arc};

use mimir_agent::{Agent, AgentOutput, RunInput};
use mimir_memory::JsonlSessionStore;
use mimir_test_support::native_vcr::{self, GLM, LUNA, ScenarioModel};
use mimir_tools::{ToolCatalog, ToolOwner, file_read::ReadFileTool, glob_tool::GlobTool};
use mimir_types::{ContentBlock, Message, StopReason};

const SESSION: &str = "real-tool-workflow";
const CONTENT: &str = "amber-north-246";

async fn exercise(
    endpoint: &str,
    record: bool,
    model: ScenarioModel,
    recover: bool,
) -> mimir_types::Result<(AgentOutput, Vec<Message>, std::path::PathBuf)> {
    let directory = tempfile::Builder::new()
        .prefix("mimir-replay-")
        .tempdir()
        .unwrap();
    let project = directory.path().join("project");
    std::fs::create_dir_all(project.join("notes")).unwrap();
    let file = if recover {
        "release.txt"
    } else {
        "notes/release.txt"
    };
    std::fs::write(project.join(file), format!("{CONTENT}\n")).unwrap();
    let memory = Arc::new(JsonlSessionStore::with_cwd(
        directory.path().join("sessions"),
        &project,
    ));
    let catalog = ToolCatalog::new();
    let owner = ToolOwner::new("vcr.real-files");
    let _read = catalog.add(owner.clone(), Arc::new(ReadFileTool)).unwrap();
    let _glob = (!recover).then(|| catalog.add(owner, Arc::new(GlobTool)).unwrap());
    let agent = Agent::builder()
        .shared_provider(native_vcr::provider(endpoint, record, model))
        .execution_provider_id(model.provider)
        .model(model.model)
        .reasoning_effort(model.reasoning)
        .max_tokens(2048)
        .tool_catalog(catalog.view())
        .shared_memory(memory.clone())
        .session_id(SESSION)
        .working_dir(&project)
        .role_prompt("Carry out the user's small filesystem task exactly. Use only the necessary tools and give the requested short answer.")
        .build()?;
    let prompt = if recover {
        "Read missing.txt using read_file first. If the file is missing, recover by reading release.txt using read_file. Do not retry missing.txt or use other tools. Then reply with only the exact text from the existing file, without formatting."
    } else {
        "Find the single notes/*.txt file with search_paths_by_glob (path '.', pattern 'notes/*.txt'). Then read that discovered file using read_file. Use each tool exactly once, in that order. Reply with only the file's exact text, without formatting."
    };
    let output = agent.run(RunInput::new(prompt)).await?;
    // Reopen the store from disk rather than trusting the agent's in-memory history.
    drop(agent);
    drop(memory);
    let stored = JsonlSessionStore::with_cwd(directory.path().join("sessions"), &project)
        .load(SESSION)
        .await?;
    assert_eq!(
        std::fs::read_to_string(project.join(file)).unwrap(),
        format!("{CONTENT}\n")
    );
    assert!(!project.join("missing.txt").exists());
    Ok((output, stored, project))
}

fn verify(output: &AgentOutput, stored: &[Message], project: &Path, recover: bool) {
    assert_eq!(output.stop_reason, StopReason::EndTurn);
    assert_eq!(output.text().trim(), CONTENT);
    assert_eq!(
        output.turns, 3,
        "two dependent tool requests followed by the answer"
    );
    assert!(output.usage.input_tokens > 0 && output.usage.output_tokens > 0);
    assert_eq!(output.tool_calls.len(), 2);
    let first = &output.tool_calls[0];
    let second = &output.tool_calls[1];
    assert_eq!(
        first.name,
        if recover {
            "read_file"
        } else {
            "search_paths_by_glob"
        }
    );
    assert_eq!(first.is_error, recover);
    if recover {
        let paths = first.input["paths"].as_array().unwrap();
        assert_eq!(paths.len(), 1);
        assert_eq!(
            project.join(paths[0].as_str().unwrap()),
            project.join("missing.txt")
        );
        assert!(first.result.contains("not found"), "{}", first.result);
    } else {
        assert_eq!(first.input["pattern"], "notes/*.txt");
        assert!(first.result.contains("release.txt"));
    }
    assert_eq!(second.name, "read_file");
    assert!(!second.is_error);
    assert!(second.result.contains(CONTENT));
    let expected = project.join(if recover {
        "release.txt"
    } else {
        "notes/release.txt"
    });
    let paths = second.input["paths"].as_array().unwrap();
    assert_eq!(paths.len(), 1);
    assert_eq!(project.join(paths[0].as_str().unwrap()), expected);
    let results = stored
        .iter()
        .filter_map(Message::as_tool_result)
        .collect::<Vec<_>>();
    assert_eq!(
        results.len(),
        2,
        "each real tool result must be persisted once"
    );
    let ids = results
        .iter()
        .map(|result| result.invocation_id.as_deref().unwrap())
        .collect::<HashSet<_>>();
    assert_eq!(ids.len(), 2);
    for (result, tool) in results.iter().zip(&output.tool_calls) {
        assert_eq!(result.tool_call_id, tool.id);
        assert_eq!(result.tool_name, tool.name);
        assert_eq!(result.is_error, tool.is_error);
        assert_eq!(
            result.invocation_id.as_deref(),
            Some(tool.invocation_id.as_str())
        );
    }
    let calls = stored
        .iter()
        .filter_map(|message| match message {
            Message::Assistant(assistant) => Some(assistant),
            _ => None,
        })
        .flat_map(|message| match &message.content {
            mimir_types::MessageContent::Blocks(blocks) => blocks.as_slice(),
            mimir_types::MessageContent::Text(_) => &[],
        })
        .filter(|block| matches!(block, ContentBlock::ToolCall { .. }))
        .count();
    assert_eq!(calls, 2);
    assert_eq!(stored.last().unwrap().get_text().unwrap().trim(), CONTENT);
}

async fn scenario(model: ScenarioModel, name: &str, recover: bool) {
    let (output, stored, project) = native_vcr::run(
        model,
        name,
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/recordings"),
        mimir_test_support::TransportOptions::default(),
        |endpoint, record| async move { exercise(&endpoint, record, model, recover).await },
    )
    .await
    .expect("real filesystem tool workflow");
    verify(&output, &stored, &project, recover);
}

#[tokio::test]
#[ignore = "needs a gpt-6-luna re-recording after the harness prompt change"]
async fn luna_recovers_from_missing_file() {
    scenario(LUNA, "tool-error-recovery", true).await;
}

#[tokio::test]
async fn glm_discovers_then_reads_file() {
    scenario(GLM, "search-then-read", false).await;
}
