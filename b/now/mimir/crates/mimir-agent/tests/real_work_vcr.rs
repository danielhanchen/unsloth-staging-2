// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{path::Path, process::Command, sync::Arc};

use mimir_agent::{Agent, AgentOutput, RunInput};
use mimir_memory::{JsonlSessionStore, SessionLeafTarget};
use mimir_test_support::{
    TransportOptions,
    native_vcr::{self, DEEPSEEK, GLM, LUNA, ScenarioModel},
};
use mimir_tools::{
    ToolCatalog, ToolContribution, ToolOwner, file_edit::EditFileTool, file_read::ReadFileTool,
    glob_tool::GlobTool, grep_tool::GrepTool, shell::ShellTool,
};
use mimir_types::{Message, StopReason};

const PACKAGE: &str = r#""""Word statistics for plain text."""
import re

WORD = re.compile(r"[a-z']+")


def words(text):
    """The words of `text`, lowercased, without surrounding punctuation."""
    return WORD.findall(text)


def frequencies(text):
    """How often each word occurs, most frequent first, ties alphabetical."""
    counts = {}
    for word in words(text):
        counts[word] = counts.get(word, 0) + 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))
"#;

const TESTS: &str = r#"import unittest

from textstats.wordfreq import frequencies, words


class WordsTest(unittest.TestCase):
    def test_punctuation_is_not_part_of_a_word(self):
        self.assertEqual(words("Hello, world!"), ["hello", "world"])

    def test_contractions_stay_whole(self):
        self.assertEqual(words("Don't stop"), ["don't", "stop"])


class FrequenciesTest(unittest.TestCase):
    def test_counts_ignore_case(self):
        self.assertEqual(frequencies("The cat and the hat"),
                         [("the", 2), ("and", 1), ("cat", 1), ("hat", 1)])


if __name__ == "__main__":
    unittest.main()
"#;

const PROMPT: &str = "The test suite of this Python package (textstats/wordfreq.py, tests/test_wordfreq.py) fails. Run it with `python3 -m unittest -v` from the project root, find the cause, and fix the library code under textstats/ (do not change the tests). Inspect files with the file and search tools; use the shell only to run the tests. Run the suite again to confirm it passes, then reply with one sentence naming the cause.";

const FOLLOW_UP: &str = "Add a unit test to tests/test_wordfreq.py showing that numbers are not words: words(\"Route 66 opens at 9\") is [\"route\", \"opens\", \"at\"]. Run the suite to confirm it passes, then reply with one sentence.";

const SESSION: &str = "real-work-fix";

fn unittest(project: &Path) -> std::process::Output {
    Command::new("python3")
        .args(["-m", "unittest", "-q"])
        .current_dir(project)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .expect("python3 runs")
}

fn agent(
    endpoint: &str,
    record: bool,
    model: ScenarioModel,
    project: &Path,
    memory: Option<Arc<JsonlSessionStore>>,
) -> mimir_types::Result<(Agent, Vec<ToolContribution>)> {
    let catalog = ToolCatalog::new();
    let owner = ToolOwner::new("vcr.real-work");
    let tools = [
        catalog.add(owner.clone(), Arc::new(ReadFileTool)),
        catalog.add(owner.clone(), Arc::new(GlobTool)),
        catalog.add(owner.clone(), Arc::new(GrepTool)),
        catalog.add(owner.clone(), Arc::new(EditFileTool)),
        catalog.add(owner, Arc::new(ShellTool)),
    ]
    .map(Result::unwrap);
    let mut builder = Agent::builder()
        .shared_provider(native_vcr::provider(endpoint, record, model))
        .execution_provider_id(model.provider)
        .model(model.model)
        .reasoning_effort(model.reasoning)
        .max_tokens(16_384)
        .tool_catalog(catalog.view())
        .session_id(SESSION)
        .working_dir(project);
    if let Some(memory) = memory {
        builder = builder.shared_memory(memory);
    }
    // The agent keeps its catalog view; the tools stay while these live.
    Ok((builder.build()?, tools.into()))
}

async fn exercise(
    endpoint: &str,
    record: bool,
    model: ScenarioModel,
    project: &Path,
) -> mimir_types::Result<AgentOutput> {
    let (agent, _tools) = agent(endpoint, record, model, project, None)?;
    agent.run(RunInput::new(PROMPT)).await
}

async fn exercise_resume(
    endpoint: &str,
    record: bool,
    model: ScenarioModel,
    project: &Path,
) -> mimir_types::Result<(AgentOutput, Vec<Message>)> {
    let sessions = project.parent().unwrap().join("sessions");
    let store = Arc::new(JsonlSessionStore::with_cwd(&sessions, project));
    let (first, tools) = agent(endpoint, record, model, project, Some(store.clone()))?;
    let fixed = first.run(RunInput::new(PROMPT)).await?;
    assert_eq!(fixed.stop_reason, StopReason::EndTurn);
    drop(first);
    drop(tools);
    drop(store);

    let store = Arc::new(JsonlSessionStore::with_cwd(&sessions, project));
    let projection = store
        .project_session(SESSION, SessionLeafTarget::Default)
        .await?;
    let (reopened, _tools) = agent(endpoint, record, model, project, Some(store.clone()))?;
    reopened.restore_session_projection(&projection);
    let followed = reopened.run(RunInput::continue_task(FOLLOW_UP)).await?;
    drop(reopened);
    Ok((followed, store.load(SESSION).await?))
}

/// The model's commands name this path, so it must be the same on replay.
fn project(prefix: &str, model: ScenarioModel) -> std::path::PathBuf {
    let root = Path::new("/tmp").join(format!("{prefix}-{}", model.fixture_dir));
    let _ = std::fs::remove_dir_all(&root);
    let project = root.join("project");
    for (path, text) in [
        ("textstats/__init__.py", ""),
        ("textstats/wordfreq.py", PACKAGE),
        ("tests/__init__.py", ""),
        ("tests/test_wordfreq.py", TESTS),
    ] {
        let path = project.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, text).unwrap();
    }
    project
}

async fn scenario(model: ScenarioModel, name: &str) {
    let project = project("mimir-real-work", model);
    assert!(
        !unittest(&project).status.success(),
        "the fixture starts failing"
    );

    let output = native_vcr::run(
        model,
        name,
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/recordings"),
        TransportOptions::default(),
        |endpoint, record| {
            let project = project.clone();
            async move { exercise(&endpoint, record, model, &project).await }
        },
    )
    .await
    .expect("real coding run");

    assert_eq!(output.stop_reason, StopReason::EndTurn);
    let suite = unittest(&project);
    assert!(
        suite.status.success(),
        "the model's fix makes the suite pass: {}",
        String::from_utf8_lossy(&suite.stderr)
    );
    assert_eq!(
        std::fs::read_to_string(project.join("tests/test_wordfreq.py")).unwrap(),
        TESTS,
        "the tests are unchanged"
    );
    let named = |name: &str| {
        output
            .tool_calls
            .iter()
            .filter(|call| call.name == name)
            .count()
    };
    assert!(named("edit_file") >= 1, "the fix is an edit");
    let last = |name: &str| output.tool_calls.iter().rposition(|call| call.name == name);
    assert!(
        last("shell") > last("edit_file"),
        "the suite runs after the last edit"
    );
    assert!(output.turns >= 4, "a multi-request run: {}", output.turns);
    assert!(output.usage.input_tokens > 0 && output.usage.output_tokens > 0);
    if model.provider == LUNA.provider {
        assert!(output.usage.cache_read_tokens > 0, "{:?}", output.usage);
    }
    std::fs::remove_dir_all(project.parent().unwrap()).unwrap();
}

#[tokio::test]
#[ignore = "needs a gpt-6-luna re-recording after the harness prompt change"]
async fn luna_fixes_a_failing_suite() {
    scenario(LUNA, "real-fix").await;
}

#[tokio::test]
async fn glm_fixes_a_failing_suite() {
    scenario(GLM, "real-fix").await;
}

#[tokio::test]
async fn deepseek_fixes_a_failing_suite() {
    scenario(DEEPSEEK, "real-fix").await;
}

#[tokio::test]
#[ignore = "needs a gpt-6-luna re-recording after the harness prompt change"]
async fn luna_resumes_the_fix_from_the_prompt_cache() {
    let project = project("mimir-real-work-resume", LUNA);
    let (output, stored) = native_vcr::run(
        LUNA,
        "real-fix-resume",
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/recordings"),
        TransportOptions::default(),
        |endpoint, record| {
            let project = project.clone();
            async move { exercise_resume(&endpoint, record, LUNA, &project).await }
        },
    )
    .await
    .expect("real coding run resumed after reopening");

    assert_eq!(output.stop_reason, StopReason::EndTurn);
    assert!(unittest(&project).status.success(), "the suite passes");
    let tests = std::fs::read_to_string(project.join("tests/test_wordfreq.py")).unwrap();
    assert!(tests.contains("Route 66"), "the follow-up test was added");
    assert!(
        tests.contains("test_counts_ignore_case"),
        "earlier tests stay"
    );
    let follow_up = stored
        .iter()
        .position(|message| {
            message
                .get_text()
                .is_some_and(|text| text.contains("Route 66 opens at 9"))
        })
        .expect("the follow-up is stored");
    let resumed = stored[follow_up..]
        .iter()
        .find_map(|message| match message {
            Message::Assistant(assistant) => assistant.usage.clone(),
            _ => None,
        })
        .expect("the reopened session's first answer is stored with its usage");
    assert!(resumed.cache_read_tokens > 0, "{resumed:?}");
    std::fs::remove_dir_all(project.parent().unwrap()).unwrap();
}
