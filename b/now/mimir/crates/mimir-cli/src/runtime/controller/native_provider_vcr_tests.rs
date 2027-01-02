// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{collections::HashMap, path::Path, sync::Arc};

use mimir_agent::{DelegationContextSnapshot, RunInput, SessionMode};
use mimir_memory::PlanLifecycleStatus;
use mimir_plugin::session_control::PlanDecision;
use mimir_test_support::{
    NormalizationRule,
    native_vcr::{self, DEEPSEEK, GLM, LUNA, ScenarioModel},
};
use mimir_tools::{Extensions, Tool, ToolContext, ToolRuntimeState};
use mimir_types::{StopReason, TaskIntent};
use serde_json::json;
use tokio_util::sync::CancellationToken;

use super::SessionController;
use crate::{
    agent::{MimirAgentBuilder, ParentAgentBuild},
    llm::connection::connection_for_saved_model,
    runtime::{RuntimeHost, SessionFrontend, SessionHost},
    session::{SessionConfig, ThinkingEffort},
    subagents::{runs::SubagentRuns, tools::AgentTool},
};

const DELEGATION_SENTINEL: &str = "luna-child-ember-482";
const IMPLEMENTATION_SENTINEL: &str = "deepseek-plan-forge-917";

fn fixture_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/recordings/workflows")
}

fn workflow_options() -> mimir_test_support::TransportOptions {
    let mut options = mimir_test_support::TransportOptions::default();
    // Identifiers map to a stable token that replay restores to the current run's value.
    options.normalization_rules.extend([
        NormalizationRule::replace(
            "workflow-temp-dir",
            r"/tmp/mimir-vcr-(?:plan|delegation)-[A-Za-z0-9]+",
            "/tmp/<workflow-temp>",
        ),
        NormalizationRule::new(
            "delegation-assignment-id",
            r"assignment-\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}-\d{3}Z_[0-9a-f-]{36}",
        ),
        NormalizationRule::new(
            "plan-artifact-filename",
            r"\d{4}-\d{2}-\d{2}t\d{2}-\d{2}-\d{2}-[a-z0-9-]+\.md",
        ),
        NormalizationRule::new("subagent-id", r"agent-[0-9a-f]{16}"),
    ]);
    options
}

fn session_config(cwd: &Path, state: &Path, id: &str) -> SessionConfig {
    let mut session = SessionConfig::with_id(cwd, id);
    session.dir = state.join("sessions");
    session.agent_dir = state.join("agent");
    session.thinking_effort = ThinkingEffort::High;
    session
}

fn configured_builder(
    session: &SessionConfig,
    model: ScenarioModel,
    provider: Arc<dyn mimir_provider::Provider>,
) -> (MimirAgentBuilder, crate::llm::connection::Connection) {
    let builder = MimirAgentBuilder::new(
        session.clone(),
        crate::mcp::McpRuntime::empty(),
        mimir_tools::prompt_context::PromptContextRegistry::new(),
    )
    .with_test_provider(
        model.provider,
        model.model,
        Some(
            mimir_provider::registry::ThinkingLevelMap::from_effort_values([
                "low", "medium", "high", "max",
            ]),
        ),
        provider,
    );
    let connection =
        connection_for_saved_model(model.provider, model.model, session, &HashMap::new())
            .expect("resolve registered native provider");
    assert_eq!(connection.context_window(), model.context_window);
    (builder, connection)
}

async fn exercise_delegation(
    endpoint: String,
    record: bool,
) -> Result<
    (
        mimir_tools::ToolResult,
        Vec<crate::subagents::runs::SubagentSnapshot>,
        Vec<(mimir_types::SubagentRunStatus, Option<String>)>,
    ),
    String,
> {
    let temp = tempfile::Builder::new()
        .prefix("mimir-vcr-delegation-")
        .tempdir()
        .map_err(|error| error.to_string())?;
    let mut session = session_config(temp.path(), temp.path(), "native-vcr-delegation");
    session.subagents.enabled = true;
    let (builder, connection) = configured_builder(
        &session,
        LUNA,
        native_vcr::provider(&endpoint, record, LUNA),
    );
    let parent = Arc::new(
        builder
            .build_parent(ParentAgentBuild {
                connection: &connection,
                trace_recorder: None,
                interactive: false,
                session_memory: Arc::new(mimir_memory::JsonlSessionStore::temporary()),
                subagents: None,
            })
            .map_err(|error| error.to_string())?,
    );
    let runs = SubagentRuns::new(session.id.clone(), 1, |_| {});
    let journal = mimir_memory::DelegationStore::new(temp.path().join("delegations"), &session.id)
        .map_err(|error| error.to_string())?;
    runs.set_journal(journal.clone());
    crate::subagents::runtime::configure(&runs, &connection, &builder, &HashMap::new(), false);

    let extensions = Extensions::default();
    extensions.insert(DelegationContextSnapshot {
        current_request: "Delegate a deterministic child response.".to_string(),
        references: Vec::new(),
        skills: Vec::new(),
        task_intent: TaskIntent::Task,

        plan_markdown: None,
        issue_updates: Vec::new(),
        plan_artifact: None,
        parent_mode: SessionMode::Build,
    });
    let context = ToolContext {
        working_dir: temp.path().to_path_buf(),
        session_id: session.id.clone(),
        cancel_token: CancellationToken::new(),
        tool_call_id: Some("delegation-call".to_string()),
        invocation_id: Some("delegation-invocation".to_string()),
        invocation_deadline: None,
        session_mode: SessionMode::Build,
        tool_runtime: ToolRuntimeState::new(),
        extensions,
    };
    let result = AgentTool::new(runs.clone())
        .execute(
            json!({
                "operation": {"kind": "launch", "agent": "explore"},
                "brief": {
                    "objective": format!("Reply with exactly {DELEGATION_SENTINEL} and nothing else. Do not use tools.")
                },
                "description": "Return the delegation sentinel",
                "run_in_background": false,
                "reasoning_level": "high"
            }),
            &context,
        )
        .await;
    let (snapshots, durable) = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            let snapshots = runs.snapshots();
            let durable = journal.load().map_err(|error| error.to_string())?;
            if snapshots
                .first()
                .is_some_and(|snapshot| snapshot.status.is_terminal())
                && durable
                    .first()
                    .is_some_and(|record| record.status.is_terminal())
            {
                break Ok::<_, String>((snapshots, durable));
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .map_err(|_| "delegation persistence did not settle".to_string())??;
    let persisted = durable
        .into_iter()
        .map(|record| (record.status, record.result))
        .collect();
    parent
        .quiesce_for_host(std::time::Duration::from_secs(5))
        .await;
    Ok((result, snapshots, persisted))
}

#[tokio::test]
#[ignore = "needs a gpt-6-luna re-recording after the harness prompt change"]
async fn luna_foreground_subagent_delegation() {
    let result = native_vcr::run(
        LUNA,
        "foreground-subagent-delegation",
        &fixture_root(),
        workflow_options(),
        exercise_delegation,
    )
    .await
    .expect("real foreground delegation workflow");
    let (tool_result, snapshots, persisted) = result;
    assert!(
        !tool_result.is_error,
        "delegation failed: {}",
        tool_result.content
    );
    assert!(tool_result.content.contains(DELEGATION_SENTINEL));
    assert_eq!(snapshots.len(), 1);
    assert_eq!(
        snapshots[0].status,
        crate::subagents::runs::SubagentRunStatus::Completed
    );
    assert!(!snapshots[0].background);
    assert_eq!(snapshots[0].attempt, 1);
    assert_eq!(persisted.len(), 1, "the real child attempt must be durable");
    assert_eq!(persisted[0].0, mimir_types::SubagentRunStatus::Completed);
    assert!(
        persisted[0]
            .1
            .as_deref()
            .is_some_and(|result| result.contains(DELEGATION_SENTINEL))
    );
}

/// The returned builder owns the provider's catalog registration, so it must outlive the workflow.
async fn session_controller(
    cwd: &Path,
    state: &Path,
    endpoint: &str,
    record: bool,
    model: ScenarioModel,
    mode: SessionMode,
    subagents: bool,
) -> Result<(Arc<SessionController>, MimirAgentBuilder), String> {
    let mut session = session_config(cwd, state, "native-vcr-plan");
    session.subagents.enabled = subagents;
    let mut host = SessionHost::for_test(session.clone());
    let builder = MimirAgentBuilder::for_session(
        session.clone(),
        host.mcp.clone(),
        host.tool_catalog.clone(),
        mimir_tools::prompt_context::PromptContextRegistry::new(),
        &crate::config::ConfigStore::from_agent_dir(&session.agent_dir),
        &HashMap::new(),
    )
    .0
    .with_tool_runtime(Arc::clone(&host.tool_runtime))
    .with_tool_extensions(host.tool_extensions.clone())
    .with_observation_broker(host.observation_broker())
    .with_agent_interception(host.agent_interception.clone())
    .with_test_provider(
        model.provider,
        model.model,
        Some(
            mimir_provider::registry::ThinkingLevelMap::from_effort_values([
                "low", "medium", "high", "max",
            ]),
        ),
        native_vcr::provider(endpoint, record, model),
    );
    let connection =
        connection_for_saved_model(model.provider, model.model, &session, &HashMap::new())
            .map_err(|error| error.to_string())?;
    crate::subagents::runtime::configure(
        &host.subagents,
        &connection,
        &builder,
        &HashMap::new(),
        false,
    );
    let agent = Arc::new(
        builder
            .build_parent(ParentAgentBuild {
                connection: &connection,
                trace_recorder: None,
                interactive: false,
                session_memory: Arc::clone(&host.memory),
                subagents: Some(host.subagents.clone()),
            })
            .map_err(|error| error.to_string())?,
    );
    host.session.attach_agent(agent);
    host.connected_provider = Some(connection.clone());
    let runtime = RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&session.agent_dir),
        SessionFrontend::Headless,
    );
    let controller = Arc::new(SessionController::new(
        runtime,
        host,
        Arc::new(std::sync::Mutex::new(CancellationToken::new())),
    ));
    controller
        .configure(crate::runtime::config::SessionConfigChange {
            mode: Some(mode),
            reasoning: Some(ThinkingEffort::High),
            ..Default::default()
        })
        .await
        .map_err(|error| error.to_string())?;
    Ok((controller, builder))
}

async fn prompt(controller: &Arc<SessionController>, text: String) -> Result<(), String> {
    let completion = controller
        .acquire_prompt()?
        .run(RunInput::new(text))
        .await
        .map_err(|error| error.to_string())?;
    let outcome = completion
        .outcome
        .clone()
        .map_err(|error| error.to_string())?;
    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    Ok(())
}

async fn implement_plan(
    controller: &Arc<SessionController>,
) -> Result<Vec<PlanLifecycleStatus>, String> {
    let review = controller.projection().await?;
    let lifecycle = review
        .latest_plan_lifecycle
        .clone()
        .ok_or("proposed plan lifecycle missing")?;
    assert_eq!(lifecycle.status, PlanLifecycleStatus::ReviewPending);
    let mut statuses = vec![lifecycle.status];
    let request_id = controller
        .decide_plan(
            &lifecycle.artifact.plan_id,
            &lifecycle.fingerprint,
            lifecycle.status,
            PlanDecision::Implement,
        )
        .await?
        .ok_or("implement decision did not start work")?;
    statuses.push(PlanLifecycleStatus::Accepted);

    tokio::time::timeout(std::time::Duration::from_secs(120), async {
        loop {
            let projection = controller.projection().await?;
            if let Some(status) = projection
                .latest_plan_lifecycle
                .as_ref()
                .map(|lifecycle| lifecycle.status)
            {
                if statuses.last() != Some(&status) {
                    statuses.push(status);
                }
                if status == PlanLifecycleStatus::Completed {
                    let command = projection
                        .prompt_commands
                        .iter()
                        .find(|command| command.command_id == request_id)
                        .ok_or("implementation command missing")?;
                    if command.status == mimir_memory::PromptCommandStatus::Completed {
                        break Ok::<(), String>(());
                    }
                }
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .map_err(|_| "implementation did not complete".to_string())??;
    Ok(statuses)
}

async fn session_messages(controller: &SessionController) -> Vec<mimir_types::Message> {
    controller
        .host_for_test_async()
        .await
        .session
        .agent()
        .unwrap()
        .messages()
}

async fn exercise_plan(endpoint: String, record: bool) -> Result<Vec<PlanLifecycleStatus>, String> {
    let temp = tempfile::Builder::new()
        .prefix("mimir-vcr-plan-")
        .tempdir()
        .map_err(|error| error.to_string())?;
    let (controller, _registration) = session_controller(
        temp.path(),
        temp.path(),
        &endpoint,
        record,
        DEEPSEEK,
        SessionMode::Plan,
        false,
    )
    .await?;
    prompt(&controller, format!(
        "Propose a one-stage implementation plan. During implementation, reply with exactly {IMPLEMENTATION_SENTINEL} and nothing else. Do not inspect files and do not use tools."
    ))
    .await?;
    let statuses = implement_plan(&controller).await?;
    assert!(session_messages(&controller).await.iter().any(|message| {
        message
            .get_text()
            .is_some_and(|text| text.contains(IMPLEMENTATION_SENTINEL))
    }));
    controller.shutdown().await?;
    Ok(statuses)
}

#[tokio::test]
async fn deepseek_plan_propose_accept_implement() {
    let statuses = native_vcr::run(
        DEEPSEEK,
        "plan-propose-accept-implement",
        &fixture_root(),
        workflow_options(),
        exercise_plan,
    )
    .await
    .expect("real plan workflow");
    assert_eq!(statuses.first(), Some(&PlanLifecycleStatus::ReviewPending));
    assert!(statuses.contains(&PlanLifecycleStatus::Accepted));
    assert!(statuses.contains(&PlanLifecycleStatus::Implementing));
    assert_eq!(statuses.last(), Some(&PlanLifecycleStatus::Completed));
}

/// The model's tool calls name the project path, so it must be the same on replay.
fn fixed_project(root: &Path, files: &[(&str, &str)]) -> Result<std::path::PathBuf, String> {
    let _ = std::fs::remove_dir_all(root);
    let project = root.join("project");
    for (path, text) in files {
        let path = project.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).map_err(|error| error.to_string())?;
        std::fs::write(path, text).map_err(|error| error.to_string())?;
    }
    Ok(project)
}

const GREETER: &str = "import sys\n\n\ndef greeting():\n    return \"Hello, world!\"\n\n\nif __name__ == \"__main__\":\n    print(greeting())\n    sys.exit(0)\n";

fn first_answer_usage(messages: &[mimir_types::Message]) -> Vec<mimir_types::Usage> {
    let mut usage = Vec::new();
    let mut awaiting = false;
    for message in messages {
        match message {
            mimir_types::Message::User(_) => awaiting = true,
            mimir_types::Message::Assistant(assistant) if awaiting => {
                if let Some(first) = &assistant.usage {
                    usage.push(first.clone());
                    awaiting = false;
                }
            }
            _ => {}
        }
    }
    usage
}

async fn exercise_mode_switches(
    endpoint: String,
    record: bool,
) -> Result<(String, Vec<PlanLifecycleStatus>, Vec<mimir_types::Usage>), String> {
    let root = Path::new("/tmp/mimir-vcr-modes-luna");
    let project = fixed_project(root, &[("greet.py", GREETER)])?;
    let (controller, _registration) = session_controller(
        &project,
        root,
        &endpoint,
        record,
        LUNA,
        SessionMode::Build,
        false,
    )
    .await?;
    prompt(
        &controller,
        "Read greet.py and tell me in one sentence what running it prints.".to_string(),
    )
    .await?;
    controller
        .configure(crate::runtime::config::SessionConfigChange {
            mode: Some(SessionMode::Plan),
            ..Default::default()
        })
        .await
        .map_err(|error| error.to_string())?;
    prompt(
        &controller,
        "Plan a change to greet.py: an optional first command-line argument replaces \"world\" in the greeting, so `python3 greet.py Ada` prints `Hello, Ada!` and no argument still prints `Hello, world!`. One stage; verify by running both commands.".to_string(),
    )
    .await?;
    let statuses = implement_plan(&controller).await?;
    let usage = first_answer_usage(&session_messages(&controller).await);
    controller.shutdown().await?;
    let greeter =
        std::fs::read_to_string(project.join("greet.py")).map_err(|error| error.to_string())?;
    let run = |args: &[&str]| {
        std::process::Command::new("python3")
            .arg(project.join("greet.py"))
            .args(args)
            .output()
            .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
            .map_err(|error| error.to_string())
    };
    assert_eq!(run(&["Ada"])?, "Hello, Ada!", "{greeter}");
    assert_eq!(run(&[])?, "Hello, world!", "{greeter}");
    std::fs::remove_dir_all(root).map_err(|error| error.to_string())?;
    Ok((greeter, statuses, usage))
}

/// The stable prompt, tools and cache lane never change with the mode.
#[tokio::test]
#[ignore = "needs a gpt-6-luna re-recording after the harness prompt change"]
async fn luna_build_plan_build_keeps_the_prompt_cache() {
    let (greeter, statuses, usage) = native_vcr::run(
        LUNA,
        "build-plan-build",
        &fixture_root(),
        workflow_options(),
        exercise_mode_switches,
    )
    .await
    .expect("real Build, Plan and Build workflow");
    assert!(greeter.contains("sys.argv"), "{greeter}");
    assert_eq!(statuses.last(), Some(&PlanLifecycleStatus::Completed));
    assert_eq!(
        usage.len(),
        3,
        "a Build answer, a plan, an implementation: {usage:?}"
    );
    for (index, usage) in usage.iter().enumerate().skip(1) {
        assert!(
            usage.cache_read_tokens > 0,
            "answer {index} after a mode switch: {usage:?}"
        );
    }
}

const CHANGELOG: &str = "# Changelog\n\n## 2.4.0\n\n- Faster index rebuilds.\n\n## 2.3.1\n\n- Fix a crash on empty input.\n";
const RELEASE_MODULE: &str =
    "\"\"\"Release metadata.\"\"\"\n\nRELEASE_CODENAME = \"quiet-harbor\"\n";

async fn exercise_background_delegation(
    endpoint: String,
    record: bool,
) -> Result<
    (
        Vec<mimir_types::Message>,
        Vec<crate::subagents::runs::SubagentSnapshot>,
    ),
    String,
> {
    let root = Path::new("/tmp/mimir-vcr-background-glm");
    let project = fixed_project(
        root,
        &[
            ("CHANGELOG.md", CHANGELOG),
            ("src/app/__init__.py", ""),
            ("src/app/cli.py", "def main():\n    print(\"app\")\n"),
            ("src/app/meta/release.py", RELEASE_MODULE),
        ],
    )?;
    let (controller, _registration) = session_controller(
        &project,
        root,
        &endpoint,
        record,
        GLM,
        SessionMode::Build,
        true,
    )
    .await?;
    prompt(
        &controller,
        "Launch one background explore subagent to find which file under src/ assigns RELEASE_CODENAME and what value it assigns. While it works, read CHANGELOG.md yourself and note the newest version. Then call wait_for_updates for the subagent's result and reply with exactly one line: `version <version>, codename <codename>`.".to_string(),
    )
    .await?;
    let messages = session_messages(&controller).await;
    let snapshots = controller.host_for_test_async().await.subagents.snapshots();
    controller.shutdown().await?;
    std::fs::remove_dir_all(root).map_err(|error| error.to_string())?;
    Ok((messages, snapshots))
}

#[tokio::test]
async fn glm_background_subagent_and_parent_work_concurrently() {
    let (messages, snapshots) = native_vcr::run(
        GLM,
        "background-subagent-delegation",
        &fixture_root(),
        workflow_options(),
        exercise_background_delegation,
    )
    .await
    .expect("real background delegation workflow");
    let answer = messages
        .last()
        .and_then(mimir_types::Message::get_text)
        .expect("a final answer");
    assert_eq!(
        answer.trim().trim_matches('`'),
        "version 2.4.0, codename quiet-harbor"
    );
    let called = |name: &str| {
        messages.iter().any(|message| {
            message.get_tool_call_blocks().iter().any(|block| {
                matches!(block, mimir_types::ContentBlock::ToolCall { name: called, .. } if called == name)
            })
        })
    };
    assert!(called("agent") && called("wait_for_updates") && called("read_file"));
    assert_eq!(snapshots.len(), 1, "one child");
    assert!(snapshots[0].background);
    assert_eq!(
        snapshots[0].status,
        crate::subagents::runs::SubagentRunStatus::Completed
    );
}

const SLUG_MODULE: &str = "def slugify(text):\n    \"\"\"A URL slug: lowercase words joined by single hyphens.\"\"\"\n    raise NotImplementedError\n";
const SLUG_TESTS: &str = "import unittest\n\nfrom slug import slugify\n\n\nclass SlugifyTest(unittest.TestCase):\n    def test_words_are_lowercased_and_hyphenated(self):\n        self.assertEqual(slugify(\"Hello World\"), \"hello-world\")\n\n    def test_punctuation_and_runs_of_space_collapse(self):\n        self.assertEqual(slugify(\"  Rust, Wasm & You!  \"), \"rust-wasm-you\")\n\n    def test_empty_text_is_an_empty_slug(self):\n        self.assertEqual(slugify(\"\"), \"\")\n\n\nif __name__ == \"__main__\":\n    unittest.main()\n";
const GOAL: &str = "Implement slugify in slug.py so `python3 -m unittest -q` passes in this project, without changing test_slug.py. Inspect files with the file and search tools; use the shell only to run Python.";

async fn exercise_goal(
    endpoint: String,
    record: bool,
) -> Result<(mimir_types::GoalRecord, Vec<mimir_types::Message>, bool), String> {
    let root = Path::new("/tmp/mimir-vcr-goal-deepseek");
    let project = fixed_project(
        root,
        &[("slug.py", SLUG_MODULE), ("test_slug.py", SLUG_TESTS)],
    )?;
    let (controller, _registration) = session_controller(
        &project,
        root,
        &endpoint,
        record,
        DEEPSEEK,
        SessionMode::Build,
        false,
    )
    .await?;
    let started = controller
        .execute_goal(
            crate::commands::GoalCommand::Start {
                objective: GOAL.to_string(),
                done_when: Vec::new(),
                max_rounds: None,
            },
            Some(RunInput::new(GOAL)),
            None,
        )
        .await?;
    let request_id = started.request_id.ok_or("the goal did not start a run")?;
    tokio::time::timeout(std::time::Duration::from_secs(280), async {
        loop {
            let projection = controller.projection().await?;
            if projection.prompt_commands.iter().any(|command| {
                command.command_id == request_id
                    && command.status == mimir_memory::PromptCommandStatus::Completed
            }) {
                break Ok::<(), String>(());
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    })
    .await
    .map_err(|_| "the goal run did not complete".to_string())??;
    let goal = controller
        .host_for_test_async()
        .await
        .session()
        .goal_record()
        .ok_or("the goal record is missing")?;
    let messages = session_messages(&controller).await;
    controller.shutdown().await?;
    let passes = std::process::Command::new("python3")
        .args(["-m", "unittest", "-q"])
        .current_dir(&project)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .status()
        .map_err(|error| error.to_string())?
        .success();
    let tests =
        std::fs::read_to_string(project.join("test_slug.py")).map_err(|error| error.to_string())?;
    assert_eq!(tests, SLUG_TESTS, "the tests are unchanged");
    std::fs::remove_dir_all(root).map_err(|error| error.to_string())?;
    Ok((goal, messages, passes))
}

#[tokio::test]
async fn deepseek_goal_finishes_through_the_completion_review() {
    let (goal, messages, passes) = native_vcr::run(
        DEEPSEEK,
        "goal-reviewed-completion",
        &fixture_root(),
        workflow_options(),
        exercise_goal,
    )
    .await
    .expect("real goal workflow");
    assert!(passes, "the finished goal leaves the suite passing");
    assert_eq!(goal.phase, mimir_types::GoalPhase::Complete, "{goal:?}");
    let completion = goal.completion.expect("an accepted completion");
    assert!(!completion.checklist.is_empty());
    let finished = messages.iter().any(|message| {
        message.get_tool_call_blocks().iter().any(|block| {
            matches!(block, mimir_types::ContentBlock::ToolCall { name, .. } if name == "finish_goal")
        })
    });
    assert!(finished, "the goal ends through finish_goal");
    let report = messages
        .last()
        .and_then(mimir_types::Message::get_text)
        .expect("a closing report");
    assert!(report.len() > 200, "a real closing report: {report}");
}
