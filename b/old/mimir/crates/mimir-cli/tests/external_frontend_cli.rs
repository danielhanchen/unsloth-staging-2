// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#![cfg(any(unix, windows))]
#[path = "support/process.rs"]
mod process;
#[path = "support/provider.rs"]
mod provider;

use mimir_agent::turn_mode::prompts::{BuildPromptContext, build_mode_contract};
use process::{FrontendProcess, ProcessSandbox, text_input};
use provider::ProviderServer;
use serde_json::{Value, json};
#[cfg(unix)]
use std::path::PathBuf;
use std::{fs, path::Path, process::Command, sync::OnceLock};

fn agent_request(provider: &ProviderServer) -> provider::ProviderRequest {
    let request = provider.request();
    assert!(
        request.body["messages"][0]["content"]
            .as_str()
            .is_some_and(|text| text.contains("### PRIMARY OBJECTIVE")),
        "only a main-agent provider turn is expected: {}",
        request.body
    );
    let mode = active_mode_contract(&request);
    assert!(
        mode.contains("You are operating in [BUILD] mode.")
            || mode.contains("You are operating in [PLAN] mode"),
        "provider request must use Build or Plan: {mode}"
    );
    request
}

fn active_mode_contract(request: &provider::ProviderRequest) -> &str {
    request.body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .rev()
        .filter_map(|message| message["content"].as_str())
        .find(|text| text.contains("### ACTIVE MODE"))
        .expect("retained active mode contract")
}

fn assert_build_mode(request: &provider::ProviderRequest) {
    let tools = request.body["tools"].as_array().expect("advertised tools");
    let has_tool = |name: &str| tools.iter().any(|tool| tool["function"]["name"] == name);
    let expected = build_mode_contract(BuildPromptContext {
        update_status_available: has_tool("update_status"),
        subagents_available: has_tool("agent") && has_tool("get_subagent_result"),
    });
    assert!(
        active_mode_contract(request).contains(&expected),
        "the provider should receive the current Build workflow for its tools"
    );
}

fn tool_result<'a>(request: &'a provider::ProviderRequest, id: &str) -> &'a str {
    let result = request.body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .rev()
        .find(|message| message["role"] == "tool")
        .expect("expected tool continuation, not an additional provider turn");
    assert_eq!(result["tool_call_id"], id);
    result["content"]
        .as_str()
        .expect("model-visible tool result")
}

fn assert_mode_observation(frontend: &mut FrontendProcess, request: &str, expected: &str) {
    let frame = frontend.matching(|frame| {
        frame["event"]["observation"]["request_id"] == request
            && frame["event"]["observation"]["observation"]["event"]["mode_selected"].is_object()
    });
    let mode = &frame["event"]["observation"]["observation"]["event"]["mode_selected"];
    // The session controller applies its configured mode before admitting the run.
    assert_eq!(
        mode,
        &json!({"mode":expected,"previous_mode":expected}),
        "{frame}"
    );
}

fn install(sandbox: &ProcessSandbox) {
    static PREPARED: OnceLock<()> = OnceLock::new();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    PREPARED.get_or_init(|| {
        // Rebuild the guests and the SDK consumer: cached Wasm may be stale.
        for (program, argument) in [
            ("cargo", "guests"),
            (
                if cfg!(windows) { "python" } else { "python3" },
                "tools/quality/verify_sdk.py",
            ),
        ] {
            let output = Command::new(program)
                .arg(argument)
                .current_dir(&root)
                .output()
                .expect("prepare current packaged SDK consumers");
            assert!(
                output.status.success(),
                "consumer preparation failed ({}):\n{}\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
    });
    let target = std::env::var_os("CARGO_TARGET_DIR")
        .map_or_else(|| root.join("target"), |target| root.join(target));
    let fixture = target.join("sdk-verification/external-frontend");
    assert!(
        fixture.join("plugin.wasm").is_file(),
        "packaged SDK verification must produce the current extracted-SDK consumer"
    );
    let result = sandbox.run(&["plugin", "install", fixture.to_str().unwrap()], None);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

fn create(frontend: &mut FrontendProcess, id: u64, handle: &str, cwd: &Path) -> String {
    frontend.call(id, "create", json!({"handle":handle,"cwd":cwd,"configuration":{"provider":"process-test","model":"offline","reasoning":"high"}}))
        ["info"]["id"].as_str().unwrap().to_string()
}

fn guest(sandbox: &ProcessSandbox, id: &str, artifact: &str) {
    let path = sandbox.agent_dir().join("plugins").join(id);
    fs::create_dir_all(&path).unwrap();
    fs::write(
        path.join("mimir-plugin.toml"),
        format!(
            "manifest_version = 1\nid = \"{id}\"\nversion = \"0.1.0\"\nartifact = \"plugin.wasm\"\n"
        ),
    )
    .unwrap();
    fs::write(
        path.join("plugin.wasm"),
        mimir_test_support::guest(artifact),
    )
    .unwrap();
}

fn probe(frontend: &mut FrontendProcess, id: u64, action: &Value) -> Value {
    let result = frontend.call(
        id,
        "command",
        json!({"handle":"parent","name":"session-probe","tail":action.to_string()}),
    );
    serde_json::from_str(
        result["display"]
            .as_str()
            .expect("transient command display"),
    )
    .unwrap()
}

#[test]
fn installed_frontend_runs_native_tools_and_restores_authoritative_history() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    install(&sandbox);
    fs::write(sandbox.project().join("unrelated.txt"), "preserve me\n").unwrap();
    let mut frontend = FrontendProcess::spawn(&sandbox);
    let session = create(&mut frontend, 1, "one", sandbox.project());
    frontend.call(2, "view", json!({"handle":"one"}));
    let request = frontend.prompt(
        3,
        "one",
        "Create evidence.txt containing real host tool, verify its contents, and leave unrelated.txt unchanged",
        "start",
    );
    let implementation = agent_request(&provider);
    assert_build_mode(&implementation);
    implementation.tool(
        "write-evidence",
        "write_file",
        &json!({"path":"evidence.txt","content":"real host tool\n"}),
    );
    let verification = agent_request(&provider);
    assert!(tool_result(&verification, "write-evidence").contains("evidence.txt"));
    verification.tool(
        "verify-evidence",
        "read_file",
        &json!({"paths":["evidence.txt"]}),
    );
    let continuation = agent_request(&provider);
    assert!(tool_result(&continuation, "verify-evidence").contains("real host tool"));
    assert_eq!(
        fs::read_to_string(sandbox.project().join("evidence.txt")).unwrap(),
        "real host tool\n"
    );
    assert_eq!(
        fs::read_to_string(sandbox.project().join("unrelated.txt")).unwrap(),
        "preserve me\n"
    );
    continuation.text("same answer");
    assert!(frontend.completed(&request)["event"]["completed"]["error"].is_null());
    assert_mode_observation(&mut frontend, &request, "build");
    provider.assert_no_request();
    let second = frontend.prompt(4, "one", "answer again", "start");
    agent_request(&provider).text("same answer");
    frontend.completed(&second);
    let snapshot = frontend.call(5, "history", json!({"handle":"one"}));
    assert_eq!(
        snapshot["entries"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|message| message.to_string().contains("same answer"))
            .count(),
        2
    );
    let listed = frontend.call(6, "list", json!({"cwd":sandbox.project()}));
    assert!(
        listed["sessions"]
            .as_array()
            .unwrap()
            .iter()
            .any(|info| info["id"] == session)
    );
    frontend.finish();
    let mut reopened = FrontendProcess::spawn(&sandbox);
    reopened.call(1, "open", json!({"handle":"one","session":session}));
    let restored = reopened.call(2, "history", json!({"handle":"one"}));
    assert_eq!(restored["entries"], snapshot["entries"]);
    assert_eq!(
        restored["cut"], snapshot["cut"],
        "reopening reads the same saved cut"
    );
    provider.assert_no_request();
    reopened.finish();
}

#[test]
fn build_explanation_reads_evidence_and_answers_without_unsolicited_writes() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    install(&sandbox);
    let source = "pub const RETRY_LIMIT: usize = 3;\n";
    fs::write(sandbox.project().join("retry.rs"), source).unwrap();
    let mut frontend = FrontendProcess::spawn(&sandbox);
    create(&mut frontend, 1, "one", sandbox.project());
    frontend.call(2, "view", json!({"handle":"one"}));
    let request = frontend.prompt(
        3,
        "one",
        "Explain the configured retry limit in retry.rs; do not change files",
        "start",
    );
    let investigation = agent_request(&provider);
    assert_build_mode(&investigation);
    investigation.tool("read-retry", "read_file", &json!({"paths":["retry.rs"]}));
    let answer = agent_request(&provider);
    assert!(tool_result(&answer, "read-retry").contains("RETRY_LIMIT: usize = 3"));
    answer.text("retry.rs sets RETRY_LIMIT to 3. No files were changed.");
    assert!(frontend.completed(&request)["event"]["completed"]["error"].is_null());
    assert_mode_observation(&mut frontend, &request, "build");
    provider.assert_no_request();
    let history = frontend.call(4, "history", json!({"handle":"one"}));
    assert!(
        history["entries"]
            .to_string()
            .contains("retry.rs sets RETRY_LIMIT to 3")
    );
    assert_eq!(
        fs::read_to_string(sandbox.project().join("retry.rs")).unwrap(),
        source
    );
    assert_eq!(fs::read_dir(sandbox.project()).unwrap().count(), 1);
    frontend.finish();
}

#[test]
fn build_run_only_reports_command_results_without_unrelated_edits() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    install(&sandbox);
    fs::write(sandbox.project().join("unrelated.txt"), "preserve me\n").unwrap();
    let mut frontend = FrontendProcess::spawn(&sandbox);
    create(&mut frontend, 1, "one", sandbox.project());
    frontend.call(2, "view", json!({"handle":"one"}));
    let request = frontend.prompt(
        3,
        "one",
        "Run echo RUN_ONLY_EVIDENCE and report its output and exit status; do not edit files",
        "start",
    );
    let run = agent_request(&provider);
    assert_build_mode(&run);
    run.tool(
        "run-only",
        "shell",
        &json!({"command":"echo RUN_ONLY_EVIDENCE","timeout_seconds":30,"yield_time_ms":10000}),
    );
    let answer = agent_request(&provider);
    let result = tool_result(&answer, "run-only");
    assert!(result.contains("RUN_ONLY_EVIDENCE"), "{result}");
    assert!(
        result.contains("Process completed, exit code 0"),
        "{result}"
    );
    answer.text(
        "echo RUN_ONLY_EVIDENCE exited 0 and printed RUN_ONLY_EVIDENCE. No files were changed.",
    );
    assert!(frontend.completed(&request)["event"]["completed"]["error"].is_null());
    assert_mode_observation(&mut frontend, &request, "build");
    provider.assert_no_request();
    let history = frontend.call(4, "history", json!({"handle":"one"}));
    assert!(
        history["entries"]
            .to_string()
            .contains("exited 0 and printed RUN_ONLY_EVIDENCE")
    );
    assert_eq!(
        fs::read_to_string(sandbox.project().join("unrelated.txt")).unwrap(),
        "preserve me\n"
    );
    assert_eq!(fs::read_dir(sandbox.project()).unwrap().count(), 1);
    frontend.finish();
}

#[test]
fn plan_mode_keeps_write_tools_visible_but_refuses_their_execution() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    install(&sandbox);
    let mut frontend = FrontendProcess::spawn(&sandbox);
    create(&mut frontend, 1, "one", sandbox.project());
    let state = frontend.call(2, "state", json!({"handle":"one"}));
    assert_eq!(state["configuration"]["mode"], "build");
    let configured = frontend.call(
        3,
        "configure",
        json!({"handle":"one","configuration":{"mode":"plan"}}),
    );
    assert_eq!(configured["mode"], "plan");
    provider.assert_no_request();
    frontend.call(4, "view", json!({"handle":"one"}));
    let request = frontend.prompt(5, "one", "Plan creating planned.txt", "start");
    let plan = agent_request(&provider);
    assert!(active_mode_contract(&plan).contains("[PLAN]"));
    plan.tool(
        "denied-write",
        "write_file",
        &json!({"path":"planned.txt","content":"must not be written"}),
    );
    let answer = agent_request(&provider);
    assert!(tool_result(&answer, "denied-write").contains("Plan mode is read-only"));
    assert!(!sandbox.project().join("planned.txt").exists());
    answer.text("Writes are refused in Plan mode. No implementation was performed.");
    assert!(frontend.completed(&request)["event"]["completed"]["error"].is_null());
    assert_mode_observation(&mut frontend, &request, "plan");
    let history = frontend.call(6, "history", json!({"handle":"one"}));
    let result = history["entries"]
        .as_array()
        .unwrap()
        .iter()
        .find_map(|entry| entry["item"]["message"].get("tool_result"))
        .expect("durable refused tool result");
    assert_eq!(result["tool_name"], "write_file");
    assert_eq!(result["is_error"], true);
    assert!(!sandbox.project().join("planned.txt").exists());
    provider.assert_no_request();
    frontend.finish();
}

#[test]
fn packaged_frontend_preserves_input_while_native_views_are_ready() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    install(&sandbox);
    let mut frontend = FrontendProcess::spawn(&sandbox);
    let first = create(&mut frontend, 1, "one", sandbox.project());
    let second = create(&mut frontend, 2, "two", sandbox.project());
    frontend.call(3, "view", json!({"handle":"one"}));
    frontend.call(4, "view", json!({"handle":"two"}));
    // Retries would conceal the cancellation-unsafe StreamRead regression.
    for index in 0..32 {
        let handle = if index % 2 == 0 { "one" } else { "two" };
        frontend.send(5 + index, "state", json!({"handle":handle}));
    }
    for index in 0..32 {
        let response = frontend.response(5 + index);
        assert!(response.get("error").is_none(), "{response}");
        let expected = if index % 2 == 0 { &first } else { &second };
        assert_eq!(response["result"]["info"]["id"], expected.as_str());
    }
    provider.assert_no_request();
    frontend.finish();
}

#[test]
fn packaged_sdk_effective_trust_overrides_saved_distrust_without_persisting() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    install(&sandbox);
    fs::create_dir(sandbox.project().join(".mimir")).unwrap();
    fs::write(
        sandbox.project().join(".mimir/settings.json"),
        json!({"hiddenModels":{"process-test":["offline"]}}).to_string(),
    )
    .unwrap();
    let trust =
        json!({sandbox.project().display().to_string().replace('\\', "/"): false}).to_string();
    fs::write(sandbox.agent_dir().join("trust.json"), &trust).unwrap();
    let saved_settings = fs::read(sandbox.agent_dir().join("settings.json")).unwrap();
    let mut frontend = FrontendProcess::spawn(&sandbox);
    let untrusted = frontend.call(1, "catalog", json!({"cwd":sandbox.project()}));
    assert!(
        untrusted
            .as_array()
            .unwrap()
            .iter()
            .any(|provider| provider["id"] == "process-test")
    );
    let trusted = frontend.call(
        2,
        "catalog",
        json!({"cwd":sandbox.project(),"project_trust":true}),
    );
    assert!(
        !trusted
            .as_array()
            .unwrap()
            .iter()
            .any(|provider| provider["id"] == "process-test")
    );
    let state = frontend.call(
        3,
        "create",
        json!({"handle":"one","cwd":sandbox.project(),"configuration":{},"project_trust":true}),
    );
    let id = state["info"]["id"].as_str().unwrap();
    frontend.call(
        4,
        "open",
        json!({"handle":"two","session":id,"project_trust":true}),
    );
    frontend.send(
        5,
        "open",
        json!({"handle":"wrong","session":id,"project_trust":false}),
    );
    let refused = frontend.response(5);
    assert!(
        refused["error"]
            .as_str()
            .is_some_and(|error| error.contains("project trust conflicts")),
        "{refused}"
    );
    frontend.call(6, "close", json!({"handle":"one"}));
    frontend.call(7, "close", json!({"handle":"two"}));
    frontend.call(
        8,
        "open",
        json!({"handle":"fresh-policy","session":id,"project_trust":false}),
    );
    frontend.call(9, "close", json!({"handle":"fresh-policy"}));
    provider.assert_no_request();
    frontend.finish();
    assert_eq!(
        fs::read_to_string(sandbox.agent_dir().join("trust.json")).unwrap(),
        trust
    );
    assert_eq!(
        fs::read(sandbox.agent_dir().join("settings.json")).unwrap(),
        saved_settings
    );
}

#[test]
fn a_second_process_opens_a_conversation_only_after_its_owner_closes_it() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    install(&sandbox);
    let mut owner = FrontendProcess::spawn(&sandbox);
    let session = create(&mut owner, 1, "one", sandbox.project());
    owner.call(2, "view", json!({"handle":"one"}));
    let request = owner.prompt(3, "one", "remember this", "start");
    agent_request(&provider).text("remembered");
    owner.completed(&request);

    let mut second = FrontendProcess::spawn(&sandbox);
    second.send(
        1,
        "open",
        json!({"handle":"one","session":session,"project_trust":true}),
    );
    let refused = second.response(1);
    assert!(
        refused["error"]
            .as_str()
            .is_some_and(|error| error.contains("already open somewhere else")),
        "{refused}"
    );
    let catalog = second.call(2, "catalog", json!({"cwd":sandbox.project()}));
    assert!(
        catalog
            .as_array()
            .unwrap()
            .iter()
            .any(|provider| provider["id"] == "process-test"),
        "{catalog}"
    );
    assert_eq!(owner.call(4, "close", json!({"handle":"one"})), "closed");
    second.call(3, "open", json!({"handle":"one","session":session}));
    let history = second.call(4, "history", json!({"handle":"one"}));
    assert!(history["entries"].to_string().contains("remembered"));
    second.call(5, "view", json!({"handle":"one"}));
    let submission = json!({
        "handle": "one",
        "input": text_input("once"),
        "delivery": "start",
        "key": "client-1",
    });
    let repeated = second.call(6, "prompt", submission.clone());
    agent_request(&provider).text("ran once");
    second.completed(repeated.as_str().unwrap());
    let again = second.call(7, "prompt", submission);
    assert_eq!(
        again, repeated,
        "a repeated submission key never runs again"
    );
    let state = second.call(8, "state", json!({"handle":"one"}));
    assert_eq!(
        state["requests"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|request| request["submission_key"] == "client-1")
            .count(),
        1
    );
    provider.assert_no_request();
    owner.finish();
    second.finish();
}

#[test]
fn exact_cancellation_preserves_queued_and_cross_session_work() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    install(&sandbox);
    let mut frontend = FrontendProcess::spawn(&sandbox);
    let first = create(&mut frontend, 1, "one", sandbox.project());
    let second = create(&mut frontend, 2, "two", sandbox.project());
    assert_ne!(first, second);
    frontend.call(3, "view", json!({"handle":"one"}));
    frontend.call(4, "view", json!({"handle":"two"}));
    let active = frontend.prompt(5, "one", "held first", "start");
    let held = agent_request(&provider);
    frontend.send(
        6,
        "prompt",
        json!({"handle":"one","input":text_input("must reject busy"),"delivery":"start"}),
    );
    assert!(
        frontend.response(6)["error"]
            .as_str()
            .unwrap()
            .contains("active")
    );
    let queued = frontend.prompt(7, "one", "queued successor", "follow_up");
    let other = frontend.prompt(8, "two", "independent session", "start");
    let held_other = agent_request(&provider);
    assert_eq!(
        frontend.call(9, "cancel", json!({"handle":"two","request":active})),
        false
    );
    assert_eq!(
        frontend.call(10, "cancel", json!({"handle":"one","request":active})),
        true
    );
    frontend.completed(&active);
    held.text("cancelled transport cannot append this answer");
    agent_request(&provider).text("queued successor completed");
    held_other.text("other session completed");
    frontend.completed(&queued);
    frontend.completed(&other);
    let one = frontend.call(11, "history", json!({"handle":"one"}));
    let two = frontend.call(12, "history", json!({"handle":"two"}));
    assert!(
        one["entries"]
            .to_string()
            .contains("queued successor completed")
    );
    assert!(
        !one["entries"]
            .to_string()
            .contains("other session completed")
    );
    assert!(
        !one["entries"]
            .to_string()
            .contains("cancelled transport cannot append")
    );
    assert!(
        two["entries"]
            .to_string()
            .contains("other session completed")
    );
    provider.assert_no_request();
    frontend.finish();
}

#[test]
fn sdk_commands_control_shared_sessions_and_native_tools_without_model_admission() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    install(&sandbox);
    guest(&sandbox, "dev.mimir.session-probe", "session_control");
    let child_cwd = sandbox.project().join("child");
    fs::create_dir(&child_cwd).unwrap();
    let mut frontend = FrontendProcess::spawn(&sandbox);
    create(&mut frontend, 1, "parent", sandbox.project());
    let child = probe(
        &mut frontend,
        2,
        &json!({"action":"create","name":"work","cwd":child_cwd,"configuration":{"provider":"process-test","model":"offline"}}),
    );
    let child_id = child["info"]["id"].as_str().unwrap();
    let second = probe(
        &mut frontend,
        3,
        &json!({"action":"open","name":"second","id":child_id}),
    );
    assert_eq!(second["info"]["id"], child_id);
    fs::write(
        sandbox.project().join("invocation.txt"),
        "parent conversation",
    )
    .unwrap();
    fs::write(child_cwd.join("invocation.txt"), "owned conversation").unwrap();
    for (id, name, expected) in [
        (4, Value::Null, "parent conversation"),
        (5, json!("work"), "owned conversation"),
    ] {
        let result = probe(
            &mut frontend,
            id,
            &json!({"action":"tools","name":name,"tool":"read_file","input":{"paths":["invocation.txt"]}}),
        );
        assert_eq!(result["is_error"], false);
        assert!(result["content"].as_str().unwrap().contains(expected));
    }
    provider.assert_no_request();
    let active = probe(
        &mut frontend,
        6,
        &json!({"action":"prompt","name":"work","input":text_input("held SDK prompt"),"delivery":"start","wait":false}),
    );
    let held = agent_request(&provider);
    let written = probe(
        &mut frontend,
        7,
        &json!({"action":"tools","name":"work","tool":"write_file","input":{"path":"during.txt","content":"during held model"}}),
    );
    assert_eq!(written["is_error"], false);
    assert_eq!(
        fs::read_to_string(child_cwd.join("during.txt")).unwrap(),
        "during held model"
    );
    frontend.call(8, "open", json!({"handle":"child","session":child_id}));
    frontend.call(9, "view", json!({"handle":"child"}));
    probe(&mut frontend, 10, &json!({"action":"drop","name":"work"}));
    probe(&mut frontend, 11, &json!({"action":"drop","name":"second"}));
    held.text("frontend still owns the session");
    frontend.completed(active["accepted"].as_str().unwrap());
    let snapshot = frontend.call(12, "history", json!({"handle":"child"}));
    assert!(
        snapshot["entries"]
            .to_string()
            .contains("frontend still owns the session")
    );
    let parent = frontend.call(13, "history", json!({"handle":"parent"}));
    // Command Display responses are not messages.
    let entries = parent["entries"].as_array().unwrap();
    assert_eq!(
        entries.len(),
        2,
        "Display must not add transcript entries: {parent}"
    );
    let blocks = entries[0]["item"]["message"]["assistant"]["content"]["blocks"]
        .as_array()
        .unwrap();
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0]["tool_call"]["name"], "read_file");
    let result = &entries[1]["item"]["message"]["tool_result"];
    assert_eq!(result["tool_name"], "read_file");
    assert_eq!(result["is_error"], false);
    let state = frontend.call(14, "state", json!({"handle":"parent"}));
    assert!(state["requests"].as_array().unwrap().is_empty());
    provider.assert_no_request();
    frontend.finish();
}

#[test]
fn missing_frontend_wrong_lifetime_and_unknown_route_fail_without_provider() {
    let sandbox = ProcessSandbox::empty();
    let missing = sandbox.run(&["plugin", "run", "missing.plugin"], Some(""));
    assert!(!missing.status.success());
    assert!(missing.stdout.is_empty());
    guest(&sandbox, "example.no-frontend", "tool_catalog");
    let wrong = sandbox.run(&["plugin", "run", "example.no-frontend"], Some(""));
    assert!(!wrong.status.success());
    assert!(String::from_utf8_lossy(&wrong.stderr).contains("runtime-lifetime"));
    let path = sandbox
        .agent_dir()
        .join("plugins/example.no-frontend/mimir-plugin.toml");
    fs::write(
        &path,
        format!(
            "{}\nlifetime = \"runtime\"\n",
            fs::read_to_string(&path).unwrap()
        ),
    )
    .unwrap();
    let no_export = sandbox.run(&["plugin", "run", "example.no-frontend"], Some(""));
    assert!(!no_export.status.success());
    assert!(String::from_utf8_lossy(&no_export.stderr).contains("no mimir:frontend"));
    assert!(no_export.stdout.is_empty());
}

#[cfg(unix)]
#[test]
fn eof_and_interrupt_await_native_process_cleanup() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    install(&sandbox);
    for interrupt in [false, true] {
        let mut frontend = FrontendProcess::spawn(&sandbox);
        create(&mut frontend, 1, "one", sandbox.project());
        frontend.call(2, "view", json!({"handle":"one"}));
        frontend.prompt(3, "one", "hold a native process", "start");
        let pid_path: PathBuf =
            sandbox
                .project()
                .join(if interrupt { "signal.pid" } else { "eof.pid" });
        agent_request(&provider).tool("held-shell", "shell", &json!({"command":format!("echo $$ > '{}'; exec sleep 60", pid_path.display()),"timeout_seconds":120,"yield_time_ms":1000}));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        // The shell creates the file before it writes to it.
        let pid = loop {
            let published = fs::read_to_string(&pid_path).unwrap_or_default();
            if let Ok(pid) = published.trim().parse::<i32>() {
                break pid;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "native process did not publish PID"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        if interrupt {
            frontend.interrupt();
        }
        frontend.finish();
        assert!(
            nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid), None).is_err(),
            "frontend returned before process {pid} exited"
        );
    }
}

#[test]
fn malformed_input_and_traps_end_the_frontend_without_restart_or_stdout_diagnostics() {
    let sandbox = ProcessSandbox::empty();
    install(&sandbox);
    for input in ["not-json\n", "{\"id\":1,\"op\":\"trap\"}\n"] {
        let output = sandbox.run(&["plugin", "run", "example.external-frontend"], Some(input));
        assert!(!output.status.success());
        assert!(
            output.stdout.is_empty(),
            "diagnostics must not become protocol output"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !stderr.contains("restarted"),
            "consumed input cannot be replayed: {stderr}"
        );
    }
}

#[cfg(unix)]
#[test]
fn broken_output_and_backpressure_do_not_prevent_shutdown() {
    use std::io::{BufRead, Write};
    use std::process::Stdio;
    use std::time::{Duration, Instant};
    let sandbox = ProcessSandbox::empty();
    install(&sandbox);
    for broken in [true, false] {
        let mut child = sandbox
            .command()
            .args(["plugin", "run", "example.external-frontend"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        writeln!(
            stdin,
            "{}",
            json!({"id":1,"op":"create","handle":"one","cwd":sandbox.project(),"configuration":{}})
        )
        .unwrap();
        let mut reader = std::io::BufReader::new(child.stdout.take().unwrap());
        let mut created = String::new();
        reader.read_line(&mut created).unwrap();
        assert!(
            serde_json::from_str::<Value>(&created)
                .unwrap()
                .get("result")
                .is_some()
        );
        let stdout = reader.into_inner();
        if broken {
            drop(stdout);
        } else {
            child.stdout = Some(stdout);
        }
        // The replies exceed what the unread native pipe can retain, but the input fits one read.
        let mut frames = Vec::new();
        for id in 2..102 {
            serde_json::to_writer(
                &mut frames,
                &json!({"id":id,"op":"commands","handle":"one"}),
            )
            .unwrap();
            frames.push(b'\n');
        }
        stdin.write_all(&frames).unwrap();
        if !broken {
            std::thread::sleep(Duration::from_millis(100));
            nix::sys::signal::kill(
                nix::unistd::Pid::from_raw(child.id().try_into().unwrap()),
                nix::sys::signal::Signal::SIGINT,
            )
            .unwrap();
        }
        drop(stdin);
        let deadline = Instant::now() + Duration::from_secs(30);
        while child.try_wait().unwrap().is_none() {
            if Instant::now() >= deadline {
                child.kill().unwrap();
                child.wait().unwrap();
                panic!("frontend did not recover with blocked output");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let output = child.wait_with_output().unwrap();
        if broken {
            assert!(!output.status.success());
        } else {
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        assert!(!String::from_utf8_lossy(&output.stderr).contains("restarted"));
    }
}

#[cfg(unix)]
fn journal(sandbox: &ProcessSandbox) -> (PathBuf, Vec<Value>) {
    let files = process::canonical_session_files(sandbox);
    assert_eq!(files.len(), 1, "{files:?}");
    let records = fs::read_to_string(&files[0])
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    (files[0].clone(), records)
}

#[cfg(unix)]
fn compress_after_midstream_cancel(
    during: impl FnOnce(&ProcessSandbox, &mut FrontendProcess),
) -> (ProcessSandbox, ProviderServer, FrontendProcess, String) {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    install(&sandbox);
    let mut frontend = FrontendProcess::spawn(&sandbox);
    create(&mut frontend, 1, "one", sandbox.project());
    frontend.call(2, "view", json!({"handle":"one"}));
    let first = frontend.prompt(3, "one", "First request.", "start");
    agent_request(&provider).text("First answer.");
    frontend.completed(&first);

    let second = frontend.prompt(4, "one", "Second request.", "start");
    let stream = agent_request(&provider).begin_stream();
    stream
        .send(format!(
            "data: {}\n\n",
            json!({"choices":[{"delta":{"content":"Partial second"},"finish_reason":null}]})
        ))
        .unwrap();
    frontend.matching(|frame| {
        frame["event"]["observation"]["request_id"] == second
            && frame.to_string().contains("Partial second")
    });
    assert_eq!(
        frontend.call(5, "cancel", json!({"handle":"one","request":second})),
        true
    );
    frontend.completed(&second);

    let compress = frontend.call(
        6,
        "command",
        json!({"handle":"one","name":"compress","tail":""}),
    );
    let compress = compress["submitted"]
        .as_str()
        .unwrap_or_else(|| panic!("compression request receipt: {compress}"))
        .to_string();
    let summary = provider.request();
    assert!(
        summary.body.to_string().contains("Partial second"),
        "the checkpoint summarizes the interrupted turn: {}",
        summary.body
    );
    during(&sandbox, &mut frontend);
    summary.text(
        "## CONVERSATION SUMMARY\nSummary of the interrupted work.\n\n## DISCOVERIES FOR FUTURE STEPS\n- The second turn was interrupted.",
    );
    frontend.completed(&compress);
    drop(stream);
    (sandbox, provider, frontend, compress)
}

#[cfg(unix)]
fn reported_session_change(frontend: &mut FrontendProcess, id: u64) -> bool {
    frontend
        .call(id, "history", json!({"handle":"one"}))
        .to_string()
        .contains("Session changed while compressing context.")
}

#[cfg(unix)]
#[test]
fn compression_keeps_its_checkpoint_when_input_is_queued_during_the_summary() {
    const QUEUED: &str = "Queued while compressing.";
    let mut queued = None;
    let (sandbox, provider, mut frontend, _) =
        compress_after_midstream_cancel(|sandbox, frontend| {
            queued = Some(frontend.prompt(7, "one", QUEUED, "follow_up"));
            assert!(journal(sandbox).1.iter().any(|record| {
                record["type"] == "prompt_command"
                    && record["payload"]["status"] == "queued"
                    && record["payload"]["text"] == QUEUED
            }));
        });
    assert!(
        !reported_session_change(&mut frontend, 8),
        "queued input is not a conflicting session change"
    );
    let (_, records) = journal(&sandbox);
    let checkpoint = records
        .iter()
        .position(|record| record["type"] == "compaction")
        .expect("the manual checkpoint is applied");
    assert_eq!(records[checkpoint - 1]["payload"]["text"], QUEUED);
    assert_eq!(
        records[checkpoint]["parentId"],
        records[checkpoint - 1]["id"]
    );

    let next = agent_request(&provider);
    let context = next.body["messages"].to_string();
    assert!(
        context.contains("Summary of the interrupted work."),
        "{context}"
    );
    assert!(
        !next.body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .any(|message| message["role"] == "assistant"),
        "the raw exchange is replaced by the checkpoint: {context}"
    );
    assert_eq!(context.matches(QUEUED).count(), 1, "{context}");
    next.text("Queued request answered.");
    frontend.completed(queued.as_deref().unwrap());
    provider.assert_no_request();
    frontend.finish();
    process::assert_durable_session_invariants(&sandbox);
}

#[cfg(unix)]
#[test]
fn compression_reports_a_concurrent_history_edit_instead_of_hiding_it() {
    const EDIT: &str = "Concurrent model-visible edit.";
    let (sandbox, provider, mut frontend, _) = compress_after_midstream_cancel(|sandbox, _| {
        let (path, records) = journal(sandbox);
        let mut edit = records
            .iter()
            .find(|record| record["type"] == "message" && record["payload"]["role"] == "user")
            .unwrap()
            .clone();
        edit["id"] = json!("concurrent-edit");
        edit["parentId"] = records.last().unwrap()["id"].clone();
        let edit: Value =
            serde_json::from_str(&edit.to_string().replace("First request.", EDIT)).unwrap();
        let mut file = fs::OpenOptions::new().append(true).open(path).unwrap();
        std::io::Write::write_all(&mut file, format!("{edit}\n").as_bytes()).unwrap();
    });
    assert!(reported_session_change(&mut frontend, 8));
    let (_, records) = journal(&sandbox);
    assert!(
        !records.iter().any(|record| record["type"] == "compaction"),
        "a checkpoint must not hide the concurrent edit"
    );
    assert!(
        records
            .iter()
            .any(|record| record["id"] == "concurrent-edit")
    );
    provider.assert_no_request();
    frontend.finish();
}
