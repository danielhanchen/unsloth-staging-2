// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! What a person with a local model meets: no model, a server not ready or refusing, a stopped answer, a headless run.

use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    sync::{Arc, Mutex},
    time::Duration,
};

use serde_json::json;

use super::{
    process::{CTRL_C, ENTER, ProcessSandbox, PtyProcess},
    provider::{ProviderRequest, ProviderServer, text_completion},
};

const ESC: &[u8] = b"\x1b";
const REFUSED_KEY: &str = r#"{"error":{"message":"Invalid API Key","code":401}}"#;

#[test]
fn a_prompt_without_a_model_opens_the_setup_and_stays_in_the_composer() {
    let sandbox = ProcessSandbox::empty();
    let mut tui = PtyProcess::spawn(&sandbox, &["--no-approve"], 34, 110);
    tui.wait_for_screen("Ask anything");
    tui.type_text("Fix the failing test");
    tui.wait_for_screen("Fix the failing test");
    tui.send(ENTER);
    // The way to a local server is on the first page.
    tui.wait_for_screen("+ Local server or custom");
    tui.send(ESC);
    let screen = tui.wait_until(
        |screen| !screen.contains("+ Local server"),
        "the setup closed",
    );
    assert!(screen.contains("> Fix the failing test"), "{screen}");
}

#[test]
fn a_refused_key_is_reported_once_with_the_next_step() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let mut tui = PtyProcess::spawn(&sandbox, &["--no-approve"], 34, 110);
    tui.wait_for_screen("offline");
    tui.type_text("Hello");
    tui.send(ENTER);
    provider
        .request()
        .reply("401 Unauthorized", "application/json", REFUSED_KEY);
    tui.wait_for_screen("refused the API key");
    // The next answer comes after everything the failed turn had to say.
    tui.type_text("Again");
    tui.send(ENTER);
    provider.request().text("SECOND_ANSWER");
    tui.wait_for_screen("SECOND_ANSWER");
    let screen = tui.screen();
    assert_eq!(screen.matches("HTTP 401").count(), 1, "{screen}");
}

#[test]
fn a_stopped_answer_is_marked() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let mut tui = PtyProcess::spawn(&sandbox, &["--no-approve"], 34, 110);
    tui.wait_for_screen("offline");
    tui.type_text("Tell a story");
    tui.send(ENTER);
    let stream = provider.request().begin_stream();
    stream
        .send(format!(
            "data: {}\n\n",
            json!({"choices":[{"delta":{"content":"ONCE_UPON_A_TIME"},"finish_reason":null}]})
        ))
        .unwrap();
    tui.wait_for_screen("ONCE_UPON_A_TIME");
    tui.send(ESC);
    tui.wait_for_screen("Interrupted.");
}

#[test]
fn a_model_that_reads_a_long_prompt_is_waited_for() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let mut tui = PtyProcess::spawn(&sandbox, &["--no-approve"], 34, 110);
    tui.wait_for_screen("offline");
    tui.type_text("Read it all");
    tui.send(ENTER);
    let request = provider.request();
    tui.wait_for_screen("Waiting for the model");
    let stream = request.begin_stream();
    stream
        .send(format!(
            "data: {}\n\n",
            json!({"choices":[{"delta":{"reasoning_content":"Hm."},"finish_reason":null}]})
        ))
        .unwrap();
    tui.wait_for_screen("Working");
    stream
        .send(format!(
            "data: {}\n\n",
            json!({"choices":[{"delta":{"content":"READ_IT"},"finish_reason":null}]})
        ))
        .unwrap();
    // Neither the wait before the thought nor the answer after it counts.
    let screen = tui.wait_until(
        |screen| screen.contains("READ_IT") && screen.contains("Thought"),
        "the end of the thought",
    );
    assert!(
        ["Thought briefly", "Thought for 1s", "Thought for 2s"]
            .iter()
            .any(|time| screen.contains(time)),
        "{screen}"
    );
}

#[test]
fn unfinished_tasks_do_not_stay_in_progress_after_the_turn() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let mut tui = PtyProcess::spawn(&sandbox, &["--no-approve"], 34, 110);
    tui.wait_for_screen("offline");
    tui.type_text("Two steps");
    tui.send(ENTER);
    provider.request().tool(
        "call_status",
        "update_status",
        &json!({"items": [
            {"step": "Read it", "active_form": "Reading it", "status": "in_progress"},
            {"step": "Write it", "active_form": "Writing it", "status": "pending"},
        ]}),
    );
    provider.request().text("STOPPED_EARLY");
    let screen = tui.wait_until(
        |screen| screen.contains("STOPPED_EARLY") && !screen.contains("in progress"),
        "the task list to settle with the turn",
    );
    assert!(
        screen
            .lines()
            .any(|line| line.trim() == "2 of 2 tasks left open"),
        "{screen}"
    );
}

#[test]
fn help_and_new_say_what_they_did() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let mut tui = PtyProcess::spawn(&sandbox, &["--no-approve"], 40, 110);
    tui.wait_for_screen("offline");
    tui.type_text("/help");
    tui.send(ENTER);
    tui.wait_for_screen("Keymaps");
    tui.type_text("Hello");
    tui.send(ENTER);
    provider.request().text("FIRST_ANSWER");
    tui.wait_until(
        |screen| screen.contains("FIRST_ANSWER") && !screen.contains("Esc: interrupt"),
        "the end of the turn",
    );
    tui.type_text("/clear");
    tui.send(ENTER);
    tui.wait_for_screen("/sessions reopens it");
    tui.send(CTRL_C);
    tui.send(CTRL_C);
    tui.finish();
}

const COMPRESSING: &str = "Compressing older messages to make room";

/// The second answer nearly fills the window, so the first is folded before the third question. Returns with the summary request open.
fn full_window(
    first_answer: usize,
) -> (ProviderServer, ProcessSandbox, PtyProcess, ProviderRequest) {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let models = sandbox.agent_dir().join("models.json");
    let text = std::fs::read_to_string(&models).unwrap();
    assert!(text.contains("128000"), "{text}");
    std::fs::write(&models, text.replace("128000", "65536")).unwrap();
    let mut tui = PtyProcess::spawn(&sandbox, &["--no-approve"], 34, 110);
    tui.wait_for_screen("offline");
    for (size, end) in [(first_answer, "END_OF_FIRST"), (190_000, "END_OF_SECOND")] {
        tui.type_text("Tell more");
        tui.send(ENTER);
        let words = "lorem ipsum ".repeat(size / 12);
        provider.request().text(&format!("{words}\n\n{end}"));
        tui.wait_until(
            |screen| screen.contains(end) && !screen.contains("Esc: interrupt"),
            "the end of the turn",
        );
    }
    let summary = provider.request();
    assert!(summary.body.get("tools").is_none(), "{}", summary.body);
    tui.type_text("Go on");
    tui.send(ENTER);
    // Long before the program gives up on the summary.
    tui.wait_until_for(
        Duration::from_secs(10),
        |screen| screen.contains(COMPRESSING),
        "the compression in the status line",
    );
    (provider, sandbox, tui, summary)
}

#[test]
fn a_slow_compression_is_shown_while_it_is_prepared() {
    let (provider, _sandbox, tui, summary) = full_window(60_000);
    summary.text("Summary: stories were told.");
    let next = provider.request();
    let screen = tui.wait_until(|screen| !screen.contains(COMPRESSING), "the model's turn");
    assert!(screen.contains("context has been compressed"), "{screen}");
    next.text("WENT_ON");
    tui.wait_for_screen("WENT_ON");
}

#[test]
fn a_slow_compression_can_be_stopped() {
    let (_provider, _sandbox, mut tui, _summary) = full_window(60_000);
    tui.send(ESC);
    let screen = tui.wait_until_for(
        Duration::from_secs(5),
        |screen| !screen.contains(COMPRESSING) && !screen.contains("Esc: interrupt"),
        "the end of the turn",
    );
    assert!(!screen.contains("compression running"), "{screen}");
}

#[test]
fn a_compression_that_saves_too_little_leaves_no_trace_in_the_status() {
    // Just above what a compression has to save, before its own text counts.
    let (provider, _sandbox, tui, summary) = full_window(30_100);
    summary.text(&format!("Summary: {}", "a story was told. ".repeat(40)));
    let next = provider.request();
    let screen = tui.wait_until(|screen| !screen.contains(COMPRESSING), "the model's turn");
    assert!(screen.contains("compression skipped"), "{screen}");
    next.text("WENT_ON");
    tui.wait_for_screen("WENT_ON");
}

/// Refuses `refusals` times like a server loading its model, then lists the model with its window and answers.
struct LoadingServer {
    address: String,
    stop: Arc<AtomicBool>,
    prompts: Arc<Mutex<Vec<String>>>,
    left: Arc<AtomicUsize>,
    task: Option<std::thread::JoinHandle<()>>,
}

impl LoadingServer {
    fn start(refusals: usize) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = format!("http://{}/v1", listener.local_addr().unwrap());
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let prompts = Arc::new(Mutex::new(Vec::new()));
        let left = Arc::new(AtomicUsize::new(refusals));
        let (stopped, seen, refuse) = (Arc::clone(&stop), Arc::clone(&prompts), Arc::clone(&left));
        let task = std::thread::spawn(move || {
            while !stopped.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, _)) => answer(stream, &refuse, &seen),
                    Err(_) => std::thread::sleep(Duration::from_millis(10)),
                }
            }
        });
        Self {
            address,
            stop,
            prompts,
            left,
            task: Some(task),
        }
    }
}

impl Drop for LoadingServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.task.take().unwrap().join().unwrap();
    }
}

fn answer(mut stream: TcpStream, left: &AtomicUsize, prompts: &Mutex<Vec<String>>) {
    stream.set_nonblocking(false).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let mut request = Vec::new();
    let mut buffer = [0_u8; 8192];
    loop {
        let Ok(read @ 1..) = stream.read(&mut buffer) else {
            return;
        };
        request.extend_from_slice(&buffer[..read]);
        let text = String::from_utf8_lossy(&request);
        let Some((head, body)) = text.split_once("\r\n\r\n") else {
            continue;
        };
        let length = head
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse().unwrap())
            })
            .unwrap_or(0);
        if body.len() >= length {
            break;
        }
    }
    let request = String::from_utf8_lossy(&request).into_owned();
    let loading = left
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |left| {
            left.checked_sub(1)
        })
        .is_ok();
    let (status, kind, body) = if loading {
        (
            "503 Service Unavailable",
            "application/json",
            r#"{"error":{"message":"Loading model","type":"unavailable_error","code":503}}"#
                .to_string(),
        )
    } else if request.starts_with("GET /props ") {
        (
            "200 OK",
            "application/json",
            json!({"chat_template": "{% if enable_thinking %}<think>{% endif %}"}).to_string(),
        )
    } else if request.starts_with("GET") {
        (
            "200 OK",
            "application/json",
            json!({"data": [{"id": "m", "owned_by": "llamacpp", "meta": {"n_ctx": 24576}}]})
                .to_string(),
        )
    } else {
        prompts.lock().unwrap().push(request);
        (
            "200 OK",
            "text/event-stream",
            text_completion("LOADED_AT_LAST"),
        )
    };
    let _ = write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
}

/// The window and the thinking switch come from the server alone.
fn local_model(base_url: &str) -> ProcessSandbox {
    let sandbox = ProcessSandbox::offline(base_url);
    let edit = |name: &str, change: &dyn Fn(&mut serde_json::Value)| {
        let path = sandbox.agent_dir().join(name);
        let mut value: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        change(&mut value);
        std::fs::write(&path, value.to_string()).unwrap();
    };
    edit("models.json", &|models| {
        models["providers"]["process-test"]["models"]["offline"] = json!({"name": "offline"});
    });
    edit("settings.json", &|settings| {
        settings.as_object_mut().unwrap().remove("model");
    });
    sandbox
}

fn body(request: &str) -> serde_json::Value {
    serde_json::from_str(request.split_once("\r\n\r\n").unwrap().1).unwrap()
}

#[test]
fn effort_switches_the_thinking_of_a_local_server_once_it_is_used() {
    let server = LoadingServer::start(0);
    let sandbox = local_model(&server.address);
    let mut tui = PtyProcess::spawn(&sandbox, &["--no-approve"], 34, 110);
    tui.wait_for_screen("offline");
    let ask = |tui: &mut PtyProcess, count: usize| {
        tui.type_text("Hello");
        tui.send(ENTER);
        tui.wait_until(
            |screen| {
                screen.matches("LOADED_AT_LAST").count() == count
                    && !screen.contains("Esc: interrupt")
            },
            "the answer",
        );
    };
    ask(&mut tui, 1);
    tui.type_text("/effort off");
    tui.send(ENTER);
    tui.wait_for_screen("switched to off");
    tui.wait_for_screen("\u{2022} off");
    ask(&mut tui, 2);
    let prompts = server.prompts.lock().unwrap();
    // Until then the server's own default holds.
    assert!(body(&prompts[0]).get("enable_thinking").is_none());
    assert_eq!(
        body(&prompts[1])["chat_template_kwargs"],
        json!({"enable_thinking": false})
    );
}

#[test]
fn a_prompt_waits_for_a_server_that_loads_its_model() {
    // One question at the start, then more than a failed request may repeat.
    let server = LoadingServer::start(8);
    let sandbox = local_model(&server.address);
    let mut tui = PtyProcess::spawn(&sandbox, &["--no-approve"], 34, 110);
    tui.wait_for_screen("offline");
    tui.type_text("Hello");
    tui.send(ENTER);
    tui.wait_for_screen("still loading its model");
    tui.wait_until_for(
        Duration::from_secs(60),
        |screen| screen.contains("LOADED_AT_LAST"),
        "the answer after loading",
    );
    // The window was unknown at the start; the output limit follows it now.
    let prompts = server.prompts.lock().unwrap();
    let body = body(&prompts[0]);
    assert!(
        body["max_tokens"]
            .as_u64()
            .is_some_and(|limit| limit < 24_576),
        "{}",
        body["max_tokens"]
    );
    assert_eq!(prompts.len(), 1);
}

#[test]
fn a_server_that_loads_again_is_waited_for_and_the_wait_can_be_stopped() {
    let server = LoadingServer::start(0);
    let sandbox = local_model(&server.address);
    let mut tui = PtyProcess::spawn(&sandbox, &["--no-approve"], 34, 110);
    tui.wait_for_screen("offline");
    let hello = |tui: &mut PtyProcess| {
        tui.type_text("Hello");
        tui.send(ENTER);
    };
    hello(&mut tui);
    tui.wait_for_screen("LOADED_AT_LAST");
    // More refusals than a request may be repeated.
    server.left.store(6, Ordering::Release);
    hello(&mut tui);
    tui.wait_for_screen("loading its model");
    tui.wait_until_for(
        Duration::from_secs(60),
        |screen| screen.matches("LOADED_AT_LAST").count() == 2,
        "the answer after loading again",
    );
    server.left.store(usize::MAX, Ordering::Release);
    hello(&mut tui);
    tui.wait_for_screen("loading its model");
    tui.send(ESC);
    tui.wait_until_for(
        Duration::from_secs(5),
        |screen| screen.contains("Interrupted.") && !screen.contains("Esc: interrupt"),
        "the end of the wait",
    );
}

#[test]
fn a_headless_run_in_a_terminal_names_its_steps() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let run = PtyProcess::spawn(&sandbox, &["run", "--no-approve", "List it"], 34, 110);
    let request = provider.request();
    run.wait_for_screen("Working with");
    request.tool("call_ls", "shell", &json!({"command": "echo STEP_ONE"}));
    let request = provider.request();
    run.wait_for_screen("shell echo STEP_ONE");
    request.text("RUN_DONE");
    assert!(run.finish().contains("RUN_DONE"));
}

#[test]
fn a_failed_headless_run_reports_on_stderr_what_to_do() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let output = std::thread::scope(|scope| {
        let run = scope.spawn(|| sandbox.run(&["run", "--no-approve", "Hello"], None));
        provider
            .request()
            .reply("401 Unauthorized", "application/json", REFUSED_KEY);
        run.join().unwrap()
    });
    assert_eq!(output.status.code(), Some(1));
    let (out, err) = (
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(!out.contains("HTTP 401"), "{out}");
    assert!(err.contains("refused the API key"), "{err}");
    // Nothing but the error: progress is for a terminal.
    assert!(!err.contains("Working with"), "{err}");

    let empty = ProcessSandbox::empty().run(&["run", "--no-approve", "Hello"], None);
    let err = String::from_utf8_lossy(&empty.stderr).into_owned();
    assert!(err.contains("/model"), "{err}");
}
