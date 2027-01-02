// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#![allow(
    dead_code,
    reason = "each integration-test crate uses a different subset of this shared process driver"
)]

use std::{
    collections::{HashMap, HashSet, VecDeque},
    fs,
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Child as StdChild, ChildStdin, Command, Output, Stdio},
    sync::{
        Arc, Condvar, Mutex,
        mpsc::{self, Receiver},
    },
    thread,
    time::{Duration, Instant},
};

use portable_pty::{Child as PtyChild, CommandBuilder, MasterPty, PtySize, native_pty_system};
use serde_json::{Value, json};

pub const PROCESS_DEADLINE: Duration = Duration::from_secs(180);

pub struct ProcessSandbox {
    _root: tempfile::TempDir,
    project: PathBuf,
    agent: PathBuf,
    home: PathBuf,
    binary: PathBuf,
}

impl ProcessSandbox {
    pub fn empty() -> Self {
        let root = tempfile::tempdir().expect("create process sandbox");
        let root_path = mimir_memory::session_cwd(root.path());
        let project = root_path.join("project");
        let agent = root_path.join("agent");
        fs::create_dir_all(&project).expect("create sandbox project");
        Self {
            home: root_path,
            binary: std::env::var_os("MIMIR_TEST_BINARY")
                .map_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_mimir")), PathBuf::from),
            _root: root,
            project,
            agent,
        }
    }

    pub fn offline(base_url: &str) -> Self {
        let sandbox = Self::empty();
        let agent = sandbox.agent_dir();
        let provider = "process-test";
        let model = "offline";
        let effort = "high";
        fs::create_dir_all(agent).expect("create isolated agent directory");
        fs::write(
            agent.join("settings.json"),
            json!({
                "defaultProvider": provider,
                "defaultModel": model,
                "model": {"thinkingEffort": effort}
            })
            .to_string(),
        )
        .expect("write isolated settings");
        fs::write(
            agent.join("models.json"),
            json!({
                "providers": {provider: {
                    "name": "Recorded Process Provider", "baseUrl": base_url,
                    "api": "openai-chat-completions", "auth": "none",
                    "models": {model: {
                        "name": model, "limit": {"context": 128_000},
                        "input": ["text"], "reasoning": true,
                        "thinkingLevelMap": {effort: effort}
                    }}
                }}
            })
            .to_string(),
        )
        .expect("write isolated provider metadata");
        sandbox
    }

    pub fn project(&self) -> &Path {
        &self.project
    }

    pub fn agent_dir(&self) -> &Path {
        &self.agent
    }

    pub fn install_invalid_plugin(&self, id: &str) {
        fs::create_dir_all(self.agent.join("plugins").join(id))
            .expect("create invalid plugin package");
    }

    pub fn command(&self) -> Command {
        let mut command = Command::new(&self.binary);
        self.configure_command(&mut command);
        command
    }

    pub fn run(&self, args: &[&str], stdin: Option<&str>) -> Output {
        let mut command = self.command();
        command
            .args(args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if stdin.is_some() {
            command.stdin(Stdio::piped());
        }
        let mut child = command.spawn().expect("launch Mimir process");
        if let Some(input) = stdin {
            child
                .stdin
                .take()
                .expect("piped stdin")
                .write_all(input.as_bytes())
                .expect("write process stdin");
        }
        child.wait_with_output().expect("wait for Mimir process")
    }

    fn configure_command(&self, command: &mut Command) {
        command
            .current_dir(&self.project)
            .env_clear()
            .env("HOME", &self.home)
            .env("MIMIR_CODING_AGENT_DIR", &self.agent)
            .env(
                "MIMIR_MODELS_PATH",
                self.agent.join("cache/models.dev.catalog.json"),
            )
            .env("MIMIR_DISABLE_MODELS_FETCH", "1")
            .env("MIMIR_HYPERLINKS", "0")
            .env("MIMIR_MOUSE_CAPTURE", "0")
            .env("NO_COLOR", "1")
            .env("TERM", "xterm-256color");
        #[cfg(windows)]
        command.envs(self.windows_environment());
        copy_inherited_tool_environment(command);
    }

    /// Without `SystemRoot` no program can open a connection.
    #[cfg(windows)]
    fn windows_environment(&self) -> Vec<(&'static str, std::ffi::OsString)> {
        let mut environment = vec![
            ("USERPROFILE", self.home.clone().into_os_string()),
            (
                "APPDATA",
                self.home.join("AppData/Roaming").into_os_string(),
            ),
            (
                "LOCALAPPDATA",
                self.home.join("AppData/Local").into_os_string(),
            ),
        ];
        // Windows does not name a folder that does not exist, and settings are saved under this one.
        fs::create_dir_all(self.home.join("AppData/Local")).expect("create isolated cache folder");
        for name in ["SystemRoot", "COMSPEC", "PATHEXT", "TEMP", "TMP"] {
            environment.extend(std::env::var_os(name).map(|value| (name, value)));
        }
        environment
    }

    fn pty_command(&self, args: &[&str]) -> CommandBuilder {
        let mut command = CommandBuilder::new(&self.binary);

        command.env_clear();
        command.args(args);
        command.cwd(&self.project);
        command.env("HOME", &self.home);
        command.env("MIMIR_CODING_AGENT_DIR", &self.agent);
        command.env(
            "MIMIR_MODELS_PATH",
            self.agent.join("cache/models.dev.catalog.json"),
        );
        command.env("MIMIR_DISABLE_MODELS_FETCH", "1");
        command.env("MIMIR_HYPERLINKS", "0");
        command.env("MIMIR_MOUSE_CAPTURE", "0");
        command.env("NO_COLOR", "1");
        command.env("TERM", "xterm-256color");
        #[cfg(windows)]
        for (name, value) in self.windows_environment() {
            command.env(name, value);
        }
        for (name, value) in tool_environment() {
            command.env(name, value);
        }

        command
    }
}

fn copy_inherited_tool_environment(command: &mut Command) {
    command.envs(tool_environment());
}

fn tool_environment() -> Vec<(&'static str, std::ffi::OsString)> {
    ["PATH", "CARGO_HOME", "RUSTUP_HOME"]
        .into_iter()
        .filter_map(|name| {
            let value = std::env::var_os(name).or_else(|| {
                let directory = match name {
                    "CARGO_HOME" => ".cargo",
                    "RUSTUP_HOME" => ".rustup",
                    _ => return None,
                };
                std::env::var_os("HOME")
                    .map(|home| PathBuf::from(home).join(directory).into_os_string())
            })?;
            Some((name, value))
        })
        .collect()
}

pub struct FrontendProcess {
    child: StdChild,
    stdin: Option<ChildStdin>,
    stdout: Receiver<String>,
    pending: VecDeque<Value>,
    readers: Vec<thread::JoinHandle<()>>,
    stderr: Arc<Mutex<String>>,
}

pub fn text_input(text: &str) -> Value {
    json!({
        "text": text,
        "references": [],
        "images": [],
        "skills": [],
        "subagent_mentions": [],
    })
}

impl FrontendProcess {
    pub fn spawn(sandbox: &ProcessSandbox) -> Self {
        let mut child = sandbox
            .command()
            .args(["plugin", "run", "example.external-frontend"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("launch external frontend");
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().unwrap();
        let stderr_pipe = child.stderr.take().unwrap();
        let stderr = Arc::new(Mutex::new(String::new()));
        let sink = stderr.clone();
        let (sender, receiver) = mpsc::channel();
        let readers = vec![
            thread::spawn(move || {
                for line in BufReader::new(stdout).lines() {
                    if sender.send(line.unwrap()).is_err() {
                        break;
                    }
                }
            }),
            thread::spawn(move || {
                let _ = BufReader::new(stderr_pipe).read_to_string(&mut sink.lock().unwrap());
            }),
        ];
        Self {
            child,
            stdin,
            stdout: receiver,
            pending: VecDeque::new(),
            readers,
            stderr,
        }
    }

    pub fn send(&mut self, id: u64, op: &str, mut params: Value) {
        params["id"] = json!(id);
        params["op"] = json!(op);
        let stdin = self.stdin.as_mut().expect("frontend stdin open");
        writeln!(stdin, "{params}").expect("write frontend request");
        stdin.flush().expect("flush frontend request");
    }

    pub fn matching(&mut self, predicate: impl Fn(&Value) -> bool) -> Value {
        if let Some(index) = self.pending.iter().position(&predicate) {
            return self.pending.remove(index).unwrap();
        }
        loop {
            let line = self
                .stdout
                .recv_timeout(PROCESS_DEADLINE)
                .unwrap_or_else(|error| {
                    panic!(
                        "frontend output deadline: {error}\n{}",
                        self.stderr.lock().unwrap()
                    )
                });
            let frame: Value = serde_json::from_str(&line).expect("non-protocol frontend stdout");
            if predicate(&frame) {
                return frame;
            }
            self.pending.push_back(frame);
        }
    }

    pub fn response(&mut self, id: u64) -> Value {
        self.matching(|frame| frame["id"].as_u64() == Some(id))
    }

    pub fn call(&mut self, id: u64, op: &str, params: Value) -> Value {
        self.send(id, op, params);
        let response = self.response(id);
        assert!(response.get("error").is_none(), "{response}");
        response["result"].clone()
    }

    pub fn prompt(&mut self, id: u64, handle: &str, text: &str, delivery: &str) -> String {
        self.call(
            id,
            "prompt",
            json!({"handle":handle,"input":text_input(text),"delivery":delivery}),
        )
        .as_str()
        .expect("accepted host request ID")
        .to_string()
    }

    pub fn completed(&mut self, request: &str) -> Value {
        self.matching(|frame| frame["event"]["completed"]["request_id"] == request)
    }

    pub fn interrupt(&self) {
        #[cfg(unix)]
        nix::sys::signal::kill(
            nix::unistd::Pid::from_raw(i32::try_from(self.child.id()).unwrap()),
            nix::sys::signal::Signal::SIGINT,
        )
        .unwrap();
    }

    pub fn finish(mut self) -> String {
        drop(self.stdin.take());
        let deadline = Instant::now() + Duration::from_secs(30);
        let status = loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                break status;
            }
            assert!(
                Instant::now() < deadline,
                "frontend shutdown did not settle"
            );
            thread::sleep(Duration::from_millis(10));
        };
        for reader in self.readers.drain(..) {
            reader.join().unwrap();
        }
        let stderr = self.stderr.lock().unwrap().clone();
        assert!(status.success(), "frontend exited {status}: {stderr}");
        stderr
    }
}

impl Drop for FrontendProcess {
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
        for reader in self.readers.drain(..) {
            let _ = reader.join();
        }
    }
}

struct PtyOutput {
    parser: vt100::Parser,
    raw: Vec<u8>,
    closed: bool,
}

pub struct PtyProcess {
    child: Box<dyn PtyChild + Send + Sync>,
    /// `None` once the child has ended: Windows closes the output only together with the terminal.
    master: Option<Box<dyn MasterPty + Send>>,
    writer: Arc<Mutex<Box<dyn Write + Send>>>,
    output: Arc<(Mutex<PtyOutput>, Condvar)>,
    output_task: Option<thread::JoinHandle<()>>,
}

impl PtyProcess {
    pub fn spawn(sandbox: &ProcessSandbox, args: &[&str], rows: u16, cols: u16) -> Self {
        let pair = native_pty_system()
            .openpty(PtySize {
                rows,
                cols,
                pixel_width: 0,
                pixel_height: 0,
            })
            .expect("open pseudo-terminal");
        let child = pair
            .slave
            .spawn_command(sandbox.pty_command(args))
            .expect("launch Mimir in pseudo-terminal");
        drop(pair.slave);
        let mut reader = pair.master.try_clone_reader().expect("clone PTY reader");
        let writer = Arc::new(Mutex::new(
            pair.master.take_writer().expect("open PTY writer"),
        ));
        let output = Arc::new((
            Mutex::new(PtyOutput {
                parser: vt100::Parser::new(rows, cols, 0),
                raw: Vec::new(),
                closed: false,
            }),
            Condvar::new(),
        ));
        let task_output = Arc::clone(&output);
        let task_writer = Arc::clone(&writer);
        let output_task = thread::spawn(move || {
            let mut buffer = [0_u8; 8192];
            loop {
                match reader.read(&mut buffer) {
                    Ok(0) | Err(_) => break,
                    Ok(read) => {
                        // A Windows terminal shows nothing until its question for the cursor is answered.
                        if cfg!(windows) && buffer[..read].windows(4).any(|part| part == b"\x1b[6n")
                        {
                            let mut writer = task_writer.lock().expect("lock PTY input");
                            let _ = writer.write_all(b"\x1b[1;1R").and_then(|()| writer.flush());
                        }
                        let (lock, changed) = &*task_output;
                        let mut output = lock.lock().expect("lock PTY output");
                        output.parser.process(&buffer[..read]);
                        output.raw.extend_from_slice(&buffer[..read]);
                        changed.notify_all();
                    }
                }
            }
            let (lock, changed) = &*task_output;
            lock.lock().expect("lock PTY output").closed = true;
            changed.notify_all();
        });
        Self {
            child,
            master: Some(pair.master),
            writer,
            output,
            output_task: Some(output_task),
        }
    }

    pub fn screen(&self) -> String {
        self.screen_snapshot().contents()
    }

    pub fn screen_snapshot(&self) -> vt100::Screen {
        self.output
            .0
            .lock()
            .expect("lock PTY output")
            .parser
            .screen()
            .clone()
    }

    pub fn raw_bytes(&self) -> Vec<u8> {
        self.output.0.lock().expect("lock PTY output").raw.clone()
    }

    pub fn raw_output(&self) -> String {
        String::from_utf8_lossy(&self.raw_bytes()).into_owned()
    }

    pub fn wait_for_screen(&self, needle: &str) {
        self.wait_until(
            |screen| screen.contains(needle),
            &format!("screen containing {needle:?}"),
        );
    }

    pub fn wait_until(&self, predicate: impl Fn(&str) -> bool, description: &str) -> String {
        self.wait_until_for(Duration::from_secs(30), predicate, description)
    }

    pub fn wait_until_for(
        &self,
        timeout: Duration,
        predicate: impl Fn(&str) -> bool,
        description: &str,
    ) -> String {
        let deadline = Instant::now() + timeout;
        let (lock, changed) = &*self.output;
        let mut output = lock.lock().expect("lock PTY output");
        loop {
            let screen = output.parser.screen().contents();
            if predicate(&screen) {
                return screen;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if output.closed || remaining.is_zero() {
                let reason = if output.closed {
                    "PTY closed"
                } else {
                    "deadline"
                };
                drop(output);
                panic!("{reason} waiting for {description}; screen:\n{screen}");
            }
            output = changed
                .wait_timeout(output, remaining)
                .expect("wait for PTY output")
                .0;
        }
    }

    pub fn send(&mut self, bytes: &[u8]) {
        let mut writer = self.writer.lock().expect("lock PTY input");
        writer.write_all(bytes).expect("write PTY input");
        writer.flush().expect("flush PTY input");
    }

    pub fn type_text(&mut self, text: &str) {
        self.send(text.as_bytes());
    }

    pub fn resize(&mut self, rows: u16, cols: u16) {
        let mut output = self.output.0.lock().expect("lock PTY output");
        self.master
            .as_ref()
            .expect("the child is running")
            .resize(PtySize {
                rows,
                cols,
                pixel_width: 0,
                pixel_height: 0,
            })
            .expect("resize PTY");
        output.parser.screen_mut().set_size(rows, cols);
    }

    pub fn execute(&mut self, actions: &[PtyAction<'_>]) {
        for action in actions {
            match action {
                PtyAction::WaitFor(text) => self.wait_for_screen(text),
                PtyAction::Key(bytes) => self.send(bytes),
                PtyAction::AssertScreen(text) => {
                    let screen = self.screen();
                    assert!(screen.contains(text), "screen missing {text:?}:\n{screen}");
                }
                PtyAction::Resize { rows, cols } => self.resize(*rows, *cols),
            }
        }
    }

    fn close_terminal(&mut self) {
        if cfg!(windows) {
            drop(self.master.take());
        }
    }

    pub fn finish(mut self) -> String {
        let deadline = Instant::now() + PROCESS_DEADLINE;
        let status = loop {
            if let Some(status) = self.child.try_wait().expect("poll PTY process") {
                break status;
            }
            if Instant::now() >= deadline {
                let screen = self.screen();
                let _ = self.child.kill();
                panic!("PTY process did not exit; screen:\n{screen}");
            }
            thread::sleep(Duration::from_millis(10));
        };
        self.close_terminal();
        self.output_task
            .take()
            .expect("PTY reader task")
            .join()
            .expect("join PTY reader");
        let raw = self.raw_output();
        assert!(
            status.success(),
            "PTY process exited with {status:?}:\n{raw}"
        );
        raw
    }
}

impl Drop for PtyProcess {
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            // Killing only the TUI would orphan gated shell fixtures, so let the host settle them first.
            let deadline = Instant::now() + Duration::from_secs(5);
            while self.child.try_wait().ok().flatten().is_none() && Instant::now() < deadline {
                if let Ok(mut writer) = self.writer.lock() {
                    let _ = writer.write_all(CTRL_C).and_then(|()| writer.flush());
                }
                thread::sleep(Duration::from_millis(50));
            }
            if self.child.try_wait().ok().flatten().is_none() {
                let _ = self.child.kill();
            }
            let _ = self.child.wait();
        }
        self.close_terminal();
        if let Some(task) = self.output_task.take() {
            let _ = task.join();
        }
    }
}

pub enum PtyAction<'a> {
    WaitFor(&'a str),
    Key(&'a [u8]),
    AssertScreen(&'a str),
    Resize { rows: u16, cols: u16 },
}

pub const ENTER: &[u8] = b"\r";

pub const CTRL_C: &[u8] = b"\x03";

pub fn assert_durable_session_invariants(sandbox: &ProcessSandbox) {
    let files = canonical_session_files(sandbox);
    assert!(
        !files.is_empty(),
        "frontend produced no canonical durable session files"
    );
    for path in files {
        let durable = fs::read_to_string(&path).expect("read canonical durable session");
        assert!(
            durable.len() <= 32 * 1024 * 1024,
            "durable session {} exceeded the 32 MiB budget",
            path.display()
        );
        assert_durable_session_file(&path, &durable);
    }
}

/// Forks are checked independently: their shared history intentionally repeats identities across files.
#[expect(
    clippy::too_many_lines,
    reason = "one pass checks every durable identity invariant together"
)]
pub fn assert_durable_session_file(path: &Path, durable: &str) {
    let mut tool_calls = HashMap::<String, String>::new();
    let mut results = HashMap::<String, (String, String)>::new();
    let mut cancelled_run = false;
    for line in durable.lines() {
        let value: Value = serde_json::from_str(line).unwrap_or_else(|error| {
            panic!(
                "unparseable durable session line in {}: {line}: {error}",
                path.display()
            )
        });
        match value["type"].as_str() {
            Some("message") => {
                let payload = &value["payload"];
                match payload["role"].as_str() {
                    Some("assistant") => {
                        let content = payload["content"].as_array().unwrap_or_else(|| {
                            panic!("assistant content was not an array in {}", path.display())
                        });
                        for item in content {
                            if item["type"] == "toolCall" {
                                let id = item["id"]
                                    .as_str()
                                    .unwrap_or_else(|| {
                                        panic!(
                                            "durable toolCall without id in {}: {item}",
                                            path.display()
                                        )
                                    })
                                    .to_string();
                                let name = item["name"]
                                    .as_str()
                                    .unwrap_or_else(|| {
                                        panic!(
                                            "durable toolCall {id} without name in {}",
                                            path.display()
                                        )
                                    })
                                    .to_string();
                                assert!(
                                    tool_calls.insert(id.clone(), name).is_none(),
                                    "duplicate durable tool call {id} in {}",
                                    path.display()
                                );
                            }
                        }
                    }
                    Some("toolResult") => {
                        let id = payload["toolCallId"]
                            .as_str()
                            .unwrap_or_else(|| {
                                panic!(
                                    "durable toolResult without toolCallId in {}: {payload}",
                                    path.display()
                                )
                            })
                            .to_string();
                        let name = payload["toolName"]
                            .as_str()
                            .unwrap_or_else(|| {
                                panic!(
                                    "durable tool result {id} without toolName in {}",
                                    path.display()
                                )
                            })
                            .to_string();
                        let invocation = payload["invocation_id"]
                            .as_str()
                            .unwrap_or_else(|| {
                                panic!(
                                    "durable tool result {id} without invocation identity in {}",
                                    path.display()
                                )
                            })
                            .to_string();
                        assert!(
                            results.insert(id.clone(), (name, invocation)).is_none(),
                            "duplicate durable tool result for {id} in {}",
                            path.display()
                        );
                    }
                    _ => {}
                }
            }
            Some("run_lifecycle") => {
                cancelled_run |= value["payload"]["status"].as_str() == Some("cancelled");
            }
            _ => {}
        }
    }

    let mut invocations = HashSet::new();
    for (_, invocation) in results.values() {
        assert!(
            invocations.insert(invocation.clone()),
            "duplicate durable invocation identity {invocation} in {}",
            path.display()
        );
    }
    for (id, name) in &tool_calls {
        match results.get(id) {
            Some((result_name, _)) => assert_eq!(
                result_name,
                name,
                "tool result name mismatch for {id} in {}",
                path.display()
            ),
            None => assert!(
                cancelled_run,
                "durable tool call {id} ({name}) has no result in {}",
                path.display()
            ),
        }
    }
    for id in results.keys() {
        assert!(
            tool_calls.contains_key(id),
            "durable tool result {id} has no matching tool call in {}",
            path.display()
        );
    }
}

pub fn canonical_session_files(sandbox: &ProcessSandbox) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for root in [
        sandbox.project().join(".mimir/agent/sessions"),
        sandbox.agent_dir().join("sessions"),
    ] {
        collect_jsonl_files(&root, &mut files);
    }
    files.sort();
    files.dedup();
    files.retain(|path| {
        !path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.ends_with(".trace.jsonl"))
            && fs::read_to_string(path).is_ok_and(|contents| {
                contents.lines().next().is_some_and(|line| {
                    serde_json::from_str::<Value>(line)
                        .is_ok_and(|value| value["type"] == "session")
                })
            })
    });
    files
}

fn collect_jsonl_files(root: &Path, files: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries {
        let path = entry.expect("session directory entry").path();
        if path.is_dir() {
            collect_jsonl_files(&path, files);
        } else if path.extension().and_then(|value| value.to_str()) == Some("jsonl") {
            files.push(path);
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn matching_reads_past_an_unrelated_pending_response() {
        let (sender, receiver) = mpsc::channel();
        sender
            .send(r#"{"id":1,"result":"ready"}"#.to_string())
            .unwrap();
        let child = Command::new("/bin/true").spawn().unwrap();
        let mut frontend = FrontendProcess {
            child,
            stdin: None,
            stdout: receiver,
            pending: VecDeque::from([json!({"id":99,"error":"unrelated"})]),
            readers: Vec::new(),
            stderr: Arc::default(),
        };
        assert_eq!(frontend.response(1)["result"], "ready");
        assert_eq!(frontend.response(99)["error"], "unrelated");
    }

    #[test]
    fn sandbox_keeps_subprocess_io_available() {
        let mut sandbox = ProcessSandbox::empty();
        sandbox.binary = PathBuf::from("/usr/bin/python3");
        let output = sandbox.run(
            &[
                "-c",
                "import subprocess; subprocess.run(['/bin/sh', '-c', 'printf subprocess-ok'], stdin=subprocess.DEVNULL, check=True)",
            ],
            None,
        );
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(output.stdout, b"subprocess-ok");
    }
}
