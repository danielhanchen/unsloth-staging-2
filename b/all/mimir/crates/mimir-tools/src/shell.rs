// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::collections::{HashMap, HashSet};
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};

use crate::retained_terminal::{
    RetainedShellState, RetainedTerminal, RetainedTerminalTimeout, TerminationReason,
};

use crate::runtime_state::{ToolRuntimeState, WeakToolRuntimeState, unix_time_millis};
use crate::tool_primitives::process_control;
use crate::tool_primitives::shell::{
    DetectedShell, STATE_FILE_ENV, ShellKind, ShellStatePayload, default_shell,
    parse_state_payload, wrap_launched_state_command, wrap_state_command,
};
use crate::{
    PermissionLevel, RetainedTerminalStatus, ShellOutputStream, ShellState, ShellWaitOutcome, Tool,
    ToolContext, ToolContract, ToolDisplayKind, ToolPresentation, ToolResult, ToolUpdateEmitter,
};

pub struct ShellTool;

/// The shell of an unattended run: a command can also be started to stay up after the run exits.
pub struct UnattendedShellTool;

#[derive(Debug, Clone)]
pub struct ShellLaunch {
    pub context: ToolContext,
    pub command: String,
    pub working_directory: PathBuf,
}

/// The shell runs `program arguments... <shell> <shell arguments...>` with JSON `env` and `writable` on stdin.
/// What earlier commands exported or unset reaches only the shell, never the launcher's own environment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellLauncher {
    pub program: String,
    pub arguments: Vec<String>,
}

/// A host places one in [`ToolContext::extensions`] as `Arc<dyn ShellLaunchPolicy>`; without it all start directly.
#[async_trait]
pub trait ShellLaunchPolicy: Send + Sync {
    /// `Ok(None)` starts directly, `Ok(Some)` through the launcher, `Err` refuses with a reason the model reads.
    async fn launcher(&self, launch: ShellLaunch) -> Result<Option<ShellLauncher>, String>;
}

const MAX_TERMINAL_READ_BYTES: u64 = 64 * 1024;
/// Longer unread output of a finished command keeps its start and its end, where summaries are.
const FINISHED_OUTPUT_HEAD_BYTES: usize = 4 * 1024;
const FINISHED_OUTPUT_TAIL_BYTES: usize = 12 * 1024;
const MAX_TERMINAL_LOG_BYTES: u64 = 8 * 1024 * 1024;
const TERMINAL_LOG_TRUNCATION_MARKER: &[u8] = b"\n...[terminal output truncated]...\n";
const DEFAULT_TIMEOUT_SECONDS: u64 = 3600;
/// The call returns after its yield time anyway, so a shorter lifetime would only end work that is still wanted.
const MIN_TIMEOUT_SECONDS: u64 = if cfg!(test) { 1 } else { 600 };
const MAX_TIMEOUT_SECONDS: u64 = 86_400;
const OUTPUT_SETTLE_GRACE: Duration = Duration::from_secs(1);
const DEFAULT_RUN_YIELD_MS: u64 = 10_000;
const MIN_RUN_YIELD_MS: u64 = 250;
/// Long enough for a server that cannot start to say so.
const DEFAULT_KEPT_YIELD_MS: u64 = 2_000;
const MAX_RUN_YIELD_MS: u64 = 30_000;
const DEFAULT_INSPECT_YIELD_MS: u64 = 10_000;
const MIN_INSPECT_YIELD_MS: u64 = 5_000;
const MAX_INSPECT_YIELD_MS: u64 = 300_000;

const NON_INTERACTIVE_ENV: &[(&str, &str)] = &[
    ("NO_COLOR", "1"),
    ("CI", "1"),
    ("TERM", "dumb"),
    ("PAGER", "cat"),
    ("GIT_PAGER", "cat"),
    ("GIT_TERMINAL_PROMPT", "0"),
    ("GIT_OPTIONAL_LOCKS", "0"),
    ("DEBIAN_FRONTEND", "noninteractive"),
    ("PIP_NO_INPUT", "1"),
    ("PIP_DISABLE_PIP_VERSION_CHECK", "1"),
    ("HOMEBREW_NO_AUTO_UPDATE", "1"),
    ("NPM_CONFIG_YES", "true"),
];
#[cfg(not(windows))]
const NON_INTERACTIVE_ASKPASS_ENV: &[(&str, &str)] =
    &[("GIT_ASKPASS", "/bin/false"), ("SSH_ASKPASS", "/bin/false")];
#[cfg(windows)]
const NON_INTERACTIVE_ASKPASS_ENV: &[(&str, &str)] = &[("GIT_ASKPASS", ""), ("SSH_ASKPASS", "")];

#[derive(Debug, Clone, Copy)]
enum ShellWaitKind {
    Run,
    Inspect,
}

#[derive(Debug, Clone, Copy)]
struct ShellWaitInfo {
    kind: ShellWaitKind,
    requested_ms: u64,
    effective_ms: u64,
}

#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ShellAction {
    #[default]
    Run,
    Inspect,
    Terminate,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShellInput {
    #[serde(default)]
    action: ShellAction,
    #[serde(default)]
    command: String,
    timeout_seconds: Option<u64>,
    session_id: Option<u32>,
    yield_time_ms: Option<u64>,
}

#[async_trait]
impl Tool for ShellTool {
    fn name(&self) -> &str {
        crate::tool_names::SHELL
    }

    fn presentation(&self, input: &Value) -> ToolPresentation {
        let (title, running_title) = match input.get("action").and_then(Value::as_str) {
            Some("inspect") => (
                "Wait for background terminal",
                "Waiting for background terminal",
            ),
            Some("terminate") => ("Stop background terminal", "Stopping background terminal"),
            _ => ("Run command", "Running command"),
        };
        ToolPresentation::new(ToolDisplayKind::Shell, title).with_running_title(running_title)
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::Execute
    }

    fn follows_earlier_file_access(&self) -> bool {
        true
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["run", "inspect", "terminate"],
                    "description": "Default run."
                },
                "command": {
                    "type": "string",
                    "description": "Command for action=run."
                },
                "timeout_seconds": {
                    "type": "integer",
                    "description": "Longest lifetime of the command, also after it returned a session_id (default 3600, 600 to 86400). It is not how long this call waits: that is yield_time_ms."
                },
                "session_id": {
                    "type": "integer",
                    "description": "Session to inspect or terminate."
                },
                "yield_time_ms": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 300_000,
                    "description": "How long to wait for output before returning: run 250-30000 (default 10000); inspect 5000-300000 (default: as long as the command has run so far), returning early when the process exits."
                }
            }
        })
    }

    fn contract(&self) -> ToolContract {
        let usage = shell_contract_usage();
        crate::explicit_contract(
            self,
            "Run a non-interactive shell command in the project and return its status and output.",
            usage,
            &[
                r#"{"command":"cargo test --workspace","yield_time_ms":30000}"#,
                r#"{"action":"inspect","session_id":1234,"yield_time_ms":30000}"#,
            ],
            "",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let mut input: ShellInput = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return ToolResult::error(format!("Invalid input: {error}")),
        };
        read_session_command(&mut input, ctx);
        match input.action {
            ShellAction::Run => run_command(&input, ctx).await,
            ShellAction::Inspect => inspect_session(&input, ctx).await,
            ShellAction::Terminate => terminate_session(&input, ctx).await,
        }
    }
}

/// `inspect 1234`, or `inspect` beside a `session_id`, means the action: no program could do it.
fn read_session_command(input: &mut ShellInput, ctx: &ToolContext) {
    if !matches!(input.action, ShellAction::Run) {
        return;
    }
    let words: Vec<&str> = input.command.split_whitespace().collect();
    let session_id = match words[..] {
        [_] => input.session_id,
        [_, id] => id.parse().ok(),
        _ => None,
    };
    let Some(session_id) = session_id else { return };
    let action = match words[0] {
        "inspect" | "wait" => ShellAction::Inspect,
        "terminate" => ShellAction::Terminate,
        _ => return,
    };
    if ctx.tool_runtime.retained_terminal(session_id).is_some() {
        input.action = action;
        input.session_id = Some(session_id);
    }
}

const KEEP_RUNNING: &str = "keep_running";

#[async_trait]
impl Tool for UnattendedShellTool {
    fn name(&self) -> &str {
        ShellTool.name()
    }

    fn presentation(&self, input: &Value) -> ToolPresentation {
        ShellTool.presentation(input)
    }

    fn permission_level(&self) -> PermissionLevel {
        ShellTool.permission_level()
    }

    fn follows_earlier_file_access(&self) -> bool {
        ShellTool.follows_earlier_file_access()
    }

    fn input_schema(&self) -> Value {
        let mut schema = ShellTool.input_schema();
        schema["properties"][KEEP_RUNNING] = serde_json::json!({
            "type": "boolean",
            "description": "Keep this process after the run ends, for a server that must stay up. All others are stopped."
        });
        schema
    }

    fn contract(&self) -> ToolContract {
        let mut contract = ShellTool.contract();
        contract.schema["properties"][KEEP_RUNNING] =
            self.input_schema()["properties"][KEEP_RUNNING].take();
        contract
    }

    async fn execute(&self, mut input: Value, ctx: &ToolContext) -> ToolResult {
        let keep_running = match input
            .as_object_mut()
            .and_then(|input| input.remove(KEEP_RUNNING))
        {
            None | Some(Value::Null) => false,
            Some(Value::Bool(keep_running)) => keep_running,
            Some(_) => return ToolResult::error("Invalid input: keep_running must be a boolean"),
        };
        if !keep_running {
            return ShellTool.execute(input, ctx).await;
        }
        match serde_json::from_value::<ShellInput>(input) {
            Err(error) => ToolResult::error(format!("Invalid input: {error}")),
            Ok(input) if matches!(input.action, ShellAction::Run) => {
                start_kept_process(&input, ctx).await
            }
            Ok(_) => ToolResult::error("keep_running applies to action=run only"),
        }
    }
}

pub(crate) fn shell_contract_usage() -> String {
    let mut usage = "Commands get no input; pass non-interactive flags such as --yes. cd and exported variables carry over to later commands. A command still running after yield_time_ms keeps running and returns a session_id: inspect it to wait for new output, preferring one long wait (30000-60000) over repeated short polls, and terminate it when it is no longer needed. Do not start the same command again while it runs. For a server or watcher, set timeout_seconds to how long you need it; do not detach it with nohup, setsid or &. The reported status and exit code are authoritative. Long output from a finished command keeps its start and end and says how many lines were left out.".to_string();
    if cfg!(windows) {
        usage.push_str(" On Windows, prefer PowerShell cmdlets with -LiteralPath for user paths and verify absolute targets before recursive delete or move operations.");
    }
    usage
}

struct PreparedShellCommand {
    shell: DetectedShell,
    cwd: PathBuf,
    env: Vec<(String, String)>,
    env_remove: Vec<String>,
    /// Private per-launch directory of the shell-state file; the only path a launcher must make writable.
    state_dir: PathBuf,
    state_sequence: u64,
    launcher: Option<ShellLauncher>,
    stopped_background: bool,
}

impl PreparedShellCommand {
    #[expect(
        clippy::result_large_err,
        reason = "failure returns the complete owned outcome for diagnostics or rollback without an additional error-path allocation"
    )]
    async fn new(
        input: &ShellInput,
        ctx: &ToolContext,
        session_id: u32,
    ) -> Result<Self, ToolResult> {
        if input.command.trim().is_empty() {
            return Err(ToolResult::error("action=run requires a non-empty command"));
        }

        let shell = default_shell();
        let (state_sequence, shell_state) = ctx.tool_runtime.begin_shell_execution();
        let (cwd, mut env, env_remove) = shell_state_snapshot(&shell, &shell_state, ctx);
        let state_dir = retained_log_path(&ctx.session_id, session_id).with_extension("state");
        create_private_state_dir(&state_dir).map_err(|error| {
            ToolResult::error(format!(
                "Failed to create private shell-state directory: {error}"
            ))
        })?;
        env.insert(
            STATE_FILE_ENV.to_string(),
            state_dir.join("state").to_string_lossy().into_owned(),
        );
        let mut prepared = Self {
            shell,
            cwd,
            env: env.into_iter().collect(),
            env_remove,
            state_dir,
            state_sequence,
            launcher: None,
            stopped_background: false,
        };
        if let Some(policy) = ctx.extensions.get::<Arc<dyn ShellLaunchPolicy>>() {
            prepared.launcher = policy
                .launcher(ShellLaunch {
                    context: ctx.clone(),
                    command: input.command.clone(),
                    working_directory: resolved_folder(&prepared.cwd, &ctx.working_dir),
                })
                .await
                .map_err(|reason| {
                    ToolResult::refused(
                        format!("Shell launch refused: {reason}"),
                        mimir_types::ToolOutcome::Refused { reason },
                    )
                })?;
        }
        Ok(prepared)
    }

    fn state_path(&self) -> PathBuf {
        self.state_dir.join("state")
    }

    fn script(&self, command: &str) -> String {
        if self.launcher.is_some() {
            wrap_launched_state_command(self.shell.kind, command, &self.env_remove)
        } else {
            wrap_state_command(self.shell.kind, command)
        }
    }

    fn launch_request(&self) -> Vec<u8> {
        let env = self
            .env
            .iter()
            .map(|(key, value)| (key.as_str(), value.as_str()))
            .collect::<std::collections::BTreeMap<_, _>>();
        serde_json::to_vec(&serde_json::json!({
            "env": env,
            "writable": [self.state_dir.to_string_lossy()],
        }))
        .expect("launch request serializes")
    }

    /// Keeps variables the launcher set or dropped from being taken for the command's own exports or unsets.
    fn rebase_launched_env(&self, end: Vec<(String, String)>) -> Vec<(String, String)> {
        let Some(start) = std::fs::read_to_string(self.state_path().with_extension("start"))
            .ok()
            .as_deref()
            .and_then(parse_state_payload)
        else {
            return end;
        };
        let start = start.env.into_iter().collect::<HashMap<_, _>>();
        let mut env = std::env::vars().collect::<HashMap<_, _>>();
        for key in &self.env_remove {
            env.remove(key);
        }
        env.extend(self.env.iter().cloned());
        env.remove(STATE_FILE_ENV);
        let ended = end.iter().map(|(key, _)| key).collect::<HashSet<_>>();
        env.retain(|key, _| !start.contains_key(key) || ended.contains(key));
        for (key, value) in end {
            if start.get(&key) != Some(&value) {
                env.insert(key, value);
            }
        }
        env.into_iter().collect()
    }

    fn complete(&mut self, runtime: &ToolRuntimeState) -> RetainedShellState {
        let mut change = RetainedShellState {
            stopped_background: self.stopped_background,
            ..RetainedShellState::default()
        };
        if let Ok(payload) = std::fs::read_to_string(self.state_path())
            && let Some(mut payload) = parse_state_payload(&payload)
        {
            if self.launcher.is_some() {
                payload.env = self.rebase_launched_env(std::mem::take(&mut payload.env));
            }
            let state = shell_state_from_payload(
                &payload,
                matches!(self.shell.kind, ShellKind::PowerShell | ShellKind::Cmd),
            );
            change.new_cwd = state.cwd.as_ref().map(|cwd| cwd.display().to_string());
            change.env_changed_keys = state.env_vars.keys().cloned().collect();
            change.env_changed_keys.sort_unstable();
            change.env_removed = state.removed_env_vars.iter().cloned().collect();
            change.env_removed.sort_unstable();
            runtime.persist_shell_state_if_latest(self.state_sequence, state);
        }
        change
    }
}

impl Drop for PreparedShellCommand {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.state_dir);
    }
}

async fn prepare_command(
    input: &ShellInput,
    ctx: &ToolContext,
) -> Result<(u32, PreparedShellCommand, PathBuf, std::fs::File), Box<ToolResult>> {
    let Some(session_id) = ctx.tool_runtime.allocate_terminal_session_id() else {
        return Err(Box::new(ToolResult::error(
            "Retained terminal capacity reached. Wait for a running shell session to finish or terminate its exact session_id, then retry.",
        )));
    };
    let prepared = PreparedShellCommand::new(input, ctx, session_id)
        .await
        .map_err(Box::new)
        .inspect_err(|_| ctx.tool_runtime.release_terminal_session_id(session_id))?;
    let log_path = retained_log_path(&ctx.session_id, session_id);
    let log_file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&log_path)
        .map_err(|error| {
            ctx.tool_runtime.release_terminal_session_id(session_id);
            Box::new(ToolResult::error(format!(
                "Failed to open retained log: {error}"
            )))
        })?;
    Ok((session_id, prepared, log_path, log_file))
}

#[expect(
    clippy::too_many_arguments,
    reason = "the retained record joins request, prepared command, log, launch identity and timeout facts that have no common owner"
)]
fn register_retained_terminal(
    input: &ShellInput,
    ctx: &ToolContext,
    prepared: &PreparedShellCommand,
    session_id: u32,
    log_path: PathBuf,
    pid: u32,
    timeout: RetainedTerminalTimeout,
    retirement: Option<process_control::ShellRetirement>,
) -> Result<RetainedTerminal, Box<ToolResult>> {
    let terminal = RetainedTerminal {
        session_id,
        launch_id: uuid::Uuid::new_v4(),
        started_at_ms: unix_time_millis(),
        pid,
        retirement,
        drain_lock: std::sync::Arc::default(),
        stop: tokio_util::sync::CancellationToken::new(),
        owner: None,
        cwd: prepared.cwd.display().to_string(),
        command: input.command.clone(),
        log_path,
        read_offset: 0,
        status: RetainedTerminalStatus::Running,
        exit_code: None,
        duration_ms: None,
        shell_state: RetainedShellState::default(),
        termination_reason: None,
        requested_stop: None,
        timeout,
    };
    if ctx.tool_runtime.track_retained_terminal(terminal.clone()) {
        return Ok(terminal);
    }
    ctx.tool_runtime.release_terminal_session_id(session_id);
    terminal.retire();
    Err(Box::new(ToolResult::error(
        "Failed to register retained terminal",
    )))
}

fn complete_retained_terminal(
    runtime: &ToolRuntimeState,
    terminal: &RetainedTerminal,
    prepared: &mut PreparedShellCommand,
    status: RetainedTerminalStatus,
    exit_code: Option<i32>,
    started: Instant,
    reason: TerminationReason,
) {
    let state = prepared.complete(runtime);
    runtime.update_retained_terminal_shell_state(terminal, state);
    runtime.finish_retained_terminal(
        terminal,
        status,
        exit_code,
        u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        reason,
    );
}

async fn run_command(input: &ShellInput, ctx: &ToolContext) -> ToolResult {
    if input.command.trim().is_empty() {
        return ToolResult::error("action=run requires a non-empty command");
    }
    crate::file_access::wait_for_call_turn(ctx).await;
    let requested_seconds = input
        .timeout_seconds
        .unwrap_or(DEFAULT_TIMEOUT_SECONDS)
        .max(MIN_TIMEOUT_SECONDS);
    if requested_seconds > MAX_TIMEOUT_SECONDS {
        return ToolResult::error(format!(
            "timeout_seconds must be at most {MAX_TIMEOUT_SECONDS}"
        ));
    }
    let now = tokio::time::Instant::now();
    let requested_deadline = now + Duration::from_secs(requested_seconds);
    let deadline = ctx.invocation_deadline.map_or(requested_deadline, |run| {
        run.instant().min(requested_deadline)
    });
    let granted = deadline.saturating_duration_since(now);
    let timeout = RetainedTerminalTimeout {
        requested_seconds,
        granted_ms: u64::try_from(granted.as_millis()).unwrap_or(u64::MAX),
        deadline_limited: deadline < requested_deadline,
    };
    if granted.is_zero() {
        return ToolResult::error("Command lifetime is exhausted before launch");
    }

    let launched = match start_retained_command(input, ctx, timeout, deadline).await {
        Ok(terminal) => terminal,
        Err(result) => return *result,
    };

    let requested_yield_ms = input.yield_time_ms.unwrap_or(DEFAULT_RUN_YIELD_MS);
    let effective_yield_ms = requested_yield_ms.clamp(MIN_RUN_YIELD_MS, MAX_RUN_YIELD_MS);
    let yield_time = Duration::from_millis(effective_yield_ms);
    let yield_deadline = Instant::now() + yield_time;
    let wait_info = Some(ShellWaitInfo {
        kind: ShellWaitKind::Run,
        requested_ms: requested_yield_ms,
        effective_ms: effective_yield_ms,
    });
    let initial = async {
        loop {
            let Some(terminal) = ctx.tool_runtime.retained_terminal_state(&launched) else {
                return ToolResult::error(format!(
                    "Retained session {} has retired",
                    launched.session_id
                ));
            };
            if terminal.status != RetainedTerminalStatus::Running
                || Instant::now() >= yield_deadline
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        drain_session(ctx, &launched, Duration::ZERO, true, wait_info).await
    };
    // The caller owns the session only once it receives this result, so an earlier cancellation stops the launch.
    tokio::select! {
        biased;
        () = ctx.cancel_token.cancelled() => {}
        result = initial => return result,
    }
    if let Err(error) = ctx
        .tool_runtime
        .stop_retained_terminal(launched.launch_id, TerminationReason::Cancelled)
        .await
    {
        return ToolResult::error(format!("Shell retirement failed: {error}"));
    }
    drain_session(ctx, &launched, Duration::ZERO, true, wait_info).await
}

/// Starts a process this session does not own: nothing here stops it later, and its output file stays.
async fn start_kept_process(input: &ShellInput, ctx: &ToolContext) -> ToolResult {
    crate::file_access::wait_for_call_turn(ctx).await;
    let (session_id, prepared, log_path, log_file) = match prepare_command(input, ctx).await {
        Ok(prepared) => prepared,
        Err(result) => return *result,
    };
    ctx.tool_runtime.release_terminal_session_id(session_id);
    let fail = |message: String| {
        let _ = std::fs::remove_file(&log_path);
        ToolResult::error(message)
    };
    if prepared.launcher.is_some() {
        return fail("keep_running is not available: a plugin starts the shell commands of this run and ends them with it.".into());
    }
    let errors = match log_file.try_clone() {
        Ok(errors) => errors,
        Err(error) => return fail(format!("Failed to open the output file: {error}")),
    };
    let mut command = tokio::process::Command::new(&prepared.shell.path);
    for key in &prepared.env_remove {
        command.env_remove(key);
    }
    command
        .args(prepared.shell.command_args(&input.command))
        .current_dir(&prepared.cwd)
        .envs(prepared.env.iter().cloned())
        .env_remove(STATE_FILE_ENV)
        .stdin(Stdio::null())
        .stdout(log_file)
        .stderr(errors);
    process_control::configure_platform_command(&mut command);
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => return fail(format!("Failed to execute: {error}")),
    };
    let Some(pid) = child.id() else {
        return fail("Shell process did not expose a process ID".into());
    };
    let wait = Duration::from_millis(
        input
            .yield_time_ms
            .unwrap_or(DEFAULT_KEPT_YIELD_MS)
            .clamp(MIN_RUN_YIELD_MS, MAX_RUN_YIELD_MS),
    );
    let exited = tokio::select! {
        biased;
        () = ctx.cancel_token.cancelled() => {
            // Not reaped yet, so the number still names this group.
            #[cfg(target_os = "linux")]
            if let Ok(group) = i32::try_from(pid) {
                let _ = nix::sys::signal::killpg(
                    nix::unistd::Pid::from_raw(group),
                    nix::sys::signal::Signal::SIGKILL,
                );
            }
            #[cfg(not(target_os = "linux"))]
            process_control::terminate_process_tree(pid).await;
            return fail("Tool execution cancelled".into());
        }
        exited = tokio::time::timeout(wait, child.wait()) => exited,
    };
    let length = std::fs::metadata(&log_path).map_or(0, |log| log.len());
    let output = read_terminal_head_and_tail(&log_path, 0, length)
        .map_or_else(|_| TerminalOutput::default(), |(output, _)| output);
    let Ok(exited) = exited else {
        let stop = if cfg!(windows) {
            format!("taskkill /T /F /PID {pid}")
        } else {
            format!("kill -- -{pid}")
        };
        return ToolResult::success(format!(
            "Process {pid} is running and stays up after this run ends. Its output goes to {}. Stop it with `{stop}`.\n{}",
            log_path.display(),
            output.text
        ));
    };
    let _ = std::fs::remove_file(&log_path);
    let code = exited.ok().and_then(|status| status.code());
    let mut result = ToolResult::success(format!(
        "Process ended, exit code {}; nothing was left running.\n{}",
        code.map_or_else(|| "unknown".to_string(), |code| code.to_string()),
        output.text
    ));
    result.is_error = code != Some(0);
    result.full_output = output.full;
    result
}

#[expect(
    clippy::too_many_lines,
    reason = "native process startup keeps pipe ownership and awaited reader cleanup together"
)]
async fn start_retained_command(
    input: &ShellInput,
    ctx: &ToolContext,
    timeout: RetainedTerminalTimeout,
    deadline: tokio::time::Instant,
) -> Result<RetainedTerminal, Box<ToolResult>> {
    let (session_id, mut prepared, log_path, log_file) = prepare_command(input, ctx).await?;
    let args = prepared
        .shell
        .command_args(&prepared.script(&input.command));
    let mut command = if let Some(launcher) = &prepared.launcher {
        let mut command = tokio::process::Command::new(&launcher.program);
        command
            .args(&launcher.arguments)
            .arg(&prepared.shell.path)
            .stdin(Stdio::piped());
        command
    } else {
        let mut command = tokio::process::Command::new(&prepared.shell.path);
        command.stdin(Stdio::null());
        command
    };
    command.kill_on_drop(true);
    // A launcher runs outside the sandbox it starts, where an exported LD_PRELOAD would run a command's code.
    let launched = prepared.launcher.is_some();
    for key in &prepared.env_remove {
        if !launched || mimir_types::is_host_private_environment_key(key) {
            command.env_remove(key);
        }
    }
    command
        .args(args)
        .current_dir(&prepared.cwd)
        .envs(
            prepared
                .env
                .iter()
                .filter(|(key, _)| !launched || is_host_owned_env_key(key, cfg!(windows)))
                .cloned(),
        )
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut ownership = match process_control::configure_shell_command(&mut command) {
        Ok(ownership) => ownership,
        Err(error) => {
            ctx.tool_runtime.release_terminal_session_id(session_id);
            let _ = std::fs::remove_file(&log_path);
            return Err(Box::new(ToolResult::error(format!(
                "Failed to configure shell process ownership: {error}"
            ))));
        }
    };
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            ctx.tool_runtime.release_terminal_session_id(session_id);
            let _ = std::fs::remove_file(&log_path);
            return Err(Box::new(ToolResult::error(format!(
                "Failed to execute: {error}"
            ))));
        }
    };
    // Release the parent's pre-exec socket endpoint so a failed guardian startup gives EOF, not a hang.
    drop(command);
    let Some(pid) = child.id() else {
        ctx.tool_runtime.release_terminal_session_id(session_id);
        let _ = child.start_kill();
        let _ = std::fs::remove_file(&log_path);
        return Err(Box::new(ToolResult::error(
            "Shell process did not expose a process ID",
        )));
    };
    if let Err(error) = ownership.watch(pid) {
        ctx.tool_runtime.release_terminal_session_id(session_id);
        let _ = child.start_kill();
        let _ = std::fs::remove_file(&log_path);
        return Err(Box::new(ToolResult::error(format!(
            "Failed to attach shell process ownership: {error}"
        ))));
    }

    let runtime = ctx.tool_runtime.downgrade();
    let terminal = register_retained_terminal(
        input,
        ctx,
        &prepared,
        session_id,
        log_path,
        pid,
        timeout,
        ownership.retirement(),
    )?;

    let log = std::sync::Arc::new(tokio::sync::Mutex::new(BoundedTerminalLog {
        file: tokio::fs::File::from_std(log_file),
        written: 0,
        limit: MAX_TERMINAL_LOG_BYTES,
        truncated: false,
    }));
    // A weak reference keeps readers from extending the session publisher's lifetime past the call.
    let emitter = ctx
        .extensions
        .get::<ToolUpdateEmitter>()
        .map(|emitter| std::sync::Arc::downgrade(&emitter));
    let mut reader_tasks = tokio::task::JoinSet::new();
    if let Some(stdout) = child.stdout.take() {
        reader_tasks.spawn(read_terminal_stream(
            stdout,
            std::sync::Arc::clone(&log),
            runtime.clone(),
            session_id,
            emitter.clone(),
            ShellOutputStream::Stdout,
        ));
    }
    if let Some(stderr) = child.stderr.take() {
        reader_tasks.spawn(read_terminal_stream(
            stderr,
            std::sync::Arc::clone(&log),
            runtime.clone(),
            session_id,
            emitter,
            ShellOutputStream::Stderr,
        ));
    }

    // A launcher that never reads its request must not hold up output settlement, so readers do not own the write.
    let mut launch_request = tokio::task::JoinSet::new();
    if let Some(mut stdin) = child.stdin.take() {
        let request = prepared.launch_request();
        launch_request.spawn(async move {
            let _ = stdin.write_all(&request).await;
        });
    }

    let uses_background = starts_background_process(&input.command);
    let monitored = terminal.clone();
    let supervisor = tokio::spawn(async move {
        let started = Instant::now();
        let (mut status, mut exit_code, mut reason, reaped) =
            match tokio::time::timeout_at(deadline, child.wait()).await {
                Ok(Ok(exit)) if exit.success() => (
                    RetainedTerminalStatus::Completed,
                    exit.code(),
                    TerminationReason::Completed,
                    true,
                ),
                Ok(Ok(exit)) => (
                    RetainedTerminalStatus::Failed,
                    exit.code(),
                    TerminationReason::Failed,
                    true,
                ),
                Ok(Err(_)) => (
                    RetainedTerminalStatus::Failed,
                    None,
                    TerminationReason::WaitFailed,
                    false,
                ),
                Err(_) => {
                    let _ = monitored.terminate().await;
                    let exit = child.wait().await.ok();
                    (
                        RetainedTerminalStatus::Terminated,
                        exit.and_then(|exit| exit.code()),
                        TerminationReason::Timeout,
                        exit.is_some(),
                    )
                }
            };

        let reader_deadline = if reason == TerminationReason::Timeout {
            tokio::time::Instant::now() + OUTPUT_SETTLE_GRACE
        } else {
            deadline
        };
        // A requested termination also bounds the wait for an escaped holder.
        let stopped = async {
            monitored.stop.cancelled().await;
            tokio::time::sleep(OUTPUT_SETTLE_GRACE).await;
        };
        let readers_drained = tokio::select! {
            () = async { while reader_tasks.join_next().await.is_some() {} } => true,
            () = tokio::time::sleep_until(reader_deadline) => false,
            () = stopped => false,
        };
        if !readers_drained {
            // Output holders are in the shell's process group; the shell's own PID is not signalled once reaped.
            #[cfg(target_os = "linux")]
            let _ = monitored.terminate().await;
            #[cfg(not(target_os = "linux"))]
            if reaped {
                process_control::terminate_process_group(pid).await;
            } else {
                process_control::terminate_process_tree(pid).await;
            }
            if !reaped && let Ok(exit) = child.wait().await {
                exit_code = exit.code().or(exit_code);
            }
            reader_tasks.abort_all();
            while reader_tasks.join_next().await.is_some() {}
            status = RetainedTerminalStatus::Terminated;
            reason = TerminationReason::Timeout;
        }
        drop(log);
        drop(launch_request);
        prepared.stopped_background = reason != TerminationReason::Timeout
            && uses_background
            && ownership.has_other_processes();
        // Retire the group only after output settles, or at once if the native owner dies meanwhile.
        match ownership.retire(deadline).await {
            Ok(true) => {
                status = RetainedTerminalStatus::Terminated;
                reason = TerminationReason::Timeout;
            }
            Ok(false) => {}
            Err(_) => {
                status = RetainedTerminalStatus::Failed;
                reason = TerminationReason::CleanupFailed;
            }
        }
        if let Some(runtime) = runtime.upgrade() {
            complete_retained_terminal(
                &runtime,
                &monitored,
                &mut prepared,
                status,
                exit_code,
                started,
                reason,
            );
        }
    });
    ctx.tool_runtime
        .attach_retained_supervisor(&terminal, supervisor);
    Ok(terminal)
}

async fn inspect_session(input: &ShellInput, ctx: &ToolContext) -> ToolResult {
    let Some(session_id) = input.session_id else {
        return ToolResult::error("session_id is required for action=inspect");
    };
    let Some(terminal) = ctx.tool_runtime.retained_terminal(session_id) else {
        return ToolResult::error(format!("Unknown retained session: {session_id}"));
    };
    // As long again as the command has run: few looks at long work, short ones at a new command.
    // A lifetime means nothing here, so a time given as one is how long to wait.
    let requested_ms = input
        .yield_time_ms
        .or(input
            .timeout_seconds
            .map(|seconds| seconds.saturating_mul(1000)))
        .unwrap_or_else(|| {
            unix_time_millis()
                .saturating_sub(terminal.started_at_ms)
                .max(DEFAULT_INSPECT_YIELD_MS)
        });
    let bounded_wait =
        Duration::from_millis(requested_ms.clamp(MIN_INSPECT_YIELD_MS, MAX_INSPECT_YIELD_MS));
    let wait = ctx.invocation_deadline.map_or(bounded_wait, |deadline| {
        bounded_wait.min(deadline.remaining())
    });
    let effective_ms = u64::try_from(wait.as_millis()).unwrap_or(u64::MAX);
    drain_session(
        ctx,
        &terminal,
        wait,
        false,
        Some(ShellWaitInfo {
            kind: ShellWaitKind::Inspect,
            requested_ms,
            effective_ms,
        }),
    )
    .await
}

async fn terminate_session(input: &ShellInput, ctx: &ToolContext) -> ToolResult {
    let Some(session_id) = input.session_id else {
        return ToolResult::error("session_id is required for action=terminate");
    };
    let Some(terminal) = ctx.tool_runtime.retained_terminal(session_id) else {
        return ToolResult::error(format!("Unknown retained session: {session_id}"));
    };
    if let Err(error) = ctx
        .tool_runtime
        .stop_retained_terminal(terminal.launch_id, TerminationReason::StoppedByAgent)
        .await
    {
        return ToolResult::error(format!("Shell retirement failed: {error}"));
    }
    drain_session(ctx, &terminal, Duration::ZERO, false, None).await
}

async fn drain_session(
    ctx: &ToolContext,
    original: &RetainedTerminal,
    wait: Duration,
    initial_response: bool,
    wait_info: Option<ShellWaitInfo>,
) -> ToolResult {
    let session_id = original.session_id;
    let drain_lock = &original.drain_lock;
    let deadline = Instant::now() + wait;
    let deadline_aware = wait_info.is_some_and(|info| matches!(info.kind, ShellWaitKind::Inspect));
    let mut early_wait_outcome = None;
    let drain_guard = if deadline_aware {
        tokio::select! {
            guard = drain_lock.lock() => Some(guard),
            () = tokio::time::sleep_until(deadline.into()) => {
                early_wait_outcome = Some(ShellWaitOutcome::WaitExpired);
                None
            }
            () = ctx.cancel_token.cancelled() => {
                early_wait_outcome = Some(ShellWaitOutcome::Cancelled);
                None
            }
        }
    } else {
        Some(drain_lock.lock().await)
    };

    if drain_guard.is_some() {
        loop {
            let Some(signal) = ctx.tool_runtime.terminal_output_signal(session_id) else {
                return ToolResult::error(format!("Unknown retained session: {session_id}"));
            };
            let notified = signal.notified();
            let Some(terminal) = ctx.tool_runtime.retained_terminal_state(original) else {
                return ToolResult::error(format!("Unknown retained session: {session_id}"));
            };
            if terminal.status != RetainedTerminalStatus::Running || Instant::now() >= deadline {
                break;
            }
            tokio::select! {
                () = notified => {}
                () = tokio::time::sleep_until(deadline.into()) => break,
                () = ctx.cancel_token.cancelled() => break,
            }
        }
    }

    let output = if drain_guard.is_some() {
        match drain_available_output(ctx, original) {
            Ok(output) => output,
            Err(error) => return ToolResult::error(error),
        }
    } else {
        TerminalOutput::default()
    };

    let mut result = terminal_result(
        ctx,
        original,
        output.text,
        initial_response,
        wait_info,
        early_wait_outcome,
    );
    result.full_output = output.full;
    result
}

fn terminal_result(
    ctx: &ToolContext,
    original: &RetainedTerminal,
    output: String,
    initial_response: bool,
    wait_info: Option<ShellWaitInfo>,
    early_wait_outcome: Option<ShellWaitOutcome>,
) -> ToolResult {
    let session_id = original.session_id;
    let Some(terminal) = ctx.tool_runtime.retained_terminal_state(original) else {
        return ToolResult::error(format!("Unknown retained session: {session_id}"));
    };
    let has_unread_output = terminal.read_offset < terminal_log_len(&terminal);
    let status = terminal.status.as_str();
    let wait_outcome = if terminal.status == RetainedTerminalStatus::Running {
        early_wait_outcome.unwrap_or_else(|| {
            if ctx.cancel_token.is_cancelled() {
                ShellWaitOutcome::Cancelled
            } else if wait_info.is_some_and(|info| matches!(info.kind, ShellWaitKind::Inspect)) {
                ShellWaitOutcome::WaitExpired
            } else {
                ShellWaitOutcome::Yielded
            }
        })
    } else {
        ShellWaitOutcome::ProcessExited
    };
    let duration_ms = terminal
        .duration_ms
        .unwrap_or_else(|| unix_time_millis().saturating_sub(terminal.started_at_ms));
    let retain_completed_output = initial_response && has_unread_output;
    let retained_session_id = (!initial_response
        || terminal.status == RetainedTerminalStatus::Running
        || retain_completed_output)
        .then_some(session_id);
    let output_empty = output.is_empty();
    let content = terminal_result_content(&terminal, retained_session_id, output, wait_outcome);
    let mut metadata = serde_json::json!({
        "command": terminal.command,
        "cwd": terminal.cwd,
        "newCwd": terminal.shell_state.new_cwd,
        "envChangedKeys": terminal.shell_state.env_changed_keys,
        "envRemoved": terminal.shell_state.env_removed,
        "sessionId": retained_session_id,
        "launchId": terminal.launch_id,
        "outputEmpty": output_empty,
        "status": status,
        "exitCode": terminal.exit_code,
        "duration_ms": duration_ms,
        "terminationReason": terminal.termination_reason,
        "hasUnreadOutput": has_unread_output,
        "timedOut": terminal.termination_reason == Some(TerminationReason::Timeout),
        "requestedTimeoutSeconds": terminal.timeout.requested_seconds,
        "grantedTimeoutSeconds": std::time::Duration::from_millis(terminal.timeout.granted_ms).as_secs_f64(),
        "deadlineLimited": terminal.timeout.deadline_limited,
    });
    if let Some(wait_info) = wait_info
        && let Some(map) = metadata.as_object_mut()
    {
        map.insert(
            "requestedYieldTimeMs".to_string(),
            wait_info.requested_ms.into(),
        );
        map.insert(
            "effectiveYieldTimeMs".to_string(),
            wait_info.effective_ms.into(),
        );
        map.insert("waitOutcome".to_string(), wait_outcome.as_str().into());
    }
    if initial_response && terminal.status != RetainedTerminalStatus::Running && !has_unread_output
    {
        let _ = ctx.tool_runtime.remove_retained_terminal(original);
    }
    let result = if matches!(
        terminal.status,
        RetainedTerminalStatus::Failed | RetainedTerminalStatus::Terminated
    ) {
        ToolResult::error(content)
    } else {
        ToolResult::success(content)
    };
    let display = vec![mimir_types::DisplayContent::text(&result.content)];
    let result = result.with_display_content(display);
    let mut guidance = format!(
        "Retained terminal status:\n- session_id: {:?}\n- status: {status}\n- wait_outcome: {}\n- requested_yield_time_ms: {:?}\n- effective_yield_time_ms: {:?}\n- exit_code: {:?}\n- process_duration_ms: {duration_ms}\n- termination_reason: {}\n- has_unread_output: {has_unread_output}",
        retained_session_id,
        wait_outcome.as_str(),
        wait_info.map(|wait| wait.requested_ms),
        wait_info.map(|wait| wait.effective_ms),
        terminal.exit_code,
        terminal
            .termination_reason
            .map_or("none", TerminationReason::for_model)
    );
    if initial_response
        && terminal.status == RetainedTerminalStatus::Running
        && ctx.tool_runtime.is_child()
    {
        guidance.push_str("\n\n");
        guidance.push_str(CHILD_TERMINAL_LIFETIME);
    }
    result
        .with_shell_metadata(metadata)
        .with_model_guidance(guidance)
}

/// A subagent's retained processes are stopped when its attempt settles.
const CHILD_TERMINAL_LIFETIME: &str = "This command runs until you finish your task and is stopped then. Use it before you finish, and do not report it as still running.";

fn terminal_result_content(
    terminal: &RetainedTerminal,
    retained_session_id: Option<u32>,
    output: String,
    wait_outcome: ShellWaitOutcome,
) -> String {
    let rendered_output = if output.is_empty() {
        match (terminal.status, wait_outcome) {
            (RetainedTerminalStatus::Running, ShellWaitOutcome::WaitExpired) => {
                "(Background terminal still running; no new output)".to_string()
            }
            (RetainedTerminalStatus::Running, ShellWaitOutcome::Cancelled) => {
                "(Inspection cancelled; background terminal still running; no new output)"
                    .to_string()
            }
            (RetainedTerminalStatus::Completed, _) => {
                "(Background terminal completed with no new output)".to_string()
            }
            (RetainedTerminalStatus::Terminated, _)
                if terminal.termination_reason == Some(TerminationReason::Timeout) =>
            {
                "(Background terminal timed out with no new output)".to_string()
            }
            (RetainedTerminalStatus::Terminated, _) => {
                "(Background terminal terminated with no new output)".to_string()
            }
            _ => "(No new terminal output)".to_string(),
        }
    } else {
        output
    };
    let identity =
        retained_session_id.map_or_else(String::new, |id| format!(" with session ID {id}"));
    let exit = terminal
        .exit_code
        .map_or_else(String::new, |code| format!(", exit code {code}"));
    let background = if terminal.shell_state.stopped_background {
        STOPPED_BACKGROUND
    } else {
        ""
    };
    format!(
        "Process {}{identity}{exit}\n{background}{rendered_output}",
        terminal.status.as_str()
    )
}

const STOPPED_BACKGROUND: &str = "What this command left in the background was stopped when the command ended: it is not running now. To keep a server or watcher up, make it the command itself, without nohup or &.\n";

/// A quoted `&` counts too: this only decides whether to look for processes.
fn starts_background_process(command: &str) -> bool {
    let bytes = command.as_bytes();
    bytes.iter().enumerate().any(|(at, byte)| {
        *byte == b'&'
            && !at
                .checked_sub(1)
                .is_some_and(|before| b"&<>|".contains(&bytes[before]))
            && !bytes.get(at + 1).is_some_and(|after| b"&>".contains(after))
    })
}

#[derive(Default)]
struct TerminalOutput {
    text: String,
    /// Everything read when `text` leaves lines out.
    full: Option<String>,
}

impl From<String> for TerminalOutput {
    fn from(text: String) -> Self {
        Self { text, full: None }
    }
}

fn drain_available_output(
    ctx: &ToolContext,
    original: &RetainedTerminal,
) -> Result<TerminalOutput, String> {
    let session_id = original.session_id;
    let Some(initial) = ctx.tool_runtime.retained_terminal_state(original) else {
        return Err(format!("Unknown retained session: {session_id}"));
    };
    let log_len = terminal_log_len(&initial);
    let Some((window_terminal, start, unread)) =
        ctx.tool_runtime
            .terminal_output_window(original, log_len, u64::MAX)
    else {
        return Err(format!("Unknown retained session: {session_id}"));
    };
    let finished = window_terminal.status != RetainedTerminalStatus::Running;
    let (output, consumed) = if finished
        && unread
            > u64::try_from(FINISHED_OUTPUT_HEAD_BYTES + FINISHED_OUTPUT_TAIL_BYTES)
                .unwrap_or(u64::MAX)
    {
        read_terminal_head_and_tail(&window_terminal.log_path, start, unread)
    } else {
        let read = |limit: u64| {
            read_terminal_output(
                &window_terminal.log_path,
                start,
                unread.min(limit.saturating_add(3)),
                finished,
                limit,
            )
        };
        // A redrawn line is long in the log and short on the screen: show how far it is now.
        let now = (!finished && unread > MAX_TERMINAL_READ_BYTES)
            .then(|| read(unread).ok())
            .flatten()
            .filter(|(text, _)| text.len() as u64 <= MAX_TERMINAL_READ_BYTES);
        now.map_or_else(|| read(MAX_TERMINAL_READ_BYTES), Ok)
            .map(|(text, consumed)| (text.into(), consumed))
    }
    .map_err(|error| format!("Failed to read retained output: {error}"))?;
    if !ctx
        .tool_runtime
        .advance_terminal_output(original, start, consumed)
    {
        return Err(format!(
            "Retained session {session_id} changed during inspection"
        ));
    }
    Ok(output)
}

fn terminal_log_len(terminal: &RetainedTerminal) -> u64 {
    std::fs::metadata(&terminal.log_path)
        .map(|metadata| metadata.len())
        .unwrap_or(0)
}

fn read_terminal_output(
    path: &Path,
    start: u64,
    len: u64,
    terminal: bool,
    output_limit: u64,
) -> std::io::Result<(String, u64)> {
    if len == 0 {
        return Ok((String::new(), 0));
    }
    let mut file = OpenOptions::new().read(true).open(path)?;
    file.seek(SeekFrom::Start(start))?;
    let mut bytes = vec![0; usize::try_from(len).unwrap_or(64 * 1024 + 3)];
    file.read_exact(&mut bytes)?;
    let output_limit = usize::try_from(output_limit).unwrap_or(64 * 1024);
    let candidate = bytes.len().min(output_limit);
    let mut consumed = match std::str::from_utf8(&bytes[..candidate]) {
        Err(error) if error.error_len().is_none() => error.valid_up_to(),
        Ok(_) | Err(_) => candidate,
    };
    if !terminal {
        consumed = bytes[..consumed]
            .iter()
            .rposition(|byte| *byte == b'\n')
            // Without a finished line, what there is: a progress bar or a row of dots is output too.
            // The first dots of a test run are no news yet, and it may hang there.
            .or_else(|| {
                let last = bytes[..consumed].iter().rposition(|byte| *byte != b'\r');
                last.filter(|index| *index >= 3)
            })
            .map_or(0, |index| index + 1);
    }
    let consumed_bytes = &bytes[..consumed];
    let output = normalize_terminal_output(&String::from_utf8_lossy(consumed_bytes));
    Ok((output, u64::try_from(consumed).unwrap_or(u64::MAX)))
}

/// Consumes all `len` unread bytes, even those the text omits.
fn read_terminal_head_and_tail(
    path: &Path,
    start: u64,
    len: u64,
) -> std::io::Result<(TerminalOutput, u64)> {
    let mut file = OpenOptions::new().read(true).open(path)?;
    file.seek(SeekFrom::Start(start))?;
    let mut bytes = Vec::new();
    file.take(len).read_to_end(&mut bytes)?;
    let consumed = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    if bytes.len() <= FINISHED_OUTPUT_HEAD_BYTES + FINISHED_OUTPUT_TAIL_BYTES {
        let output = normalize_terminal_output(&String::from_utf8_lossy(&bytes));
        return Ok((output.into(), consumed));
    }
    // Cut at line ends, but inside a line so long that this would drop most of a part.
    let inside_line = |at: usize| {
        let mut starts = (at - 3..=at).rev();
        starts
            .find(|at| bytes[*at] & 0b1100_0000 != 0b1000_0000)
            .unwrap_or(at)
    };
    let half_head = FINISHED_OUTPUT_HEAD_BYTES / 2;
    let head_end = bytes[half_head..FINISHED_OUTPUT_HEAD_BYTES]
        .iter()
        .rposition(|byte| *byte == b'\n')
        .map_or_else(
            || inside_line(FINISHED_OUTPUT_HEAD_BYTES),
            |index| half_head + index + 1,
        );
    let tail_window = bytes.len() - FINISHED_OUTPUT_TAIL_BYTES;
    let tail_start = bytes[tail_window..][..FINISHED_OUTPUT_TAIL_BYTES / 2]
        .iter()
        .position(|byte| *byte == b'\n')
        .map_or_else(|| inside_line(tail_window), |index| tail_window + index + 1);
    let omitted = &bytes[head_end..tail_start];
    let omitted = if bytes[head_end - 1] == b'\n' && omitted.ends_with(b"\n") {
        format!("{} lines", omitted.split(|byte| *byte == b'\n').count() - 1)
    } else {
        format!("{} bytes", omitted.len())
    };
    let head = normalize_terminal_output(&String::from_utf8_lossy(&bytes[..head_end]));
    let tail = normalize_terminal_output(&String::from_utf8_lossy(&bytes[tail_start..]));
    let text = format!(
        "{head}{}[... {omitted} omitted ...]\n{tail}",
        if head.ends_with('\n') || head.is_empty() {
            ""
        } else {
            "\n"
        },
    );
    let full = normalize_terminal_output(&String::from_utf8_lossy(&bytes));
    let output = TerminalOutput {
        text,
        full: Some(full),
    };
    Ok((output, consumed))
}

fn normalize_terminal_output(text: &str) -> String {
    if !text.contains(['\u{1b}', '\r']) {
        return text.to_string();
    }
    let mut output = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\u{1b}' && chars.peek() == Some(&'[') {
            let _ = chars.next();
            for code in chars.by_ref() {
                if ('@'..='~').contains(&code) {
                    break;
                }
            }
            continue;
        }
        if ch == '\r' {
            // `\r ` (also `\r\r `) is a newline; only a lone `\r` redraws the line.
            while chars.peek() == Some(&'\r') {
                let _ = chars.next();
            }
            if chars.peek() == Some(&'\n') {
                continue;
            }
            let line_start = output.rfind('\n').map_or(0, |index| index + 1);
            output.truncate(line_start);
            continue;
        }
        output.push(ch);
    }
    output
}

struct BoundedTerminalLog {
    file: tokio::fs::File,
    written: u64,
    limit: u64,
    truncated: bool,
}

async fn read_terminal_stream<R>(
    mut reader: R,
    log: std::sync::Arc<tokio::sync::Mutex<BoundedTerminalLog>>,
    runtime: WeakToolRuntimeState,
    session_id: u32,
    emitter: Option<std::sync::Weak<ToolUpdateEmitter>>,
    stream: ShellOutputStream,
) -> std::io::Result<()>
where
    R: AsyncRead + Unpin + Send + 'static,
{
    let mut chunk = vec![0_u8; 64 * 1024];
    loop {
        let mut read = reader.read(&mut chunk).await?;
        if read == 0 {
            log.lock().await.file.flush().await?;
            if let Some(runtime) = runtime.upgrade() {
                runtime.notify_terminal_output(session_id);
            }
            return Ok(());
        }
        let deadline = tokio::time::Instant::now() + Duration::from_millis(16);
        let mut read_error = None;
        while read < chunk.len() {
            match tokio::time::timeout_at(deadline, reader.read(&mut chunk[read..])).await {
                Ok(Ok(0)) | Err(_) => break,
                Ok(Ok(count)) => read += count,
                Ok(Err(error)) => {
                    read_error = Some(error);
                    break;
                }
            }
        }
        let mut log = log.lock().await;
        if !log.truncated {
            let data_limit = log
                .limit
                .saturating_sub(TERMINAL_LOG_TRUNCATION_MARKER.len() as u64);
            let available = data_limit.saturating_sub(log.written);
            let retained = read.min(usize::try_from(available).unwrap_or(usize::MAX));
            if retained > 0 {
                log.file.write_all(&chunk[..retained]).await?;
                log.written = log.written.saturating_add(retained as u64);
            }
            if retained < read {
                log.file.write_all(TERMINAL_LOG_TRUNCATION_MARKER).await?;
                log.written = log
                    .written
                    .saturating_add(TERMINAL_LOG_TRUNCATION_MARKER.len() as u64);
                log.truncated = true;
            }
            log.file.flush().await?;
        }
        drop(log);
        if let Some(runtime) = runtime.upgrade() {
            runtime.notify_terminal_output(session_id);
        }
        if let Some(emitter) = emitter.as_ref().and_then(std::sync::Weak::upgrade) {
            emitter.emit(crate::ToolUpdate::Output {
                stream,
                bytes: chunk[..read].to_vec(),
            });
        }
        if let Some(error) = read_error {
            return Err(error);
        }
    }
}

fn shell_state_snapshot(
    shell: &DetectedShell,
    shell_state: &ShellState,
    ctx: &ToolContext,
) -> (PathBuf, HashMap<String, String>, Vec<String>) {
    let mut env_vars = shell_state.env_vars.clone();
    env_vars.retain(|name, _| !mimir_types::is_host_private_environment_key(name));
    apply_non_interactive_env(&mut env_vars);
    if cfg!(windows)
        && shell.kind == ShellKind::PowerShell
        && shell
            .path
            .file_stem()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.eq_ignore_ascii_case("powershell"))
        && lookup_env_value(&env_vars, "PSModulePath", true).is_none()
    {
        // Empty lets PS5 discover its default modules instead of inheriting PS7's paths.
        env_vars.insert("PSModulePath".to_string(), String::new());
    }
    let removed_env_vars = shell_state
        .removed_env_vars
        .iter()
        .filter(|key| !is_host_owned_env_key(key, cfg!(windows)))
        .cloned()
        .chain(std::env::vars_os().filter_map(|(key, _)| {
            key.into_string()
                .ok()
                .filter(|key| mimir_types::is_host_private_environment_key(key))
        }))
        .collect();
    (
        shell_state
            .cwd
            .clone()
            .unwrap_or_else(|| ctx.working_dir.clone()),
        env_vars,
        removed_env_vars,
    )
}

/// The shell names a link it went through, not where that leads. In the project, which may itself be opened
/// through a link, the folder keeps the project's own name.
fn resolved_folder(folder: &Path, project: &Path) -> PathBuf {
    let Ok(real) = folder.canonicalize() else {
        return folder.to_path_buf();
    };
    match project.canonicalize() {
        Ok(root) => real
            .strip_prefix(&root)
            .map_or_else(|_| real.clone(), |rest| project.join(rest)),
        Err(_) => real,
    }
}

fn create_private_state_dir(path: &Path) -> std::io::Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        builder.mode(0o700);
    }
    builder.create(path)
}

fn shell_state_from_payload(payload: &ShellStatePayload, case_insensitive: bool) -> ShellState {
    let path = PathBuf::from(&payload.cwd);
    ShellState {
        cwd: path.exists().then_some(path),
        env_vars: persistent_env_overrides(payload, case_insensitive),
        removed_env_vars: persistent_env_removals(payload, case_insensitive),
    }
}

fn persistent_env_overrides(
    payload: &ShellStatePayload,
    case_insensitive: bool,
) -> HashMap<String, String> {
    let baseline = std::env::vars().collect::<HashMap<_, _>>();
    payload
        .env
        .iter()
        .filter(|(key, value)| {
            !is_host_owned_env_key(key, case_insensitive)
                && lookup_env_value(&baseline, key, case_insensitive) != Some(value)
        })
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

fn persistent_env_removals(payload: &ShellStatePayload, case_insensitive: bool) -> HashSet<String> {
    std::env::vars()
        .map(|(key, _)| key)
        .filter(|key| !is_host_owned_env_key(key, case_insensitive))
        .filter(|key| {
            !payload.env.iter().any(|(candidate, _)| {
                if case_insensitive {
                    candidate.eq_ignore_ascii_case(key)
                } else {
                    candidate == key
                }
            })
        })
        .collect()
}

fn apply_non_interactive_env(env: &mut HashMap<String, String>) {
    for &(key, value) in NON_INTERACTIVE_ENV
        .iter()
        .chain(NON_INTERACTIVE_ASKPASS_ENV)
    {
        if cfg!(windows) {
            env.retain(|candidate, _| !candidate.eq_ignore_ascii_case(key));
        }
        env.insert(key.to_string(), value.to_string());
    }
}

/// The working directory is tracked as `cwd`; the rest describe the shell process, not the session.
const SHELL_MANAGED_ENV: &[&str] = &["PWD", "OLDPWD", "SHLVL", "_"];

/// Keys the host sets on every launch or the shell manages, so never persisted as exported or removed variables.
fn is_host_owned_env_key(key: &str, case_insensitive: bool) -> bool {
    if mimir_types::is_host_private_environment_key(key) {
        return true;
    }
    let matches = |candidate: &str| {
        if case_insensitive {
            candidate.eq_ignore_ascii_case(key)
        } else {
            candidate == key
        }
    };
    NON_INTERACTIVE_ENV
        .iter()
        .chain(NON_INTERACTIVE_ASKPASS_ENV)
        .map(|(candidate, _)| *candidate)
        .chain(SHELL_MANAGED_ENV.iter().copied())
        .chain([STATE_FILE_ENV])
        .any(matches)
}

fn lookup_env_value<'a>(
    env: &'a HashMap<String, String>,
    key: &str,
    case_insensitive: bool,
) -> Option<&'a String> {
    if case_insensitive {
        env.iter()
            .find(|(candidate, _)| candidate.eq_ignore_ascii_case(key))
            .map(|(_, value)| value)
    } else {
        env.get(key)
    }
}

fn retained_log_path(runtime_session_id: &str, process_session_id: u32) -> PathBuf {
    let safe_session = runtime_session_id
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '-' })
        .collect::<String>();
    // TMPDIR can be removed while Mimir runs, so recreate it; opening the file reports the error if that fails.
    let temp = std::env::temp_dir();
    let _ = std::fs::create_dir_all(&temp);
    temp.join(format!(
        "mimir-shell-{safe_session}-{process_session_id}-{}.log",
        uuid::Uuid::new_v4()
    ))
}

#[cfg(all(test, target_os = "linux"))]
mod owner_loss_tests;

#[cfg(all(test, target_os = "macos"))]
mod owner_loss_macos_tests;

#[cfg(all(test, unix))]
mod launcher_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn streamed_batches_preserve_bytes_through_deadline_eof_and_log_truncation() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let log = std::sync::Arc::new(tokio::sync::Mutex::new(BoundedTerminalLog {
            file: tokio::fs::File::from_std(file.reopen().unwrap()),
            written: 0,
            limit: 128,
            truncated: false,
        }));
        let (mut writer, reader) = tokio::io::duplex(128 * 1024);
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let emitter = std::sync::Arc::new(ToolUpdateEmitter::new(move |update| {
            let crate::ToolUpdate::Output { stream, bytes } = update else {
                panic!("shell emitted a non-output update");
            };
            tx.send((stream, bytes)).unwrap();
        }));
        let task = tokio::spawn(read_terminal_stream(
            reader,
            log,
            crate::ToolRuntimeState::default().downgrade(),
            1,
            Some(std::sync::Arc::downgrade(&emitter)),
            ShellOutputStream::Stderr,
        ));

        for byte in "€ hello".as_bytes() {
            writer.write_all(&[*byte]).await.unwrap();
        }
        let first = tokio::time::timeout(Duration::from_secs(1), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(first.1, "€ hello".as_bytes());
        assert_eq!(first.0, ShellOutputStream::Stderr);
        assert_eq!(std::fs::read(file.path()).unwrap(), first.1);

        let burst = vec![b'x'; 64 * 1024];
        writer.write_all(&burst).await.unwrap();
        let full = tokio::time::timeout(Duration::from_secs(1), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(full.1, burst);
        writer.write_all(b"last bytes").await.unwrap();
        drop(writer);
        task.await.unwrap().unwrap();
        assert_eq!(rx.recv().await.unwrap().1, b"last bytes");
        drop(emitter);
        assert!(rx.recv().await.is_none());
        let retained = std::fs::read(file.path()).unwrap();
        assert_eq!(retained.len(), 128);
        assert!(retained.ends_with(TERMINAL_LOG_TRUNCATION_MARKER));
    }

    fn test_ctx(name: &str) -> ToolContext {
        ToolContext {
            session_id: name.to_string(),
            ..crate::test_support::tool_context(std::env::temp_dir())
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn native_terminal_capacity_refuses_before_launch_without_blocking_another_conversation()
    {
        struct Gate(PathBuf);
        impl Drop for Gate {
            fn drop(&mut self) {
                let _ = std::fs::write(&self.0, []);
            }
        }
        let workspace = tempfile::tempdir().unwrap();
        let mut full = test_ctx("native-capacity-full");
        full.working_dir = workspace.path().to_path_buf();
        let gate = Gate(workspace.path().join("release"));
        let mut ids = Vec::new();
        // 32 is `MAX_RETAINED_TERMINALS`.
        for _ in 0..32 {
            let result = ShellTool
                .execute(
                    serde_json::json!({
                        "command":"while [ ! -f release ]; do sleep 0.05; done",
                        "timeout_seconds":90,"yield_time_ms":250
                    }),
                    &full,
                )
                .await;
            assert!(!result.is_error, "{}", result.content);
            assert_eq!(result.metadata.as_ref().unwrap()["status"], "running");
            ids.push(
                result.metadata.as_ref().unwrap()["sessionId"]
                    .as_u64()
                    .unwrap(),
            );
        }
        assert_eq!(full.tool_runtime.retained_terminals().len(), 32);
        let refusal = ShellTool
            .execute(
                serde_json::json!({
                    "command":"touch must-not-launch","yield_time_ms":250
                }),
                &full,
            )
            .await;
        assert!(refusal.is_error);
        assert!(
            refusal
                .content
                .contains("Retained terminal capacity reached")
        );
        assert!(refusal.content.contains("terminate its exact session_id"));
        assert!(!workspace.path().join("must-not-launch").exists());
        assert_eq!(full.tool_runtime.retained_terminals().len(), 32);

        let mut independent = test_ctx("native-capacity-independent");
        independent.working_dir = workspace.path().to_path_buf();
        let completed = ShellTool
            .execute(
                serde_json::json!({
                    "command":"printf independent-capacity-ok","yield_time_ms":5000
                }),
                &independent,
            )
            .await;
        assert!(!completed.is_error, "{}", completed.content);
        assert!(completed.content.contains("independent-capacity-ok"));
        assert_eq!(completed.metadata.as_ref().unwrap()["status"], "completed");
        drop(gate);
        for id in ids {
            let result = ShellTool
                .execute(
                    serde_json::json!({
                        "action":"inspect","session_id":id,"yield_time_ms":5000
                    }),
                    &full,
                )
                .await;
            assert!(!result.is_error, "{}", result.content);
            assert_eq!(result.metadata.as_ref().unwrap()["status"], "completed");
        }
        full.tool_runtime.settle_shell().await;
        independent.tool_runtime.settle_shell().await;
        assert!(full.tool_runtime.retained_terminals().is_empty());
        assert!(independent.tool_runtime.retained_terminals().is_empty());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn retained_operations_target_only_the_original_native_launch() {
        let workspace = tempfile::tempdir().unwrap();
        let mut ctx = test_ctx("native-launch-identity");
        ctx.working_dir = workspace.path().to_path_buf();
        let mut ids = Vec::new();
        for gate in ["first", "second"] {
            let result = ShellTool.execute(serde_json::json!({
                "command": format!("while [ ! -f {gate} ]; do sleep 0.01; done; printf '{gate}-done\\n'"),
                "yield_time_ms": 250
            }), &ctx).await;
            assert!(!result.is_error, "{}", result.content);
            assert_eq!(result.metadata.as_ref().unwrap()["status"], "running");
            ids.push(
                result.metadata.as_ref().unwrap()["sessionId"]
                    .as_u64()
                    .unwrap(),
            );
        }
        let terminated = ShellTool
            .execute(
                serde_json::json!({
                    "action": "terminate", "session_id": ids[0]
                }),
                &ctx,
            )
            .await;
        assert_eq!(
            terminated.metadata.as_ref().unwrap()["status"],
            "terminated"
        );
        assert_eq!(
            ctx.tool_runtime
                .retained_terminal(u32::try_from(ids[1]).unwrap())
                .unwrap()
                .status,
            RetainedTerminalStatus::Running
        );
        std::fs::write(workspace.path().join("second"), []).unwrap();
        let completed = ShellTool
            .execute(
                serde_json::json!({
                    "action": "inspect", "session_id": ids[1]
                }),
                &ctx,
            )
            .await;
        assert_eq!(completed.metadata.as_ref().unwrap()["status"], "completed");
        assert!(completed.content.contains("second-done"));
        let inspected = ShellTool
            .execute(
                serde_json::json!({
                    "action": "inspect", "session_id": ids[0]
                }),
                &ctx,
            )
            .await;
        assert_eq!(inspected.metadata.as_ref().unwrap()["status"], "terminated");
        assert!(!inspected.content.contains("second-done"));
        ctx.tool_runtime.clear_shell_state();
        assert!(ctx.tool_runtime.retained_terminals().is_empty());
    }

    // `setsid` (util-linux) moves the output holder out of the shell's group.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn settlement_awaits_a_supervisor_whose_output_outlives_the_shell() {
        /// Opens the gate on drop, releasing the holder even if an assertion fails.
        struct Gate(PathBuf);
        impl Drop for Gate {
            fn drop(&mut self) {
                let _ = std::fs::write(&self.0, "\n");
            }
        }

        let workspace = tempfile::tempdir().unwrap();
        std::fs::create_dir(workspace.path().join("moved")).unwrap();
        let mut ctx = test_ctx("settled-supervisor");
        ctx.working_dir = workspace.path().to_path_buf();
        // The holder keeps stdout open past group termination, so the supervisor stays blocked on its readers.
        let started = ShellTool
            .execute(
                serde_json::json!({
                    "command": "mkfifo gate && cd moved && export LEAKED=yes && (setsid sh -c 'read -r _ < ../gate' &)",
                    "yield_time_ms": 250
                }),
                &ctx,
            )
            .await;
        assert!(!started.is_error, "{}", started.content);
        assert_eq!(started.metadata.as_ref().unwrap()["status"], "running");
        let session_id = started.metadata.as_ref().unwrap()["sessionId"]
            .as_u64()
            .unwrap();
        let state_prefix = format!("mimir-shell-settled-supervisor-{session_id}-");
        let recorded_state = || {
            std::fs::read_dir(std::env::temp_dir())
                .unwrap()
                .filter_map(Result::ok)
                .map(|entry| entry.path())
                .find(|path| {
                    path.extension()
                        .is_some_and(|extension| extension == "state")
                        && path
                            .file_name()
                            .and_then(|name| name.to_str())
                            .is_some_and(|name| name.starts_with(&state_prefix))
                        && std::fs::metadata(path.join("state"))
                            .is_ok_and(|metadata| metadata.len() > 0)
                })
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        let state_path = loop {
            if let Some(path) = recorded_state() {
                break path;
            }
            assert!(
                Instant::now() < deadline,
                "the shell never recorded its state"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        };
        let gate = Gate(workspace.path().join("gate"));

        ctx.tool_runtime.settle_shell().await;
        assert!(
            !state_path.exists(),
            "settlement left the supervisor running"
        );
        assert!(ctx.tool_runtime.retained_terminals().is_empty());
        assert_eq!(ctx.tool_runtime.shell_state_snapshot().cwd, None);
        // Opening the gate blocks until the holder reads it.
        drop(gate);

        let next = ShellTool
            .execute(
                serde_json::json!({
                    "command": "pwd; echo \"leaked=${LEAKED:-no}\"",
                    "yield_time_ms": 5000
                }),
                &ctx,
            )
            .await;
        assert_eq!(next.metadata.as_ref().unwrap()["status"], "completed");
        assert!(!next.content.contains("moved"), "{}", next.content);
        assert!(next.content.contains("leaked=no"), "{}", next.content);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn failed_native_registration_terminates_the_created_launch() {
        let ctx = test_ctx("native-registration-rollback");
        let input: ShellInput =
            serde_json::from_value(serde_json::json!({"command": "held"})).unwrap();
        let (session_id, prepared, log_path, log_file) =
            prepare_command(&input, &ctx).await.unwrap();
        let state_dir = prepared.state_dir.clone();
        let (mut child, ownership) = crate::test_support::gated_shell().await;
        ctx.tool_runtime.release_terminal_session_id(session_id);
        let result = register_retained_terminal(
            &input,
            &ctx,
            &prepared,
            session_id,
            log_path.clone(),
            child.id().unwrap(),
            RetainedTerminalTimeout {
                requested_seconds: 120,
                granted_ms: 120_000,
                deadline_limited: false,
            },
            ownership.retirement(),
        );
        assert!(result.is_err());
        let exit = tokio::time::timeout(Duration::from_secs(5), child.wait())
            .await
            .unwrap()
            .unwrap();
        assert!(
            !exit.success(),
            "registration rollback must terminate the created process"
        );
        drop(log_file);
        drop(prepared);
        assert!(!log_path.exists());
        assert!(!state_dir.exists());
        assert!(ctx.tool_runtime.retained_terminals().is_empty());
        for _ in 0..32 {
            assert!(
                ctx.tool_runtime.allocate_terminal_session_id().is_some(),
                "rollback must release its reservation"
            );
        }
        assert!(ctx.tool_runtime.allocate_terminal_session_id().is_none());
    }

    #[cfg(windows)]
    #[test]
    fn windows_powershell_module_path_isolation() {
        let ctx = test_ctx("windows-powershell-modules");
        let shell = DetectedShell::new(ShellKind::PowerShell, "powershell.exe");
        let state = ShellState::default();
        let (_, env, _) = shell_state_snapshot(&shell, &state, &ctx);
        assert_eq!(env.get("PSModulePath").map(String::as_str), Some(""));
        for shell in [
            DetectedShell::new(ShellKind::PowerShell, "pwsh.exe"),
            DetectedShell::new(ShellKind::Cmd, "cmd.exe"),
        ] {
            let (_, env, _) = shell_state_snapshot(&shell, &state, &ctx);
            assert!(!env.contains_key("PSModulePath"));
        }
        let mut state = state;
        state
            .env_vars
            .insert("psmodulepath".into(), r"C:\Custom modules".into());
        let (_, env, _) = shell_state_snapshot(&shell, &state, &ctx);
        assert_eq!(env.get("psmodulepath"), state.env_vars.get("psmodulepath"));
        assert!(!env.contains_key("PSModulePath"));
    }

    #[cfg(windows)]
    #[test]
    fn windows_text_piped_into_a_program_has_no_byte_order_mark() {
        for path in ["powershell.exe", "pwsh.exe"] {
            let shell = DetectedShell::new(ShellKind::PowerShell, path);
            let state_file = tempfile::NamedTempFile::new().unwrap().into_temp_path();
            let wrapped = wrap_state_command(shell.kind, "'größe 日本' | findstr.exe /v nothing");
            let Ok(output) = std::process::Command::new(&shell.path)
                .args(shell.command_args(&wrapped))
                .env(STATE_FILE_ENV, &state_file)
                .stdin(Stdio::null())
                .output()
            else {
                continue; // PowerShell 7 is optional.
            };
            let text = String::from_utf8(output.stdout).unwrap();
            assert_eq!(text.trim_end(), "größe 日本", "{path}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_text_piped_into_a_program_survives_a_locked_down_pc() {
        let setup = crate::tool_primitives::shell::POWERSHELL_UTF8_PREFIX;
        let command = format!(
            "$ExecutionContext.SessionState.LanguageMode = 'ConstrainedLanguage'\n{setup}'größe 日本' | findstr.exe /v nothing"
        );
        let shell = DetectedShell::new(ShellKind::PowerShell, "powershell.exe");
        let output = std::process::Command::new(&shell.path)
            .args(shell.command_args(&command))
            .stdin(Stdio::null())
            .output()
            .unwrap();
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(text.contains("größe 日本"), "{text}");
    }

    #[cfg(windows)]
    #[test]
    fn windows_powershell_cmdlets_work_through_intermediate_process() {
        let Ok(inherited) = std::process::Command::new("pwsh")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "[Console]::Write($env:PSModulePath)",
            ])
            .output()
        else {
            return; // PowerShell 7 is optional locally; release CI runs this from pwsh.
        };
        assert!(inherited.status.success());
        let inherited = String::from_utf8(inherited.stdout).unwrap();
        let shell = DetectedShell::new(ShellKind::PowerShell, "powershell.exe");
        let script = "$ErrorActionPreference = 'Stop'; Get-Acl -LiteralPath $env:TEMP | Out-Null; Write-Output 'acl-ok'";
        let broken = std::process::Command::new(&shell.path)
            .args(shell.command_args(script))
            .env("PSModulePath", &inherited)
            .output()
            .unwrap();
        assert!(
            !broken.status.success(),
            "unisolated PS7 module path should reproduce the cmdlet failure"
        );

        let ctx = test_ctx("windows-powershell-parent");
        let (_, env, _) = shell_state_snapshot(&shell, &ShellState::default(), &ctx);
        let state_file = tempfile::NamedTempFile::new().unwrap().into_temp_path();
        let wrapped = wrap_state_command(shell.kind, script);
        let output = std::process::Command::new(&shell.path)
            .args(shell.command_args(&wrapped))
            .env("PSModulePath", &inherited)
            .envs(&env)
            .env(STATE_FILE_ENV, &state_file)
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("acl-ok"));
        let payload = parse_state_payload(&std::fs::read_to_string(&state_file).unwrap()).unwrap();
        assert_eq!(payload.exit_code, 0);
    }

    #[test]
    fn non_interactive_environment_is_transient_and_platform_aware() {
        let ctx = test_ctx("non-interactive-env-policy");
        let mut state = ShellState::default();
        state.env_vars.insert("CI".to_string(), "0".to_string());
        state.removed_env_vars.insert("TERM".to_string());
        state.removed_env_vars.insert(STATE_FILE_ENV.to_string());
        let (_, env, removed) = shell_state_snapshot(&default_shell(), &state, &ctx);

        for &(key, value) in NON_INTERACTIVE_ENV {
            assert_eq!(env.get(key).map(String::as_str), Some(value), "{key}");
        }
        assert!(
            !removed
                .iter()
                .any(|key| key == "TERM" || key == STATE_FILE_ENV)
        );
        for &(key, value) in NON_INTERACTIVE_ASKPASS_ENV {
            assert_eq!(env.get(key).map(String::as_str), Some(value), "{key}");
        }

        let mut captured = NON_INTERACTIVE_ENV
            .iter()
            .chain(NON_INTERACTIVE_ASKPASS_ENV)
            .map(|&(key, value)| (key.to_string(), value.to_string()))
            .collect::<Vec<_>>();
        captured.push(("MIMIR_SHELL_POLICY_TEST".to_string(), "ready".to_string()));
        let payload =
            ShellStatePayload::new(std::env::temp_dir().display().to_string(), captured, 0);
        let persisted = shell_state_from_payload(&payload, cfg!(windows));
        assert_eq!(
            persisted
                .env_vars
                .get("MIMIR_SHELL_POLICY_TEST")
                .map(String::as_str),
            Some("ready")
        );
        assert!(
            persisted
                .env_vars
                .keys()
                .all(|key| !is_host_owned_env_key(key, cfg!(windows)))
        );
    }

    #[test]
    fn an_unfinished_line_is_shown_only_when_no_finished_one_is() {
        let file = tempfile::NamedTempFile::new().expect("terminal log");
        for (log, shown, consumed) in [
            ("epoch 1\n\r 10%", "epoch 1\n", 8),
            ("\r 10%\r 20%", " 20%", 10),
            ("\r 10%\r 20%\r", " 20%", 10),
            ("....F..", "....F..", 7),
            ("..F", "", 0),
            ("old\rnew\n", "new\n", 8),
            ("\r", "", 0),
            ("", "", 0),
        ] {
            std::fs::write(file.path(), log).expect("write log");
            let read = read_terminal_output(
                file.path(),
                0,
                log.len() as u64,
                false,
                MAX_TERMINAL_READ_BYTES,
            );
            assert_eq!(
                read.expect("running read"),
                (shown.into(), consumed),
                "{log:?}"
            );
        }
    }

    #[test]
    fn crlf_is_a_newline_and_only_a_lone_cr_redraws() {
        assert_eq!(normalize_terminal_output("hi\r\n"), "hi\n");
        assert_eq!(
            normalize_terminal_output("Ran 3 tests\r\n\r\nOK\r\n"),
            "Ran 3 tests\n\nOK\n"
        );
        assert_eq!(normalize_terminal_output("line\r\r\n"), "line\n");
        assert_eq!(
            normalize_terminal_output("10%\r50%\r100%\ndone\n"),
            "100%\ndone\n"
        );
        assert_eq!(
            normalize_terminal_output("build\r\n 10%\r 90%\r\nok\r\n"),
            "build\n 90%\nok\n"
        );
        assert_eq!(
            normalize_terminal_output("\u{1b}[32mpass\u{1b}[0m\r\n"),
            "pass\n"
        );
    }

    #[test]
    fn terminal_reads_respect_utf8_boundaries_and_response_cap() {
        let file = tempfile::NamedTempFile::new().expect("terminal log");
        let mut bytes = vec![b'x'; usize::try_from(MAX_TERMINAL_READ_BYTES).unwrap() - 1];
        bytes.extend_from_slice("🙂".as_bytes());
        std::fs::write(file.path(), &bytes).expect("write utf8 log");
        let (first, consumed) = read_terminal_output(
            file.path(),
            0,
            MAX_TERMINAL_READ_BYTES + 3,
            true,
            MAX_TERMINAL_READ_BYTES,
        )
        .expect("bounded utf8 read");
        assert_eq!(first.len() as u64, MAX_TERMINAL_READ_BYTES - 1);
        assert_eq!(consumed, MAX_TERMINAL_READ_BYTES - 1);
        let (second, consumed) =
            read_terminal_output(file.path(), consumed, 4, true, 4).expect("remaining utf8 read");
        assert_eq!(second, "🙂");
        assert_eq!(consumed, 4);

        std::fs::write(
            file.path(),
            vec![b'a'; usize::try_from(MAX_TERMINAL_READ_BYTES + 3).unwrap()],
        )
        .expect("write capped log");
        let (output, consumed) = read_terminal_output(
            file.path(),
            0,
            MAX_TERMINAL_READ_BYTES + 3,
            true,
            MAX_TERMINAL_READ_BYTES,
        )
        .expect("capped read");
        assert_eq!(output.len() as u64, MAX_TERMINAL_READ_BYTES);
        assert_eq!(consumed, MAX_TERMINAL_READ_BYTES);
    }

    #[tokio::test]
    async fn terminal_log_is_bounded_and_marks_truncation() {
        let file = tempfile::NamedTempFile::new().expect("terminal log");
        let writer = tokio::fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(file.path())
            .await
            .expect("open log");
        let limit = TERMINAL_LOG_TRUNCATION_MARKER.len() as u64 + 8;
        let log = std::sync::Arc::new(tokio::sync::Mutex::new(BoundedTerminalLog {
            file: writer,
            written: 0,
            limit,
            truncated: false,
        }));
        let (mut input, output) = tokio::io::duplex(128);
        let reader = tokio::spawn(read_terminal_stream(
            output,
            log,
            crate::ToolRuntimeState::new().downgrade(),
            1234,
            None,
            ShellOutputStream::Stdout,
        ));
        input
            .write_all(&vec![b'x'; 256])
            .await
            .expect("write output");
        input.shutdown().await.expect("close output");
        reader.await.expect("reader task").expect("reader result");
        let retained = std::fs::read(file.path()).expect("read retained log");
        assert!(retained.ends_with(TERMINAL_LOG_TRUNCATION_MARKER));
        assert!(retained.len() as u64 <= limit);
    }

    #[tokio::test]
    async fn short_command_returns_terminal_state_without_session_retention() {
        let ctx = test_ctx("short-retained-shell");
        let result = ShellTool
            .execute(serde_json::json!({"command": "printf hello"}), &ctx)
            .await;
        assert!(!result.is_error, "{}", result.content);
        assert_eq!(result.content, "Process completed, exit code 0\nhello");
        assert_eq!(
            result.display_content,
            vec![mimir_types::DisplayContent::text(&result.content)]
        );
        assert!(ctx.tool_runtime.retained_terminals().is_empty());
        assert_eq!(result.metadata.as_ref().unwrap()["status"], "completed");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn nonzero_exit_reports_failed_terminal_state() {
        let ctx = test_ctx("failed-retained-shell");
        let result = ShellTool
            .execute(
                serde_json::json!({"command": "printf failure; exit 7"}),
                &ctx,
            )
            .await;
        assert!(result.is_error);
        assert!(result.content.contains("failure"));
        assert_eq!(result.metadata.as_ref().unwrap()["status"], "failed");
        assert_eq!(result.metadata.as_ref().unwrap()["exitCode"], 7);
        assert!(ctx.tool_runtime.retained_terminals().is_empty());
    }

    /// Outlives its termination grace, so a stop stays in progress for a while.
    #[cfg(target_os = "linux")]
    async fn term_ignoring_launch(name: &str) -> (ToolContext, RetainedTerminal) {
        let ctx = test_ctx(name);
        let started = ShellTool
            .execute(
                serde_json::json!({
                    "command": "trap '' TERM; while :; do sleep 0.01; done",
                    "yield_time_ms": 250
                }),
                &ctx,
            )
            .await;
        let session = started.metadata.unwrap()["sessionId"].as_u64().unwrap();
        let terminal = ctx
            .tool_runtime
            .retained_terminal(u32::try_from(session).unwrap())
            .unwrap();
        (ctx, terminal)
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn a_stop_during_another_stop_returns_once_the_launch_has_ended() {
        let (ctx, terminal) = term_ignoring_launch("concurrent-stop").await;
        let runtime = ctx.tool_runtime.clone();
        let launch = terminal.launch_id;
        let first = tokio::spawn(async move {
            runtime
                .stop_retained_terminal(launch, TerminationReason::StoppedByUser)
                .await
                .unwrap()
        });
        terminal.stop.cancelled().await;

        let second = ctx
            .tool_runtime
            .stop_retained_terminal(launch, TerminationReason::StoppedByAgent)
            .await
            .unwrap();
        let stopped = ctx
            .tool_runtime
            .retained_terminal(terminal.session_id)
            .unwrap();
        assert_eq!(second, Some(true));
        assert_eq!(stopped.status, RetainedTerminalStatus::Terminated);
        assert_eq!(
            stopped.termination_reason,
            Some(TerminationReason::StoppedByUser),
            "the first stop's reason is kept"
        );
        assert_eq!(first.await.unwrap(), Some(true));
        assert_eq!(
            ctx.tool_runtime
                .stop_retained_terminal(launch, TerminationReason::StoppedByAgent)
                .await
                .unwrap(),
            Some(false),
            "an ended launch reports it had already ended"
        );
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn a_stop_abandoned_before_the_launch_ended_can_be_retried() {
        let (ctx, terminal) = term_ignoring_launch("abandoned-stop").await;
        let runtime = ctx.tool_runtime.clone();
        let launch = terminal.launch_id;
        let abandoned = tokio::spawn(async move {
            runtime
                .stop_retained_terminal(launch, TerminationReason::StoppedByUser)
                .await
        });
        terminal.stop.cancelled().await;
        abandoned.abort();
        assert!(abandoned.await.unwrap_err().is_cancelled());
        let status = |ctx: &ToolContext| {
            ctx.tool_runtime
                .retained_terminal(terminal.session_id)
                .unwrap()
                .status
        };
        assert_eq!(status(&ctx), RetainedTerminalStatus::Running);

        assert_eq!(
            ctx.tool_runtime
                .stop_retained_terminal(launch, TerminationReason::StoppedByAgent)
                .await
                .unwrap(),
            Some(true)
        );
        assert_eq!(status(&ctx), RetainedTerminalStatus::Terminated);
    }

    #[cfg(unix)]
    #[cfg(unix)]
    #[tokio::test]
    async fn a_subagent_is_told_its_background_command_ends_with_its_task() {
        let main = test_ctx("retained-shell-main-lifetime");
        let mut child = test_ctx("retained-shell-child-lifetime");
        child.tool_runtime = crate::ToolRuntimeState::new().with_child_requests(
            main.tool_runtime.user_requests().clone(),
            "agent-1".into(),
            std::sync::Arc::new(|| 1),
        );
        let run = serde_json::json!({"command": "exec sleep 30", "yield_time_ms": 250});
        for (ctx, told) in [(&main, false), (&child, true)] {
            let started = ShellTool.execute(run.clone(), ctx).await;
            let guidance = started.model_guidance.clone().unwrap_or_default();
            assert!(guidance.contains("- status: running"), "{guidance}");
            assert_eq!(
                guidance.contains(CHILD_TERMINAL_LIFETIME),
                told,
                "{guidance}"
            );
            let session = started.metadata.unwrap()["sessionId"].clone();
            let stopped = ShellTool
                .execute(
                    serde_json::json!({"action": "terminate", "session_id": session}),
                    ctx,
                )
                .await;
            assert!(
                !stopped
                    .model_guidance
                    .unwrap_or_default()
                    .contains(CHILD_TERMINAL_LIFETIME)
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn explicit_server_lifetime_outlives_the_former_cap_until_terminated() {
        let ctx = test_ctx("retained-shell-lifetime");
        let metadata = |result: &ToolResult| {
            result
                .metadata
                .clone()
                .unwrap_or_else(|| panic!("{}", result.content))
        };
        let defaulted = ShellTool
            .execute(
                serde_json::json!({"command": "exec sleep 60", "yield_time_ms": 250}),
                &ctx,
            )
            .await;
        let server = ShellTool
            .execute(
                serde_json::json!({"command": "exec sleep 60", "timeout_seconds": 7200, "yield_time_ms": 250}),
                &ctx,
            )
            .await;
        let (defaulted, server) = (metadata(&defaulted), metadata(&server));
        assert_eq!(defaulted["requestedTimeoutSeconds"], 3600);
        assert_eq!(defaulted["grantedTimeoutSeconds"], 3600.0);
        assert_eq!(server["status"], "running", "{server}");
        assert_eq!(server["requestedTimeoutSeconds"], 7200);
        assert_eq!(server["grantedTimeoutSeconds"], 7200.0);

        tokio::time::advance(Duration::from_mins(100)).await;
        let inspected = ShellTool
            .execute(
                serde_json::json!({"action": "inspect", "session_id": server["sessionId"], "yield_time_ms": 5000}),
                &ctx,
            )
            .await;
        assert_eq!(
            metadata(&inspected)["status"],
            "running",
            "{}",
            inspected.content
        );

        // Process-group cleanup waits on real signals with bounded timers.
        tokio::time::resume();
        let stopped = ShellTool
            .execute(
                serde_json::json!({"action": "terminate", "session_id": server["sessionId"]}),
                &ctx,
            )
            .await;
        assert_eq!(metadata(&stopped)["status"], "terminated");
        assert_eq!(metadata(&stopped)["terminationReason"], "stopped_by_agent");
        ctx.tool_runtime.settle_shell().await;
    }

    #[tokio::test]
    async fn lifetimes_above_the_maximum_are_rejected_before_launch() {
        let ctx = test_ctx("retained-shell-max-lifetime");
        let result = ShellTool
            .execute(
                serde_json::json!({"command": "touch must-not-launch", "timeout_seconds": 86_401}),
                &ctx,
            )
            .await;
        assert!(result.is_error);
        assert!(result.content.contains("86400"), "{}", result.content);
        assert!(ctx.tool_runtime.retained_terminals().is_empty());
    }

    #[cfg(target_os = "linux")]
    fn process_alive(pid_path: &Path) -> bool {
        let pid = std::fs::read_to_string(pid_path).expect("published pid");
        std::fs::read_to_string(format!("/proc/{}/stat", pid.trim())).is_ok_and(|stat| {
            stat.rsplit(") ")
                .next()
                .is_some_and(|rest| !rest.starts_with('Z'))
        })
    }

    #[cfg(target_os = "linux")]
    async fn eventually(mut done: impl FnMut() -> bool, failure: &str) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !done() {
            assert!(Instant::now() < deadline, "{failure}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn cancellation_stops_only_launches_of_the_cancelled_request() {
        let workspace = tempfile::tempdir().unwrap();
        let ctx = test_ctx("request-owned-shells");
        let launch = async |name: &str| {
            let pid_path = workspace.path().join(format!("{name}.pid"));
            let started = ShellTool
                .execute(
                    serde_json::json!({
                        "command": format!("echo $$ > '{}'; exec sleep 60", pid_path.display()),
                        "timeout_seconds": 3600,
                        "yield_time_ms": 250
                    }),
                    &ctx,
                )
                .await;
            assert_eq!(started.metadata.unwrap()["status"], "running");
            eventually(|| pid_path.is_file(), "launch never published its pid").await;
            pid_path
        };
        let runtime = &ctx.tool_runtime;

        runtime.begin_request_shells("completed");
        let retained = launch("retained").await;
        runtime.settle_request_shells("completed", false).await;
        let idle = launch("idle").await;

        runtime.begin_request_shells("cancelled-run");
        let cancelled_run = launch("cancelled-run").await;
        runtime.terminate_request_shells().await;
        eventually(
            || !process_alive(&cancelled_run),
            "run cancellation kept its launch",
        )
        .await;
        runtime.settle_request_shells("cancelled-run", true).await;

        runtime.begin_request_shells("cancelled-later");
        let cancelled_later = launch("cancelled-later").await;
        assert!(process_alive(&cancelled_later));
        runtime.settle_request_shells("cancelled-later", true).await;
        eventually(
            || !process_alive(&cancelled_later),
            "settling a cancelled request kept its launch",
        )
        .await;

        assert!(
            process_alive(&retained),
            "cancellation stopped a retained server"
        );
        assert!(
            process_alive(&idle),
            "cancellation stopped unattributed work"
        );
        ctx.tool_runtime.settle_shell().await;
        assert!(!process_alive(&retained) && !process_alive(&idle));
    }

    // The holder's lifetime is bounded, so the test cannot block even when `setsid` is absent.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn terminate_settles_while_an_escaped_holder_keeps_output_open() {
        struct Holder(PathBuf);
        impl Drop for Holder {
            fn drop(&mut self) {
                if let Some(pid) = std::fs::read_to_string(&self.0)
                    .ok()
                    .and_then(|pid| pid.trim().parse().ok())
                {
                    let _ = nix::sys::signal::kill(
                        nix::unistd::Pid::from_raw(pid),
                        nix::sys::signal::Signal::SIGKILL,
                    );
                }
            }
        }
        let workspace = tempfile::tempdir().unwrap();
        let mut ctx = test_ctx("terminated-escaped-holder");
        ctx.working_dir = workspace.path().to_path_buf();
        let _holder = Holder(workspace.path().join("holder.pid"));
        let started = ShellTool
            .execute(
                serde_json::json!({
                    "command": "(setsid sh -c 'echo $$ > holder.pid; exec sleep 30' &); exec sleep 60",
                    "timeout_seconds": 3600,
                    "yield_time_ms": 500
                }),
                &ctx,
            )
            .await;
        let id = started.metadata.as_ref().unwrap()["sessionId"].clone();
        let stopped = ShellTool
            .execute(
                serde_json::json!({"action": "terminate", "session_id": id}),
                &ctx,
            )
            .await;
        assert_eq!(stopped.metadata.as_ref().unwrap()["status"], "terminated");
        eventually(
            || !ctx.tool_runtime.has_unsettled_shell(),
            "terminate left the supervisor waiting on an escaped output holder",
        )
        .await;
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn cancelling_a_launch_blocked_behind_an_inspection_stops_it() {
        let workspace = tempfile::tempdir().unwrap();
        let pid_path = workspace.path().join("launch.pid");
        let ctx = test_ctx("cancelled-launch-race");
        let launch_ctx = ToolContext {
            cancel_token: tokio_util::sync::CancellationToken::new(),
            ..ctx.clone()
        };
        let cancel = launch_ctx.cancel_token.clone();
        let command = format!("echo $$ > '{}'; exec sleep 60", pid_path.display());
        let launch = tokio::spawn(async move {
            ShellTool
                .execute(
                    serde_json::json!({"command": command, "timeout_seconds": 3600, "yield_time_ms": 250}),
                    &launch_ctx,
                )
                .await
        });
        eventually(
            || !ctx.tool_runtime.retained_terminals().is_empty() && pid_path.is_file(),
            "launch never registered",
        )
        .await;
        let id = ctx.tool_runtime.retained_terminals()[0].session_id;
        let inspect_ctx = ToolContext {
            cancel_token: tokio_util::sync::CancellationToken::new(),
            ..ctx.clone()
        };
        let inspector = tokio::spawn(async move {
            ShellTool
                .execute(
                    serde_json::json!({"action": "inspect", "session_id": id, "yield_time_ms": 5000}),
                    &inspect_ctx,
                )
                .await
        });
        tokio::time::sleep(Duration::from_secs(1)).await;
        cancel.cancel();
        let launched = launch.await.unwrap();
        let metadata = launched.metadata.expect("shell metadata");
        assert_eq!(metadata["status"], "terminated", "{metadata}");
        assert!(!process_alive(&pid_path), "cancelled launch kept running");
        inspector.await.unwrap();
        ctx.tool_runtime.settle_shell().await;
        assert!(!ctx.tool_runtime.has_unsettled_shell());
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn dropping_the_owner_retires_a_retained_server() {
        let workspace = tempfile::tempdir().unwrap();
        let pid_path = workspace.path().join("server.pid");
        let ctx = test_ctx("dropped-owner");
        let started = ShellTool
            .execute(
                serde_json::json!({
                    "command": format!("echo $$ > '{}'; exec sleep 60", pid_path.display()),
                    "timeout_seconds": 3600,
                    "yield_time_ms": 500
                }),
                &ctx,
            )
            .await;
        assert_eq!(started.metadata.as_ref().unwrap()["status"], "running");
        assert!(process_alive(&pid_path));
        drop(ctx);
        eventually(
            || !process_alive(&pid_path),
            "dropping the last owner left its retained server running",
        )
        .await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn explicit_timeout_still_stops_a_yielded_run() {
        let ctx = test_ctx("retained-shell-explicit-timeout");
        let started = ShellTool
            .execute(
                serde_json::json!({"command": "exec sleep 60", "timeout_seconds": 1, "yield_time_ms": 250}),
                &ctx,
            )
            .await;
        let started = started.metadata.expect("shell metadata");
        assert_eq!(started["status"], "running");
        let expired = ShellTool
            .execute(
                serde_json::json!({"action": "inspect", "session_id": started["sessionId"], "yield_time_ms": 30000}),
                &ctx,
            )
            .await;
        let metadata = expired.metadata.expect("shell metadata");
        assert_eq!(metadata["status"], "terminated", "{}", expired.content);
        assert_eq!(metadata["terminationReason"], "timeout");
        assert_eq!(metadata["requestedTimeoutSeconds"], 1);
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[tokio::test]
    async fn a_result_says_that_background_processes_ended_with_the_command() {
        for (command, stopped) in [
            ("nohup sleep 60 > /dev/null 2>&1 & echo started", true),
            ("(sleep 60 &) > /dev/null 2>&1; echo started", true),
            ("sleep 0.1 > /dev/null 2>&1 & wait; echo started", false),
            ("echo 'a & b' && echo started 2>&1", false),
        ] {
            let ctx = test_ctx("background-process");
            let result = ShellTool
                .execute(serde_json::json!({"command": command}), &ctx)
                .await;
            assert!(!result.is_error, "{command}: {}", result.content);
            assert!(result.content.contains("started"), "{}", result.content);
            assert_eq!(
                result.content.contains(STOPPED_BACKGROUND),
                stopped,
                "{command}: {}",
                result.content
            );
        }
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[tokio::test]
    async fn a_background_process_is_gone_when_its_command_has_ended() {
        let ctx = test_ctx("background-process-gone");
        let result = ShellTool
            .execute(
                serde_json::json!({"command": "sleep 60 > /dev/null 2>&1 & echo pid=$!"}),
                &ctx,
            )
            .await;
        let pid = result
            .content
            .split("pid=")
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next()?.parse::<i32>().ok())
            .expect("the command prints the process");
        let pid = nix::unistd::Pid::from_raw(pid);
        for _ in 0..20 {
            // Parallel owner-loss tests can make this test process the Linux subreaper.
            // Reap our adopted child so a zombie cannot look like a running command.
            #[cfg(target_os = "linux")]
            let _ = nix::sys::wait::waitpid(pid, Some(nix::sys::wait::WaitPidFlag::WNOHANG));
            if nix::sys::signal::kill(pid, None) == Err(nix::errno::Errno::ESRCH) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let _ = nix::sys::signal::kill(pid, nix::sys::signal::Signal::SIGKILL);
        panic!("{}", result.content);
    }

    #[test]
    fn only_an_unattended_run_is_offered_keep_running() {
        let plain = ShellTool.contract();
        assert!(plain.schema["properties"][KEEP_RUNNING].is_null());
        assert!(!plain.usage.contains(KEEP_RUNNING));
        let unattended = UnattendedShellTool.contract();
        assert_eq!(unattended.name, plain.name);
        assert!(unattended.schema["properties"][KEEP_RUNNING].is_object());
        assert_eq!(unattended.usage, plain.usage);
        // Every request carries it.
        assert!(
            unattended.schema["properties"][KEEP_RUNNING]
                .to_string()
                .len()
                < 140
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_kept_process_outlives_the_session_and_an_ended_one_is_reported() {
        let ctx = test_ctx("kept-process");
        let started = UnattendedShellTool
            .execute(
                serde_json::json!({
                    "command": "echo ready; exec sleep 60", "keep_running": true, "yield_time_ms": 1000
                }),
                &ctx,
            )
            .await;
        assert!(!started.is_error, "{}", started.content);
        assert!(started.content.contains("ready"), "{}", started.content);
        assert!(ctx.tool_runtime.retained_terminals().is_empty());
        let pid = started
            .content
            .split_whitespace()
            .nth(1)
            .and_then(|pid| pid.parse::<i32>().ok())
            .expect("the result names the process");
        ctx.tool_runtime.terminate_shell_processes().await;
        drop(ctx);
        tokio::time::sleep(Duration::from_millis(300)).await;
        let group = nix::unistd::Pid::from_raw(-pid);
        let alive = nix::sys::signal::kill(group, None).is_ok();
        let _ = nix::sys::signal::kill(group, nix::sys::signal::Signal::SIGKILL);
        assert!(alive, "the process must outlive its session");

        let ctx = test_ctx("kept-process-ended");
        let ended = UnattendedShellTool
            .execute(
                serde_json::json!({"command": "echo no port; exit 3", "keep_running": true}),
                &ctx,
            )
            .await;
        assert!(ended.is_error);
        assert!(
            ended
                .content
                .starts_with("Process ended, exit code 3; nothing was left running.")
                && ended.content.contains("no port"),
            "{}",
            ended.content
        );
    }

    #[test]
    fn output_in_one_long_line_keeps_its_start_and_end() {
        let temp = tempfile::tempdir().unwrap();
        let log = temp.path().join("log");
        let line = "\u{e9}".repeat(25_000);
        for (output, start, end) in [
            (format!("a{line}the end\n"), "a\u{e9}", "the end\n"),
            (
                format!("200 OK\n{line}\nDone\n"),
                "200 OK\n\u{e9}",
                "\u{e9}\nDone\n",
            ),
        ] {
            std::fs::write(&log, &output).unwrap();
            let length = output.len() as u64;
            let (read, consumed) = read_terminal_head_and_tail(&log, 0, length).unwrap();
            assert_eq!(consumed, length);
            assert_eq!(read.full.as_deref(), Some(output.as_str()));
            let shown = FINISHED_OUTPUT_HEAD_BYTES + FINISHED_OUTPUT_TAIL_BYTES;
            assert!(
                (shown - 8..shown + 64).contains(&read.text.len()),
                "{}",
                read.text.len()
            );
            assert!(read.text.starts_with(start) && read.text.ends_with(end));
            assert!(read.text.contains(" bytes omitted ...]\n"));
            assert!(!read.text.contains('\u{fffd}'));
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn completed_large_output_keeps_its_start_and_end() {
        let ctx = test_ctx("large-completed-output");
        let result = ShellTool
            .execute(
                serde_json::json!({
                    "command": "seq 1 20000",
                    "yield_time_ms": 30_000
                }),
                &ctx,
            )
            .await;
        assert!(!result.is_error, "{}", result.content);
        let metadata = result.metadata.as_ref().unwrap();
        assert_eq!(metadata["status"], "completed");
        assert_eq!(metadata["hasUnreadOutput"], false);
        assert!(metadata["sessionId"].is_null());
        assert!(ctx.tool_runtime.retained_terminals().is_empty());
        let content = &result.content;
        assert!(
            content.starts_with("Process completed, exit code 0\n1\n2\n"),
            "{content}"
        );
        assert!(content.ends_with("\n19999\n20000\n"), "{content}");
        assert!(content.contains(" lines omitted ...]"), "{content}");
        assert!(!content.contains("Narrow"), "{content}");
        let whole = (1..=20_000).fold(String::new(), |all, line| format!("{all}{line}\n"));
        assert_eq!(result.full_output.as_deref(), Some(whole.as_str()));
        let total = FINISHED_OUTPUT_HEAD_BYTES + FINISHED_OUTPUT_TAIL_BYTES;
        assert!(content.len() < total + 512, "{}", content.len());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn retained_inspection_drains_without_a_model_cursor() {
        let ctx = test_ctx("draining-retained-shell");
        let started = ShellTool
            .execute(
                serde_json::json!({
                    "command": "printf 'first\\n'; sleep 1; printf second",
                    "yield_time_ms": 250
                }),
                &ctx,
            )
            .await;
        assert!(!started.is_error, "{}", started.content);
        let session_id = u32::try_from(
            started.metadata.as_ref().unwrap()["sessionId"]
                .as_u64()
                .expect("numeric session"),
        )
        .expect("value is within the supported range");
        assert!((1_000..100_000).contains(&session_id));
        assert!(started.content.contains("first"));

        let mut finished = ShellTool
            .execute(
                serde_json::json!({"action": "inspect", "session_id": session_id}),
                &ctx,
            )
            .await;
        let mut inspected_output = finished.content.clone();
        while finished.metadata.as_ref().unwrap()["status"] == "running" {
            finished = ShellTool
                .execute(
                    serde_json::json!({"action": "inspect", "session_id": session_id}),
                    &ctx,
                )
                .await;
            inspected_output.push_str(&finished.content);
        }
        assert!(!finished.is_error, "{}", finished.content);
        assert!(inspected_output.contains("second"));
        assert!(!inspected_output.contains("first"));
        assert_eq!(finished.metadata.as_ref().unwrap()["status"], "completed");
        assert!(ctx.tool_runtime.retained_terminal(session_id).is_some());
        let repeated = ShellTool
            .execute(
                serde_json::json!({"action": "inspect", "session_id": session_id}),
                &ctx,
            )
            .await;
        assert_eq!(repeated.metadata.as_ref().unwrap()["status"], "completed");
        assert!(repeated.content.contains("completed with no new output"));
        assert_eq!(
            repeated.display_content,
            vec![mimir_types::DisplayContent::text(&repeated.content)]
        );
        assert!(
            repeated
                .content
                .contains(&format!("session ID {session_id}"))
        );
        assert!(repeated.content.contains("exit code 0"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn retained_process_outlives_the_launch_run_token() {
        let ctx = test_ctx("retained-after-run-cancel");
        let started = ShellTool
            .execute(
                serde_json::json!({
                    "command": "sleep 1; printf 'survived\\n'",
                    "yield_time_ms": 250
                }),
                &ctx,
            )
            .await;
        let session_id = u32::try_from(
            started.metadata.as_ref().unwrap()["sessionId"]
                .as_u64()
                .expect("numeric session"),
        )
        .expect("value is within the supported range");
        assert_eq!(started.metadata.as_ref().unwrap()["status"], "running");

        ctx.cancel_token.cancel();
        let mut inspected = String::new();
        loop {
            let result = ShellTool
                .execute(
                    serde_json::json!({"action": "inspect", "session_id": session_id}),
                    &ctx,
                )
                .await;
            inspected.push_str(&result.content);
            if result.metadata.as_ref().unwrap()["status"] != "running" {
                assert_eq!(result.metadata.as_ref().unwrap()["status"], "completed");
                break;
            }
        }
        assert!(inspected.contains("survived"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn inspect_collects_output_for_the_full_wait_window() {
        let ctx = test_ctx("full-window-long-poll");
        let started = ShellTool
            .execute(
                serde_json::json!({
                    "command": "sleep 1; printf 'tick\n'; sleep 5; printf 'finished\n'",
                    "yield_time_ms": 250
                }),
                &ctx,
            )
            .await;
        let session_id = u32::try_from(
            started.metadata.as_ref().unwrap()["sessionId"]
                .as_u64()
                .expect("numeric session"),
        )
        .expect("value is within the supported range");

        let before = Instant::now();
        let waiting = ShellTool
            .execute(
                serde_json::json!({
                    "action": "inspect",
                    "session_id": session_id,
                    "yield_time_ms": 5_000
                }),
                &ctx,
            )
            .await;
        assert!(before.elapsed() >= Duration::from_millis(4_500));
        assert_eq!(waiting.metadata.as_ref().unwrap()["status"], "running");

        let wait_metadata = waiting.metadata.as_ref().unwrap();
        assert_eq!(wait_metadata["requestedYieldTimeMs"], 5_000);
        assert_eq!(wait_metadata["effectiveYieldTimeMs"], 5_000);
        assert_eq!(wait_metadata["waitOutcome"], "wait_expired");
        assert!(waiting.content.contains("tick"));

        let completed = ShellTool
            .execute(
                serde_json::json!({
                    "action": "inspect",
                    "session_id": session_id,
                    "yield_time_ms": 5_000
                }),
                &ctx,
            )
            .await;
        assert_eq!(completed.metadata.as_ref().unwrap()["status"], "completed");

        assert_eq!(
            completed.metadata.as_ref().unwrap()["waitOutcome"],
            "process_exited"
        );
        assert!(completed.content.contains("finished"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_running_progress_bar_shows_its_newest_state() {
        let ctx = test_ctx("running-bar");
        let running = ShellTool
            .execute(
                serde_json::json!({
                    "command": "i=0; while [ $i -lt 1000 ]; do i=$((i+1)); printf '\\rstep %d %090d' $i 0; done; sleep 30",
                    "yield_time_ms": 5_000
                }),
                &ctx,
            )
            .await;
        let metadata = running.metadata.as_ref().unwrap();
        assert_eq!(metadata["status"], "running");
        assert_eq!(metadata["outputEmpty"], false);
        assert!(
            running.content.contains("step 1000 "),
            "{}",
            running.content
        );
        assert_eq!(running.content.matches("step").count(), 1);
        let session = &metadata["sessionId"];
        let ended = ShellTool
            .execute(
                serde_json::json!({"action": "terminate", "session_id": session}),
                &ctx,
            )
            .await;
        assert!(!ended.content.contains("step"), "{}", ended.content);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn timeout_preserves_partial_output_and_reports_terminal_state() {
        let ctx = test_ctx("retained-timeout-output");
        let result = ShellTool
            .execute(
                serde_json::json!({
                    "command": "printf 'before-timeout\\n'; sleep 30",
                    "timeout_seconds": 1,
                    "yield_time_ms": 1500
                }),
                &ctx,
            )
            .await;
        assert!(result.is_error);
        assert!(result.content.contains("before-timeout"));
        assert_eq!(result.metadata.as_ref().unwrap()["status"], "terminated");
        assert_eq!(result.metadata.as_ref().unwrap()["timedOut"], true);
        assert!(ctx.tool_runtime.retained_terminals().is_empty());
    }
    #[cfg(unix)]
    #[tokio::test]
    async fn inherited_output_pipes_cannot_outlive_the_total_timeout() {
        let ctx = test_ctx("inherited-output-timeout");
        let before = Instant::now();
        let result = ShellTool
            .execute(
                serde_json::json!({
                    "command": "sleep 30 & printf 'leader-finished\\n'",
                    "timeout_seconds": 1,
                    "yield_time_ms": 2_000
                }),
                &ctx,
            )
            .await;
        assert!(before.elapsed() < Duration::from_secs(4));
        assert!(result.is_error);
        assert!(result.content.contains("leader-finished"));
        assert_eq!(result.metadata.as_ref().unwrap()["status"], "terminated");
        assert_eq!(result.metadata.as_ref().unwrap()["timedOut"], true);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn native_shell_uses_canonical_cwd_environment_and_state_persistence() {
        let workspace = tempfile::tempdir().expect("workspace");
        let destination = workspace.path().join("nested");
        std::fs::create_dir(&destination).expect("nested directory");
        let destination = destination
            .canonicalize()
            .expect("canonical nested directory");
        let mut ctx = test_ctx("native-shell-state");
        ctx.working_dir = workspace.path().to_path_buf();
        let first = ShellTool
            .execute(
                serde_json::json!({
                    "command": "cd nested; export MIMIR_NATIVE_ENV=ready; unset HOME"
                }),
                &ctx,
            )
            .await;
        assert!(!first.is_error, "{}", first.content);
        assert_eq!(
            ctx.tool_runtime.shell_state_snapshot().cwd.as_deref(),
            Some(destination.as_path())
        );
        assert!(
            ctx.tool_runtime
                .shell_state_snapshot()
                .removed_env_vars
                .contains("HOME")
        );

        let second = ShellTool.execute(serde_json::json!({
            "command": "printf '%s\\n' \"$MIMIR_NATIVE_ENV\"; pwd; printf 'home=%s\\n' \"${HOME-unset}\"; unset MIMIR_NATIVE_ENV"
        }), &ctx).await;
        assert!(!second.is_error, "{}", second.content);
        assert!(second.content.contains("ready"));
        assert!(second.content.contains(&destination.display().to_string()));
        assert!(second.content.contains("home=unset"));
        assert!(
            !ctx.tool_runtime
                .shell_state_snapshot()
                .env_vars
                .contains_key("MIMIR_NATIVE_ENV")
        );

        let third = ShellTool
            .execute(
                serde_json::json!({
                    "command": "printf 'custom=%s\\n' \"${MIMIR_NATIVE_ENV-unset}\""
                }),
                &ctx,
            )
            .await;
        assert!(!third.is_error, "{}", third.content);
        assert!(third.content.contains("custom=unset"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn retained_inspection_honors_active_cancellation() {
        let ctx = test_ctx("cancel-retained-inspection");
        let started = ShellTool
            .execute(
                serde_json::json!({"command": "sleep 30", "yield_time_ms": 250}),
                &ctx,
            )
            .await;
        let session_id = u32::try_from(
            started.metadata.as_ref().unwrap()["sessionId"]
                .as_u64()
                .expect("numeric session"),
        )
        .expect("u32 session");
        let inspect_ctx = ctx.clone();
        let cancel = inspect_ctx.cancel_token.clone();
        let inspection = tokio::spawn(async move {
            ShellTool
                .execute(
                    serde_json::json!({
                        "action": "inspect",
                        "session_id": session_id,
                        "yield_time_ms": 300_000
                    }),
                    &inspect_ctx,
                )
                .await
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        cancel.cancel();
        let result = tokio::time::timeout(Duration::from_secs(1), inspection)
            .await
            .expect("inspection should cancel promptly")
            .expect("inspection task");
        assert_eq!(result.metadata.as_ref().unwrap()["status"], "running");

        assert_eq!(
            result.metadata.as_ref().unwrap()["waitOutcome"],
            "cancelled"
        );

        let terminated = ShellTool
            .execute(
                serde_json::json!({"action": "terminate", "session_id": session_id}),
                &ctx,
            )
            .await;
        assert_eq!(
            terminated.metadata.as_ref().unwrap()["status"],
            "terminated"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn concurrent_inspectors_return_when_process_exits() {
        let ctx = test_ctx("concurrent-inspection-exit");
        let started = ShellTool
            .execute(
                serde_json::json!({"command": "sleep 1", "yield_time_ms": 250}),
                &ctx,
            )
            .await;
        let session_id = u32::try_from(
            started.metadata.as_ref().unwrap()["sessionId"]
                .as_u64()
                .expect("numeric session"),
        )
        .expect("value is within the supported range");

        let first_ctx = ctx.clone();
        let first = tokio::spawn(async move {
            ShellTool
                .execute(
                    serde_json::json!({
                        "action": "inspect",
                        "session_id": session_id,
                        "yield_time_ms": 300_000
                    }),
                    &first_ctx,
                )
                .await
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let second_ctx = ctx.clone();
        let second = tokio::spawn(async move {
            ShellTool
                .execute(
                    serde_json::json!({
                        "action": "inspect",
                        "session_id": session_id,
                        "yield_time_ms": 300_000
                    }),
                    &second_ctx,
                )
                .await
        });

        for inspection in [first, second] {
            let result = tokio::time::timeout(Duration::from_secs(3), inspection)
                .await
                .expect("inspection should return on process exit")
                .expect("inspection task");
            assert_eq!(result.metadata.as_ref().unwrap()["status"], "completed");
            assert_eq!(
                result.metadata.as_ref().unwrap()["waitOutcome"],
                "process_exited"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn inspection_cancellation_includes_drain_lock_wait() {
        let ctx = test_ctx("cancel-drain-lock-wait");
        let started = ShellTool
            .execute(
                serde_json::json!({"command": "sleep 30", "yield_time_ms": 250}),
                &ctx,
            )
            .await;
        let session_id = u32::try_from(
            started.metadata.as_ref().unwrap()["sessionId"]
                .as_u64()
                .expect("numeric session"),
        )
        .expect("value is within the supported range");
        let drain_lock = ctx
            .tool_runtime
            .retained_terminal(session_id)
            .expect("retained terminal")
            .drain_lock;
        let _held = drain_lock.lock().await;

        let inspect_ctx = ctx.clone();
        let cancel = inspect_ctx.cancel_token.clone();
        let inspection = tokio::spawn(async move {
            ShellTool
                .execute(
                    serde_json::json!({
                        "action": "inspect",
                        "session_id": session_id,
                        "yield_time_ms": 300_000
                    }),
                    &inspect_ctx,
                )
                .await
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        cancel.cancel();
        let result = tokio::time::timeout(Duration::from_secs(1), inspection)
            .await
            .expect("lock wait should cancel promptly")
            .expect("inspection task");
        assert_eq!(result.metadata.as_ref().unwrap()["status"], "running");
        assert_eq!(
            result.metadata.as_ref().unwrap()["waitOutcome"],
            "cancelled"
        );
        ctx.tool_runtime.terminate_shell_processes().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_look_typed_as_a_command_and_a_wait_given_as_a_lifetime_both_count() {
        let ctx = test_ctx("typed-session-command");
        let run = async |input: serde_json::Value| ShellTool.execute(input, &ctx).await;
        let started =
            run(serde_json::json!({"command": "exec sleep 60", "yield_time_ms": 250})).await;
        let id = started.metadata.as_ref().unwrap()["sessionId"].clone();
        for look in [
            serde_json::json!({"command": format!("inspect {id}"), "yield_time_ms": 5000}),
            serde_json::json!({"command": "inspect", "session_id": id, "yield_time_ms": 5000}),
            serde_json::json!({"action": "inspect", "session_id": id, "timeout_seconds": 5}),
        ] {
            let seen = run(look.clone()).await.metadata.unwrap();
            assert_eq!(seen["sessionId"], id, "{look}");
            assert_eq!(seen["requestedYieldTimeMs"], 5000, "{look}");
        }
        let unknown = run(serde_json::json!({"command": "inspect 999999"})).await;
        assert_eq!(unknown.metadata.unwrap()["exitCode"], 127);
        let ended = run(serde_json::json!({"command": format!("terminate {id}")})).await;
        assert_eq!(ended.metadata.unwrap()["status"], "terminated");
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn a_command_is_the_first_to_end_when_memory_runs_out() {
        let ctx = test_ctx("memory-mark");
        let input = serde_json::json!({"command": "cat /proc/self/oom_score_adj"});
        let result = ShellTool.execute(input, &ctx).await;
        assert!(result.content.contains("\n1000\n"), "{}", result.content);
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn powershell_writes_the_last_table_and_no_byte_order_mark() {
        let ctx = test_ctx("powershell-output");
        for (command, exit_code, wanted) in [
            ("pwd", 0, "Path"),
            (
                "[pscustomobject]@{fruit='apple'; count=7}; 'end'",
                0,
                "apple",
            ),
            (
                "[pscustomobject]@{fruit='apple'}; nosuchprogram",
                1,
                "apple",
            ),
            (
                "[pscustomobject]@{fruit='apple'}; cmd /c exit 3",
                3,
                "apple",
            ),
            ("'pear' | findstr /b pear", 0, "pear"),
        ] {
            let result = ShellTool
                .execute(serde_json::json!({"command": command}), &ctx)
                .await;
            assert_eq!(
                result.metadata.as_ref().unwrap()["exitCode"],
                exit_code,
                "{}",
                result.content
            );
            assert!(result.content.contains(wanted), "{}", result.content);
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn terminate_reports_authoritative_terminal_state() {
        let ctx = test_ctx("terminate-retained-shell");
        let started = ShellTool
            .execute(
                serde_json::json!({"command": "sleep 30", "yield_time_ms": 250}),
                &ctx,
            )
            .await;
        let session_id = u32::try_from(
            started.metadata.as_ref().unwrap()["sessionId"]
                .as_u64()
                .unwrap(),
        )
        .expect("value is within the supported range");
        let result = ShellTool
            .execute(
                serde_json::json!({"action": "terminate", "session_id": session_id}),
                &ctx,
            )
            .await;
        assert!(result.is_error);
        assert_eq!(result.metadata.as_ref().unwrap()["status"], "terminated");
    }
}
