use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
};

use mimir_plugin_sdk::{
    CallContext, Capability, Commands, Plugin, ShellLaunch, ToolPreExecution,
    exports::human_command_handler::{CommandOutcome, CommandRequest},
    has, json,
    raw::{
        agent_handlers, agent_interception, agent_types as ai, host_paths, human_commands,
        plugin_state::{self, StateScope},
        process, session_control,
    },
    wit_bindgen::StreamResult,
    wit_stream,
};
use serde::{Deserialize, Serialize};
use studio::{Decision, Studio};

mod studio;

const MCP: &str = "mcp";
const MCP_DENY_REASON: &str = "Studio did not allow this MCP tool to run.";
const SHELL: &str = "shell";
const PERMISSIONS: &str = "permissions";
const EDIT_TOOLS: [&str; 2] = ["edit_file", "write_file"];
const EDIT_REASON: &str = "Ask before edits is on.";
const GIT_REASON: &str =
    "This is one of Git's own files. It can start programs, and Changes doesn't show it.";
const DENY_REASON: &str = "Studio did not allow this command to run.";
const SANDBOX_REASON: &str = "It runs in Studio's sandbox.";
const DIRECT_REASON: &str = "It runs directly on this computer.";
const LEFT_REASON: &str =
    "It runs directly on this computer, and the terminal is in a folder outside the project.";
const UNREADABLE: &str =
    "This conversation's saved permissions could not be read, so the defaults are in use.";
const UNSAVED: &str =
    "These permissions could not be saved, so they last only until this conversation is reopened.";

#[derive(Copy, Clone, Default, PartialEq, Eq, Debug, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Mode {
    Ask,
    #[default]
    Auto,
    Off,
    Full,
}

impl Mode {
    fn argument(self) -> String {
        match serde_json::to_value(self) {
            Ok(serde_json::Value::String(name)) => name,
            _ => unreachable!("a mode serializes as its name"),
        }
    }
}

#[derive(Copy, Clone, Default, PartialEq, Eq, Debug, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Edits {
    Ask,
    #[default]
    Allow,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Change {
    terminal: Option<Mode>,
    edits: Option<Edits>,
    allow_edits_until_goal_ends: Option<bool>,
}

impl Change {
    fn parse(tail: &str, can_run: bool) -> Result<Self, String> {
        let change: Self =
            serde_json::from_str(tail).map_err(|e| format!("Invalid permissions change: {e}"))?;
        if !can_run && change.terminal.is_some() {
            return Err(
                "Studio does not run commands for this session. File approvals are still available."
                    .into(),
            );
        }
        Ok(change)
    }
}

/// Only a successful check admits a run. A failed check cannot be approved.
#[derive(Debug, PartialEq, Eq)]
enum Verdict {
    Run,
    Ask,
    Deny,
}

fn verdict(mode: Mode, check: Option<i32>) -> Verdict {
    match (mode, check) {
        (_, Some(0)) => Verdict::Run,
        (Mode::Ask | Mode::Auto, Some(10)) => Verdict::Ask,
        _ => Verdict::Deny,
    }
}

/// The part of the native `mcp` input that names a call to one of Studio's servers.
#[derive(Deserialize, Serialize)]
struct McpInput {
    #[serde(skip_serializing)]
    action: String,
    server: String,
    tool: String,
    arguments: Option<serde_json::Map<String, serde_json::Value>>,
}

impl McpInput {
    fn studio_call(mut self) -> Option<Self> {
        self.server = self.server.strip_prefix("studio-")?.into();
        (self.action == "call_tool").then_some(self)
    }
}

struct Runner {
    python: String,
    script: String,
}

impl Runner {
    fn from_host(python: &str, script: &str) -> Option<Self> {
        Some(Self {
            python: std::env::var(python).ok()?,
            script: std::env::var(script).ok()?,
        })
    }

    /// The runner's exit code for a request, `None` when it exited without one
    /// or could not be started, and the start of what it wrote to stderr.
    async fn check(
        &self,
        context: &CallContext,
        request: String,
        arguments: &[String],
    ) -> (Option<i32>, String) {
        let Some(working_directory) = std::env::current_dir()
            .ok()
            .and_then(|cwd| host_paths::to_host(cwd.to_str()?).ok())
        else {
            return (None, String::new());
        };
        let (mut input, reader) = wit_stream::new();
        let running = process::start(
            context,
            &process::StartOptions {
                program: self.python.clone(),
                arguments: [&["-I".into(), self.script.clone()], arguments].concat(),
                working_directory: Some(working_directory),
                environment: Vec::new(),
            },
            Some(reader),
        );
        let Ok(running) = running else {
            return (None, String::new());
        };
        let (unsent, _, stderr, status, stdin_status) = futures::join!(
            async {
                let remaining = input.write_all(request.into_bytes()).await;
                drop(input);
                remaining
            },
            drain(running.stdout, 0),
            drain(running.stderr, 1024),
            async { running.completion.await },
            async { running.stdin_completion.await }
        );
        let stderr = String::from_utf8_lossy(&stderr).trim().to_owned();
        if !unsent.is_empty() || stdin_status.is_err() {
            return (None, stderr);
        }
        (status.ok().and_then(|status| status.code), stderr)
    }
}
/// Reads `output` to its end and keeps its first `limit` bytes.
async fn drain(mut output: process::Output, limit: usize) -> Vec<u8> {
    let mut kept = Vec::new();
    loop {
        let (state, chunk) = output.data.read(Vec::with_capacity(1024)).await;
        let room = limit - kept.len();
        kept.extend_from_slice(&chunk[..chunk.len().min(room)]);
        if matches!(state, StreamResult::Dropped) {
            return kept;
        }
    }
}

/// `reason`, followed by what Studio's check printed, if anything.
fn with_check_output(reason: &str, said: &str) -> String {
    if said.is_empty() {
        reason.into()
    } else {
        format!("{reason} Studio's check said: {said}")
    }
}

/// The part of the native `shell` input this plugin reads.
#[derive(Deserialize)]
struct ShellInput {
    action: Option<String>,
    #[serde(default)]
    command: String,
}

impl ShellInput {
    /// The command of a run. `inspect` and `terminate` start nothing.
    fn run(self) -> Option<String> {
        matches!(self.action.as_deref(), None | Some("run")).then_some(self.command)
    }
}

/// Whether an edit names a file in a `.git` folder. The edit tools refuse a link that leads there.
fn edits_git_folder(input: &ai::ToolPreExecution) -> bool {
    #[derive(Deserialize)]
    struct Edit {
        path: String,
    }
    json::from_wire::<Edit>(input.input.clone()).is_ok_and(|edit| {
        edit.path
            .split(['/', '\\'])
            .any(|name| name.eq_ignore_ascii_case(".git"))
    })
}

/// Starts commands inside Studio's sandbox, on computers that have one.
struct Sandbox {
    python: String,
    script: String,
}

impl Sandbox {
    fn from_host() -> Option<Self> {
        Some(Self {
            python: std::env::var("UNSLOTH_CODING_SANDBOX_PYTHON").ok()?,
            script: std::env::var("UNSLOTH_CODING_SANDBOX_RUNNER").ok()?,
        })
    }

    /// Wraps a launch in `python -I SCRIPT MODE SESSION ROOT`, followed by the
    /// shell's own argv.
    fn launcher(&self, mode: Mode, session: ai::Mode, root: String) -> ai::ShellLauncher {
        let session = match session {
            ai::Mode::Build => "build",
            ai::Mode::Plan => "plan",
        };
        ai::ShellLauncher {
            program: self.python.clone(),
            arguments: vec![
                "-I".into(),
                self.script.clone(),
                mode.argument(),
                session.into(),
                root,
            ],
        }
    }
}

/// The conversation's folder, as Studio and the shell name it.
fn project() -> Result<String, String> {
    let root = std::env::current_dir().map_err(|e| e.to_string())?;
    host_paths::to_host(root.to_str().ok_or("Project path must be UTF-8")?)
}

/// Whether the shell, which remembers its last `cd`, is still in the project.
fn is_inside(folder: &str, project: &str) -> bool {
    // On Windows `\` separates names and their case doesn't matter. Elsewhere both are part of a name.
    let windows = !project.starts_with('/');
    let names = |path: &str| {
        let path = path
            .strip_prefix(r"\\?\UNC")
            .or_else(|| path.strip_prefix(r"\\?\"))
            .unwrap_or(path);
        path.split(|c| c == '/' || windows && c == '\\')
            .filter(|name| !name.is_empty())
            .map(|name| {
                if windows {
                    name.to_lowercase()
                } else {
                    name.into()
                }
            })
            .collect::<Vec<_>>()
    };
    names(folder).starts_with(&names(project))
}

/// What the user chose for this session. Stored under the session's ID in the
/// plugin's global state, so it survives a Mimir restart.
#[derive(Clone, Default, PartialEq, Eq, Debug, Deserialize, Serialize)]
struct Settings {
    terminal: Mode,
    edits: Edits,
    /// The goal whose end revokes the user's "allow edits until the goal ends".
    edit_grant: Option<String>,
}

/// Where a session's settings are saved.
struct Saved {
    key: Vec<u8>,
    save: fn(&[u8], &Settings) -> Result<(), String>,
}

/// One checked call that may launch once.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Admission {
    call: String,
    command: String,
    mode: Mode,
    sandbox: bool,
    /// The person was asked, so the launch means they agreed.
    asked: bool,
}

#[derive(Default)]
struct Permissions {
    settings: RefCell<Settings>,
    // A check can finish after a switch away from its mode and back again.
    terminal_revision: Cell<u64>,
    // Declined and cancelled calls never launch. Bound these one-use admissions.
    admissions: RefCell<VecDeque<Admission>>,
    /// The last command without a sandbox started outside the project.
    left_project: Cell<bool>,
    saved: Option<Saved>,
    /// A sentence for the person, shown once with the next permissions reply.
    notice: Cell<Option<&'static str>>,
}

impl Permissions {
    /// Restores a session's settings from its stored entry. An entry that cannot
    /// be read or parsed leaves the defaults, and the person is told.
    fn restore(saved: Option<Saved>, stored: Result<Option<Vec<u8>>, String>) -> Self {
        let restored = match stored {
            Ok(None) => Ok(Settings::default()),
            Ok(Some(value)) => serde_json::from_slice(&value).map_err(|e| e.to_string()),
            Err(error) => Err(error),
        };
        let (settings, notice) = match restored {
            Ok(settings) => (settings, None),
            Err(error) => {
                eprintln!("Could not restore the Studio permissions: {error}");
                (Settings::default(), Some(UNREADABLE))
            }
        };
        Self {
            settings: RefCell::new(settings),
            terminal_revision: Cell::default(),
            admissions: RefCell::default(),
            left_project: Cell::default(),
            saved,
            notice: Cell::new(notice),
        }
    }

    fn mode(&self) -> Mode {
        self.settings.borrow().terminal
    }

    /// Applies `next` at once, then saves it so a restart restores it. A failed
    /// save keeps `next` in force and tells the person.
    fn apply(&self, next: Settings) {
        let previous = self.settings.replace(next.clone());
        if previous == next {
            return;
        }
        if previous.terminal != next.terminal {
            self.terminal_revision
                .set(self.terminal_revision.get().wrapping_add(1));
            self.admissions.borrow_mut().clear();
        }
        if let Some(saved) = &self.saved
            && let Err(error) = (saved.save)(&saved.key, &next)
        {
            eprintln!("Could not save the Studio permissions: {error}");
            self.notice.set(Some(UNSAVED));
        }
    }

    fn admit(
        &self,
        call: String,
        command: String,
        sandbox: bool,
        asked: bool,
        revision: u64,
    ) -> bool {
        if self.terminal_revision.get() != revision {
            return false;
        }
        let mode = self.mode();
        let mut admissions = self.admissions.borrow_mut();
        admissions.retain(|admitted| admitted.call != call);
        if admissions.len() == 64 {
            admissions.pop_front();
        }
        admissions.push_back(Admission {
            call,
            command,
            mode,
            sandbox,
            asked,
        });
        true
    }

    fn take(&self, call: &str, command: &str) -> Option<Admission> {
        let mut admissions = self.admissions.borrow_mut();
        let index = admissions
            .iter()
            .position(|admitted| admitted.call == call)?;
        let admitted = admissions.remove(index)?;
        (admitted.command == command && admitted.mode == self.mode()).then_some(admitted)
    }

    /// Studio judged a command it let through as one that starts in the project.
    fn check_folder(
        &self,
        admitted: &Admission,
        folder: &str,
        project: &str,
    ) -> Result<(), String> {
        let left = !is_inside(folder, project);
        self.left_project.set(left);
        if left && !admitted.asked {
            let folder = folder.strip_prefix(r"\\?\").unwrap_or(folder);
            return Err(format!(
                "The terminal is in {folder}, outside the project, so this command needs the user's approval. Run it again to ask."
            ));
        }
        Ok(())
    }

    fn change(&self, change: Change, active_goal: Option<String>) {
        let mut next = self.settings.borrow().clone();
        if let Some(mode) = change.terminal {
            next.terminal = mode;
        }
        if let Some(edits) = change.edits {
            next.edits = edits;
            next.edit_grant = None;
        }
        if change.allow_edits_until_goal_ends.is_some() {
            next.edit_grant = active_goal;
        }
        self.apply(next);
    }

    fn expire_edit_grant(&self, active_goal: Option<&str>) {
        let mut next = self.settings.borrow().clone();
        if next.edit_grant.as_deref() != active_goal {
            next.edit_grant = None;
        }
        self.apply(next);
    }

    fn review_edit(&self, input: ai::ToolPreExecution) -> ai::ToolPreExecutionOutcome {
        let settings = self.settings.borrow();
        let allowed = settings.edits == Edits::Allow || settings.edit_grant.is_some();
        // Under Full access a command can write there unasked too.
        let git = settings.terminal != Mode::Full && edits_git_folder(&input);
        if allowed && !git {
            return ai::ToolPreExecutionOutcome::Continue(input);
        }
        ai::ToolPreExecutionOutcome::Ask(ai::ToolPreExecutionDecision {
            value: input,
            reason: if git { GIT_REASON } else { EDIT_REASON }.into(),
        })
    }

    fn display(&self) -> String {
        let settings = self.settings.borrow();
        let mut reply = serde_json::json!({
            "terminal": settings.terminal,
            "edits": settings.edits,
            "allow_edits_until_goal_ends": settings.edit_grant.is_some(),
        });
        if let Some(notice) = self.notice.take() {
            reply["notice"] = notice.into();
        }
        reply.to_string()
    }
}

/// How to bring a session's stored entry, at `current` revision, to `settings`.
/// Only sessions with a choice of their own keep an entry.
#[derive(Debug, PartialEq, Eq)]
enum Write {
    Keep,
    Delete(u64),
    Put(Option<u64>),
}

fn write_for(current: Option<u64>, settings: &Settings) -> Write {
    match current {
        Some(revision) if *settings == Settings::default() => Write::Delete(revision),
        None if *settings == Settings::default() => Write::Keep,
        _ => Write::Put(current),
    }
}

fn store(key: &[u8], settings: &Settings) -> Result<(), String> {
    let current = plugin_state::get(StateScope::Global, key)
        .map_err(|error| format!("{error:?}"))?
        .map(|entry| entry.revision);
    match write_for(current, settings) {
        Write::Keep => Ok(()),
        Write::Delete(revision) => plugin_state::delete(StateScope::Global, key, revision),
        Write::Put(expected) => plugin_state::put(
            StateScope::Global,
            key,
            expected,
            &serde_json::to_vec(settings).expect("settings serialize"),
        )
        .map(drop),
    }
    .map_err(|error| format!("{error:?}"))
}

struct Terminal {
    mcp: Option<Runner>,
    studio: Option<Studio>,
    sandbox: Option<Sandbox>,
    permissions: Permissions,
    _command: Option<human_commands::Registration>,
}

impl Plugin for Terminal {
    async fn activate(context: &CallContext) -> Result<Self, String> {
        let intercepts = has(Capability::AgentRuntime);
        if intercepts {
            for (id, point) in [
                ("approve-studio-shell", ai::Point::ToolPreExecution),
                ("launch-studio-shell", ai::Point::ShellLaunch),
            ] {
                agent_interception::register(
                    agent_handlers::AgentInterceptor::new(id),
                    point,
                    ai::Placement::Normal,
                )?;
            }
        }
        // Only the interceptors above can fail activation: without them Mimir
        // would start shell commands directly, outside the sandbox.
        // File approvals are independent of whether the host offers a terminal.
        let command = if intercepts && has(Capability::HumanCommands) {
            human_commands::add(&human_commands::Descriptor {
                name: PERMISSIONS.into(),
                description: "Show or choose this conversation's Studio permissions".into(),
                argument: human_commands::Argument::Optional("JSON permissions change".into()),
                availability: human_commands::Availability::Any,
                aliases: Vec::new(),
                order: 0,
            })
            .inspect_err(|error| eprintln!("Could not add the permissions command: {error}"))
            .ok()
        } else {
            None
        };
        let session = context
            .snapshot()
            .inspect_err(|error| eprintln!("Could not identify the Studio session: {error}"))
            .ok()
            .and_then(|operation| operation.session_id);
        let saved = session.map(|id| Saved {
            key: format!("permissions/{id}").into_bytes(),
            save: store,
        });
        let stored = match &saved {
            Some(saved) => plugin_state::get(StateScope::Global, &saved.key)
                .map(|entry| entry.map(|entry| entry.value))
                .map_err(|error| format!("{error:?}")),
            None => Ok(None),
        };
        Ok(Self {
            mcp: Runner::from_host("UNSLOTH_CODING_MCP_PYTHON", "UNSLOTH_CODING_MCP_CHECK"),
            studio: Studio::from_host(),
            sandbox: Sandbox::from_host(),
            permissions: Permissions::restore(saved, stored),
            _command: command,
        })
    }
}

impl Terminal {
    async fn refresh_edit_grant(&self, context: &CallContext) -> Result<(), String> {
        if self.permissions.settings.borrow().edit_grant.is_some() {
            let goal = active_goal(context).await?;
            self.permissions.expire_edit_grant(goal.as_deref());
        }
        Ok(())
    }
}

impl Commands for Terminal {
    async fn command(
        &self,
        context: &CallContext,
        request: CommandRequest,
    ) -> Result<CommandOutcome, String> {
        if !request.tail.trim().is_empty() {
            let change = Change::parse(&request.tail, self.studio.is_some())?;
            let goal = match change.allow_edits_until_goal_ends {
                Some(true) => Some(active_goal(context).await?.ok_or(
                    "Edits can be allowed until the goal ends only while a goal is active.",
                )?),
                _ => None,
            };
            self.permissions.change(change, goal);
        }
        self.refresh_edit_grant(context).await?;
        Ok(CommandOutcome::Display(self.permissions.display()))
    }
}

async fn active_goal(context: &CallContext) -> Result<Option<String>, String> {
    let Some(session) = session_control::current(context)
        .map_err(|e| format!("Could not resolve the Studio session: {e:?}"))?
    else {
        return Ok(None);
    };
    let state = session
        .state(context)
        .await
        .map_err(|e| format!("Could not read the Studio session: {e:?}"))?;
    Ok(state
        .goal
        .filter(|goal| goal.phase == session_control::GoalPhase::Active)
        .map(|goal| goal.id))
}

impl Terminal {
    /// Admits a native shell run under the current terminal mode, asking first
    /// when Studio says so.
    async fn review_shell(&self, input: ai::ToolPreExecution) -> ai::ToolPreExecutionOutcome {
        let Some(command) = json::from_wire(input.input.clone())
            .ok()
            .and_then(ShellInput::run)
        else {
            return ai::ToolPreExecutionOutcome::Continue(input);
        };
        let mode = self.permissions.mode();
        let revision = self.permissions.terminal_revision.get();
        // Native Plan mode may ask even in Off or Full. Refuse here, before any
        // approval, but leave inspect/terminate alone.
        let checked = match (&self.studio, project()) {
            (Some(studio), Ok(cwd)) => studio.check(&mode.argument(), &command, &cwd).await,
            (None, _) => Err("Studio does not run commands for this session.".into()),
            (_, Err(error)) => Err(error),
        };
        let answer = match checked {
            Ok(answer) if answer.decision != Decision::Refuse => answer,
            refused => {
                let said = refused.map_or_else(Some, |answer| answer.reason);
                return ai::ToolPreExecutionOutcome::Deny(ai::ToolPreExecutionDecision {
                    value: input,
                    reason: said.map_or_else(
                        || DENY_REASON.into(),
                        |said| format!("{DENY_REASON} {said}"),
                    ),
                });
            }
        };
        // Studio's check knows the project, not where an approved `cd` left the shell.
        let left = !answer.sandbox && mode != Mode::Full && self.permissions.left_project.get();
        let asks = left || answer.decision == Decision::Ask;
        if !self.permissions.admit(
            input.tool_call_id.clone(),
            command,
            answer.sandbox,
            asks,
            revision,
        ) {
            return ai::ToolPreExecutionOutcome::Deny(ai::ToolPreExecutionDecision {
                value: input,
                reason: "Terminal permissions changed during the check. Run the command again."
                    .into(),
            });
        }
        if !asks {
            return ai::ToolPreExecutionOutcome::Continue(input);
        }
        ai::ToolPreExecutionOutcome::Ask(ai::ToolPreExecutionDecision {
            value: input,
            reason: if answer.sandbox {
                SANDBOX_REASON
            } else if left {
                LEFT_REASON
            } else {
                DIRECT_REASON
            }
            .into(),
        })
    }
}

/// Whether nothing may change until the user approves a plan. Unknown counts as yes.
async fn planning(context: &CallContext) -> bool {
    let Ok(Some(session)) = session_control::current(context) else {
        return true;
    };
    session.state(context).await.map_or(true, |state| {
        let configuration = state.running_configuration.unwrap_or(state.configuration);
        configuration.mode == session_control::Mode::Plan
    })
}

impl Terminal {
    /// Applies Studio's saved Allow, Ask and Off choices to a call of one of its MCP servers.
    async fn review_mcp(
        &self,
        context: &CallContext,
        input: ai::ToolPreExecution,
    ) -> ai::ToolPreExecutionOutcome {
        let Some(call) = json::from_wire(input.input.clone())
            .ok()
            .and_then(McpInput::studio_call)
        else {
            return ai::ToolPreExecutionOutcome::Continue(input);
        };
        let mode = self.permissions.mode();
        let mut arguments = vec![mode.argument()];
        if planning(context).await {
            arguments.push("plan".into());
        }
        let request = serde_json::to_string(&call).expect("a call serializes");
        let (check, said) = match &self.mcp {
            Some(runner) => runner.check(context, request, &arguments).await,
            None => (None, String::new()),
        };
        mcp_outcome(verdict(mode, check), &said, input)
    }
}

fn mcp_outcome(
    verdict: Verdict,
    said: &str,
    value: ai::ToolPreExecution,
) -> ai::ToolPreExecutionOutcome {
    match verdict {
        Verdict::Run => ai::ToolPreExecutionOutcome::Continue(value),
        Verdict::Ask => ai::ToolPreExecutionOutcome::Ask(ai::ToolPreExecutionDecision {
            value,
            reason: said.into(),
        }),
        Verdict::Deny => ai::ToolPreExecutionOutcome::Deny(ai::ToolPreExecutionDecision {
            value,
            reason: with_check_output(MCP_DENY_REASON, said),
        }),
    }
}
impl ToolPreExecution for Terminal {
    async fn intercept_tool_pre_execution(
        &self,
        context: &CallContext,
        _: &str,
        input: ai::ToolPreExecution,
    ) -> Result<ai::ToolPreExecutionOutcome, String> {
        if EDIT_TOOLS.contains(&input.tool_name.as_str()) {
            self.refresh_edit_grant(context).await?;
            return Ok(self.permissions.review_edit(input));
        }
        if input.tool_name == MCP {
            return Ok(self.review_mcp(context, input).await);
        }
        if input.tool_name == SHELL {
            return Ok(self.review_shell(input).await);
        }
        Ok(ai::ToolPreExecutionOutcome::Continue(input))
    }
}

impl ShellLaunch for Terminal {
    async fn intercept_shell_launch(
        &self,
        _: &CallContext,
        _: &str,
        launch: ai::ShellLaunch,
    ) -> Result<Option<ai::ShellLauncher>, String> {
        let admitted = self
            .permissions
            .take(&launch.tool_call_id, &launch.command)
            .ok_or("Studio did not admit this exact command for this call, or its terminal permissions changed. Run it again.")?;
        // Plan keeps the project read-only, even under Full access.
        let unconfined = admitted.mode == Mode::Full && matches!(launch.mode, ai::Mode::Build);
        if !admitted.sandbox || unconfined {
            if admitted.mode != Mode::Full {
                self.permissions
                    .check_folder(&admitted, &launch.working_directory, &project()?)?;
            }
            return Ok(None);
        }
        let sandbox = self
            .sandbox
            .as_ref()
            .ok_or("Studio's sandbox is unavailable, so this command cannot run.")?;
        Ok(Some(sandbox.launcher(
            admitted.mode,
            launch.mode,
            project()?,
        )))
    }
}

mimir_plugin_sdk::export!(Terminal, commands, tool_pre_execution, shell_launch);

#[cfg(test)]
mod tests {
    use super::*;

    fn change(json: serde_json::Value) -> Change {
        serde_json::from_value(json).unwrap()
    }

    #[test]
    fn file_permissions_work_without_enabling_a_terminal() {
        let permissions = Permissions::default();
        permissions.change(Change::parse(r#"{"edits":"ask"}"#, false).unwrap(), None);
        let reply: serde_json::Value = serde_json::from_str(&permissions.display()).unwrap();
        assert_eq!(reply["edits"], "ask");
        assert!(Change::parse(r#"{"terminal":"full"}"#, false).is_err());
        assert!(Change::parse(r#"{"terminal":"ask","edits":"allow"}"#, false).is_err());
        assert!(Change::parse(r#"{"terminal":"full"}"#, true).is_ok());
        assert!(Change::parse(r#"{"allow_edits_until_goal_ends":true}"#, false).is_ok());
    }

    #[test]
    fn mode_changes_and_admissions_are_scoped_to_one_activation() {
        let first = Permissions::default();
        let second = Permissions::default();
        assert!(first.admit(
            "1".into(),
            "ls".into(),
            true,
            false,
            first.terminal_revision.get()
        ));
        first.change(change(serde_json::json!({"terminal":"full"})), None);
        assert_eq!(first.take("1", "ls"), None);
        assert_eq!(second.mode(), Mode::Auto);
        assert!(first.admit(
            "2".into(),
            "pwd".into(),
            true,
            false,
            first.terminal_revision.get()
        ));
        assert_eq!(second.take("2", "pwd"), None);
        assert_eq!(first.take("2", "pwd").unwrap().mode, Mode::Full);
        assert_eq!(first.take("2", "pwd"), None);
    }

    #[test]
    fn a_terminal_switch_retires_in_flight_checks_even_if_the_mode_is_restored() {
        let permissions = Permissions::default();
        let pending = permissions.terminal_revision.get();
        permissions.change(change(serde_json::json!({"terminal":"ask"})), None);
        permissions.change(change(serde_json::json!({"terminal":"auto"})), None);
        assert!(!permissions.admit("1".into(), "ls".into(), true, false, pending));
        assert_eq!(permissions.take("1", "ls"), None);

        let next = permissions.terminal_revision.get();
        permissions.change(change(serde_json::json!({"edits":"ask"})), None);
        assert!(permissions.admit("2".into(), "pwd".into(), true, false, next));
        assert_eq!(permissions.take("2", "pwd").unwrap().mode, Mode::Auto);
    }

    #[test]
    fn a_command_asks_while_the_shell_is_outside_the_project() {
        let permissions = Permissions::default();
        let admitted = |asked| Admission {
            call: "1".into(),
            command: "ls".into(),
            mode: Mode::Auto,
            sandbox: false,
            asked,
        };
        let check = |asked, folder| permissions.check_folder(&admitted(asked), folder, "/work/app");
        assert!(check(false, "/work/app/src").is_ok());
        assert!(!permissions.left_project.get());
        // The approved `cd ../private` ran before this one, which nobody was asked about.
        assert!(
            check(false, "/work/private")
                .unwrap_err()
                .contains("/work/private")
        );
        assert!(permissions.left_project.get(), "running it again asks");
        assert!(check(true, "/work/private").is_ok());
        assert!(check(true, "/work/app").is_ok());
        assert!(!permissions.left_project.get());
    }

    #[test]
    fn folders_are_compared_by_whole_names() {
        assert!(is_inside("/work/app", "/work/app/"));
        assert!(!is_inside("/work/app-old", "/work/app"));
        assert!(!is_inside("/work/App", "/work/app"));
        assert!(!is_inside(r"/work/app\private", "/work/app"));
        assert!(is_inside(r"/work/a\b/src", r"/work/a\b"));
        assert!(is_inside(r"C:\Work\app\src", r"\\?\c:\work\App"));
        assert!(is_inside(r"\\?\UNC\pc\share\app", r"\\pc\share\app"));
        assert!(!is_inside(r"C:\work\private", r"C:\work\app"));
        assert!(!is_inside(r"D:\work\app", r"C:\work\app"));
    }

    fn edit(tool_name: &str) -> ai::ToolPreExecution {
        ai::ToolPreExecution {
            tool_call_id: "call".into(),
            tool_name: tool_name.into(),
            input: json::encode(
                serde_json::json!({"path":"src/download.py","old_string":"a","new_string":"b"}),
            ),
            context: vec!["kept".into()],
            turn: 3,
            message_count: 9,
        }
    }

    fn wire(value: &ai::ToolPreExecution) -> serde_json::Value {
        serde_json::to_value(value).unwrap()
    }

    #[test]
    fn edits_pass_through_untouched_unless_ask_before_edits_is_on() {
        let permissions = Permissions::default();
        for tool in EDIT_TOOLS {
            match permissions.review_edit(edit(tool)) {
                ai::ToolPreExecutionOutcome::Continue(value) => {
                    assert_eq!(wire(&value), wire(&edit(tool)));
                }
                _ => panic!("{tool} was intercepted with edits allowed"),
            }
        }
        permissions.change(change(serde_json::json!({"edits":"ask"})), None);
        for tool in EDIT_TOOLS {
            match permissions.review_edit(edit(tool)) {
                ai::ToolPreExecutionOutcome::Ask(decision) => {
                    assert_eq!(wire(&decision.value), wire(&edit(tool)));
                    assert_eq!(decision.reason, EDIT_REASON);
                }
                _ => panic!("{tool} was not held for approval"),
            }
        }
        assert_eq!(
            permissions.display(),
            r#"{"allow_edits_until_goal_ends":false,"edits":"ask","terminal":"auto"}"#
        );
    }

    #[test]
    fn an_edit_in_the_git_folder_asks_unless_full_access_is_on() {
        let permissions = Permissions::default();
        let edit = |path: &str| ai::ToolPreExecution {
            input: json::encode(serde_json::json!({"path": path, "content": "x"})),
            ..edit("write_file")
        };
        let asks = |path| match permissions.review_edit(edit(path)) {
            ai::ToolPreExecutionOutcome::Ask(decision) => {
                assert_eq!(decision.reason, GIT_REASON);
                true
            }
            _ => false,
        };
        for path in [
            ".git/config",
            "./vendor/lib/.GIT/hooks/pre-commit",
            "/work/app/.git/config",
            r"C:\work\app\.git\config",
        ] {
            assert!(asks(path), "{path}");
        }
        for path in [
            ".gitignore",
            ".github/workflows/ci.yml",
            "a.git/x",
            "src/git.rs",
        ] {
            assert!(!asks(path), "{path}");
        }
        permissions.change(
            change(serde_json::json!({"allow_edits_until_goal_ends":true})),
            Some("goal-1".into()),
        );
        assert!(asks(".git/config"), "a goal's grant covers project files");
        permissions.change(change(serde_json::json!({"terminal":"full"})), None);
        assert!(!asks(".git/config"));
    }

    #[test]
    fn an_edit_grant_lasts_until_its_goal_is_no_longer_active() {
        let permissions = Permissions::default();
        let grant = || change(serde_json::json!({"allow_edits_until_goal_ends":true}));
        permissions.change(change(serde_json::json!({"edits":"ask"})), None);
        permissions.change(grant(), Some("goal-1".into()));
        permissions.expire_edit_grant(Some("goal-1"));
        assert!(matches!(
            permissions.review_edit(edit("edit_file")),
            ai::ToolPreExecutionOutcome::Continue(_)
        ));
        permissions.expire_edit_grant(None);
        assert!(matches!(
            permissions.review_edit(edit("write_file")),
            ai::ToolPreExecutionOutcome::Ask(_)
        ));

        permissions.change(grant(), Some("goal-1".into()));
        permissions.expire_edit_grant(Some("goal-2"));
        assert!(
            permissions
                .display()
                .contains(r#""allow_edits_until_goal_ends":false"#),
            "a new goal does not inherit the grant"
        );
        permissions.change(grant(), Some("goal-2".into()));
        permissions.change(change(serde_json::json!({"edits":"ask"})), None);
        assert!(
            permissions
                .display()
                .contains(r#""allow_edits_until_goal_ends":false"#),
            "choosing a setting ends the grant"
        );
    }

    #[test]
    fn only_a_native_shell_run_needs_an_admission() {
        let run = |input: serde_json::Value| {
            json::from_wire::<ShellInput>(json::encode(input))
                .unwrap()
                .run()
        };
        assert_eq!(run(serde_json::json!({"command":"ls"})), Some("ls".into()));
        assert_eq!(
            run(serde_json::json!({"action":"run","command":"pnpm dev","timeout_seconds":600})),
            Some("pnpm dev".into())
        );
        assert_eq!(
            run(serde_json::json!({"action":"inspect","session_id":4})),
            None
        );
        assert_eq!(
            run(serde_json::json!({"action":"terminate","session_id":4})),
            None
        );
    }

    #[test]
    fn changing_the_checked_command_consumes_its_admission() {
        let permissions = Permissions::default();
        assert!(permissions.admit(
            "1".into(),
            "ls".into(),
            true,
            false,
            permissions.terminal_revision.get()
        ));
        assert_eq!(permissions.take("1", "pwd"), None);
        assert_eq!(permissions.take("1", "ls"), None);
    }

    #[test]
    fn launches_name_the_mode_the_session_mode_and_the_checkout() {
        let sandbox = Sandbox {
            python: "/studio/python".into(),
            script: "/studio/runner.py".into(),
        };
        for (mode, session, expected) in [
            (Mode::Auto, ai::Mode::Build, ["auto", "build"]),
            (Mode::Full, ai::Mode::Plan, ["full", "plan"]),
        ] {
            let launcher = sandbox.launcher(mode, session, "/work/project".into());
            assert_eq!(launcher.program, "/studio/python");
            assert_eq!(
                launcher.arguments,
                [
                    "-I",
                    "/studio/runner.py",
                    expected[0],
                    expected[1],
                    "/work/project"
                ]
            );
        }
    }

    fn display(permissions: &Permissions) -> serde_json::Value {
        serde_json::from_str(&permissions.display()).unwrap()
    }

    #[test]
    fn restoring_keeps_a_choice_and_says_once_when_it_cannot() {
        let chosen = serde_json::to_vec(&Settings {
            terminal: Mode::Ask,
            edits: Edits::Ask,
            edit_grant: None,
        })
        .unwrap();
        assert_eq!(Permissions::restore(None, Ok(None)).mode(), Mode::Auto);
        let restored = Permissions::restore(None, Ok(Some(chosen)));
        assert_eq!(
            display(&restored),
            serde_json::json!({"terminal":"ask","edits":"ask","allow_edits_until_goal_ends":false})
        );
        for stored in [Ok(Some(b"{".to_vec())), Err("storage is offline".into())] {
            let restored = Permissions::restore(None, stored);
            assert_eq!(display(&restored)["notice"], UNREADABLE);
            assert_eq!(
                display(&restored),
                serde_json::json!({"terminal":"auto","edits":"allow","allow_edits_until_goal_ends":false}),
                "the defaults stay in use and the notice is shown once"
            );
        }
    }

    #[test]
    fn a_failed_save_still_tightens_the_permissions() {
        let permissions = Permissions::restore(
            Some(Saved {
                key: b"permissions/session".to_vec(),
                save: |_, _| Err("storage is offline".into()),
            }),
            Ok(None),
        );
        assert!(permissions.admit(
            "1".into(),
            "ls".into(),
            true,
            false,
            permissions.terminal_revision.get()
        ));
        permissions.change(change(serde_json::json!({"terminal":"ask"})), None);
        assert_eq!(permissions.mode(), Mode::Ask);
        assert_eq!(permissions.take("1", "ls"), None);
        assert_eq!(display(&permissions)["notice"], UNSAVED);
        assert_eq!(display(&permissions).get("notice"), None);
    }

    #[test]
    fn only_a_choice_of_its_own_keeps_a_stored_entry() {
        let chosen = Settings {
            terminal: Mode::Full,
            ..Settings::default()
        };
        assert_eq!(write_for(None, &Settings::default()), Write::Keep);
        assert_eq!(write_for(Some(3), &Settings::default()), Write::Delete(3));
        assert_eq!(write_for(None, &chosen), Write::Put(None));
        assert_eq!(write_for(Some(3), &chosen), Write::Put(Some(3)));
    }

    #[test]
    fn the_terminal_mode_and_the_check_decide_each_run() {
        use Verdict::{Ask, Deny, Run};
        for (mode, outcomes) in [
            (Mode::Ask, [Run, Ask, Deny, Deny]),
            (Mode::Auto, [Run, Ask, Deny, Deny]),
            (Mode::Off, [Run, Deny, Deny, Deny]),
            (Mode::Full, [Run, Deny, Deny, Deny]),
        ] {
            for (check, outcome) in [Some(0), Some(10), Some(125), None]
                .into_iter()
                .zip(outcomes)
            {
                assert_eq!(
                    verdict(mode, check),
                    outcome,
                    "{mode:?} with check {check:?}"
                );
            }
        }
    }

    #[test]
    fn only_calls_to_studio_mcp_servers_are_checked() {
        let call = |input: serde_json::Value| {
            json::from_wire::<McpInput>(json::encode(input))
                .ok()
                .and_then(McpInput::studio_call)
                .map(|call| serde_json::to_value(call).unwrap())
        };
        let input = serde_json::json!({
            "action":"call_tool","server":"studio-4f2a","tool":"delete_note","arguments":{"name":"a"}
        });
        assert_eq!(
            call(input.clone()),
            Some(serde_json::json!({
                "server":"4f2a","tool":"delete_note","arguments":{"name":"a"}
            }))
        );
        for (field, value) in [("action", "describe_tool"), ("server", "github")] {
            let mut other = input.clone();
            other[field] = value.into();
            assert_eq!(call(other), None);
        }
    }

    #[test]
    fn an_mcp_call_runs_asks_or_is_refused_as_studio_decided() {
        let input = || edit(MCP);
        let decide =
            |check| mcp_outcome(verdict(Mode::Auto, check), "delete_note on Notes", input());
        assert!(matches!(
            decide(Some(0)),
            ai::ToolPreExecutionOutcome::Continue(_)
        ));
        match decide(Some(10)) {
            ai::ToolPreExecutionOutcome::Ask(asked) => {
                assert_eq!(asked.reason, "delete_note on Notes");
                assert_eq!(wire(&asked.value), wire(&input()));
            }
            _ => panic!("the call was not held for approval"),
        }
        for failed in [Some(125), None] {
            assert!(matches!(
                decide(failed),
                ai::ToolPreExecutionOutcome::Deny(_)
            ));
        }
    }
}
