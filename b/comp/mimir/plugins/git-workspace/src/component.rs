use crate::GitOutput;
use mimir_plugin_sdk::{
    CallContext, Commands, Plugin,
    exports::human_command_handler::{CommandOutcome, CommandRequest},
    raw::{host_paths, human_commands, process},
    wit_bindgen::StreamResult,
};

#[derive(Clone, Copy)]
pub(crate) struct Git<'a>(&'a CallContext);

async fn drain(mut output: process::Output, limit: usize) -> Result<(Vec<u8>, bool), String> {
    let mut bytes = Vec::new();
    let mut truncated = false;
    loop {
        let (status, chunk) = output.data.read(Vec::with_capacity(8192)).await;
        let keep = chunk.len().min(limit - bytes.len());
        bytes.extend_from_slice(&chunk[..keep]);
        truncated |= keep < chunk.len();
        if matches!(status, StreamResult::Dropped) {
            break;
        }
    }
    output
        .completion
        .await
        .map_err(|e| format!("Git output failed: {e:?}"))?;
    Ok((bytes, truncated))
}

impl Git<'_> {
    pub(crate) async fn exec(
        self,
        program: &str,
        cwd: &str,
        args: &[&str],
        limit: usize,
        env: &[(&str, &str)],
    ) -> Result<GitOutput, String> {
        let proc = process::start(
            self.0,
            &process::StartOptions {
                program: program.into(),
                arguments: args.iter().map(|arg| (*arg).to_owned()).collect(),
                working_directory: Some(cwd.into()),
                environment: [("GIT_TERMINAL_PROMPT", "0"), ("GH_PROMPT_DISABLED", "1")]
                    .into_iter()
                    .chain(env.iter().copied())
                    .map(|(name, value)| process::EnvironmentVariable {
                        name: name.into(),
                        value: value.into(),
                    })
                    .collect(),
            },
            None,
        )
        .map_err(|e| format!("Could not start {program}: {e:?}"))?;
        let (stdout, stderr, status) = futures::join!(
            drain(proc.stdout, limit),
            drain(proc.stderr, limit),
            async { proc.completion.await }
        );
        proc.stdin_completion
            .await
            .map_err(|e| format!("Git input failed: {e:?}"))?;
        let (stdout, out_truncated) = stdout?;
        let (stderr, err_truncated) = stderr?;
        let code = status
            .map_err(|e| format!("Git process failed: {e:?}"))?
            .code
            .unwrap_or(-1);
        Ok(GitOutput {
            code,
            stdout,
            stderr,
            truncated: out_truncated || err_truncated,
        })
    }
}

struct WorkspaceCommand {
    _registration: human_commands::Registration,
}

impl Plugin for WorkspaceCommand {
    async fn activate(_: &CallContext) -> Result<Self, String> {
        let registration = human_commands::add(&human_commands::Descriptor {
            name: "git-workspace".into(),
            description: "Inspect this checkout, prepare a worktree, or review changes".into(),
            aliases: Vec::new(),
            argument: human_commands::Argument::Optional("JSON request".into()),
            availability: human_commands::Availability::Any,
            order: 0,
        })?;
        Ok(Self {
            _registration: registration,
        })
    }
}

impl Commands for WorkspaceCommand {
    async fn command(
        &self,
        context: &CallContext,
        command: CommandRequest,
    ) -> Result<CommandOutcome, String> {
        let directory = std::env::current_dir().map_err(|e| e.to_string())?;
        let cwd = host_paths::to_host(directory.to_str().ok_or("Workspace path must be UTF-8")?)?;
        let response = crate::command(Git(context), &cwd, &command.tail).await?;
        Ok(CommandOutcome::Display(response))
    }
}
mimir_plugin_sdk::export!(WorkspaceCommand, commands);
