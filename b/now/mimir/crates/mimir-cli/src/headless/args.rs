// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{ffi::OsString, path::PathBuf};

use color_eyre::eyre::{Result, eyre};
use mimir_agent::SessionMode;

fn string_arg(arg: OsString) -> Result<String> {
    arg.into_string()
        .map_err(|_| eyre!("arguments must be valid UTF-8"))
}
pub(super) const USAGE: &str = "\
Usage:
  mimir [--approve|--no-approve] [-c|--continue | -r|--resume [ID|SEARCH]]
  mimir run [--approve|--no-approve] [--mode build|plan] [--output text|json|jsonl]
            [--trace-dir <path>] [--run-timeout-seconds <positive>] [PROMPT|-]
  mimir plugin new|dev|install|check|list|remove|run|logs   (mimir plugin --help)
  mimir plugin-state purge --scope project|global <plugin-id>
  mimir --version

  mimir              open the terminal interface in this folder
  -c, --continue     reopen the newest session saved in this folder
  -r, --resume       reopen a session by ID from any folder, or open the session
                     picker, searching for SEARCH
  mimir run          answer one prompt and exit; `-` reads the prompt from stdin.
                     Exit code 0 when the run finished, 1 when it failed
  --mode plan        plan without changing files
  --approve, --no-approve
                     use or ignore the settings, hooks and MCP servers of this
                     folder. This is about the folder, not about tool calls

Local models:
  Start llama-server, Unsloth Studio or another OpenAI-compatible server, open
  `mimir`, type /model and choose \"+ Local server or custom\". The address usually
  ends in /v1; a key is needed only if the server asks for one.

Settings (folder ~/.mimir/agent, or MIMIR_CODING_AGENT_DIR):
  settings.json      \"runtime\": {\"approveChanges\": true} asks before every file
                     change and shell command
  models.json        per model: \"limit\": {\"context\": 32768} when the server does not
                     tell its window, \"reasoning\": true with \"reasoningOptions\":
                     [{\"type\": \"toggle\"}] for /effort off and on
";

const HELP: &str = "`mimir --help` lists the commands and options.";

pub(super) const PLUGIN_USAGE: &str = "\
Usage:
  mimir plugin new <directory> [--sdk <path>]
  mimir plugin dev <directory> [--locked]
  mimir plugin install <directory|https://…tgz|npm:name[@exact]> [--sha256 <digest>]
  mimir plugin check <directory>
  mimir plugin list [--json]
  mimir plugin remove <plugin-id>
  mimir plugin run <plugin-id>
  mimir plugin logs [-f] <plugin-id>
  mimir plugin-state purge --scope project|global <plugin-id>
";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Command {
    Tui {
        project_trust_override: Option<bool>,
        resume: Option<ResumeRequest>,
    },
    Help,
    PluginHelp,

    Version,

    Run(RunArgs),
    PluginStatePurge(PluginStatePurgeArgs),
    PluginInstall {
        source: String,
        sha256: Option<String>,
    },
    PluginCheck(PathBuf),
    PluginList {
        json: bool,
    },
    PluginRemove(String),
    PluginRun(String),
    PluginLogs {
        id: String,
        follow: bool,
    },
    PluginNew {
        directory: PathBuf,
        sdk: Option<PathBuf>,
    },
    PluginDev {
        directory: PathBuf,
        locked: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ResumeRequest {
    /// `--continue`: the newest session saved in the working folder.
    Latest,
    Pick(Option<String>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PluginStatePurgeArgs {
    pub(crate) plugin_id: String,
    pub(crate) scope: mimir_plugin::StateScope,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RunArgs {
    pub(super) prompt: PromptSource,
    pub(super) mode: SessionMode,
    pub(super) project_trust_override: Option<bool>,
    pub(super) output: OutputFormat,
    pub(super) trace_dir: Option<PathBuf>,
    pub(super) run_timeout_seconds: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum PromptSource {
    Text(String),
    Stdin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OutputFormat {
    Text,
    Json,
    Jsonl,
}

fn parse_tui_args(args: impl IntoIterator<Item = String>) -> Result<Command> {
    let mut args = args.into_iter().peekable();
    let mut project_trust_override = None;
    let mut resume = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--approve" | "--no-approve" if project_trust_override.is_none() => {
                project_trust_override = Some(arg == "--approve");
            }
            "-c" | "--continue" if resume.is_none() => resume = Some(ResumeRequest::Latest),
            "-r" | "--resume" if resume.is_none() => {
                let value = args.next_if(|value| !value.starts_with('-'));
                resume = Some(ResumeRequest::Pick(value));
            }
            "--approve" | "--no-approve" | "-c" | "--continue" | "-r" | "--resume" => {
                return Err(eyre!("{arg} conflicts with an earlier option\n\n{HELP}"));
            }
            _ => return Err(eyre!("unexpected argument: {arg}\n\n{HELP}")),
        }
    }
    Ok(Command::Tui {
        project_trust_override,
        resume,
    })
}

pub(super) fn parse_args<I, S>(args: I) -> Result<Command>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let mut args = args
        .into_iter()
        .map(|arg| string_arg(arg.into()))
        .collect::<Result<Vec<_>>>()?
        .into_iter();
    let _binary = args.next();
    let Some(command) = args.next() else {
        return Ok(Command::Tui {
            project_trust_override: None,
            resume: None,
        });
    };

    match command.as_str() {
        "-h" | "--help" => Ok(Command::Help),

        "-V" | "--version" => reject_extra_args(args, &command, Command::Version),
        "--approve" | "--no-approve" | "-c" | "--continue" | "-r" | "--resume" => {
            parse_tui_args(std::iter::once(command).chain(args))
        }
        "run" => {
            let args = args.collect::<Vec<_>>();
            parse_run_args(&args)
        }
        "plugin" => {
            let args: Vec<_> = args.collect();
            match args.as_slice() {
                [help] if matches!(help.as_str(), "-h" | "--help") => Ok(Command::PluginHelp),
                [command, help]
                    if matches!(help.as_str(), "-h" | "--help")
                        && matches!(
                            command.as_str(),
                            "install"
                                | "check"
                                | "list"
                                | "remove"
                                | "logs"
                                | "new"
                                | "dev"
                                | "run"
                        ) =>
                {
                    Ok(Command::PluginHelp)
                }
                [command, source] if command == "install" => Ok(Command::PluginInstall {
                    source: source.clone(),
                    sha256: None,
                }),
                [command, source, flag, digest] if command == "install" && flag == "--sha256" => {
                    Ok(Command::PluginInstall {
                        source: source.clone(),
                        sha256: Some(digest.clone()),
                    })
                }
                [command, directory] if command == "check" => {
                    Ok(Command::PluginCheck(directory.into()))
                }
                [command] if command == "list" => Ok(Command::PluginList { json: false }),
                [command, flag] if command == "list" && flag == "--json" => {
                    Ok(Command::PluginList { json: true })
                }
                [command, id] if command == "remove" => Ok(Command::PluginRemove(id.clone())),
                [command, id] if command == "run" => Ok(Command::PluginRun(id.clone())),
                [command, args @ ..] if command == "new" => parse_plugin_new_args(args),
                [command, args @ ..] if command == "dev" => parse_plugin_dev_args(args),
                [command, id] if command == "logs" => Ok(Command::PluginLogs {
                    id: id.clone(),
                    follow: false,
                }),
                [command, flag, id] | [command, id, flag]
                    if command == "logs" && matches!(flag.as_str(), "-f" | "--follow") =>
                {
                    Ok(Command::PluginLogs {
                        id: id.clone(),
                        follow: true,
                    })
                }
                _ => Err(eyre!(
                    "expected plugin new, dev, install, check, list, remove, logs, or run\n\n{PLUGIN_USAGE}"
                )),
            }
        }
        "plugin-state" => {
            let args = args.collect::<Vec<_>>();
            parse_plugin_state_args(&args)
        }

        _ => Err(eyre!("unknown command: {command}\n\n{HELP}")),
    }
}
fn parse_plugin_new_args(args: &[String]) -> Result<Command> {
    let (directory, sdk) = match args {
        [directory] => (directory, None),
        [directory, flag, sdk] if flag == "--sdk" => (directory, Some(sdk)),
        [flag, sdk, directory] if flag == "--sdk" => (directory, Some(sdk)),
        _ => {
            return Err(eyre!(
                "expected plugin new <directory> [--sdk <path>]\n\n{PLUGIN_USAGE}"
            ));
        }
    };
    if directory.starts_with('-') || sdk.is_some_and(|path| path.starts_with('-')) {
        return Err(eyre!(
            "expected plugin new <directory> [--sdk <path>]\n\n{PLUGIN_USAGE}"
        ));
    }
    Ok(Command::PluginNew {
        directory: directory.into(),
        sdk: sdk.map(PathBuf::from),
    })
}

fn parse_plugin_dev_args(args: &[String]) -> Result<Command> {
    let (directory, locked) = match args {
        [directory] => (directory, false),
        [directory, flag] if flag == "--locked" => (directory, true),
        [flag, directory] if flag == "--locked" => (directory, true),
        _ => {
            return Err(eyre!(
                "expected plugin dev <directory> [--locked]\n\n{PLUGIN_USAGE}"
            ));
        }
    };
    if directory.starts_with('-') {
        return Err(eyre!(
            "expected plugin dev <directory> [--locked]\n\n{PLUGIN_USAGE}"
        ));
    }
    Ok(Command::PluginDev {
        directory: directory.into(),
        locked,
    })
}

fn parse_plugin_state_args(args: &[String]) -> Result<Command> {
    if args
        .iter()
        .any(|arg| matches!(arg.as_str(), "-h" | "--help"))
    {
        return Ok(Command::PluginHelp);
    }
    if args.first().map(String::as_str) != Some("purge") {
        return Err(eyre!(
            "expected `mimir plugin-state purge`\n\n{PLUGIN_USAGE}"
        ));
    }

    let mut scope = None;
    let mut plugin_id = None;
    let mut index = 1;
    while index < args.len() {
        match args[index].as_str() {
            "--scope" => {
                index += 1;
                scope = Some(match required_value(args, index, "--scope")? {
                    "project" => mimir_plugin::StateScope::TrustedProject,
                    "global" => mimir_plugin::StateScope::Global,
                    _ => return Err(eyre!("--scope must be project or global\n\n{PLUGIN_USAGE}")),
                });
            }
            flag if flag.starts_with('-') => {
                return Err(eyre!("unknown flag: {flag}\n\n{PLUGIN_USAGE}"));
            }
            value if plugin_id.is_none() => plugin_id = Some(value.to_string()),
            extra => return Err(eyre!("unexpected argument: {extra}\n\n{PLUGIN_USAGE}")),
        }
        index += 1;
    }

    Ok(Command::PluginStatePurge(PluginStatePurgeArgs {
        plugin_id: plugin_id.ok_or_else(|| eyre!("plugin ID is required\n\n{PLUGIN_USAGE}"))?,
        scope: scope.ok_or_else(|| eyre!("--scope is required\n\n{PLUGIN_USAGE}"))?,
    }))
}

fn reject_extra_args(
    mut args: impl Iterator<Item = String>,
    command: &str,
    parsed: Command,
) -> Result<Command> {
    if let Some(extra) = args.next() {
        return Err(eyre!(
            "unexpected argument after {command}: {extra}\n\n{HELP}"
        ));
    }
    Ok(parsed)
}

pub(super) fn parse_run_args(args: &[String]) -> Result<Command> {
    let mut parser = RunArgParser::default();
    let mut index = 0;
    while index < args.len() {
        if parser.parse_next(args, &mut index)? {
            return Ok(Command::Help);
        }
        index += 1;
    }
    parser.finish()
}

struct RunArgParser {
    mode: SessionMode,
    project_trust_override: Option<bool>,
    output: OutputFormat,
    trace_dir: Option<PathBuf>,
    run_timeout_seconds: Option<u64>,
    prompt_parts: Vec<String>,
    read_stdin: bool,
}

impl Default for RunArgParser {
    fn default() -> Self {
        Self {
            mode: SessionMode::Build,
            project_trust_override: None,
            output: OutputFormat::Text,
            trace_dir: None,
            run_timeout_seconds: None,
            prompt_parts: Vec::new(),
            read_stdin: false,
        }
    }
}

impl RunArgParser {
    fn parse_next(&mut self, args: &[String], index: &mut usize) -> Result<bool> {
        let arg = args[*index].as_str();
        match arg {
            "-h" | "--help" => return Ok(true),
            "--approve" => {
                set_project_trust_override(&mut self.project_trust_override, true, "--approve")?;
            }
            "--no-approve" => {
                set_project_trust_override(
                    &mut self.project_trust_override,
                    false,
                    "--no-approve",
                )?;
            }
            "--mode" | "--output" | "--trace-dir" | "--run-timeout-seconds" => {
                *index += 1;
                self.parse_value(arg, required_value(args, *index, arg)?)?;
            }
            "-" => self.read_stdin = true,
            flag if flag.starts_with('-') => return Err(eyre!("unknown flag: {flag}\n\n{HELP}")),
            text => self.prompt_parts.push(text.to_string()),
        }
        Ok(false)
    }

    fn parse_value(&mut self, flag: &str, value: &str) -> Result<()> {
        match flag {
            "--mode" => self.mode = parse_mode(value)?,
            "--output" => self.output = parse_output(value)?,
            "--trace-dir" => self.trace_dir = Some(PathBuf::from(value)),
            "--run-timeout-seconds" => self.set_timeout(value)?,
            _ => unreachable!("value flags are filtered by parse_next"),
        }
        Ok(())
    }

    fn set_timeout(&mut self, value: &str) -> Result<()> {
        let seconds = value
            .parse::<u64>()
            .map_err(|_| eyre!("--run-timeout-seconds must be a positive integer"))?;
        if seconds == 0 {
            return Err(eyre!("--run-timeout-seconds must be positive"));
        }
        if self.run_timeout_seconds.replace(seconds).is_some() {
            return Err(eyre!("--run-timeout-seconds may be specified only once"));
        }
        Ok(())
    }

    fn finish(self) -> Result<Command> {
        if self.read_stdin && !self.prompt_parts.is_empty() {
            return Err(eyre!(
                "use either a prompt argument or '-', not both\n\n{HELP}"
            ));
        }
        let prompt = if self.read_stdin {
            PromptSource::Stdin
        } else if self.prompt_parts.is_empty() {
            return Err(eyre!("mimir run requires a prompt or '-'\n\n{HELP}"));
        } else {
            PromptSource::Text(self.prompt_parts.join(" "))
        };
        Ok(Command::Run(RunArgs {
            prompt,
            mode: self.mode,
            project_trust_override: self.project_trust_override,
            output: self.output,
            trace_dir: self.trace_dir,
            run_timeout_seconds: self.run_timeout_seconds,
        }))
    }
}

fn set_project_trust_override(current: &mut Option<bool>, trusted: bool, flag: &str) -> Result<()> {
    if current.is_some_and(|existing| existing != trusted) {
        return Err(eyre!("conflicting project trust flags: {flag}\n\n{HELP}"));
    }
    *current = Some(trusted);
    Ok(())
}

fn required_value<'a>(args: &'a [String], index: usize, flag: &str) -> Result<&'a str> {
    args.get(index)
        .map(String::as_str)
        .filter(|value| !value.starts_with('-'))
        .ok_or_else(|| eyre!("{flag} requires a value\n\n{HELP}"))
}

fn parse_mode(value: &str) -> Result<SessionMode> {
    match value {
        "build" => Ok(SessionMode::Build),
        "plan" => Ok(SessionMode::Plan),
        _ => Err(eyre!("--mode must be build or plan\n\n{HELP}")),
    }
}

fn parse_output(value: &str) -> Result<OutputFormat> {
    match value {
        "text" => Ok(OutputFormat::Text),
        "json" => Ok(OutputFormat::Json),
        "jsonl" => Ok(OutputFormat::Jsonl),
        _ => Err(eyre!("--output must be text, json, or jsonl\n\n{HELP}")),
    }
}
