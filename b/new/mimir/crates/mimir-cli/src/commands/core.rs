// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_agent::RunInput;
use std::num::NonZeroU32;

const INIT_PROMPT: &str = r"## [INIT] Project Guidelines

## Objective
- Create a project-root `AGENTS.md` file that gives future coding agents concise, durable context for working in this repository.

## Preflight
- Check whether `AGENTS.md` already exists in the current working directory.
- If it exists, do not modify it. Report that it already exists and stop.

## Repository Investigation
- Inspect the repository before writing.
- Use evidence from manifests, README files, source layout, tests, configuration, scripts, and existing conventions.
- Include concrete commands, paths, and naming patterns only when verified.
- Omit unknown details instead of guessing.

## Document Requirements
- Title the document `Repository Guidelines`.
- Use Markdown headings and short, direct bullets.
- Aim for 200-500 words unless the repository clearly needs more.
- Keep guidance durable: avoid current session state, active plans, chat history, and speculation.
- Modify only the project-root `AGENTS.md`.

## Recommended Sections
Adapt or omit sections based on what the repository contains:
- Project Structure & Module Organization
- Build, Test, and Development Commands
- Coding Style & Naming Conventions
- Testing Guidelines
- Architecture or Implementation Notes
- Security & Configuration Notes
- Agent Workflow Notes

## Completion
- After writing `AGENTS.md`, summarize what was created and mention important unknowns that were intentionally left out.
";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GoalGuidance {
    AcceptAlternative,
    Text(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GoalCommand {
    Show,
    Start {
        objective: String,
        done_when: Vec<String>,
        max_rounds: Option<NonZeroU32>,
    },
    Resume {
        guidance: Option<GoalGuidance>,
    },
    /// Replaces the objective, the turn limit, or both, and keeps the other terms.
    Edit {
        objective: Option<String>,
        max_rounds: Option<NonZeroU32>,
    },
    EditTerms {
        objective: String,
        done_when: Vec<String>,
        max_rounds: Option<NonZeroU32>,
    },
    Pause,
    Clear,
}

impl GoalCommand {
    pub fn start_objective(&self) -> Option<&str> {
        match self {
            Self::Start { objective, .. } => Some(objective),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionCommand {
    Plan { task: Option<String> },
    Goal(GoalCommand),
    Compress,

    PluginsReload,
    Init { focus: Option<String> },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionCommandParseError {
    message: &'static str,
}

impl std::fmt::Display for SessionCommandParseError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.message)
    }
}

pub(crate) fn parse_goal_command(tail: &str) -> Result<GoalCommand, SessionCommandParseError> {
    if tail.is_empty() || tail == "show" {
        return Ok(GoalCommand::Show);
    }

    if tail == "pause" {
        return Ok(GoalCommand::Pause);
    }
    if tail == "clear" {
        return Ok(GoalCommand::Clear);
    }
    if tail == "resume" {
        return Ok(GoalCommand::Resume { guidance: None });
    }
    if tail == "accept" {
        return Ok(GoalCommand::Resume {
            guidance: Some(GoalGuidance::AcceptAlternative),
        });
    }
    if let Some(text) = tail.strip_prefix("resume ").map(str::trim) {
        return Ok(GoalCommand::Resume {
            guidance: Some(GoalGuidance::Text(text.to_string())),
        });
    }
    if let Some(terms) = tail.strip_prefix("edit ").map(str::trim) {
        let (max_rounds, objective) = split_turn_limit(terms)?;
        if objective.is_empty() && max_rounds.is_none() {
            return Err(EMPTY_EDIT);
        }
        return Ok(GoalCommand::Edit {
            objective: (!objective.is_empty()).then(|| objective.to_string()),
            max_rounds,
        });
    }
    if tail == "edit" {
        return Err(EMPTY_EDIT);
    }
    let (max_rounds, objective) = split_turn_limit(tail)?;
    nonempty_goal(objective, max_rounds)
}

const EMPTY_EDIT: SessionCommandParseError = SessionCommandParseError {
    message: "Give the goal a new objective, a turn limit such as 40t, or both",
};

/// `-- text` keeps text that starts with a digit.
fn split_turn_limit(tail: &str) -> Result<(Option<NonZeroU32>, &str), SessionCommandParseError> {
    if let Some(text) = tail.strip_prefix("--").and_then(|rest| {
        rest.chars()
            .next()
            .filter(|ch| ch.is_whitespace())
            .map(|_| rest.trim())
    }) {
        return Ok((None, text));
    }
    let (first, rest) = tail
        .split_once(char::is_whitespace)
        .map_or((tail, ""), |(first, rest)| (first, rest.trim()));
    if first.starts_with(|ch: char| ch.is_ascii_digit()) {
        return Ok((Some(parse_turn_limit(first)?), rest));
    }
    Ok((None, tail))
}

fn nonempty_goal(
    objective: &str,
    max_rounds: Option<NonZeroU32>,
) -> Result<GoalCommand, SessionCommandParseError> {
    if objective.is_empty() {
        return Err(SessionCommandParseError {
            message: "Goal objective must not be empty",
        });
    }
    Ok(GoalCommand::Start {
        objective: objective.to_string(),
        done_when: Vec::new(),
        max_rounds,
    })
}

fn parse_turn_limit(token: &str) -> Result<NonZeroU32, SessionCommandParseError> {
    token
        .strip_suffix('t')
        .filter(|amount| amount.bytes().all(|byte| byte.is_ascii_digit()))
        .and_then(|amount| amount.parse().ok())
        .ok_or(SessionCommandParseError {
            message: "A goal turn limit is a whole number of turns such as 30t",
        })
}

pub fn init_run_input(focus: Option<&str>) -> RunInput {
    let focus = focus.unwrap_or_default().trim();
    let prompt = if focus.is_empty() {
        INIT_PROMPT.trim_end().to_string()
    } else {
        format!("{}\n\n## User Focus\n{focus}", INIT_PROMPT.trim_end())
    };
    RunInput::new(prompt)
}
