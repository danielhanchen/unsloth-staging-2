// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::fmt::Write as _;
use std::time::{Duration, Instant};

use mimir_tools::{RetainedTerminalSnapshot, RetainedTerminalStatus, SessionAgent};

use super::App;

const REFRESH_INTERVAL: Duration = Duration::from_secs(1);

/// Never built from saved transcripts.
#[derive(Default)]
pub(super) struct RetainedTerminals {
    session_id: String,
    refreshed_at: Option<Instant>,
    snapshots: Vec<(SessionAgent, RetainedTerminalSnapshot)>,
}

impl RetainedTerminals {
    pub(super) fn next_refresh(&self, now: Instant) -> Option<Instant> {
        self.snapshots
            .iter()
            .any(|(_, terminal)| terminal.status == RetainedTerminalStatus::Running)
            .then(|| {
                self.refreshed_at
                    .map_or(now, |last| last + REFRESH_INTERVAL)
            })
    }

    fn for_session(&self, session_id: &str) -> &[(SessionAgent, RetainedTerminalSnapshot)] {
        if self.session_id == session_id {
            &self.snapshots
        } else {
            &[]
        }
    }
}

impl App {
    pub(super) fn refresh_retained_terminals(&mut self, force: bool) {
        let now = Instant::now();
        let session_id = self.session_id().to_string();
        if !force
            && self.retained_terminals.session_id == session_id
            && self
                .retained_terminals
                .next_refresh(now)
                .is_some_and(|deadline| now < deadline)
        {
            return;
        }
        let snapshots = self.controller().retained_terminals();
        let changed = self.retained_terminals.session_id != session_id
            || self.retained_terminals.snapshots != snapshots;
        self.retained_terminals = RetainedTerminals {
            session_id,
            refreshed_at: Some(now),
            snapshots,
        };
        if changed {
            self.state.request_redraw();
        }
    }

    pub(super) fn show_retained_terminals(&mut self) {
        self.refresh_retained_terminals(true);
        let mut message = String::from("Running terminals");
        let active: Vec<_> = self
            .retained_terminals
            .for_session(self.session_id())
            .iter()
            .filter(|(_, terminal)| terminal.status == RetainedTerminalStatus::Running)
            .collect();
        if active.is_empty() {
            self.state.push_system("No running terminals.");
            return;
        }
        for (agent, terminal) in active {
            let _ = write!(
                message,
                "\n\n**{} · {} · {}**\n\n",
                terminal.session_id,
                terminal.status.as_str(),
                self.agent_label(agent)
            );
            let command = crate::ui::terminal_text(&terminal.command);
            for line in command.lines().take(3) {
                let _ = writeln!(
                    message,
                    "    $ {}",
                    line.chars().take(240).collect::<String>()
                );
            }
            match self
                .controller()
                .retained_terminal_tail(terminal.launch_id, 4096)
            {
                Ok(Some(output)) => {
                    let output = crate::ui::terminal_text(&output);
                    let lines: Vec<_> = output.lines().rev().take(8).collect();
                    for line in lines.into_iter().rev() {
                        let _ = writeln!(
                            message,
                            "    {}",
                            line.chars().take(240).collect::<String>()
                        );
                    }
                }
                Ok(None) => message.push_str("    (terminal retired since snapshot)\n"),
                Err(error) => {
                    let _ = writeln!(message, "    (recent output unavailable: {error})");
                }
            }
        }
        self.state.push_system(message);
    }

    pub(crate) fn running_terminal_count(&self) -> usize {
        self.retained_terminals
            .for_session(self.session_id())
            .iter()
            .filter(|(_, terminal)| terminal.status == RetainedTerminalStatus::Running)
            .count()
    }
}
