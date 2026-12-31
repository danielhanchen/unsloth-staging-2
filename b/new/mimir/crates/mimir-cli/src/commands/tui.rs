// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::state::{
    ListTop, TextEditor, clamp_choice_index, next_choice_index, previous_choice_index,
};

use super::{
    AcceptedCommand, CommandArgument, CommandAvailability, CommandDescriptor, CommandGeneration,
    CommandOutcome, CommandOwner, CommandRegistryError, CommandSnapshot, HumanCommandRegistry,
    SessionCommand, core::parse_goal_command,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandItem {
    generation: CommandGeneration,
    pub name: String,
    pub description: String,
    aliases: Vec<String>,
    argument: CommandArgument,
}

impl CommandItem {
    fn new(generation: CommandGeneration, descriptor: &CommandDescriptor) -> Self {
        Self {
            generation,
            name: descriptor.name.clone(),
            description: descriptor.description.clone(),
            aliases: descriptor.aliases.clone(),
            argument: descriptor.argument.clone(),
        }
    }

    pub fn display_name(&self) -> String {
        format!("/{}", self.name)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McpCommand {
    Reload,
    Reconnect(Option<String>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TuiCommand {
    Session(SessionCommand),
    Model,
    Settings,
    New,
    Sessions,
    Agents,
    Tree,
    Stats,
    Extensions,
    Mcp(McpCommand),
    Ps,
    Warnings,
    Help,
    Effort(Option<String>),
    Quit,
}

type NativeCommand = (CommandDescriptor, fn(String) -> Result<TuiCommand, String>);

fn session_commands() -> Vec<NativeCommand> {
    vec![
        native_command(
            "init",
            "Create project AGENTS.md",
            CommandArgument::prompt("focus"),
            10,
            [],
            |tail| {
                Ok(TuiCommand::Session(SessionCommand::Init {
                    focus: (!tail.is_empty()).then_some(tail),
                }))
            },
        ),
        native_command(
            "plan",
            "Plan a task",
            CommandArgument::prompt("task"),
            7,
            [],
            |tail| {
                Ok(TuiCommand::Session(SessionCommand::Plan {
                    task: (!tail.is_empty()).then_some(tail),
                }))
            },
        ),
        native_command(
            "goal",
            "Run an autonomous objective",
            CommandArgument::prompt(
                "[turns]t objective|resume|edit [turns]t objective|pause|clear",
            ),
            8,
            [],
            |tail| {
                parse_goal_command(&tail)
                    .map(|command| TuiCommand::Session(SessionCommand::Goal(command)))
                    .map_err(|error| error.to_string())
            },
        ),
        native_command(
            "compress",
            "Compress context (may discard some information)",
            CommandArgument::None,
            9,
            ["compact"],
            |_| Ok(TuiCommand::Session(SessionCommand::Compress)),
        ),
        (
            // While work runs, the reload waits for the session to become idle.
            CommandDescriptor::new(
                "plugins",
                "Reload installed plugins",
                CommandArgument::optional("reload"),
                11,
            )
            .availability(CommandAvailability::Any),
            |tail| match tail.as_str() {
                "reload" => Ok(TuiCommand::Session(SessionCommand::PluginsReload)),
                _ => Err("Usage: /plugins reload. /extensions lists the installed ones.".into()),
            },
        ),
    ]
}

#[expect(
    clippy::too_many_lines,
    reason = "the TUI command table is declarative data"
)]
pub(crate) fn tui_commands() -> Vec<NativeCommand> {
    [
        native_command(
            "model",
            "Select model or set up a provider",
            CommandArgument::None,
            0,
            ["provider", "login", "connect"],
            |_| Ok(TuiCommand::Model),
        ),
        native_command(
            "sessions",
            "Switch session",
            CommandArgument::None,
            1,
            ["resume"],
            |_| Ok(TuiCommand::Sessions),
        ),
        (
            // Background children keep the parent request open, so their runs must stay reachable while busy.
            CommandDescriptor::new("agents", "Manage subagents", CommandArgument::None, 2)
                .availability(CommandAvailability::Any),
            |_| Ok(TuiCommand::Agents),
        ),
        native_command(
            "settings",
            "Adjust model settings",
            CommandArgument::None,
            3,
            [],
            |_| Ok(TuiCommand::Settings),
        ),
        native_command(
            "new",
            "Start fresh session; /sessions reopens the old one",
            CommandArgument::None,
            4,
            ["clear"],
            |_| Ok(TuiCommand::New),
        ),
        native_command(
            "tree",
            "Browse session tree",
            CommandArgument::None,
            5,
            [],
            |_| Ok(TuiCommand::Tree),
        ),
        (
            CommandDescriptor::new("stats", "View usage statistics", CommandArgument::None, 6)
                .availability(CommandAvailability::Any),
            |_| Ok(TuiCommand::Stats),
        ),
        (
            CommandDescriptor::new(
                "extensions",
                "Manage hooks, plugins, skills and MCP servers",
                CommandArgument::None,
                7,
            )
            .availability(CommandAvailability::Any),
            |_| Ok(TuiCommand::Extensions),
        ),
        native_command(
            "mcp",
            "Reload or reconnect MCP servers",
            CommandArgument::optional("reload|reconnect [server|all]"),
            11,
            [],
            |tail| match tail.split_whitespace().collect::<Vec<_>>().as_slice() {
                ["reload"] => Ok(TuiCommand::Mcp(McpCommand::Reload)),
                ["reconnect"] | ["reconnect", "all"] => {
                    Ok(TuiCommand::Mcp(McpCommand::Reconnect(None)))
                }
                ["reconnect", server] => Ok(TuiCommand::Mcp(McpCommand::Reconnect(Some(
                    (*server).into(),
                )))),
                _ => Err("Usage: /mcp reload | /mcp reconnect [server|all]".into()),
            },
        ),
        native_command(
            "effort",
            "Set effort",
            CommandArgument::optional("off|minimal|low|medium|high|xhigh|max"),
            12,
            ["think"],
            |tail| Ok(TuiCommand::Effort((!tail.is_empty()).then_some(tail))),
        ),
        (
            CommandDescriptor::new(
                "ps",
                "Show running terminals and recent output",
                CommandArgument::None,
                14,
            )
            .availability(CommandAvailability::Any),
            |_| Ok(TuiCommand::Ps),
        ),
        (
            CommandDescriptor::new(
                "warnings",
                "View startup and runtime warnings",
                CommandArgument::None,
                15,
            )
            .availability(CommandAvailability::Any),
            |_| Ok(TuiCommand::Warnings),
        ),
        (
            CommandDescriptor::new(
                "help",
                "Show the keys; / lists the commands",
                CommandArgument::None,
                16,
            )
            .aliases(["commands", "keys"])
            .availability(CommandAvailability::Any),
            |_| Ok(TuiCommand::Help),
        ),
        (
            CommandDescriptor::new("quit", "Quit Mimir", CommandArgument::None, 13)
                .aliases(["exit"])
                .explicit_while_busy(),
            |_| Ok(TuiCommand::Quit),
        ),
    ]
    .into_iter()
    .map(|(descriptor, parse)| (descriptor.terminal_only(), parse))
    .collect()
}

pub(crate) fn register_session_commands(
    registry: &HumanCommandRegistry,
) -> Result<(), CommandRegistryError> {
    let owner = CommandOwner::native("mimir.session-commands");
    for (descriptor, parse) in session_commands() {
        registry.add(owner.clone(), descriptor, move |tail| {
            let result = parse(tail).map(CommandOutcome::Native);
            async move { result }
        })?;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn register_test_tui_commands(registry: &HumanCommandRegistry) {
    register_session_commands(registry).unwrap();
    for (descriptor, parse) in tui_commands() {
        registry
            .add(
                CommandOwner::native("mimir.tui-commands"),
                descriptor,
                move |tail| {
                    let result = parse(tail).map(CommandOutcome::Native);
                    async move { result }
                },
            )
            .unwrap();
    }
}

fn native_command<const N: usize>(
    name: &str,
    description: &str,
    argument: CommandArgument,
    order: i32,
    aliases: [&str; N],
    parse: fn(String) -> Result<TuiCommand, String>,
) -> NativeCommand {
    (
        CommandDescriptor::new(name, description, argument, order).aliases(aliases),
        parse,
    )
}

const DESCRIPTION_MATCH_RANK: u8 = 3;

#[derive(Debug, Clone)]
pub struct CommandPalette {
    snapshot: CommandSnapshot,
    busy: bool,
    pub filter: TextEditor,
    pub selected: usize,
    /// No row is highlighted while this is set, so Enter cannot run a command the user never chose.
    withdrawn: Option<CommandGeneration>,
    top: ListTop<String>,
}

impl CommandPalette {
    pub fn inline(snapshot: CommandSnapshot) -> Self {
        let mut filter = TextEditor::new();
        filter.insert_str("/");
        Self {
            snapshot,
            busy: false,
            filter,
            selected: 0,
            withdrawn: None,
            top: ListTop::default(),
        }
    }

    pub fn dialog(snapshot: CommandSnapshot) -> Self {
        Self {
            snapshot,
            busy: false,
            filter: TextEditor::new(),
            selected: 0,
            withdrawn: None,
            top: ListTop::default(),
        }
    }

    /// Keeps the highlighted command, not its row: Enter must activate what was shown.
    pub fn set_busy(&mut self, busy: bool) -> bool {
        if self.busy == busy {
            return false;
        }
        let highlighted = self
            .withdrawn
            .take()
            .or_else(|| self.selected_command().map(|command| command.generation));
        self.busy = busy;
        let row = highlighted.and_then(|generation| {
            self.filtered_commands()
                .iter()
                .position(|command| command.generation == generation)
        });
        self.selected = row.unwrap_or(0);
        self.withdrawn = highlighted.filter(|_| row.is_none());
        true
    }

    pub fn is_bare_slash(&self) -> bool {
        self.filter.text() == "/"
    }

    pub fn prompt_handoff(&self) -> Option<(String, usize)> {
        let text = self.filter.text();
        let cursor = self.filter.cursor_byte_offset()?;
        let name = text.strip_prefix('/')?.split_whitespace().next()?;
        self.snapshot
            .descriptors()
            .any(|descriptor| {
                (descriptor.name == name || descriptor.aliases.iter().any(|alias| alias == name))
                    && matches!(
                        descriptor.argument,
                        CommandArgument::Optional {
                            handoff_to_prompt: true,
                            ..
                        }
                    )
            })
            .then_some((text, cursor))
    }

    pub(crate) fn argument_hint(&self) -> Option<&str> {
        self.snapshot.argument_hint(&self.filter.text())
    }

    pub fn accept_filter(&self) -> Option<Result<AcceptedCommand, CommandRegistryError>> {
        self.snapshot.accept(&self.filter.text())
    }

    pub fn accept_selected(&self) -> Option<Result<AcceptedCommand, CommandRegistryError>> {
        let command = self.selected_command()?;
        Some(self.snapshot.accept_generation(command.generation, ""))
    }

    pub fn filtered_commands(&self) -> Vec<CommandItem> {
        filtered_commands(&self.snapshot, &self.filter.text(), self.busy)
    }

    /// Whether what was typed names only commands that need the turn to be over.
    pub fn waits_for_idle(&self) -> bool {
        self.busy
            && self.filtered_commands().is_empty()
            && !filtered_commands(&self.snapshot, &self.filter.text(), false).is_empty()
    }

    pub fn selected_command(&self) -> Option<CommandItem> {
        if self.withdrawn.is_some() {
            return None;
        }
        self.filtered_commands().get(self.selected).cloned()
    }

    pub fn highlighted_row(&self, count: usize) -> Option<usize> {
        (self.withdrawn.is_none() && count > 0).then_some(self.selected)
    }

    pub fn select_previous(&mut self) {
        self.withdrawn = None;
        self.selected = previous_choice_index(self.selected, self.filtered_commands().len());
    }

    /// With no row highlighted, highlights the top row.
    pub fn select_next(&mut self) {
        if self.withdrawn.take().is_some() {
            return;
        }
        self.selected = next_choice_index(self.selected, self.filtered_commands().len());
    }

    pub fn clamp_selection(&mut self) {
        self.withdrawn = None;
        self.selected = clamp_choice_index(self.selected, self.filtered_commands().len());
    }

    pub fn move_selection(&mut self, delta: isize) {
        self.withdrawn = None;
        let len = self.filtered_commands().len();
        if len == 0 {
            return;
        }
        self.selected = if delta < 0 {
            self.selected.saturating_sub(delta.unsigned_abs())
        } else {
            self.selected
                .saturating_add(delta.unsigned_abs())
                .min(len - 1)
        };
    }

    pub fn list_start(&self, filtered: &[CommandItem], rows: usize) -> usize {
        self.top.start(
            filtered.iter().map(|command| &command.name),
            self.selected,
            rows,
        )
    }

    pub fn reveal(&mut self, rows: usize) {
        let filtered = self.filtered_commands();
        self.top = self.top.revealed(
            filtered.iter().map(|command| &command.name),
            self.selected,
            rows,
        );
    }

    /// Counts commands before any query, so typing never resizes the dialog.
    pub fn available_count(&self) -> usize {
        filtered_commands(&self.snapshot, "", self.busy).len()
    }
}

fn filtered_commands(snapshot: &CommandSnapshot, filter: &str, busy: bool) -> Vec<CommandItem> {
    let commands = || {
        snapshot
            .tui_menu_commands(busy)
            .map(|(generation, descriptor)| CommandItem::new(generation, descriptor))
    };
    let filter = filter.trim().trim_start_matches('/');
    if filter.is_empty() {
        return commands().collect();
    }
    let raw_needle = filter.split_whitespace().next().unwrap_or_default();
    let command_prefix_match =
        commands().any(|command| command_name_matches_filter(&command, raw_needle));
    let has_argument_tail = command_prefix_match
        && filter
            .get(raw_needle.len()..)
            .is_some_and(|tail| tail.chars().next().is_some_and(char::is_whitespace));
    let needle = if has_argument_tail {
        raw_needle.to_lowercase()
    } else {
        filter.to_lowercase()
    };
    let mut matches = commands()
        .filter_map(|command| {
            if has_argument_tail && matches!(command.argument, CommandArgument::None) {
                return None;
            }
            command_match_rank(&command, &needle).map(|rank| (rank, command))
        })
        .collect::<Vec<_>>();
    if matches
        .iter()
        .any(|(rank, _)| *rank < DESCRIPTION_MATCH_RANK)
    {
        matches.retain(|(rank, _)| *rank < DESCRIPTION_MATCH_RANK);
    }
    matches.sort_by_key(|(rank, _)| *rank);
    matches.into_iter().map(|(_, command)| command).collect()
}

fn command_name_matches_filter(command: &CommandItem, filter: &str) -> bool {
    command_names(command).any(|name| name.to_lowercase().starts_with(&filter.to_lowercase()))
}

fn command_names(command: &CommandItem) -> impl Iterator<Item = &str> {
    std::iter::once(command.name.as_str())
        .chain(command.aliases.iter().map(String::as_str))
        .flat_map(|name| [name, name.split_once(':').map_or(name, |(_, local)| local)])
}

fn command_match_rank(command: &CommandItem, needle: &str) -> Option<u8> {
    let names = command_names(command)
        .map(str::to_lowercase)
        .collect::<Vec<_>>();
    if names.iter().any(|name| name == needle) {
        Some(0)
    } else if names.iter().any(|name| name.starts_with(needle)) {
        Some(1)
    } else if command.description.to_lowercase().contains(needle) {
        Some(DESCRIPTION_MATCH_RANK)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_command_that_needs_an_idle_session_is_not_called_unknown() {
        let registry = HumanCommandRegistry::new();
        register_test_tui_commands(&registry);
        let mut menu = CommandPalette::inline(registry.snapshot());
        menu.filter.insert_str("model");
        assert!(!menu.waits_for_idle());
        menu.set_busy(true);
        assert!(menu.waits_for_idle());
        menu.filter.insert_str("nonsense");
        assert!(!menu.waits_for_idle());
    }

    #[test]
    fn ps_stays_available_while_a_turn_runs() {
        let registry = HumanCommandRegistry::new();
        register_test_tui_commands(&registry);
        let ps = registry.snapshot().accept("/ps").unwrap().unwrap();
        assert!(ps.is_available(true));
    }
}
