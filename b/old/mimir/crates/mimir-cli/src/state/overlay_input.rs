// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::commands::{AcceptedCommand, CommandPalette};
use crate::session::SessionListItem;
use crate::state::overlay::TreeOverlayActionChoice;
use crate::state::{
    AgentsAction, AgentsOverlay, LoginOverlay, LoginStage, ModelChoice, ModelFocus, ModelOverlay,
    ModelPhase, OAuthLoginMethod, Overlay, ProviderKey, ProviderStatus, SessionsOverlay,
    SettingsChange, SettingsOverlay, StatsOverlay, TextEdit, TextEditKey, TextEditModifiers,
    TreeMode, TreeNavigationSelection, TreeOverlay,
};
use mimir_tools::web_search::WebSearchProvider;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OverlayInputAction {
    Activate,
    Back,
    BackTab,
    Tab,
    EditText(TextEdit),
    MoveLeft,
    MoveRight,

    PageDown,
    PageUp,
    Next,
    Previous,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum OverlayEffect {
    None,
    Close,
    Extensions(crate::state::overlay::ExtensionAction),
    Back,

    RefreshProviderModels,
    SelectModel(ModelChoice),
    ToggleModelVisibility(ModelChoice),
    ReloadSessions,
    SearchSessions,

    ContinueInlineCommand {
        text: String,
        cursor: usize,
    },

    ExecuteCommand(AcceptedCommand),
    RejectCommand(String),
    SetWebSearchProvider(WebSearchProvider),

    SetTheme(String),
    SetSubagentSettings {
        settings: crate::config::SubagentSettings,
        changed: crate::state::SubagentSetting,
    },
    StopSubagent {
        run_id: String,
        attempt: u32,
    },
    SteerSubagent {
        run_id: String,
        attempt: u32,
        message: String,
    },
    RefreshSubagents,
    NavigateTree(TreeNavigationSelection),
    ForkTree(crate::state::TreeActionTarget),
    CancelTreeOperation,

    StartChatGptBrowserOAuth,
    SubmitChatGptBrowserOAuth {
        input: String,
        verifier: String,
        expected_state: Option<String>,
    },
    SubmitSetup,

    CancelChatGptOAuth,

    BeginChatGptDeviceOAuth,
    ResumeSession(SessionListItem),
}

fn caret_edit(action: OverlayInputAction) -> Option<TextEdit> {
    let key = match action {
        OverlayInputAction::MoveLeft => TextEditKey::Left,
        OverlayInputAction::MoveRight => TextEditKey::Right,
        _ => return None,
    };
    Some(TextEdit::new(
        key,
        TextEditModifiers::new(false, false, false),
    ))
}

impl Overlay {
    /// `page_rows` is the visible height of the open dialog's list.
    pub(crate) fn handle_input(
        &mut self,
        action: OverlayInputAction,
        page_rows: usize,
    ) -> OverlayEffect {
        match self {
            Self::None => OverlayEffect::None,
            Self::CommandMenu(commands) => handle_command_menu_key(commands, action),
            Self::Commands(commands) => {
                let effect = handle_command_key(commands, action, page_rows);
                commands.reveal(page_rows);
                effect
            }
            Self::Model(model) => {
                let effect = handle_model_key(model, action, page_rows);
                model.reveal(page_rows);
                effect
            }
            Self::Settings(settings) => handle_settings_key(settings, action),
            Self::Sessions(sessions) => {
                let effect = handle_sessions_key(sessions, action, page_rows);
                sessions.reveal(page_rows);
                effect
            }

            Self::Stats(stats) => handle_stats_key(stats, action),
            Self::Extensions(extensions) => extensions.handle_input(action),
            Self::Tree(tree) => handle_tree_key(tree, action),
            Self::Agents(agents) => handle_agents_key(agents, action),
            Self::Warnings(warnings) => handle_warnings_key(warnings, action),
        }
    }
}

const WARNINGS_PAGE_ROWS: isize = 8;

fn handle_warnings_key(
    warnings: &mut crate::state::WarningsOverlay,
    action: OverlayInputAction,
) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => return OverlayEffect::Back,
        OverlayInputAction::MoveLeft => warnings.show_previous(),
        OverlayInputAction::MoveRight => warnings.show_next(),
        OverlayInputAction::Previous => warnings.scroll(-1),
        OverlayInputAction::Next => warnings.scroll(1),
        OverlayInputAction::PageUp => warnings.scroll(-WARNINGS_PAGE_ROWS),
        OverlayInputAction::PageDown => warnings.scroll(WARNINGS_PAGE_ROWS),
        _ => {}
    }
    OverlayEffect::None
}

fn handle_stats_key(stats: &mut StatsOverlay, action: OverlayInputAction) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => OverlayEffect::Back,
        OverlayInputAction::Tab | OverlayInputAction::MoveRight => {
            stats.select_next_tab();
            OverlayEffect::None
        }
        OverlayInputAction::BackTab | OverlayInputAction::MoveLeft => {
            stats.select_previous_tab();
            OverlayEffect::None
        }
        OverlayInputAction::Next => {
            stats.scroll_models(1);
            OverlayEffect::None
        }
        OverlayInputAction::Previous => {
            stats.scroll_models(-1);
            OverlayEffect::None
        }
        OverlayInputAction::PageDown => {
            stats.scroll_models(10);
            OverlayEffect::None
        }
        OverlayInputAction::PageUp => {
            stats.scroll_models(-10);
            OverlayEffect::None
        }
        OverlayInputAction::EditText(edit) => {
            match edit.plain_character() {
                Some('r' | 'R') => stats.select_next_period(),
                Some('1') => stats.select_period(crate::state::StatsPeriod::Overall),
                Some('2') => stats.select_period(crate::state::StatsPeriod::Session),
                Some('3') => stats.select_period(crate::state::StatsPeriod::Week),
                Some('4') => stats.select_period(crate::state::StatsPeriod::Month),
                _ => {}
            }
            OverlayEffect::None
        }
        OverlayInputAction::Activate => OverlayEffect::None,
    }
}

fn handle_command_key(
    commands: &mut CommandPalette,
    action: OverlayInputAction,
    page_rows: usize,
) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => OverlayEffect::Close,
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            commands.select_previous();
            OverlayEffect::None
        }
        OverlayInputAction::Next | OverlayInputAction::Tab => {
            commands.select_next();
            OverlayEffect::None
        }
        OverlayInputAction::Activate => prompt_effect_from_filter(commands)
            .unwrap_or_else(|| dispatch_selected_command(commands)),
        OverlayInputAction::PageUp => {
            commands.move_selection(-page(page_rows));
            OverlayEffect::None
        }
        OverlayInputAction::PageDown => {
            commands.move_selection(page(page_rows));
            OverlayEffect::None
        }
        OverlayInputAction::EditText(edit) if edit.ctrl_character() == Some('l') => {
            commands.filter.clear();
            commands.clamp_selection();
            OverlayEffect::None
        }
        OverlayInputAction::EditText(edit) => {
            commands.filter.apply_edit(edit);
            commands.clamp_selection();
            OverlayEffect::None
        }
        OverlayInputAction::MoveLeft | OverlayInputAction::MoveRight => {
            if let Some(edit) = caret_edit(action) {
                commands.filter.apply_edit(edit);
            }
            OverlayEffect::None
        }
    }
}

fn handle_command_menu_key(
    commands: &mut CommandPalette,
    action: OverlayInputAction,
) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => OverlayEffect::Close,
        OverlayInputAction::EditText(edit) if edit.is_backspace() && commands.is_bare_slash() => {
            OverlayEffect::Close
        }
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            commands.select_previous();
            OverlayEffect::None
        }
        OverlayInputAction::Next => {
            commands.select_next();
            OverlayEffect::None
        }
        OverlayInputAction::Tab => complete_selected_command(commands),
        OverlayInputAction::Activate => inline_command_handoff(commands)
            .or_else(|| prompt_effect_from_filter(commands))
            .unwrap_or_else(|| dispatch_selected_command(commands)),
        OverlayInputAction::EditText(edit) => {
            commands.filter.apply_edit(edit);
            commands.clamp_selection();
            inline_command_handoff(commands).unwrap_or(OverlayEffect::None)
        }
        _ => OverlayEffect::None,
    }
}

/// Tab completes the command into the composer unless the filter already holds it.
fn complete_selected_command(commands: &CommandPalette) -> OverlayEffect {
    let Some(command) = commands.selected_command() else {
        return OverlayEffect::None;
    };
    let text = format!("{} ", command.display_name());
    if commands.filter.text().starts_with(&text) {
        return OverlayEffect::None;
    }
    OverlayEffect::ContinueInlineCommand {
        cursor: text.len(),
        text,
    }
}

fn inline_command_handoff(commands: &CommandPalette) -> Option<OverlayEffect> {
    commands
        .prompt_handoff()
        .map(|(text, cursor)| OverlayEffect::ContinueInlineCommand { text, cursor })
}

fn prompt_effect_from_filter(commands: &CommandPalette) -> Option<OverlayEffect> {
    commands.accept_filter().map(command_effect)
}

fn dispatch_selected_command(commands: &CommandPalette) -> OverlayEffect {
    commands
        .accept_selected()
        .map_or(OverlayEffect::None, command_effect)
}

fn command_effect(
    command: Result<AcceptedCommand, crate::commands::CommandRegistryError>,
) -> OverlayEffect {
    match command {
        Ok(command) => OverlayEffect::ExecuteCommand(command),
        Err(error) => OverlayEffect::RejectCommand(error.to_string()),
    }
}

fn handle_agents_key(agents: &mut AgentsOverlay, action: OverlayInputAction) -> OverlayEffect {
    agents.clear_notice();
    match action {
        OverlayInputAction::Back => {
            if agents.back() {
                OverlayEffect::None
            } else {
                OverlayEffect::Back
            }
        }
        OverlayInputAction::Previous => {
            agents.select_previous();
            OverlayEffect::None
        }
        OverlayInputAction::Next => {
            agents.select_next();
            OverlayEffect::None
        }
        OverlayInputAction::BackTab => {
            agents.previous_section();
            OverlayEffect::None
        }
        OverlayInputAction::Tab => {
            agents.next_section();
            OverlayEffect::None
        }
        OverlayInputAction::MoveLeft => {
            if agents.is_steering() {
                agents.apply_message_edit(TextEdit::new(
                    TextEditKey::Left,
                    TextEditModifiers::new(false, false, false),
                ));
                OverlayEffect::None
            } else if agents.section == crate::state::AgentsSection::Settings {
                agents_effect(agents.decrease_selected_setting())
            } else {
                agents.previous_section();
                OverlayEffect::None
            }
        }
        OverlayInputAction::MoveRight => {
            if agents.is_steering() {
                agents.apply_message_edit(TextEdit::new(
                    TextEditKey::Right,
                    TextEditModifiers::new(false, false, false),
                ));
                OverlayEffect::None
            } else if agents.section == crate::state::AgentsSection::Settings {
                agents_effect(agents.increase_selected_setting())
            } else {
                agents.next_section();
                OverlayEffect::None
            }
        }
        OverlayInputAction::Activate => agents_effect(agents.activate()),
        OverlayInputAction::EditText(edit) => {
            agents.apply_message_edit(edit);
            OverlayEffect::None
        }
        OverlayInputAction::PageDown | OverlayInputAction::PageUp => OverlayEffect::None,
    }
}

fn agents_effect(action: AgentsAction) -> OverlayEffect {
    match action {
        AgentsAction::None => OverlayEffect::None,
        AgentsAction::Stop { run_id, attempt } => OverlayEffect::StopSubagent { run_id, attempt },
        AgentsAction::Steer {
            run_id,
            attempt,
            message,
        } => OverlayEffect::SteerSubagent {
            run_id,
            attempt,
            message,
        },
        AgentsAction::Refresh => OverlayEffect::RefreshSubagents,
        AgentsAction::SetSettings { settings, changed } => {
            OverlayEffect::SetSubagentSettings { settings, changed }
        }
    }
}

fn handle_tree_key(tree: &mut TreeOverlay, action: OverlayInputAction) -> OverlayEffect {
    match tree.mode {
        TreeMode::Browse => handle_tree_browse_key(tree, action),
        TreeMode::Search => match action {
            OverlayInputAction::Back => {
                tree.back();
                OverlayEffect::None
            }
            OverlayInputAction::Activate => {
                tree.mode = TreeMode::Browse;
                OverlayEffect::None
            }
            OverlayInputAction::EditText(edit) => {
                tree.apply_search_edit(edit);
                OverlayEffect::None
            }
            OverlayInputAction::MoveLeft | OverlayInputAction::MoveRight => {
                if let Some(edit) = caret_edit(action) {
                    tree.search.apply_edit(edit);
                }
                OverlayEffect::None
            }
            _ => OverlayEffect::None,
        },
        TreeMode::Actions => match action {
            OverlayInputAction::Back => {
                tree.back();
                OverlayEffect::None
            }
            OverlayInputAction::Previous | OverlayInputAction::BackTab => {
                tree.select_previous_action();
                OverlayEffect::None
            }
            OverlayInputAction::Next | OverlayInputAction::Tab => {
                tree.select_next_action();
                OverlayEffect::None
            }
            OverlayInputAction::Activate => activate_tree_action(tree),
            _ => OverlayEffect::None,
        },
        TreeMode::CustomSummary => match action {
            OverlayInputAction::Back => {
                tree.back();
                OverlayEffect::None
            }
            OverlayInputAction::Activate => commit_tree_navigation(tree),
            OverlayInputAction::EditText(edit) => {
                tree.apply_custom_summary_edit(edit);
                OverlayEffect::None
            }
            OverlayInputAction::MoveLeft | OverlayInputAction::MoveRight => {
                if let Some(edit) = caret_edit(action) {
                    tree.custom_summary.apply_edit(edit);
                }
                OverlayEffect::None
            }
            _ => OverlayEffect::None,
        },
        TreeMode::Busy => match action {
            OverlayInputAction::Back => OverlayEffect::CancelTreeOperation,
            _ => OverlayEffect::None,
        },
    }
}

fn handle_tree_browse_key(tree: &mut TreeOverlay, action: OverlayInputAction) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => OverlayEffect::Close,
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            tree.select_previous();
            OverlayEffect::None
        }
        OverlayInputAction::Next | OverlayInputAction::Tab => {
            tree.select_next();
            OverlayEffect::None
        }
        OverlayInputAction::PageUp => {
            tree.page_up(10);
            OverlayEffect::None
        }
        OverlayInputAction::PageDown => {
            tree.page_down(10);
            OverlayEffect::None
        }
        OverlayInputAction::Activate => {
            tree.open_actions();
            OverlayEffect::None
        }
        OverlayInputAction::EditText(edit) => match edit.plain_character() {
            Some('/') => {
                tree.begin_search();
                OverlayEffect::None
            }
            Some('f' | 'F') => {
                tree.cycle_filter();
                OverlayEffect::None
            }
            _ => OverlayEffect::None,
        },
        OverlayInputAction::MoveLeft => {
            tree.fold_or_select_previous_branch();
            OverlayEffect::None
        }
        OverlayInputAction::MoveRight => {
            tree.unfold_or_select_next_branch();
            OverlayEffect::None
        }
    }
}

fn activate_tree_action(tree: &mut TreeOverlay) -> OverlayEffect {
    if tree.selected_action() == TreeOverlayActionChoice::CustomSummary {
        tree.begin_custom_summary();
        return OverlayEffect::None;
    }
    if tree.selected_action() == TreeOverlayActionChoice::ForkSession {
        return tree
            .action_target()
            .map_or(OverlayEffect::None, OverlayEffect::ForkTree);
    }
    commit_tree_navigation(tree)
}

fn commit_tree_navigation(tree: &TreeOverlay) -> OverlayEffect {
    tree.navigation_selection()
        .map_or(OverlayEffect::None, OverlayEffect::NavigateTree)
}

fn handle_settings_key(
    settings: &mut SettingsOverlay,
    action: OverlayInputAction,
) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => OverlayEffect::Back,
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            settings.select_previous();
            OverlayEffect::None
        }
        OverlayInputAction::Next | OverlayInputAction::Tab => {
            settings.select_next();
            OverlayEffect::None
        }
        OverlayInputAction::MoveLeft => {
            let change = settings.decrease_selected();
            settings_effect(settings, change)
        }
        OverlayInputAction::MoveRight | OverlayInputAction::Activate => {
            let change = settings.increase_selected();
            settings_effect(settings, change)
        }
        OverlayInputAction::EditText(_)
        | OverlayInputAction::PageDown
        | OverlayInputAction::PageUp => OverlayEffect::None,
    }
}

fn settings_effect(settings: &SettingsOverlay, change: Option<SettingsChange>) -> OverlayEffect {
    match change {
        Some(SettingsChange::WebSearchProvider) => {
            OverlayEffect::SetWebSearchProvider(settings.web_search_provider)
        }
        Some(SettingsChange::Theme) => OverlayEffect::SetTheme(settings.theme_name.clone()),
        None => OverlayEffect::None,
    }
}

fn page(page_rows: usize) -> isize {
    isize::try_from(page_rows.max(1)).unwrap_or(isize::MAX)
}

fn handle_model_key(
    model: &mut ModelOverlay,
    action: OverlayInputAction,
    page_rows: usize,
) -> OverlayEffect {
    if let ModelPhase::Setup(login) = &mut model.phase {
        return match handle_setup_key(login, action) {
            SetupInput::Stay(effect) => effect,
            SetupInput::Leave(effect) => {
                model.leave_setup();
                effect
            }
        };
    }
    if matches!(model.phase, ModelPhase::Pending { .. }) {
        return if action == OverlayInputAction::Back {
            OverlayEffect::Back
        } else {
            OverlayEffect::None
        };
    }
    if let Some(scroll) = model.details {
        model.details = details_scroll(scroll, action, page_rows);
        return OverlayEffect::None;
    }
    match action {
        OverlayInputAction::Back => OverlayEffect::Back,
        OverlayInputAction::Previous => {
            model.move_selection(-1);
            OverlayEffect::None
        }
        OverlayInputAction::Next => {
            model.move_selection(1);
            OverlayEffect::None
        }
        OverlayInputAction::PageUp => {
            model.move_selection(-page(page_rows));
            OverlayEffect::None
        }
        OverlayInputAction::PageDown => {
            model.move_selection(page(page_rows));
            OverlayEffect::None
        }
        OverlayInputAction::Tab | OverlayInputAction::BackTab => {
            model.toggle_focus();
            OverlayEffect::None
        }
        OverlayInputAction::MoveLeft | OverlayInputAction::MoveRight => {
            if let Some(edit) = caret_edit(action) {
                model.apply_query_edit(edit);
            }
            OverlayEffect::None
        }
        OverlayInputAction::Activate => activate_model(model),
        OverlayInputAction::EditText(edit) => handle_model_text(model, edit),
    }
}

/// Printable text always edits the query; only Ctrl and function-key chords act.
fn handle_model_text(model: &mut ModelOverlay, edit: TextEdit) -> OverlayEffect {
    match (edit.ctrl_character(), edit.function_key()) {
        (Some('l'), _) => model.clear_query(),
        (Some('t'), _) => {
            if model.focus != ModelFocus::Models {
                model.info("Ctrl+T changes visibility in the Models list. Tab moves there.");
                return OverlayEffect::None;
            }
            return model
                .selected_model()
                .map_or(OverlayEffect::None, OverlayEffect::ToggleModelVisibility);
        }
        (_, Some(3)) => {
            if model.selected_row().is_some() {
                model.details = Some(0);
            }
        }
        (_, Some(4)) => model.toggle_show_hidden(),
        (_, Some(5)) => return OverlayEffect::RefreshProviderModels,
        (_, Some(6)) if model.reconfiguration().is_some() => {
            if model.focus == ModelFocus::Providers {
                model.begin_reconfiguration();
            } else {
                model.info("F6 changes provider setup in the Providers list. Tab moves there.");
            }
        }
        (_, Some(_)) => {}
        _ => model.apply_query_edit(edit),
    }
    OverlayEffect::None
}

fn activate_model(model: &mut ModelOverlay) -> OverlayEffect {
    if model.focus == ModelFocus::Models {
        let Some(choice) = model.selected_model() else {
            return OverlayEffect::None;
        };
        if model.is_hidden(&choice) {
            model.info("Hidden model. Ctrl+T to unhide");
            return OverlayEffect::None;
        }
        return OverlayEffect::SelectModel(choice);
    }
    let Some(row) = model.selected_row() else {
        return OverlayEffect::None;
    };
    let (key, status, has_models, reason) = (
        row.key.clone(),
        row.status,
        !row.models.is_empty(),
        row.empty_reason(),
    );
    match key {
        ProviderKey::Custom => {
            let login = model.custom_setup();
            model.begin_setup(login);
        }
        ProviderKey::Provider(_) if status == Some(ProviderStatus::Unconfigured) => {
            if let Some(spec) = model
                .selected_provider_entry()
                .and_then(|entry| entry.spec.clone())
            {
                model.begin_setup(LoginOverlay::for_provider(spec));
            }
        }
        _ if has_models => model.focus = ModelFocus::Models,
        _ => model.info(reason),
    }
    OverlayEffect::None
}

fn details_scroll(scroll: u16, action: OverlayInputAction, page_rows: usize) -> Option<u16> {
    let page = u16::try_from(page_rows.max(1)).unwrap_or(u16::MAX);
    match action {
        OverlayInputAction::Back => None,
        OverlayInputAction::Previous => Some(scroll.saturating_sub(1)),
        OverlayInputAction::Next => Some(scroll.saturating_add(1)),
        OverlayInputAction::PageUp => Some(scroll.saturating_sub(page)),
        OverlayInputAction::PageDown => Some(scroll.saturating_add(page)),
        _ => Some(scroll),
    }
}

fn handle_sessions_key(
    sessions: &mut SessionsOverlay,
    action: OverlayInputAction,
    page_rows: usize,
) -> OverlayEffect {
    if let Some(scroll) = sessions.details {
        sessions.details = details_scroll(scroll, action, page_rows);
        return OverlayEffect::None;
    }
    match action {
        OverlayInputAction::Back => OverlayEffect::Back,
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            sessions.select_previous();
            OverlayEffect::None
        }
        OverlayInputAction::Next | OverlayInputAction::Tab => {
            sessions.select_next();
            OverlayEffect::None
        }
        OverlayInputAction::PageUp => {
            sessions.move_selection(-page(page_rows));
            OverlayEffect::None
        }
        OverlayInputAction::PageDown => {
            sessions.move_selection(page(page_rows));
            OverlayEffect::None
        }
        OverlayInputAction::Activate => match sessions.selected_session() {
            Some(session) if sessions.is_current(&session) => {
                sessions.notice = Some("This session is already open".to_string());
                OverlayEffect::None
            }
            Some(session) => OverlayEffect::ResumeSession(session),
            None => OverlayEffect::None,
        },
        OverlayInputAction::EditText(edit) => match (edit.ctrl_character(), edit.function_key()) {
            (Some('l'), _) => {
                sessions.filter.clear();
                sessions.clamp_selection();
                OverlayEffect::SearchSessions
            }
            (_, Some(3)) => {
                if sessions.selected_session().is_some() {
                    sessions.details = Some(0);
                }
                OverlayEffect::None
            }
            (Some('a'), _) => {
                sessions.toggle_all_folders();
                OverlayEffect::ReloadSessions
            }
            (_, Some(5)) => OverlayEffect::ReloadSessions,
            (_, Some(_)) => OverlayEffect::None,
            _ => {
                let before = sessions.search_query();
                sessions.filter.apply_edit(edit);
                sessions.clamp_selection();
                if sessions.search_query() == before {
                    OverlayEffect::None
                } else {
                    OverlayEffect::SearchSessions
                }
            }
        },
        OverlayInputAction::MoveLeft | OverlayInputAction::MoveRight => {
            if let Some(edit) = caret_edit(action) {
                sessions.filter.apply_edit(edit);
            }
            OverlayEffect::None
        }
    }
}

enum SetupInput {
    Stay(OverlayEffect),
    Leave(OverlayEffect),
}

fn handle_setup_key(login: &mut LoginOverlay, action: OverlayInputAction) -> SetupInput {
    match login.stage {
        LoginStage::OAuthMethod => handle_login_oauth_method(login, action),
        LoginStage::OAuthBrowserCode => {
            SetupInput::Stay(handle_login_oauth_browser_code(login, action))
        }
        LoginStage::OAuthDeviceCode => {
            if action == OverlayInputAction::Back {
                login.open_oauth_method_picker();
                SetupInput::Stay(OverlayEffect::CancelChatGptOAuth)
            } else {
                SetupInput::Stay(OverlayEffect::None)
            }
        }
        LoginStage::ProviderApiKey => handle_login_api_key(login, action),
        LoginStage::CustomCredentials => handle_login_custom_credentials(login, action),
        LoginStage::Validating => match action {
            // A custom draft returns to its form; a native key is already saved, so browse.
            OverlayInputAction::Back if login.is_custom() => {
                login.open_custom_connection();
                login.pending_connection = None;
                SetupInput::Stay(OverlayEffect::None)
            }
            OverlayInputAction::Back => SetupInput::Leave(OverlayEffect::None),
            _ => SetupInput::Stay(OverlayEffect::None),
        },
    }
}

fn handle_login_oauth_method(login: &mut LoginOverlay, action: OverlayInputAction) -> SetupInput {
    let effect = match action {
        OverlayInputAction::Back => return SetupInput::Leave(OverlayEffect::None),
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            login.select_previous_oauth_method();
            OverlayEffect::None
        }
        OverlayInputAction::Next | OverlayInputAction::Tab => {
            login.select_next_oauth_method();
            OverlayEffect::None
        }
        OverlayInputAction::Activate => match login.oauth_method {
            OAuthLoginMethod::DeviceCode => OverlayEffect::BeginChatGptDeviceOAuth,
            OAuthLoginMethod::BrowserCode => OverlayEffect::StartChatGptBrowserOAuth,
        },
        _ => OverlayEffect::None,
    };
    SetupInput::Stay(effect)
}

fn handle_login_oauth_browser_code(
    login: &mut LoginOverlay,
    action: OverlayInputAction,
) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => {
            login.open_oauth_method_picker();
            OverlayEffect::CancelChatGptOAuth
        }
        OverlayInputAction::Activate => match login.entered_oauth_authorization_input() {
            Ok(input) => {
                if let (Some(verifier), expected_state) = (
                    login.oauth_authorization_verifier.clone(),
                    login.oauth_authorization_state.clone(),
                ) {
                    OverlayEffect::SubmitChatGptBrowserOAuth {
                        input,
                        verifier,
                        expected_state,
                    }
                } else {
                    login.error = Some("Start browser login before pasting a code".to_string());
                    OverlayEffect::None
                }
            }
            Err(error) => {
                login.error = Some(error);
                OverlayEffect::None
            }
        },
        OverlayInputAction::EditText(edit) => {
            login.api_key.apply_edit(edit);
            OverlayEffect::None
        }
        OverlayInputAction::MoveLeft | OverlayInputAction::MoveRight => {
            if let Some(edit) = caret_edit(action) {
                login.api_key.apply_edit(edit);
            }
            OverlayEffect::None
        }
        _ => OverlayEffect::None,
    }
}

fn handle_login_api_key(login: &mut LoginOverlay, action: OverlayInputAction) -> SetupInput {
    let effect = match action {
        OverlayInputAction::Back => return SetupInput::Leave(OverlayEffect::None),
        OverlayInputAction::Activate => OverlayEffect::SubmitSetup,
        OverlayInputAction::EditText(edit) => {
            login.api_key.apply_edit(edit);
            OverlayEffect::None
        }
        OverlayInputAction::MoveLeft | OverlayInputAction::MoveRight => {
            if let Some(edit) = caret_edit(action) {
                login.api_key.apply_edit(edit);
            }
            OverlayEffect::None
        }
        _ => OverlayEffect::None,
    };
    SetupInput::Stay(effect)
}

fn handle_login_custom_credentials(
    login: &mut LoginOverlay,
    action: OverlayInputAction,
) -> SetupInput {
    let effect = match action {
        OverlayInputAction::Back => return SetupInput::Leave(OverlayEffect::None),
        OverlayInputAction::Next | OverlayInputAction::BackTab | OverlayInputAction::Tab => {
            login.next_field();
            OverlayEffect::None
        }
        OverlayInputAction::Activate => OverlayEffect::SubmitSetup,
        OverlayInputAction::EditText(edit) => {
            login.active_editor_mut().apply_edit(edit);
            OverlayEffect::None
        }
        OverlayInputAction::MoveLeft | OverlayInputAction::MoveRight => {
            if let Some(edit) = caret_edit(action) {
                login.active_editor_mut().apply_edit(edit);
            }
            OverlayEffect::None
        }
        _ => OverlayEffect::None,
    };
    SetupInput::Stay(effect)
}
