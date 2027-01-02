// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::state::{
    InputSurface, OverlayInputAction, PlanControlFocus, TextEdit, TextEditKey, TextEditModifiers,
};
use ratatui::termina::event::{KeyCode, KeyEvent, Modifiers as KeyModifiers};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UiAction {
    Global(GlobalAction),
    Overlay(OverlayInputAction),
    UserRequest(UserRequestInputAction),
    PlanReview(PlanReviewInputAction),
    PlanView(PlanViewInputAction),
    TranscriptExpansion(TranscriptExpansionInputAction),
    Prompt(PromptInputAction),
    Ignore,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GlobalAction {
    OpenCommands,
    InterruptOrQuit,
    TogglePlanView,
    ToggleDetails,
    ToggleWarnings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UserRequestInputAction {
    AddNotes,
    Back,
    Digit(char),
    EditText(TextEdit),
    InsertNewline,
    Interrupt,
    Next,
    Previous,
    Submit,
    ToggleHighlighted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlanReviewInputAction {
    Activate,
    FocusActions,
    FocusPrompt,
    Next,
    NextOrFocusPrompt,
    Previous,
    Select(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlanViewInputAction {
    End,
    FocusActions,
    FocusPrompt,
    Home,
    MoveLeft,
    MoveRight,
    Next,
    PageDown,
    PageUp,
    Previous,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TranscriptExpansionInputAction {
    Back,
    BackTab,
    End,
    Home,
    Interrupt,
    Next,
    PageDown,
    PageUp,
    Previous,
    ShowFullTranscript,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PromptInputAction {
    Back,
    BackTab,
    ClearInput,
    EditText(TextEdit),
    End,
    EnterShellMode,
    Home,
    InsertNewline,
    Interrupt,
    Next,
    OpenCommandMenu,
    OpenLatestTranscript,
    OpenKeymaps,

    PasteClipboard,
    PageDown,
    PageUp,
    Previous,
    Submit,
    Queue,
    EditQueued,
}

fn ctrl_c_is_global(surface: InputSurface, key_event: KeyEvent) -> bool {
    if !key_event.modifiers.contains(KeyModifiers::CONTROL)
        || !matches!(key_event.code, KeyCode::Char('c' | 'C'))
    {
        return false;
    }

    !matches!(
        surface,
        InputSurface::Prompt
            | InputSurface::UserRequest
            | InputSurface::PlanReview { .. }
            | InputSurface::PlanView {
                controls_visible: true,
                ..
            }
    )
}

fn paste_shortcut_is_prompt_action(surface: InputSurface, key_event: KeyEvent) -> bool {
    if !key_event.modifiers.contains(KeyModifiers::CONTROL)
        || !matches!(key_event.code, KeyCode::Char('v' | 'V'))
    {
        return false;
    }

    matches!(
        surface,
        InputSurface::Prompt
            | InputSurface::UserRequest
            | InputSurface::PlanReview { .. }
            | InputSurface::PlanView {
                controls_visible: true,
                ..
            }
            | InputSurface::TreeOverlay
            | InputSurface::CommandMenu
    )
}

impl UiAction {
    pub(crate) fn from_key(surface: InputSurface, key_event: KeyEvent) -> Self {
        if ctrl_c_is_global(surface, key_event) {
            return Self::Global(GlobalAction::InterruptOrQuit);
        }

        if paste_shortcut_is_prompt_action(surface, key_event) {
            return Self::Prompt(PromptInputAction::PasteClipboard);
        }

        if key_event.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key_event.code, KeyCode::Char('k' | 'K'))
        {
            return Self::Global(GlobalAction::OpenCommands);
        }

        if key_event.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key_event.code, KeyCode::Char('p' | 'P'))
        {
            return Self::Global(GlobalAction::TogglePlanView);
        }

        if key_event.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key_event.code, KeyCode::Char('o' | 'O'))
        {
            return Self::Global(GlobalAction::ToggleDetails);
        }

        if key_event.code == KeyCode::Function(2) {
            return Self::Global(GlobalAction::ToggleWarnings);
        }

        match surface {
            InputSurface::Overlay | InputSurface::CommandMenu => overlay_action(key_event),
            InputSurface::UserRequest => user_request_action(key_event),
            InputSurface::TreeOverlay => tree_overlay_action(key_event),
            InputSurface::PlanReview {
                plan_view_open,
                prompt_empty,
                focus,
            } => plan_review_action(key_event, plan_view_open, prompt_empty, focus),
            InputSurface::PlanView {
                prompt_empty,
                focus,
                controls_visible,
            } => plan_view_action(key_event, prompt_empty, focus, controls_visible),
            InputSurface::TranscriptExpansion => transcript_expansion_action(key_event),
            InputSurface::Prompt => prompt_action(key_event),
        }
    }
}

fn tree_overlay_action(key_event: KeyEvent) -> UiAction {
    let action = match key_event.code {
        KeyCode::Escape => OverlayInputAction::Back,
        KeyCode::Up => OverlayInputAction::Previous,
        KeyCode::Down => OverlayInputAction::Next,
        KeyCode::Tab => OverlayInputAction::Tab,
        KeyCode::BackTab => OverlayInputAction::BackTab,
        KeyCode::Left => OverlayInputAction::MoveLeft,
        KeyCode::Right => OverlayInputAction::MoveRight,
        KeyCode::PageUp => OverlayInputAction::PageUp,
        KeyCode::PageDown => OverlayInputAction::PageDown,
        KeyCode::Enter if key_event.modifiers.is_empty() => OverlayInputAction::Activate,
        _ => OverlayInputAction::EditText(text_edit(key_event)),
    };
    UiAction::Overlay(action)
}

fn user_request_action(key_event: KeyEvent) -> UiAction {
    let action = match key_event.code {
        _ if is_newline_key(key_event) => UserRequestInputAction::InsertNewline,
        KeyCode::Enter => UserRequestInputAction::Submit,
        KeyCode::Tab => UserRequestInputAction::AddNotes,
        KeyCode::Escape => UserRequestInputAction::Back,
        KeyCode::Char('c' | 'C') if key_event.modifiers.contains(KeyModifiers::CONTROL) => {
            UserRequestInputAction::Interrupt
        }
        KeyCode::Char(' ') => UserRequestInputAction::ToggleHighlighted,
        KeyCode::Char(ch) if ch.is_ascii_digit() && ch != '0' => UserRequestInputAction::Digit(ch),
        KeyCode::Down => UserRequestInputAction::Next,
        KeyCode::Up => UserRequestInputAction::Previous,
        _ => UserRequestInputAction::EditText(text_edit(key_event)),
    };
    UiAction::UserRequest(action)
}

fn overlay_action(key_event: KeyEvent) -> UiAction {
    let action = match key_event.code {
        KeyCode::Escape => OverlayInputAction::Back,
        KeyCode::Up => OverlayInputAction::Previous,
        KeyCode::Down => OverlayInputAction::Next,
        KeyCode::Tab => OverlayInputAction::Tab,
        KeyCode::BackTab => OverlayInputAction::BackTab,
        KeyCode::Left => OverlayInputAction::MoveLeft,
        KeyCode::Right => OverlayInputAction::MoveRight,

        KeyCode::PageUp => OverlayInputAction::PageUp,
        KeyCode::PageDown => OverlayInputAction::PageDown,
        KeyCode::Enter => OverlayInputAction::Activate,
        _ => OverlayInputAction::EditText(text_edit(key_event)),
    };
    UiAction::Overlay(action)
}

fn plan_review_action(
    key_event: KeyEvent,
    plan_view_open: bool,
    prompt_empty: bool,
    focus: PlanControlFocus,
) -> UiAction {
    if plan_view_open && let Some(action) = plan_view_review_action(key_event, prompt_empty) {
        return UiAction::PlanView(action);
    }

    match focus {
        PlanControlFocus::Actions if prompt_empty => {
            plan_review_actions_action(key_event, plan_view_open)
        }
        PlanControlFocus::Actions | PlanControlFocus::Prompt => {
            plan_review_prompt_action(key_event, prompt_empty)
        }
    }
}

fn plan_review_actions_action(key_event: KeyEvent, plan_view_open: bool) -> UiAction {
    let action = match key_event.code {
        KeyCode::Escape => PlanReviewInputAction::FocusPrompt,
        KeyCode::Up => PlanReviewInputAction::Previous,
        KeyCode::Down => PlanReviewInputAction::NextOrFocusPrompt,
        KeyCode::BackTab if !plan_view_open => PlanReviewInputAction::Previous,
        KeyCode::Tab if !plan_view_open => PlanReviewInputAction::Next,
        KeyCode::Enter => PlanReviewInputAction::Activate,
        KeyCode::Char(ch) if ch.is_ascii_digit() && ch != '0' => {
            PlanReviewInputAction::Select(nonzero_digit_index(ch))
        }
        _ => return prompt_action(key_event),
    };
    UiAction::PlanReview(action)
}

fn plan_review_prompt_action(key_event: KeyEvent, prompt_empty: bool) -> UiAction {
    let action = match key_event.code {
        KeyCode::Escape => Some(PlanReviewInputAction::FocusPrompt),
        KeyCode::Up | KeyCode::BackTab if prompt_empty => Some(PlanReviewInputAction::FocusActions),
        KeyCode::Enter if prompt_empty => Some(PlanReviewInputAction::Activate),
        _ => None,
    };
    if let Some(action) = action {
        return UiAction::PlanReview(action);
    }
    prompt_action(key_event)
}

fn plan_view_review_action(key_event: KeyEvent, prompt_empty: bool) -> Option<PlanViewInputAction> {
    let action = match key_event.code {
        KeyCode::Tab => PlanViewInputAction::MoveRight,
        KeyCode::Right if prompt_empty => PlanViewInputAction::MoveRight,
        KeyCode::BackTab => PlanViewInputAction::MoveLeft,
        KeyCode::Left if prompt_empty => PlanViewInputAction::MoveLeft,
        KeyCode::PageUp => PlanViewInputAction::PageUp,
        KeyCode::PageDown => PlanViewInputAction::PageDown,
        KeyCode::Home => PlanViewInputAction::Home,
        KeyCode::End => PlanViewInputAction::End,
        _ => return None,
    };
    Some(action)
}

fn plan_view_action(
    key_event: KeyEvent,
    prompt_empty: bool,
    focus: PlanControlFocus,
    controls_visible: bool,
) -> UiAction {
    if !controls_visible {
        return plan_view_navigation_action(key_event);
    }

    match focus {
        PlanControlFocus::Actions if prompt_empty => plan_view_actions_action(key_event),
        PlanControlFocus::Actions | PlanControlFocus::Prompt => {
            plan_view_prompt_action(key_event, prompt_empty)
        }
    }
}

fn plan_view_actions_action(key_event: KeyEvent) -> UiAction {
    let action = match key_event.code {
        KeyCode::Escape | KeyCode::Down => PlanViewInputAction::FocusPrompt,
        KeyCode::Enter => return UiAction::Global(GlobalAction::TogglePlanView),
        KeyCode::Up => PlanViewInputAction::Previous,
        _ => match plan_view_review_action(key_event, true) {
            Some(action) => action,
            None => return prompt_action(key_event),
        },
    };
    UiAction::PlanView(action)
}

fn plan_view_prompt_action(key_event: KeyEvent, prompt_empty: bool) -> UiAction {
    let action = match key_event.code {
        KeyCode::Escape => Some(PlanViewInputAction::FocusPrompt),
        KeyCode::Up | KeyCode::BackTab if prompt_empty => Some(PlanViewInputAction::FocusActions),
        KeyCode::Down if prompt_empty => Some(PlanViewInputAction::Next),
        _ => plan_view_review_action(key_event, prompt_empty),
    };
    if let Some(action) = action {
        return UiAction::PlanView(action);
    }
    prompt_action(key_event)
}

fn plan_view_navigation_action(key_event: KeyEvent) -> UiAction {
    let action = match key_event.code {
        KeyCode::Tab | KeyCode::Right => PlanViewInputAction::MoveRight,
        KeyCode::BackTab | KeyCode::Left => PlanViewInputAction::MoveLeft,
        KeyCode::Up => PlanViewInputAction::Previous,
        KeyCode::Down => PlanViewInputAction::Next,
        KeyCode::PageUp => PlanViewInputAction::PageUp,
        KeyCode::PageDown => PlanViewInputAction::PageDown,
        KeyCode::Home => PlanViewInputAction::Home,
        KeyCode::End => PlanViewInputAction::End,
        _ => return UiAction::Ignore,
    };
    UiAction::PlanView(action)
}

pub(super) fn nonzero_digit_index(ch: char) -> usize {
    usize::try_from(ch.to_digit(10).unwrap_or(1).saturating_sub(1)).unwrap_or_default()
}

fn transcript_expansion_action(key_event: KeyEvent) -> UiAction {
    let action = match (key_event.modifiers, key_event.code) {
        (modifiers, KeyCode::Char('c' | 'C')) if modifiers.contains(KeyModifiers::CONTROL) => {
            TranscriptExpansionInputAction::Interrupt
        }
        (modifiers, KeyCode::Char('n' | 'N')) if modifiers.contains(KeyModifiers::CONTROL) => {
            TranscriptExpansionInputAction::ShowFullTranscript
        }
        (_, KeyCode::Escape) => TranscriptExpansionInputAction::Back,
        (_, KeyCode::BackTab) => TranscriptExpansionInputAction::BackTab,
        (_, KeyCode::Up) => TranscriptExpansionInputAction::Previous,
        (_, KeyCode::Down) => TranscriptExpansionInputAction::Next,
        (_, KeyCode::PageUp) => TranscriptExpansionInputAction::PageUp,
        (_, KeyCode::PageDown) => TranscriptExpansionInputAction::PageDown,
        (_, KeyCode::Home) => TranscriptExpansionInputAction::Home,
        (_, KeyCode::End) => TranscriptExpansionInputAction::End,
        _ => return UiAction::Ignore,
    };
    UiAction::TranscriptExpansion(action)
}

fn prompt_action(key_event: KeyEvent) -> UiAction {
    let action = match (key_event.modifiers, key_event.code) {
        (_, KeyCode::Char('/')) => PromptInputAction::OpenCommandMenu,
        (_, KeyCode::Char('!')) => PromptInputAction::EnterShellMode,
        (modifiers, KeyCode::Char('?'))
            if !modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
        {
            PromptInputAction::OpenKeymaps
        }
        (modifiers, KeyCode::Char('c' | 'C')) if modifiers.contains(KeyModifiers::CONTROL) => {
            PromptInputAction::Interrupt
        }
        (modifiers, KeyCode::Char('u' | 'U')) if modifiers.contains(KeyModifiers::CONTROL) => {
            PromptInputAction::ClearInput
        }
        (modifiers, KeyCode::Char('v' | 'V')) if modifiers.contains(KeyModifiers::CONTROL) => {
            PromptInputAction::PasteClipboard
        }

        (modifiers, KeyCode::Char('t' | 'T')) if modifiers.contains(KeyModifiers::CONTROL) => {
            PromptInputAction::OpenLatestTranscript
        }
        _ if is_newline_key(key_event) => PromptInputAction::InsertNewline,
        (_, KeyCode::Enter) => PromptInputAction::Submit,
        (modifiers, KeyCode::Tab) if modifiers.is_empty() => PromptInputAction::Queue,
        (modifiers, KeyCode::Left) if modifiers == KeyModifiers::SHIFT => {
            PromptInputAction::EditQueued
        }
        (modifiers, KeyCode::Up) if modifiers == KeyModifiers::ALT => PromptInputAction::EditQueued,
        (_, KeyCode::BackTab) => PromptInputAction::BackTab,
        (_, KeyCode::Escape) => PromptInputAction::Back,
        (_, KeyCode::Up) => PromptInputAction::Previous,
        (_, KeyCode::Down) => PromptInputAction::Next,
        (_, KeyCode::PageUp) => PromptInputAction::PageUp,
        (_, KeyCode::PageDown) => PromptInputAction::PageDown,
        (_, KeyCode::Home) => PromptInputAction::Home,
        (_, KeyCode::End) => PromptInputAction::End,
        _ => PromptInputAction::EditText(text_edit(key_event)),
    };
    UiAction::Prompt(action)
}

fn is_newline_key(key_event: KeyEvent) -> bool {
    (matches!(key_event.code, KeyCode::Enter)
        && (key_event.modifiers.contains(KeyModifiers::ALT)
            || key_event.modifiers.contains(KeyModifiers::SHIFT)))
        || (matches!(key_event.code, KeyCode::Char('j' | 'J'))
            && key_event.modifiers.contains(KeyModifiers::CONTROL))
}

fn text_edit(key_event: KeyEvent) -> TextEdit {
    TextEdit::new(
        text_edit_key_from_code(key_event.code),
        text_edit_modifiers(key_event.modifiers),
    )
}

const fn text_edit_modifiers(modifiers: KeyModifiers) -> TextEditModifiers {
    TextEditModifiers::new(
        modifiers.contains(KeyModifiers::CONTROL),
        modifiers.contains(KeyModifiers::ALT),
        modifiers.contains(KeyModifiers::SHIFT),
    )
}

const fn text_edit_key_from_code(code: KeyCode) -> TextEditKey {
    match code {
        KeyCode::Backspace => TextEditKey::Backspace,
        KeyCode::Enter => TextEditKey::Enter,
        KeyCode::Left => TextEditKey::Left,
        KeyCode::Right => TextEditKey::Right,
        KeyCode::Up => TextEditKey::Up,
        KeyCode::Down => TextEditKey::Down,
        KeyCode::Home => TextEditKey::Home,
        KeyCode::End => TextEditKey::End,
        KeyCode::PageUp => TextEditKey::PageUp,
        KeyCode::PageDown => TextEditKey::PageDown,
        KeyCode::Tab | KeyCode::BackTab => TextEditKey::Tab,
        KeyCode::Delete => TextEditKey::Delete,
        KeyCode::Function(number) => TextEditKey::F(number),
        KeyCode::Char(character) => TextEditKey::Char(character),
        KeyCode::Null
        | KeyCode::Escape
        | KeyCode::Insert
        | KeyCode::CapsLock
        | KeyCode::ScrollLock
        | KeyCode::NumLock
        | KeyCode::PrintScreen
        | KeyCode::Pause
        | KeyCode::Menu
        | KeyCode::KeypadBegin
        | KeyCode::Media(_)
        | KeyCode::Modifier(_) => TextEditKey::Null,
    }
}
