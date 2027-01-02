// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::{
    file_reference::{FileReferenceSearchSession, MentionSelection, checked_search_root},
    state::{AppState, InputMode, SubmittedPrompt, TextEdit},
    ui::clipboard,
};
use mimir_types::{ImageDetail, ImageSource};

use tokio_util::sync::CancellationToken;

use super::super::events::{AppEvent, Event};
use super::super::ui_action::PromptInputAction;
use super::super::{App, PendingComposerCompletion};

use crate::runtime::controller::MAX_PROMPT_IMAGES;

impl App {
    pub(super) async fn handle_prompt_action(&mut self, action: PromptInputAction) {
        if self.handle_mention_action(action) {
            return;
        }
        let direction = match action {
            PromptInputAction::Previous => Some(crate::ui::PromptVerticalDirection::Up),
            PromptInputAction::Next => Some(crate::ui::PromptVerticalDirection::Down),
            _ => None,
        };
        if let Some(direction) = direction
            && let Some((offset, preferred_column)) =
                crate::ui::prompt_vertical_target(&self.state.prompt, direction)
        {
            self.disarm_quit();
            self.state
                .move_prompt_cursor_visual(offset, preferred_column);
            self.refresh_mention_picker();
            return;
        }
        let effect = prompt_effect(DispatchState::from_app_state(&self.state), action);
        self.apply_prompt_effect(effect).await;
    }

    pub(in crate::app) fn show_keymaps(&mut self) {
        self.state.transcript.push_keymaps();
        self.state.scroll_to_bottom();
        self.state.request_redraw();
    }

    async fn submit_current_input(&mut self, queue: bool) {
        self.disarm_quit();
        if queue && self.state.is_shell_mode() {
            self.state.apply_prompt_edit(TextEdit::new(
                crate::state::TextEditKey::Tab,
                crate::state::TextEditModifiers::new(false, false, false),
            ));
            return;
        }
        if self.state.view.is_streaming && self.state.plan.review_finalization_pending() {
            return;
        }
        if self.transition_pending() {
            return;
        }
        if self.pending_shell_command.is_some() {
            return;
        }
        if self.pending_compression.is_some() {
            return;
        }

        if let Some(prompt) = self.state.prepare_input_submission() {
            if !self.prompt_submission_supported(&prompt) {
                return;
            }
            if self.session.runtime_state.is_none()
                && !self.state.is_shell_mode()
                && !prompt.text().trim_start().starts_with('/')
            {
                // The draft stays in the composer until a model can answer it.
                self.state.push_system(
                    "No model is set up yet. Choose one here; your message stays in the input box.",
                );
                self.open_model_settings();
                return;
            }

            if self.state.is_shell_mode() {
                self.state.commit_input_submission(&prompt);
                self.run_user_shell(prompt.text());
            } else {
                self.state.commit_input_submission(&prompt);
                if queue
                    && (self.controller().is_busy() || self.controller().has_queued_inputs())
                    && self
                        .controller()
                        .command_snapshot()
                        .ok()
                        .and_then(|catalog| catalog.accept(prompt.text()))
                        .is_none()
                {
                    self.enqueue_follow_up(
                        prompt,
                        crate::runtime::controller::InputDelivery::FollowUp,
                    );
                } else if self.controller().is_busy() {
                    self.submit_prompt(prompt).await;
                } else {
                    self.events.send(AppEvent::SubmitInput(prompt));
                }
            }
        } else if self.state.is_shell_mode() {
            self.run_user_shell("");
        }
    }

    fn prompt_submission_supported(&mut self, prompt: &SubmittedPrompt) -> bool {
        if !prompt.has_images() {
            return true;
        }
        if prompt.images().len() > MAX_PROMPT_IMAGES {
            return false;
        }
        if self.state.is_shell_mode() {
            return false;
        }
        if self.state.transcript.active_user_request().is_some() {
            return false;
        }
        if let Some(command) = self
            .controller()
            .command_snapshot()
            .expect("attached TUI session is active")
            .accept(prompt.text())
        {
            let result = command
                .map_err(|error| error.to_string())
                .and_then(|command| {
                    self.controller().validate_command_images(
                        &command,
                        prompt.clone().into_agent_input().images(),
                    )
                });
            if let Err(error) = result {
                self.state.push_system(error);
                return false;
            }
        }
        if self.session.runtime_state.is_none() {
            self.state
                .push_system("Connect a model before submitting images.");
            return false;
        }
        self.prompt_images_supported(prompt)
    }

    async fn apply_prompt_effect(&mut self, effect: Effect) {
        match effect {
            Effect::Ignore => {}
            Effect::DisarmQuit => self.disarm_quit(),
            Effect::OpenCommandMenu => {
                self.disarm_quit();
                self.open_command_menu();
            }
            Effect::OpenKeymaps => {
                self.disarm_quit();
                self.show_keymaps();
            }
            Effect::EnterShellMode => {
                self.disarm_quit();
                self.state.enter_shell_mode();
            }
            Effect::ExitInputMode => {
                self.disarm_quit();
                if self.state.is_shell_mode() {
                    self.state.exit_shell_mode();
                    self.set_input_mode(self.state.input_mode()).await;
                } else if self.state.is_plan_mode() {
                    self.toggle_plan_mode();
                }
            }
            Effect::CancelStream => {
                self.disarm_quit();
                self.events.send(AppEvent::Cancel);
            }
            Effect::ArmQuit => self.arm_quit(),
            Effect::ClearInput => {
                self.disarm_quit();
                self.state.clear_input();
            }
            Effect::OpenLatestTranscript => {
                self.disarm_quit();
                self.state.open_latest_assistant_transcript();
                self.state.scroll_to_bottom();
            }
            Effect::InsertNewline => {
                self.disarm_quit();
                self.state.insert_prompt_newline();
                self.state.mentions.close();
            }
            Effect::Submit => self.submit_current_input(false).await,
            Effect::Queue => self.submit_current_input(true).await,
            Effect::EditQueued => self.edit_latest_follow_up().await,

            Effect::PasteClipboard => self.paste_from_clipboard(),
            Effect::HistoryPrevious => {
                self.disarm_quit();
                self.state.history_previous();
            }
            Effect::HistoryNext => {
                self.disarm_quit();
                self.state.history_next();
            }
            Effect::ScrollUp(rows) => {
                self.disarm_quit();
                self.state.scroll_up(rows);
            }
            Effect::ScrollDown(rows) => {
                self.disarm_quit();
                self.state.scroll_down(rows);
            }
            Effect::ScrollToTop => {
                self.disarm_quit();
                self.state.scroll_to_top();
            }
            Effect::ScrollToBottom => {
                self.disarm_quit();
                self.state.scroll_to_bottom();
            }
            Effect::BackTab => self.handle_prompt_backtab().await,
            Effect::ApplyEdit(edit) => {
                self.disarm_quit();
                self.state.apply_prompt_edit(edit);
                if edit.mutation_kind().is_some() {
                    self.refresh_mention_picker();
                }
            }
        }
    }

    fn paste_from_clipboard(&mut self) {
        self.disarm_quit();
        if self.pending_clipboard_paste.is_some() {
            return;
        }

        let request_id = self.next_background_request_id();
        self.pending_clipboard_paste = Some(request_id);
        let sender = self.events.sender();
        tokio::task::spawn_blocking(move || {
            let result = clipboard::read_clipboard_image().map_err(|error| error.to_string());
            let _ = sender.send(Event::App(AppEvent::ClipboardPasteFinished {
                request_id,
                result,
            }));
        });
    }

    pub(crate) fn handle_clipboard_paste_finished(
        &mut self,
        request_id: u64,
        result: Result<clipboard::ClipboardImage, String>,
    ) {
        if self.pending_clipboard_paste != Some(request_id) {
            return;
        }
        self.pending_clipboard_paste = None;

        match result {
            Ok(image) => self.insert_clipboard_image(image),
            Err(error) => self.handle_clipboard_paste_error(&error),
        }
    }

    fn handle_clipboard_paste_error(&mut self, error: &str) {
        self.state.push_system(format!(
            "Paste failed: {error}. If Ctrl+V is reserved by your terminal, try Ctrl+Alt+V."
        ));
    }

    pub(super) fn insert_clipboard_image(&mut self, image: clipboard::ClipboardImage) {
        if self.state.prompt.image_count() >= MAX_PROMPT_IMAGES {
            return;
        }
        let source = image.into_source();
        self.state.insert_image(source);
        self.state.mentions.close();
    }

    fn handle_mention_action(&mut self, action: PromptInputAction) -> bool {
        if !self.state.mentions.is_active() {
            return false;
        }

        match action {
            PromptInputAction::Next => self.state.mentions.select_next(),
            PromptInputAction::Previous | PromptInputAction::BackTab => {
                self.state.mentions.select_previous();
            }
            PromptInputAction::Submit | PromptInputAction::Queue => self.accept_mention_selection(),
            PromptInputAction::Back => self.state.mentions.close(),
            PromptInputAction::OpenCommandMenu => {
                self.state.apply_prompt_edit(TextEdit::plain_char('/'));
                self.refresh_mention_picker();
            }
            PromptInputAction::OpenKeymaps => {
                self.state.apply_prompt_edit(TextEdit::plain_char('?'));
                self.refresh_mention_picker();
            }
            PromptInputAction::EnterShellMode => {
                self.state.apply_prompt_edit(TextEdit::plain_char('!'));
                self.refresh_mention_picker();
            }
            PromptInputAction::EditText(edit) if edit.is_tab() => {
                self.accept_mention_selection();
            }
            PromptInputAction::EditText(edit)
                if edit.is_plain_left() && !self.state.mentions.is_completion() =>
            {
                self.state.mentions.cycle_mode_previous();
                self.refresh_filesystem_mentions_for_active_mode();
            }
            PromptInputAction::EditText(edit)
                if edit.is_plain_right() && !self.state.mentions.is_completion() =>
            {
                self.state.mentions.cycle_mode_next();
                self.refresh_filesystem_mentions_for_active_mode();
            }
            PromptInputAction::EditText(edit) => {
                self.state.apply_prompt_edit(edit);
                self.refresh_mention_picker();
            }
            PromptInputAction::ClearInput => self.state.clear_input(),
            PromptInputAction::InsertNewline => {
                self.state.insert_prompt_newline();
                self.state.mentions.close();
            }
            PromptInputAction::Interrupt
            | PromptInputAction::EditQueued
            | PromptInputAction::OpenLatestTranscript
            | PromptInputAction::PasteClipboard
            | PromptInputAction::PageDown
            | PromptInputAction::PageUp
            | PromptInputAction::Home
            | PromptInputAction::End => return false,
        }
        self.disarm_quit();

        self.state.request_redraw();
        true
    }

    fn accept_mention_selection(&mut self) {
        let Some(selected) = self.state.mentions.selected_mention() else {
            self.state.mentions.close();
            return;
        };
        if let MentionSelection::Completion(candidate) = selected.selection {
            let revision = self.state.prompt.revision();
            if self
                .state
                .prompt
                .edit_draft(
                    revision,
                    candidate.range,
                    &candidate.replacement,
                    candidate.cursor,
                )
                .is_ok()
            {
                self.state.view.dirty = true;
            }
            self.state.mentions.close();
            return;
        }
        let Some(token) = self.state.mentions.active_token().cloned() else {
            return;
        };
        match selected.selection {
            MentionSelection::Skill(skill) => {
                self.state
                    .prompt
                    .insert_skill_mention(&token, &selected.display_name, &skill.meta);
                self.state.mentions.close();
            }
            MentionSelection::Subagent(subagent) => {
                self.state.prompt.insert_subagent_mention(&token, &subagent);
                self.state.mentions.close();
            }
            MentionSelection::File(selected) => {
                let suffix = token.line_range_suffix().to_string();
                let selected_kind = selected.kind;
                if selected_kind == mimir_agent::RunReferenceKind::File
                    && suffix.is_empty()
                    && self.attach_selected_image(&token, &selected)
                {
                    self.state.mentions.close();
                    return;
                }

                self.state
                    .prompt
                    .insert_reference(&token, selected.path, selected_kind, &suffix);
                if matches!(selected_kind, mimir_agent::RunReferenceKind::Directory) {
                    self.refresh_mention_picker();
                } else {
                    self.state.mentions.close();
                }
            }
            MentionSelection::Completion(_) => unreachable!("handled above"),
        }
    }

    fn attach_selected_image(
        &mut self,
        token: &crate::state::ReferenceToken,
        selected: &crate::file_reference::FileReferenceMatch,
    ) -> bool {
        let path = selected.root.join(&selected.path);
        if clipboard::validate_image_path(&path).is_err() {
            return false;
        }
        if self.state.prompt.image_count() >= MAX_PROMPT_IMAGES {
            return true;
        }
        let source = ImageSource::local_path(path.to_string_lossy(), Some(ImageDetail::High));
        if self
            .state
            .prompt
            .insert_image_at_token(token, source)
            .is_some()
        {
            self.state.view.dirty = true;
        }
        true
    }

    pub(in crate::app) fn refresh_mention_picker(&mut self) {
        if self.state.is_shell_mode() {
            self.state.mentions.close();
            self.mention_file_search = None;
            return;
        }
        let Some(token) = self.state.prompt.active_reference_token() else {
            self.state.mentions.close();
            self.mention_file_search = None;
            self.request_composer_completions();
            return;
        };
        let skills = crate::skills::skill_choices(&self.session.prompt_context);
        let plan_mode = self.state.is_plan_mode();
        let subagents = self
            .subagents
            .types()
            .into_iter()
            .filter(|definition| !plan_mode || definition.plan_eligible)
            .map(|definition| {
                crate::file_reference::SubagentMention::new(definition.name, definition.description)
            })
            .collect();
        let query_changed =
            self.state
                .mentions
                .open_or_update_with_catalog(token.clone(), skills, subagents);
        if query_changed
            && self.state.mentions.mode().accepts_filesystem()
            && let Some(search) = self.mention_file_search_session()
        {
            search.update_query(&token.search_query);
        }
        self.state.request_redraw();
    }

    fn request_composer_completions(&mut self) {
        self.cancel_composer_completion();
        if self.state.is_shell_mode() {
            return;
        }
        let Ok(draft) = self.state.prompt.draft_snapshot() else {
            return;
        };
        let session_id = self.session.config.id.clone();
        let broker = self.tui_broker().clone();
        let composer_draft = mimir_plugin::ComposerDraft {
            session_id: session_id.clone(),
            text: draft.text,
            cursor: draft.cursor,
            revision: draft.revision,
        };
        if !broker.composer_completion_available(&composer_draft) {
            if self.state.mentions.is_completion() {
                self.state.mentions.close();
            }
            return;
        }
        let request_id = self.next_background_request_id();
        let cancellation = CancellationToken::new();
        self.pending_composer_completion = Some(PendingComposerCompletion {
            request_id,
            revision: draft.revision,
            cancellation: cancellation.clone(),
        });
        let sender = self.events.sender();
        tokio::spawn(async move {
            let result = tokio::select! {
                () = cancellation.cancelled() => return,
                result = broker.complete_composer(composer_draft) => result,
            };
            let _ = sender.send(Event::App(AppEvent::ComposerCompletionsFinished {
                request_id,
                session_id,
                revision: draft.revision,
                result,
            }));
        });
    }

    pub(in crate::app) fn cancel_composer_completion(&mut self) {
        if let Some(pending) = self.pending_composer_completion.take() {
            pending.cancellation.cancel();
        }
    }

    pub(crate) fn handle_composer_completions_finished(
        &mut self,
        request_id: u64,
        session_id: &str,
        revision: u64,
        result: Option<Result<Vec<mimir_plugin::CompletionCandidate>, String>>,
    ) {
        if !self
            .pending_composer_completion
            .as_ref()
            .is_some_and(|pending| pending.request_id == request_id && pending.revision == revision)
            || session_id != self.session.config.id
            || self.state.prompt.revision() != revision
        {
            return;
        }
        self.cancel_composer_completion();
        match result {
            Some(Ok(candidates)) => self.state.mentions.open_completions(candidates),
            Some(Err(_)) | None => self.state.mentions.close(),
        }
        self.state.request_redraw();
    }

    fn refresh_filesystem_mentions_for_active_mode(&mut self) {
        if !self.state.mentions.mode().accepts_filesystem() {
            self.state.request_redraw();
            return;
        }
        let Some(token) = self.state.mentions.active_token().cloned() else {
            self.state.request_redraw();
            return;
        };
        if let Some(search) = self.mention_file_search_session() {
            search.update_query(&token.search_query);
        }
        self.state.request_redraw();
    }

    fn mention_file_search_session(&mut self) -> Option<&FileReferenceSearchSession> {
        if self.mention_file_search.is_none() {
            let root = checked_search_root(&self.session.config.cwd).ok()?;
            let sender = self.events.sender();
            let notify = std::sync::Arc::new(move || {
                let _ = sender.send(Event::App(AppEvent::MentionSearchUpdated));
            });
            self.mention_file_search = Some(FileReferenceSearchSession::new(root, notify));
        }
        self.mention_file_search.as_ref()
    }

    async fn handle_prompt_backtab(&mut self) {
        if !self.state.view.is_streaming {
            self.disarm_quit();
            if self.state.is_shell_mode() {
                self.set_input_mode(InputMode::Chat).await;
                self.state.clear_input();
            } else {
                self.toggle_plan_mode();
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DispatchState {
    activity: Activity,
    text: PromptText,
    history: HistoryAccess,
    mode: InputMode,
}

impl DispatchState {
    fn from_app_state(state: &AppState) -> Self {
        let history = if state.is_browsing_input_history() {
            HistoryAccess::Browsing
        } else if state.can_browse_input_history() {
            HistoryAccess::Available
        } else {
            HistoryAccess::Unavailable
        };

        let activity = if state.view.is_cancelling_stream() {
            Activity::Cancelling
        } else if state.view.is_streaming {
            Activity::Streaming
        } else {
            Activity::Idle
        };

        Self {
            activity,
            text: if state.input_is_empty() {
                PromptText::Empty
            } else {
                PromptText::Present
            },
            history,
            mode: state.input_mode(),
        }
    }

    const fn prompt_is_empty(self) -> bool {
        matches!(self.text, PromptText::Empty)
    }

    const fn prompt_has_text(self) -> bool {
        matches!(self.text, PromptText::Present)
    }

    const fn is_shell_mode(self) -> bool {
        matches!(self.mode, InputMode::Shell)
    }

    const fn is_idle(self) -> bool {
        matches!(self.activity, Activity::Idle)
    }

    const fn can_exit_mode(self) -> bool {
        self.is_idle() && self.prompt_is_empty() && !matches!(self.mode, InputMode::Chat)
    }

    const fn can_browse_history(self) -> bool {
        matches!(
            self.history,
            HistoryAccess::Available | HistoryAccess::Browsing
        )
    }

    const fn is_browsing_history(self) -> bool {
        matches!(self.history, HistoryAccess::Browsing)
    }

    const fn scrolls_with_line_navigation(self) -> bool {
        matches!(self.activity, Activity::Streaming | Activity::Cancelling)
            || self.prompt_is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Activity {
    Idle,
    Cancelling,
    Streaming,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PromptText {
    Empty,
    Present,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HistoryAccess {
    Unavailable,
    Available,
    Browsing,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Effect {
    ApplyEdit(TextEdit),
    ArmQuit,
    BackTab,
    CancelStream,
    ClearInput,
    DisarmQuit,
    EnterShellMode,
    ExitInputMode,
    HistoryNext,
    HistoryPrevious,
    Ignore,
    InsertNewline,
    OpenCommandMenu,
    OpenKeymaps,

    PasteClipboard,

    OpenLatestTranscript,
    ScrollDown(u16),
    ScrollToBottom,
    ScrollToTop,
    ScrollUp(u16),
    Submit,
    Queue,
    EditQueued,
}

fn prompt_effect(state: DispatchState, action: PromptInputAction) -> Effect {
    match action {
        PromptInputAction::OpenCommandMenu => command_menu_effect(state),
        PromptInputAction::OpenKeymaps => {
            if state.prompt_is_empty() && !state.is_shell_mode() {
                Effect::OpenKeymaps
            } else {
                Effect::ApplyEdit(TextEdit::plain_char('?'))
            }
        }
        PromptInputAction::EnterShellMode => shell_mode_effect(state),
        PromptInputAction::Interrupt if state.prompt_has_text() => Effect::ClearInput,
        PromptInputAction::Back | PromptInputAction::Interrupt
            if matches!(state.activity, Activity::Cancelling | Activity::Streaming) =>
        {
            Effect::CancelStream
        }
        PromptInputAction::Back if state.can_exit_mode() => Effect::ExitInputMode,
        PromptInputAction::EditText(edit) if state.can_exit_mode() && edit.is_backspace() => {
            Effect::ExitInputMode
        }
        PromptInputAction::Interrupt if state.prompt_is_empty() => Effect::ArmQuit,
        PromptInputAction::ClearInput => Effect::ClearInput,
        PromptInputAction::OpenLatestTranscript => Effect::OpenLatestTranscript,

        PromptInputAction::PasteClipboard => Effect::PasteClipboard,

        PromptInputAction::InsertNewline => Effect::InsertNewline,
        PromptInputAction::Submit => Effect::Submit,
        PromptInputAction::Queue => Effect::Queue,
        PromptInputAction::EditQueued => Effect::EditQueued,
        PromptInputAction::Previous if state.can_browse_history() => Effect::HistoryPrevious,
        PromptInputAction::Next if state.is_browsing_history() => Effect::HistoryNext,
        PromptInputAction::Previous if state.scrolls_with_line_navigation() => Effect::ScrollUp(1),
        PromptInputAction::Next if state.scrolls_with_line_navigation() => Effect::ScrollDown(1),
        PromptInputAction::PageUp => Effect::ScrollUp(10),
        PromptInputAction::PageDown => Effect::ScrollDown(10),
        PromptInputAction::Home => Effect::ScrollToTop,
        PromptInputAction::End => Effect::ScrollToBottom,
        PromptInputAction::BackTab => Effect::BackTab,
        PromptInputAction::EditText(edit) => Effect::ApplyEdit(edit),
        PromptInputAction::Back => Effect::DisarmQuit,
        _ => Effect::Ignore,
    }
}

fn command_menu_effect(state: DispatchState) -> Effect {
    if state.prompt_is_empty() {
        Effect::OpenCommandMenu
    } else {
        Effect::ApplyEdit(TextEdit::plain_char('/'))
    }
}

fn shell_mode_effect(state: DispatchState) -> Effect {
    if !state.is_idle() {
        return Effect::Ignore;
    }
    if state.prompt_is_empty() && !state.is_shell_mode() {
        Effect::EnterShellMode
    } else {
        Effect::ApplyEdit(TextEdit::plain_char('!'))
    }
}
