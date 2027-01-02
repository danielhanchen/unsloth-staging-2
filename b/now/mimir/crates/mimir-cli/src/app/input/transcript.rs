// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::super::App;
use super::super::ui_action::{PromptInputAction, TranscriptExpansionInputAction};

impl App {
    pub(super) fn handle_transcript_expansion_action(
        &mut self,
        action: TranscriptExpansionInputAction,
    ) -> Option<PromptInputAction> {
        match action {
            TranscriptExpansionInputAction::Interrupt if self.state.view.is_streaming => {
                Some(PromptInputAction::Interrupt)
            }
            TranscriptExpansionInputAction::Interrupt => None,
            TranscriptExpansionInputAction::Back => {
                self.disarm_quit();
                self.state.view.text_selection.clear();
                self.state.close_transcript_expansion();
                None
            }
            TranscriptExpansionInputAction::ShowFullTranscript => {
                self.disarm_quit();
                self.state.show_full_session_transcript();
                self.state.scroll_to_bottom();
                None
            }
            TranscriptExpansionInputAction::Previous => {
                self.disarm_quit();
                self.state.scroll_up(1);
                None
            }
            TranscriptExpansionInputAction::Next => {
                self.disarm_quit();
                self.state.scroll_down(1);
                None
            }
            TranscriptExpansionInputAction::PageUp => {
                self.disarm_quit();
                self.state.scroll_up(10);
                None
            }
            TranscriptExpansionInputAction::PageDown => {
                self.disarm_quit();
                self.state.scroll_down(10);
                None
            }
            TranscriptExpansionInputAction::Home => {
                self.disarm_quit();
                self.state.scroll_to_top();
                None
            }
            TranscriptExpansionInputAction::End => {
                self.disarm_quit();
                self.state.scroll_to_bottom();
                None
            }
            TranscriptExpansionInputAction::BackTab => Some(PromptInputAction::BackTab),
        }
    }
}
