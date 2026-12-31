// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{ActiveRequest, ToolIdTracker};
use crate::state::conversation::{ToolCall, ToolStartedUpdate};
use mimir_tools::ask_user::AskUserResponse;

#[derive(Debug, Clone, Default)]
pub(super) struct ActiveRequests {
    requests: Vec<ActiveRequest>,
    ids: ToolIdTracker,
    /// Questions answered from the request list, by request ID, until their tool is known.
    answered: Vec<(String, AskUserResponse)>,
}

impl ActiveRequests {
    pub(super) fn is_empty(&self) -> bool {
        self.requests.is_empty()
    }

    pub(super) fn requests(&self) -> &[ActiveRequest] {
        &self.requests
    }

    pub(super) fn current(&self) -> Option<&ActiveRequest> {
        self.requests.first()
    }

    fn current_mut(&mut self) -> Option<&mut ActiveRequest> {
        self.requests.first_mut()
    }

    pub(super) fn select_next_option(&mut self) -> bool {
        self.current_mut()
            .is_some_and(ActiveRequest::select_next_current_option)
    }

    pub(super) fn select_previous_option(&mut self) -> bool {
        self.current_mut()
            .is_some_and(ActiveRequest::select_previous_current_option)
    }

    pub(super) fn select_option(&mut self, index: usize) -> bool {
        self.current_mut()
            .is_some_and(|request| request.select_current_option(index))
    }

    pub(super) fn select_highlighted_option(&mut self) -> bool {
        self.current_mut()
            .is_some_and(ActiveRequest::select_highlighted_option)
    }

    pub(super) fn selected_response(&self) -> Option<AskUserResponse> {
        self.current()?.selected_response()
    }

    pub(super) fn complete_current(&mut self, response: AskUserResponse) -> Option<ToolCall> {
        let request = (!self.requests.is_empty()).then(|| self.requests.remove(0))?;
        let id = request.id().to_string();
        self.ids.complete(&id);
        Some(request.into_completed_tool(response))
    }

    pub(super) fn keep_answer(&mut self, request_id: String, response: AskUserResponse) {
        self.answered.push((request_id, response));
    }

    /// The tool of a question that was answered before its start event arrived.
    pub(super) fn complete_answered(
        &mut self,
        tool_call_id: &str,
        request_id: &str,
    ) -> Option<ToolCall> {
        let request = self
            .requests
            .iter()
            .position(|request| request.id() == tool_call_id)?;
        let answer = self.answered.iter().position(|(id, _)| id == request_id)?;
        let (_, response) = self.answered.remove(answer);
        self.ids.complete(tool_call_id);
        Some(self.requests.remove(request).into_completed_tool(response))
    }

    pub(super) fn commit_current_answer(&mut self) -> bool {
        self.current_mut()
            .is_some_and(ActiveRequest::commit_current_answer)
    }

    pub(super) fn move_to_next_question(&mut self) -> bool {
        self.current_mut()
            .is_some_and(ActiveRequest::move_to_next_question)
    }

    pub(super) fn move_to_previous_question(&mut self) -> bool {
        self.current_mut()
            .is_some_and(ActiveRequest::move_to_previous_question)
    }

    pub(super) fn move_to_first_unanswered_question(&mut self) -> bool {
        self.current_mut().is_some_and(|request| {
            request
                .first_unanswered_question_index()
                .is_some_and(|index| request.move_to_question(index))
        })
    }

    pub(super) fn set_current_freeform_answer(&mut self, answer: String) -> bool {
        let Some(request) = self.current_mut() else {
            return false;
        };
        if request.current_freeform_answer() == answer {
            return false;
        }
        request.set_current_freeform_answer(answer);
        true
    }

    pub(super) fn show_notes(&mut self) -> bool {
        self.current_mut().is_some_and(ActiveRequest::show_notes)
    }

    pub(super) fn clear_notes_view(&mut self) -> bool {
        self.current_mut()
            .is_some_and(ActiveRequest::clear_notes_view)
    }

    pub(super) fn ready(&mut self, tool_call_id: &str, request_id: &str) -> bool {
        if let Some(restored_index) = self.requests.iter().position(|request| {
            request.id() != tool_call_id && request.request_id() == Some(request_id)
        }) && self
            .requests
            .iter()
            .any(|request| request.id() == tool_call_id)
        {
            let mut restored = self.requests.remove(restored_index);
            let index = self
                .requests
                .iter()
                .position(|request| request.id() == tool_call_id)
                .unwrap();
            restored.bind_tool(self.requests.remove(index));
            self.requests.insert(index, restored);
        }
        let Some(request) = self
            .requests
            .iter_mut()
            .find(|request| request.id() == tool_call_id)
        else {
            return false;
        };
        request.request_id = Some(request_id.to_string());
        true
    }

    pub(super) fn start_tool(&mut self, update: ToolStartedUpdate) -> bool {
        if self.ids.has_seen(&update.id) {
            return false;
        }

        self.ids.track(&update.id);
        self.requests.push(ActiveRequest::from_tool_start(update));
        true
    }

    pub(super) fn start_approval(&mut self, update: ToolStartedUpdate) -> bool {
        if !self.start_tool(update) {
            return false;
        }
        self.requests
            .last_mut()
            .expect("just added approval")
            .transient = true;
        let request = self.requests.last_mut().expect("just added approval");
        request.request_id = Some(request.id().to_string());
        true
    }

    /// A question whose request is not known yet stays.
    pub(super) fn sync(
        &mut self,
        pending: impl IntoIterator<Item = (ToolStartedUpdate, Option<String>)>,
    ) -> bool {
        let pending = pending.into_iter().collect::<Vec<_>>();
        let before = self.requests.len();
        self.requests.retain(|request| {
            request
                .request_id()
                .is_none_or(|id| pending.iter().any(|(update, _)| update.id == id))
        });
        let mut changed = before != self.requests.len();
        for (update, child) in pending {
            if self
                .requests
                .iter()
                .any(|request| request.request_id() == Some(update.id.as_str()))
            {
                continue;
            }
            if self.start_approval(update) {
                self.requests.last_mut().expect("just added approval").child = child;
                changed = true;
            }
        }
        changed
    }

    pub(super) fn finish_tool(&mut self, id: &str) -> bool {
        if !self.ids.has_seen(id) || self.ids.is_completed(id) {
            return false;
        }
        if let Some(index) = self.requests.iter().position(|request| request.id() == id) {
            self.requests.remove(index);
        }
        self.ids.complete(id);
        true
    }

    pub(super) fn settle_restored_question(&mut self) -> bool {
        let before = self.requests.len();
        self.requests
            .retain(|request| !request.is_restored_question());
        before != self.requests.len()
    }

    pub(super) fn dismiss(&mut self) -> bool {
        if self.requests.is_empty() {
            return false;
        }

        self.requests.clear();
        true
    }

    pub(super) fn clear(&mut self) {
        self.requests.clear();
        self.ids.clear();
        self.answered.clear();
    }

    pub(super) fn has_seen_tool_id(&self, id: &str) -> bool {
        self.ids.has_seen(id)
    }
}
