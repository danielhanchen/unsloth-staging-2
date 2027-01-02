// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::{Message, Result};

use crate::{
    Agent, ExecutionController, SessionMode, context_analyzer::ContextAnalysis,
    contract::RequestGuidance,
};

use super::super::{context_events::request_context_analysis, request, tool_output};
use super::repair;

pub(in crate::runner) struct ContextManager<'a> {
    agent: &'a Agent,
}

pub(in crate::runner) struct ContextRequestFrame {
    pub(in crate::runner) request_bundle: request::CompletionRequestBundle,
    pub(in crate::runner) analysis: ContextAnalysis,
}

impl<'a> ContextManager<'a> {
    pub(in crate::runner) const fn new(agent: &'a Agent) -> Self {
        Self { agent }
    }

    pub(in crate::runner) fn build_request(
        &self,
        request_guidance: &[RequestGuidance],
        mode: SessionMode,

        prompt_context: Option<&mimir_tools::prompt_context::PromptContextSnapshot>,
        execution: &ExecutionController,
    ) -> Result<ContextRequestFrame> {
        let transcript_messages = self.agent.conversation.messages.lock().clone();
        let mut messages = Self::frame_messages(transcript_messages);

        tool_output::hydrate_artifact_recovery_paths_from_filesystem(
            &mut messages,
            self.agent.runtime.tools.artifact_filesystem.as_ref(),
        );
        crate::images::prepare_message_images(self.agent, &mut messages)?;
        let request_bundle = request::build_completion_request_with_prompt_context(
            self.agent,
            messages,
            request_guidance.to_vec(),
            mode,
            execution,
            prompt_context
                .cloned()
                .unwrap_or_else(|| self.agent.prompt_context.snapshot()),
        )?;
        let analysis = request_context_analysis(
            &request_bundle.request,
            crate::context_analyzer::ContextWindow::of(&request_bundle.model_selection.model),
        );

        Ok(ContextRequestFrame {
            request_bundle,
            analysis,
        })
    }

    pub(super) fn frame_messages(mut messages: Vec<Message>) -> Vec<Message> {
        repair::ensure_tool_results_follow_tool_use(&mut messages);
        messages
    }
}
