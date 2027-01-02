// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::{
    Agent, ExecutionController, SessionMode, context_analyzer::ContextAnalysis,
    contract::RequestGuidance,
};

use mimir_types::Result;

use super::{context::ContextManager, request};

pub(super) fn build_analyzed_request(
    agent: &Agent,
    request_guidance: &[RequestGuidance],
    mode: SessionMode,

    prompt_context: Option<&mimir_tools::prompt_context::PromptContextSnapshot>,
    execution: &ExecutionController,
) -> Result<(request::CompletionRequestBundle, ContextAnalysis)> {
    let frame = ContextManager::new(agent).build_request(
        request_guidance,
        mode,
        prompt_context,
        execution,
    )?;
    Ok((frame.request_bundle, frame.analysis))
}
