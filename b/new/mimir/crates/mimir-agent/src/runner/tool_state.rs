// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::collections::HashMap;

use mimir_tools::ToolContext;
use tokio_util::sync::CancellationToken;

use crate::Agent;

pub(super) struct ToolExecutionState {
    pub(super) tool_ctx: ToolContext,

    pub(super) tool_snapshot: mimir_tools::ToolCatalogSnapshot,

    pending_prompt_context: Option<mimir_tools::prompt_context::PromptContextSnapshot>,
    pub(super) tool_error_counts: HashMap<String, u32>,
    /// The end of the window cut the last reply short. A call cut short leaves no trace, so the next one would be cut there too.
    pub(super) window_cut_reply: bool,
}

impl ToolExecutionState {
    pub(super) fn new(agent: &Agent, cancel_token: CancellationToken) -> Self {
        Self {
            tool_ctx: {
                let extensions = agent.runtime.tool_extensions.fork();
                extensions.insert(mimir_tools::view_image::ImageInputSupport::new(
                    crate::images::model_accepts_images(agent),
                ));
                extensions.insert(mimir_tools::file_read::ReadPage::for_context_window(
                    agent.model_context_window(agent.model.model.as_deref().unwrap_or_default()),
                ));

                if let Some(saved) = &agent.runtime.tools.artifact_filesystem {
                    extensions.insert(mimir_tools::SavedOutputDir(
                        saved.root.display_path().to_path_buf(),
                    ));
                }
                extensions.insert(agent.prompt_context.snapshot());
                agent.runtime.tools.context(cancel_token, extensions)
            },

            tool_snapshot: agent.tools.snapshot(),

            pending_prompt_context: None,
            tool_error_counts: HashMap::new(),
            window_cut_reply: false,
        }
    }

    pub(super) fn pin_first_request_prompt_context(
        &mut self,
        snapshot: mimir_tools::prompt_context::PromptContextSnapshot,
    ) {
        self.tool_ctx.extensions.insert(snapshot.clone());
        self.pending_prompt_context = Some(snapshot);
    }

    pub(super) fn prompt_context_for_request(
        &mut self,
        agent: &Agent,
    ) -> mimir_tools::prompt_context::PromptContextSnapshot {
        let snapshot = self
            .pending_prompt_context
            .take()
            .unwrap_or_else(|| agent.prompt_context.snapshot());
        self.tool_ctx.extensions.insert(snapshot.clone());
        snapshot
    }
}
