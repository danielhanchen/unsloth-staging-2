// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod cancel;
mod context;
mod context_events;
mod context_frame;
mod guidance;
pub(crate) mod history;
mod model_turn;
mod output;
mod plan_proposal;
mod reference_context;
mod request;
mod retained_context;
mod retry;
mod run_lifecycle;
mod run_loop;

mod execution_state;
mod stop;
mod tool_events;
mod tool_interception;
mod tool_invocation;
pub use tool_invocation::ToolInvocationBroker;
pub(crate) mod tool_output;
mod tool_pipeline;
pub(crate) mod tool_policy;
mod tool_result_guards;
mod tool_results;
#[cfg(test)]
mod tool_runtime_tests;
mod tool_state;
mod tree_navigation;

use std::future::Future;

use mimir_types::Result;

pub(crate) use context_events::record_auxiliary_usage_event;

use crate::{Agent, FinishedTool};

pub(crate) use request::assistant_retry_wait_duration;
pub use run_loop::{run_agent, run_agent_streaming};

pub(crate) use tree_navigation::navigate_tree_streaming;

pub(crate) fn resolved_model(agent: &Agent) -> String {
    agent
        .model
        .model
        .clone()
        .unwrap_or_else(|| "claude-sonnet-4-6".to_string())
}

pub(crate) fn execute_tool_once(
    agent: &Agent,
    tool_name: String,
    tool_input: serde_json::Value,
) -> impl Future<Output = Result<FinishedTool>> + '_ {
    let reservation = cancel::install_active_run_cancel(agent)
        .map(|run_cancel| (run_cancel, cancel::ActiveRunGuard::new(agent)));
    async move {
        let (run_cancel, _active_run) = reservation?;
        let tool_cancel = cancel::combined_cancellation(
            agent.runtime.cancel_token.clone(),
            run_cancel,
            tokio_util::sync::CancellationToken::new(),
        );
        Ok(tool_pipeline::execute_tool_once(agent, tool_name, tool_input, tool_cancel).await)
    }
}
