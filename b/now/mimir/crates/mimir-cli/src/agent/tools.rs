// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::mcp::McpTool;
use crate::session::SessionConfig;
use crate::subagents::{
    definition::{
        AGENT_TOOL_NAME, GET_SUBAGENT_RESULT_TOOL_NAME, SEND_SUBAGENT_MESSAGE_TOOL_NAME,
        WAIT_FOR_UPDATES_TOOL_NAME,
    },
    runs::SubagentRuns,
    tools as subagent_tools,
};
use mimir_agent::profiles::AgentToolFilter;

pub(crate) struct SessionToolCatalog {
    pub(crate) catalog: mimir_tools::ToolCatalog,
    pub(crate) web_search: mimir_tools::web_search::WebSearchTool,
}

pub(crate) fn session_tool_catalog(
    session: &SessionConfig,
    subagents: SubagentRuns,
    mcp: crate::mcp::McpRuntime,
    unattended: bool,
) -> SessionToolCatalog {
    let catalog = mimir_tools::ToolCatalog::new();
    let native = mimir_tools::ToolOwner::new("mimir.native");
    let add_native = |tool: std::sync::Arc<dyn mimir_tools::Tool>| {
        catalog
            .add(native.clone(), tool)
            .expect("native tool names are unique and have valid contracts");
    };

    add_native(std::sync::Arc::new(mimir_tools::file_read::ReadFileTool));
    add_native(std::sync::Arc::new(mimir_tools::file_write::WriteFileTool));
    add_native(std::sync::Arc::new(mimir_tools::file_edit::EditFileTool));
    add_native(std::sync::Arc::new(mimir_tools::glob_tool::GlobTool));
    add_native(std::sync::Arc::new(mimir_tools::grep_tool::GrepTool));
    if unattended {
        add_native(std::sync::Arc::new(mimir_tools::shell::UnattendedShellTool));
    } else {
        add_native(std::sync::Arc::new(mimir_tools::shell::ShellTool));
    }
    add_native(std::sync::Arc::new(mimir_tools::web_fetch::WebFetchTool));
    let web_search = mimir_tools::web_search::WebSearchTool::new(session.web_search_provider);
    add_native(std::sync::Arc::new(web_search.clone()));
    add_native(std::sync::Arc::new(
        mimir_tools::status_update::StatusUpdateTool,
    ));
    add_native(std::sync::Arc::new(mimir_tools::goal::UpdateGoalTool));
    add_native(std::sync::Arc::new(mimir_tools::goal::FinishGoalTool::new(
        {
            let runs = subagents.clone();
            move |goal_id| runs.incomplete_goal_runs(goal_id)
        },
    )));
    add_native(std::sync::Arc::new(mimir_tools::view_image::ViewImageTool));
    add_native(std::sync::Arc::new(
        mimir_tools::ask_user::AskUserQuestionTool,
    ));
    add_native(std::sync::Arc::new(
        mimir_tools::skill_tool::SkillTool::new(),
    ));
    add_native(std::sync::Arc::new(subagent_tools::AgentTool::new(
        subagents.clone(),
    )));
    add_native(std::sync::Arc::new(
        subagent_tools::GetSubagentResultTool::new(subagents.clone()),
    ));
    add_native(std::sync::Arc::new(
        subagent_tools::SendSubagentMessageTool::new(subagents.clone()),
    ));
    add_native(std::sync::Arc::new(
        subagent_tools::WaitForUpdatesTool::new(subagents),
    ));
    catalog
        .add(
            mimir_tools::ToolOwner::new("mimir.mcp"),
            std::sync::Arc::new(McpTool::new(mcp)),
        )
        .expect("the MCP contribution has a valid unique contract");
    SessionToolCatalog {
        catalog,
        web_search,
    }
}

#[expect(
    clippy::fn_params_excessive_bools,
    clippy::too_many_arguments,
    reason = "these flags represent independent capabilities or concurrent state, not mutually exclusive alternatives"
)]
pub(crate) fn tool_view_for_agent(
    catalog: &mimir_tools::ToolCatalog,
    root: bool,
    can_ask_user: bool,
    model_supports_images: bool,
    has_subagents: bool,
    web_tools: bool,
    tool_policy: Option<&AgentToolFilter>,
    mcp_enabled: bool,
) -> mimir_tools::ToolCatalogView {
    let policy = tool_policy.cloned();
    catalog
        .view()
        .filtered(mimir_tools::ToolFilter::new(move |descriptor| {
            let name = descriptor.name();
            (can_ask_user || name != mimir_tools::tool_names::ASK_USER)
                // Goals belong to the root session.
                && (root
                    || !matches!(
                        name,
                        mimir_tools::tool_names::UPDATE_GOAL | mimir_tools::tool_names::FINISH_GOAL
                    ))
                && (model_supports_images || name != mimir_tools::tool_names::VIEW_IMAGE)
                && (mcp_enabled || name != crate::mcp::TOOL_NAME)
                && (web_tools
                    || !matches!(
                        name,
                        mimir_tools::tool_names::WEB_SEARCH | mimir_tools::tool_names::WEB_FETCH
                    ))
                && (has_subagents
                    || !matches!(
                        name,
                        AGENT_TOOL_NAME
                            | GET_SUBAGENT_RESULT_TOOL_NAME
                            | SEND_SUBAGENT_MESSAGE_TOOL_NAME
                            | WAIT_FOR_UPDATES_TOOL_NAME
                    ))
                && policy.as_ref().is_none_or(|policy| policy.allows(name))
        }))
}

pub(crate) fn catalog_installed_tool_names(tools: &mimir_tools::ToolCatalogView) -> Vec<String> {
    tools.snapshot().names()
}

pub(crate) fn catalog_available_tool_names(tools: &mimir_tools::ToolCatalogView) -> Vec<String> {
    tools
        .snapshot_where(mimir_tools::Tool::is_available)
        .names()
}
