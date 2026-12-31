// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

pub const READ_FILE: &str = "read_file";
pub const WRITE_FILE: &str = "write_file";
pub const EDIT_FILE: &str = "edit_file";
pub const GLOB: &str = "search_paths_by_glob";
pub const GREP: &str = "search_contents_by_grep";
pub const SKILL: &str = "read_skill";
pub const SHELL: &str = "shell";
pub const WEB_FETCH: &str = "fetch_url";
pub const WEB_SEARCH: &str = "web_search";

pub const VIEW_IMAGE: &str = "view_image";

pub const UPDATE_STATUS: &str = "update_status";

pub const AGENT: &str = "agent";
pub const GET_SUBAGENT_RESULT: &str = "get_subagent_result";
pub const SEND_SUBAGENT_MESSAGE: &str = "send_subagent_message";

pub const UPDATE_GOAL: &str = "update_goal";

pub const FINISH_GOAL: &str = "finish_goal";
pub const ASK_USER: &str = "ask_user";

const TOOL_ALIASES: &[(&str, &str)] = &[
    ("bash", SHELL),
    ("sh", SHELL),
    ("terminal", SHELL),
    ("exec_command", SHELL),
    ("execute_command", SHELL),
    ("run_command", SHELL),
    ("run_shell_command", SHELL),
    ("read", READ_FILE),
    ("view", READ_FILE),
    ("cat", READ_FILE),
    ("open_file", READ_FILE),
    ("read_many_files", READ_FILE),
    ("grep", GREP),
    ("rg", GREP),
    ("search", GREP),
    ("search_file_content", GREP),
    ("glob", GLOB),
    ("find", GLOB),
    ("ls", GLOB),
    ("list", GLOB),
    ("list_dir", GLOB),
    ("list_directory", GLOB),
    ("list_files", GLOB),
    ("edit", EDIT_FILE),
    ("replace", EDIT_FILE),
    ("str_replace", EDIT_FILE),
    ("str_replace_editor", EDIT_FILE),
    ("str_replace_based_edit_tool", EDIT_FILE),
    ("apply_patch", EDIT_FILE),
    ("multiedit", EDIT_FILE),
    ("write", WRITE_FILE),
    ("create_file", WRITE_FILE),
    ("todowrite", UPDATE_STATUS),
    ("todo_write", UPDATE_STATUS),
    ("update_plan", UPDATE_STATUS),
    ("webfetch", WEB_FETCH),
    ("web_fetch", WEB_FETCH),
    ("websearch", WEB_SEARCH),
];

#[must_use]
pub fn unknown_tool_message(name: &str, available: &[String]) -> String {
    let mut available = available.to_vec();
    available.sort();
    let suggestion = suggested_tool(name, &available)
        .map(|tool| format!(" Did you mean \"{tool}\"?"))
        .unwrap_or_default();
    format!(
        "There is no tool named \"{name}\"; nothing ran.{suggestion} Available tools: {}.",
        available.join(", ")
    )
}

fn suggested_tool<'a>(name: &str, available: &'a [String]) -> Option<&'a str> {
    // `functions.read_file` and `default_api:read_file` name the tool after a namespace.
    let bare = name.rsplit(['.', ':', '/']).next().unwrap_or(name);
    let normalized = bare.trim().to_ascii_lowercase().replace('-', "_");
    let find = |target: &str| {
        available
            .iter()
            .find(|tool| tool.as_str() == target)
            .map(String::as_str)
    };
    find(&normalized).or_else(|| {
        TOOL_ALIASES
            .iter()
            .find(|(alias, _)| *alias == normalized)
            .and_then(|(_, tool)| find(tool))
    })
}
