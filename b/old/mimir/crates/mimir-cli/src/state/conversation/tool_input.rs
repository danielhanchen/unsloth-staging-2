// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_tools::ask_user::AskUserQuestion;
use mimir_tools::status_update::StatusItem;
use mimir_types::text::take_chars;
use serde_json::Value;

use super::{SubagentToolInput, ToolInput};

const TOOL_INPUT_PREVIEW_CHARS: usize = 80;

impl ToolInput {
    pub(crate) fn from_arguments(name: &str, arguments: &Value) -> Self {
        let patch = string_argument(arguments, "patch");
        let ask_questions = ask_questions_argument(arguments);
        let question = string_argument(arguments, "question").or_else(|| {
            ask_questions
                .first()
                .map(|question| question.prompt.clone())
        });
        let file_paths = file_paths_argument(arguments);
        let tool_path_arg = string_argument(arguments, "file_path")
            .or_else(|| string_argument(arguments, "path"))
            .or_else(|| single_file_path(&file_paths));
        let search_path = string_argument(arguments, "path");
        let glob = string_argument(arguments, "glob");
        let pattern = string_argument(arguments, "pattern");
        let query = arguments
            .get("queries")
            .and_then(Value::as_array)
            .map(|queries| {
                queries
                    .iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join("; ")
            })
            .filter(|query| !query.is_empty())
            .or_else(|| string_argument(arguments, "query"));
        let command = string_argument(arguments, "command");
        let shell_action = string_argument(arguments, "action");

        let session_id = u32_argument(arguments, "session_id");
        let url = string_argument(arguments, "url");
        let status_items = status_items_argument(arguments);
        let subagent = subagent_argument(name, arguments);
        let summary = patch
            .as_deref()
            .and_then(summarize_patch_input)
            .or_else(|| summarize_file_paths(&file_paths))
            .or_else(|| {
                [
                    "command",
                    "file_path",
                    "path",
                    "pattern",
                    "query",
                    "qualified_name",
                    "function_name",
                    "name_pattern",
                    "url",
                    "glob",
                    "name",
                    "description",
                    "agent",
                    "question",
                ]
                .iter()
                .find_map(|key| string_argument(arguments, key))
                .map(|value| take_chars(&value, TOOL_INPUT_PREVIEW_CHARS))
            })
            .unwrap_or_default();
        let patch_paths = patch.as_deref().map(patch_paths).unwrap_or_default();

        Self {
            summary,
            command,
            shell_action,

            session_id,
            question,
            ask_questions,
            path: tool_path_arg,
            file_paths,
            search_path,
            glob,
            pattern,
            query,
            url,
            patch,
            patch_paths,
            status_items,
            subagent,
            offset: usize_argument(arguments, "offset"),
            limit: usize_argument(arguments, "limit"),
        }
    }
}

/// Only native subagent tools carry subagent inputs.
fn subagent_argument(name: &str, arguments: &Value) -> Option<SubagentToolInput> {
    use crate::subagents::definition::{
        AGENT_TOOL_NAME, GET_SUBAGENT_RESULT_TOOL_NAME, SEND_SUBAGENT_MESSAGE_TOOL_NAME,
    };
    let object = arguments.as_object()?;
    match name {
        SEND_SUBAGENT_MESSAGE_TOOL_NAME => Some(SubagentToolInput::Message {
            agent_id: string_argument(arguments, "agent_id"),
        }),
        GET_SUBAGENT_RESULT_TOOL_NAME => Some(SubagentToolInput::Result {
            agent_id: string_argument(arguments, "agent_id"),
        }),
        AGENT_TOOL_NAME => {
            let operation = object.get("operation").and_then(Value::as_object);
            Some(SubagentToolInput::Launch {
                agent: operation
                    .and_then(|operation| operation.get("agent"))
                    .and_then(Value::as_str)
                    .map(ToString::to_string),
                description: string_argument(arguments, "description")
                    .map(|description| take_chars(&description, TOOL_INPUT_PREVIEW_CHARS)),
                handle: operation
                    .and_then(|operation| operation.get("handle"))
                    .and_then(Value::as_str)
                    .map(ToString::to_string),
                background: arguments
                    .get("run_in_background")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
            })
        }
        _ => None,
    }
}

fn summarize_patch_input(patch: &str) -> Option<String> {
    patch_paths(patch)
        .into_iter()
        .next()
        .or_else(|| Some("unified diff".to_string()))
}

fn patch_paths(patch: &str) -> Vec<String> {
    let mut paths = Vec::new();
    for line in patch.lines() {
        let Some(file_path) = line
            .strip_prefix("+++ ")
            .or_else(|| line.strip_prefix("--- "))
            .or_else(|| line.strip_prefix("*** Update File: "))
            .or_else(|| line.strip_prefix("*** Add File: "))
            .or_else(|| line.strip_prefix("*** Delete File: "))
            .map(clean_patch_path)
            .filter(|path| !path.is_empty() && *path != "/dev/null")
        else {
            continue;
        };
        if !paths.iter().any(|existing| existing == file_path) {
            paths.push(file_path.to_string());
        }
    }
    paths
}

fn clean_patch_path(path: &str) -> &str {
    let path = path.split('\t').next().unwrap_or(path);
    path.strip_prefix("b/")
        .or_else(|| path.strip_prefix("a/"))
        .unwrap_or(path)
}

fn file_paths_argument(arguments: &Value) -> Vec<String> {
    arguments
        .get("paths")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter(|path| !path.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

fn single_file_path(paths: &[String]) -> Option<String> {
    match paths {
        [path] => Some(path.clone()),
        [] | [_, ..] => None,
    }
}

fn summarize_file_paths(paths: &[String]) -> Option<String> {
    match paths {
        [] => None,
        [path] => Some(path.clone()),
        paths => Some(format!("{} files", paths.len())),
    }
}

fn string_argument(arguments: &Value, key: &str) -> Option<String> {
    arguments
        .get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

fn u32_argument(arguments: &Value, key: &str) -> Option<u32> {
    arguments
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
}

fn usize_argument(arguments: &Value, key: &str) -> Option<usize> {
    arguments
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
}

fn status_items_argument(arguments: &Value) -> Option<Vec<StatusItem>> {
    serde_json::from_value(arguments.get("items")?.clone()).ok()
}

fn ask_questions_argument(arguments: &Value) -> Vec<AskUserQuestion> {
    serde_json::from_value(arguments.get("questions").cloned().unwrap_or(Value::Null))
        .unwrap_or_default()
}
