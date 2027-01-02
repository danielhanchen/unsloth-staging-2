// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Projects reported file effects, live or persisted; never reads files or decodes private details.
use super::{prefix, presentation};
use serde_json::{Value, json};

const MAX_FILES: usize = 16;
const MAX_HUNKS: usize = 32;
const MAX_LINES: usize = 256;
const MAX_LINE_BYTES: usize = 4096;
const MAX_PROFILE_BYTES: usize = 3072;

#[must_use]
pub fn project(profile: Option<&presentation::ToolOutputProfile>) -> Value {
    let Some(presentation::ToolOutputProfile::FileChange(profile)) = profile else {
        return Value::Null;
    };
    let mut result = json!({"kind":"file_change","files":[],"truncated":false,
        "omitted_files":profile.files.len()});
    let mut lines_left = MAX_LINES;
    for file in profile.files.iter().take(MAX_FILES) {
        let unavailable = file.unavailable
            || (!file.binary
                && file.hunks.is_empty()
                && (file.additions != Some(0) || file.deletions != Some(0)));
        let mut record = json!({"path":file.path,"status":file.status,
            "additions":file.additions,"deletions":file.deletions,"replacements":file.replacements,
            "binary":file.binary,"partial":file.partial,"truncated":file.truncated,
            "unavailable":unavailable,"hunks":[]});
        result["files"].as_array_mut().unwrap().push(record.clone());
        if serde_json::to_vec(&result).unwrap().len() > MAX_PROFILE_BYTES {
            result["files"].as_array_mut().unwrap().pop();
            break;
        }
        let index = result["files"].as_array().unwrap().len() - 1;
        let mut clipped = false;
        if !file.binary && !unavailable {
            'hunks: for hunk in file.hunks.iter().take(MAX_HUNKS) {
                record["hunks"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"lines":[]}));
                let hunk_index = record["hunks"].as_array().unwrap().len() - 1;
                for line in &hunk.lines {
                    if lines_left == 0 {
                        clipped = true;
                        break 'hunks;
                    }
                    let (content, cut) = prefix(&line.content, MAX_LINE_BYTES);
                    record["hunks"][hunk_index]["lines"]
                        .as_array_mut()
                        .unwrap()
                        .push(json!({
                        "old_line":line.old_line,"new_line":line.new_line,
                        "kind":line.kind,"content":content}));
                    result["files"][index] = record.clone();
                    if serde_json::to_vec(&result).unwrap().len() > MAX_PROFILE_BYTES {
                        record["hunks"][hunk_index]["lines"]
                            .as_array_mut()
                            .unwrap()
                            .pop();
                        clipped = true;
                        break 'hunks;
                    }
                    lines_left -= 1;
                    clipped |= cut;
                }
            }
            clipped |= file.hunks.len() > MAX_HUNKS;
        }
        record["hunks"]
            .as_array_mut()
            .unwrap()
            .retain(|hunk| !hunk["lines"].as_array().unwrap().is_empty());
        record["truncated"] = json!(file.truncated || clipped);
        result["files"][index] = record;
        result["truncated"] = json!(result["truncated"] == true || file.truncated || clipped);
    }
    let omitted = profile.files.len() - result["files"].as_array().unwrap().len();
    result["omitted_files"] = json!(omitted);
    result["truncated"] = json!(result["truncated"] == true || omitted > 0);
    result
}
