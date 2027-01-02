// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use serde_json::{Value, json};
#[path = "public_rows/output_profile.rs"]
pub mod output_profile;

#[must_use]
pub fn prefix(text: &str, limit: usize) -> (&str, bool) {
    let mut end = text.len().min(limit);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    (&text[..end], end < text.len())
}

fn line(output: &mut String, text: &str) {
    if !output.is_empty() {
        output.push('\n');
    }
    output.push_str(text);
}

#[must_use]
pub fn row(id: &str, kind: &str, text: &str, entry: Option<&str>, request: Option<&str>) -> Value {
    json!({"id":id,"entry_id":entry,"request_id":request,"at":null,"kind":kind,"text":text,"clipped":false})
}

#[must_use]
pub fn revision(status: api::PlanStatus, fingerprint: &str) -> String {
    format!(
        "{}:{fingerprint}",
        serde_json::to_value(status).unwrap().as_str().unwrap()
    )
}

#[must_use]
pub fn plan_row(id: &str, value: &api::PlanLifecycle) -> Value {
    let markdown = value.markdown.as_deref().unwrap_or("");
    let unavailable = value.markdown.is_none();
    let mut row = row(
        id,
        "plan",
        if unavailable {
            "Saved plan content unavailable."
        } else {
            ""
        },
        Some(id),
        None,
    );
    row["plan"] = json!({"id":value.plan_id,"name":value.name,"path":"","markdown":markdown,
        "status":value.status,"revision":revision(value.status,&value.fingerprint),"clipped":false,"content_unavailable":unavailable});
    row
}

/// Bounds public child details without ever truncating an identity.
#[must_use]
pub fn run(value: &presentation::SubagentRunPresentation, historical: bool) -> Value {
    let mut result = json!(value);
    let mut clipped = false;
    for field in ["agent", "description", "model", "phase"] {
        if let Some(text) = result[field].as_str() {
            let (text, cut) = prefix(text, 512);
            let text = text.to_owned();
            result[field] = json!(text);
            clipped |= cut;
        }
    }
    result["clipped"] = json!(clipped);
    result["historical"] = json!(historical);
    result
}

#[must_use]
pub fn output(content: &[presentation::DisplayContent], fallback: &str) -> String {
    if content.is_empty() {
        return fallback.to_owned();
    }
    let mut text = String::new();
    for item in content {
        match item {
            presentation::DisplayContent::Text(value) => line(&mut text, value),
            presentation::DisplayContent::ResourceText(value) => line(&mut text, &value.text),
            presentation::DisplayContent::ResourceLink(value) => {
                line(&mut text, value.title.as_deref().unwrap_or(&value.name));
                line(&mut text, &value.uri);
            }
            presentation::DisplayContent::Image(value) => line(
                &mut text,
                &format!(
                    "[Image: {}]",
                    value.media_type.as_deref().unwrap_or("unknown media type")
                ),
            ),
            presentation::DisplayContent::Audio(value) => {
                line(&mut text, &format!("[Audio: {}]", value.mime_type));
            }
            presentation::DisplayContent::ResourceBlob(value) => {
                line(&mut text, "[Binary resource]");
                line(&mut text, &value.uri);
            }
        }
    }
    text
}

/// Preserve provider call and host invocation identities together; never retarget by name.
#[derive(Clone, Copy)]
pub struct ToolIdentity<'a> {
    pub invocation: Option<&'a str>,
    pub call: &'a str,
    pub name: &'a str,
}

const ARGUMENT_LIMIT: usize = 4096;

/// The call's `command` input, the one subject a native title deliberately omits.
#[must_use]
pub fn argument(input: &Value) -> Option<String> {
    let command = input.get("command")?.as_str()?.trim();
    (!command.is_empty()).then(|| prefix(command, ARGUMENT_LIMIT).0.to_owned())
}

#[must_use]
pub fn saved_argument(input: &json::JsonValue) -> Option<String> {
    let json::JsonNode::Object(fields) = input.nodes.get(input.root as usize)? else {
        return None;
    };
    let field = fields.iter().find(|field| field.key == "command")?;
    let json::JsonNode::StringValue(command) = input.nodes.get(field.value as usize)? else {
        return None;
    };
    argument(&json!({ "command": command }))
}

/// Null where the journal predates outcomes.
#[must_use]
pub fn outcome(value: Option<&agent::ToolOutcome>) -> Value {
    let Some(value) = value else {
        return Value::Null;
    };
    let (kind, reason) = match value {
        agent::ToolOutcome::Completed => ("completed", None),
        agent::ToolOutcome::Failed => ("failed", None),
        agent::ToolOutcome::Denied(reason) => ("denied", reason.as_deref()),
        agent::ToolOutcome::Refused(reason) => ("refused", Some(reason.as_str())),
        agent::ToolOutcome::Cancelled => ("cancelled", None),
    };
    json!({"kind":kind,"reason":reason.map(|reason| prefix(reason, ARGUMENT_LIMIT).0)})
}

#[expect(
    clippy::too_many_arguments,
    reason = "a public tool row is assembled from independent row, identity, style, status and content facts"
)]
#[must_use]
pub fn tool_row(
    id: &str,
    entry: Option<&str>,
    request: Option<&str>,
    identity: ToolIdentity<'_>,
    style: Option<&presentation::ToolPresentation>,
    status: &str,
    output: &str,
    argument: Option<String>,
) -> Value {
    let (title, _) = prefix(
        style.map_or(identity.name, |p| {
            if status == "running" {
                p.running_title.as_deref().unwrap_or(&p.title)
            } else {
                &p.title
            }
        }),
        256,
    );
    let argument = argument.or_else(|| {
        style
            .and_then(|p| p.summary.as_deref())
            .map(str::trim)
            .filter(|summary| !summary.is_empty())
            .map(|summary| prefix(summary, ARGUMENT_LIMIT).0.to_owned())
    });
    let group = style.and_then(|p| p.group.as_ref()).map(|g| {
        json!({
            "key":prefix(&g.key,128).0,"label":prefix(&g.label,256).0,"item":prefix(&g.item,256).0
        })
    });
    let mut row = json!({"id":id,"entry_id":entry,"request_id":request,"at":null,"kind":"tool","tool":{
        "invocation_id":identity.invocation,"call_id":identity.call,"request_id":request,"name":identity.name,"title":title,
        "argument":argument,"target_path":null,"status":status,"output":output,"clipped":false,
        "historical":entry.is_some(),"output_profile":null,"outcome":null,
        "quiet":style.is_some_and(|p| p.quiet),"row_group":group,
        "semantic_content":style.and_then(|p| p.semantic_content),
        "display_kind":style.map(|p| p.display_kind),
        "subagent":style.and_then(|p| p.subagent.as_ref()).map(|value| run(value, entry.is_some()))
    }});
    // A single call may cover several locations. Keep the paths out of the public row.
    if let Some(presentation) = style.filter(|p| !p.locations.is_empty()) {
        row["tool"]["location_count"] = json!(presentation.locations.len());
    }
    row
}

fn public_blocks(blocks: &[agent::ContentBlock]) -> String {
    let mut text = String::new();
    for block in blocks {
        match block {
            agent::ContentBlock::Text(value) => line(&mut text, &value.text),
            agent::ContentBlock::DisplayText(value) => line(&mut text, value),
            agent::ContentBlock::Image(value) => line(
                &mut text,
                &format!(
                    "[Image: {}]",
                    value.media_type.as_deref().unwrap_or("unknown media type")
                ),
            ),
            _ => {}
        }
    }
    text
}
fn message_text(content: &agent::MessageContent) -> String {
    match content {
        agent::MessageContent::Text(value) => value.clone(),
        agent::MessageContent::Blocks(blocks) => public_blocks(blocks),
    }
}
#[must_use]
pub fn message(
    id: &str,
    entry: Option<&str>,
    request: Option<&str>,
    message: &agent::Message,
) -> Vec<Value> {
    match message {
        agent::Message::User(value) => {
            let mut row = row(id, "user", &message_text(&value.content), entry, request);
            let image_count = match &value.content {
                agent::MessageContent::Text(_) => 0,
                agent::MessageContent::Blocks(blocks) => blocks
                    .iter()
                    .filter(|block| matches!(block, agent::ContentBlock::Image(_)))
                    .count(),
            };
            row["image_count"] = json!(image_count);
            vec![row]
        }
        // The runner journals failed attempts as assistant messages containing local diagnostics.
        agent::Message::Assistant(value)
            if matches!(value.stop_reason, Some(agent::StopReason::Error)) =>
        {
            vec![row(id, "notice", "The request failed.", entry, request)]
        }
        agent::Message::Assistant(value) => {
            let agent::MessageContent::Blocks(blocks) = &value.content else {
                return vec![row(
                    id,
                    "assistant",
                    &message_text(&value.content),
                    entry,
                    request,
                )];
            };
            let mut rows = Vec::new();
            for (index, block) in blocks.iter().enumerate() {
                let block_id = format!("{id}:{index}");
                let next = if let agent::ContentBlock::ToolCall(call) = block {
                    let invocation = call.invocation.as_ref();
                    Some(tool_row(
                        &block_id,
                        entry,
                        request,
                        ToolIdentity {
                            invocation: invocation.map(|v| v.id.as_str()),
                            call: &call.id,
                            name: &call.name,
                        },
                        invocation.map(|v| &v.start),
                        "saved",
                        "",
                        saved_argument(&call.arguments),
                    ))
                } else if let agent::ContentBlock::Thinking(value) = block {
                    if matches!(
                        value.kind,
                        agent::ThinkingKind::Summary | agent::ThinkingKind::Full
                    ) && !value.thinking.is_empty()
                    {
                        Some(row(&block_id, "reasoning", &value.thinking, entry, request))
                    } else {
                        None
                    }
                } else {
                    let text = public_blocks(std::slice::from_ref(block));
                    if text.is_empty() {
                        None
                    } else {
                        Some(row(&block_id, "assistant", &text, entry, request))
                    }
                };
                if let Some(next) = next {
                    rows.push(next);
                }
            }
            rows
        }
        agent::Message::ToolResult(value) => {
            let public = if value.display_content.is_empty() {
                match &value.content {
                    agent::ToolResultContent::Text(value) => value.clone(),
                    agent::ToolResultContent::Blocks(blocks) => public_blocks(blocks),
                }
            } else {
                output(&value.display_content, "")
            };
            let mut row = tool_row(
                id,
                entry,
                request,
                ToolIdentity {
                    invocation: value.invocation_id.as_deref(),
                    call: &value.tool_call_id,
                    name: &value.tool_name,
                },
                value.presentation.as_ref(),
                if value.is_error {
                    "failed"
                } else {
                    "completed"
                },
                &public,
                None,
            );
            row["tool"]["output_profile"] = output_profile::project(value.output_profile.as_ref());
            row["tool"]["outcome"] = outcome(value.outcome.as_ref());
            vec![row]
        }
        agent::Message::System(_) => Vec::new(),
    }
}

/// A projection of the native receipt, not a second history entry; its durable origin is the journal entry.
#[must_use]
pub fn answer_row(origin: &str, entry: Option<&str>, answer: &api::AcceptedAnswer) -> Value {
    let mut text = String::new();
    for response in &answer.answers {
        if response.none_of_above {
            line(&mut text, "None of the above");
        } else if !response.selected_options.is_empty() {
            line(&mut text, &response.selected_options.join(", "));
        }
        if let Some(freeform) = &response.freeform_text {
            line(&mut text, freeform);
        }
    }
    let mut row = row(
        &format!("answer:{origin}"),
        "user",
        &text,
        entry,
        Some(&answer.request_id),
    );
    row["answer"] = json!(answer);
    row
}

#[must_use]
pub fn entry(entry: &api::DisplayEntry) -> Vec<Value> {
    let id = &entry.id;
    let mut rows = match &entry.item {
        api::DisplayItem::Message(value) => message(id, Some(id), None, value),
        api::DisplayItem::BranchSummary(value) => vec![row(id, "notice", value, Some(id), None)],
        api::DisplayItem::PluginSnapshot(value) => {
            vec![row(id, "notice", &value.fallback, Some(id), None)]
        }
        api::DisplayItem::PlanLifecycle(value) => vec![plan_row(id, value)],
        api::DisplayItem::GoalEvent(value) => {
            let mut row = row(id, "goal", "", Some(id), None);
            row["goal_event"] = json!(value);
            if matches!(value.goal.cause, api::GoalCause::RuntimeFailure) {
                row["goal_event"]["goal"]["reason"] = Value::Null;
            }
            vec![row]
        }
        api::DisplayItem::Compaction(_) => vec![row(
            id,
            "notice",
            "Conversation context compacted.",
            Some(id),
            None,
        )],
        api::DisplayItem::SubagentCompletions(values) => values
            .iter()
            .enumerate()
            .map(|(index, value)| {
                if let Some(attempt) = value.run.attempt {
                    json!({"id":format!("{id}:{index}"),"entry_id":id,"request_id":null,"at":null,"kind":"child",
                        "child":{"handle":value.run.agent_id,"attempt":attempt,"status":value.run.status,
                            "completion_pending":false,"cut":null,"historical":true,
                            "presentation":run(&value.run, true)}})
                } else {
                    row(&format!("{id}:{index}"), "notice", "Delegated work completed (attempt identity unavailable).", Some(id), None)
                }
            })
            .collect(),
    };
    if let Some(answer) = &entry.answer {
        rows.push(answer_row(id, Some(id), answer));
    }
    for row in &mut rows {
        row["at"] = json!(entry.at);
    }
    rows
}
