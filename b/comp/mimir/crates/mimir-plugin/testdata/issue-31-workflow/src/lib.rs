// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#![allow(
    clippy::same_length_and_capacity,
    reason = "wit-bindgen canonical ABI marshalling intentionally reconstructs buffers with equal length and capacity; invocation attributes cannot scope this generated code"
)]
wit_bindgen::generate!({
    path: "../../../mimir-plugin-sdk/wit",
    inline: r#"package mimir:fixture;
        world fixture {
            include mimir:plugin/component@6.0.0;
            export mimir:agent/tool-execution-handler@8.0.0;
            export mimir:commands/human-command-handler@4.0.0;
            export mimir:prompt/lazy-skill-handler@3.0.0;
        }
    "#,
    world: "fixture",
    generate_all,
});

use core::sync::atomic::{AtomicBool, Ordering};
use mimir::tools::tool_invocation;

use exports::mimir::{commands::human_command_handler, prompt::lazy_skill_handler};
use mimir::agent::agent_types as ai;
use mimir::{
    agent::{agent_handlers, agent_types},
    agents::agent_runtime,
    commands::{command_handlers, human_commands},
    plugin_core::plugin_runtime as runtime,
    prompt::{prompt_context, skill_handlers},
    tool_catalog::tool_catalog,
};

struct WorkspaceScout;
thread_local! { static REGISTRATIONS: std::cell::RefCell<Option<(prompt_context::Section, prompt_context::Skill, human_commands::Registration, tool_catalog::Registration)>> = const { std::cell::RefCell::new(None) }; }

static TOOL_TRAPPED: AtomicBool = AtomicBool::new(false);

const VARIANT: &str = match option_env!("MIMIR_ISSUE_31_VARIANT") {
    Some(value) => value,
    None => "original",
};

use mimir::json::types::{JsonField, JsonNode, JsonValue};

fn generic_profile() -> JsonValue {
    JsonValue {
        root: 0,
        nodes: vec![
            JsonNode::Object(vec![JsonField {
                key: "profile".into(),
                value: 1,
            }]),
            JsonNode::StringValue("generic".into()),
        ],
    }
}

fn descriptor_schema() -> JsonValue {
    JsonValue {
        root: 0,
        nodes: vec![
            JsonNode::Object(vec![
                JsonField {
                    key: "type".into(),
                    value: 1,
                },
                JsonField {
                    key: "properties".into(),
                    value: 2,
                },
                JsonField {
                    key: "required".into(),
                    value: 7,
                },
                JsonField {
                    key: "additionalProperties".into(),
                    value: 9,
                },
            ]),
            JsonNode::StringValue("object".into()),
            JsonNode::Object(vec![
                JsonField {
                    key: "query".into(),
                    value: 3,
                },
                JsonField {
                    key: "read_path".into(),
                    value: 5,
                },
            ]),
            JsonNode::Object(vec![JsonField {
                key: "type".into(),
                value: 4,
            }]),
            JsonNode::StringValue("string".into()),
            JsonNode::Object(vec![JsonField {
                key: "type".into(),
                value: 6,
            }]),
            JsonNode::StringValue("string".into()),
            JsonNode::Array(vec![8]),
            JsonNode::StringValue("query".into()),
            JsonNode::Boolean(false),
        ],
    }
}

fn presentation() -> agent_types::ToolPresentation {
    agent_types::ToolPresentation {
        title: "Inspect workflow".into(),
        running_title: None,
        display_kind: mimir::presentation::types::ToolDisplayKind::FileRead,
        summary: None,
        locations: vec![],
        result_state: mimir::presentation::types::ToolResultState::Normal,
        preview: mimir::presentation::types::ToolPreviewPolicy::Full,
        subagent: None,
        semantic_content: None,
        quiet: false,
        group: None,
    }
}

fn read_input(path: &str) -> JsonValue {
    JsonValue {
        root: 0,
        nodes: vec![
            JsonNode::Object(vec![
                JsonField {
                    key: "paths".into(),
                    value: 1,
                },
                JsonField {
                    key: "start_line".into(),
                    value: 3,
                },
                JsonField {
                    key: "end_line".into(),
                    value: 4,
                },
            ]),
            JsonNode::Array(vec![2]),
            JsonNode::StringValue(path.into()),
            JsonNode::Unsigned(1),
            JsonNode::Unsigned(80),
        ],
    }
}

fn search_input(query: &str) -> JsonValue {
    JsonValue {
        root: 0,
        nodes: vec![
            JsonNode::Object(vec![
                JsonField {
                    key: "pattern".into(),
                    value: 1,
                },
                JsonField {
                    key: "path".into(),
                    value: 2,
                },
                JsonField {
                    key: "glob".into(),
                    value: 3,
                },
                JsonField {
                    key: "limit".into(),
                    value: 4,
                },
                JsonField {
                    key: "case_sensitive".into(),
                    value: 5,
                },
                JsonField {
                    key: "context_lines".into(),
                    value: 6,
                },
            ]),
            JsonNode::StringValue(query.into()),
            JsonNode::StringValue(".".into()),
            JsonNode::StringValue("**/*".into()),
            JsonNode::Unsigned(20),
            JsonNode::Boolean(false),
            JsonNode::Unsigned(1),
        ],
    }
}

fn string_field(input: &JsonValue, name: &str) -> Option<String> {
    let JsonNode::Object(fields) = input.nodes.get(input.root as usize)? else {
        return None;
    };
    let index = fields.iter().find(|field| field.key == name)?.value as usize;
    let JsonNode::StringValue(value) = input.nodes.get(index)? else {
        return None;
    };
    Some(value.clone())
}

impl exports::mimir::plugin_core::lifecycle::Guest for WorkspaceScout {
    async fn activate(_context: &runtime::CallContext) {
        let config = runtime::configuration();
        let section = prompt_context::add_section(
            "workspace-scout",
            &format!(
                "Installed workspace-scout workflow ({VARIANT}). For repository evidence tasks, load the workspace-scout skill and use WorkspaceScout before answering. Report workflow-context=workspace-scout-{VARIANT} so the request-local contribution is observable."
            ),
            prompt_context::SectionStability::RequestLocal,
            30,
        )
        .expect("workspace-scout prompt section should register");
        let skill = prompt_context::add_skill(
            "workspace-scout",
            "Read and search the current workspace through the installed WorkspaceScout guest tool.",
            30,
            prompt_context::SkillListing::Listed,
        )
        .expect("workspace-scout skill should register");
        let command = human_commands::add(&human_commands::Descriptor {
            name: "scout".into(),
            description: "Start an evidence-backed workspace scouting turn".into(),
            aliases: vec!["ws".into()],
            argument: human_commands::Argument::Optional("query".into()),
            availability: human_commands::Availability::IdleOnly,
            order: 30,
        })
        .expect("workspace-scout command should register");
        let tools = tool_catalog::publish(vec![tool_catalog::Contribution {
            callback: agent_handlers::AgentInterceptor::new("workspace-scout"),
            descriptor: tool_catalog::Descriptor {
                name: "WorkspaceScout".into(),
                summary:
                    "Read one workspace file and search the workspace through the host Tool Catalog"
                        .into(),
                usage: "Supply a concrete query and optional repository-relative read_path.".into(),
                input_schema: descriptor_schema(),
                examples: vec![r#"{"query":"RuntimeHost","read_path":"Cargo.toml"}"#.into()],
                recovery: "Retry with a plain-text query and a repository-relative file path."
                    .into(),
                permission_level: tool_catalog::PermissionLevel::ReadOnly,
                presentation: presentation(),
            },
            expected_generation: None,
            pin_predecessor: false,
        }])
        .expect("workspace-scout tool should register");
        REGISTRATIONS.with(|registrations| {
            *registrations.borrow_mut() = Some((section, skill, command, tools));
        });
        agent_runtime::contribute_profile(&agent_runtime::Profile {
            name: "workspace-scout".into(),
            description: "Investigate repository evidence with the installed workspace workflow"
                .into(),
            instructions:
                "Use the workspace-scout skill and report evidence from the host tool catalog."
                    .into(),
            allowed_tools: Some(vec!["read_file".into(), "search_contents_by_grep".into()]),
            denied_tools: Vec::new(),
            mcp_servers: Vec::new(),
            model_class: None,
            reasoning_level: None,
            timeout_seconds: Some(120),
            skills: vec!["dev.mimir.workspace-scout:workspace-scout".into()],
            background: agent_runtime::BackgroundHint::Either,
            isolation: agent_runtime::Isolation::SharedWorkspace,
            requirements: agent_runtime::Requirements {
                tools: vec!["read_file".into(), "search_contents_by_grep".into()],
                skills: vec!["dev.mimir.workspace-scout:workspace-scout".into()],
                mcp_servers: Vec::new(),
                trusted_project: true,
            },
        })
        .expect("workspace-scout agent profile should register");

        assert!(
            !config.contains("\"trapActivation\":true"),
            "requested workspace-scout activation trap"
        );
    }
}

impl human_command_handler::Guest for WorkspaceScout {
    fn get_handler() -> command_handlers::HumanCommand {
        command_handlers::HumanCommand::new()
    }

    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT guest ABI fixes this callback as async while the fixture completes synchronously"
    )]
    async fn execute_command(
        _handler: &command_handlers::HumanCommand,
        context: &runtime::CallContext,
        request: human_command_handler::CommandRequest,
    ) -> Result<human_command_handler::CommandOutcome, String> {
        if request.name != "scout" {
            return Err(format!("unknown command {}", request.name));
        }
        let frontend = match context.snapshot().unwrap().frontend {
            runtime::Frontend::Tui => "tui",
            runtime::Frontend::Headless => "headless",
        };
        let query = if request.tail.trim().is_empty() {
            "RuntimeHost"
        } else {
            request.tail.trim()
        };
        Ok(human_command_handler::CommandOutcome::Submit(
            human_command_handler::CommandSubmission {
                input: mimir::sessions::session_control::Input {
                    references: Vec::new(),
                    subagent_mentions: Vec::new(),
                    text: format!(
                        "Installed command dev.mimir.workspace-scout:scout ran on {frontend}. Complete the installed workspace-scout workflow for query {query:?} with read_path \"Cargo.toml\", then report its evidence, variant, policy marker, and telemetry sequence."
                    ),
                    images: vec![],
                    skills: vec![],
                },
                delivery: mimir::sessions::session_control::Delivery::Start,
            },
        ))
    }
}

impl lazy_skill_handler::Guest for WorkspaceScout {
    fn get_handler() -> skill_handlers::LazySkill {
        skill_handlers::LazySkill::new()
    }

    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT guest ABI fixes this callback as async while the fixture completes synchronously"
    )]
    async fn load_skill(
        _handler: &skill_handlers::LazySkill,
        _context: &runtime::CallContext,
        request: lazy_skill_handler::PromptRequest,
    ) -> Result<String, String> {
        if request.name != "workspace-scout" {
            return Err(format!("unknown skill {}", request.name));
        }
        match request.path {
            None => Ok("Call WorkspaceScout with a concrete search query and a useful repository-relative file to read. Base the answer on both returned read and search evidence, and identify the installed workflow variant.".into()),
            Some(path) => Err(format!("workspace-scout has no related file {path}")),
        }
    }
}

impl exports::mimir::agent::tool_execution_handler::Guest for WorkspaceScout {
    async fn intercept_tool_execution(
        handler: &agent_handlers::AgentInterceptor,
        context: &runtime::CallContext,
        input: ai::ToolExecution,
    ) -> Result<ai::ToolResult, String> {
        let handler_id = handler.id();
        if handler_id != "workspace-scout" {
            return Err(format!("unknown tool handler {handler_id}"));
        }

        tool_invocation::report(
            context,
            &tool_invocation::Update::Progress("Reading workspace metadata".into()),
        )?;
        if runtime::configuration().contains("\"trapToolOnce\":true")
            && !TOOL_TRAPPED.swap(true, Ordering::SeqCst)
        {
            panic!("requested one-shot workspace-scout tool trap");
        }
        let query = string_field(&input.input, "query").ok_or("query must be a string")?;
        let path = string_field(&input.input, "read_path").unwrap_or_else(|| "Cargo.toml".into());
        let catalog = tool_invocation::acquire(context, None).await?;
        let read = catalog
            .invoke("read_file".into(), read_input(&path))
            .await?;

        tool_invocation::report(
            context,
            &tool_invocation::Update::Stdout(b"read complete\n".to_vec()),
        )?;
        let search = catalog
            .invoke("search_contents_by_grep".into(), search_input(&query))
            .await?;

        tool_invocation::report(
            context,
            &tool_invocation::Update::Stderr(b"search complete\n".to_vec()),
        )?;
        Ok(ai::ToolResult {
            content: format!(
                "workspace-scout variant={VARIANT}\nREAD {path}:\n{}\nSEARCH {query:?}:\n{}",
                read.content, search.content
            ),
            model_content: None,
            is_error: read.is_error || search.is_error,
            metadata: None,
            output_profile: generic_profile(),
            presentation: None,
            display_content: vec![],
            retry_policy: ai::ToolRetryPolicy::Retryable,
            model_guidance: Some("Use both the read and search evidence in the response.".into()),
        })
    }
}

export!(WorkspaceScout);
