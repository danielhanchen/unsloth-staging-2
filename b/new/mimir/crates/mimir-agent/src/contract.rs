// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::fmt::Write as _;

use mimir_tools::ToolContract;
use mimir_types::{SessionMode, ToolDefinition};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::turn_mode::prompts::{self as turn_mode_prompts, BuildPromptContext};

const SKILL_DESCRIPTION_PROMPT_LINE_CHARS: usize = 180;
const SKILL_DESCRIPTION_PROMPT_LINES: usize = 2;

/// Explained once in the stable prefix so each appended update carries only its changed sections.
const RUNTIME_CONTEXT_PROTOCOL: &str = "The host adds `<runtime_context>` updates at the end of a user message or tool result. They come from the host, not the user or the tool, and carry the active mode, guidance and facts as named `<section>`s. A section replaces its earlier value, removed=\"true\" expires its earlier guidance, unmentioned sections stay active, and reset=\"true\" discards every earlier section.";

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ContractBlock {
    pub name: String,
    pub content: String,
}

impl ContractBlock {
    #[must_use]
    pub fn new(name: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            content: content.into(),
        }
    }
}

/// The section of guidance that holds for the next request only.
pub(crate) const REQUEST_LOCAL_GUIDANCE: &str = "request_local_guidance";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RequestGuidance {
    RepeatedToolErrors,
    /// The last request of a run that repeats one call; it offers no tool use.
    RepeatedCall,
    LastAnswer,
    MaxTokenContinuation,
    TextToolCall,
    BareThought,
    StatusReminder,
    RunningCommand {
        session_id: u32,
        command: String,
        waited_in_vain: bool,
    },

    AcceptancePacks {
        identifiers: Vec<String>,
        text: String,
    },
    PlanIntent(String),
    FileContextChanged(Vec<String>),
    Custom(String),
}

impl RequestGuidance {
    /// Stable name for traces and metrics; avoids recording full custom text.
    #[must_use]
    pub fn trace_name(&self) -> &'static str {
        match self {
            Self::RepeatedToolErrors => "repeated_tool_errors",
            Self::RepeatedCall => "repeated_call",
            Self::LastAnswer => "last_answer",
            Self::MaxTokenContinuation => "max_token_continuation",
            Self::TextToolCall => "text_tool_call",
            Self::BareThought => "bare_thought",
            Self::StatusReminder => "status_reminder",
            Self::RunningCommand { .. } => "running_command",

            Self::AcceptancePacks { .. } => "acceptance_packs",

            Self::PlanIntent(_) => "plan_intent",
            Self::FileContextChanged(_) => "file_context_changed",
            Self::Custom(_) => "custom",
        }
    }

    /// Guidance with its own lifetime gets its own section, so one-shot items do not resend the rest.
    fn section(&self) -> &'static str {
        match self {
            Self::AcceptancePacks { .. } => "acceptance_guidance",
            Self::FileContextChanged(_) => "file_state_alert",
            Self::RepeatedToolErrors
            | Self::RepeatedCall
            | Self::LastAnswer
            | Self::MaxTokenContinuation
            | Self::TextToolCall
            | Self::BareThought
            | Self::StatusReminder
            | Self::RunningCommand { .. }
            | Self::PlanIntent(_)
            | Self::Custom(_) => REQUEST_LOCAL_GUIDANCE,
        }
    }

    #[must_use]
    pub fn render(&self) -> String {
        match self {
            Self::RepeatedToolErrors => {
                "Recent tool calls repeated a failing pattern. Use the error evidence to choose a different approach, different arguments, or a different tool."
                    .to_string()
            }
            Self::RepeatedCall => "The same tool calls have returned the same results many times in a row, and calling them again returns them again. Write your answer to the user now, from what you already know, and say what is missing or not checked. Only if something you need is still missing, make a different call.".to_string(),
            Self::LastAnswer => "The same tool calls have returned the same results many times in a row, so no more tools run in this run. Write your final answer to the user now, from what you already know, and say what is missing or not checked.".to_string(),
            Self::MaxTokenContinuation => "Continue from exactly where you stopped.".to_string(),
            Self::TextToolCall => "Your last message wrote a tool call as text, so nothing ran. Call tools through the tool-calling interface; text is shown to the user as your answer.".to_string(),
            Self::BareThought => "Your last reply held only reasoning: nothing ran and the user saw nothing. Continue the task and reason further if needed.".to_string(),
            Self::StatusReminder => "If additional work already remains and this non-trivial task has no stable work-status snapshot, or its active milestone has actually changed, refresh the complete snapshot with `update_status` before continuing. If the work is otherwise complete or the current snapshot remains accurate, finish or continue normally without calling it. Never replace an otherwise-ready final response with a status-only tool call.".to_string(),

            Self::RunningCommand {
                session_id,
                command,
                waited_in_vain: true,
            } => format!(
                "The command in session {session_id}, `{command}`, is still running and wrote nothing while you waited, so it gave no result. If it should have ended by now, it hangs: terminate it, find the reason in the code, correct it and run it again. If it only needs more time, inspect it again with yield_time_ms 300000."
            ),
            Self::RunningCommand {
                session_id,
                command,
                waited_in_vain: false,
            } => format!(
                "You ended your reply while a command you started is still running, so its result is not known yet: session {session_id}, `{command}`. If your answer needs the result, inspect that session now with yield_time_ms 300000, which returns as soon as the command ends, and then answer. If it is meant to keep running, as a server is, give your whole answer again: only your last reply is read."
            ),

            Self::AcceptancePacks { text, .. } | Self::PlanIntent(text) | Self::Custom(text) => text.clone(),

            Self::FileContextChanged(paths) => file_context_changed_guidance(paths),
            }
    }
}

fn file_context_changed_guidance(paths: &[String]) -> String {
    let mut text = String::from(
        "[FILE_STATE_ALERT]\nCached file context changed outside Mimir or became unreadable. Refresh the affected source range with read_file, or use fresh grep/edit-error context. Do not repeat an edit against changed content.",
    );
    for path in paths {
        let _ = write!(text, "\n- {path}");
    }
    text
}

#[derive(Debug, Clone)]
pub struct AgentContractOptions {
    pub mode: SessionMode,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub working_directory: Option<String>,
    pub role_prompt: Option<String>,
    pub prompt_context: mimir_tools::prompt_context::PromptContextSnapshot,
    pub dynamic_context: Vec<ContractBlock>,

    pub goal: Option<String>,
    pub request_guidance: Vec<RequestGuidance>,
}

impl Default for AgentContractOptions {
    fn default() -> Self {
        Self {
            mode: SessionMode::Build,
            provider: None,
            model: None,
            working_directory: None,
            role_prompt: None,
            prompt_context: mimir_tools::prompt_context::PromptContextSnapshot::default(),
            dynamic_context: Vec::new(),

            goal: None,
            request_guidance: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AgentContract {
    pub stable_instructions: String,
    pub runtime_context: Vec<ContractBlock>,
    pub tools: Vec<ToolDefinition>,
    pub request_shape: ContractRequestShape,
}

#[cfg(test)]
impl AgentContract {
    fn combined_instructions(&self) -> String {
        std::iter::once(self.stable_instructions.as_str())
            .chain(
                self.runtime_context
                    .iter()
                    .map(|block| block.content.as_str()),
            )
            .collect::<Vec<_>>()
            .join("\n\n")
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ContractRequestShape {
    pub stable_prompt_hash: String,
    pub tool_schema_hash: String,
}

#[must_use]
pub fn render_agent_contract(
    opts: &AgentContractOptions,
    mut tool_contracts: Vec<ToolContract>,
) -> AgentContract {
    if opts.prompt_context.skills().next().is_none() {
        tool_contracts.retain(|tool| tool.name != mimir_tools::tool_names::SKILL);
    }
    tool_contracts.sort_by(|a, b| a.name.cmp(&b.name));
    let stable = build_stable_prompt_blocks(opts, &tool_contracts).join("\n\n");
    let runtime_context = build_runtime_sections(opts, build_prompt_context(&tool_contracts));
    let tools = tool_contracts
        .iter()
        .map(ToolContract::to_definition)
        .collect::<Vec<_>>();
    let tool_json = serde_json::to_string(&tools).unwrap_or_default();
    AgentContract {
        request_shape: ContractRequestShape {
            stable_prompt_hash: stable_hash(&stable),
            tool_schema_hash: stable_hash(&tool_json),
        },
        stable_instructions: stable,
        runtime_context,
        tools,
    }
}

fn build_stable_prompt_blocks(opts: &AgentContractOptions, tools: &[ToolContract]) -> Vec<String> {
    let mut stable_blocks = Vec::new();
    push_prompt_block(
        &mut stable_blocks,
        &format!("## ENVIRONMENT\n{}", build_environment_block(opts)),
    );
    push_prompt_block(&mut stable_blocks, &role_prompt_block(opts));
    push_prompt_block(
        &mut stable_blocks,
        &format!("### PRIMARY OBJECTIVE\n{}", primary_objective_block()),
    );
    push_prompt_block(
        &mut stable_blocks,
        &format!("### RUNTIME CONTEXT\n{RUNTIME_CONTEXT_PROTOCOL}"),
    );
    push_prompt_block(
        &mut stable_blocks,
        &guidelines_section_block(&static_guidelines_block(opts)),
    );
    if !tools.is_empty() {
        push_prompt_block(
            &mut stable_blocks,
            &format!("### TOOL USAGE RULES\n{}", tool_use_block(tools)),
        );
    }
    if tools
        .iter()
        .any(|tool| tool.name == mimir_tools::tool_names::SKILL)
    {
        push_prompt_block(
            &mut stable_blocks,
            &format!("### SKILLS\n{}", skills_block(opts)),
        );
    }
    push_prompt_block(
        &mut stable_blocks,
        &format!("### GIT CLEANUP\n{}", git_cleanup_block()),
    );
    stable_blocks
}

fn build_runtime_sections(
    opts: &AgentContractOptions,
    build_context: BuildPromptContext,
) -> Vec<ContractBlock> {
    let mut blocks = Vec::new();
    if let Some(goal) = &opts.goal {
        push_runtime_section(&mut blocks, "goal_execution", goal);
    }
    push_runtime_section(&mut blocks, "mode", &mode_block(opts.mode, build_context));
    blocks.extend(runtime_sections(opts));
    blocks
}

/// Sent as runtime context so switching modes never changes the stable instructions or tool definitions.
fn mode_block(mode: SessionMode, build_context: BuildPromptContext) -> String {
    match mode {
        SessionMode::Build => format!(
            "{}\n\n### RESPONSE FORMAT\n{}",
            turn_mode_prompts::build_mode_contract(build_context),
            build_response_format_block()
        ),
        SessionMode::Plan => crate::turn_mode::plan::PLAN_MODE_CONTRACT.to_string(),
    }
}

fn build_prompt_context(tools: &[ToolContract]) -> BuildPromptContext {
    let has_tool = |name: &str| tools.iter().any(|tool| tool.name == name);
    BuildPromptContext {
        update_status_available: has_tool(mimir_tools::tool_names::UPDATE_STATUS),
        subagents_available: has_tool("agent") && has_tool("get_subagent_result"),
    }
}

fn push_prompt_block(blocks: &mut Vec<String>, content: &str) {
    if content.trim().is_empty() {
        return;
    }
    blocks.push(content.trim().to_string());
}

fn role_prompt_block(opts: &AgentContractOptions) -> String {
    opts.role_prompt
        .as_deref()
        .map(str::trim)
        .filter(|prompt| !prompt.is_empty())
        .map_or_else(String::new, |prompt| format!("### YOUR ROLE\n{prompt}"))
}

fn build_environment_block(opts: &AgentContractOptions) -> String {
    let mut text = String::from("You are Mimir, a coding agent working in the user's workspace.");
    if let Some(provider) = &opts.provider {
        let _ = write!(text, "\n- Provider: {provider}");
    }
    if let Some(model) = &opts.model {
        let _ = write!(text, "\n- Model: {model}");
    }
    text
}

fn primary_objective_block() -> String {
    "- Complete the user's request: the `<issue_description>` and later `<issue_update>` messages. A `<real_time_follow_up>` arrived while you were working; apply it without discarding valid work. Newer instructions win on conflict; earlier requirements still apply unless replaced.\n\
     - Answer side questions briefly, then continue the task. A question about finished work needs an answer, not more changes.\n\
     - Follow the latest `mode` runtime section. In Plan mode the host refuses file changes. A message marked mode=\"plan\" was sent in Plan mode."
        .to_string()
}

fn guidelines_section_block(content: &str) -> String {
    if content.trim().is_empty() {
        String::new()
    } else {
        format!("### USER GUIDELINES\n{}", content.trim())
    }
}

fn tool_use_block(tools: &[ToolContract]) -> String {
    use mimir_tools::tool_names::{EDIT_FILE, READ_FILE, SHELL, WRITE_FILE};

    let mut text = String::from(
        "- Batch independent calls, such as reads and searches, in one response. Sequence calls that depend on earlier results or change the same files.\n\
         - Use the narrowest specialized tool for the job.\n\
         - Do not create files outside the project unless the task requires it.",
    );
    let has_tool = |name: &str| tools.iter().any(|tool| tool.name == name);
    if has_tool(WRITE_FILE) && has_tool(EDIT_FILE) {
        text.push_str(
            "\n- Use edit_file for partial changes. Use write_file for complete content of new files or full rewrites of files you have read.",
        );
    }
    if has_tool(READ_FILE) && has_tool(EDIT_FILE) {
        text.push_str(
            "\n- Copy edit_file's old_string from the current text in read, grep or edit output, without the line numbers, with enough lines to match one place.",
        );
    }
    if has_tool(SHELL) {
        text.push_str(&shell_file_tools_bullet(tools));
        text.push_str(
            "\n- Run shell commands without asking first; the host applies any approval policy and reports refusals. Trust the reported exit status, timeouts and background state.",
        );
    }
    text
}

fn shell_file_tools_bullet(tools: &[ToolContract]) -> String {
    use mimir_tools::tool_names::{GLOB, GREP, READ_FILE};

    let replacements = [
        (GREP, "grep or rg"),
        (GLOB, "find"),
        (READ_FILE, "cat, head, tail, or sed -n"),
    ]
    .into_iter()
    .filter(|(name, _)| tools.iter().any(|tool| tool.name == *name))
    .map(|(name, commands)| format!("{name}, not {commands}"))
    .collect::<Vec<_>>();
    if replacements.is_empty() {
        return String::new();
    }
    format!(
        "\n- Search and read files with file tools rather than shell: {}. Keep shell for builds, tests and other commands.",
        replacements.join("; ")
    )
}

fn skills_block(opts: &AgentContractOptions) -> String {
    let mut text = String::from(
        "- Use skills from the Available skills list or explicitly named by the user or active instructions, including a loaded skill. Never invent skill names. Unlisted skills are omitted from discovery, not unavailable.\n\
         - Unless a skill is already in <skill> context, call read_skill and follow its instructions before applying it. Read only the references the task needs.",
    );
    let skills = opts.prompt_context.listed_skills().collect::<Vec<_>>();
    if !skills.is_empty() {
        text.push_str("\n\nAvailable skills:");
        for skill in skills {
            let description = skill_prompt_description_lines(skill.description());
            let _ = write!(text, "\n- {}: {}", skill.short_name(), description[0]);
            for line in description.iter().skip(1) {
                let _ = write!(text, "\n  {line}");
            }
        }
    }
    text
}

fn skill_prompt_description_lines(description: &str) -> Vec<String> {
    let collapsed = description.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return vec!["No description provided.".to_string()];
    }

    let mut remaining = collapsed.as_str();
    let mut lines = Vec::new();
    for index in 0..SKILL_DESCRIPTION_PROMPT_LINES {
        if remaining.is_empty() {
            break;
        }

        if remaining.chars().count() <= SKILL_DESCRIPTION_PROMPT_LINE_CHARS {
            lines.push(remaining.to_string());
            return lines;
        }

        let limit = byte_index_at_char(remaining, SKILL_DESCRIPTION_PROMPT_LINE_CHARS);
        let split = remaining[..limit]
            .rfind(' ')
            .filter(|split| *split > 0)
            .unwrap_or(limit);
        let mut line = remaining[..split].trim_end().to_string();
        remaining = remaining[split..].trim_start();
        if index + 1 == SKILL_DESCRIPTION_PROMPT_LINES && !remaining.is_empty() {
            line.push_str("...");
            lines.push(line);
            return lines;
        }
        lines.push(line);
    }

    if lines.is_empty() {
        lines.push("No description provided.".to_string());
    }
    lines
}

fn byte_index_at_char(text: &str, char_limit: usize) -> usize {
    text.char_indices()
        .nth(char_limit)
        .map_or(text.len(), |(index, _)| index)
}

fn static_guidelines_block(opts: &AgentContractOptions) -> String {
    let mut text = String::new();
    for section in opts
        .prompt_context
        .sections(mimir_tools::prompt_context::PromptStability::Stable)
    {
        push_source_block(&mut text, section.name(), section.content());
    }
    text
}

fn git_cleanup_block() -> String {
    String::from(
        "- Preserve user changes; never revert edits you did not make unless asked.\n\
         - Delete only specific files you created, never with broad cleanup commands.\n\
         - Do not use git checkout, restore, revert, reset, stash or clean to discard changes unless you made them in this session or the task requires it.\n\
         - Do not commit unless the user asks.",
    )
}

fn build_response_format_block() -> String {
    format!(
        "Call tools only through the tool-calling interface; never write a tool call as text.\n{}",
        turn_mode_prompts::build_response_format()
    )
}

fn push_runtime_section(blocks: &mut Vec<ContractBlock>, name: &str, content: &str) {
    if !content.trim().is_empty() {
        blocks.push(ContractBlock::new(name, content.trim()));
    }
}

fn runtime_sections(opts: &AgentContractOptions) -> Vec<ContractBlock> {
    let mut blocks = Vec::new();
    let mut guidance = std::collections::BTreeMap::<_, Vec<_>>::new();
    for item in &opts.request_guidance {
        let text = item.render();
        if !text.trim().is_empty() {
            guidance.entry(item.section()).or_default().push(text);
        }
    }
    for (section, texts) in guidance {
        push_runtime_section(&mut blocks, section, &texts.join("\n\n"));
    }
    // Keep each source separate: one changed fact must not append the entire prompt registry again.
    for block in &opts.dynamic_context {
        push_runtime_section(&mut blocks, &block.name, &block.content);
    }
    for section in opts
        .prompt_context
        .sections(mimir_tools::prompt_context::PromptStability::RequestLocal)
    {
        push_runtime_section(
            &mut blocks,
            &format!("registry/{}", section.name()),
            section.content(),
        );
    }
    push_runtime_section(
        &mut blocks,
        "working_directory",
        opts.working_directory.as_deref().unwrap_or_default(),
    );
    blocks
}

fn push_source_block(target: &mut String, name: &str, content: &str) {
    if content.trim().is_empty() {
        return;
    }
    if !target.is_empty() {
        target.push_str("\n\n");
    }
    let _ = write!(target, "[source: {name}]\n{}", content.trim());
}

fn stable_hash(input: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input.as_bytes());
    let digest = hasher.finalize();
    let mut text = String::with_capacity(32);
    for byte in digest.iter().take(16) {
        let _ = write!(text, "{byte:02x}");
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool(name: &str) -> ToolContract {
        ToolContract {
            name: name.to_string(),
            summary: format!("{name} summary"),
            usage: format!("{name} usage"),
            schema: serde_json::json!({"type": "object"}),
            examples: Vec::new(),
            recovery: String::new(),
        }
    }

    #[test]
    fn build_contract_stays_within_prompt_budget() {
        for (update_status_available, subagents_available, workflow_budget, mode_budget) in [
            (false, false, 1220, 1900),
            (false, true, 1650, 2340),
            (true, false, 1470, 2150),
            (true, true, 1900, 2580),
        ] {
            let context = BuildPromptContext {
                update_status_available,
                subagents_available,
            };
            let build = turn_mode_prompts::build_mode_contract(context);
            let (_, workflow) = build.split_once("### MODE WORKFLOW\n").unwrap();
            assert!(
                workflow.len() <= workflow_budget,
                "Build workflow exceeded its budget: status={update_status_available}, subagents={subagents_available}"
            );
            assert!(
                mode_block(SessionMode::Build, context).len() <= mode_budget,
                "Build mode section exceeded its budget: status={update_status_available}, subagents={subagents_available}"
            );
        }
    }

    #[test]
    fn write_edit_contract_prefers_partial_edits() {
        let opts = AgentContractOptions {
            mode: SessionMode::Build,
            ..Default::default()
        };

        let contract = render_agent_contract(
            &opts,
            vec![
                tool(mimir_tools::tool_names::WRITE_FILE),
                tool(mimir_tools::tool_names::EDIT_FILE),
            ],
        );

        assert!(
            contract
                .combined_instructions()
                .contains("Use write_file for complete content")
        );
        assert!(
            contract
                .combined_instructions()
                .contains("Use edit_file for partial changes.")
        );
    }

    #[test]
    fn build_contract_keeps_status_tool_guidance_without_plan_workflow() {
        let opts = AgentContractOptions {
            mode: SessionMode::Build,
            ..Default::default()
        };

        let contract = render_agent_contract(
            &opts,
            vec![mimir_tools::Tool::contract(
                &mimir_tools::status_update::StatusUpdateTool,
            )],
        );

        assert!(
            contract
                .tools
                .first()
                .is_some_and(|tool| { tool.description.contains("complete status snapshot") })
        );
        assert!(!contract.combined_instructions().contains("[PLAN]"));
        assert!(
            contract
                .combined_instructions()
                .contains("[BUILD] - Build Mode")
        );
    }

    #[test]
    fn skills_take_room_only_when_there_is_one() {
        use mimir_tools::prompt_context::{
            PromptContextRegistry, PromptLayer, PromptOwner, SkillDescriptor, SkillListing,
        };
        use mimir_tools::tool_names::{READ_FILE, SKILL};

        let registry = PromptContextRegistry::new();
        let render = || {
            let opts = AgentContractOptions {
                prompt_context: registry.snapshot(),
                ..Default::default()
            };
            let contract = render_agent_contract(&opts, vec![tool(READ_FILE), tool(SKILL)]);
            (
                contract.tools.iter().any(|tool| tool.name == SKILL),
                contract.stable_instructions.contains("### SKILLS"),
                contract.tools.len(),
            )
        };
        assert_eq!(render(), (false, false, 1));
        // An unlisted skill can still be named by the user.
        let skill = SkillDescriptor {
            local_name: "release".into(),
            description: "How to release.".into(),
            source_path: None,
            bundled: false,
            listing: SkillListing::Unlisted,
            layer: PromptLayer::Project,
            order: 0,
        };
        registry
            .add_skill(
                PromptOwner::native("test"),
                skill,
                std::sync::Arc::new(|_, _| Box::pin(async { Ok("Steps".to_string()) })),
            )
            .expect("a new skill");
        assert_eq!(render(), (true, true, 2));
    }

    #[test]
    fn status_reminder_is_conditional_and_does_not_request_an_extra_turn() {
        let opts = AgentContractOptions {
            mode: SessionMode::Build,
            request_guidance: vec![RequestGuidance::StatusReminder],
            ..Default::default()
        };

        let contract = render_agent_contract(&opts, Vec::new());

        assert!(
            contract
                .combined_instructions()
                .contains("the current snapshot remains accurate")
        );
        assert!(
            contract
                .combined_instructions()
                .contains("finish or continue normally")
        );
        assert!(
            contract
                .combined_instructions()
                .contains("Never replace an otherwise-ready final response")
        );
        assert_eq!(opts.request_guidance[0].trace_name(), "status_reminder");
    }

    #[test]
    fn modes_and_goals_share_the_exact_stable_prefix_and_tool_schema() {
        let tools = vec![
            tool("read_file"),
            tool("edit_file"),
            tool("finish_goal"),
            tool("update_status"),
        ];
        let render = |mode, goal| {
            render_agent_contract(
                &AgentContractOptions {
                    mode,
                    goal,
                    ..Default::default()
                },
                tools.clone(),
            )
        };
        let goal_prompt = || Some(crate::goal::prompt::GOAL_PROMPT.to_string());
        let baseline = render(SessionMode::Build, None);
        for (mode, goal) in [
            (SessionMode::Plan, None),
            (SessionMode::Build, goal_prompt()),
        ] {
            let contract = render(mode, goal);
            assert_eq!(contract.stable_instructions, baseline.stable_instructions);
            assert_eq!(contract.tools, baseline.tools);
            assert_eq!(contract.request_shape, baseline.request_shape);
            assert_ne!(contract.runtime_context, baseline.runtime_context);
        }
        let goal = render(SessionMode::Build, goal_prompt());
        assert_eq!(goal.runtime_context[0].name, "goal_execution");
    }

    #[test]
    fn dynamic_blocks_and_execution_facts_stay_outside_stable_prefix() {
        let opts = AgentContractOptions {
            mode: SessionMode::Build,
            dynamic_context: vec![
                ContractBlock::new("runtime", "latest runtime fact"),
                ContractBlock::new("execution_state/time", "Time: between 8m and 9m remaining"),
            ],
            request_guidance: vec![RequestGuidance::Custom("local guidance".to_string())],
            ..Default::default()
        };

        let contract = render_agent_contract(
            &opts,
            vec![
                tool("read_file"),
                tool(mimir_tools::tool_names::UPDATE_STATUS),
            ],
        );
        let prompt = &contract.combined_instructions();
        assert!(prompt.starts_with(&contract.stable_instructions));
        assert!(!contract.stable_instructions.contains("RESPONSE FORMAT"));
        assert!(!contract.stable_instructions.contains("8m remaining"));
        assert!(
            contract
                .runtime_context
                .iter()
                .any(|block| block.name == "execution_state/time")
        );

        let request_context = contract.combined_instructions();
        assert!(request_context.contains("between 8m and 9m remaining"));
        assert!(request_context.contains("### RESPONSE FORMAT"));
        assert!(!request_context.contains("runtime_awareness"));
    }
}
