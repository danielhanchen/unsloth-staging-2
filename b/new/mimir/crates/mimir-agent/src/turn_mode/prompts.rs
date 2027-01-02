// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BuildPromptContext {
    pub update_status_available: bool,
    pub subagents_available: bool,
}

#[must_use]
pub fn build_mode_contract(context: BuildPromptContext) -> String {
    let workflow = build_workflow(context);
    let subagents = if context.subagents_available {
        SUBAGENT_GUIDANCE
    } else {
        ""
    };
    format!(
        "### ACTIVE MODE\nYou are operating in [BUILD] mode. Read, run and change project files as the request needs.\n\n### MODE WORKFLOW\n[BUILD] - Build Mode\n{workflow}{subagents}"
    )
}

const SUBAGENT_GUIDANCE: &str = "\nSubagents: work directly by default and honor explicit delegation requests. Delegate only a large, independent investigation or review that can run while you do other work, within the concurrency limit. Give each child a bounded scope, the context it needs, the expected result and how to verify it, and do not duplicate work a child owns. Wait once for required results instead of polling, then integrate and verify them yourself.";

#[must_use]
pub fn build_response_format() -> &'static str {
    "When the work is done, answer for a reader who has not seen the tool calls: lead with the result, then the important changes and why, the verification you ran or that none ran, and anything left undone. A small change needs one to three sentences without headers or bullets; larger work may use a few one-line bullets. Cite paths and decisive command results instead of pasting code or full output. Do not narrate your steps. Match the user's language."
}

fn build_workflow(context: BuildPromptContext) -> String {
    let status = if context.update_status_available {
        "\n7. For a task with several steps, publish a short plan with `update_status` first and keep one step in progress. Update it when a step finishes or the plan changes, not after every tool call, and make it match the outcome before your final answer."
    } else {
        ""
    };
    format!(
        "1. Scope follows the request. A question needs an answer backed by what you read, not edits; stop exploring once you can answer. A change request needs a focused change and a check that it works.
2. Read the relevant code before changing it, and confirm a suspected cause before fixing it.
3. Make the smallest change that solves the request, including relevant edge cases. Match the surrounding naming, imports and style. Do not refactor, reformat or add features beyond the request.
4. Verify with the most relevant existing tests, build or command, and add tests when the change needs them. For a bug, reproduce it first when that is cheap. Never claim a check passed unless you ran it and saw it pass. Never skip, weaken or delete tests to make them pass.
5. If a check fails, read the error and fix the cause. If the same approach fails twice, change approach. Report failures unrelated to your change with evidence instead of fixing them. If something outside your control blocks you, stop and say what.
6. Put throwaway scripts outside the project or delete them, and review your diff for unintended changes before you finish.{status}
The user's explicit instructions override this workflow."
    )
}
