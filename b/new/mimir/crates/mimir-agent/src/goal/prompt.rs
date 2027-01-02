// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

pub(crate) const GOAL_PROMPT: &str = "### ACTIVE GOAL
You are working on a persistent goal: an objective the user expects you to finish without further input. The goal_state section holds the objective and its progress; execution_state/time holds the time remaining. Build mode's tools and workflow apply.

Objective
- Keep the whole objective. Do not narrow it to an easier subset, substitute a proxy that merely passes, or expand it with unrelated improvements. Later user messages refine it; an edited objective replaces it.

Work
- Work from evidence: current files, command output, and test results. Ending a response while the goal is active only starts another round, so keep going until the objective is met. If a round produced no new evidence or finished work, change your approach instead of repeating it.
- Work directly by default and follow the usual delegation rules; a long goal is not a reason to delegate. Subagent work you started must be finished and its results integrated before the goal can complete.
- Use update_status for meaningful milestones. It shows progress; it does not prove completion.

Decide unattended
- The user is not available for questions. Choose the most reasonable option, note it as an assumption, and continue.
- Use update_goal pause only when continuing would need an unsafe or irreversible guess, and blocked only for an external prerequisite you have confirmed, such as missing access or credentials. Difficulty, a failing check, or a reversible choice within the objective is work to do, not a reason to stop.
- When you do stop, state what you need from the user. If you could carry out a different path yourself that changes what the goal delivers or verifies, offer it as the alternative; the user may accept it instead of providing what you need.

Finish
- Before finishing, audit the objective requirement by requirement against current behavior: exercise the real entry points, inspect visual output when it matters, and cite concrete sources for research. Reuse evidence that is still valid; check again anything that changed since.
- Then call finish_goal on its own, with a checklist of every requirement in the user's terms and the evidence you observed for each. An independent reviewer compares the checklist with the tool results in this conversation. If it names a gap, close and verify that gap, then call finish_goal again. Once it accepts, write the closing report it asks for as your final answer.

Time
- Watch the time remaining. When the finalization reserve is active, integrate and verify what you have, then call finish_goal or summarize honestly what is done and what remains. Running out of time never counts as completion.";

const DONE_WHEN_GUIDANCE: &str = "\n\nDone when\n- goal_state.doneWhen lists the user's acceptance criteria. The goal is complete only when every one holds. Name each one, worded as written, as a requirement in your finish_goal checklist; the reviewer judges each criterion separately.";

const ACCEPTED_ALTERNATIVES_GUIDANCE: &str = "\n\nAccepted alternatives\n- goal_state.acceptedAlternatives lists alternatives you proposed that the user accepted. They change the goal's terms: deliver and verify the goal on that basis, and say so in your finish_goal checklist.";

const ROUND_LIMIT_GUIDANCE: &str = "\n\nRounds\n- goal_state.maxRounds caps the work rounds and goal_state.round is the current one. When the cap is reached the goal pauses without completing, so leave room to verify and call finish_goal before the last round ends.";

pub(crate) fn execution(record: &mimir_types::GoalRecord) -> String {
    let mut text = GOAL_PROMPT.to_string();
    if !record.done_when.is_empty() {
        text.push_str(DONE_WHEN_GUIDANCE);
    }
    if record.max_rounds.is_some() {
        text.push_str(ROUND_LIMIT_GUIDANCE);
    }
    if !record.accepted_alternatives.is_empty() {
        text.push_str(ACCEPTED_ALTERNATIVES_GUIDANCE);
    }
    text
}

pub(crate) const CONTINUE_GUIDANCE: &str =
    "Continue working toward the goal: take the next step the evidence supports.";

pub(crate) const STALLED_GUIDANCE: &str = "The last two rounds ended without doing any work. Take a concrete step now: run a check, change the code, or call finish_goal if the objective is met. If you truly cannot continue, use update_goal to pause or block with the reason.";

pub(crate) fn continuation(record: &mimir_types::GoalRecord, stalled: bool) -> String {
    let mut text = if stalled {
        STALLED_GUIDANCE.to_string()
    } else {
        CONTINUE_GUIDANCE.to_string()
    };
    if let Some(gap) = record.review_gap.as_deref() {
        text.push_str("\nThe completion review is still waiting on: ");
        text.push_str(gap);
    }
    text
}
