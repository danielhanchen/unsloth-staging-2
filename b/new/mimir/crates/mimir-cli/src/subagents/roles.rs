// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::fmt::Write as _;

use mimir_agent::RunSkill;
use mimir_types::SubagentRole;

pub(crate) async fn role_context(
    cwd: &std::path::Path,
    role: Option<SubagentRole>,
) -> Result<Option<String>, String> {
    if role == Some(SubagentRole::Review) {
        return super::review_context::capture(cwd).await.map(Some);
    }
    if !matches!(role, Some(SubagentRole::Explore | SubagentRole::Plan)) {
        return Ok(None);
    }
    let mut context = String::from("### Concise Git context\n");
    if mimir_tools::tool_primitives::git::is_git_worktree(cwd) {
        let status = mimir_tools::tool_primitives::git::status(cwd)
            .await
            .map_err(|error| error.to_string())?;
        let _ = writeln!(
            context,
            "Branch: {}",
            status.branch.as_deref().unwrap_or("(detached)")
        );
        for file in status.files.iter().take(100) {
            let _ = writeln!(context, "- {} {}", file.status, file.path);
        }
        if status.files.len() > 100 {
            let _ = writeln!(
                context,
                "- [{} additional paths omitted]",
                status.files.len() - 100
            );
        }
        if let Some(note) = mimir_tools::tool_primitives::git::submodule_note(cwd).await {
            context.push_str(note);
        }
    } else {
        context.push_str("Not inside a Git worktree.\n");
    }
    Ok(Some(context))
}

pub(crate) fn merge_skills(selected: &[RunSkill], preloaded: &[RunSkill]) -> Vec<RunSkill> {
    let mut merged = Vec::new();
    for skill in selected.iter().chain(preloaded) {
        if !merged.iter().any(|existing: &RunSkill| {
            existing.name() == skill.name() && existing.path() == skill.path()
        }) {
            merged.push(skill.clone());
        }
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_repository_with_submodules_says_what_its_git_context_leaves_out() {
        let temp = tempfile::tempdir().unwrap();
        let repo = temp.path();
        let git = |args: &[&str]| {
            let done = std::process::Command::new("git")
                .args(["-c", "user.name=Test", "-c", "user.email=test@example.com"])
                .args(args)
                .current_dir(repo)
                .output()
                .unwrap();
            assert!(done.status.success(), "{done:?}");
        };
        git(&["init", "-q", "-b", "main"]);
        git(&["commit", "-q", "--allow-empty", "-m", "first"]);
        for has_submodules in [false, true] {
            if has_submodules {
                // No `.gitmodules`: Git goes by the index, also after that file is deleted.
                let entry = format!("160000,{},module", "1".repeat(40));
                git(&["update-index", "--add", "--cacheinfo", &entry]);
            }
            for role in [SubagentRole::Explore, SubagentRole::Review] {
                let context = role_context(repo, Some(role)).await.unwrap().unwrap();
                let told = context.contains("inside submodules are not listed");
                assert_eq!(told, has_submodules, "{context}");
            }
        }
    }
}
