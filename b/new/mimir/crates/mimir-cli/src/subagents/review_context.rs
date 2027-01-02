// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::fmt::Write as _;

use std::path::Path;

const PATCH_CHARS: usize = 24_000;
const STAT_CHARS: usize = 4_000;
const STATUS_ITEMS: usize = 200;

#[derive(PartialEq, Eq)]
struct ReviewState {
    status: mimir_tools::tool_primitives::git::GitStatus,
    head: String,
    staged: String,
    unstaged: String,

    staged_stat: String,
    unstaged_stat: String,
}

pub(crate) async fn capture(cwd: &Path) -> Result<String, String> {
    use mimir_tools::tool_primitives::git;

    if !git::is_git_worktree(cwd) {
        // Plain directories can still be reviewed.
        return Ok(format!(
            "## Launch-time Git snapshot\n\nNo Git repository at {}. Inspect the files and evidence named in the brief directly.\n",
            cwd.display()
        ));
    }
    let state = read_state(cwd).await?;
    let root = git::repository_root(cwd)
        .await
        .map_err(|error| error.to_string())?;

    ensure_unchanged(&state, &read_state(cwd).await?)?;

    let mut markdown = format!(
        "## Launch-time Git snapshot\n\nCaptured: {}\nRepository root: {}\nBranch: {}\nHEAD: {}\n\nThis is point-in-time evidence captured when the review attempt was admitted. Inspect current files or read-only Git evidence when more detail is needed.\n\n### Changed files\n",
        chrono::Utc::now().to_rfc3339(),
        root.display(),
        state.status.branch.as_deref().unwrap_or("(detached)"),
        state.head,
    );
    for file in state.status.files.iter().take(STATUS_ITEMS) {
        let _ = writeln!(markdown, "- {} {}", file.status, file.path);
    }
    if state.status.files.len() > STATUS_ITEMS {
        let _ = writeln!(
            markdown,
            "- [{} additional paths omitted]",
            state.status.files.len() - STATUS_ITEMS
        );
    }
    if let Some(note) = git::submodule_note(cwd).await {
        markdown.push_str(note);
    }
    append_section(
        &mut markdown,
        "Staged diff statistics",
        &state.staged_stat,
        STAT_CHARS,
    );
    append_section(
        &mut markdown,
        "Unstaged diff statistics",
        &state.unstaged_stat,
        STAT_CHARS,
    );
    let untracked = state
        .status
        .files
        .iter()
        .filter(|file| file.status == "??")
        .map(|file| file.path.as_str())
        .collect::<Vec<_>>();
    markdown.push_str("\n### Untracked paths\n");
    if untracked.is_empty() {
        markdown.push_str("(none)\n");
    } else {
        for path in untracked {
            let _ = writeln!(markdown, "- {path}");
        }
        markdown.push_str("Untracked file contents were not injected.\n");
    }
    append_section(&mut markdown, "Staged diff", &state.staged, PATCH_CHARS);
    append_section(&mut markdown, "Unstaged diff", &state.unstaged, PATCH_CHARS);
    Ok(markdown)
}
fn ensure_unchanged(before: &ReviewState, after: &ReviewState) -> Result<(), String> {
    if before == after {
        Ok(())
    } else {
        Err(
            "Repository changed while capturing the review snapshot; retry after active mutations settle"
                .to_string(),
        )
    }
}

async fn read_state(cwd: &Path) -> Result<ReviewState, String> {
    use mimir_tools::tool_primitives::git;

    Ok(ReviewState {
        status: git::status(cwd).await.map_err(|error| error.to_string())?,
        head: git::head(cwd).await.map_err(|error| error.to_string())?,
        staged: git::diff(cwd, true)
            .await
            .map_err(|error| error.to_string())?,
        unstaged: git::diff(cwd, false)
            .await
            .map_err(|error| error.to_string())?,

        staged_stat: git::diff_stat(cwd, true)
            .await
            .map_err(|error| error.to_string())?,
        unstaged_stat: git::diff_stat(cwd, false)
            .await
            .map_err(|error| error.to_string())?,
    })
}

fn append_section(output: &mut String, title: &str, text: &str, limit: usize) {
    let _ = write!(output, "\n### {title}\n```diff\n");
    let rendered = mimir_types::text::take_chars(text, limit);
    output.push_str(&rendered);
    if rendered.chars().count() < text.chars().count() {
        let _ = write!(
            output,
            "\n[{} characters omitted]\n",
            text.chars().count() - rendered.chars().count()
        );
    }
    output.push_str("\n```\n");
}
