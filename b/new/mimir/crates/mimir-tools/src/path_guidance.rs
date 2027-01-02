// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use crate::ToolContext;

const MAX_LOCAL_ENTRIES: usize = 64;
const MAX_NAME_SEARCH_FILES: usize = 20_000;
const MAX_NAME_SUGGESTIONS: usize = 5;

pub(crate) const FILE_PATH_DESCRIPTION: &str =
    "File path, workspace-relative or absolute. Copy paths exactly from earlier tool output.";
pub(crate) const SEARCH_PATH_DESCRIPTION: &str = "File or directory to search (default the workspace), without wildcards; filter files with glob.";
pub(crate) const DIRECTORY_PATH_DESCRIPTION: &str =
    "Directory to search (default the workspace), without wildcards.";

pub(crate) fn contained_path(
    requested: &str,
    field_name: &str,
    ctx: &ToolContext,
) -> Result<PathBuf, String> {
    let resolved = crate::tool_primitives::fs::resolve_path(requested, &ctx.working_dir);
    if crate::tool_primitives::fs::is_contained(&resolved, &ctx.working_dir) {
        return Ok(resolved);
    }
    Err(format!(
        "Path is outside the working directory: {}\nRequested {field_name}: {requested}\nWorking directory: {}\nFile tools only reach files inside the working directory, including through symlinks and junctions.",
        resolved.display(),
        ctx.working_dir.display()
    ))
}

/// As [`contained_path`], for a write. A person may be asked about edits in a `.git` folder by the name
/// the call gives, so a name that hides one is refused.
pub(crate) fn writable_path(requested: &str, ctx: &ToolContext) -> Result<PathBuf, String> {
    let names_git = |path: &Path| {
        path.components()
            .any(|name| name.as_os_str().eq_ignore_ascii_case(".git"))
    };
    let resolved = contained_path(requested, "path", ctx)?;
    if let Some(real) = crate::tool_primitives::fs::real_path_inside(&resolved, &ctx.working_dir)
        && names_git(&real)
        && !names_git(Path::new(requested))
    {
        return Err(format!(
            "{requested} leads to {}, one of Git's own files. Nothing was written. Name that file directly.",
            real.display()
        ));
    }
    Ok(resolved)
}

/// The session's folder of saved tool output, inserted by the runner.
#[derive(Debug, Clone)]
pub struct SavedOutputDir(pub PathBuf);

/// As [`contained_path`], also reaching the session's saved tool output.
pub(crate) fn readable_path(
    requested: &str,
    field_name: &str,
    ctx: &ToolContext,
) -> Result<PathBuf, String> {
    contained_path(requested, field_name, ctx).or_else(|message| {
        let resolved = crate::tool_primitives::fs::resolve_path(requested, &ctx.working_dir);
        ctx.extensions
            .get::<SavedOutputDir>()
            .filter(|saved| crate::tool_primitives::fs::is_contained(&resolved, &saved.0))
            .map_or(Err(message), |_| Ok(resolved))
    })
}

pub(crate) async fn missing_path_error(
    label: &str,
    field_name: &str,
    requested: &str,
    resolved: &Path,
    ctx: &ToolContext,
) -> String {
    let working_dir = ctx.working_dir.as_path();
    let mut message = format!(
        "{label} not found: {}\nRequested {field_name}: {requested}\nResolved path: {}\nWorking directory: {}\nHint: If a search returned the target, copy the exact returned path. Suggestions below are advisory; no alternate path was read. If this is a generated artifact, verify its producer has created it before retrying.",
        resolved.display(),
        resolved.display(),
        working_dir.display()
    );
    if requested.contains(['*', '?', '[', ']']) {
        let _ = write!(
            message,
            "\n{field_name} is a literal path, not a wildcard filter. Use search_paths_by_glob with a directory in path and wildcards in pattern; for search_contents_by_grep put file filters in glob, not path."
        );
    }
    append_local_recovery(&mut message, resolved, working_dir);
    append_same_name_files(&mut message, resolved, ctx).await;
    message
}

/// Models often guess the directory of a file whose name they know.
async fn append_same_name_files(message: &mut String, resolved: &Path, ctx: &ToolContext) {
    let Some(name) = resolved.file_name().filter(|name| {
        Path::new(name).extension().is_some() && !name.to_string_lossy().contains(['*', '?', '['])
    }) else {
        return;
    };
    let working_dir = ctx.working_dir.as_path();
    let found = crate::tool_primitives::search::find_by_name(
        working_dir,
        name.to_owned(),
        MAX_NAME_SEARCH_FILES,
        &ctx.cancel_token,
    )
    .await;
    if found.is_empty() {
        return;
    }
    let mut listed = found
        .iter()
        .take(MAX_NAME_SUGGESTIONS)
        .map(|path| workspace_display(path, working_dir))
        .collect::<Vec<_>>();
    if found.len() > MAX_NAME_SUGGESTIONS {
        listed.push(format!("{} more", found.len() - MAX_NAME_SUGGESTIONS));
    }
    let _ = write!(
        message,
        "\nWorkspace files with this name: {}",
        listed.join(", ")
    );
}

pub(crate) async fn path_io_error(
    action: &str,
    error: &std::io::Error,
    field_name: &str,
    requested: &str,
    resolved: &Path,
    ctx: &ToolContext,
) -> String {
    if error.kind() == std::io::ErrorKind::NotFound {
        return format!(
            "{action}: {error}\n{}",
            missing_path_error("Path", field_name, requested, resolved, ctx).await
        );
    }
    format!(
        "{action}: {error}\nRequested {field_name}: {requested}\nResolved path: {}\nWorking directory: {}",
        resolved.display(),
        ctx.working_dir.display()
    )
}

pub(crate) fn workspace_display(path: &Path, working_dir: &Path) -> String {
    path.strip_prefix(working_dir)
        .map_or_else(|_| slash_path(path), slash_path)
}

fn append_local_recovery(message: &mut String, resolved: &Path, working_dir: &Path) {
    let Some(parent) = resolved
        .ancestors()
        .skip(1)
        .find(|path| std::fs::metadata(path).is_ok_and(|metadata| metadata.is_dir()))
    else {
        return;
    };
    let display_parent = workspace_display(parent, working_dir);
    let _ = write!(
        message,
        "\nNearest existing directory: {}",
        if display_parent.is_empty() {
            "."
        } else {
            &display_parent
        }
    );
    if let Some(alternate) = module_layout_alternative(resolved)
        && std::fs::metadata(&alternate).is_ok_and(|metadata| metadata.is_file())
    {
        let _ = write!(
            message,
            "\nDid you mean: {}",
            workspace_display(&alternate, working_dir)
        );
        return;
    }
    let Ok(entries) = std::fs::read_dir(parent) else {
        return;
    };
    let mut entries = entries
        .take(MAX_LOCAL_ENTRIES)
        .filter_map(Result::ok)
        .collect::<Vec<_>>();
    entries.sort_by_key(std::fs::DirEntry::file_name);
    let Ok(missing) = resolved.strip_prefix(parent) else {
        return;
    };
    let mut components = missing.components();
    let Some(first) = components.next() else {
        return;
    };
    let tail = components.as_path();
    let mut candidates = Vec::new();
    for entry in &entries {
        let distance = levenshtein(
            &first.as_os_str().to_string_lossy(),
            &entry.file_name().to_string_lossy(),
        );
        // A matching remaining suffix is stronger evidence than name similarity.
        if tail.as_os_str().is_empty() && distance > 2 {
            continue;
        }
        let candidate = entry.path().join(tail);
        if std::fs::metadata(&candidate)
            .is_ok_and(|metadata| metadata.is_file() || metadata.is_dir())
        {
            candidates.push((distance, candidate));
        }
    }
    candidates.sort();
    if let Some((_, candidate)) = candidates.first() {
        let _ = write!(
            message,
            "\nDid you mean: {}",
            workspace_display(candidate, working_dir)
        );
    } else if !entries.is_empty() {
        let nearby = entries
            .iter()
            .take(5)
            .map(|entry| workspace_display(&entry.path(), working_dir))
            .collect::<Vec<_>>();
        let _ = write!(
            message,
            "\nNearby entries (not replacements): {}",
            nearby.join(", ")
        );
    }
}

fn module_layout_alternative(path: &Path) -> Option<PathBuf> {
    if path.file_name()? == "mod.rs" {
        Some(path.parent()?.with_extension("rs"))
    } else if path.extension()? == "rs" {
        Some(path.with_extension("").join("mod.rs"))
    } else {
        None
    }
}

fn slash_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

fn levenshtein(left: &str, right: &str) -> usize {
    let right_chars = right.chars().collect::<Vec<_>>();
    let mut costs = (0..=right_chars.len()).collect::<Vec<_>>();

    for (left_index, left_char) in left.chars().enumerate() {
        let mut previous = costs[0];
        costs[0] = left_index + 1;
        for (right_index, right_char) in right_chars.iter().enumerate() {
            let insert = costs[right_index + 1] + 1;
            let delete = costs[right_index] + 1;
            let replace = previous + usize::from(left_char != *right_char);
            previous = costs[right_index + 1];
            costs[right_index + 1] = insert.min(delete).min(replace);
        }
    }

    costs[right_chars.len()]
}

#[cfg(test)]
mod tests {
    use crate::Tool as _;
    use serde_json::json;
    use std::path::PathBuf;

    struct Layout {
        _temp: tempfile::TempDir,
        project: PathBuf,
        outside: PathBuf,
        ctx: crate::ToolContext,
    }

    fn layout() -> Layout {
        let temp = tempfile::tempdir().unwrap();
        let project = temp.path().join("project");
        let outside = temp.path().join("outside");
        std::fs::create_dir_all(&project).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("secret.txt"), "outside secret\n").unwrap();
        let ctx = crate::test_support::tool_context(project.clone());
        ctx.extensions
            .insert(crate::view_image::ImageInputSupport::new(true));
        Layout {
            _temp: temp,
            project,
            outside,
            ctx,
        }
    }

    fn assert_refused(result: &crate::ToolResult, label: &str) {
        assert!(result.is_error, "{label}: {}", result.content);
        assert!(
            result.content.contains("outside the working directory"),
            "{label}: {}",
            result.content
        );
        assert!(!result.content.contains("outside secret"), "{label}");
    }

    fn escapes(layout: &Layout, name: &str) -> Vec<(String, PathBuf)> {
        let target = layout.outside.join(name);
        let mut paths = vec![
            format!("../outside/{name}"),
            format!("sub/../../outside/{name}"),
            target.to_string_lossy().into_owned(),
        ];
        if cfg!(windows) {
            paths.push(format!("..\\outside\\{name}"));
            paths.push(target.to_string_lossy().replace('\\', "/"));
            paths.push(format!("\\\\?\\{}", target.display()));
        }
        let link = layout.project.join("link");
        #[cfg(unix)]
        let linked = link.exists() || std::os::unix::fs::symlink(&layout.outside, &link).is_ok();
        // Windows symlinks need Developer Mode or an elevated shell.
        #[cfg(windows)]
        let linked =
            link.exists() || std::os::windows::fs::symlink_dir(&layout.outside, &link).is_ok();
        if linked {
            paths.push(format!("link/{name}"));
        }
        #[cfg(windows)]
        {
            let junction = layout.project.join("junction");
            let made = junction.exists()
                || std::process::Command::new("cmd")
                    .args(["/C", "mklink", "/J"])
                    .arg(&junction)
                    .arg(&layout.outside)
                    .output()
                    .is_ok_and(|output| output.status.success());
            assert!(made, "mklink /J needs no privilege");
            paths.push(format!("junction\\{name}"));
        }
        paths
            .into_iter()
            .map(|path| (path, target.clone()))
            .collect()
    }

    #[tokio::test]
    async fn file_tools_refuse_paths_outside_the_working_directory() {
        let layout = layout();
        for (path, target) in escapes(&layout, "escaped.txt") {
            let result = crate::file_write::WriteFileTool
                .execute(json!({"path": path, "content": "escaped"}), &layout.ctx)
                .await;
            assert_refused(&result, &format!("write_file {path}"));
            assert!(
                !target.exists(),
                "write_file {path} wrote {}",
                target.display()
            );
        }
        for (path, target) in escapes(&layout, "secret.txt") {
            let read = crate::file_read::ReadFileTool
                .execute(json!({"paths": [path]}), &layout.ctx)
                .await;
            assert_refused(&read, &format!("read_file {path}"));
            let edit = crate::file_edit::EditFileTool
                .execute(
                    json!({"path": path, "old_string": "outside secret", "new_string": "edited"}),
                    &layout.ctx,
                )
                .await;
            assert_refused(&edit, &format!("edit_file {path}"));
            assert_eq!(
                std::fs::read_to_string(&target).unwrap(),
                "outside secret\n"
            );
            let image = crate::view_image::ViewImageTool
                .execute(json!({"path": path}), &layout.ctx)
                .await;
            assert_refused(&image, &format!("view_image {path}"));
        }
        let outside = layout.outside.to_string_lossy().into_owned();
        for path in ["..", "../outside", outside.as_str()] {
            let grep = crate::grep_tool::GrepTool
                .execute(json!({"pattern": "secret", "path": path}), &layout.ctx)
                .await;
            assert_refused(&grep, &format!("grep {path}"));
            let glob = crate::glob_tool::GlobTool
                .execute(json!({"pattern": "*.txt", "path": path}), &layout.ctx)
                .await;
            assert_refused(&glob, &format!("glob {path}"));
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn searches_skip_links_that_leave_the_working_directory() {
        let layout = layout();
        let link = |target: PathBuf, name: &str| {
            std::os::unix::fs::symlink(target, layout.project.join(name)).unwrap();
        };
        std::fs::write(layout.project.join("inside.txt"), "inside secret\n").unwrap();
        link(layout.outside.join("secret.txt"), "leaves.txt");
        link(layout.project.join("inside.txt"), "stays.txt");
        let grep = crate::grep_tool::GrepTool
            .execute(json!({"pattern": "secret"}), &layout.ctx)
            .await;
        let glob = crate::glob_tool::GlobTool
            .execute(json!({"pattern": "*.txt"}), &layout.ctx)
            .await;
        for result in [grep, glob] {
            assert!(!result.is_error, "{}", result.content);
            assert!(result.content.contains("inside.txt"), "{}", result.content);
            assert!(result.content.contains("stays.txt"), "{}", result.content);
            assert!(!result.content.contains("leaves.txt"), "{}", result.content);
            assert!(!result.content.contains("outside secret"));
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_dangling_link_cannot_create_its_target_outside() {
        let layout = layout();
        let target = layout.outside.join("created.txt");
        std::os::unix::fs::symlink(&target, layout.project.join("dangling.txt")).unwrap();
        let result = crate::file_write::WriteFileTool
            .execute(
                json!({"path": "dangling.txt", "content": "escaped"}),
                &layout.ctx,
            )
            .await;
        assert_refused(&result, "dangling link");
        assert!(!target.exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn an_edit_reaches_the_git_folder_only_by_its_name() {
        let layout = layout();
        let config = layout.project.join(".git/config");
        std::fs::create_dir_all(layout.project.join(".git/hooks")).unwrap();
        std::fs::write(&config, "[core]\n").unwrap();
        std::os::unix::fs::symlink(".git", layout.project.join("settings")).unwrap();
        for path in ["settings/config", "settings/hooks/pre-commit"] {
            let write = crate::file_write::WriteFileTool
                .execute(json!({"path": path, "content": "x"}), &layout.ctx)
                .await;
            assert!(write.is_error, "{path}: {}", write.content);
            assert!(write.content.contains(".git/"), "{}", write.content);
        }
        let edit = |path: &'static str| {
            let ctx = layout.ctx.clone();
            async move {
                crate::file_edit::EditFileTool
                    .execute(
                        json!({"path": path, "old_string": "[core]", "new_string": "[user]"}),
                        &ctx,
                    )
                    .await
            }
        };
        assert!(edit("settings/config").await.is_error);
        assert!(!layout.project.join(".git/hooks/pre-commit").exists());
        assert_eq!(std::fs::read_to_string(&config).unwrap(), "[core]\n");
        let read = crate::file_read::ReadFileTool
            .execute(json!({"paths": ["settings/config"]}), &layout.ctx)
            .await;
        assert!(!read.is_error, "{}", read.content);
        let named = edit(".git/config").await;
        assert!(!named.is_error, "{}", named.content);
    }

    #[tokio::test]
    async fn saved_tool_output_can_be_read_but_not_written() {
        let layout = layout();
        let path = layout
            .outside
            .join("secret.txt")
            .to_string_lossy()
            .into_owned();
        layout
            .ctx
            .extensions
            .insert(super::SavedOutputDir(layout.outside.clone()));
        let read = crate::file_read::ReadFileTool
            .execute(json!({"paths": [path]}), &layout.ctx)
            .await;
        assert!(read.content.contains("outside secret"), "{}", read.content);
        let grep = crate::grep_tool::GrepTool
            .execute(json!({"pattern": "secret", "path": path}), &layout.ctx)
            .await;
        assert!(grep.content.contains("outside secret"), "{}", grep.content);
        let write = crate::file_write::WriteFileTool
            .execute(json!({"path": path, "content": "x"}), &layout.ctx)
            .await;
        assert_refused(&write, "write_file into saved output");
    }

    #[tokio::test]
    async fn file_tools_keep_working_inside_the_working_directory() {
        let layout = layout();
        let write = |path: String, content: &'static str| {
            let ctx = layout.ctx.clone();
            async move {
                crate::file_write::WriteFileTool
                    .execute(json!({"path": path, "content": content}), &ctx)
                    .await
            }
        };
        let nested = write("src/deep/new.txt".into(), "nested\n").await;
        assert!(!nested.is_error, "{}", nested.content);
        let absolute = layout.project.join("absolute.txt");
        let result = write(absolute.to_string_lossy().into_owned(), "absolute\n").await;
        assert!(!result.is_error, "{}", result.content);
        let back_in = write("../project/back_in.txt".into(), "back in\n").await;
        assert!(!back_in.is_error, "{}", back_in.content);
        assert_eq!(
            std::fs::read_to_string(layout.project.join("src/deep/new.txt")).unwrap(),
            "nested\n"
        );
        assert_eq!(std::fs::read_to_string(&absolute).unwrap(), "absolute\n");
        assert!(layout.project.join("back_in.txt").exists());

        let read = crate::file_read::ReadFileTool
            .execute(
                json!({"paths": ["src/deep/new.txt", absolute.to_string_lossy()]}),
                &layout.ctx,
            )
            .await;
        assert!(!read.is_error, "{}", read.content);
        let edit = crate::file_edit::EditFileTool
            .execute(
                json!({"path": "src/deep/new.txt", "old_string": "nested", "new_string": "edited"}),
                &layout.ctx,
            )
            .await;
        assert!(!edit.is_error, "{}", edit.content);
        let glob = crate::glob_tool::GlobTool
            .execute(json!({"pattern": "**/*.txt"}), &layout.ctx)
            .await;
        assert!(glob.content.contains("new.txt"), "{}", glob.content);
        assert!(!layout.outside.join("new.txt").exists());
    }
}
