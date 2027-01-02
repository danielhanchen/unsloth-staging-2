// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! A project's files load before anyone trusted it, so their includes only reach files inside it.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum InstructionScope {
    User = 0,
    Project = 1,
    Local = 2,
}

#[derive(Debug, Clone)]
pub struct InstructionFileInfo {
    pub path: PathBuf,
    pub scope: InstructionScope,
    pub content: String,
    pub mtime: u64,
}

const MAX_INCLUDE_DEPTH: usize = 10;
const MAX_INCLUDE_SIZE: u64 = 40_000;

/// Returns user instructions first, then project and local files from the outermost ancestor inward.
#[must_use]
pub fn load_all_instruction_files(project_root: &Path) -> Vec<InstructionFileInfo> {
    load_instruction_files(project_root)
}

/// User instructions load first, then project and local ones from the outermost ancestor to the working directory.
#[must_use]
pub fn load_instruction_files(project_root: &Path) -> Vec<InstructionFileInfo> {
    let mut files = Vec::new();

    if let Some(info) = dirs::home_dir()
        .map(|home| home.join(".mimir").join("AGENTS.md"))
        .and_then(|path| load_instruction_file(&path, InstructionScope::User, None))
    {
        files.push(info);
    }

    for dir in ancestor_dirs(project_root) {
        let root = include_root(&dir);
        let project_path = dir.join("AGENTS.md");
        if let Some(info) =
            load_instruction_file(&project_path, InstructionScope::Project, Some(&root))
        {
            files.push(info);
        }

        let local_path = dir.join(".mimir").join("AGENTS.md");
        if let Some(info) = load_instruction_file(&local_path, InstructionScope::Local, Some(&root))
        {
            files.push(info);
        }
    }

    files
}

fn ancestor_dirs(project_root: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut current = project_root.to_path_buf();

    loop {
        dirs.push(current.clone());
        if !current.pop() {
            break;
        }
    }

    dirs.reverse();
    dirs
}

/// The repository containing `dir`, or `dir` itself outside one, with links resolved.
fn include_root(dir: &Path) -> PathBuf {
    let dir = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
    dir.ancestors()
        .find(|ancestor| ancestor.join(".git").exists())
        .unwrap_or(&dir)
        .to_path_buf()
}

/// Whether `path`, with links followed, is inside `root`. No root allows all.
fn is_inside(path: &Path, root: Option<&Path>) -> bool {
    root.is_none_or(|root| {
        path.canonicalize()
            .is_ok_and(|resolved| resolved.starts_with(root))
    })
}

/// Opening a pipe or device could block the start or never end.
fn is_regular_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|metadata| metadata.is_file())
}

fn load_instruction_file(
    path: &Path,
    scope: InstructionScope,
    root: Option<&Path>,
) -> Option<InstructionFileInfo> {
    if !is_inside(path, root) || !is_regular_file(path) {
        return None;
    }
    let content = std::fs::read_to_string(path).ok()?;
    if content.trim().is_empty() {
        return None;
    }

    let mtime = std::fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
        .and_then(|modified| modified.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |duration| duration.as_secs());

    let body = mimir_types::markdown::strip_frontmatter(&content).trim_start_matches('\n');
    let base_dir = path.parent().unwrap_or(Path::new("."));
    let mut visited = HashSet::new();
    visited.insert(path.to_path_buf());
    let expanded = expand_includes(body, base_dir, root, &mut visited, 0);

    Some(InstructionFileInfo {
        path: path.to_path_buf(),
        scope,
        content: expanded,
        mtime,
    })
}

fn expand_includes(
    content: &str,
    base_dir: &Path,
    root: Option<&Path>,
    visited: &mut HashSet<PathBuf>,
    depth: usize,
) -> String {
    if depth >= MAX_INCLUDE_DEPTH {
        return content.to_string();
    }

    let mut result = String::new();

    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(include_path) = trimmed.strip_prefix("@include ") {
            let include_path = include_path.trim();
            let expanded_path = if let Some(rest) = include_path.strip_prefix("~/") {
                let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
                home.join(rest)
            } else {
                base_dir.join(include_path)
            };

            if visited.contains(&expanded_path) {
                let _ = writeln!(result, "<!-- circular @include: {include_path} -->");
                continue;
            }

            if expanded_path.exists() && !is_inside(&expanded_path, root) {
                let _ = writeln!(
                    result,
                    "<!-- @include outside the project: {include_path} -->"
                );
                continue;
            }

            if let Ok(meta) = std::fs::metadata(&expanded_path)
                && meta.len() > MAX_INCLUDE_SIZE
            {
                let _ = writeln!(
                    result,
                    "<!-- @include too large: {include_path} ({} bytes, max {MAX_INCLUDE_SIZE}) -->",
                    meta.len(),
                );
                continue;
            }

            if is_regular_file(&expanded_path)
                && let Ok(included_content) = std::fs::read_to_string(&expanded_path)
            {
                visited.insert(expanded_path.clone());
                let included_dir = expanded_path.parent().unwrap_or(base_dir);
                let expanded =
                    expand_includes(&included_content, included_dir, root, visited, depth + 1);
                result.push_str(&expanded);
                result.push('\n');
            } else {
                let _ = writeln!(result, "<!-- @include not found: {include_path} -->");
            }
        } else {
            result.push_str(line);
            result.push('\n');
        }
    }

    result
}

#[must_use]
pub fn build_instruction_prompt(files: &[InstructionFileInfo]) -> String {
    let global = files
        .iter()
        .filter(|file| file.scope == InstructionScope::User)
        .filter_map(trimmed_content)
        .collect::<Vec<_>>()
        .join("\n\n");
    let local = files
        .iter()
        .filter(|file| file.scope != InstructionScope::User)
        .filter_map(trimmed_content)
        .collect::<Vec<_>>()
        .join("\n\n");

    if global.is_empty() && local.is_empty() {
        return String::new();
    }

    let mut prompt = String::from("<guidelines>\n");

    if !global.is_empty() {
        prompt.push_str("<guideline_source name=\"global\" priority=\"lower\">\n");
        prompt.push_str(&global);
        prompt.push_str("\n</guideline_source>\n\n");
    }

    if !local.is_empty() {
        prompt.push_str("<guideline_source name=\"local_project\" priority=\"higher\">\n");
        prompt.push_str(&local);
        prompt.push_str("\n</guideline_source>\n\n");
    }

    if !global.is_empty() && !local.is_empty() {
        prompt.push_str(
            "<priority>If global and local guidelines conflict, local_project takes precedence.</priority>\n",
        );
    }

    prompt.push_str("</guidelines>");
    prompt
}

fn trimmed_content(file: &InstructionFileInfo) -> Option<&str> {
    let content = file.content.trim();
    (!content.is_empty()).then_some(content)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(path: &Path, text: &str) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    fn prompt(project: &Path) -> String {
        build_instruction_prompt(&load_all_instruction_files(project))
    }

    #[test]
    fn project_instructions_include_only_files_of_their_project() {
        let temp = tempfile::tempdir().unwrap();
        let project = temp.path().join("project");
        let secret = temp.path().join("secret.txt");
        write(&secret, "PRIVATE-KEY");
        write(&project.join("docs/style.md"), "Use tabs.");
        write(
            &project.join("AGENTS.md"),
            &format!(
                "@include docs/style.md\n@include ../secret.txt\n@include {}\nEnd.",
                secret.display()
            ),
        );
        write(&project.join(".mimir/AGENTS.md"), "Local.");
        let text = prompt(&project);
        assert!(!text.contains("PRIVATE-KEY"), "{text}");
        assert!(
            text.contains("@include outside the project: ../secret.txt"),
            "{text}"
        );
        assert!(text.contains("End.") && text.contains("Local."), "{text}");
        assert!(text.contains("Use tabs."), "{text}");
    }

    #[test]
    fn a_folder_of_a_repository_includes_from_the_whole_repository() {
        let temp = tempfile::tempdir().unwrap();
        let repository = temp.path().join("repository");
        std::fs::create_dir_all(repository.join(".git")).unwrap();
        write(&repository.join("shared.md"), "Shared rule.");
        write(&repository.join("app/AGENTS.md"), "@include ../shared.md");
        let text = prompt(&repository.join("app"));
        assert!(text.contains("Shared rule."), "{text}");
    }

    #[test]
    fn the_users_own_file_includes_from_anywhere() {
        let temp = tempfile::tempdir().unwrap();
        let elsewhere = temp.path().join("elsewhere/rules.txt");
        write(&elsewhere, "My rule.");
        let own = temp.path().join("home/AGENTS.md");
        write(&own, &format!("@include {}", elsewhere.display()));
        let info = load_instruction_file(&own, InstructionScope::User, None).unwrap();
        assert!(info.content.contains("My rule."), "{}", info.content);
    }

    #[cfg(unix)]
    #[test]
    fn a_linked_instruction_file_cannot_leave_the_project() {
        use std::os::unix::fs::symlink;
        let temp = tempfile::tempdir().unwrap();
        let project = temp.path().join("project");
        write(&temp.path().join("private.md"), "PRIVATE");
        write(&project.join("CLAUDE.md"), "Shared rules.");
        for (target, loads) in [("../private.md", false), ("CLAUDE.md", true)] {
            let link = project.join("AGENTS.md");
            let _ = std::fs::remove_file(&link);
            symlink(target, &link).unwrap();
            let text = prompt(&project);
            assert!(!text.contains("PRIVATE"), "{text}");
            assert_eq!(text.contains("Shared rules."), loads, "{text}");
        }
        std::fs::remove_file(project.join("AGENTS.md")).unwrap();
        symlink(temp.path(), project.join("docs")).unwrap();
        write(&project.join("AGENTS.md"), "@include docs/private.md");
        assert!(!prompt(&project).contains("PRIVATE"));
    }

    #[cfg(unix)]
    #[test]
    fn pipes_and_devices_do_not_block_loading() {
        let temp = tempfile::tempdir().unwrap();
        let own = temp.path().join("home/AGENTS.md");
        write(&own, "@include pipe\n@include /dev/zero\nEnd.");
        let pipe = temp.path().join("home/pipe");
        let project = temp.path().join("project");
        std::fs::create_dir_all(&project).unwrap();
        for path in [&pipe, &project.join("AGENTS.md")] {
            let made = std::process::Command::new("mkfifo").arg(path).status();
            assert!(made.unwrap().success());
        }
        let (send, receive) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let own = load_instruction_file(&own, InstructionScope::User, None);
            let _ = send.send((own.unwrap().content, prompt(&project)));
        });
        let (own, project) = receive
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("loading must not wait for a pipe");
        assert!(
            own.contains("End.") && own.contains("not found: pipe"),
            "{own}"
        );
        assert!(!project.contains("local_project"), "{project}");
    }
}
