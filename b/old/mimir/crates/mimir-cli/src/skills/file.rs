// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    fs, io,
    path::{Path, PathBuf},
};

use mimir_tools::skills::discovery::{
    PROJECT_AGENTS_SKILLS_DIR, PROJECT_MIMIR_SKILLS_DIR, extra_skill_root, parse_disk_skill,
};

#[derive(Clone, Debug)]
pub(crate) struct SkillFile {
    path: PathBuf,
    content: String,
}

impl SkillFile {
    pub(crate) fn open(path: &Path, cwd: &Path, trusted: bool) -> io::Result<Self> {
        Self::open_in(path, &roots(cwd, trusted))
    }

    fn open_in(path: &Path, roots: &[PathBuf]) -> io::Result<Self> {
        let inside_root = roots.iter().any(|root| {
            path.strip_prefix(root).is_ok_and(|relative| {
                relative.components().count() == 2 && relative.ends_with("SKILL.md")
            })
        });
        if !inside_root {
            return Err(invalid("skill is outside writable native roots"));
        }
        Ok(Self {
            path: path.to_path_buf(),
            content: fs::read_to_string(path)?,
        })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn content(&self) -> &str {
        &self.content
    }

    pub(crate) fn edit(&self, content: &str) -> io::Result<()> {
        parse_disk_skill(&self.path, content).map_err(invalid)?;
        crate::config::replace_if_unchanged(
            &self.path,
            Some(self.content.as_bytes()),
            content.as_bytes(),
        )
    }

    pub(crate) fn remove(&self) -> io::Result<()> {
        self.ensure_unchanged()?;
        fs::remove_dir_all(self.path.parent().expect("skill file has a directory"))
    }

    fn ensure_unchanged(&self) -> io::Result<()> {
        if fs::read_to_string(&self.path).ok().as_deref() == Some(self.content.as_str()) {
            Ok(())
        } else {
            Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "skill changed on disk; refresh before saving or removing",
            ))
        }
    }
}

/// Global roots intentionally do not follow `MIMIR_CODING_AGENT_DIR`.
fn roots(cwd: &Path, trusted: bool) -> Vec<PathBuf> {
    let mut bases = dirs::home_dir().into_iter().collect::<Vec<_>>();
    if trusted {
        bases.push(cwd.to_path_buf());
    }
    let mut roots = bases
        .iter()
        .flat_map(|base| {
            [PROJECT_MIMIR_SKILLS_DIR, PROJECT_AGENTS_SKILLS_DIR].map(|root| base.join(root))
        })
        .collect::<Vec<_>>();
    roots.extend(extra_skill_root());
    roots
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}
