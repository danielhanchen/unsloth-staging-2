// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Mutable opens reject multiply-linked files, but a same-user process can still add a hard link afterwards.

use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::{Error, ErrorKind, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use cap_fs_ext::{DirExt, FollowSymlinks, MetadataExt as _, OpenOptionsFollowExt};
use cap_std::ambient_authority;
use cap_std::fs::{Dir, OpenOptions};

#[derive(Clone)]
pub struct ContainedDir {
    inner: Arc<Dir>,
    parent: Arc<Dir>,
    leaf: Arc<OsString>,
    display_path: Arc<PathBuf>,
}

impl std::fmt::Debug for ContainedDir {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ContainedDir")
            .field("display_path", &self.display_path)
            .finish_non_exhaustive()
    }
}

impl ContainedDir {
    /// Opens or creates a directory without following any directory component.
    pub fn open(path: impl AsRef<Path>, create: bool) -> std::io::Result<Option<Self>> {
        let display_path = absolute_path(path.as_ref())?;
        let (inner, parent, leaf) = open_absolute_dir(&display_path, create)?;
        Ok(inner.map(|inner| Self {
            inner: Arc::new(inner),
            parent: Arc::new(parent.expect("a non-root directory has a parent handle")),
            leaf: Arc::new(leaf.expect("a non-root directory has a leaf name")),
            display_path: Arc::new(display_path),
        }))
    }

    /// Returns the configured path for diagnostics only.
    #[must_use]
    pub fn display_path(&self) -> &Path {
        &self.display_path
    }

    pub fn open_read(&self, relative: impl AsRef<Path>) -> std::io::Result<File> {
        self.open_file(relative.as_ref(), false, |options| {
            options.read(true);
        })
    }

    /// Callers must revalidate before acknowledging a mutation: a hard link can be added after this check.
    pub fn open_append(&self, relative: impl AsRef<Path>) -> std::io::Result<File> {
        self.open_file(relative.as_ref(), true, |options| {
            options.create(true).append(true);
        })
    }

    /// Opens a regular file for writing without truncating it.
    pub fn open_write(&self, relative: impl AsRef<Path>) -> std::io::Result<File> {
        self.open_file(relative.as_ref(), true, |options| {
            options.write(true);
        })
    }

    pub fn create_new(&self, relative: impl AsRef<Path>) -> std::io::Result<File> {
        self.open_file(relative.as_ref(), true, |options| {
            options.write(true).create_new(true);
        })
    }

    pub fn open_lock(&self, relative: impl AsRef<Path>) -> std::io::Result<File> {
        self.open_file(relative.as_ref(), true, |options| {
            options.create(true).read(true).write(true);
        })
    }

    pub fn read(&self, relative: impl AsRef<Path>) -> std::io::Result<Vec<u8>> {
        let mut file = self.open_read(relative)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        Ok(bytes)
    }

    pub fn metadata(
        &self,
        relative: impl AsRef<Path>,
    ) -> std::io::Result<Option<cap_std::fs::Metadata>> {
        let relative = relative.as_ref();
        let (parent, leaf) = self.open_parent(relative, false)?;
        match parent.symlink_metadata(leaf) {
            Ok(metadata) if metadata.file_type().is_symlink() => Err(invalid_path(
                "filesystem leaf is a symlink or reparse point",
            )),
            Ok(metadata) => Ok(Some(metadata)),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        }
    }

    pub fn open_child(&self, name: impl AsRef<Path>) -> std::io::Result<Self> {
        self.ensure_still_named()?;
        let (parent, leaf) = split_relative(name.as_ref())?;
        if !parent.as_os_str().is_empty() {
            return Err(invalid_path("contained child must be one path component"));
        }
        let child = self.inner.open_dir_nofollow(leaf)?;
        self.ensure_still_named()?;
        Ok(Self {
            inner: Arc::new(child),
            parent: Arc::new(self.inner.try_clone()?),
            leaf: Arc::new(leaf.to_os_string()),
            display_path: Arc::new(self.display_path.join(leaf)),
        })
    }

    pub fn create_dir_all(&self, relative: impl AsRef<Path>) -> std::io::Result<()> {
        let _ = self.open_relative_dir(relative.as_ref(), true)?;
        Ok(())
    }

    pub fn entry_names(&self, relative: impl AsRef<Path>) -> std::io::Result<Vec<OsString>> {
        let dir = self.open_relative_dir(relative.as_ref(), false)?;
        let mut names = Vec::new();
        for entry in dir.read_dir(".")? {
            names.push(entry?.file_name());
        }
        Ok(names)
    }

    pub fn hard_link(
        &self,
        source: impl AsRef<Path>,
        target: impl AsRef<Path>,
    ) -> std::io::Result<()> {
        self.ensure_still_named()?;
        let (source_parent, source_leaf) = self.open_parent(source.as_ref(), false)?;
        let (target_parent, target_leaf) = self.open_parent(target.as_ref(), false)?;
        source_parent.hard_link(source_leaf, &target_parent, target_leaf)?;
        sync_dir(&target_parent)?;
        self.ensure_still_named()
    }

    pub fn rename(
        &self,
        source: impl AsRef<Path>,
        target: impl AsRef<Path>,
    ) -> std::io::Result<()> {
        self.ensure_still_named()?;
        let (source_parent, source_leaf) = self.open_parent(source.as_ref(), false)?;
        let (target_parent, target_leaf) = self.open_parent(target.as_ref(), false)?;
        source_parent.rename(source_leaf, &target_parent, target_leaf)?;
        sync_dir(&source_parent)?;
        if !same_directory(&source_parent, &target_parent)? {
            sync_dir(&target_parent)?;
        }
        self.ensure_still_named()
    }

    /// Atomic but not synced: a crash may lose this file, so callers must be able to rebuild it.
    pub fn write_cache(&self, relative: impl AsRef<Path>, bytes: &[u8]) -> std::io::Result<()> {
        self.ensure_still_named()?;
        let (parent, leaf) = split_relative(relative.as_ref())?;
        let temporary = parent.join(format!(".cache-{}.tmp", uuid::Uuid::new_v4()));
        let (temporary_parent, temporary_leaf) = self.open_parent(&temporary, false)?;
        let mut options = OpenOptions::new();
        options
            .write(true)
            .create_new(true)
            .follow(FollowSymlinks::No);
        let mut file = temporary_parent
            .open_with(temporary_leaf, &options)?
            .into_std();
        let result = (|| {
            self.validate_mutable_file(&file)?;
            file.write_all(bytes)?;
            self.validate_mutable_file(&file)?;
            drop(file);
            let (source_parent, source_leaf) = self.open_parent(&temporary, false)?;
            let (target_parent, target_leaf) =
                self.open_parent(parent.join(leaf).as_path(), false)?;
            source_parent.rename(source_leaf, &target_parent, target_leaf)?;
            self.ensure_still_named()
        })();
        if result.is_err() {
            let (parent, leaf) = self.open_parent(&temporary, false)?;
            let _ = parent.remove_file(leaf);
        }
        result
    }
    pub fn remove_file(&self, relative: impl AsRef<Path>) -> std::io::Result<()> {
        self.ensure_still_named()?;
        let (parent, leaf) = self.open_parent(relative.as_ref(), false)?;
        parent.remove_file(leaf)?;
        sync_dir(&parent)?;
        self.ensure_still_named()
    }

    pub fn remove_dir_all(&self, relative: impl AsRef<Path>) -> std::io::Result<()> {
        self.ensure_still_named()?;
        let (parent, leaf) = self.open_parent(relative.as_ref(), false)?;
        let opened = parent.open_dir_nofollow(&leaf)?;
        opened.remove_open_dir_all()?;
        sync_dir(&parent)?;
        self.ensure_still_named()
    }

    pub fn remove_self(&self) -> std::io::Result<()> {
        self.ensure_still_named()?;
        let opened = self.inner.try_clone()?;
        opened.remove_open_dir_all()?;
        sync_dir(&self.parent)
    }

    pub fn is_still_named(&self) -> std::io::Result<bool> {
        let current = match self.parent.open_dir_nofollow(&*self.leaf) {
            Ok(current) => current,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(false),
            Err(error) => return Err(error),
        };
        same_directory(&self.inner, &current)
    }

    pub fn ensure_still_named(&self) -> std::io::Result<()> {
        if self.is_still_named()? {
            Ok(())
        } else {
            Err(invalid_path(
                "configured filesystem root was replaced or detached",
            ))
        }
    }

    pub fn sync(&self) -> std::io::Result<()> {
        self.ensure_still_named()?;
        sync_dir(&self.inner)?;
        self.ensure_still_named()
    }

    /// Revalidates a mutable file before acknowledging its mutation.
    pub fn validate_mutable_file(&self, file: &File) -> std::io::Result<()> {
        self.ensure_still_named()?;
        reject_multiple_links(file)?;
        self.ensure_still_named()
    }

    fn open_file(
        &self,
        relative: &Path,
        mutable: bool,
        configure: impl FnOnce(&mut OpenOptions),
    ) -> std::io::Result<File> {
        if mutable {
            self.ensure_still_named()?;
        }
        let (parent, leaf) = self.open_parent(relative, false)?;

        let existed = match parent.symlink_metadata(&leaf) {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                return Err(invalid_path(
                    "filesystem leaf is a symlink or reparse point",
                ));
            }
            Ok(_) => true,
            Err(error) if error.kind() == ErrorKind::NotFound => false,
            Err(error) => return Err(error),
        };
        let mut options = OpenOptions::new();
        configure(&mut options);
        options.follow(FollowSymlinks::No);
        let file = match parent.open_with(leaf, &options) {
            Ok(file) => file.into_std(),
            Err(error) if is_link_loop(&error) => {
                return Err(invalid_path(
                    "filesystem leaf is a symlink or reparse point",
                ));
            }
            Err(error) => return Err(error),
        };
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(invalid_path("filesystem leaf is not a regular file"));
        }
        if mutable {
            reject_multiple_links(&file)?;
            if !existed {
                sync_dir(&parent)?;
            }
            self.ensure_still_named()?;
        }
        Ok(file)
    }

    fn open_parent(&self, relative: &Path, create: bool) -> std::io::Result<(Dir, OsString)> {
        let (parent, leaf) = split_relative(relative)?;
        let parent = self.open_relative_dir(parent, create)?;
        Ok((parent, leaf.to_os_string()))
    }

    fn open_relative_dir(&self, relative: &Path, create: bool) -> std::io::Result<Dir> {
        let mut current = self.inner.try_clone()?;
        for component in relative.components() {
            let Component::Normal(name) = component else {
                return Err(invalid_path(
                    "filesystem path must contain only normal components",
                ));
            };
            current = open_child_dir(&current, name, create)?
                .ok_or_else(|| Error::new(ErrorKind::NotFound, "contained directory not found"))?;
        }
        Ok(current)
    }
}

fn absolute_path(path: &Path) -> std::io::Result<PathBuf> {
    let path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(invalid_path(
            "filesystem root cannot contain parent components",
        ));
    }
    Ok(path)
}

fn open_absolute_dir(
    path: &Path,
    create: bool,
) -> std::io::Result<(Option<Dir>, Option<Dir>, Option<OsString>)> {
    let mut anchor = PathBuf::new();
    let mut normal = Vec::new();
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => anchor.push(prefix.as_os_str()),
            Component::RootDir => anchor.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(invalid_path(
                    "filesystem root cannot contain parent components",
                ));
            }
            Component::Normal(name) => normal.push(name.to_os_string()),
        }
    }
    if normal.is_empty() {
        return Err(invalid_path(
            "filesystem root must not be a filesystem volume root",
        ));
    }
    if anchor.as_os_str().is_empty() {
        return Err(invalid_path("filesystem root is not absolute"));
    }

    let mut current = Dir::open_ambient_dir(anchor, ambient_authority())?;
    let mut parent = None;
    for name in &normal {
        parent = Some(current.try_clone()?);
        let Some(next) = open_child_dir(&current, name, create)? else {
            return Ok((None, parent, Some(name.clone())));
        };
        current = next;
    }
    Ok((Some(current), parent, normal.last().cloned()))
}

fn open_child_dir(parent: &Dir, name: &OsStr, create: bool) -> std::io::Result<Option<Dir>> {
    match parent.open_dir_nofollow(name) {
        Ok(dir) => Ok(Some(dir)),
        Err(error) if error.kind() == ErrorKind::NotFound && create => {
            let created = match parent.create_dir(name) {
                Ok(()) => true,
                Err(error) if error.kind() == ErrorKind::AlreadyExists => false,
                Err(error) => return Err(error),
            };
            let opened = parent.open_dir_nofollow(name)?;
            if created {
                sync_dir(parent)?;
            }
            Ok(Some(opened))
        }
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) if error.kind() == ErrorKind::NotADirectory || is_link_loop(&error) => Err(
            invalid_path("filesystem directory component is not a real directory"),
        ),
        Err(error) => Err(error),
    }
}

fn split_relative(path: &Path) -> std::io::Result<(&Path, &OsStr)> {
    if path.as_os_str().is_empty() || path.is_absolute() {
        return Err(invalid_path(
            "filesystem path must be non-empty and relative",
        ));
    }
    if path
        .components()
        .any(|component| !matches!(component, Component::Normal(_)))
    {
        return Err(invalid_path(
            "filesystem path must contain only normal components",
        ));
    }
    let leaf = path
        .file_name()
        .ok_or_else(|| invalid_path("filesystem path has no leaf"))?;
    Ok((path.parent().unwrap_or_else(|| Path::new("")), leaf))
}

fn same_directory(left: &Dir, right: &Dir) -> std::io::Result<bool> {
    let left = left.dir_metadata()?;
    let right = right.dir_metadata()?;
    Ok(left.dev() == right.dev() && left.ino() == right.ino())
}

fn reject_multiple_links(file: &File) -> std::io::Result<()> {
    if cap_std::fs::Metadata::from_file(file)?.nlink() > 1 {
        Err(invalid_path(
            "mutable filesystem leaf has multiple hard links",
        ))
    } else {
        Ok(())
    }
}

fn sync_dir(dir: &Dir) -> std::io::Result<()> {
    let mut options = OpenOptions::new();
    options.read(true);
    let opened = dir
        .open_with(".", &options)
        .map(cap_std::fs::File::into_std);
    match opened.and_then(|file| file.sync_all()) {
        Ok(()) => Ok(()),
        #[cfg(windows)]
        Err(error)
            if matches!(
                error.kind(),
                ErrorKind::InvalidInput | ErrorKind::Unsupported | ErrorKind::PermissionDenied
            ) =>
        {
            Ok(())
        }
        Err(error) => Err(error),
    }
}

#[cfg(unix)]
fn is_link_loop(error: &Error) -> bool {
    // 40 is `ELOOP` on Linux; its `ErrorKind` is not yet stable.
    error.raw_os_error() == Some(40)
}

#[cfg(windows)]
fn is_link_loop(_: &Error) -> bool {
    false
}

fn invalid_path(message: &'static str) -> Error {
    Error::new(ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mutable_hard_linked_leaves_are_rejected_without_mutation() {
        let root = tempfile::tempdir().expect("root should be created");
        let external = tempfile::tempdir().expect("external root should be created");
        let external_jsonl = external.path().join("session.jsonl");
        let external_lock = external.path().join("session.lock");
        std::fs::write(&external_jsonl, b"original\n").expect("JSONL fixture should be written");
        std::fs::write(&external_lock, b"lock-data").expect("lock fixture should be written");
        std::fs::hard_link(&external_jsonl, root.path().join("session.jsonl"))
            .expect("JSONL hard link should be created");
        std::fs::hard_link(&external_lock, root.path().join("session.lock"))
            .expect("lock hard link should be created");
        let contained = ContainedDir::open(root.path().canonicalize().unwrap(), false)
            .expect("root should open")
            .expect("root should exist");

        assert!(contained.open_append("session.jsonl").is_err());
        assert!(contained.open_write("session.jsonl").is_err());
        assert!(contained.open_lock("session.lock").is_err());
        assert_eq!(std::fs::read(&external_jsonl).unwrap(), b"original\n");
        assert_eq!(std::fs::read(&external_lock).unwrap(), b"lock-data");
    }

    #[cfg(unix)]
    #[test]
    fn detached_root_rejects_mutation() {
        let parent = tempfile::tempdir().expect("parent should be created");
        let configured = parent.path().canonicalize().unwrap().join("root");
        let detached = parent.path().join("detached");
        std::fs::create_dir(&configured).expect("configured root should be created");
        let contained = ContainedDir::open(&configured, false)
            .expect("root should open")
            .expect("root should exist");
        std::fs::rename(&configured, &detached).expect("opened root should be detached");
        std::fs::create_dir(&configured).expect("replacement root should be created");

        assert!(contained.open_append("session.jsonl").is_err());
        assert!(!detached.join("session.jsonl").exists());
        assert!(!configured.join("session.jsonl").exists());
    }

    #[test]
    fn equivalent_root_spellings_share_the_same_directory() {
        let parent = tempfile::tempdir().expect("parent should be created");
        let root = parent.path().canonicalize().unwrap().join("root");
        std::fs::create_dir(&root).expect("root should be created");
        let direct = ContainedDir::open(&root, false).unwrap().unwrap();
        let equivalent =
            ContainedDir::open(parent.path().canonicalize().unwrap().join("./root"), false)
                .unwrap()
                .unwrap();
        let mut file = direct.create_new("shared").expect("file should be created");
        file.write_all(b"shared").expect("file should be written");
        file.sync_data().expect("file should sync");
        direct.validate_mutable_file(&file).unwrap();

        assert_eq!(equivalent.read("shared").unwrap(), b"shared");
    }
    #[test]
    fn remove_self_preserves_sibling_trees() {
        let temp = tempfile::tempdir().unwrap();
        let owned = temp.path().join("session-a");
        let sibling = temp.path().join("session-b");
        std::fs::create_dir(&owned).unwrap();
        std::fs::create_dir(&sibling).unwrap();
        std::fs::write(owned.join("output.txt"), "owned").unwrap();
        std::fs::write(sibling.join("output.txt"), "sibling").unwrap();
        ContainedDir::open(&owned, false)
            .unwrap()
            .unwrap()
            .remove_self()
            .unwrap();
        assert!(!owned.exists());
        assert_eq!(
            std::fs::read_to_string(sibling.join("output.txt")).unwrap(),
            "sibling"
        );
        assert!(ContainedDir::open(&owned, false).unwrap().is_none());
    }
}
