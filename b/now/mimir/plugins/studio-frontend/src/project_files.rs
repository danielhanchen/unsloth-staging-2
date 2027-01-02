// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::protocol::{Error, MAX_PATH};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const MAX_FILE_BYTES: usize = 262_144;
const MAX_ENTRIES: usize = 512;
const MAX_SEARCH_RESULTS: usize = 100;
const MAX_SCAN: usize = 32_768;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DirectoryRequest {
    pub project_path: String,
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub show_hidden: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchRequest {
    pub project_path: String,
    pub query: String,
    #[serde(default)]
    pub show_hidden: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileRequest {
    pub project_path: String,
    pub path: String,
    #[serde(default)]
    pub offset: u64,
    #[serde(default = "default_limit")]
    pub limit: usize,
    pub revision: Option<String>,
}

fn default_limit() -> usize {
    131_072
}

pub enum Operation {
    Directory(DirectoryRequest),
    Search(SearchRequest),
    File(FileRequest),
}

fn validate_root(root: &str) -> Result<(), Error> {
    if root.is_empty() || root.len() > MAX_PATH || root.chars().any(char::is_control) {
        return Err(Error::invalid());
    }
    Ok(())
}

fn validate_path(path: &str, empty: bool) -> Result<(), Error> {
    if path.len() > MAX_PATH
        || path.chars().any(char::is_control)
        || path.contains('\\')
        || path.contains(':')
        || (!empty && path.is_empty())
        || (!path.is_empty() && path.split('/').any(|part| matches!(part, "" | "." | "..")))
    {
        return Err(Error::new(
            "invalid",
            "Choose a relative path inside the selected project.",
        ));
    }
    Ok(())
}

pub fn directory_request(value: Value) -> Result<Operation, Error> {
    let request: DirectoryRequest = serde_json::from_value(value).map_err(|_| Error::invalid())?;
    validate_root(&request.project_path)?;
    validate_path(&request.path, true)?;
    Ok(Operation::Directory(request))
}

pub fn search_request(value: Value) -> Result<Operation, Error> {
    let request: SearchRequest = serde_json::from_value(value).map_err(|_| Error::invalid())?;
    validate_root(&request.project_path)?;
    if request.query.trim().is_empty()
        || request.query.len() > 1024
        || request.query.chars().any(char::is_control)
    {
        return Err(Error::invalid());
    }
    Ok(Operation::Search(request))
}

pub fn file_request(value: Value) -> Result<Operation, Error> {
    let request: FileRequest = serde_json::from_value(value).map_err(|_| Error::invalid())?;
    validate_root(&request.project_path)?;
    validate_path(&request.path, false)?;
    if !(4..=MAX_FILE_BYTES).contains(&request.limit)
        || request.offset > crate::protocol::MAX_REQUEST_ID
        || (request.offset > 0 && request.revision.is_none())
        || request.revision.as_ref().is_some_and(|revision| {
            revision.is_empty() || revision.len() > 128 || revision.chars().any(char::is_control)
        })
    {
        return Err(Error::invalid());
    }
    Ok(Operation::File(request))
}

#[derive(Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum EntryKind {
    File,
    Directory,
    Symlink,
    Other,
}

#[derive(Serialize)]
struct Entry {
    name: String,
    path: String,
    kind: EntryKind,
}

fn sort_entries(entries: &mut [Entry]) {
    entries.sort_by_cached_key(|entry| {
        (
            entry.kind != EntryKind::Directory,
            entry.name.to_lowercase(),
            entry.path.clone(),
        )
    });
}

fn line_prefix(text: &str) -> &str {
    text.match_indices('\n')
        .nth(4095)
        .map_or(text, |(index, _)| &text[..index + 1])
}

fn text_prefix(bytes: &[u8], more: bool) -> (&'static str, Option<&str>) {
    if bytes.contains(&0) {
        return ("binary", None);
    }
    match std::str::from_utf8(bytes) {
        Ok(text) => ("text", Some(line_prefix(text))),
        Err(error) if more && error.error_len().is_none() => (
            "text",
            std::str::from_utf8(&bytes[..error.valid_up_to()])
                .ok()
                .map(line_prefix),
        ),
        Err(_) => ("unsupported", None),
    }
}

#[cfg(target_os = "wasi")]
mod filesystem {
    use super::*;
    use mimir_plugin_sdk::raw::host_paths;
    use serde_json::json;
    use std::collections::VecDeque;
    use wasip3::filesystem::{
        preopens,
        types::{
            Descriptor, DescriptorFlags, DescriptorStat, DescriptorType, ErrorCode, OpenFlags,
            PathFlags,
        },
    };

    fn io_error(error: ErrorCode) -> Error {
        match error {
            ErrorCode::NoEntry => Error::new("not_found", "The project path no longer exists."),
            ErrorCode::Access | ErrorCode::NotPermitted | ErrorCode::Loop => Error::new(
                "denied",
                "The project path is inaccessible or is a symbolic link.",
            ),
            ErrorCode::NotDirectory | ErrorCode::IsDirectory | ErrorCode::Invalid => {
                Error::new("invalid", "The project path has a different file type.")
            }
            _ => Error::new("failed", "The project path could not be read."),
        }
    }

    async fn root(path: &str) -> Result<Descriptor, Error> {
        let guest = host_paths::to_guest(path)
            .map_err(|_| Error::new("invalid", "Choose an absolute project folder."))?;
        let (descriptor, prefix) = preopens::get_directories()
            .into_iter()
            .filter(|(_, prefix)| {
                guest == *prefix
                    || guest
                        .strip_prefix(prefix)
                        .is_some_and(|rest| prefix.ends_with('/') || rest.starts_with('/'))
            })
            .max_by_key(|(_, prefix)| prefix.len())
            .ok_or_else(|| {
                Error::new(
                    "denied",
                    "The selected project is outside the host filesystem.",
                )
            })?;
        let relative = guest
            .strip_prefix(&prefix)
            .unwrap_or(&guest)
            .trim_start_matches('/');
        descriptor
            .open_at(
                PathFlags::SYMLINK_FOLLOW,
                if relative.is_empty() { "." } else { relative }.to_owned(),
                OpenFlags::DIRECTORY,
                DescriptorFlags::READ,
            )
            .await
            .map_err(io_error)
    }

    async fn directory_at(root: &Descriptor, path: &str) -> Result<Descriptor, Error> {
        let mut directory = root
            .open_at(
                PathFlags::empty(),
                ".".into(),
                OpenFlags::DIRECTORY,
                DescriptorFlags::READ,
            )
            .await
            .map_err(io_error)?;
        for part in path.split('/').filter(|part| !part.is_empty()) {
            directory = directory
                .open_at(
                    PathFlags::empty(),
                    part.to_owned(),
                    OpenFlags::DIRECTORY,
                    DescriptorFlags::READ,
                )
                .await
                .map_err(io_error)?;
        }
        Ok(directory)
    }

    fn entry(name: String, parent: &str, kind: DescriptorType) -> Option<Entry> {
        if validate_path(&name, false).is_err() || name.contains('/') {
            return None;
        }
        let path = if parent.is_empty() {
            name.clone()
        } else {
            format!("{parent}/{name}")
        };
        if path.len() > MAX_PATH {
            return None;
        }
        Some(Entry {
            name,
            path,
            kind: match kind {
                DescriptorType::RegularFile => EntryKind::File,
                DescriptorType::Directory => EntryKind::Directory,
                DescriptorType::SymbolicLink => EntryKind::Symlink,
                _ => EntryKind::Other,
            },
        })
    }

    async fn directory(request: DirectoryRequest) -> Result<Value, Error> {
        let project = root(&request.project_path).await?;
        let directory = directory_at(&project, &request.path).await?;
        let (mut stream, done) = directory.read_directory();
        let mut entries = Vec::new();
        let mut scanned = 0;
        let mut truncated = false;
        'reading: loop {
            let (_, batch) = stream.read(Vec::with_capacity(64)).await;
            if batch.is_empty() {
                break;
            }
            for item in batch {
                scanned += 1;
                if scanned > MAX_SCAN {
                    truncated = true;
                    break 'reading;
                }
                if !request.show_hidden && item.name.starts_with('.') {
                    continue;
                }
                if let Some(item) = entry(item.name, &request.path, item.type_) {
                    if entries.len() == MAX_ENTRIES {
                        truncated = true;
                        break 'reading;
                    }
                    entries.push(item);
                }
            }
        }
        drop(stream);
        let completion = done.await;
        if !truncated {
            completion.map_err(io_error)?;
        }
        sort_entries(&mut entries);
        Ok(json!({"path": request.path, "entries": entries, "truncated": truncated}))
    }

    async fn search(request: SearchRequest) -> Result<Value, Error> {
        let project = root(&request.project_path).await?;
        let query = request.query.trim().to_lowercase();
        let mut pending = VecDeque::from([String::new()]);
        let mut entries = Vec::new();
        let mut scanned = 0;
        let mut truncated = false;
        while let Some(path) = pending.pop_front() {
            let directory = match directory_at(&project, &path).await {
                Ok(directory) => directory,
                Err(_) if !path.is_empty() => {
                    truncated = true;
                    continue;
                }
                Err(error) => return Err(error),
            };
            let (mut stream, done) = directory.read_directory();
            let mut stopped = false;
            'reading: loop {
                let (_, batch) = stream.read(Vec::with_capacity(64)).await;
                if batch.is_empty() {
                    break;
                }
                for item in batch {
                    scanned += 1;
                    if scanned > MAX_SCAN {
                        stopped = true;
                        break 'reading;
                    }
                    if (!request.show_hidden && item.name.starts_with('.'))
                        || matches!(item.name.as_str(), ".git" | ".hg" | ".svn")
                    {
                        continue;
                    }
                    let Some(item) = entry(item.name, &path, item.type_) else {
                        continue;
                    };
                    if item.kind == EntryKind::Directory {
                        if pending.len() < 256 {
                            pending.push_back(item.path.clone());
                        } else {
                            truncated = true;
                        }
                    }
                    if item.path.to_lowercase().contains(&query) {
                        if entries.len() == MAX_SEARCH_RESULTS {
                            stopped = true;
                            break 'reading;
                        }
                        entries.push(item);
                    }
                }
            }
            drop(stream);
            let completion = done.await;
            if stopped {
                truncated = true;
                break;
            }
            if completion.is_err() {
                truncated = true;
            }
        }
        sort_entries(&mut entries);
        Ok(json!({"entries": entries, "truncated": truncated}))
    }

    async fn revision(file: &Descriptor, stat: &DescriptorStat) -> Result<String, Error> {
        let identity = file.metadata_hash().await.map_err(io_error)?;
        let modified = stat.data_modification_timestamp.map_or_else(
            || "none".into(),
            |instant| format!("{:016x}{:08x}", instant.seconds, instant.nanoseconds),
        );
        Ok(format!(
            "{:016x}{:016x}:{:016x}:{}",
            identity.upper, identity.lower, stat.size, modified
        ))
    }

    async fn file(request: FileRequest) -> Result<Value, Error> {
        let project = root(&request.project_path).await?;
        let (parent, name) = request.path.rsplit_once('/').unwrap_or(("", &request.path));
        let directory = directory_at(&project, parent).await?;
        let before = directory
            .stat_at(PathFlags::empty(), name.to_owned())
            .await
            .map_err(io_error)?;
        if !matches!(before.type_, DescriptorType::RegularFile) {
            return Ok(
                json!({"path":request.path,"size":before.size,"revision":"unsupported","offset":request.offset,"next_offset":null,"kind":"unsupported","text":null}),
            );
        }
        let file = directory
            .open_at(
                PathFlags::empty(),
                name.to_owned(),
                OpenFlags::empty(),
                DescriptorFlags::READ,
            )
            .await
            .map_err(io_error)?;
        let stat = file.stat().await.map_err(io_error)?;
        if !matches!(stat.type_, DescriptorType::RegularFile) {
            return Err(Error::new(
                "invalid",
                "Only ordinary project files can be previewed.",
            ));
        }
        let version = revision(&file, &stat).await?;
        if request
            .revision
            .as_ref()
            .is_some_and(|expected| *expected != version)
        {
            return Err(Error::new(
                "conflict",
                "The file changed. Reload it before reading another section.",
            ));
        }
        if request.offset > stat.size {
            return Err(Error::new(
                "invalid",
                "The requested section is past the end of the file.",
            ));
        }
        let (mut stream, done) = file.read_via_stream(request.offset);
        let mut bytes = Vec::with_capacity(request.limit);
        while bytes.len() < request.limit {
            let (_, batch) = stream
                .read(Vec::with_capacity(
                    (request.limit - bytes.len()).min(16_384),
                ))
                .await;
            if batch.is_empty() {
                break;
            }
            bytes.extend(batch);
        }
        drop(stream);
        let completion = done.await;
        if bytes.len() < request.limit {
            completion.map_err(io_error)?;
        }
        if revision(&file, &file.stat().await.map_err(io_error)?).await? != version {
            return Err(Error::new(
                "conflict",
                "The file changed while it was being read. Reload it.",
            ));
        }
        let more = request.offset + (bytes.len() as u64) < stat.size;
        let (kind, text) = text_prefix(&bytes, more);
        let next = text.and_then(|text| {
            let offset = request.offset + text.len() as u64;
            (offset < stat.size).then_some(offset)
        });
        Ok(
            json!({"path":request.path,"size":stat.size,"revision":version,"offset":request.offset,"next_offset":next,"kind":kind,"text":text}),
        )
    }

    pub async fn execute(operation: Operation) -> Result<Value, Error> {
        match operation {
            Operation::Directory(request) => directory(request).await,
            Operation::Search(request) => search(request).await,
            Operation::File(request) => file(request).await,
        }
    }
}

#[cfg(target_os = "wasi")]
pub use filesystem::execute;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn confined_paths_and_bounded_reads() {
        for path in [
            "/etc/passwd",
            "../private",
            "src/../private",
            "src//a",
            "a\\b",
            "C:/private",
            "src/./a",
            "a\0b",
        ] {
            assert!(file_request(json!({"project_path":"/project","path":path})).is_err());
        }
        for limit in [0, 3, MAX_FILE_BYTES + 1] {
            assert!(
                file_request(
                    json!({"project_path":"/project","path":"src/naïve.rs","limit":limit})
                )
                .is_err()
            );
        }
        assert!(
            file_request(json!({"project_path":"/project","path":"src/naïve.rs","offset":1}))
                .is_err()
        );
        assert!(file_request(json!({"project_path":"/project","path":"src/naïve.rs","offset":1,"revision":"prior"})).is_ok());
        assert!(directory_request(json!({"project_path":"/project"})).is_ok());
        assert!(directory_request(json!({"project_path":"/project","write":true})).is_err());
    }

    #[test]
    fn chunks_retain_unicode_boundaries_and_report_unsupported_content() {
        let source = "a🦙next".as_bytes();
        for end in 2..5 {
            assert_eq!(text_prefix(&source[..end], true), ("text", Some("a")));
        }
        assert_eq!(text_prefix(&source[..5], true), ("text", Some("a🦙")));
        assert_eq!(text_prefix(&source[..3], false), ("unsupported", None));
        assert_eq!(text_prefix(b"a\0b", false), ("binary", None));
        assert_eq!(text_prefix(b"a\xffb", true), ("unsupported", None));
        assert_eq!(text_prefix(b"", false), ("text", Some("")));
        let lines = "\n".repeat(5000);
        assert_eq!(text_prefix(lines.as_bytes(), false).1.unwrap().len(), 4096);
    }
}
