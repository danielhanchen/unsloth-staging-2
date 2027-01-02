use crate::{Git, GitOutput, review::Review, workspace};
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

// Studio's command reply is a 16 KiB JSON document. Reserve room for metadata.
const PAGE_BYTES: usize = 12 * 1024;
const INDEX_BYTES: usize = 512 * 1024;
const UNTRACKED_COUNT_LIMIT: usize = 200;

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Comparison {
    Task,
    Uncommitted,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Request {
    Changes {
        comparison: Comparison,
        #[serde(default)]
        offset: usize,
    },
    Patch {
        comparison: Comparison,
        path: String,
        old_path: Option<String>,
        #[serde(default)]
        untracked: bool,
    },
}

#[derive(Serialize, Debug, PartialEq)]
struct File<'a> {
    path: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    old_path: Option<&'a str>,
    status: &'static str,
    /// Null for binary files and for files Git could not count.
    additions: Option<u64>,
    deletions: Option<u64>,
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Patch {
    Text { text: String, revision: String },
    Binary,
    TooLarge,
    Unchanged,
    RefreshRequired,
}

pub async fn dispatch(git: Git<'_>, cwd: &str, request: Request) -> Result<Value, String> {
    let comparison = match &request {
        Request::Changes { comparison, .. } | Request::Patch { comparison, .. } => comparison,
    };
    let workspace = workspace::inspect(git, cwd).await?;
    let root = &workspace.checkout;
    let base = match comparison {
        Comparison::Task => workspace
            .base
            .clone()
            .ok_or("Task comparison requires a plugin-created worktree.")?,
        Comparison::Uncommitted => match workspace.head.clone() {
            Some(head) => head,
            None => {
                // Git supplies its canonical empty tree even before the first commit (SHA-1 or SHA-256).
                let out = git
                    .run(root, &["hash-object", "-t", "tree", "--stdin"], 128)
                    .await?;
                String::from_utf8(checked(out)?)
                    .map_err(|_| "Invalid empty-tree ID.")?
                    .trim()
                    .to_owned()
            }
        },
    };
    let git = &Review::open(git, &workspace).await?;
    match request {
        Request::Changes { offset, .. } => changes(git, root, &base, offset).await,
        Request::Patch {
            path,
            old_path,
            untracked,
            ..
        } => {
            let patch = patch(git, root, &base, &path, old_path.as_deref(), untracked).await?;
            let mut result = json!(patch);
            result["path"] = json!(path);
            result["base"] = json!(base);
            Ok(result)
        }
    }
}

fn checked(out: GitOutput) -> Result<Vec<u8>, String> {
    if out.code != 0 {
        return Err(format!(
            "Git failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    if out.truncated {
        return Err("Git output exceeded the supported limit.".into());
    }
    Ok(out.stdout)
}

fn utf8(field: &[u8]) -> Result<&str, String> {
    std::str::from_utf8(field).map_err(|_| "This repository contains a non-UTF-8 path.".into())
}

type Lines = Option<(u64, u64)>;

fn counts(field: &[u8]) -> Result<(Lines, &[u8]), String> {
    let mut parts = field.splitn(3, |b| *b == b'\t');
    let mut number = || {
        let part = parts.next().ok_or("Incomplete Git line count.")?;
        Ok::<_, String>(utf8(part)?.parse::<u64>().ok())
    };
    let (additions, deletions) = (number()?, number()?);
    let path = parts.next().ok_or("Incomplete Git line count.")?;
    Ok((additions.zip(deletions), path))
}

/// Parses `git diff --raw --numstat -z`: every raw record, then every count.
fn tracked_records(bytes: &[u8]) -> Result<Vec<File<'_>>, String> {
    let mut fields = bytes
        .split(|b| *b == 0)
        .filter(|field| !field.is_empty())
        .peekable();
    let mut files = Vec::new();
    while let Some(header) = fields.next_if(|field| field.first() == Some(&b':')) {
        let status = header
            .rsplit(|b| *b == b' ')
            .next()
            .ok_or("Incomplete Git file record.")?;
        let mut path = utf8(fields.next().ok_or("Incomplete Git file record.")?)?;
        let mut old_path = None;
        let status = match status.first() {
            Some(b'R' | b'C') => {
                old_path = Some(path);
                path = utf8(fields.next().ok_or("Incomplete Git rename record.")?)?;
                if status[0] == b'R' {
                    "renamed"
                } else {
                    "copied"
                }
            }
            Some(b'A') => "added",
            Some(b'D') => "deleted",
            Some(b'U') => "conflicted",
            Some(b'M') => "modified",
            Some(b'T') => "type_changed",
            _ => return Err("Unrecognized Git change type.".into()),
        };
        files.push(File {
            path,
            old_path,
            status,
            additions: None,
            deletions: None,
        });
    }
    let mut counted = std::collections::HashMap::new();
    while let Some(field) = fields.next() {
        let (lines, mut path) = counts(field)?;
        if path.is_empty() {
            fields.next();
            path = fields.next().ok_or("Incomplete Git rename count.")?;
        }
        counted.insert(utf8(path)?, lines);
    }
    for file in &mut files {
        let lines = counted.get(file.path).copied().flatten();
        file.additions = lines.map(|(added, _)| added);
        file.deletions = lines.map(|(_, deleted)| deleted);
    }
    Ok(files)
}

async fn untracked_counts(git: &Review<'_>, root: &str, path: &str) -> Lines {
    let out = git
        .run(
            root,
            &[
                "diff",
                "--no-index",
                "--numstat",
                "-z",
                "--no-ext-diff",
                "--no-textconv",
                "--",
                "/dev/null",
                path,
            ],
            4096,
        )
        .await
        .ok()?;
    if !matches!(out.code, 0 | 1) || out.truncated {
        return None;
    }
    counts(out.stdout.split(|b| *b == 0).next()?).ok()?.0
}

async fn changes(git: &Review<'_>, root: &str, base: &str, offset: usize) -> Result<Value, String> {
    let tracked = checked(
        git.run(
            root,
            &[
                "diff",
                "--raw",
                "--numstat",
                "-z",
                "--ignore-submodules=dirty",
                "--find-renames",
                "--no-ext-diff",
                "--no-textconv",
                base,
                "--",
            ],
            INDEX_BYTES,
        )
        .await?,
    )?;
    let others = checked(
        git.run(
            root,
            &["ls-files", "--others", "--exclude-standard", "-z"],
            INDEX_BYTES,
        )
        .await?,
    )?;
    let mut files = tracked_records(&tracked)?;
    let untracked = others
        .split(|b| *b == 0)
        .filter(|field| !field.is_empty())
        .map(utf8)
        .collect::<Result<Vec<_>, _>>()?;
    // Counting an untracked file takes one Git process each, so a large
    // listing reports unknown totals instead.
    let counted = untracked.len() <= UNTRACKED_COUNT_LIMIT;
    let lines: Vec<Lines> = if counted {
        futures::stream::iter(&untracked)
            .map(|path| untracked_counts(git, root, path))
            .buffered(16)
            .collect()
            .await
    } else {
        Vec::new()
    };
    for (index, path) in untracked.into_iter().enumerate() {
        let lines = lines.get(index).copied().flatten();
        files.push(File {
            path,
            old_path: None,
            status: "untracked",
            additions: lines.map(|(added, _)| added),
            deletions: lines.map(|(_, deleted)| deleted),
        });
    }
    files.sort_by(|a, b| (a.path, a.status).cmp(&(b.path, b.status)));
    let total = |pick: fn(&File) -> Option<u64>| {
        counted.then(|| files.iter().filter_map(pick).sum::<u64>())
    };
    let (additions, deletions) = (total(|f| f.additions), total(|f| f.deletions));
    let mut page = Vec::new();
    let mut size = 0;
    for file in files.iter().skip(offset).take(100) {
        let encoded = serde_json::to_vec(file).map_err(|e| e.to_string())?.len() + 1;
        if size + encoded > PAGE_BYTES {
            if page.is_empty() {
                return Err("A Git path exceeds the display limit.".into());
            }
            break;
        }
        size += encoded;
        page.push(file);
    }
    let next = offset.saturating_add(page.len());
    Ok(json!({
        "files": page,
        "base": base,
        "total": files.len(),
        "additions": additions,
        "deletions": deletions,
        "next_offset": (next < files.len()).then_some(next),
    }))
}

fn validate_path(path: &str) -> Result<(), String> {
    if path.is_empty()
        || path.contains('\0')
        || path.contains('\\')
        || path
            .split('/')
            .any(|s| s.is_empty() || s == "." || s == ".." || s.eq_ignore_ascii_case(".git"))
        || path.as_bytes().get(1) == Some(&b':')
    {
        return Err("Expected a repository-relative Git path.".into());
    }
    Ok(())
}

async fn patch(
    git: &Review<'_>,
    root: &str,
    base: &str,
    path: &str,
    old_path: Option<&str>,
    untracked: bool,
) -> Result<Patch, String> {
    validate_path(path)?;
    let mut args = vec![
        "diff",
        "--patch-with-raw",
        "-z",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        "--submodule=short",
        "--ignore-submodules=dirty",
        "--find-renames",
        base,
        "--",
        path,
    ];
    if let Some(old) = old_path {
        validate_path(old)?;
        args.push(old);
    }
    let tracked = if untracked {
        None
    } else {
        let output = git.run(root, &args, PAGE_BYTES).await?;
        if output.truncated {
            return Ok(Patch::TooLarge);
        }
        let bytes = checked(output)?;
        (!bytes.is_empty()).then_some(bytes)
    };
    let is_tracked = tracked.is_some();
    let bytes = if let Some(bytes) = tracked {
        bytes
    } else {
        let found = checked(
            git.run(
                root,
                &[
                    "ls-files",
                    "--others",
                    "--exclude-standard",
                    "-z",
                    "--",
                    path,
                ],
                INDEX_BYTES,
            )
            .await?,
        )?;
        if found.strip_suffix(&[0]) != Some(path.as_bytes()) {
            return Ok(Patch::Unchanged);
        }
        let mut out = git
            .run(
                root,
                &[
                    "diff",
                    "--no-index",
                    "--no-color",
                    "--no-ext-diff",
                    "--no-textconv",
                    "--",
                    "/dev/null",
                    path,
                ],
                PAGE_BYTES,
            )
            .await?;
        if out.truncated {
            return Ok(Patch::TooLarge);
        }
        if out.code == 1 {
            out.code = 0;
        }
        checked(out)?
    };
    let bytes = if is_tracked {
        let end = bytes
            .windows(2)
            .position(|pair| pair == [0, 0])
            .ok_or("Git returned an incomplete patch header.")?;
        let mut fields = bytes[..end].split(|b| *b == 0);
        fields.next(); // raw modes, blob IDs and change type
        let first = fields.next();
        let paths_match = match old_path {
            Some(old) => first == Some(old.as_bytes()) && fields.next() == Some(path.as_bytes()),
            None => first == Some(path.as_bytes()),
        };
        if !paths_match || fields.next().is_some() {
            return Ok(Patch::RefreshRequired);
        }
        &bytes[end + 2..]
    } else {
        bytes.as_slice()
    };
    let Ok(text) = std::str::from_utf8(bytes) else {
        return Ok(Patch::Binary);
    };
    if text
        .lines()
        .any(|l| l.starts_with("Binary files ") && l.ends_with(" differ"))
    {
        return Ok(Patch::Binary);
    }
    if serde_json::to_vec(&text).map_err(|e| e.to_string())?.len() + path.len() > PAGE_BYTES {
        return Ok(Patch::TooLarge);
    }
    let mut hash = Sha256::new();
    for field in [base, path, old_path.unwrap_or(""), text] {
        hash.update(field.as_bytes());
        hash.update([0]);
    }
    Ok(Patch::Text {
        revision: format!("{:x}", hash.finalize()),
        text: text.to_owned(),
    })
}

#[cfg(test)]
mod tests;
