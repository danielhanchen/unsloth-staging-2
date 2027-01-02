// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Grep and glob share one walk policy; grep numbers lines exactly as `read_file` does.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use tokio_util::sync::CancellationToken;

use super::fs::is_contained;
use crate::text::split_file_text;

const MAX_SEARCH_FILE_BYTES: u64 = 16 * 1024 * 1024;

const MAX_COUNTED_MATCHES: usize = 100_000;

const MAX_GLOB_PATHS: usize = 100_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchMatch {
    pub file: PathBuf,
    pub line_number: usize,
    pub line_content: String,
}

#[derive(Debug, Clone)]
pub struct GrepRequest {
    pub pattern: String,
    /// `None` selects smart case: insensitive unless the pattern has an uppercase letter.
    pub case_sensitive: Option<bool>,
    pub glob: Option<String>,
    pub include_ignored: bool,
    /// Matches kept with line content; the rest are only counted.
    pub keep: usize,
}

#[derive(Debug, Clone, Default)]
pub struct GrepMatches {
    pub matches: Vec<SearchMatch>,
    pub per_file: Vec<(PathBuf, usize)>,
    pub total: usize,
    pub files_searched: usize,
    pub skipped: Skipped,
    /// The search stopped at its match cap, so counts are lower bounds.
    pub capped: bool,
    /// The pattern was not a valid regex and was searched as literal text.
    pub literal_fallback: Option<String>,
    /// Nothing matched `\|` as a plain bar, so it was searched as "or".
    pub bars_as_or: bool,
    pub case_sensitive: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Skipped {
    pub binary: usize,
    pub oversized: usize,
    pub unreadable: usize,
}

impl Skipped {
    #[must_use]
    pub fn total(&self) -> usize {
        self.binary + self.oversized + self.unreadable
    }
}

impl std::fmt::Display for Skipped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let oversized = format!("over {} MiB", MAX_SEARCH_FILE_BYTES >> 20);
        let parts = [
            (self.binary, "binary"),
            (self.oversized, oversized.as_str()),
            (self.unreadable, "unreadable"),
        ]
        .into_iter()
        .filter(|(count, _)| *count > 0)
        .map(|(count, kind)| format!("{count} {kind}"))
        .collect::<Vec<_>>();
        write!(f, "{}", parts.join(", "))
    }
}

#[derive(Debug, Clone, Default)]
pub struct GlobMatches {
    pub paths: Vec<PathBuf>,
    pub unreadable: usize,
    pub capped: bool,
}

#[derive(Debug)]
pub enum SearchError {
    InvalidPattern(String),
    Traversal(String),
    Cancelled,
}

impl std::fmt::Display for SearchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidPattern(p) => write!(f, "invalid pattern: {p}"),
            Self::Traversal(e) => write!(f, "traversal error: {e}"),
            Self::Cancelled => write!(f, "search cancelled"),
        }
    }
}

impl std::error::Error for SearchError {}

struct PathFilter {
    matcher: globset::GlobMatcher,
    root: PathBuf,
    workspace: PathBuf,
}

impl PathFilter {
    fn new(
        pattern: &str,
        case_insensitive: bool,
        root: &Path,
        workspace: &Path,
    ) -> Result<Self, SearchError> {
        let pattern = pattern.trim();
        let pattern = pattern.strip_prefix("./").unwrap_or(pattern);
        let matcher = globset::GlobBuilder::new(pattern)
            .case_insensitive(case_insensitive)
            .literal_separator(false)
            .build()
            .map_err(|error| SearchError::InvalidPattern(error.to_string()))?
            .compile_matcher();
        Ok(Self {
            matcher,
            root: root.to_path_buf(),
            workspace: workspace.to_path_buf(),
        })
    }

    fn matches(&self, path: &Path) -> bool {
        let relative = |base: &Path| path.strip_prefix(base).ok().map(Path::to_path_buf);
        self.matcher.is_match(path)
            || relative(&self.root).is_some_and(|rel| self.matcher.is_match(rel))
            || relative(&self.workspace).is_some_and(|rel| self.matcher.is_match(rel))
            || path
                .file_name()
                .is_some_and(|name| self.matcher.is_match(Path::new(name)))
    }
}

pub(crate) fn nonblank_glob(pattern: Option<&str>) -> Option<&str> {
    pattern.map(str::trim).filter(|pattern| !pattern.is_empty())
}

fn walk_files(
    root: &Path,
    workspace: &Path,
    include_ignored: bool,
    cancel: &CancellationToken,
    mut visit: impl FnMut(&Path) -> bool,
) -> Result<usize, SearchError> {
    std::fs::metadata(root)
        .map_err(|error| SearchError::Traversal(format!("{}: {error}", root.display())))?;
    let walker = ignore::WalkBuilder::new(root)
        .hidden(false)
        .ignore(!include_ignored)
        .git_ignore(!include_ignored)
        .git_global(!include_ignored)
        .git_exclude(!include_ignored)
        .require_git(false)
        .parents(!include_ignored)
        .follow_links(false)
        .sort_by_file_path(Path::cmp)
        .filter_entry(|entry| entry.file_name() != ".git")
        .build();
    let mut unreadable = 0;
    for entry in walker {
        if cancel.is_cancelled() {
            return Err(SearchError::Cancelled);
        }
        let Ok(entry) = entry else {
            unreadable += 1;
            continue;
        };
        let is_file = entry.file_type().is_some_and(|kind| kind.is_file())
            || (entry.path_is_symlink()
                && entry.path().is_file()
                // As in read_file, a link cannot reach a file outside.
                && (is_contained(entry.path(), root) || is_contained(entry.path(), workspace)));
        if is_file && !visit(entry.path()) {
            break;
        }
    }
    Ok(unreadable)
}

pub(crate) async fn find_by_name(
    root: &Path,
    name: std::ffi::OsString,
    max_files: usize,
    cancel: &CancellationToken,
) -> Vec<PathBuf> {
    let root = root.to_path_buf();
    run_blocking(cancel, move |cancel| {
        let mut found = Vec::new();
        let mut examined = 0;
        walk_files(&root, &root, false, &cancel, |path| {
            examined += 1;
            if path.file_name() == Some(name.as_os_str()) {
                found.push(path.to_path_buf());
            }
            examined < max_files
        })?;
        Ok(found)
    })
    .await
    .unwrap_or_default()
}

/// Cancels the blocking work when the caller is cancelled or dropped.
async fn run_blocking<T: Send + 'static>(
    cancel: &CancellationToken,
    work: impl FnOnce(CancellationToken) -> Result<T, SearchError> + Send + 'static,
) -> Result<T, SearchError> {
    let token = cancel.child_token();
    let _stop_on_drop = token.clone().drop_guard();
    tokio::task::spawn_blocking(move || work(token))
        .await
        .map_err(|error| SearchError::Traversal(error.to_string()))?
}

fn smart_case_sensitive(pattern: &str) -> bool {
    if pattern.contains("(?i") {
        return false;
    }
    let mut chars = pattern.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            if let Some('p' | 'P') = chars.next() {
                if chars.clone().next() == Some('{') {
                    chars.by_ref().find(|ch| *ch == '}');
                } else {
                    chars.next();
                }
            }
        } else if ch.is_uppercase() {
            return true;
        }
    }
    false
}

/// False for `\A`, `\z` and inline `-m` flags: their line matches may not match in the whole file.
fn prefilter_safe(pattern: &str) -> bool {
    let disables_multi_line = pattern.match_indices("(?").any(|(start, _)| {
        let flags = &pattern[start + 2..];
        let flags = &flags[..flags.find([')', ':']).unwrap_or(flags.len())];
        flags
            .split_once('-')
            .is_some_and(|(_, off)| off.contains('m'))
    });
    !(disables_multi_line || pattern.contains("\\A") || pattern.contains("\\z"))
}

pub(crate) fn has_escape(pattern: &str, wanted: char) -> bool {
    let mut chars = pattern.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' && chars.next() == Some(wanted) {
            return true;
        }
    }
    false
}

/// Reads `\|` as "or", as plain `grep` does. `None` if the pattern has none, or if the bars look
/// like text: one between spaces (`A \| B`) or next to nothing (`\|\|`), which would match every line.
fn bars_as_or(pattern: &str, literal: bool) -> Option<String> {
    let mut sides = vec![String::new()];
    let mut chars = pattern.chars();
    while let Some(ch) = chars.next() {
        let escaped = if ch == '\\' { chars.next() } else { None };
        if escaped == Some('|') {
            sides.push(String::new());
        } else {
            let side = sides.last_mut()?;
            side.push(ch);
            side.extend(escaped);
        }
    }
    let text = sides.iter().any(String::is_empty)
        || sides
            .windows(2)
            .any(|pair| pair[0].ends_with(' ') && pair[1].starts_with(' '));
    if sides.len() < 2 || text {
        return None;
    }
    if literal {
        for side in &mut sides {
            *side = regex::escape(side);
        }
    }
    Some(sides.join("|"))
}

pub async fn grep(
    request: GrepRequest,
    root: &Path,
    workspace: &Path,
    cancel: &CancellationToken,
) -> Result<GrepMatches, SearchError> {
    let found = grep_once(request.clone(), root, workspace, cancel).await?;
    if found.total > 0 || found.files_searched == 0 {
        return Ok(found);
    }
    let Some(pattern) = bars_as_or(&request.pattern, found.literal_fallback.is_some()) else {
        return Ok(found);
    };
    let request = GrepRequest {
        pattern,
        case_sensitive: Some(found.case_sensitive),
        ..request
    };
    Ok(GrepMatches {
        literal_fallback: found.literal_fallback,
        bars_as_or: true,
        ..grep_once(request, root, workspace, cancel).await?
    })
}

async fn grep_once(
    request: GrepRequest,
    root: &Path,
    workspace: &Path,
    cancel: &CancellationToken,
) -> Result<GrepMatches, SearchError> {
    let root = root.to_path_buf();
    let workspace = workspace.to_path_buf();
    run_blocking(cancel, move |cancel| {
        let case_sensitive = request
            .case_sensitive
            .unwrap_or_else(|| smart_case_sensitive(&request.pattern));
        let build = |source: &str, whole_file: bool| {
            regex::RegexBuilder::new(source)
                .case_insensitive(!case_sensitive)
                .multi_line(whole_file)
                .crlf(whole_file)
                .build()
        };
        let (source, regex, literal_fallback) = match build(&request.pattern, false) {
            Ok(regex) => (request.pattern.clone(), regex, None),
            Err(error) => {
                let source = regex::escape(&request.pattern);
                let regex = build(&source, false)
                    .map_err(|error| SearchError::InvalidPattern(error.to_string()))?;
                (source, regex, Some(error.to_string()))
            }
        };
        // Any line match is also a match in the whole file, so a file without one is skipped before line splitting.
        let prefilter = prefilter_safe(&source)
            .then(|| build(&source, true).ok())
            .flatten();
        let filter = nonblank_glob(request.glob.as_deref())
            .map(|glob| PathFilter::new(glob, true, &root, &workspace))
            .transpose()?;
        let mut result = GrepMatches {
            literal_fallback,
            case_sensitive,
            ..GrepMatches::default()
        };
        let mut per_file = BTreeMap::new();
        let mut skipped = Skipped::default();
        let ignored = request.include_ignored;
        let unreadable = walk_files(&root, &workspace, ignored, &cancel, |path| {
            if filter.as_ref().is_some_and(|filter| !filter.matches(path)) {
                return true;
            }
            let text = match read_text(path) {
                Ok(text) => text,
                Err(Skip::Binary) => {
                    skipped.binary += 1;
                    return true;
                }
                Err(Skip::Oversized) => {
                    skipped.oversized += 1;
                    return true;
                }
                Err(Skip::Unreadable) => {
                    skipped.unreadable += 1;
                    return true;
                }
            };
            result.files_searched += 1;
            if prefilter
                .as_ref()
                .is_some_and(|prefilter| !prefilter.is_match(&text))
            {
                return true;
            }
            let mut count = 0;
            for (index, line) in split_file_text(&text).lines.into_iter().enumerate() {
                if !regex.is_match(&line) {
                    continue;
                }
                count += 1;
                result.total += 1;
                if result.matches.len() < request.keep {
                    result.matches.push(SearchMatch {
                        file: path.to_path_buf(),
                        line_number: index + 1,
                        line_content: line,
                    });
                }
                if result.total >= MAX_COUNTED_MATCHES {
                    result.capped = true;
                    break;
                }
            }
            if count > 0 {
                per_file.insert(path.to_path_buf(), count);
            }
            !result.capped
        })?;
        skipped.unreadable += unreadable;
        result.skipped = skipped;
        result.per_file = per_file.into_iter().collect();
        Ok(result)
    })
    .await
}

enum Skip {
    Binary,
    Oversized,
    Unreadable,
}

fn read_text(path: &Path) -> Result<String, Skip> {
    let metadata = std::fs::metadata(path).map_err(|_| Skip::Unreadable)?;
    if metadata.len() > MAX_SEARCH_FILE_BYTES {
        return Err(Skip::Oversized);
    }
    let bytes = std::fs::read(path).map_err(|_| Skip::Unreadable)?;
    if bytes[..bytes.len().min(8192)].contains(&0) {
        return Err(Skip::Binary);
    }
    // Line 1 of a BOM file starts after the BOM, as it does in read_file rows.
    let text = bytes.strip_prefix("\u{feff}".as_bytes()).unwrap_or(&bytes);
    Ok(String::from_utf8_lossy(text).into_owned())
}

pub async fn glob(
    pattern: &str,
    case_sensitive: bool,
    include_ignored: bool,
    root: &Path,
    workspace: &Path,
    cancel: &CancellationToken,
) -> Result<GlobMatches, SearchError> {
    let filter = PathFilter::new(pattern, !case_sensitive, root, workspace)?;
    let root = root.to_path_buf();
    let workspace = workspace.to_path_buf();
    run_blocking(cancel, move |cancel| {
        let mut result = GlobMatches::default();
        result.unreadable = walk_files(&root, &workspace, include_ignored, &cancel, |path| {
            if filter.matches(path) {
                result.paths.push(path.to_path_buf());
                result.capped = result.paths.len() >= MAX_GLOB_PATHS;
            }
            !result.capped
        })?;
        Ok(result)
    })
    .await
}
