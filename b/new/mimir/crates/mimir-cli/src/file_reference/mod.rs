// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.
// Mimir adapted file search under Apache-2.0. See crates/mimir-cli/NOTICE.

use std::{
    cmp::Reverse,
    fmt,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
};

use color_eyre::eyre::{Result, eyre};
use crossbeam_channel::{Receiver, unbounded};
use nucleo::{
    Config, Matcher, Nucleo, Utf32Str,
    pattern::{AtomKind, CaseMatching, Normalization, Pattern},
};

use crate::skills::SkillChoice;
use mimir_agent::RunReferenceKind;

use crate::state::ReferenceToken;

use self::directory::{directory_snapshot, is_directory_query};
use self::workers::{SEARCH_THREADS, SearchInner, WorkSignal, matcher_worker, walker_worker};

mod directory;
pub(crate) mod project;
mod workers;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FileReferenceMatch {
    pub(crate) score: u32,
    pub(crate) path: PathBuf,
    pub(crate) kind: RunReferenceKind,
    pub(crate) root: PathBuf,
    pub(crate) indices: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum MentionSearchMode {
    #[default]
    All,
    Filesystem,
    Skills,
    Subagents,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MentionKind {
    Skill,
    Subagent,
    File,
    Directory,
    Completion,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MentionSelection {
    Skill(SkillChoice),
    Subagent(SubagentMention),
    File(FileReferenceMatch),
    Completion(mimir_plugin::CompletionCandidate),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SubagentMention {
    pub(crate) name: String,
    pub(crate) description: String,
}

impl SubagentMention {
    #[must_use]
    pub(crate) fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MentionMatch {
    pub(crate) display_name: String,
    pub(crate) description: Option<String>,
    pub(crate) kind: MentionKind,
    pub(crate) selection: MentionSelection,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct NamedMatch<T> {
    item: T,
    score: u32,
    by_name: bool,
}

/// Cap on skills and on subagents after the files, in `All` mode with an empty query or directory listing.
const BROWSE_NAMED_LIMIT: usize = 3;

impl FileReferenceMatch {
    pub(crate) fn display_path(&self) -> String {
        self.path.to_string_lossy().into_owned()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct FileReferenceSnapshot {
    pub(crate) query: String,
    pub(crate) matches: Vec<FileReferenceMatch>,
    pub(crate) total_match_count: usize,
    pub(crate) scanned_file_count: usize,
    pub(crate) walk_complete: bool,
    pub(crate) directory: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct MentionPicker {
    active_token: Option<ReferenceToken>,
    snapshot: FileReferenceSnapshot,
    skill_matches: Vec<NamedMatch<SkillChoice>>,
    subagent_matches: Vec<NamedMatch<SubagentMention>>,
    completion_matches: Vec<mimir_plugin::CompletionCandidate>,
    mode: MentionSearchMode,
    selected: usize,
}

impl MentionPicker {
    pub(crate) const fn is_active(&self) -> bool {
        self.active_token.is_some()
    }

    pub(crate) fn open_or_update_with_catalog(
        &mut self,
        token: ReferenceToken,
        skills: Vec<SkillChoice>,
        subagents: Vec<SubagentMention>,
    ) -> bool {
        let query = token.search_query.clone();
        let was_inactive = self.active_token.is_none();
        let query_changed = self
            .active_token
            .as_ref()
            .is_none_or(|previous| previous.search_query != query);
        self.skill_matches = filtered_skill_matches(skills, &query);
        self.completion_matches.clear();
        self.subagent_matches = filtered_subagent_matches(subagents, &query);
        self.active_token = Some(token);
        if query_changed {
            self.selected = 0;
            if was_inactive || self.snapshot.matches.is_empty() {
                self.snapshot = FileReferenceSnapshot {
                    query,
                    ..FileReferenceSnapshot::default()
                };
            }
        }
        self.clamp_selected();
        query_changed
    }

    pub(crate) fn open_completions(&mut self, candidates: Vec<mimir_plugin::CompletionCandidate>) {
        let selected = self.completion_matches.get(self.selected).cloned();
        if candidates.is_empty() {
            self.close();
            return;
        }
        self.active_token = Some(ReferenceToken::new(0, 0, String::new()));
        self.snapshot = FileReferenceSnapshot::default();
        self.skill_matches.clear();
        self.subagent_matches.clear();
        self.mode = MentionSearchMode::All;
        self.completion_matches = candidates;
        self.selected = selected
            .and_then(|selected| {
                self.completion_matches
                    .iter()
                    .position(|candidate| candidate == &selected)
            })
            .unwrap_or(0);
    }

    pub(crate) const fn is_completion(&self) -> bool {
        !self.completion_matches.is_empty()
    }

    pub(crate) fn close(&mut self) {
        self.active_token = None;
        self.snapshot = FileReferenceSnapshot::default();
        self.skill_matches.clear();
        self.subagent_matches.clear();
        self.completion_matches.clear();
        self.mode = MentionSearchMode::All;
        self.selected = 0;
    }

    pub(crate) fn update_snapshot(&mut self, snapshot: FileReferenceSnapshot) {
        let Some(token) = self.active_token.as_ref() else {
            return;
        };
        let token_directory = is_directory_query(&token.search_query);
        let stale = if token_directory {
            !snapshot.directory || snapshot.query != token.search_query
        } else {
            snapshot.directory || !token.search_query.starts_with(&snapshot.query)
        };
        if stale {
            return;
        }
        let FileReferenceSnapshot {
            query,
            matches,
            total_match_count,
            scanned_file_count,
            walk_complete,
            directory,
        } = snapshot;
        self.snapshot = FileReferenceSnapshot {
            query,
            matches,
            total_match_count,
            scanned_file_count,
            walk_complete,
            directory,
        };
        self.clamp_selected();
    }

    pub(crate) fn select_next(&mut self) {
        let len = self.mention_rows().len();
        if len > 0 {
            self.selected = (self.selected + 1) % len;
        }
    }

    pub(crate) fn select_previous(&mut self) {
        let len = self.mention_rows().len();
        if len > 0 {
            self.selected = if self.selected == 0 {
                len - 1
            } else {
                self.selected - 1
            };
        }
    }

    pub(crate) const fn selected_index(&self) -> usize {
        self.selected
    }

    pub(crate) fn selected_mention(&self) -> Option<MentionMatch> {
        self.mention_rows().get(self.selected).cloned()
    }

    pub(crate) const fn active_token(&self) -> Option<&ReferenceToken> {
        self.active_token.as_ref()
    }

    pub(crate) const fn snapshot(&self) -> &FileReferenceSnapshot {
        &self.snapshot
    }

    pub(crate) const fn mode(&self) -> MentionSearchMode {
        self.mode
    }

    pub(crate) fn cycle_mode_next(&mut self) {
        self.mode = self.mode.next();
        self.clamp_selected();
    }

    pub(crate) fn cycle_mode_previous(&mut self) {
        self.mode = self.mode.previous();
        self.clamp_selected();
    }

    pub(crate) fn mention_rows(&self) -> Vec<MentionMatch> {
        if !self.completion_matches.is_empty() {
            return self
                .completion_matches
                .iter()
                .cloned()
                .map(|candidate| MentionMatch {
                    display_name: candidate.label.clone(),
                    description: candidate.description.clone(),
                    kind: MentionKind::Completion,
                    selection: MentionSelection::Completion(candidate),
                })
                .collect();
        }
        let query = self
            .active_token
            .as_ref()
            .map_or("", |token| token.search_query.as_str());
        let browsing = is_directory_query(query);
        let named_limit = if browsing && self.mode == MentionSearchMode::All {
            BROWSE_NAMED_LIMIT
        } else {
            usize::MAX
        };
        let skills = self
            .skill_matches
            .iter()
            .filter(|_| self.mode.accepts_skills())
            .take(named_limit)
            .map(|named| {
                (
                    named.score,
                    named.by_name,
                    skill_mention_match(named.item.clone()),
                )
            });
        let subagents = self
            .subagent_matches
            .iter()
            .filter(|_| self.mode.accepts_subagents())
            .take(named_limit)
            .map(|named| {
                (
                    named.score,
                    named.by_name,
                    subagent_mention_match(named.item.clone()),
                )
            });
        let files = self
            .snapshot
            .matches
            .iter()
            .filter(|_| self.mode.accepts_filesystem())
            .map(|file| (file.score, true, file_mention_match(file.clone())));
        if browsing {
            return files
                .chain(skills)
                .chain(subagents)
                .map(|(_, _, row)| row)
                .collect();
        }
        let mut rows = skills.chain(subagents).chain(files).collect::<Vec<_>>();
        rows.sort_by_cached_key(|(score, by_name, row)| {
            mention_rank(query, *score, *by_name, &row.display_name)
        });
        rows.into_iter().map(|(_, _, row)| row).collect()
    }

    fn clamp_selected(&mut self) {
        self.selected = self
            .selected
            .min(self.mention_rows().len().saturating_sub(1));
    }
}

impl MentionSearchMode {
    pub(crate) const fn accepts_filesystem(self) -> bool {
        matches!(self, Self::All | Self::Filesystem)
    }

    pub(crate) const fn accepts_skills(self) -> bool {
        matches!(self, Self::All | Self::Skills)
    }

    pub(crate) const fn accepts_subagents(self) -> bool {
        matches!(self, Self::All | Self::Subagents)
    }

    const fn next(self) -> Self {
        match self {
            Self::All => Self::Filesystem,
            Self::Filesystem => Self::Skills,
            Self::Skills => Self::Subagents,
            Self::Subagents => Self::All,
        }
    }

    const fn previous(self) -> Self {
        match self {
            Self::All => Self::Subagents,
            Self::Filesystem => Self::All,
            Self::Skills => Self::Filesystem,
            Self::Subagents => Self::Skills,
        }
    }
}

pub(crate) struct FileReferenceSearchSession {
    inner: Arc<SearchInner>,
    updates: Receiver<FileReferenceSnapshot>,
}

impl fmt::Debug for FileReferenceSearchSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FileReferenceSearchSession")
            .finish_non_exhaustive()
    }
}

impl FileReferenceSearchSession {
    pub(crate) fn new(root: PathBuf, notify: Arc<dyn Fn() + Send + Sync>) -> Self {
        let (work_tx, work_rx) = unbounded();
        let (updates_tx, updates) = unbounded();
        let notify_tx = work_tx.clone();
        let nucleo_notify = Arc::new(move || {
            let _ = notify_tx.send(WorkSignal::NucleoNotify);
        });
        let nucleo = Nucleo::new(
            Config::DEFAULT.match_paths(),
            nucleo_notify,
            Some(SEARCH_THREADS),
            1,
        );
        let injector = nucleo.injector();
        let inner = Arc::new(SearchInner {
            root,
            work_tx,
            updates_tx,
            shutdown: Arc::new(AtomicBool::new(false)),

            notify,
        });

        let matcher_inner = Arc::clone(&inner);
        thread::spawn(move || matcher_worker(matcher_inner, work_rx, nucleo));

        let walker_inner = Arc::clone(&inner);
        thread::spawn(move || walker_worker(walker_inner, injector));

        Self { inner, updates }
    }

    pub(crate) fn update_query(&self, query: &str) {
        if let Some(snapshot) = directory_snapshot(&self.inner.root, query) {
            let _ = self
                .inner
                .work_tx
                .send(WorkSignal::DirectoryQuery(query.to_string()));
            self.inner.publish_snapshot(snapshot);
            return;
        }
        let _ = self
            .inner
            .work_tx
            .send(WorkSignal::QueryUpdated(query.to_string()));
    }

    pub(crate) fn drain_latest(&self) -> Option<FileReferenceSnapshot> {
        let mut latest = None;
        while let Ok(snapshot) = self.updates.try_recv() {
            latest = Some(snapshot);
        }
        latest
    }
}

impl Drop for FileReferenceSearchSession {
    fn drop(&mut self) {
        self.inner.shutdown.store(true, Ordering::Relaxed);
        let _ = self.inner.work_tx.send(WorkSignal::Shutdown);
    }
}

fn relative_utf8_path(path: &Path, root: &Path) -> Option<String> {
    let relative = path.strip_prefix(root).ok()?;
    if relative.as_os_str().is_empty() {
        return None;
    }
    relative.to_str().map(ToString::to_string)
}

fn is_hidden_directory_path(path: &Path, root: &Path) -> bool {
    let Ok(relative) = path.strip_prefix(root) else {
        return false;
    };
    let mut components = relative.components().peekable();
    while let Some(component) = components.next() {
        let is_last = components.peek().is_none();
        let name = component.as_os_str().to_string_lossy();
        if name.starts_with('.') && (!is_last || path.is_dir()) {
            return true;
        }
    }
    false
}

fn path_kind(path: &Path) -> RunReferenceKind {
    if path.is_dir() {
        RunReferenceKind::Directory
    } else {
        RunReferenceKind::File
    }
}

/// Order: name hits, score, exact name or basename, basename prefix, shorter path.
fn mention_rank(
    query: &str,
    score: u32,
    by_name: bool,
    name: &str,
) -> (
    Reverse<bool>,
    Reverse<u32>,
    Reverse<bool>,
    Reverse<bool>,
    usize,
) {
    let query = query.trim().to_lowercase();
    let name = name.to_lowercase();
    let basename = name.rsplit('/').next().unwrap_or(&name);
    let query_basename = query.rsplit('/').next().unwrap_or(&query);
    let exact = name == query || basename == query;
    let prefix = basename.starts_with(query_basename);
    (
        Reverse(by_name),
        Reverse(score),
        Reverse(exact),
        Reverse(prefix),
        name.len(),
    )
}

fn filtered_skill_matches(skills: Vec<SkillChoice>, query: &str) -> Vec<NamedMatch<SkillChoice>> {
    filtered_named_matches(
        skills,
        query,
        |skill| &skill.meta.name,
        |skill| &skill.meta.description,
    )
}

fn filtered_subagent_matches(
    subagents: Vec<SubagentMention>,
    query: &str,
) -> Vec<NamedMatch<SubagentMention>> {
    filtered_named_matches(
        subagents,
        query,
        |subagent| &subagent.name,
        |subagent| &subagent.description,
    )
}

/// Descriptions are searched only when no name matches.
fn filtered_named_matches<T>(
    candidates: Vec<T>,
    query: &str,
    name: impl Fn(&T) -> &str,
    description: impl Fn(&T) -> &str,
) -> Vec<NamedMatch<T>> {
    let query = query.trim();
    if query.is_empty() {
        let mut candidates = candidates;
        candidates.sort_unstable_by(|left, right| name(left).cmp(name(right)));
        return candidates
            .into_iter()
            .map(|item| NamedMatch {
                item,
                score: 0,
                by_name: true,
            })
            .collect();
    }

    let pattern = Pattern::new(
        query,
        CaseMatching::Smart,
        Normalization::Smart,
        AtomKind::Fuzzy,
    );
    let mut matcher = Matcher::new(Config::DEFAULT);
    let mut utf32_buf = Vec::new();
    let mut score = |text: &str| pattern.score(Utf32Str::new(text, &mut utf32_buf), &mut matcher);
    let name_scores = candidates
        .iter()
        .map(|candidate| score(name(candidate)))
        .collect::<Vec<_>>();
    let by_name = name_scores.iter().any(Option::is_some);
    let mut named = candidates
        .into_iter()
        .zip(name_scores)
        .filter_map(|(item, name_score)| {
            let score = if by_name {
                name_score?
            } else {
                score(description(&item))?
            };
            Some(NamedMatch {
                item,
                score,
                by_name,
            })
        })
        .collect::<Vec<_>>();
    named.sort_unstable_by(|left, right| {
        right
            .score
            .cmp(&left.score)
            .then_with(|| name(&left.item).cmp(name(&right.item)))
    });
    named
}

fn skill_mention_match(skill: SkillChoice) -> MentionMatch {
    MentionMatch {
        display_name: skill.label.clone(),
        description: Some(skill.meta.description.clone()),
        kind: MentionKind::Skill,
        selection: MentionSelection::Skill(skill),
    }
}

fn subagent_mention_match(subagent: SubagentMention) -> MentionMatch {
    MentionMatch {
        display_name: subagent.name.clone(),
        description: Some(subagent.description.clone()),
        kind: MentionKind::Subagent,
        selection: MentionSelection::Subagent(subagent),
    }
}

fn file_mention_match(file_match: FileReferenceMatch) -> MentionMatch {
    let kind = match file_match.kind {
        RunReferenceKind::File => MentionKind::File,
        RunReferenceKind::Directory => MentionKind::Directory,
    };
    MentionMatch {
        display_name: file_match.display_path(),
        description: None,
        kind,
        selection: MentionSelection::File(file_match),
    }
}

pub(crate) fn checked_search_root(root: &Path) -> Result<PathBuf> {
    root.canonicalize()
        .map_err(|error| eyre!("failed to resolve search root {}: {error}", root.display()))
}
