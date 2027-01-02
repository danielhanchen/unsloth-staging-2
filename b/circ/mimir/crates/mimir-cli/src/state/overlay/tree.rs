// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::collections::{HashMap, HashSet};

use mimir_memory::{SessionTreeRow, SessionTreeRowKind, SessionTreeSnapshot};

use crate::state::{TextEdit, TextEditor, choice_index};

#[derive(Debug, Clone)]
pub struct TreeOverlay {
    pub rows: Vec<SessionTreeRow>,
    pub selected: usize,
    pub error: Option<String>,
    pub loading_request_id: Option<u64>,
    pub session_id: Option<String>,

    active_entry_id: Option<String>,
    pub filter: TreeFilter,
    pub mode: TreeMode,
    pub search: TextEditor,
    pub custom_summary: TextEditor,
    pub action_selected: usize,
    folded_entry_ids: HashSet<String>,
    projection: TreeProjection,
    preserved_selection: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeFilter {
    Default,
    NoTools,
    UserOnly,
    All,
}

impl TreeFilter {
    #[must_use]
    fn matches(self, kind: SessionTreeRowKind) -> bool {
        match self {
            Self::Default => kind != SessionTreeRowKind::System,
            Self::NoTools => !matches!(kind, SessionTreeRowKind::Tool | SessionTreeRowKind::System),
            Self::UserOnly => kind == SessionTreeRowKind::User,
            Self::All => true,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::NoTools => "no tools",
            Self::UserOnly => "users",
            Self::All => "all",
        }
    }

    const fn next(self) -> Self {
        match self {
            Self::Default => Self::NoTools,
            Self::NoTools => Self::UserOnly,
            Self::UserOnly => Self::All,
            Self::All => Self::Default,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeMode {
    Browse,
    Search,
    Actions,
    CustomSummary,
    Busy,
}

impl TreeMode {
    #[must_use]
    pub const fn shows_actions(self) -> bool {
        matches!(self, Self::Actions | Self::CustomSummary)
    }

    #[must_use]
    pub const fn dialog_max_width(self) -> u16 {
        if self.shows_actions() { 76 } else { 92 }
    }

    #[must_use]
    pub const fn help(self) -> &'static str {
        match self {
            Self::Browse => {
                "↑↓ move · PgUp/PgDn page · ←→ fold/branch · / search · f filter · Enter actions · Esc close"
            }
            Self::Search => "Enter keep · Esc browse",
            Self::Actions => "↑↓ choose · Enter confirm · Esc browse",
            Self::CustomSummary => "Enter confirm · Esc actions",
            Self::Busy => "Esc cancel operation",
        }
    }
}
#[derive(Debug, Clone, Copy)]
enum BranchDirection {
    Previous,
    Next,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeActionChoice {
    ContinueHere,
    SummarizeBranch,
    CustomSummary,
    ForkSession,
}

const TREE_ACTIONS: [TreeActionChoice; 4] = [
    TreeActionChoice::ContinueHere,
    TreeActionChoice::SummarizeBranch,
    TreeActionChoice::CustomSummary,
    TreeActionChoice::ForkSession,
];

impl TreeActionChoice {
    pub const fn label(self) -> &'static str {
        match self {
            Self::ContinueHere => "Continue here",
            Self::SummarizeBranch => "Summarize branch",
            Self::CustomSummary => "Custom summary",
            Self::ForkSession => "Fork session",
        }
    }

    pub const fn description(self) -> &'static str {
        match self {
            Self::ContinueHere => "Continue from this point",
            Self::SummarizeBranch => "Bring abandoned branch context forward",
            Self::CustomSummary => "Summarize with your instructions",
            Self::ForkSession => "New session with this path only",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeActionTarget {
    pub selected_entry_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeNavigationSelection {
    pub selected_entry_id: String,
    pub summary: mimir_agent::TreeSummaryMode,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TreeVisibleRow {
    row_index: usize,
    foldable_child_count: usize,
    prefix: String,
}
#[derive(Debug, Clone, Default)]
struct TreeProjection {
    rows: Vec<TreeVisibleRow>,
    visible_index_by_row: Vec<Option<usize>>,
    parent_by_row: Vec<Option<usize>>,
    children_by_row: Vec<Vec<usize>>,
}

#[derive(Debug, Clone)]
struct VisualStackItem {
    row_index: usize,
    depth: usize,
    connector_level: Option<usize>,
    is_last_sibling: bool,
    gutters: Vec<(usize, bool)>,
}

impl TreeProjection {
    fn build(
        rows: &[SessionTreeRow],
        filter: TreeFilter,
        query: &str,
        folded_entry_ids: &HashSet<String>,
    ) -> Self {
        let index_by_id = rows
            .iter()
            .enumerate()
            .map(|(index, row)| (row.entry_id.as_str(), index))
            .collect::<HashMap<_, _>>();
        let source_parent_by_row = rows
            .iter()
            .map(|row| {
                row.parent_id
                    .as_deref()
                    .and_then(|parent| index_by_id.get(parent).copied())
            })
            .collect::<Vec<_>>();
        let tokens = query
            .split_whitespace()
            .map(str::to_lowercase)
            .collect::<Vec<_>>();
        let unhidden = rows
            .iter()
            .map(|row| {
                let searchable = row.content.display_text().to_lowercase();
                filter.matches(row.content.kind())
                    && tokens.iter().all(|token| searchable.contains(token))
            })
            .collect::<Vec<_>>();
        let unhidden_parent_by_row =
            projected_parents(&source_parent_by_row, &unhidden, rows.len());
        let mut child_counts = vec![0usize; rows.len()];
        for parent in unhidden_parent_by_row.iter().copied().flatten() {
            child_counts[parent] = child_counts[parent].saturating_add(1);
        }
        let foldable_child_counts = (0..rows.len())
            .map(|index| {
                let parent_branches =
                    unhidden_parent_by_row[index].is_some_and(|parent| child_counts[parent] > 1);
                if unhidden[index] && (unhidden_parent_by_row[index].is_none() || parent_branches) {
                    child_counts[index]
                } else {
                    0
                }
            })
            .collect::<Vec<_>>();
        let visible = (0..rows.len())
            .map(|index| {
                unhidden[index]
                    && !has_matching_ancestor(
                        index,
                        &source_parent_by_row,
                        rows.len(),
                        |ancestor| folded_entry_ids.contains(&rows[ancestor].entry_id),
                    )
            })
            .collect::<Vec<_>>();
        let parent_by_row = projected_parents(&source_parent_by_row, &visible, rows.len());
        let mut children_by_row = vec![Vec::new(); rows.len()];
        let mut roots = Vec::new();
        for index in (0..rows.len()).filter(|index| visible[*index]) {
            if let Some(parent) = parent_by_row[index] {
                children_by_row[parent].push(index);
            } else {
                roots.push(index);
            }
        }
        let active_first = |index: &usize| !rows[*index].on_active_path;
        roots.sort_by_key(active_first);
        for children in &mut children_by_row {
            children.sort_by_key(active_first);
        }

        let projected_rows = Self::project_rows(
            rows,
            &roots,
            &children_by_row,
            &foldable_child_counts,
            folded_entry_ids,
        );
        let mut visible_index_by_row = vec![None; rows.len()];
        for (visible_index, row) in projected_rows.iter().enumerate() {
            visible_index_by_row[row.row_index] = Some(visible_index);
        }
        Self {
            rows: projected_rows,
            visible_index_by_row,
            parent_by_row,
            children_by_row,
        }
    }

    fn project_rows(
        rows: &[SessionTreeRow],
        roots: &[usize],
        children_by_row: &[Vec<usize>],
        foldable_child_counts: &[usize],
        folded_entry_ids: &HashSet<String>,
    ) -> Vec<TreeVisibleRow> {
        let mut projected_rows =
            Vec::with_capacity(roots.len() + children_by_row.iter().map(Vec::len).sum::<usize>());
        let mut stack = roots
            .iter()
            .enumerate()
            .rev()
            .map(|(position, row_index)| VisualStackItem {
                row_index: *row_index,
                depth: 0,
                connector_level: None,
                is_last_sibling: position + 1 == roots.len(),
                gutters: Vec::new(),
            })
            .collect::<Vec<_>>();
        while let Some(item) = stack.pop() {
            let foldable_child_count = foldable_child_counts[item.row_index];
            projected_rows.push(TreeVisibleRow {
                row_index: item.row_index,
                foldable_child_count,
                prefix: visual_prefix(
                    item.depth,
                    item.connector_level,
                    item.is_last_sibling,
                    &item.gutters,
                    foldable_child_count,
                    folded_entry_ids.contains(&rows[item.row_index].entry_id),
                ),
            });
            let children = &children_by_row[item.row_index];
            let child_depth = if children.len() > 1 {
                item.depth.saturating_add(1)
            } else {
                item.depth
            };
            let child_connector_level =
                (child_depth > item.depth).then_some(child_depth.saturating_sub(1));
            let child_gutters = child_gutters(&item);
            for (position, row_index) in children.iter().enumerate().rev() {
                stack.push(VisualStackItem {
                    row_index: *row_index,
                    depth: child_depth,
                    connector_level: child_connector_level,
                    is_last_sibling: position + 1 == children.len(),
                    gutters: child_gutters.clone(),
                });
            }
        }
        projected_rows
    }

    fn nearest_visible_index(&self, rows: &[SessionTreeRow], entry_id: &str) -> Option<usize> {
        let row_index = rows.iter().position(|row| row.entry_id == entry_id)?;
        self.visible_index_by_row[row_index].or_else(|| {
            self.parent_by_row[row_index].and_then(|parent| self.visible_index_by_row[parent])
        })
    }
}

fn projected_parents(
    source_parent_by_row: &[Option<usize>],
    included: &[bool],
    limit: usize,
) -> Vec<Option<usize>> {
    (0..included.len())
        .map(|index| {
            let mut parent = source_parent_by_row[index];
            let mut remaining = limit;
            while let Some(candidate) = parent {
                if included[candidate] {
                    return Some(candidate);
                }
                if remaining == 0 {
                    return None;
                }
                remaining -= 1;
                parent = source_parent_by_row[candidate];
            }
            None
        })
        .collect()
}

fn has_matching_ancestor(
    index: usize,
    source_parent_by_row: &[Option<usize>],
    limit: usize,
    mut matches: impl FnMut(usize) -> bool,
) -> bool {
    let mut parent = source_parent_by_row[index];
    let mut remaining = limit;
    while let Some(candidate) = parent {
        if matches(candidate) {
            return true;
        }
        if remaining == 0 {
            return false;
        }
        remaining -= 1;
        parent = source_parent_by_row[candidate];
    }
    false
}

impl TreeOverlay {
    pub fn loading(request_id: u64, session_id: impl Into<String>) -> Self {
        Self {
            rows: Vec::new(),
            selected: 0,
            error: None,
            loading_request_id: Some(request_id),
            session_id: Some(session_id.into()),

            active_entry_id: None,
            filter: TreeFilter::Default,
            mode: TreeMode::Browse,
            search: TextEditor::new(),
            custom_summary: TextEditor::new(),
            action_selected: 0,
            folded_entry_ids: HashSet::new(),
            projection: TreeProjection::default(),
            preserved_selection: None,
        }
    }

    pub fn from_snapshot(snapshot: &SessionTreeSnapshot) -> Self {
        let rows = snapshot.rows.clone();
        let folded_entry_ids = HashSet::new();
        let mut overlay = Self {
            rows,
            selected: 0,
            error: None,
            loading_request_id: None,
            session_id: Some(snapshot.session_id.clone()),

            active_entry_id: snapshot.selected_entry_id.clone(),
            filter: TreeFilter::Default,
            mode: TreeMode::Browse,
            search: TextEditor::new(),
            custom_summary: TextEditor::new(),
            action_selected: 0,
            folded_entry_ids,
            projection: TreeProjection::default(),
            preserved_selection: None,
        };
        overlay.rebuild_visible_indices(None);
        if let Some(selected_index) = snapshot.selected_entry_id.as_deref().and_then(|entry_id| {
            overlay
                .projection
                .rows
                .iter()
                .position(|visible| overlay.rows[visible.row_index].entry_id == entry_id)
        }) {
            overlay.selected = selected_index;
        }
        overlay
    }

    pub fn finish_loading(
        &mut self,
        request_id: u64,
        session_id: &str,
        snapshot: &SessionTreeSnapshot,
    ) -> bool {
        if self.loading_request_id != Some(request_id)
            || self.session_id.as_deref() != Some(session_id)
            || snapshot.session_id != session_id
        {
            return false;
        }
        *self = Self::from_snapshot(snapshot);
        true
    }

    pub fn fail_loading(
        &mut self,
        request_id: u64,
        session_id: &str,
        error: impl Into<String>,
    ) -> bool {
        if self.loading_request_id != Some(request_id)
            || self.session_id.as_deref() != Some(session_id)
        {
            return false;
        }
        *self = Self::with_error(error);
        true
    }

    pub fn with_error(error: impl Into<String>) -> Self {
        Self {
            rows: Vec::new(),
            selected: 0,
            error: Some(error.into()),
            loading_request_id: None,
            session_id: None,

            active_entry_id: None,
            filter: TreeFilter::Default,
            mode: TreeMode::Browse,
            search: TextEditor::new(),
            custom_summary: TextEditor::new(),
            action_selected: 0,
            folded_entry_ids: HashSet::new(),
            projection: TreeProjection::default(),
            preserved_selection: None,
        }
    }

    pub fn is_loading(&self) -> bool {
        self.loading_request_id.is_some()
    }

    pub fn visible_len(&self) -> usize {
        self.projection.rows.len()
    }

    pub fn dialog_content_rows(&self) -> usize {
        if self.mode.shows_actions() {
            Self::actions().len()
        } else {
            self.visible_len()
        }
    }

    pub fn panel_text(&self) -> String {
        match self.mode {
            TreeMode::Browse => format!(
                "filter: {} · {}/{} visible{}",
                self.filter.label(),
                self.selected.saturating_add(1).min(self.visible_len()),
                self.visible_len(),
                if self.search.is_empty() {
                    String::new()
                } else {
                    format!(" · /{}", self.search.text())
                }
            ),
            TreeMode::Search => format!("search: /{}", self.search.text()),
            TreeMode::Actions => self.selected_row().map_or_else(
                || "choose an action".to_string(),
                |row| format!("selected: {}", row.content.display_text()),
            ),
            TreeMode::CustomSummary => format!("instructions: {}", self.custom_summary.text()),
            TreeMode::Busy => "working… · Esc cancels".to_string(),
        }
    }

    pub fn visible_row(&self, visible_index: usize) -> Option<&SessionTreeRow> {
        self.projection
            .rows
            .get(visible_index)
            .and_then(|visible| self.rows.get(visible.row_index))
    }

    fn foldable_child_count(&self, visible_index: usize) -> usize {
        self.projection
            .rows
            .get(visible_index)
            .map_or(0, |visible| visible.foldable_child_count)
    }

    pub fn visible_prefix(&self, visible_index: usize) -> &str {
        self.projection
            .rows
            .get(visible_index)
            .map_or("", |visible| visible.prefix.as_str())
    }

    pub fn selected_row(&self) -> Option<&SessionTreeRow> {
        self.visible_row(self.selected)
    }

    pub fn selected_is_active_point(&self) -> bool {
        self.selected_row()
            .is_some_and(|row| self.active_entry_id.as_deref() == Some(row.entry_id.as_str()))
    }

    pub fn fail_operation(&mut self, error: impl Into<String>) {
        self.mode = TreeMode::Browse;
        self.error = Some(error.into());
    }

    pub fn fold_or_select_previous_branch(&mut self) {
        if !self.fold_selected() {
            self.select_branch_segment(BranchDirection::Previous);
        }
    }

    pub fn unfold_or_select_next_branch(&mut self) {
        if !self.unfold_selected() {
            self.select_branch_segment(BranchDirection::Next);
        }
    }

    fn fold_selected(&mut self) -> bool {
        let Some(row) = self.selected_row() else {
            return false;
        };
        if self.foldable_child_count(self.selected) == 0 {
            return false;
        }
        let entry_id = row.entry_id.clone();
        if !self.folded_entry_ids.insert(entry_id.clone()) {
            return false;
        }
        self.rebuild_visible_indices(Some(&entry_id));
        true
    }

    fn unfold_selected(&mut self) -> bool {
        let Some(row) = self.selected_row() else {
            return false;
        };
        let entry_id = row.entry_id.clone();
        if !self.folded_entry_ids.remove(&entry_id) {
            return false;
        }
        self.rebuild_visible_indices(Some(&entry_id));
        true
    }

    fn select_branch_segment(&mut self, direction: BranchDirection) {
        let Some(mut current) = self
            .projection
            .rows
            .get(self.selected)
            .map(|row| row.row_index)
        else {
            return;
        };
        let target = match direction {
            BranchDirection::Next => loop {
                let children = &self.projection.children_by_row[current];
                if children.is_empty() {
                    break self.projection.visible_index_by_row[current];
                }
                if children.len() > 1 {
                    break self.projection.visible_index_by_row[children[0]];
                }
                current = children[0];
            },
            BranchDirection::Previous => loop {
                let Some(parent) = self.projection.parent_by_row[current] else {
                    break self.projection.visible_index_by_row[current];
                };
                if self.projection.children_by_row[parent].len() > 1 {
                    let segment_start = self.projection.visible_index_by_row[current];
                    if segment_start.is_some_and(|index| index < self.selected) {
                        break segment_start;
                    }
                }
                current = parent;
            },
        };
        if let Some(target) = target {
            self.selected = target;
            self.remember_selected_entry();
        }
    }

    pub fn action_target(&self) -> Option<TreeActionTarget> {
        let row = self.selected_row()?;
        Some(TreeActionTarget {
            selected_entry_id: row.entry_id.clone(),
        })
    }

    pub fn select_previous(&mut self) {
        self.selected = choice_index::previous(self.selected, self.visible_len());
        self.remember_selected_entry();
    }

    pub fn select_next(&mut self) {
        self.selected = choice_index::next(self.selected, self.visible_len());
        self.remember_selected_entry();
    }

    pub fn page_up(&mut self, rows: usize) {
        self.selected = self.selected.saturating_sub(rows.max(1));

        self.remember_selected_entry();
    }

    pub fn page_down(&mut self, rows: usize) {
        self.selected = self
            .selected
            .saturating_add(rows.max(1))
            .min(self.visible_len().saturating_sub(1));

        self.remember_selected_entry();
    }

    pub fn cycle_filter(&mut self) {
        self.filter = self.filter.next();
        self.folded_entry_ids.clear();
        self.rebuild_visible_indices(None);
    }

    pub fn begin_search(&mut self) {
        self.mode = TreeMode::Search;
    }

    pub(crate) fn apply_search_edit(&mut self, edit: TextEdit) {
        self.search.apply_edit(edit);
        self.folded_entry_ids.clear();
        self.rebuild_visible_indices(None);
    }

    pub fn open_actions(&mut self) {
        if self.selected_row().is_some() {
            self.mode = TreeMode::Actions;
            self.action_selected = 0;
        }
    }

    pub fn back(&mut self) -> bool {
        if self.mode == TreeMode::Browse {
            return false;
        }
        self.mode = match self.mode {
            TreeMode::CustomSummary => TreeMode::Actions,
            TreeMode::Search | TreeMode::Actions | TreeMode::Busy => TreeMode::Browse,
            TreeMode::Browse => unreachable!(),
        };
        true
    }

    pub fn select_previous_action(&mut self) {
        self.action_selected = choice_index::previous(self.action_selected, TREE_ACTIONS.len());
    }

    pub fn select_next_action(&mut self) {
        self.action_selected = choice_index::next(self.action_selected, TREE_ACTIONS.len());
    }

    pub fn selected_action(&self) -> TreeActionChoice {
        TREE_ACTIONS[self.action_selected.min(TREE_ACTIONS.len() - 1)]
    }

    pub const fn actions() -> &'static [TreeActionChoice] {
        &TREE_ACTIONS
    }

    pub fn begin_custom_summary(&mut self) {
        self.mode = TreeMode::CustomSummary;
    }

    pub(crate) fn apply_custom_summary_edit(&mut self, edit: TextEdit) {
        self.custom_summary.apply_edit(edit);
    }

    pub fn navigation_selection(&self) -> Option<TreeNavigationSelection> {
        let target = self.action_target()?;
        let summary = match self.selected_action() {
            TreeActionChoice::ContinueHere | TreeActionChoice::ForkSession => {
                mimir_agent::TreeSummaryMode::None
            }
            TreeActionChoice::SummarizeBranch => mimir_agent::TreeSummaryMode::Summarize {
                custom_instructions: None,
            },
            TreeActionChoice::CustomSummary => mimir_agent::TreeSummaryMode::Summarize {
                custom_instructions: Some(self.custom_summary.text())
                    .filter(|prompt| !prompt.trim().is_empty()),
            },
        };
        Some(TreeNavigationSelection {
            selected_entry_id: target.selected_entry_id,
            summary,
        })
    }

    pub fn insert_paste_text(&mut self, text: &str) -> bool {
        match self.mode {
            TreeMode::Search => self.search.insert_str(text),
            TreeMode::CustomSummary => self.custom_summary.insert_str(text),
            _ => return false,
        }
        if self.mode == TreeMode::Search {
            self.rebuild_visible_indices(None);
        }
        true
    }

    fn remember_selected_entry(&mut self) {
        if let Some(entry_id) = self.selected_row().map(|row| row.entry_id.clone()) {
            self.preserved_selection = Some(entry_id);
        }
    }

    fn rebuild_visible_indices(&mut self, prefer_entry_id: Option<&str>) {
        let previous_entry_id = prefer_entry_id
            .map(ToString::to_string)
            .or_else(|| self.selected_row().map(|row| row.entry_id.clone()))
            .or_else(|| self.preserved_selection.clone());
        if previous_entry_id.is_some() {
            self.preserved_selection.clone_from(&previous_entry_id);
        }

        self.projection = TreeProjection::build(
            &self.rows,
            self.filter,
            &self.search.text(),
            &self.folded_entry_ids,
        );
        let visible_count = self.visible_len();
        self.selected = previous_entry_id
            .as_deref()
            .and_then(|entry_id| self.projection.nearest_visible_index(&self.rows, entry_id))
            .unwrap_or_else(|| self.selected.min(visible_count.saturating_sub(1)));
        if visible_count > 0 {
            self.remember_selected_entry();
        }
    }
}

fn child_gutters(item: &VisualStackItem) -> Vec<(usize, bool)> {
    let mut gutters = item.gutters.clone();
    if let Some(level) = item.connector_level {
        gutters.push((level, !item.is_last_sibling));
    }
    gutters
}

fn visual_prefix(
    depth: usize,
    connector_level: Option<usize>,
    is_last_sibling: bool,
    gutters: &[(usize, bool)],
    foldable_child_count: usize,
    is_folded: bool,
) -> String {
    let mut prefix = String::new();
    for level in 0..depth {
        if connector_level == Some(level) {
            prefix.push(if is_last_sibling { '└' } else { '├' });
            prefix.push(fold_marker(foldable_child_count, is_folded));
            prefix.push(' ');
        } else {
            let show_gutter = gutters
                .iter()
                .any(|(gutter_level, show)| *gutter_level == level && *show);
            prefix.push(if show_gutter { '│' } else { ' ' });
            prefix.push_str("  ");
        }
    }
    if depth == 0 && foldable_child_count > 0 {
        prefix.push(fold_marker(foldable_child_count, is_folded));
        prefix.push(' ');
    }
    prefix
}

fn fold_marker(foldable_child_count: usize, is_folded: bool) -> char {
    if foldable_child_count == 0 {
        '─'
    } else if is_folded {
        '⊞'
    } else {
        '⊟'
    }
}
