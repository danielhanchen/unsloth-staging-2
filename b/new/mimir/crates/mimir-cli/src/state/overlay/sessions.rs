// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{collections::HashMap, sync::Arc};

use mimir_memory::{SessionSearch, SessionSearchCandidate, fields_match, search_terms};

use crate::session::SessionListItem;
use crate::state::ListTop;
use crate::state::TextEditor;
use crate::state::choice_index;

#[derive(Debug, Clone)]
pub struct SessionsOverlay {
    pub filter: TextEditor,
    pub sessions: Vec<SessionListItem>,
    pub selected: usize,
    pub error: Option<String>,
    pub loading: bool,
    pub request_id: Option<u64>,
    /// The open session, marked `current` and never resumed again.
    pub current_session_id: String,
    pub notice: Option<String>,
    pub details: Option<u16>,
    pub all_folders: bool,
    pub searching: bool,
    /// Per picker visit, so closing the picker frees the cached journal text.
    pub search: Arc<SessionSearch>,
    /// Excerpts by session ID; they stay listed while a newer search runs.
    content_matches: HashMap<String, String>,
    content_query: String,
    reselect: Option<String>,
    top: ListTop<String>,
    filtered_sessions: Vec<usize>,
    filter_key: String,
}

impl SessionsOverlay {
    pub fn new(sessions: Vec<SessionListItem>) -> Self {
        let mut overlay = Self {
            filter: TextEditor::new(),
            sessions,
            selected: 0,
            error: None,
            loading: false,
            request_id: None,
            current_session_id: String::new(),
            notice: None,
            details: None,
            all_folders: false,
            searching: false,
            search: Arc::default(),
            content_matches: HashMap::new(),
            content_query: String::new(),
            reselect: None,
            top: ListTop::default(),
            filtered_sessions: Vec::new(),
            filter_key: String::new(),
        };
        overlay.rebuild_filter_cache();
        overlay
    }

    pub fn loading(request_id: u64, current_session_id: impl Into<String>) -> Self {
        Self {
            loading: true,
            request_id: Some(request_id),
            current_session_id: current_session_id.into(),
            ..Self::new(Vec::new())
        }
    }

    pub fn begin_reload(&mut self, request_id: u64) {
        self.reselect = self.selected_session().map(|session| session.id);
        self.loading = true;
        self.request_id = Some(request_id);
        self.error = None;
        self.notice = None;
        self.details = None;
    }

    pub fn finish_loading(&mut self, request_id: u64, sessions: Vec<SessionListItem>) -> bool {
        if !self.loading || self.request_id != Some(request_id) {
            return false;
        }
        self.sessions = sessions;
        self.selected = 0;
        self.error = None;
        self.loading = false;
        self.request_id = None;
        self.rebuild_filter_cache();
        if let Some(id) = self.reselect.take()
            && let Some(index) = self
                .filtered_sessions
                .iter()
                .position(|index| self.sessions[*index].id == id)
        {
            self.selected = index;
        }
        true
    }

    pub fn search_query(&self) -> String {
        filter_key(&self.filter.text())
    }

    pub fn search_candidates(&self) -> Vec<SessionSearchCandidate> {
        self.sessions
            .iter()
            .filter_map(|session| {
                Some(SessionSearchCandidate {
                    id: session.id.clone(),
                    path: session.path.clone()?,
                    fields: self
                        .fields(session)
                        .into_iter()
                        .map(str::to_string)
                        .collect(),
                })
            })
            .collect()
    }

    fn fields<'a>(&self, session: &'a SessionListItem) -> Vec<&'a str> {
        let folder = self
            .all_folders
            .then(|| session.cwd.as_deref()?.file_name()?.to_str())
            .flatten();
        [
            Some(session.title.as_str()),
            Some(session.id.as_str()),
            folder,
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    /// The caller reloads the sessions.
    pub fn toggle_all_folders(&mut self) {
        self.all_folders = !self.all_folders;
        self.rebuild_filter_cache();
    }

    pub fn begin_content_search(&mut self) {
        self.searching = true;
        self.rebuild_filter_cache();
    }

    pub fn finish_content_search(&mut self, query: &str, matches: HashMap<String, String>) {
        if query != self.search_query() {
            return;
        }
        let highlighted = self.selected_session().map(|session| session.id);
        self.searching = false;
        self.content_query = query.to_string();
        self.content_matches = matches;
        self.rebuild_filter_cache();
        if let Some(id) = highlighted
            && let Some(index) = self
                .filtered_sessions
                .iter()
                .position(|index| self.sessions[*index].id == id)
        {
            self.selected = index;
        }
    }

    pub fn excerpt(&self, session_id: &str) -> Option<&str> {
        (self.content_query == self.filter_key)
            .then(|| self.content_matches.get(session_id))
            .flatten()
            .map(String::as_str)
    }

    pub fn fail_loading(&mut self, request_id: u64, error: impl Into<String>) -> bool {
        if !self.loading || self.request_id != Some(request_id) {
            return false;
        }
        self.sessions.clear();
        self.selected = 0;
        self.error = Some(error.into());
        self.loading = false;
        self.request_id = None;
        self.reselect = None;
        self.rebuild_filter_cache();
        true
    }

    pub fn filtered_sessions(&self) -> Vec<&SessionListItem> {
        if self.loading {
            return Vec::new();
        }
        self.filtered_sessions
            .iter()
            .filter_map(|index| self.sessions.get(*index))
            .collect()
    }

    pub fn selected_session(&self) -> Option<SessionListItem> {
        if self.loading {
            return None;
        }
        self.filtered_sessions
            .get(self.selected)
            .and_then(|index| self.sessions.get(*index))
            .cloned()
    }

    pub fn list_start(&self, rows: usize) -> usize {
        self.top.start(
            self.filtered_sessions().iter().map(|session| &session.id),
            self.selected,
            rows,
        )
    }

    /// A reload in flight keeps the old anchor.
    pub fn reveal(&mut self, rows: usize) {
        if self.loading {
            return;
        }
        let top = self.top.revealed(
            self.filtered_sessions().iter().map(|session| &session.id),
            self.selected,
            rows,
        );
        self.top = top;
    }

    pub fn is_current(&self, session: &SessionListItem) -> bool {
        session.id == self.current_session_id
    }

    pub fn move_selection(&mut self, delta: isize) {
        let len = self.filtered_len();
        if len == 0 {
            return;
        }
        self.selected = if delta < 0 {
            self.selected.saturating_sub(delta.unsigned_abs())
        } else {
            self.selected
                .saturating_add(delta.unsigned_abs())
                .min(len - 1)
        };
    }

    pub fn select_previous(&mut self) {
        let len = self.filtered_len();
        self.selected = choice_index::previous(self.selected, len);
    }

    pub fn select_next(&mut self) {
        let len = self.filtered_len();
        self.selected = choice_index::next(self.selected, len);
    }

    pub fn clamp_selection(&mut self) {
        self.refresh_filter_cache();
        let len = self.filtered_sessions.len();
        self.selected = choice_index::clamp(self.selected, len);
    }

    fn filtered_len(&mut self) -> usize {
        self.refresh_filter_cache();
        self.filtered_sessions.len()
    }

    fn refresh_filter_cache(&mut self) {
        if self.search_query() != self.filter_key {
            self.rebuild_filter_cache();
        }
    }

    fn rebuild_filter_cache(&mut self) {
        let terms = search_terms(&self.filter.text());
        self.filter_key = terms.join(" ");
        let content_current = self.content_query == self.filter_key || self.searching;
        self.filtered_sessions = self
            .sessions
            .iter()
            .enumerate()
            .filter_map(|(index, session)| {
                (fields_match(&self.fields(session), &terms)
                    || (content_current && self.content_matches.contains_key(&session.id)))
                .then_some(index)
            })
            .collect();
        self.selected = choice_index::clamp(self.selected, self.filtered_sessions.len());
    }
}

fn filter_key(filter: &str) -> String {
    search_terms(filter).join(" ")
}
