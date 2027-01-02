// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_tools::web_search::WebSearchProvider;

const SETTINGS_ROW_COUNT: usize = 2;
const WEB_SEARCH_ROW: usize = 0;
const THEME_ROW: usize = 1;
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettingsOverlay {
    pub selected: usize,
    pub web_search_provider: WebSearchProvider,

    pub theme_name: String,
    pub theme_names: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingsChange {
    WebSearchProvider,

    Theme,
}

impl SettingsOverlay {
    pub fn new(
        web_search_provider: WebSearchProvider,
        theme_name: impl Into<String>,
        theme_names: Vec<String>,
    ) -> Self {
        let theme_name = theme_name.into();
        let theme_names = normalize_theme_names(theme_name.clone(), theme_names);
        Self {
            selected: 0,
            web_search_provider,
            theme_name,
            theme_names,
        }
    }

    pub const fn runtime_selection(&self) -> usize {
        self.selected
    }

    pub fn select_previous(&mut self) {
        self.selected = if self.selected == 0 {
            SETTINGS_ROW_COUNT - 1
        } else {
            self.selected - 1
        };
    }

    pub fn select_next(&mut self) {
        self.selected = (self.selected + 1) % SETTINGS_ROW_COUNT;
    }

    pub fn decrease_selected(&mut self) -> Option<SettingsChange> {
        let change = match self.selected {
            WEB_SEARCH_ROW => {
                self.web_search_provider = self.web_search_provider.previous();
                SettingsChange::WebSearchProvider
            }

            THEME_ROW => {
                self.theme_name = self.previous_theme_name();
                SettingsChange::Theme
            }
            _ => return None,
        };
        Some(change)
    }

    pub fn increase_selected(&mut self) -> Option<SettingsChange> {
        let change = match self.selected {
            WEB_SEARCH_ROW => {
                self.web_search_provider = self.web_search_provider.next();
                SettingsChange::WebSearchProvider
            }

            THEME_ROW => {
                self.theme_name = self.next_theme_name();
                SettingsChange::Theme
            }
            _ => return None,
        };
        Some(change)
    }

    fn previous_theme_name(&self) -> String {
        let index = self.theme_index();
        let previous = index.checked_sub(1).unwrap_or(self.theme_names.len() - 1);
        self.theme_names[previous].clone()
    }

    fn next_theme_name(&self) -> String {
        let index = self.theme_index();
        self.theme_names[(index + 1) % self.theme_names.len()].clone()
    }

    fn theme_index(&self) -> usize {
        self.theme_names
            .iter()
            .position(|name| name == &self.theme_name)
            .unwrap_or_default()
    }
}

fn normalize_theme_names(theme_name: String, mut theme_names: Vec<String>) -> Vec<String> {
    theme_names.retain(|name| !name.trim().is_empty());
    if !theme_names.iter().any(|name| name == &theme_name) {
        theme_names.push(theme_name);
    }
    theme_names.sort();
    theme_names.dedup();
    theme_names
}
