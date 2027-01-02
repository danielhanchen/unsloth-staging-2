// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::extensions::{
    ExtensionEntry, ExtensionInventory, ExtensionScope, ExtensionTab, edit::ExtensionEdit,
};
use crate::state::{
    OverlayEffect, OverlayInputAction, TextEdit, TextEditKey, TextEditModifiers, TextEditor,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExtensionAction {
    Refresh,
    Edit,
    New,
    Save,
    Toggle,
    PrepareRemoval,
    Remove,
    Apply,
    Reconnect,
}

#[derive(Debug, Clone)]
pub(crate) enum ExtensionPage {
    List,
    Details,
    Report,
    Editor {
        edit: ExtensionEdit,
        text: Box<TextEditor>,
        original: String,
        discard: bool,
    },
    Remove {
        edit: ExtensionEdit,
        name: String,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct ExtensionsOverlay {
    pub request_id: Option<u64>,
    /// A superseded mutation completed; refresh once browsing can resume.
    pub refresh_needed: bool,
    pub inventory: Option<ExtensionInventory>,
    pub tab: ExtensionTab,
    pub scope: ExtensionScope,
    pub search: TextEditor,
    pub searching: bool,
    pub selected: Option<String>,
    pub page: ExtensionPage,
    pub scroll: u16,
    pub message: Option<String>,
    pub error: Option<String>,
}

impl ExtensionsOverlay {
    pub fn loading() -> Self {
        Self {
            request_id: None,
            refresh_needed: false,
            inventory: None,
            tab: ExtensionTab::Plugins,
            scope: ExtensionScope::Effective,
            search: TextEditor::new(),
            searching: false,
            selected: None,
            page: ExtensionPage::List,
            scroll: 0,
            message: None,
            error: None,
        }
    }

    pub fn entries(&self) -> Vec<&ExtensionEntry> {
        let query = self.search.text().to_lowercase();
        self.inventory
            .as_ref()
            .into_iter()
            .flat_map(|inventory| &inventory.entries)
            .filter(|entry| {
                entry.tab == self.tab
                    && (self.scope == ExtensionScope::Effective
                        || entry.scope == self.scope
                        || (self.scope == ExtensionScope::Workspace
                            && matches!(
                                entry.target,
                                crate::extensions::ExtensionTarget::Plugin { runtime: false, .. }
                            )))
                    && (query.is_empty()
                        || format!("{} {} {}", entry.name, entry.description, entry.status)
                            .to_lowercase()
                            .contains(&query))
            })
            .collect()
    }

    pub fn selected_entry(&self) -> Option<&ExtensionEntry> {
        self.entries()
            .into_iter()
            .find(|entry| Some(&entry.id) == self.selected.as_ref())
    }

    pub fn reconcile_selection(&mut self) {
        if self.selected_entry().is_none() {
            self.selected = self.entries().first().map(|entry| entry.id.clone());
        }
    }

    pub fn loaded(&mut self, inventory: ExtensionInventory) {
        self.inventory = Some(inventory);
        self.reconcile_selection();
    }

    pub fn edit(&mut self, edit: ExtensionEdit) {
        let original = edit.text();
        let mut text = TextEditor::new();
        text.replace_text(&original);
        self.page = ExtensionPage::Editor {
            edit,
            text: Box::new(text),
            original,
            discard: false,
        };
        self.scroll = 0;
    }

    fn navigate(&mut self, delta: isize) {
        let entries = self.entries();
        if entries.is_empty() {
            return;
        }
        let index = entries
            .iter()
            .position(|entry| Some(&entry.id) == self.selected.as_ref())
            .unwrap_or(0);
        let index = index.saturating_add_signed(delta).min(entries.len() - 1);
        self.selected = Some(entries[index].id.clone());
        self.request_id = None;
    }

    pub fn insert_paste_text(&mut self, value: &str) -> bool {
        match &mut self.page {
            ExtensionPage::Editor {
                text,
                discard: false,
                ..
            } if self.request_id.is_none() => {
                text.insert_str(value);
                true
            }
            ExtensionPage::List if self.searching => {
                self.search.insert_str(&value.replace(['\n', '\r'], " "));
                self.reconcile_selection();
                true
            }
            _ => false,
        }
    }

    pub fn needs_refresh(&self) -> bool {
        self.refresh_needed && self.request_id.is_none() && matches!(self.page, ExtensionPage::List)
    }

    pub fn handle_input(&mut self, action: OverlayInputAction) -> OverlayEffect {
        let effect = self.page_input(action);
        if effect == OverlayEffect::None && self.needs_refresh() {
            OverlayEffect::Extensions(ExtensionAction::Refresh)
        } else {
            effect
        }
    }

    fn page_input(&mut self, action: OverlayInputAction) -> OverlayEffect {
        if matches!(self.page, ExtensionPage::Editor { .. }) {
            return self.editor_input(action);
        }
        if let ExtensionPage::Remove { .. } = self.page {
            return match action {
                OverlayInputAction::Back => {
                    self.page = ExtensionPage::Details;
                    OverlayEffect::None
                }
                OverlayInputAction::EditText(edit) if edit.plain_character() == Some('y') => {
                    self.effect(ExtensionAction::Remove)
                }
                _ => OverlayEffect::None,
            };
        }
        if self.searching {
            match action {
                OverlayInputAction::Back | OverlayInputAction::Activate => self.searching = false,
                _ => {
                    if let Some(edit) = editor_key(action) {
                        self.search.apply_edit(edit);
                        self.reconcile_selection();
                    }
                }
            }
            return OverlayEffect::None;
        }
        match action {
            OverlayInputAction::Back => {
                if matches!(self.page, ExtensionPage::List) {
                    return OverlayEffect::Back;
                }
                self.page = ExtensionPage::List;
                self.request_id = None;
                self.scroll = 0;
            }
            OverlayInputAction::Tab | OverlayInputAction::BackTab => {
                let index = ExtensionTab::ALL
                    .iter()
                    .position(|tab| *tab == self.tab)
                    .unwrap_or(1);
                let delta = if action == OverlayInputAction::Tab {
                    1
                } else {
                    3
                };
                if self.inventory.is_some() {
                    self.request_id = None;
                }
                self.tab = ExtensionTab::ALL[(index + delta) % 4];
                self.page = ExtensionPage::List;
                self.scroll = 0;
                self.reconcile_selection();
            }
            OverlayInputAction::Next
            | OverlayInputAction::Previous
            | OverlayInputAction::PageDown
            | OverlayInputAction::PageUp => {
                let delta = match action {
                    OverlayInputAction::Next => 1,
                    OverlayInputAction::Previous => -1,
                    OverlayInputAction::PageDown => 8,
                    _ => -8,
                };
                if matches!(self.page, ExtensionPage::List) {
                    self.navigate(isize::from(delta));
                } else {
                    self.scroll = self.scroll.saturating_add_signed(delta);
                }
            }
            OverlayInputAction::Activate if matches!(self.page, ExtensionPage::List) => {
                if self.selected_entry().is_some() {
                    self.page = ExtensionPage::Details;
                }
            }
            OverlayInputAction::EditText(edit) => return self.shortcut(edit.plain_character()),
            _ => {}
        }
        OverlayEffect::None
    }

    fn shortcut(&mut self, character: Option<char>) -> OverlayEffect {
        match character {
            Some('/') => {
                self.page = ExtensionPage::List;
                self.searching = true;
                if self.inventory.is_some() {
                    self.request_id = None;
                }
            }
            Some('s') => {
                self.scope = self.scope.next();
                self.page = ExtensionPage::List;
                if self.inventory.is_some() {
                    self.request_id = None;
                }
                self.reconcile_selection();
            }
            Some('v') if self.message.is_some() || self.error.is_some() => {
                self.page = ExtensionPage::Report;
                self.scroll = 0;
            }
            Some('r') => return self.effect(ExtensionAction::Refresh),
            Some('a') => return self.effect(ExtensionAction::Apply),
            Some('c') if self.tab == ExtensionTab::Mcp && self.selected_entry().is_some() => {
                return self.effect(ExtensionAction::Reconnect);
            }
            Some('n') => return self.effect(ExtensionAction::New),
            Some('e') if self.selected_entry().is_some_and(|entry| entry.editable) => {
                return self.effect(ExtensionAction::Edit);
            }
            Some('t') if self.selected_entry().is_some() => {
                return self.effect(ExtensionAction::Toggle);
            }
            Some('d') if self.selected_entry().is_some_and(|entry| entry.editable) => {
                return self.effect(ExtensionAction::PrepareRemoval);
            }
            _ => {}
        }
        OverlayEffect::None
    }

    fn effect(&self, action: ExtensionAction) -> OverlayEffect {
        if self.request_id.is_some() {
            OverlayEffect::None
        } else {
            OverlayEffect::Extensions(action)
        }
    }

    fn editor_input(&mut self, action: OverlayInputAction) -> OverlayEffect {
        if self.request_id.is_some() {
            if action == OverlayInputAction::Back {
                self.page = ExtensionPage::List;
                self.request_id = None;
            }
            return OverlayEffect::None;
        }
        let ExtensionPage::Editor {
            text,
            original,
            discard,
            ..
        } = &mut self.page
        else {
            unreachable!()
        };
        if *discard {
            match action {
                OverlayInputAction::Back => *discard = false,
                OverlayInputAction::EditText(edit) if edit.plain_character() == Some('y') => {
                    self.page = ExtensionPage::List;
                }
                _ => {}
            }
            return OverlayEffect::None;
        }
        if action == OverlayInputAction::Back {
            if text.text() == *original {
                self.page = ExtensionPage::List;
            } else {
                *discard = true;
            }
            return OverlayEffect::None;
        }
        if action
            == OverlayInputAction::EditText(TextEdit::new(
                TextEditKey::Char('s'),
                TextEditModifiers::new(true, false, false),
            ))
        {
            return self.effect(ExtensionAction::Save);
        }
        if let Some(edit) = editor_key(action) {
            text.apply_edit(edit);
        }
        OverlayEffect::None
    }
}

fn editor_key(action: OverlayInputAction) -> Option<TextEdit> {
    let key = match action {
        OverlayInputAction::EditText(edit) => return Some(edit),
        OverlayInputAction::MoveLeft => TextEditKey::Left,
        OverlayInputAction::MoveRight => TextEditKey::Right,
        OverlayInputAction::Next => TextEditKey::Down,
        OverlayInputAction::Previous => TextEditKey::Up,
        OverlayInputAction::Activate => TextEditKey::Enter,
        OverlayInputAction::Tab => TextEditKey::Tab,
        OverlayInputAction::PageDown => TextEditKey::PageDown,
        OverlayInputAction::PageUp => TextEditKey::PageUp,
        _ => return None,
    };
    Some(TextEdit::new(
        key,
        TextEditModifiers::new(false, false, false),
    ))
}
