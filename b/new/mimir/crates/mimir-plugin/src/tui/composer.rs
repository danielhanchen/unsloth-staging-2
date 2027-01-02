// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{
    ContributionGeneration, InputKey, InputModifiers, TuiBrokerError, TuiBrokerService, TuiInput,
    TuiOwner,
};
use async_trait::async_trait;
use std::{collections::BTreeMap, ops::Range, sync::Arc, time::Duration};

const COMPLETION_TIMEOUT: Duration = Duration::from_secs(2);
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ComposerDraft {
    pub session_id: String,
    pub text: String,
    pub cursor: usize,
    pub revision: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ComposerEdit {
    pub session_id: String,
    pub revision: u64,
    pub range: Range<usize>,
    pub replacement: String,
    pub cursor: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompletionRequest {
    pub draft: ComposerDraft,
    pub query: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompletionCandidate {
    pub label: String,
    pub description: Option<String>,
    pub replacement: String,
    pub range: Range<usize>,
    pub cursor: usize,
}

#[async_trait]
pub trait CompletionHandler: Send + Sync {
    async fn complete(
        &self,
        request: CompletionRequest,
    ) -> Result<Vec<CompletionCandidate>, String>;
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Shortcut {
    pub key: InputKey,
    pub modifiers: InputModifiers,
    pub command: String,
}

#[derive(Default)]
pub(super) struct ComposerState {
    draft: Option<ComposerDraft>,
    structured: Vec<Range<usize>>,
    pending: Vec<ComposerEdit>,
    shortcuts: BTreeMap<ContributionGeneration, (TuiOwner, Shortcut)>,
    completions: BTreeMap<ContributionGeneration, CompletionEntry>,
}

struct CompletionEntry {
    owner: TuiOwner,
    trigger: String,
    handler: Arc<dyn CompletionHandler>,
    gate: mimir_runtime::UseGate,
}

impl TuiBrokerService {
    pub fn sync_composer(&self, draft: ComposerDraft, structured: Vec<Range<usize>>) {
        if let Ok(mut state) = self.inner.composer.lock() {
            // A guest edit can race the host's apply pass: keep the newer draft until the host acknowledges it.
            if !state.pending.is_empty() && state.draft.as_ref() != Some(&draft) {
                return;
            }
            state.draft = Some(draft);
            state.structured = structured;
            state.pending.clear();
        }
    }

    #[must_use]
    pub fn composer_draft(&self) -> Option<ComposerDraft> {
        self.inner.composer.lock().ok()?.draft.clone()
    }

    /// Applies one edit; errors if the draft is unavailable, stale, invalid, or oversized.
    pub fn edit_composer(&self, edit: ComposerEdit) -> Result<ComposerDraft, String> {
        let mut state = self
            .inner
            .composer
            .lock()
            .map_err(|_| "TUI composer unavailable")?;
        let current = state.draft.as_ref().ok_or("TUI composer unavailable")?;
        if current.session_id != edit.session_id || current.revision != edit.revision {
            return Err("stale composer draft".into());
        }
        if edit.range.start > edit.range.end || current.text.get(edit.range.clone()).is_none() {
            return Err("invalid UTF-8 replacement range".into());
        }
        if state.structured.iter().any(|range| {
            if edit.range.is_empty() {
                range.start < edit.range.start && edit.range.start < range.end
            } else {
                edit.range.start < range.end && range.start < edit.range.end
            }
        }) {
            return Err("edit intersects structured composer content".into());
        }
        let text = format!(
            "{}{}{}",
            &current.text[..edit.range.start],
            edit.replacement,
            &current.text[edit.range.end..]
        );
        if !text.is_char_boundary(edit.cursor) {
            return Err("composer edit cursor is not a character boundary".into());
        }
        let removed_len = edit.range.end - edit.range.start;
        let inserted_len = edit.replacement.len();
        let next = ComposerDraft {
            session_id: current.session_id.clone(),
            text,
            cursor: edit.cursor,
            revision: current.revision.wrapping_add(1),
        };
        for range in &mut state.structured {
            if edit.range.end <= range.start {
                range.start = shifted_offset(range.start, removed_len, inserted_len);
                range.end = shifted_offset(range.end, removed_len, inserted_len);
            }
        }

        state.pending.push(edit);
        state.draft = Some(next.clone());
        drop(state);
        self.notify_composer_change();
        Ok(next)
    }
    fn notify_composer_change(&self) {
        if let Ok(mut state) = self.inner.state.lock() {
            let revision = super::bump_revision(&mut state);
            drop(state);
            self.inner.changes.send_replace(revision);
        }
    }

    #[must_use]
    pub fn take_composer_edits(&self) -> Vec<ComposerEdit> {
        self.inner.composer.lock().map_or_else(
            |_| Vec::new(),
            |mut state| std::mem::take(&mut state.pending),
        )
    }

    pub fn register_shortcut(
        &self,
        owner: TuiOwner,
        shortcut: Shortcut,
    ) -> Result<ComposerRegistration, TuiBrokerError> {
        let generation = self.reserve_generations(1)?[0];
        let mut state = self
            .inner
            .composer
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        if reserved_shortcut(&shortcut)
            || state.shortcuts.values().any(|(_, current)| {
                current.key == shortcut.key && current.modifiers == shortcut.modifiers
            })
        {
            return Err(TuiBrokerError::InvalidInput(
                "shortcut is reserved or already registered".into(),
            ));
        }
        state
            .shortcuts
            .insert(generation, (owner.clone(), shortcut));
        Ok(ComposerRegistration {
            service: self.clone(),
            owner,
            generation,
        })
    }

    pub fn register_completion(
        &self,
        owner: TuiOwner,
        trigger: String,
        gate: mimir_runtime::UseGate,
        handler: Arc<dyn CompletionHandler>,
    ) -> Result<ComposerRegistration, TuiBrokerError> {
        if trigger.is_empty() || trigger.len() > 16 || trigger.chars().any(char::is_whitespace) {
            return Err(TuiBrokerError::InvalidInput(
                "completion trigger must be 1-16 non-whitespace bytes".into(),
            ));
        }
        let generation = self.reserve_generations(1)?[0];
        let mut state = self
            .inner
            .composer
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        if state
            .completions
            .values()
            .any(|entry| entry.trigger == trigger)
        {
            return Err(TuiBrokerError::InvalidInput(
                "completion trigger is already registered".into(),
            ));
        }
        state.completions.insert(
            generation,
            CompletionEntry {
                owner: owner.clone(),
                trigger,
                handler,
                gate,
            },
        );
        Ok(ComposerRegistration {
            service: self.clone(),
            owner,
            generation,
        })
    }

    #[must_use]
    pub fn shortcut_command(&self, input: &TuiInput) -> Option<String> {
        let TuiInput::Key { key, modifiers } = input else {
            return None;
        };
        self.inner
            .composer
            .lock()
            .ok()?
            .shortcuts
            .values()
            .find_map(|(_, shortcut)| {
                (shortcut.key == *key && shortcut.modifiers == *modifiers)
                    .then(|| shortcut.command.clone())
            })
    }

    #[must_use]
    pub fn composer_completion_available(&self, draft: &ComposerDraft) -> bool {
        let Some(prefix) = draft.text.get(..draft.cursor) else {
            return false;
        };
        self.inner.composer.lock().is_ok_and(|state| {
            state.completions.values().any(|entry| {
                entry.gate.is_accepting() && active_trigger_offset(prefix, &entry.trigger).is_some()
            })
        })
    }

    pub async fn complete_composer(
        &self,
        draft: ComposerDraft,
    ) -> Option<Result<Vec<CompletionCandidate>, String>> {
        let (query, handler, gate) = {
            let state = self.inner.composer.lock().ok()?;
            let prefix = draft.text.get(..draft.cursor)?;
            state
                .completions
                .values()
                .filter(|entry| entry.gate.is_accepting())
                .filter_map(|entry| {
                    active_trigger_offset(prefix, &entry.trigger).map(|offset| {
                        (
                            offset,
                            entry,
                            prefix[offset + entry.trigger.len()..].to_string(),
                        )
                    })
                })
                .max_by_key(|(offset, entry, _)| (*offset, entry.trigger.len()))
                .map(|(_, entry, query)| (query, Arc::clone(&entry.handler), entry.gate.clone()))?
        };
        let _lease = gate.acquire().ok()?;
        let result = tokio::time::timeout(
            COMPLETION_TIMEOUT,
            handler.complete(CompletionRequest { draft, query }),
        )
        .await
        .map_err(|_| "completion request timed out".to_string())
        .and_then(|result| result);
        Some(result)
    }

    pub(super) fn retire_composer_owner(&self, owner: &TuiOwner) {
        if let Ok(mut state) = self.inner.composer.lock() {
            state.shortcuts.retain(|_, (current, _)| current != owner);
            state.completions.retain(|_, entry| &entry.owner != owner);
        }
    }

    fn withdraw_composer(&self, owner: &TuiOwner, generation: ContributionGeneration) {
        if let Ok(mut state) = self.inner.composer.lock() {
            if state
                .shortcuts
                .get(&generation)
                .is_some_and(|(current, _)| current == owner)
            {
                state.shortcuts.remove(&generation);
            }
            if state
                .completions
                .get(&generation)
                .is_some_and(|entry| &entry.owner == owner)
            {
                state.completions.remove(&generation);
            }
        }
    }
}

pub struct ComposerRegistration {
    service: TuiBrokerService,
    owner: TuiOwner,
    generation: ContributionGeneration,
}
impl Drop for ComposerRegistration {
    fn drop(&mut self) {
        self.service.withdraw_composer(&self.owner, self.generation);
    }
}

fn shifted_offset(offset: usize, removed_len: usize, inserted_len: usize) -> usize {
    if inserted_len >= removed_len {
        offset + (inserted_len - removed_len)
    } else {
        offset - (removed_len - inserted_len)
    }
}

fn active_trigger_offset(prefix: &str, trigger: &str) -> Option<usize> {
    let offset = prefix.rfind(trigger)?;
    let starts_token = prefix[..offset]
        .chars()
        .next_back()
        .is_none_or(char::is_whitespace);
    let query_is_active = !prefix[offset + trigger.len()..]
        .chars()
        .any(char::is_whitespace);
    (starts_token && query_is_active).then_some(offset)
}

fn reserved_shortcut(shortcut: &Shortcut) -> bool {
    let modifiers = shortcut.modifiers;
    match shortcut.key {
        InputKey::Character(character) => {
            let command_modifier = modifiers.control || modifiers.alt || modifiers.super_key;
            !command_modifier
                || modifiers.control
                    && matches!(
                        character.to_ascii_lowercase(),
                        'c' | 'i' | 'j' | 'k' | 'm' | 'o' | 'p' | 't' | 'u' | 'v'
                    )
        }
        // The host opens its warnings viewer on F2.
        InputKey::Function(number) => number == 2,
        _ => true,
    }
}
