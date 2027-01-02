// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::collections::HashMap;

use mimir_provider::registry::ProviderSpec;

use super::LoginOverlay;
use crate::state::{ListTop, TextEdit, TextEditor};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFocus {
    Providers,
    Models,
}

/// Pending waits for the transition that configures the selected model.
#[derive(Debug, Clone)]
pub enum ModelPhase {
    Browse,
    Setup(Box<LoginOverlay>),
    Pending { transition: u64 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelNotice {
    Info(String),
    Error(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderStatus {
    Configured,
    Unconfigured,
    Checking,
    Reachable,
    Unreachable,
    Plugin,
    /// A validated custom draft, saved only when one of its models is selected.
    Staged,
}

impl ProviderStatus {
    pub const fn label(self, compact: bool) -> &'static str {
        match self {
            Self::Configured => "Configured",
            Self::Unconfigured if compact => "Setup",
            Self::Unconfigured => "Not configured",
            Self::Checking => "Checking",
            Self::Reachable => "Reachable",
            Self::Unreachable => "Unreachable",
            Self::Plugin => "Plugin",
            Self::Staged => "Not saved",
        }
    }
}

/// Plugin-only and keyless native providers have no saved setup to change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reconfigure {
    Edit,
    Key,
    Reconnect,
}

impl Reconfigure {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Edit => "edit",
            Self::Key => "new key",
            Self::Reconnect => "reconnect",
        }
    }
}

/// `spec` is absent for plugin-only providers, which have no native authentication.
#[derive(Debug, Clone)]
pub struct ProviderEntry {
    pub id: String,
    pub name: String,
    pub status: ProviderStatus,
    /// Whether provider-specific policy permits selecting this provider's models.
    pub eligible: bool,
    /// Listed only while the search query matches, so providers nobody set up do not bury the ones in use.
    pub search_only: bool,
    pub spec: Option<ProviderSpec>,
}

#[derive(Debug, Clone, Default)]
pub struct ModelInventory {
    pub providers: Vec<ProviderEntry>,
    pub models: Vec<ModelChoice>,
    pub hidden_models: HashMap<String, Vec<String>>,
    pub project_controls_visibility: bool,
    pub current: Option<(String, String)>,
    pub default: Option<(String, String)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ProviderKey {
    Provider(String),
    Staged,
    Custom,
}

#[derive(Debug, Clone)]
pub struct ProviderRow<'a> {
    pub key: ProviderKey,
    pub name: &'a str,
    pub id: &'a str,
    pub status: Option<ProviderStatus>,
    pub eligible: bool,
    pub models: Vec<&'a ModelChoice>,
    pub visible: usize,
    pub hidden: usize,
}

impl ProviderRow<'_> {
    pub fn empty_reason(&self) -> String {
        let name = self.name;
        if self.hidden > 0 {
            return "All models are hidden. F4 shows hidden models.".to_string();
        }
        if !self.eligible {
            return format!("{name} models need a credential saved through setup.");
        }
        if self.id == crate::runtime::studio_local::PROVIDER {
            return "Download a model in Unsloth, then F5.".to_string();
        }
        match self.status {
            Some(ProviderStatus::Checking) => {
                format!("Still checking whether {name} is reachable.")
            }
            Some(ProviderStatus::Unreachable) => {
                format!("{name} is unreachable. Start it, then F5.")
            }
            Some(ProviderStatus::Plugin) => format!("{name} has no models in its plugin catalog."),
            _ => format!("No models are available from {name}. F5 refreshes."),
        }
    }
}

#[derive(Debug, Clone)]
struct StagedProvider {
    login: Box<LoginOverlay>,
    id: String,
    name: String,
    models: Vec<ModelChoice>,
}

#[derive(Debug, Clone, Default)]
struct ProviderMemory {
    highlight: Option<String>,
    top: ListTop<String>,
}

const CUSTOM_PROVIDER_LABEL: &str = "+ Local server or custom";
/// Words that find the custom row in the search.
const CUSTOM_PROVIDER_WORDS: &str = "local server or custom provider llama.cpp llama-server unsloth studio vllm lm studio sglang openai compatible";

#[derive(Debug, Clone)]
pub struct ModelOverlay {
    pub query: TextEditor,
    pub focus: ModelFocus,
    pub phase: ModelPhase,
    pub show_hidden: bool,
    /// Scroll offset of the F3 details view when it is open.
    pub details: Option<u16>,
    pub notice: Option<ModelNotice>,
    /// Identity of this inventory for late reachability results.
    pub generation: u64,
    pub refresh_request: Option<u64>,
    inventory: ModelInventory,
    staged: Option<StagedProvider>,
    provider: ProviderKey,
    provider_top: ListTop<ProviderKey>,
    memory: HashMap<ProviderKey, ProviderMemory>,
}

impl ModelOverlay {
    pub fn new(inventory: ModelInventory, generation: u64) -> Self {
        let mut overlay = Self {
            query: TextEditor::new(),
            focus: ModelFocus::Providers,
            phase: ModelPhase::Browse,
            show_hidden: false,
            details: None,
            notice: None,
            generation,
            refresh_request: None,
            inventory,
            staged: None,
            provider: ProviderKey::Custom,
            provider_top: ListTop::default(),
            memory: HashMap::new(),
        };
        overlay.seed_highlight();
        overlay
    }

    fn seed_highlight(&mut self) {
        let visible = |choice: &&ModelChoice| !choice.is_hidden_in(&self.inventory.hidden_models);
        let default = self.inventory.default.clone();
        let target = default
            .as_ref()
            .and_then(|(provider, model)| {
                self.inventory
                    .models
                    .iter()
                    .filter(visible)
                    .find(|choice| &choice.provider_id == provider && &choice.model == model)
            })
            .or_else(|| {
                default.as_ref().and_then(|(provider, _)| {
                    self.inventory
                        .models
                        .iter()
                        .filter(visible)
                        .find(|choice| &choice.provider_id == provider)
                })
            })
            .or_else(|| self.inventory.models.iter().find(visible))
            .cloned();
        if let Some(choice) = target {
            self.provider = ProviderKey::Provider(choice.provider_id.clone());
            self.highlight_model(choice.model.clone());
            self.focus = ModelFocus::Models;
        } else if let Some(row) = self.provider_rows().first() {
            self.provider = row.key.clone();
        }
    }

    pub fn inventory(&self) -> &ModelInventory {
        &self.inventory
    }

    pub fn hides_providers(&self) -> bool {
        self.inventory
            .providers
            .iter()
            .any(|entry| entry.search_only)
    }

    pub fn query_text(&self) -> String {
        self.query.text().trim().to_lowercase()
    }

    pub fn provider_rows(&self) -> Vec<ProviderRow<'_>> {
        let query = self.query_text();
        let mut rows = Vec::new();
        for entry in &self.inventory.providers {
            if entry.search_only && query.is_empty() {
                continue;
            }
            let models = self
                .inventory
                .models
                .iter()
                .filter(|choice| choice.provider_id == entry.id);
            if let Some(row) = self.row(
                ProviderKey::Provider(entry.id.clone()),
                &entry.name,
                &entry.id,
                Some(entry.status),
                entry.eligible,
                models,
                &query,
            ) {
                rows.push(row);
            }
        }
        if let Some(staged) = &self.staged
            && let Some(row) = self.row(
                ProviderKey::Staged,
                &staged.name,
                &staged.id,
                Some(ProviderStatus::Staged),
                true,
                staged.models.iter(),
                &query,
            )
        {
            rows.push(row);
        }
        if query.is_empty() || CUSTOM_PROVIDER_WORDS.contains(&query) {
            // Until a model is chosen, the way to a local server comes first
            // instead of below every provider that needs an account.
            let chosen = self.inventory.current.is_some() || self.inventory.default.is_some();
            let place = if chosen || self.staged.is_some() {
                rows.len()
            } else {
                0
            };
            rows.insert(
                place,
                ProviderRow {
                    key: ProviderKey::Custom,
                    name: CUSTOM_PROVIDER_LABEL,
                    id: "",
                    status: None,
                    eligible: true,
                    models: Vec::new(),
                    visible: 0,
                    hidden: 0,
                },
            );
        }
        rows
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one provider row is assembled from its identity and filtered models"
    )]
    fn row<'a>(
        &'a self,
        key: ProviderKey,
        name: &'a str,
        id: &'a str,
        status: Option<ProviderStatus>,
        eligible: bool,
        models: impl Iterator<Item = &'a ModelChoice>,
        query: &str,
    ) -> Option<ProviderRow<'a>> {
        let provider_match = query.is_empty() || provider_matches(id, name, query);
        let matching = models
            .filter(|choice| provider_match || choice.matches(query))
            .collect::<Vec<_>>();
        let hidden = matching
            .iter()
            .filter(|choice| self.is_hidden(choice))
            .count();
        let visible = matching.len() - hidden;
        let models = matching
            .into_iter()
            .filter(|choice| self.show_hidden || !self.is_hidden(choice))
            .collect::<Vec<_>>();
        (provider_match || !models.is_empty()).then_some(ProviderRow {
            key,
            name,
            id,
            status,
            eligible,
            models,
            visible,
            hidden,
        })
    }

    pub fn hidden_only_matches(&self) -> usize {
        if self.show_hidden {
            return 0;
        }
        let query = self.query_text();
        self.inventory
            .providers
            .iter()
            .map(|entry| (entry.id.as_str(), entry.name.as_str()))
            .chain(
                self.staged
                    .iter()
                    .map(|staged| (staged.id.as_str(), staged.name.as_str())),
            )
            .map(|(id, name)| {
                let provider_match = query.is_empty() || provider_matches(id, name, &query);
                self.models_of(id)
                    .filter(|choice| self.is_hidden(choice))
                    .filter(|choice| provider_match || choice.matches(&query))
                    .count()
            })
            .sum()
    }

    fn models_of<'a>(&'a self, provider_id: &'a str) -> impl Iterator<Item = &'a ModelChoice> {
        self.inventory
            .models
            .iter()
            .chain(self.staged.iter().flat_map(|staged| staged.models.iter()))
            .filter(move |choice| choice.provider_id == provider_id)
    }

    pub fn selected_provider_index(&self, rows: &[ProviderRow<'_>]) -> Option<usize> {
        rows.iter()
            .position(|row| row.key == self.provider)
            .or_else(|| (!rows.is_empty()).then_some(0))
    }

    pub fn selected_model_index(&self, row: &ProviderRow<'_>) -> Option<usize> {
        let highlight = self
            .memory
            .get(&row.key)
            .and_then(|memory| memory.highlight.as_ref());
        row.models
            .iter()
            .position(|choice| Some(&choice.model) == highlight)
            .or_else(|| (!row.models.is_empty()).then_some(0))
    }

    pub fn selected_row(&self) -> Option<ProviderRow<'_>> {
        let mut rows = self.provider_rows();
        let index = self.selected_provider_index(&rows)?;
        Some(rows.swap_remove(index))
    }

    pub fn selected_model(&self) -> Option<ModelChoice> {
        let row = self.selected_row()?;
        let index = self.selected_model_index(&row)?;
        row.models.get(index).map(|choice| (*choice).clone())
    }

    fn previewed_key(&self) -> Option<ProviderKey> {
        let rows = self.provider_rows();
        let index = self.selected_provider_index(&rows)?;
        Some(rows[index].key.clone())
    }

    pub fn selected_provider_entry(&self) -> Option<&ProviderEntry> {
        let Some(ProviderKey::Provider(id)) = self.previewed_key() else {
            return None;
        };
        self.inventory.providers.iter().find(|entry| entry.id == id)
    }

    pub fn reconfiguration(&self) -> Option<Reconfigure> {
        let entry = self.selected_provider_entry()?;
        let spec = entry.spec.as_ref()?;
        if LoginOverlay::edits_custom(spec) {
            Some(Reconfigure::Edit)
        } else if entry.status != ProviderStatus::Configured {
            None
        } else if LoginOverlay::provider_uses_chatgpt_oauth(spec) {
            Some(Reconfigure::Reconnect)
        } else {
            Some(Reconfigure::Key)
        }
    }

    pub fn begin_reconfiguration(&mut self) {
        let Some(action) = self.reconfiguration() else {
            return;
        };
        let Some(spec) = self
            .selected_provider_entry()
            .and_then(|entry| entry.spec.clone())
        else {
            return;
        };
        self.begin_setup(match action {
            Reconfigure::Edit => LoginOverlay::edit_custom(spec),
            Reconfigure::Key | Reconfigure::Reconnect => LoginOverlay::for_provider(spec),
        });
    }

    pub fn staged_is_selected(&self) -> bool {
        self.previewed_key() == Some(ProviderKey::Staged)
    }

    pub fn move_selection(&mut self, delta: isize) {
        let rows = self.provider_rows();
        match self.focus {
            ModelFocus::Providers => {
                let Some(index) = self.selected_provider_index(&rows) else {
                    return;
                };
                let next = step(index, rows.len(), delta);
                self.provider = rows[next].key.clone();
            }
            ModelFocus::Models => {
                let Some(index) = self.selected_provider_index(&rows) else {
                    return;
                };
                let row = &rows[index];
                let Some(model) = self.selected_model_index(row) else {
                    return;
                };
                let next = step(model, row.models.len(), delta);
                let key = row.key.clone();
                let model = row.models[next].model.clone();
                self.provider = key;
                self.highlight_model(model);
            }
        }
    }

    pub const fn toggle_focus(&mut self) {
        self.focus = match self.focus {
            ModelFocus::Providers => ModelFocus::Models,
            ModelFocus::Models => ModelFocus::Providers,
        };
    }

    fn reconcile_selection(&mut self) {
        let rows = self.provider_rows();
        let Some(index) = self.selected_provider_index(&rows) else {
            return;
        };
        let row = &rows[index];
        let key = row.key.clone();
        let highlight = self
            .selected_model_index(row)
            .map(|index| row.models[index].model.clone());
        self.provider = key.clone();
        if let Some(highlight) = highlight {
            self.memory.entry(key).or_default().highlight = Some(highlight);
        }
    }

    pub(crate) fn apply_query_edit(&mut self, edit: TextEdit) {
        self.query.apply_edit(edit);
        self.reconcile_selection();
    }

    pub fn clear_query(&mut self) {
        self.query.clear();
        self.reconcile_selection();
    }

    pub(super) fn insert_paste_text(&mut self, text: &str) -> bool {
        match &mut self.phase {
            ModelPhase::Setup(login) => login.insert_paste_text(text),
            ModelPhase::Pending { .. } => false,
            ModelPhase::Browse if self.details.is_some() => false,
            ModelPhase::Browse => {
                self.query.insert_str(text);
                self.reconcile_selection();
                true
            }
        }
    }

    pub fn toggle_show_hidden(&mut self) {
        self.show_hidden = !self.show_hidden;
        self.reconcile_selection();
    }

    pub fn is_hidden(&self, choice: &ModelChoice) -> bool {
        choice.is_hidden_in(&self.inventory.hidden_models)
    }

    pub fn is_current(&self, choice: &ModelChoice) -> bool {
        choice.is_identity(self.inventory.current.as_ref())
    }

    pub fn is_default(&self, choice: &ModelChoice) -> bool {
        choice.is_identity(self.inventory.default.as_ref())
    }

    pub fn visible_neighbor(&self, choice: &ModelChoice) -> Option<String> {
        let row = self.selected_row()?;
        let index = row
            .models
            .iter()
            .position(|candidate| candidate.same_identity(choice))?;
        row.models
            .get(index + 1)
            .or_else(|| {
                index
                    .checked_sub(1)
                    .and_then(|previous| row.models.get(previous))
            })
            .map(|neighbor| neighbor.model.clone())
    }

    pub fn highlight_model(&mut self, model: String) {
        let key = self
            .previewed_key()
            .unwrap_or_else(|| self.provider.clone());
        self.memory.entry(key).or_default().highlight = Some(model);
    }

    pub fn provider_start(&self, rows: &[ProviderRow<'_>], selected: usize, page: usize) -> usize {
        self.provider_top
            .start(rows.iter().map(|row| &row.key), selected, page)
    }

    pub fn model_start(&self, row: &ProviderRow<'_>, selected: usize, page: usize) -> usize {
        self.model_top(&row.key).start(
            row.models.iter().map(|choice| &choice.model),
            selected,
            page,
        )
    }

    fn model_top(&self, key: &ProviderKey) -> ListTop<String> {
        self.memory
            .get(key)
            .map(|memory| memory.top.clone())
            .unwrap_or_default()
    }

    pub fn reveal(&mut self, page: usize) {
        let rows = self.provider_rows();
        let Some(selected) = self.selected_provider_index(&rows) else {
            return;
        };
        let provider_top =
            self.provider_top
                .revealed(rows.iter().map(|row| &row.key), selected, page);
        let row = &rows[selected];
        let key = row.key.clone();
        let model_top = self.selected_model_index(row).map(|index| {
            self.model_top(&key).revealed(
                row.models.iter().map(|choice| &choice.model),
                index,
                page,
            )
        });
        self.provider_top = provider_top;
        if let Some(top) = model_top {
            self.memory.entry(key).or_default().top = top;
        }
    }

    pub fn focus_provider(&mut self, provider_id: &str) {
        self.provider = ProviderKey::Provider(provider_id.to_string());
        self.focus = ModelFocus::Models;
    }

    /// Returns the providers whose endpoint this dialog has not probed yet.
    pub fn replace_inventory(&mut self, mut inventory: ModelInventory) -> Vec<ProviderSpec> {
        let mut unprobed = Vec::new();
        for entry in &mut inventory.providers {
            if entry.status != ProviderStatus::Checking {
                continue;
            }
            let Some(spec) = &entry.spec else {
                continue;
            };
            match self.provider_at_endpoint(spec) {
                Some(previous) => entry.status = previous.status,
                None => unprobed.push(spec.clone()),
            }
        }
        self.inventory = inventory;
        self.reconcile_selection();
        unprobed
    }

    pub fn provider_at_endpoint(&self, queried: &ProviderSpec) -> Option<&ProviderEntry> {
        self.inventory.providers.iter().find(|entry| {
            entry
                .spec
                .as_ref()
                .is_some_and(|spec| crate::config::same_provider_endpoint(spec, queried))
        })
    }

    pub fn set_current(&mut self, current: Option<(String, String)>) {
        self.inventory.current = current;
    }

    pub fn replace_hidden_models(
        &mut self,
        hidden_models: HashMap<String, Vec<String>>,
        project_controls_visibility: bool,
    ) {
        self.inventory.hidden_models = hidden_models;
        self.inventory.project_controls_visibility = project_controls_visibility;
        self.reconcile_selection();
    }

    /// Returns the endpoints to probe; probes from earlier rounds no longer apply.
    pub fn restart_reachability(&mut self, generation: u64) -> Vec<ProviderSpec> {
        self.generation = generation;
        self.inventory
            .providers
            .iter_mut()
            .filter(|entry| {
                matches!(
                    entry.status,
                    ProviderStatus::Checking
                        | ProviderStatus::Reachable
                        | ProviderStatus::Unreachable
                )
            })
            .filter_map(|entry| {
                entry.status = ProviderStatus::Checking;
                entry.spec.clone()
            })
            .collect()
    }

    /// Accepts a probe only for this dialog and the exact endpoint it queried.
    pub fn update_reachability(
        &mut self,
        generation: u64,
        queried: &ProviderSpec,
        reachable: bool,
    ) -> bool {
        if generation != self.generation {
            return false;
        }
        let Some(entry) = self.inventory.providers.iter_mut().find(|entry| {
            entry
                .spec
                .as_ref()
                .is_some_and(|spec| crate::config::same_provider_endpoint(spec, queried))
        }) else {
            return false;
        };
        if !matches!(
            entry.status,
            ProviderStatus::Checking | ProviderStatus::Reachable | ProviderStatus::Unreachable
        ) {
            return false;
        }
        entry.status = if reachable {
            ProviderStatus::Reachable
        } else {
            ProviderStatus::Unreachable
        };
        true
    }

    pub fn info(&mut self, message: impl Into<String>) {
        self.notice = Some(ModelNotice::Info(message.into()));
    }

    pub fn error(&mut self, message: impl Into<String>) {
        self.notice = Some(ModelNotice::Error(message.into()));
    }

    pub fn begin_setup(&mut self, login: LoginOverlay) {
        self.details = None;
        self.notice = None;
        self.phase = ModelPhase::Setup(Box::new(login));
    }

    pub fn custom_setup(&self) -> LoginOverlay {
        self.staged
            .as_ref()
            .map_or_else(LoginOverlay::custom, |staged| {
                let mut login = (*staged.login).clone();
                login.open_custom_connection();
                login
            })
    }

    pub fn leave_setup(&mut self) {
        self.phase = ModelPhase::Browse;
    }

    pub fn setup_mut(&mut self) -> Option<&mut LoginOverlay> {
        match &mut self.phase {
            ModelPhase::Setup(login) => Some(login),
            ModelPhase::Browse | ModelPhase::Pending { .. } => None,
        }
    }

    /// Keeps a validated custom draft browsable without saving it.
    pub fn stage_custom(&mut self, login: LoginOverlay) {
        let id = login
            .custom_provider_id()
            .unwrap_or_else(|_| "custom".to_string());
        let name = login.provider_name();
        let models = login
            .models
            .iter()
            .map(|model| ModelChoice::new(id.clone(), name.clone(), model.id.clone()))
            .collect();
        self.staged = Some(StagedProvider {
            login: Box::new(login),
            id,
            name,
            models,
        });
        self.provider = ProviderKey::Staged;
        self.focus = ModelFocus::Models;
        self.phase = ModelPhase::Browse;
    }

    pub fn staged_login(&self) -> Option<&LoginOverlay> {
        self.staged.as_ref().map(|staged| &*staged.login)
    }

    pub fn clear_staged(&mut self) {
        self.staged = None;
    }

    pub fn begin_pending(&mut self, transition: u64) {
        self.details = None;
        self.phase = ModelPhase::Pending { transition };
    }

    pub const fn is_pending(&self, transition: u64) -> bool {
        matches!(self.phase, ModelPhase::Pending { transition: pending } if pending == transition)
    }

    pub fn fail_pending(&mut self, error: impl Into<String>) {
        self.phase = ModelPhase::Browse;
        self.error(error);
    }
}

fn step(index: usize, len: usize, delta: isize) -> usize {
    if len == 0 {
        return 0;
    }
    let last = len - 1;
    if delta < 0 {
        index.saturating_sub(delta.unsigned_abs())
    } else {
        index.saturating_add(delta.unsigned_abs()).min(last)
    }
}

fn provider_matches(id: &str, name: &str, query: &str) -> bool {
    id.to_lowercase().contains(query)
        || name.to_lowercase().contains(query)
        || (id == "chatgpt" && "openai".contains(query))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelChoice {
    pub provider_id: String,
    pub provider_name: String,
    pub model: String,
    pub model_name: Option<String>,
}

impl ModelChoice {
    pub fn new(provider_id: String, provider_name: String, model: String) -> Self {
        Self {
            provider_id,
            provider_name,
            model,
            model_name: None,
        }
    }

    pub fn with_name(
        provider_id: String,
        provider_name: String,
        model: String,
        model_name: Option<String>,
    ) -> Self {
        Self {
            provider_id,
            provider_name,
            model,
            model_name,
        }
    }

    pub fn display_name(&self) -> &str {
        self.model_name.as_deref().unwrap_or(&self.model)
    }

    pub fn display_label(&self) -> String {
        format!("{}/{}", self.provider_name, self.display_name())
    }

    pub fn qualified_id(&self) -> String {
        format!("{}/{}", self.provider_id, self.model)
    }

    pub fn same_identity(&self, other: &Self) -> bool {
        self.provider_id == other.provider_id && self.model == other.model
    }

    fn is_identity(&self, identity: Option<&(String, String)>) -> bool {
        identity
            .is_some_and(|(provider, model)| provider == &self.provider_id && model == &self.model)
    }

    fn matches(&self, query: &str) -> bool {
        self.model.to_lowercase().contains(query)
            || self
                .model_name
                .as_ref()
                .is_some_and(|name| name.to_lowercase().contains(query))
    }

    fn is_hidden_in(&self, hidden_models: &HashMap<String, Vec<String>>) -> bool {
        hidden_models
            .get(&self.provider_id)
            .is_some_and(|models| models.iter().any(|model| model == &self.model))
    }
}
