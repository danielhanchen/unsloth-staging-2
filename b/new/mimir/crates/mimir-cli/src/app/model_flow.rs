// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use color_eyre::eyre::Result;

use futures::StreamExt;
use std::collections::HashMap;

use mimir_provider::registry::{
    AuthRequirement, AuthStore, ProviderCredential, ProviderRegistry, ProviderSpec,
};

use crate::llm::connection::{self, ConnectionDraft};
use crate::runtime::studio_local;
use crate::state::{
    LoginOverlay, LoginStage, ModelChoice, ModelInventory, ModelOverlay, Overlay, ProviderEntry,
    ProviderStatus,
};

use crate::oauth::chatgpt::DeviceCodeInfo;

use tokio_util::sync::CancellationToken;

use super::{App, CatalogRefreshTask, ChatGptOAuthRequest};

const CHATGPT_PROVIDER_ID: &str = "chatgpt";
// Refresh before expiry so a provider is not built with a token that expires mid-request.
const OAUTH_REFRESH_SKEW_MILLIS: u64 = 5 * 60 * 1000;

/// Dialog work stops when the dialog closes; provider refreshes outlive it; shutdown awaits every task.
#[derive(Debug)]
pub(super) struct ModelWork {
    shutdown: CancellationToken,
    dialog: CancellationToken,
    handles: Vec<tokio::task::JoinHandle<()>>,
}

impl Default for ModelWork {
    fn default() -> Self {
        let shutdown = CancellationToken::new();
        let dialog = shutdown.child_token();
        Self {
            shutdown,
            dialog,
            handles: Vec::new(),
        }
    }
}

impl ModelWork {
    fn open_dialog(&mut self) {
        self.dialog.cancel();
        self.dialog = self.shutdown.child_token();
    }

    pub(super) fn close_dialog(&self) {
        self.dialog.cancel();
    }

    fn token(&self, outlives_dialog: bool) -> CancellationToken {
        if outlives_dialog {
            self.shutdown.child_token()
        } else {
            self.dialog.child_token()
        }
    }

    fn retain(&mut self, handle: tokio::task::JoinHandle<()>) {
        self.handles.retain(|handle| !handle.is_finished());
        self.handles.push(handle);
    }

    pub(super) async fn drain(&mut self) {
        self.shutdown.cancel();
        for handle in self.handles.drain(..) {
            let _ = handle.await;
        }
    }
}

fn setup(overlay: &mut Overlay) -> Option<&mut LoginOverlay> {
    match overlay {
        Overlay::Model(model) => model.setup_mut(),
        _ => None,
    }
}

fn model_dialog(overlay: &mut Overlay) -> Option<&mut ModelOverlay> {
    match overlay {
        Overlay::Model(model) => Some(model),
        _ => None,
    }
}

fn endpoint_status(dialog: Option<&ModelOverlay>, spec: &ProviderSpec) -> Option<ProviderStatus> {
    dialog
        .and_then(|dialog| dialog.provider_at_endpoint(spec))
        .map(|entry| entry.status)
}

/// Only Studio can say whether its local model is still there, and configuring the session asks it.
pub(super) fn check_selection(
    provider_id: &str,
    model: &str,
    config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential>,
) -> Result<(), String> {
    if provider_id == studio_local::PROVIDER {
        return Ok(());
    }
    connection::connection_for_saved_model(provider_id, model, config, credentials)
        .map(drop)
        .map_err(|error| error.to_string())
}

fn refresh_drafts(
    registry: &ProviderRegistry,
    credentials: &HashMap<String, ProviderCredential>,
    store: &crate::config::ConfigStore,
    force: bool,
) -> Vec<(ProviderSpec, ConnectionDraft)> {
    let auth = AuthStore::with_credentials(credentials);
    registry
        .available_providers(&auth)
        .into_iter()
        .filter(|provider| connection::model_provider_is_enabled(&provider.id, credentials))
        .filter(|provider| connection::supports_live_model_listing(provider.api_format))
        .filter(|provider| force || store.provider_discovery_is_stale(provider))
        .map(|provider| {
            (
                provider.clone(),
                ConnectionDraft::new(provider.clone(), auth.clone()),
            )
        })
        .collect()
}

fn now_unix_millis() -> u64 {
    let Ok(duration) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) else {
        return 0;
    };
    duration
        .as_secs()
        .saturating_mul(1000)
        .saturating_add(u64::from(duration.subsec_millis()))
}

impl App {
    pub(crate) fn schedule_models_dev_refresh(&mut self) {
        if self.catalog_refresh.is_some() {
            return;
        }
        let cancellation = CancellationToken::new();
        let task_cancellation = cancellation.clone();
        let store = self.config_store.config_store().clone();
        let sender = self.events.sender();
        let handle = tokio::spawn(async move {
            loop {
                let result = store.refresh_models_dev_catalog(&task_cancellation).await;
                if task_cancellation.is_cancelled()
                    || sender
                        .send(crate::app::events::Event::App(
                            crate::app::events::AppEvent::ModelsDevCatalogRefreshed { result },
                        ))
                        .is_err()
                {
                    break;
                }
                tokio::select! {
                    () = task_cancellation.cancelled() => break,
                    () = tokio::time::sleep(std::time::Duration::from_hours(1)) => {}
                }
            }
        });
        self.catalog_refresh = Some(CatalogRefreshTask {
            cancellation,
            handle,
        });
    }

    pub(super) fn handle_models_dev_catalog_refreshed(
        &mut self,
        result: Result<Option<crate::config::ModelsDevCatalogSnapshot>, String>,
    ) {
        let Ok(Some(snapshot)) = result else {
            return;
        };

        let selected = self
            .session
            .config
            .default_provider
            .clone()
            .zip(self.session.config.default_model.clone());
        let (settings, warnings) = self
            .config_store
            .config_store()
            .load_settings_with_snapshot(
                &self.session.config.cwd,
                self.session.config.project_trusted_now(),
                &snapshot,
            );
        self.session.config.apply_settings(settings);
        if let Some((provider_id, model)) = selected
            && connection::connection_for_saved_model(
                &provider_id,
                &model,
                &self.session.config,
                &self.provider_credentials,
            )
            .is_ok()
        {
            self.session.config.default_provider = Some(provider_id);
            self.session.config.default_model = Some(model);
        }

        self.replace_model_inventory();
        for warning in warnings {
            self.state.add_warning(warning);
        }
        self.state.request_redraw();
    }

    pub(super) fn open_model_settings(&mut self) {
        let warnings = self.reload_model_config();
        let generation = self.next_background_request_id();
        self.model_work.open_dialog();
        let mut overlay = ModelOverlay::new(self.model_inventory(None), generation);
        if !warnings.is_empty() {
            overlay.error(warnings.join("; "));
        }
        self.state.view.overlay = Overlay::Model(Box::new(overlay));
        let unauthenticated = connection::registry_for_session(&self.session.config)
            .providers()
            .iter()
            .filter(|provider| !provider.requires_auth())
            .cloned()
            .collect();
        self.spawn_provider_reachability_checks(generation, unauthenticated);
        self.refresh_provider_models(false);
        self.refresh_studio_models();
    }

    fn refresh_studio_models(&mut self) {
        let Some(studio) = self.config_store.studio().cloned() else {
            return;
        };
        let sender = self.events.sender();
        let cancellation = self.model_work.token(true);
        let handle = tokio::spawn(async move {
            if let Some(result) = cancellation.run_until_cancelled(studio.catalog()).await {
                let _ = sender.send(crate::app::events::Event::App(
                    crate::app::events::AppEvent::StudioModelsRefreshed(result),
                ));
            }
        });
        self.model_work.retain(handle);
    }

    pub(super) fn handle_studio_models_refreshed(&mut self, result: Result<ProviderSpec, String>) {
        let models = &mut self.session.config.custom_providers;
        match result {
            Ok(studio) => {
                models.insert(studio_local::PROVIDER.into(), studio);
            }
            Err(error) => {
                tracing::warn!(%error, "Studio local models are unavailable");
                models.remove(studio_local::PROVIDER);
            }
        }
        self.replace_model_inventory();
        self.state.request_redraw();
    }

    /// Credential saves and finished transitions call this so browsing never shows stale status.
    pub(super) fn refresh_model_inventory(&mut self) {
        if matches!(self.state.view.overlay, Overlay::Model(_)) {
            self.reload_model_config();
            self.replace_model_inventory();
        }
    }

    /// Keeps the dialog's phase and query, and probes only endpoints this dialog has not checked.
    fn replace_model_inventory(&mut self) {
        if !matches!(self.state.view.overlay, Overlay::Model(_)) {
            return;
        }
        let Overlay::Model(open) = &self.state.view.overlay else {
            return;
        };
        let inventory = self.model_inventory(Some(open));
        let Some(overlay) = model_dialog(&mut self.state.view.overlay) else {
            return;
        };
        let generation = overlay.generation;
        let unprobed = overlay.replace_inventory(inventory);
        self.spawn_provider_reachability_checks(generation, unprobed);
    }

    pub(super) fn sync_model_dialog_connection(&mut self) {
        let current = self.live_model_identity();
        if let Some(overlay) = model_dialog(&mut self.state.view.overlay) {
            overlay.set_current(current);
        }
    }

    fn live_model_identity(&self) -> Option<(String, String)> {
        self.session
            .connection
            .as_ref()
            .map(|connection| (connection.provider_id().into(), connection.model().into()))
    }

    /// Also probes keyless endpoints again, so a local server started or stopped since opening shows.
    pub(super) fn force_refresh_provider_models(&mut self) {
        let generation = self.next_background_request_id();
        let Some(overlay) = model_dialog(&mut self.state.view.overlay)
            .filter(|overlay| overlay.refresh_request.is_none())
        else {
            return;
        };
        let keyless = overlay.restart_reachability(generation);
        self.spawn_provider_reachability_checks(generation, keyless);
        self.refresh_provider_models(true);
        self.refresh_studio_models();
    }

    /// Choosing providers probes endpoints and reads the cache, so it runs on an owned blocking thread.
    fn refresh_provider_models(&mut self, force: bool) {
        if model_dialog(&mut self.state.view.overlay)
            .is_some_and(|overlay| overlay.refresh_request.is_some())
        {
            return;
        }
        if tokio::runtime::Handle::try_current().is_err() {
            return;
        }
        let request_id = self.next_background_request_id();
        if let Some(overlay) = model_dialog(&mut self.state.view.overlay) {
            overlay.refresh_request = Some(request_id);
        }
        let registry = connection::registry_for_session(&self.session.config);
        let credentials = self.provider_credentials.clone();
        let store = self.config_store.config_store().clone();
        let sender = self.events.sender();
        let cancellation = self.model_work.token(true);
        let handle = tokio::spawn(async move {
            let Ok(drafts) = tokio::task::spawn_blocking(move || {
                refresh_drafts(&registry, &credentials, &store, force)
            })
            .await
            else {
                return;
            };
            if cancellation.is_cancelled() {
                return;
            }
            let _ = sender.send(crate::app::events::Event::App(
                crate::app::events::AppEvent::ProviderRefreshPlanned {
                    request_id,
                    forced: force,
                    drafts,
                },
            ));
        });
        self.model_work.retain(handle);
    }

    pub(super) fn handle_provider_refresh_planned(
        &mut self,
        request_id: u64,
        forced: bool,
        drafts: Vec<(ProviderSpec, ConnectionDraft)>,
    ) {
        let overlay = model_dialog(&mut self.state.view.overlay)
            .filter(|overlay| overlay.refresh_request == Some(request_id));
        if drafts.is_empty() {
            if let Some(overlay) = overlay {
                overlay.refresh_request = None;
                if forced {
                    overlay.info("No configured provider supports model refresh.");
                }
            }
            self.state.request_redraw();
            return;
        }
        if let Some(overlay) = overlay {
            overlay.info("Refreshing provider models...");
        }
        self.state.request_redraw();
        let sender = self.events.sender();
        let cancellation = self.model_work.token(true);
        let handle = tokio::spawn(async move {
            const MAX_CONCURRENT_REFRESHES: usize = 4;
            let mut results = futures::stream::iter(drafts)
                .map(|(provider, draft)| {
                    let cancellation = cancellation.clone();
                    async move {
                        let result =
                            connection::fetch_listed_models_cancellable(draft, &cancellation).await;
                        (provider, result)
                    }
                })
                .buffer_unordered(MAX_CONCURRENT_REFRESHES)
                .collect::<Vec<_>>()
                .await;
            if cancellation.is_cancelled() {
                return;
            }
            results.sort_unstable_by(|left, right| left.0.id.cmp(&right.0.id));
            let _ = sender.send(crate::app::events::Event::App(
                crate::app::events::AppEvent::ProviderModelsRefreshed {
                    request_id,
                    results,
                },
            ));
        });
        self.model_work.retain(handle);
    }

    pub(super) fn handle_provider_models_refreshed(
        &mut self,
        request_id: u64,
        results: Vec<(
            mimir_provider::registry::ProviderSpec,
            Result<Vec<mimir_provider::DiscoveredModel>, String>,
        )>,
    ) {
        let mut refreshed = 0;
        let mut errors = Vec::new();
        for (queried_provider, result) in results {
            let provider_id = queried_provider.id.clone();
            match result {
                Ok(models) => {
                    let provider = connection::registry_for_session(&self.session.config)
                        .provider(&provider_id)
                        .cloned();
                    match provider {
                        Some(provider)
                            if crate::config::same_provider_endpoint(
                                &queried_provider,
                                &provider,
                            ) =>
                        {
                            match self
                                .config_store
                                .config_store()
                                .replace_discovered_provider_models(&provider, models)
                            {
                                Ok(()) => refreshed += 1,
                                Err(error) => errors.push(format!("{provider_id}: {error}")),
                            }
                        }
                        Some(_) => errors.push(format!(
                            "{provider_id}: provider endpoint changed during refresh"
                        )),
                        None => {
                            errors.push(format!("{provider_id}: provider is no longer configured"));
                        }
                    }
                }
                Err(error) => errors.push(format!("{provider_id}: {error}")),
            }
        }

        let mut warnings = self.reload_model_config();
        errors.append(&mut warnings);
        let message = if refreshed == 0 {
            "No provider catalogs refreshed; available models are unchanged".to_string()
        } else {
            format!("Provider models updated ({refreshed} refreshed)")
        };
        let accepts = model_dialog(&mut self.state.view.overlay)
            .is_some_and(|overlay| overlay.refresh_request == Some(request_id));
        if accepts {
            self.replace_model_inventory();
            if let Some(overlay) = model_dialog(&mut self.state.view.overlay) {
                overlay.refresh_request = None;
                if errors.is_empty() {
                    overlay.info(message);
                } else {
                    overlay.error(format!("{message}. {}", errors.join("; ")));
                }
            }
        }
        self.state.request_redraw();
    }

    /// A staged custom provider is saved first.
    pub(super) fn select_model(&mut self, choice: &ModelChoice) {
        if self.transition_pending() {
            if let Some(overlay) = model_dialog(&mut self.state.view.overlay) {
                overlay.error("Another model or session change is still loading.");
            }
            return;
        }
        let staged = model_dialog(&mut self.state.view.overlay)
            .is_some_and(|overlay| overlay.staged_is_selected());
        let provider_id = if staged {
            self.save_staged_custom_provider(&choice.model)
        } else {
            Ok(choice.provider_id.clone())
        };
        let selection = provider_id.and_then(|provider_id| {
            check_selection(
                &provider_id,
                &choice.model,
                &self.session.config,
                &self.provider_credentials,
            )?;
            Ok((provider_id, choice.model.clone()))
        });
        let selection = match selection {
            Ok(selection) => selection,
            Err(error) => {
                if let Some(overlay) = model_dialog(&mut self.state.view.overlay) {
                    overlay.error(format!("Could not use {}: {error}", choice.display_label()));
                }
                return;
            }
        };
        if let Some(transition) = self.connect_in_background(selection)
            && let Some(overlay) = model_dialog(&mut self.state.view.overlay)
        {
            overlay.begin_pending(transition);
            overlay.info(format!("Switching to {}...", choice.display_label()));
        }
    }

    fn reload_model_config(&mut self) -> Vec<String> {
        let (settings, mut warnings) = self.config_store.config_store().load_settings_with_project(
            &self.session.config.cwd,
            self.session.config.project_trusted_now(),
        );
        self.session.config.apply_settings(settings);
        let (auth, auth_warnings) = self.config_store.config_store().load_auth();
        self.provider_credentials = auth;
        warnings.extend(auth_warnings);
        warnings
    }

    /// A keyless endpoint keeps its models until the dialog finds it unreachable; nothing here dials the network.
    fn selectable_model_choices(&self, dialog: Option<&ModelOverlay>) -> Vec<ModelChoice> {
        let registry = connection::registry_for_session(&self.session.config);
        let mut choices =
            connection::authenticated_model_rows(&self.session.config, &self.provider_credentials)
                .into_iter()
                .filter(|row| {
                    registry.provider(&row.provider_id).is_none_or(|spec| {
                        spec.auth != AuthRequirement::None
                            || endpoint_status(dialog, spec) != Some(ProviderStatus::Unreachable)
                    })
                })
                .map(|row| {
                    ModelChoice::with_name(
                        row.provider_id,
                        row.provider_name,
                        row.model_id,
                        row.model_name,
                    )
                })
                .collect::<Vec<_>>();
        // Keep each provider's own model order, which lists the newest models first.
        let position = |id: &str| {
            registry
                .providers()
                .iter()
                .position(|provider| provider.id == id)
                .unwrap_or(usize::MAX)
        };
        choices.sort_by_key(|choice| position(&choice.provider_id));
        choices
    }

    fn project_controls_visibility(&self) -> bool {
        self.session.config.project_trusted_now()
            && crate::config::project_overrides_hidden_models(&self.session.config.cwd)
    }

    /// Providers keep registry order whatever their status, so the list never reshuffles.
    fn model_inventory(&self, dialog: Option<&ModelOverlay>) -> ModelInventory {
        let registry = connection::registry_for_session(&self.session.config);
        let models = self.selectable_model_choices(dialog);
        let builtin = ProviderRegistry::builtin();
        let hosted = self.config_store.studio().is_some();
        let mut providers = Vec::new();
        for spec in registry.providers() {
            let status = if spec.id == studio_local::PROVIDER {
                ProviderStatus::Reachable
            } else if spec.requires_auth() {
                let configured = self
                    .provider_credentials
                    .get(spec.id.as_str())
                    .is_some_and(ProviderCredential::has_auth_material)
                    || spec.api_key_from_env().is_some();
                if configured {
                    ProviderStatus::Configured
                } else {
                    ProviderStatus::Unconfigured
                }
            } else if endpoint_status(dialog, spec) == Some(ProviderStatus::Reachable) {
                ProviderStatus::Reachable
            } else {
                ProviderStatus::Checking
            };
            let builtin = builtin.provider(&spec.id).is_some();
            let unused = match status {
                ProviderStatus::Unconfigured => hosted || !builtin,
                ProviderStatus::Configured | ProviderStatus::Reachable => false,
                // Studio lends the services set up there, so a built-in one waits until it answers.
                _ => hosted && builtin,
            };
            let entry = ProviderEntry {
                id: spec.id.clone(),
                name: spec.name.clone(),
                status,
                eligible: connection::model_provider_is_enabled(
                    &spec.id,
                    &self.provider_credentials,
                ),
                search_only: unused && !models.iter().any(|choice| choice.provider_id == spec.id),
                spec: Some(spec.clone()),
            };
            providers.push(entry);
        }
        for choice in &models {
            if registry.provider(&choice.provider_id).is_none()
                && !providers.iter().any(|entry| entry.id == choice.provider_id)
            {
                providers.push(ProviderEntry {
                    id: choice.provider_id.clone(),
                    name: choice.provider_name.clone(),
                    status: ProviderStatus::Plugin,
                    eligible: true,
                    search_only: false,
                    spec: None,
                });
            }
        }
        ModelInventory {
            providers,
            models,
            hidden_models: self.session.config.hidden_models.clone(),
            project_controls_visibility: self.project_controls_visibility(),
            current: self.live_model_identity(),
            default: self
                .session
                .config
                .default_provider
                .clone()
                .zip(self.session.config.default_model.clone()),
        }
    }

    /// Saves a native API key before discovery, or validates a custom draft without saving it.
    pub(super) fn submit_setup(&mut self) {
        let Some(login) = setup(&mut self.state.view.overlay) else {
            return;
        };
        let (draft, saved_credential) = match login.stage {
            LoginStage::ProviderApiKey => {
                let (provider_id, api_key) = match login.entered_provider_api_key() {
                    Ok(key) => key,
                    Err(error) => {
                        login.error = Some(error);
                        return;
                    }
                };
                if let Err(error) = self
                    .config_store
                    .config_store()
                    .save_provider_api_key(&provider_id, &api_key)
                {
                    login.error = Some(error.to_string());
                    return;
                }
                let credential = ProviderCredential::api_key(api_key);
                self.provider_credentials
                    .insert(provider_id, credential.clone());
                (login.provider_draft(credential), true)
            }
            LoginStage::CustomCredentials => {
                let saved = login
                    .editing
                    .as_ref()
                    .and_then(|provider| self.provider_credentials.get(&provider.id))
                    .cloned();
                (login.custom_connection_draft(saved), false)
            }
            _ => return,
        };
        // The provider is configured as soon as its key is saved, even if discovery is dismissed.
        if saved_credential {
            self.refresh_model_inventory();
        }
        match draft {
            Ok(draft) => self.start_setup_discovery(draft, true),
            Err(error) => {
                if let Some(login) = setup(&mut self.state.view.overlay) {
                    login.show_error(error);
                }
            }
        }
    }

    fn start_setup_discovery(&mut self, draft: ConnectionDraft, force_live: bool) {
        let draft = if force_live
            || self
                .config_store
                .config_store()
                .provider_discovery_is_stale(draft.provider())
        {
            draft
        } else {
            draft.use_cached_models()
        };
        let request_id = self.next_background_request_id();
        let Some(login) = setup(&mut self.state.view.overlay) else {
            return;
        };
        login.begin_validating(request_id, draft.clone());
        self.state.request_redraw();
        let sender = self.events.sender();
        let cancellation = self.model_work.token(false);
        let handle = tokio::spawn(async move {
            let result = tokio::select! {
                () = cancellation.cancelled() => return,
                result = connection::fetch_models_detailed(draft) => result,
            };
            let _ = sender.send(crate::app::events::Event::App(
                crate::app::events::AppEvent::LoginModelsFetched { request_id, result },
            ));
        });
        self.model_work.retain(handle);
    }

    pub(super) fn handle_login_models_fetched(
        &mut self,
        request_id: u64,
        result: std::result::Result<connection::FetchedModels, String>,
    ) {
        let Some(login) = setup(&mut self.state.view.overlay).filter(|login| {
            login.request_id == request_id && login.stage == LoginStage::Validating
        }) else {
            return;
        };
        let draft = login.pending_connection().cloned();
        let custom = login.is_custom();
        let saved = if login.form_stage() == LoginStage::OAuthMethod {
            "Signed in"
        } else {
            "Key saved"
        };
        let result = result.and_then(|fetched| {
            if !custom
                && fetched.live
                && let Some(draft) = &draft
            {
                self.config_store
                    .config_store()
                    .replace_discovered_provider_models(draft.provider(), fetched.models.clone())
                    .map_err(|error| error.to_string())?;
            }
            Ok(fetched.models)
        });
        if custom {
            let Some(login) = setup(&mut self.state.view.overlay) else {
                return;
            };
            match result {
                Ok(models) => {
                    login.models = models;
                    let login = login.clone();
                    if login.editing.is_some() {
                        self.save_custom_edit(&login);
                    } else if let Some(overlay) = model_dialog(&mut self.state.view.overlay) {
                        overlay.stage_custom(login);
                        overlay.info("Choose a model to save this provider.");
                    }
                }
                Err(error) => login.show_error(error),
            }
        } else {
            self.refresh_model_inventory();
            let Some(overlay) = model_dialog(&mut self.state.view.overlay) else {
                return;
            };
            overlay.leave_setup();
            if let Some(draft) = &draft {
                overlay.focus_provider(draft.provider_id());
            }
            match result {
                Ok(_) => overlay.info(format!("{saved}. Choose a model.")),
                Err(error) => overlay.error(format!("{saved}; model discovery failed: {error}")),
            }
        }
        self.state.request_redraw();
    }

    fn spawn_provider_reachability_checks(
        &mut self,
        generation: u64,
        providers: Vec<mimir_provider::registry::ProviderSpec>,
    ) {
        if tokio::runtime::Handle::try_current().is_err() {
            return;
        }
        for provider in providers {
            let sender = self.events.sender();
            let cancellation = self.model_work.token(false);
            let handle = tokio::spawn(async move {
                let probed = provider.clone();
                let Ok(reachable) =
                    tokio::task::spawn_blocking(move || probed.is_reachable()).await
                else {
                    return;
                };
                if cancellation.is_cancelled() {
                    return;
                }
                let _ = sender.send(crate::app::events::Event::App(
                    crate::app::events::AppEvent::ProviderReachabilityResolved {
                        generation,
                        provider: Box::new(provider),
                        reachable,
                    },
                ));
            });
            self.model_work.retain(handle);
        }
    }

    pub(super) fn handle_provider_reachability_resolved(
        &mut self,
        generation: u64,
        provider: &mimir_provider::registry::ProviderSpec,
        reachable: bool,
    ) {
        if let Some(overlay) = model_dialog(&mut self.state.view.overlay)
            && overlay.update_reachability(generation, provider, reachable)
        {
            self.replace_model_inventory();
            self.state.request_redraw();
        }
    }

    /// Trusted project settings can mask the global map, so the effect is read back.
    pub(super) fn toggle_model_visibility(&mut self, choice: &ModelChoice) {
        let Some(overlay) = model_dialog(&mut self.state.view.overlay) else {
            return;
        };
        let was_hidden = overlay.is_hidden(choice);
        let neighbor = overlay.visible_neighbor(choice);
        let show_hidden = overlay.show_hidden;
        let current = overlay.is_current(choice);
        let default = overlay.is_default(choice);
        if let Err(error) = self
            .config_store
            .config_store()
            .toggle_hidden_model(&choice.provider_id, &choice.model)
        {
            overlay.error(format!("Visibility was not saved: {error}"));
            return;
        }
        let (settings, warnings) = self.config_store.config_store().load_settings_with_project(
            &self.session.config.cwd,
            self.session.config.project_trusted_now(),
        );
        self.session.config.hidden_models = settings.hidden_models;
        let hidden_models = self.session.config.hidden_models.clone();
        let project = self.project_controls_visibility();
        if let Some(overlay) = model_dialog(&mut self.state.view.overlay) {
            overlay.replace_hidden_models(hidden_models, project);
            let hidden = overlay.is_hidden(choice);
            if hidden == was_hidden {
                overlay.info("Saved globally; project visibility is unchanged.");
            } else if hidden {
                if !show_hidden && let Some(neighbor) = neighbor {
                    overlay.highlight_model(neighbor);
                }
                overlay.info(if current {
                    "Hidden from selection. Your current model is unchanged."
                } else if default {
                    "Hidden from selection. Your saved default is unchanged."
                } else {
                    "Hidden from selection."
                });
            } else {
                overlay.info("Visible in selection again.");
            }
        }
        for warning in warnings {
            self.state.add_warning(warning);
        }
    }

    fn start_chatgpt_oauth_request(&mut self, request_id: u64) -> CancellationToken {
        self.cancel_chatgpt_oauth_login();
        let cancellation = self.model_work.token(false);
        self.pending_chatgpt_oauth = Some(ChatGptOAuthRequest {
            request_id,
            cancellation: cancellation.clone(),
        });
        cancellation
    }

    pub(super) fn cancel_chatgpt_oauth_login(&mut self) {
        if let Some(request) = self.pending_chatgpt_oauth.take() {
            request.cancellation.cancel();
        }
    }

    fn clear_chatgpt_oauth_request(&mut self, request_id: u64) {
        if self
            .pending_chatgpt_oauth
            .as_ref()
            .is_some_and(|request| request.request_id == request_id)
        {
            self.pending_chatgpt_oauth = None;
        }
    }

    pub(super) fn begin_chatgpt_device_oauth_login(&mut self) {
        let request_id = self.next_background_request_id();
        if let Some(login) = setup(&mut self.state.view.overlay) {
            login.begin_oauth_device_login(request_id);
        } else {
            return;
        }
        let cancellation = self.start_chatgpt_oauth_request(request_id);
        self.state.request_redraw();
        let sender = self.events.sender();
        let handle = tokio::spawn(async move {
            let client = reqwest::Client::new();
            let result = async {
                let session = crate::oauth::chatgpt::start_device_code_session_with_cancellation(
                    &client,
                    &cancellation,
                )
                .await?;
                let info = session.info.clone();
                sender
                    .send(crate::app::events::Event::App(
                        crate::app::events::AppEvent::ChatGptOAuthDeviceCodeStarted {
                            request_id,
                            info,
                        },
                    ))
                    .map_err(|error| error.to_string())?;
                crate::oauth::chatgpt::poll_device_code_session_with_cancellation(
                    &client,
                    &session,
                    |duration| Box::pin(tokio::time::sleep(duration)),
                    &cancellation,
                )
                .await
            }
            .await;
            let _ = sender.send(crate::app::events::Event::App(
                crate::app::events::AppEvent::ChatGptOAuthFinished { request_id, result },
            ));
        });
        self.model_work.retain(handle);
    }

    pub(super) fn start_chatgpt_browser_oauth_login(&mut self) {
        let request_id = self.next_background_request_id();
        let flow = crate::oauth::chatgpt::create_authorization_flow();
        let authorization_url = flow.url.clone();
        let verifier = flow.verifier.clone();
        let expected_state = Some(flow.state.clone());
        let listener = match crate::oauth::chatgpt::bind_browser_callback_listener() {
            Ok(listener) => listener,
            Err(error) => {
                if let Some(login) = setup(&mut self.state.view.overlay) {
                    login.show_error(error);
                }
                self.state.request_redraw();
                return;
            }
        };
        if let Some(login) = setup(&mut self.state.view.overlay) {
            login.begin_oauth_browser_login(request_id, flow);
        } else {
            return;
        }
        let cancellation = self.start_chatgpt_oauth_request(request_id);
        if let Err(error) = super::open_url::open_url(&authorization_url) {
            self.state
                .add_warning(format!("Could not open the browser: {error}"));
        }
        self.state.request_redraw();
        let sender = self.events.sender();
        let handle = tokio::spawn(async move {
            let client = reqwest::Client::new();
            let result = async {
                let input = crate::oauth::chatgpt::wait_for_browser_callback_on_listener(
                    listener,
                    std::time::Duration::from_mins(15),
                    &cancellation,
                )
                .await?;
                crate::oauth::chatgpt::exchange_browser_authorization_callback_with_cancellation(
                    &client,
                    input,
                    &verifier,
                    expected_state.as_deref(),
                    &cancellation,
                )
                .await
            }
            .await;
            let _ = sender.send(crate::app::events::Event::App(
                crate::app::events::AppEvent::ChatGptOAuthFinished { request_id, result },
            ));
        });
        self.model_work.retain(handle);
    }

    pub(super) fn submit_chatgpt_browser_oauth_login(
        &mut self,
        input: String,
        verifier: String,
        expected_state: Option<String>,
    ) {
        let Some(request_id) = setup(&mut self.state.view.overlay).map(|login| login.request_id)
        else {
            return;
        };
        self.cancel_chatgpt_oauth_login();
        let cancellation = self.start_chatgpt_oauth_request(request_id);
        self.state.request_redraw();
        let sender = self.events.sender();
        let handle = tokio::spawn(async move {
            let client = reqwest::Client::new();
            let result =
                crate::oauth::chatgpt::exchange_browser_authorization_input_with_cancellation(
                    &client,
                    &input,
                    &verifier,
                    expected_state.as_deref(),
                    &cancellation,
                )
                .await;
            let _ = sender.send(crate::app::events::Event::App(
                crate::app::events::AppEvent::ChatGptOAuthFinished { request_id, result },
            ));
        });
        self.model_work.retain(handle);
    }

    pub(super) fn handle_chatgpt_oauth_device_code_started(
        &mut self,
        request_id: u64,
        info: DeviceCodeInfo,
    ) {
        let Some(login) = setup(&mut self.state.view.overlay) else {
            return;
        };
        login.show_oauth_device_code(request_id, info);
        self.state.request_redraw();
    }

    pub(super) fn handle_chatgpt_oauth_finished(
        &mut self,
        request_id: u64,
        result: std::result::Result<ProviderCredential, String>,
    ) {
        let should_handle = setup(&mut self.state.view.overlay).is_some_and(|login| {
            login.request_id == request_id
                && matches!(
                    login.stage,
                    LoginStage::OAuthDeviceCode | LoginStage::OAuthBrowserCode
                )
        });
        if !should_handle {
            return;
        }
        self.clear_chatgpt_oauth_request(request_id);
        match result {
            Ok(credential) => self.complete_chatgpt_oauth_login(credential),
            Err(error) => {
                if let Some(login) = setup(&mut self.state.view.overlay) {
                    login.show_error(error);
                }
            }
        }
        self.state.request_redraw();
    }

    fn complete_chatgpt_oauth_login(&mut self, credential: ProviderCredential) {
        let Some(login) = setup(&mut self.state.view.overlay) else {
            return;
        };
        if let Err(error) = self
            .config_store
            .config_store()
            .save_provider_credential(CHATGPT_PROVIDER_ID, &credential)
        {
            login.show_error(error.to_string());
            return;
        }
        self.provider_credentials
            .insert(CHATGPT_PROVIDER_ID.to_string(), credential.clone());
        let draft = login.provider_draft(credential);
        self.refresh_model_inventory();
        match draft {
            Ok(draft) => self.start_setup_discovery(draft, false),
            Err(error) => {
                if let Some(login) = setup(&mut self.state.view.overlay) {
                    login.show_error(error);
                }
            }
        }
    }

    fn save_staged_custom_provider(&mut self, model: &str) -> std::result::Result<String, String> {
        let login = model_dialog(&mut self.state.view.overlay)
            .and_then(|overlay| overlay.staged_login().cloned())
            .ok_or_else(|| "The custom provider draft is no longer available".to_string())?;
        let provider_id = self.save_custom_provider(&login, Some(model))?;
        if let Some(overlay) = model_dialog(&mut self.state.view.overlay) {
            overlay.clear_staged();
            overlay.focus_provider(&provider_id);
            overlay.highlight_model(model.to_string());
        }
        Ok(provider_id)
    }

    /// The provider ID never changes, so the connection, saved defaults and hidden models keep referring to it.
    fn save_custom_edit(&mut self, login: &LoginOverlay) {
        match self.save_custom_provider(login, None) {
            Ok(provider_id) => {
                if let Some(overlay) = model_dialog(&mut self.state.view.overlay) {
                    overlay.leave_setup();
                    overlay.focus_provider(&provider_id);
                    overlay.info("Provider updated. Choose a model to use the new settings.");
                }
            }
            Err(error) => {
                if let Some(login) = setup(&mut self.state.view.overlay) {
                    login.show_error(error);
                }
            }
        }
    }

    /// The definition commits first, so its failed save changes no key; a blank key keeps the saved one.
    fn save_custom_provider(
        &mut self,
        login: &LoginOverlay,
        default_model: Option<&str>,
    ) -> std::result::Result<String, String> {
        let provider = login
            .pending_connection()
            .ok_or_else(|| "The custom provider draft was not validated".to_string())?
            .provider();
        let mut models = login.models.clone();
        models.sort_by(|left, right| left.id.cmp(&right.id));
        models.dedup_by(|left, right| left.id == right.id);
        let store = self.config_store.config_store();
        store
            .save_custom_provider(
                &provider.id,
                &provider.name,
                &provider.base_url,
                provider.auth,
                default_model,
                &models,
            )
            .map_err(|error| format!("Could not finish saving provider: {error}"))?;
        let key = login.custom_api_key().map(|api_key| {
            store
                .save_provider_api_key(&provider.id, &api_key)
                .map(|()| api_key)
        });
        if let Some(Ok(api_key)) = &key {
            self.provider_credentials.insert(
                provider.id.clone(),
                ProviderCredential::api_key(api_key.clone()),
            );
        }
        self.reload_saved_connection_settings();
        self.replace_model_inventory();
        match key {
            Some(Err(error)) => Err(format!("Provider saved, but its key was not: {error}")),
            _ => Ok(provider.id.clone()),
        }
    }
}

pub(super) async fn refresh_connection_credentials(
    store: &crate::config::ConfigStore,
    provider_id: &str,
    credentials: &mut std::collections::HashMap<String, ProviderCredential>,
) -> Result<(), String> {
    if provider_id != CHATGPT_PROVIDER_ID {
        return Ok(());
    }
    let Some(ProviderCredential::OAuth(oauth)) = credentials.get(provider_id) else {
        return Ok(());
    };
    if oauth.expires() > now_unix_millis().saturating_add(OAUTH_REFRESH_SKEW_MILLIS) {
        return Ok(());
    }
    let refreshed =
        crate::oauth::chatgpt::refresh_token(&reqwest::Client::new(), oauth.refresh()).await?;
    store
        .save_provider_credential(provider_id, &refreshed)
        .map_err(|error| error.to_string())?;
    credentials.insert(provider_id.into(), refreshed);
    Ok(())
}
