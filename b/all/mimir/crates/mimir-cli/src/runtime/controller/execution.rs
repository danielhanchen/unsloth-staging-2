// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#[cfg(test)]
mod studio_tests;
use super::SessionController;
use crate::llm::connection::{LocalServer, ask_local_server};
use crate::runtime::config::{ConfigurationError, SessionConfiguration};
use mimir_agent::SessionMode;
use std::{sync::Arc, time::Duration};
use tokio_util::sync::CancellationToken;

/// Dropping this releases only selection serialization; `RuntimeHost` keeps request protection.
pub(super) struct ExecutionBoundary<'a> {
    pub(super) configuration: SessionConfiguration,
    _admission: crate::runtime::activity::OperationGuard<'a>,
}

/// How long a turn waits for a server that says it is loading its model.
const LOADING_LIMIT: Duration = Duration::from_mins(30);
const LOADING_POLL: Duration = Duration::from_secs(1);
const CLEANUP_RETRY: Duration = Duration::from_secs(1);
const CLEANUP_RETRY_LIMIT: Duration = Duration::from_secs(30);

impl SessionController {
    /// Waits while a local server loads its model, and reads the context window
    /// of a server that was not ready when the session opened. A server is not
    /// asked again once the window is known.
    pub(super) async fn wait_for_local_server(
        &self,
        token: &CancellationToken,
        remaining: Option<Duration>,
    ) {
        if self.context_window() != 0 {
            return;
        }
        let configuration = self.configuration();
        let selected = &configuration.selected;
        let Some((provider, model)) = selected.provider.clone().zip(selected.model.clone()) else {
            return;
        };
        let (credentials, _) = self.runtime.config_store().load_auth();
        let deadline =
            tokio::time::Instant::now() + remaining.unwrap_or(LOADING_LIMIT).min(LOADING_LIMIT);
        let mut told = false;
        loop {
            let asked = tokio::select! {
                biased;
                () = token.cancelled() => return,
                asked = ask_local_server(&configuration.settings, &credentials, &provider, &model) => asked,
            };
            match asked {
                LocalServer::Loading if tokio::time::Instant::now() < deadline => {
                    if !told {
                        told = true;
                        self.tell_loading();
                    }
                }
                LocalServer::Ready { window } => {
                    if window.is_some() {
                        self.refresh_capabilities();
                    }
                    return;
                }
                LocalServer::Loading | LocalServer::Silent => return,
            }
            tokio::select! {
                biased;
                () = token.cancelled() => return,
                () = tokio::time::sleep(LOADING_POLL) => {}
            }
        }
    }

    fn tell_loading(&self) {
        let message =
            "The server is still loading its model. The message is sent as soon as it is ready.";
        if self.frontend == crate::runtime::SessionFrontend::Tui {
            self.display(message);
        } else {
            eprintln!("{message}");
        }
    }

    /// Sole native model execution boundary, shared by direct and dequeued requests.
    /// A configure call linearizes either before this boundary (this request) or
    /// after native start (the next request). Command dispatch happens before it.
    pub(super) async fn prepare_execution(
        &self,
        token: &CancellationToken,
        command_mode: Option<SessionMode>,
    ) -> Result<ExecutionBoundary<'_>, ConfigurationError> {
        let admission = self.host_operation.lock().await;
        self.prepare_execution_locked(admission, token, command_mode)
            .await
    }

    async fn prepare_execution_locked<'a>(
        &'a self,
        admission: crate::runtime::activity::OperationGuard<'a>,
        token: &CancellationToken,
        command_mode: Option<SessionMode>,
    ) -> Result<ExecutionBoundary<'a>, ConfigurationError> {
        {
            let lifecycle = self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            if lifecycle.protection_cleanup_pending || lifecycle.execution_preparation.is_some() {
                return Err(ConfigurationError::InvalidState("The local model is not ready or is still being released. Select it again to retry.".into()));
            }
        }
        if let Some(reason) = self.configuration().unavailable {
            return Err(ConfigurationError::InvalidSelection(reason));
        }
        let mut configuration = self
            .resolve_execution_configuration(token, command_mode)
            .await?;
        if configuration.selected.provider.as_deref()
            == Some(crate::runtime::host::studio_local::PROVIDER)
        {
            self.prepare_local_execution(&configuration, token).await?;
            configuration = self
                .refresh_local_configuration(configuration, token)
                .await?;
        }
        Ok(ExecutionBoundary {
            configuration,
            _admission: admission,
        })
    }

    async fn refresh_local_configuration(
        &self,
        mut configuration: SessionConfiguration,
        token: &CancellationToken,
    ) -> Result<SessionConfiguration, ConfigurationError> {
        let previous = configuration.effective();
        let api_model = configuration
            .current_model()
            .map(|model| model.api_model.clone());
        let mut settings = configuration.settings.clone();
        // Acquisition protects the loaded model while its effective capabilities replace pre-load inventory metadata.
        tokio::select! {
            biased;
            () = token.cancelled() => return Err(ConfigurationError::InvalidState(
                "Request cancelled before Studio model configuration.".into(),
            )),
            result = self.runtime.refresh_studio_catalog(&mut settings) => {
                result.map_err(ConfigurationError::InvalidState)?;
            }
        }
        configuration
            .apply(&crate::runtime::config::SessionConfigChange {
                settings: Some(settings),
                ..Default::default()
            })
            .map_err(ConfigurationError::InvalidSelection)?;
        if configuration.current_model().map(|model| &model.api_model) != api_model.as_ref() {
            return Err(ConfigurationError::InvalidSelection(
                "Studio's model identity changed during loading. Select it again.".into(),
            ));
        }
        self.update_host(
            &configuration,
            configuration.effective() != previous,
            Some(token),
            false,
        )
        .await?;
        let configuration = self.configuration();
        if let Some(preparation) = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .execution_preparation
            .as_mut()
        {
            preparation.configuration = super::plugin::configuration(&configuration);
        }
        Ok(configuration)
    }

    /// Any switch to or from local inference uses the same serialized boundary as coding turns.
    pub(super) async fn prepare_summary_execution(
        &self,
        token: &CancellationToken,
    ) -> Result<Option<ExecutionBoundary<'_>>, ConfigurationError> {
        let admission = self.host_operation.lock().await;
        if let Some(reason) = self.configuration().unavailable {
            return Err(ConfigurationError::InvalidSelection(reason));
        }
        let local = self.configuration().selected.provider.as_deref()
            == Some(crate::runtime::studio_local::PROVIDER)
            || self.has_local_protection()
            || self.host.lock().await.as_ref().is_some_and(|host| {
                host.connected_provider.as_ref().is_some_and(|provider| {
                    provider.provider_id() == crate::runtime::studio_local::PROVIDER
                })
            });
        if local {
            self.prepare_execution_locked(admission, token, None)
                .await
                .map(Some)
        } else {
            Ok(None)
        }
    }

    pub(super) fn commit_summary_execution(&self, execution: &ExecutionBoundary<'_>) {
        let mut lifecycle = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned");
        lifecycle.running_configuration = Some(execution.configuration.clone());
        lifecycle.execution_preparation = None;
        drop(lifecycle);
        self.publish_update(super::SessionUpdate::State);
    }

    /// The caller must serialize selection.
    async fn prepare_local_execution(
        &self,
        configuration: &SessionConfiguration,
        token: &CancellationToken,
    ) -> Result<(), ConfigurationError> {
        use mimir_plugin::session_control::{ExecutionPreparation, ExecutionPreparationPhase};
        let model = configuration.selected.model.as_deref().ok_or_else(|| {
            ConfigurationError::InvalidSelection("Studio local model is not selected.".into())
        })?;
        let api_model = configuration
            .providers
            .iter()
            .find(|provider| provider.id == crate::runtime::host::studio_local::PROVIDER)
            .and_then(|provider| provider.models.iter().find(|choice| choice.id == model))
            .map(|choice| choice.api_model.clone())
            .ok_or_else(|| {
                ConfigurationError::InvalidSelection("Studio local model is unavailable.".into())
            })?;
        let request = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .active_request
            .clone()
            .ok_or_else(|| {
                ConfigurationError::InvalidState(
                    "Studio local admission requires an active native request.".into(),
                )
            })?;
        if token.is_cancelled() {
            return Err(ConfigurationError::InvalidState(
                "Request cancelled before Studio local admission.".into(),
            ));
        }
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .execution_preparation = Some(ExecutionPreparation {
            request_id: request.clone(),
            configuration: super::plugin::configuration(configuration),
            phase: ExecutionPreparationPhase::Loading,
            error_code: None,
            message: None,
            retryable: false,
        });
        self.publish_update(super::SessionUpdate::State);
        let loading = async {
            match self.runtime.studio() {
                Some(studio) => {
                    studio
                        .acquire(&self.session_id, &request, model, &api_model)
                        .await
                }
                _ => Err("Studio local models are not available here.".into()),
            }
        };
        let result = tokio::select! {
            biased;
            () = token.cancelled() => None,
            result = tokio::time::timeout(LOADING_LIMIT, loading) => Some(result.unwrap_or_else(|_| {
                Err("The model is still loading after 30 minutes. Send the message again when it is ready.".into())
            })),
        };
        let mut lifecycle = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned");
        let Some(result) = result else {
            // Others may be waiting for this load, so Studio finishes it and lets go of the model.
            lifecycle.execution_preparation = None;
            return Err(ConfigurationError::InvalidState(
                "Request cancelled while its local model was loading.".into(),
            ));
        };
        if let Err(error) = result {
            let preparation = lifecycle
                .execution_preparation
                .as_mut()
                .expect("preparation retained");
            let busy = error.busy;
            preparation.phase = if busy {
                ExecutionPreparationPhase::Busy
            } else {
                ExecutionPreparationPhase::Failed
            };
            preparation.error_code = Some(
                if busy {
                    "local_model_busy"
                } else {
                    "local_model_unavailable"
                }
                .into(),
            );
            preparation.message = Some(error.message.clone());
            preparation.retryable = true;
            drop(lifecycle);
            self.publish_update(super::SessionUpdate::State);
            return Err(ConfigurationError::InvalidState(error.message));
        }
        // Keep the preparation snapshot until native start commits `running_configuration`.
        drop(lifecycle);
        self.publish_update(super::SessionUpdate::State);
        Ok(())
    }

    pub(super) fn has_local_protection(&self) -> bool {
        self.runtime
            .studio()
            .is_some_and(|studio| studio.protection(&self.session_id).is_some())
    }

    /// Failure retains protection and prevents native successors from starting.
    pub(super) async fn finish_local_protection(
        &self,
        expected_request: Option<&str>,
    ) -> Result<(), String> {
        use mimir_plugin::session_control::{ExecutionPreparation, ExecutionPreparationPhase};
        let Some(studio) = self.runtime.studio() else {
            return Ok(());
        };
        let Some(operation) = studio.protection(&self.session_id) else {
            return Ok(());
        };
        if expected_request.is_some_and(|request| request != operation.request_id) {
            return Err("The local model is still being released from an earlier request. Select it again to retry.".into());
        }
        studio.close_inference_admission(&self.session_id);
        let current = self.configuration();
        let previous = {
            let mut lifecycle = self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            let previous = lifecycle
                .execution_preparation
                .clone()
                .filter(|preparation| {
                    matches!(
                        preparation.phase,
                        ExecutionPreparationPhase::Busy | ExecutionPreparationPhase::Failed
                    )
                });
            let configuration = lifecycle.execution_preparation.as_ref().map_or_else(
                || {
                    super::plugin::configuration(
                        lifecycle.running_configuration.as_ref().unwrap_or(&current),
                    )
                },
                |preparation| preparation.configuration.clone(),
            );
            let pending = ExecutionPreparation {
                request_id: operation.request_id.clone(),
                configuration,
                phase: ExecutionPreparationPhase::CleanupPending,
                error_code: None,
                message: Some("Finishing the request and releasing the local model.".into()),
                retryable: false,
            };
            lifecycle.protection_cleanup_pending = true;
            lifecycle.execution_preparation = Some(pending);
            previous
        };
        self.publish_update(super::SessionUpdate::State);
        let result = async {
            let children = self.subagents();
            let _children = children.settle_protected_request().await.map_err(|_| {
                "Background agents did not stop in time, so the local model is still in use. Try again in a moment.".to_string()
            })?;
            let mut locked = self.host.lock().await;
            if let Some(host) = locked.as_mut() {
                host.settle_local_request_producers().await?;
            }
            drop(locked);
            self.observation_broker.drain().await;
            studio.release(&self.session_id).await
        }
        .await;
        let mut lifecycle = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned");
        match &result {
            Ok(()) => {
                lifecycle.protection_cleanup_pending = false;
                lifecycle.execution_preparation = previous;
            }
            Err(error) => {
                if let Some(preparation) = lifecycle.execution_preparation.as_mut() {
                    preparation.error_code = Some("local_model_cleanup_pending".into());
                    preparation.message = Some(error.clone());
                    preparation.retryable = true;
                }
            }
        }
        drop(lifecycle);
        self.publish_update(super::SessionUpdate::State);
        result
    }

    /// Studio may be too busy to answer the release. Without another try the chat stays locked.
    pub(super) fn retry_local_cleanup(self: &Arc<Self>, request: &str) {
        let Some(operation) = self
            .runtime
            .studio()
            .and_then(|studio| studio.protection(&self.session_id))
            .filter(|operation| operation.request_id == request)
        else {
            return;
        };
        let controller = Arc::downgrade(self);
        tokio::spawn(async move {
            let mut pause = CLEANUP_RETRY;
            loop {
                tokio::time::sleep(pause).await;
                pause = (pause * 2).min(CLEANUP_RETRY_LIMIT);
                let Some(controller) = controller.upgrade() else {
                    return;
                };
                let _serialized = controller.host_operation.lock().await;
                let held = controller
                    .runtime
                    .studio()
                    .and_then(|studio| studio.protection(&controller.session_id));
                if held.is_none_or(|held| held.operation_id != operation.operation_id) {
                    return;
                }
                let busy = controller
                    .lifecycle
                    .lock()
                    .expect("session lifecycle mutex poisoned")
                    .active_request
                    .is_some();
                if !busy && controller.finish_local_protection(None).await.is_ok() {
                    return;
                }
            }
        });
    }

    /// Never prepares or starts a local model.
    pub(super) async fn refresh_command_configuration(
        &self,
        token: &CancellationToken,
    ) -> Result<(), ConfigurationError> {
        let _admission = self.host_operation.lock().await;
        if self.configuration().unavailable.is_some() {
            // Commands remain available without recovering a model.
            return Ok(());
        }
        let settings_changed = {
            let pending = self
                .config_pending
                .lock()
                .expect("Session pending config mutex poisoned");
            let current = self.config.lock().expect("Session config mutex poisoned");
            pending
                .as_ref()
                .is_some_and(|next| next.settings != current.settings)
        };
        if settings_changed
            || self
                .capabilities_dirty
                .load(std::sync::atomic::Ordering::Acquire)
        {
            self.resolve_execution_configuration(token, None).await?;
        }
        Ok(())
    }

    // Caller must hold `host_operation`.
    async fn resolve_execution_configuration(
        &self,
        token: &CancellationToken,
        command_mode: Option<SessionMode>,
    ) -> Result<SessionConfiguration, ConfigurationError> {
        self.ensure_rebuild_allowed(Some(token))
            .map_err(ConfigurationError::InvalidState)?;
        let pending = self
            .config_pending
            .lock()
            .expect("Session pending config mutex poisoned")
            .clone();
        let execution_stale = self.execution_models_are_stale().await;
        let refresh = self
            .capabilities_dirty
            .swap(false, std::sync::atomic::Ordering::AcqRel)
            || execution_stale;
        let mut selected = pending.clone().unwrap_or_else(|| self.configuration());
        let mode_changed = command_mode.is_some_and(|mode| mode != selected.selected.mode);
        if let Some(mode) = command_mode {
            selected.selected.mode = mode;
        }
        if pending.is_some() || refresh || mode_changed {
            // Save the intent on the branch that executes it: navigation may have moved since a busy configure wrote it.
            if let Err(error) = self
                .update_host(
                    &selected,
                    pending.is_some() || mode_changed,
                    Some(token),
                    refresh,
                )
                .await
            {
                if refresh {
                    self.refresh_capabilities();
                }
                if matches!(&error, ConfigurationError::Setup(_)) {
                    tracing::warn!(target: "mimir_cli", "selected model cannot be configured: {error:#}");
                    selected.unavailable = Some(
                        "Selected model cannot be configured. Retry it or select a replacement."
                            .into(),
                    );
                    *self
                        .config_pending
                        .lock()
                        .expect("session pending config mutex poisoned") = Some(selected);
                    self.publish_update(super::SessionUpdate::State);
                }
                return Err(error);
            }
            *self
                .config_pending
                .lock()
                .expect("Session pending config mutex poisoned") = None;
        }
        Ok(self.configuration())
    }
}
