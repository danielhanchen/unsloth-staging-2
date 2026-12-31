// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::sync::{Arc, Mutex};

use tokio_util::sync::CancellationToken;

use super::SessionController;
use crate::runtime::config::ConfigurationError;
use crate::runtime::session_registry::SessionOpening;
use crate::runtime::{
    RuntimeHost, SessionHost, SessionHostOpen, SessionOpenError, config::SessionConfiguration,
};
use color_eyre::eyre::{Report, eyre};

impl SessionController {
    pub(super) fn check_launch_defaults(
        &self,
        trusted: bool,
        summary: &crate::session::SummaryDefault,
    ) -> Result<(), String> {
        let settings = self.configuration().settings;
        if settings.project_trusted_now() != trusted {
            return Err("requested project trust conflicts with the live session".into());
        }
        if *summary != crate::session::SummaryDefault::Inherit
            && settings.summary_default != *summary
        {
            return Err("requested summary default conflicts with the live session".into());
        }
        Ok(())
    }
}

impl RuntimeHost {
    #[expect(
        clippy::too_many_lines,
        reason = "opening keeps history restore, model resolution and attachment ownership in one ordered lifecycle"
    )]
    pub(crate) async fn open_controller(
        &self,
        mut request: SessionHostOpen,
        restore: bool,
    ) -> Result<
        (
            Arc<crate::runtime::session_registry::SessionAttachment>,
            Vec<String>,
        ),
        ConfigurationError,
    > {
        if restore && let Some(attachment) = self.sessions.get(&request.session_config.id) {
            attachment
                .controller
                .check_launch_defaults(
                    request.session_config.project_trusted,
                    &request.session_config.summary_default,
                )
                .map_err(ConfigurationError::InvalidSelection)?;
            return Ok((attachment, Vec::new()));
        }
        let opening = self
            .sessions
            .reserve(&request.session_config.id)
            .map_err(ConfigurationError::InvalidState)?;
        let lease = lease(&request.session_config)?;
        let runtime = self.clone();
        // A cancelled caller must not drop a partially composed plugin Context.
        tokio::spawn(async move {
            let memory = Arc::new(mimir_memory::JsonlSessionStore::with_cwd(
                &request.session_config.dir,
                &request.session_config.cwd,
            ));
            let (projection, restored_selection, _selection_registrations) = if restore {
                let projection = memory
                    .resume_session(&request.session_config.id)
                    .await
                    .map_err(|error| ConfigurationError::from(Report::new(error)))?;
                let mut registrations = Vec::new();
                let mut local_unavailable = None;
                if projection.branch_state.as_ref().is_some_and(|branch| {
                    branch.provider == crate::runtime::studio_local::PROVIDER
                }) {
                    match runtime.prepare_studio_selection(&mut request.session_config).await {
                        Ok(prepared) => registrations = prepared,
                        Err(error) => {
                            request.session_config.custom_providers.remove(crate::runtime::studio_local::PROVIDER);
                            local_unavailable = Some(format!("{error} Refresh models, then retry the saved Studio local selection."));
                        }
                    }
                }
                let mut selected = request
                    .restore_selection(&projection, &runtime)
                    .map_err(ConfigurationError::InvalidSelection)?;
                if let Some(reason) = local_unavailable {
                    selected.unavailable = Some(reason);
                    request.connection = None;
                    request.resolve_default = false;
                }
                (Some(projection), Some(selected), registrations)
            } else {
                (None, None, Vec::new())
            };
            // Headless sessions, including ones plugins open, reload explicitly.
            let watch_plugins = request.frontend != crate::runtime::SessionFrontend::Headless;
            let (mut host, warnings) = match runtime.open_session(request, Some(memory)).await {
                Ok(opened) => opened,
                Err(SessionOpenError::Rejected(error)) => return Err(error.into()),
                Err(SessionOpenError::Composed { host, error }) => {
                    let controller = controller(&runtime, *host, lease);
                    return Err(abandon(opening, controller, error.into()).await);
                }
            };
            if let Some(saved) = projection
                .as_ref()
                .and_then(|projection| projection.branch_state.as_ref())
                && match host.connected_provider.as_ref() {
                    Some(connection) => {
                        connection.provider_id() != saved.provider
                            || connection.model() != saved.model
                    }
                    None => restored_selection
                        .as_ref()
                        .is_none_or(|selected| selected.unavailable.is_none()),
                }
            {
                // Never publish a different connected model for an unavailable saved selection.
                let controller = controller(&runtime, host, lease);
                return Err(abandon(
                    opening,
                    controller,
                    ConfigurationError::InvalidSelection(
                        "saved model unavailable: exact saved provider/model did not connect"
                            .into(),
                    ),
                )
                .await);
            }
            let initialized = initialize_session(&mut host, projection.as_deref()).await;
            // The frontend reads its own cut; do not retain another history copy.
            drop(projection);
            let controller = controller(&runtime, host, lease);
            if let Some(mut selected) = restored_selection {
                selected.settings = controller.configuration().settings;
                selected.providers = crate::runtime::config::provider_choices(&selected.settings);
                *controller
                    .config
                    .lock()
                    .expect("session config mutex poisoned") = selected;
            }
            if let Err(error) = initialized {
                return Err(abandon(opening, controller, error).await);
            }
            if watch_plugins {
                controller.watch_plugin_catalog();
            }
            let initialized = async {
                controller.persist_goal_changes().await?;
                controller.seed_view_children().await;
                // Fix the initial target before any attachment/request is exposed.
                let _commit = controller.observation_broker.projection_commit().await;
                let target = controller
                    .memory
                    .active_leaf_target(&controller.session_id)
                    .await
                    .map_err(|error| format!("failed to read active branch: {error}"))?;
                controller.updates.checkpoint(target);
                Ok::<_, String>(())
            }
            .await;
            if let Err(error) = initialized {
                return Err(
                    abandon(opening, controller, ConfigurationError::from(eyre!(error))).await,
                );
            }
            Ok((opening.attach(controller), warnings))
        })
        .await
        .map_err(|error| ConfigurationError::from(Report::new(error)))?
    }
}

async fn initialize_session(
    host: &mut SessionHost,
    projection: Option<&mimir_memory::SessionProjectionSnapshot>,
) -> Result<(), ConfigurationError> {
    if let Some(projection) = projection {
        if let Some(agent) = host.session().agent() {
            agent.restore_session_projection(projection);
        }
        host.session_mut()
            .restore_goal_projection(projection.goal.clone());
        return Ok(());
    }
    let id = &host.config().id;
    let entries = SessionConfiguration::from_host(host, host.mode)
        .effective()
        .persistence_entries();
    let persisted = async {
        host.memory().checkpoint(id, &[], &[]).await?;
        host.memory()
            .append_entries(id, mimir_memory::SessionAppendParent::Active, &entries)
            .await?;
        Ok::<_, mimir_types::MimirError>(())
    }
    .await;
    if persisted.is_err()
        && let Err(error) = host.memory().delete_session(id).await
    {
        tracing::warn!(%error, "failed to remove partial session creation");
    }
    persisted.map_err(|error| ConfigurationError::from(Report::new(error)))
}

fn controller(
    runtime: &RuntimeHost,
    host: SessionHost,
    lease: mimir_memory::SessionLease,
) -> Arc<SessionController> {
    let controller = Arc::new(SessionController::new(
        runtime.clone(),
        host,
        Arc::new(Mutex::new(CancellationToken::new())),
    ));
    controller.hold_lease(lease);
    controller
}

async fn abandon(
    opening: SessionOpening,
    controller: Arc<SessionController>,
    error: ConfigurationError,
) -> ConfigurationError {
    match opening.abandon(controller).await {
        Ok(()) => error,
        Err(cleanup) => {
            ConfigurationError::from(eyre!("{error}; session cleanup also failed: {cleanup}"))
        }
    }
}

/// Take the cross-process lease before reading or creating the journal.
fn lease(
    config: &crate::session::SessionConfig,
) -> Result<mimir_memory::SessionLease, ConfigurationError> {
    mimir_memory::SessionLease::try_acquire(&config.dir, &config.id)
        .map_err(|error| ConfigurationError::from(Report::new(error)))?
        .ok_or_else(|| {
            ConfigurationError::InvalidState(
                "this conversation is open in another Mimir process; close it there first".into(),
            )
        })
}

impl SessionHostOpen {
    fn restore_selection(
        &mut self,
        projection: &mimir_memory::SessionProjectionSnapshot,
        runtime: &RuntimeHost,
    ) -> Result<SessionConfiguration, String> {
        let mut selected = SessionConfiguration {
            unavailable: None,
            providers: crate::runtime::config::provider_choices(&self.session_config),
            settings: self.session_config.clone(),
            selected: crate::runtime::config::EffectiveConfig {
                preserve_thinking: None,
                mode: self.mode,
                provider: self
                    .connection
                    .as_ref()
                    .map(|connection| connection.provider_id().to_string()),
                model: self
                    .connection
                    .as_ref()
                    .map(|connection| connection.model().to_string()),
                reasoning: self.session_config.thinking_effort,
            },
        };
        selected.restore_projection(projection)?;
        self.mode = selected.selected.mode;
        self.session_config.thinking_effort = selected.selected.reasoning;
        selected
            .selected
            .apply_model_preferences(&mut self.session_config);
        if let (Some(provider), Some(model)) =
            (&selected.selected.provider, &selected.selected.model)
        {
            self.session_config.default_provider = Some(provider.clone());
            self.session_config.default_model = Some(model.clone());
            // Never fall back to the current default, even when credentials disappeared.
            let (credentials, _) = runtime.config_store().load_auth();
            match crate::llm::connection::connection_for_saved_model(
                provider,
                model,
                &self.session_config,
                &credentials,
            ) {
                Ok(connection) if selected.unavailable.is_none() => {
                    self.connection = Some(connection);
                }
                _ => {
                    self.connection = None;
                    selected.unavailable = Some("Saved model is unavailable or cannot be configured. Refresh models, then retry or select a replacement.".into());
                }
            }
            self.resolve_default = false;
        }
        Ok(selected)
    }
}
