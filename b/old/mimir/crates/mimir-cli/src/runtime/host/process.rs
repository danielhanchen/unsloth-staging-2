// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{
    Arc, ConfigStore, PluginRuntime, Result, RuntimeHost, SessionHost, SessionHostOpen,
    SessionHostShutdownOutcome, SessionOpenError, eyre,
};

mod resources;

pub(super) struct RuntimePlugins {
    context: mimir_runtime::Context,
    foundation: Arc<mimir_plugin::FoundationHost>,
    loader: super::plugin_reconcile::PluginLoader,
    resources: Option<resources::ResourceLog>,
}

impl std::fmt::Debug for RuntimePlugins {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RuntimePlugins")
            .field("plugins", &self.loader.display_names().len())
            .finish_non_exhaustive()
    }
}

impl RuntimeHost {
    pub(crate) fn from_env(
        frontend: super::SessionFrontend,
        studio_local: Option<super::studio_local::StudioLocal>,
    ) -> Self {
        // Host policy is captured once, independently of any project or shell environment.
        let mut required = std::env::var_os("MIMIR_REQUIRED_SESSION_PLUGINS")
            .map(|value| {
                value
                    .to_string_lossy()
                    .split(',')
                    .map(str::trim)
                    .filter(|id| !id.is_empty())
                    .map(str::to_owned)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        required.sort();
        required.dedup();
        Self {
            required_session_plugins: required.into(),
            studio_local,
            ..Self::new(ConfigStore::from_env(), frontend)
        }
    }

    pub(crate) fn new(config_store: ConfigStore, frontend: super::SessionFrontend) -> Self {
        let cache_dir =
            std::path::absolute(config_store.agent_dir().join("cache").join("wasmtime")).ok();
        let plugin_runtime = PluginRuntime::new(cache_dir.as_deref())
            .map(Arc::new)
            .map_err(Arc::<str>::from);
        Self {
            session_discovery: Arc::new(mimir_memory::SessionDiscovery::new(
                mimir_memory::sessions_root(),
            )),
            config_store: Arc::new(config_store),
            frontend,
            sessions: Arc::new(crate::runtime::session_registry::LiveSessions::default()),

            required_session_plugins: Arc::default(),
            studio_local: None,
            model_catalog: mimir_provider::catalog::ModelProviderCatalog::new(),
            agent_profiles: mimir_agent::profiles::AgentProfileCatalog::new(),
            commands: crate::commands::HumanCommandRegistry::new(),
            process_plugins: Arc::new(tokio::sync::Mutex::new(None)),

            plugin_operation: Arc::new(tokio::sync::Mutex::new(())),
            process_plugin_names: Arc::new(std::sync::RwLock::new(Vec::new())),

            plugin_runtime,
        }
    }

    /// The plugin owns framing and EOF; main always awaits the ordinary runtime shutdown path.
    pub(crate) async fn run_frontend(&self, id: &str) -> Result<()> {
        let cwd = std::env::current_dir()?;
        let interrupt = tokio::signal::ctrl_c();
        tokio::pin!(interrupt);
        let starting = self.start_plugins_with_frontend(&cwd, Some(id));
        tokio::pin!(starting);
        let warnings = tokio::select! {
            biased;
            signal = &mut interrupt => { signal?; return Ok(()); }
            result = &mut starting => result?,
        };
        for warning in warnings {
            eprintln!("Plugin warning: {warning}");
        }
        let component = self
            .process_plugins
            .lock()
            .await
            .as_ref()
            .ok_or_else(|| eyre!("runtime plugins not started"))?
            .loader
            .frontend()
            .map_err(color_eyre::eyre::Error::msg)?;
        let cancel = tokio_util::sync::CancellationToken::new();
        let run = component.run_frontend(cancel.clone());
        tokio::pin!(run);
        tokio::select! {
            biased;
            signal = &mut interrupt => { signal?; cancel.cancel(); let _ = run.await; Ok(()) }
            result = &mut run => result.map_err(color_eyre::eyre::Error::msg),
        }
    }

    pub(crate) async fn start_plugins(&self, cwd: &std::path::Path) -> Result<Vec<String>> {
        self.start_plugins_with_frontend(cwd, None).await
    }

    #[expect(
        clippy::too_many_lines,
        reason = "plugin startup keeps loading, frontend selection and failure cleanup in one ordered lifecycle"
    )]
    async fn start_plugins_with_frontend(
        &self,
        cwd: &std::path::Path,
        selected: Option<&str>,
    ) -> Result<Vec<String>> {
        let _operation = self.plugin_operation.lock().await;
        let mut state = self.process_plugins.lock().await;
        if state.is_some() {
            return Err(eyre!("runtime plugins are already started"));
        }
        let frontend = self.frontend;
        let selection = super::select_plugins(
            self.config_store(),
            cwd,
            false,
            frontend,
            mimir_plugin::PluginLifetime::Runtime,
        );
        let launch = selected
            .map(|id| super::plugin_reconcile::FrontendLaunch::new(id, &selection))
            .transpose()?;
        let mut warnings = Vec::new();
        if let Ok(runtime) = &self.plugin_runtime
            && let Some(warning) = runtime.cache_warning()
        {
            warnings.push(warning.to_string());
        }
        // Publish ownership before mounting: cancelled startup still has a Context to drain during shutdown.
        let foundation = Arc::new(
            mimir_plugin::FoundationHost::for_runtime(
                self.config_store.agent_dir().join("plugin-state"),
                frontend,
                cwd,
            )
            .with_log_directory(crate::runtime::plugin_log_directory(
                self.config_store.agent_dir(),
            )),
        );
        let plugins = state.insert(RuntimePlugins {
            context: mimir_runtime::Context::new(),
            foundation: Arc::clone(&foundation),
            loader: super::plugin_reconcile::PluginLoader::reporting_to(
                crate::runtime::notices::plugin_status_sink(Arc::downgrade(&self.sessions), None),
            ),
            resources: resources::ResourceLog::start(self.plugin_runtime.as_ref().ok().cloned()),
        });
        if let Some(launch) = launch {
            plugins.loader.select_frontend(launch);
        }
        plugins.context.mount(foundation.clone()).await?;

        plugins
            .context
            .mount(Arc::new(super::attachments::ServiceAttachment::new(
                mimir_plugin::PROVIDER_CATALOG_SERVICE,
                super::model::provider_catalog_service(self.model_catalog.clone()),
            )))
            .await?;
        plugins
            .context
            .mount(Arc::new(super::attachments::ServiceAttachment::new(
                mimir_plugin::HUMAN_COMMANDS_SERVICE,
                crate::commands::guest_service(
                    self.commands.clone(),
                    Arc::downgrade(&self.sessions),
                ),
            )))
            .await?;
        plugins
            .context
            .mount(Arc::new(super::attachments::ServiceAttachment::new(
                mimir_plugin::session_control::SESSION_CONTROL_SERVICE,
                mimir_plugin::session_control::SessionControlService(Arc::new(self.clone())),
            )))
            .await?;
        // Sessions inherit profiles from the process catalog when they open; runs and interception exist only in sessions.
        let contribute_profile =
            super::agent_adapter::guest_agent_profile_contribution(self.agent_profiles.clone());
        plugins
            .context
            .mount(Arc::new(super::attachments::ServiceAttachment::new(
                mimir_plugin::AGENT_RUNTIME_SERVICE,
                mimir_plugin::AgentRuntimeService::new(
                    contribute_profile,
                    |_, _| Err("agent runs are only available inside sessions".to_string()),
                    || Err("agent capacity is only available inside sessions".to_string()),
                    mimir_plugin::SessionObservationService::new(|_, _, _| {
                        Err("session observations are only available inside sessions".to_string())
                    }),
                    mimir_plugin::AgentInterceptionService::new(|_, _, _, _, _, _, _| {
                        Err("agent interception is only available inside sessions".to_string())
                    }),
                ),
            )))
            .await?;
        // Reconciliation reports the selection diagnostics with its own.
        warnings.extend(
            plugins
                .loader
                .reconcile(self, &plugins.context, &foundation, &selection, frontend)
                .await
                .diagnostics,
        );
        *self
            .process_plugin_names
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = plugins.loader.display_names();
        Ok(warnings)
    }

    pub(crate) async fn begin_plugin_operation(&self) -> tokio::sync::MutexGuard<'_, ()> {
        self.plugin_operation.lock().await
    }

    pub(crate) async fn reconcile_plugins_locked(
        &self,
        host: &mut SessionHost,
    ) -> super::plugin_reconcile::ReconcileOutcome {
        let mut outcome = super::plugin_reconcile::ReconcileOutcome::default();
        let mut process = self.process_plugins.lock().await;
        if let Some(process) = process.as_mut() {
            let selection = super::select_plugins(
                self.config_store(),
                &host.session_config.cwd,
                false,
                self.frontend,
                mimir_plugin::PluginLifetime::Runtime,
            );
            outcome.merge(
                process
                    .loader
                    .reconcile(
                        self,
                        &process.context,
                        process.foundation.as_ref(),
                        &selection,
                        self.frontend,
                    )
                    .await,
            );
            *self
                .process_plugin_names
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner) =
                process.loader.display_names();
        } else {
            outcome.failed = true;
            outcome
                .diagnostics
                .push("runtime plugins are not started".into());
        }
        drop(process);
        match host.reconcile_plugins(self).await {
            Ok(session) => outcome.merge(session),
            Err(error) => {
                outcome.failed = true;
                outcome.diagnostics.push(error);
            }
        }
        outcome
    }

    /// None means startup or reconciliation currently prevents observation; never waits behind recovery.
    pub(crate) async fn process_plugin_snapshot(
        &self,
        selection: &super::PluginSelectionPlan,
    ) -> Option<super::PluginLoaderSnapshot> {
        let plugins = self.process_plugins.try_lock().ok()?;
        match plugins.as_ref() {
            Some(plugins) => Some(plugins.loader.snapshot(selection).await),
            None => None,
        }
    }

    pub(crate) fn process_plugin_names(&self) -> Vec<String> {
        self.process_plugin_names
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    pub(crate) fn config_store(&self) -> &ConfigStore {
        &self.config_store
    }

    pub(crate) async fn open_session(
        &self,
        request: SessionHostOpen,
        memory: Option<Arc<mimir_memory::JsonlSessionStore>>,
    ) -> std::result::Result<(SessionHost, Vec<String>), SessionOpenError> {
        Box::pin(SessionHost::open(self, request, memory)).await
    }

    pub(crate) fn plugin_engine(&self) -> Result<&PluginRuntime> {
        self.plugin_runtime
            .as_deref()
            .map_err(|error| eyre!("{error}"))
    }

    pub(crate) async fn close_session(&self, host: &mut SessionHost) -> SessionHostShutdownOutcome {
        let mut outcome = Box::pin(host.shutdown()).await;
        if !outcome.completed() {
            outcome = Box::pin(host.shutdown()).await;
        }
        outcome
    }

    pub(crate) async fn wait_for_services(&self) {
        let Ok(runtime) = &self.plugin_runtime else {
            return;
        };
        let mut activity = runtime.service_activity();
        let _ = activity.wait_for(|active| *active == 0).await;
    }

    pub(crate) async fn shutdown(&self) -> Result<()> {
        let _operation = self.plugin_operation.lock().await;
        self.shutdown_locked().await
    }

    async fn shutdown_locked(&self) -> Result<()> {
        // Stop runtime services first: their owned session handles settle before session admission closes.
        let mut errors = Vec::new();
        let plugins = self.process_plugins.lock().await;
        if let Some(plugins) = plugins.as_ref() {
            match plugins.context.shutdown().await {
                mimir_runtime::Retirement::Clean => {}
                mimir_runtime::Retirement::Failed(failures) => errors.extend(
                    failures
                        .iter()
                        .map(|failure| format!("runtime composition recovery failed: {failure}")),
                ),
                mimir_runtime::Retirement::Pending => {
                    errors.push("runtime composition retirement did not settle".into());
                }
            }
            if let Some(resources) = &plugins.resources {
                resources.stop();
            }
        }
        if let Err(error) = self.sessions.shutdown().await {
            errors.push(error);
        }
        if !errors.is_empty() {
            return Err(eyre!(errors.join("; ")));
        }
        Ok(())
    }
}
