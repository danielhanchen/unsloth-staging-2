// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{RuntimeHost, SessionHost};
use crate::runtime::config::EffectiveConfig;
use color_eyre::eyre::{Result, WrapErr, eyre};
use std::sync::Arc;

impl SessionHost {
    fn install_model_configuration(
        &mut self,
        config: crate::session::SessionConfig,
        registrations: Vec<mimir_provider::catalog::ProviderRegistration>,
    ) {
        self.session_config = config;
        *self
            .model_catalog_source
            .write()
            .expect("model catalog source poisoned") = self.session_config.model_catalog.0.clone();
        self.model_provider_registrations = registrations;
    }

    pub(crate) async fn update_request_configuration(
        &mut self,
        runtime: &RuntimeHost,
        effective: &EffectiveConfig,
        settings: &crate::session::SessionConfig,
        persist: bool,
    ) -> Result<bool> {
        let Some(connection) = self.connected_provider.as_ref() else {
            return Ok(false);
        };
        let Some(agent) = self.session.agent() else {
            return Ok(false);
        };
        let mut comparable = settings.clone();
        comparable.thinking_effort = self.session_config.thinking_effort;
        effective.apply_model_preferences(&mut comparable);
        if comparable != self.session_config
            || !agent.execution_models_are_current()
            || effective.provider.as_deref() != Some(connection.provider_id())
            || effective.model.as_deref() != Some(connection.model())
            || runtime
                .config_store()
                .load_auth()
                .0
                .get(connection.provider_id())
                != self.connected_credential.as_ref()
        {
            return Ok(false);
        }
        if self.mode == effective.mode && self.session_config.thinking_effort == effective.reasoning
        {
            return Ok(true);
        }
        let options =
            crate::agent::reasoning_options_for_connection(connection, Some(effective.reasoning));
        if persist {
            self.memory()
                .append_entries(
                    &self.session_config.id,
                    mimir_memory::SessionAppendParent::Active,
                    &effective.persistence_entries(),
                )
                .await?;
        }
        agent.set_reasoning(options.reasoning_effort, options.thinking_budget);
        self.session.set_mode(effective.mode);
        self.mode = effective.mode;
        self.session_config.thinking_effort = effective.reasoning;
        self.subagents()
            .set_inherited_reasoning(effective.reasoning);
        self.refresh_persistence_context();
        Ok(true)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one replacement generation is prepared, checked and committed in order"
    )]
    pub(crate) async fn apply_configuration(
        &mut self,
        runtime: &RuntimeHost,
        effective: &EffectiveConfig,
        settings: &crate::session::SessionConfig,
        persist: bool,
        cancel: Option<&tokio_util::sync::CancellationToken>,
    ) -> Result<Vec<String>> {
        let session_id = self.config().id.clone();
        let mut next_config = settings.clone();
        let selected = effective
            .provider
            .as_deref()
            .zip(effective.model.as_deref());
        if let Some((provider, model)) = selected {
            next_config.default_provider = Some(provider.to_string());
            next_config.default_model = Some(model.to_string());
        }
        next_config.thinking_effort = effective.reasoning;
        effective.apply_model_preferences(&mut next_config);
        let (credentials, _) = runtime.config_store().load_auth();
        if selected.is_some() {
            // The session's start already told when the window is unknown.
            let _ = crate::llm::connection::read_selected_context_window(
                runtime.config_store(),
                &mut next_config,
                &credentials,
                selected,
            )
            .await;
        }
        let next_model_provider_registrations = crate::llm::connection::prepare_session_catalog(
            &mut next_config,
            runtime.model_catalog.clone(),
            &credentials,
            selected,
            runtime.studio(),
        )
        .await?;
        let Some((provider, model)) = selected else {
            if persist {
                self.memory()
                    .append_entries(
                        &session_id,
                        mimir_memory::SessionAppendParent::Active,
                        &effective.persistence_entries(),
                    )
                    .await?;
            }
            self.set_web_search_provider(settings.web_search_provider);
            self.subagents()
                .set_max_concurrent(next_config.subagents.max_concurrent.max(1))
                .await
                .map_err(|error| eyre!(error))?;
            self.install_model_configuration(next_config, next_model_provider_registrations);
            self.mode = effective.mode;
            self.session.set_mode(effective.mode);
            self.refresh_persistence_context();
            return Ok(Vec::new());
        };
        crate::llm::connection::connection_for_saved_model(
            provider,
            model,
            &next_config,
            &credentials,
        )?;
        let (next_config, connection, agent, staged_subagents, mut warnings) = self
            .prepare_agent_generation(runtime, next_config)
            .await
            .wrap_err("selected config is unavailable")?;
        if connection.provider_id() != provider || connection.model() != model {
            return Err(eyre!("selected provider/model did not resolve exactly"));
        }

        self.restore_agent_generation(&agent, mimir_memory::SessionLeafTarget::Default)
            .await
            .map_err(|error| eyre!("failed to restore rebuilt agent generation: {error}"))?;
        if cancel.is_some_and(tokio_util::sync::CancellationToken::is_cancelled) {
            return Err(eyre!("session configuration was cancelled before applying"));
        }

        if persist {
            self.memory()
                .append_entries(
                    &session_id,
                    mimir_memory::SessionAppendParent::Active,
                    &effective.persistence_entries(),
                )
                .await
                .map_err(|error| eyre!("failed to persist config: {error}"))?;
        }
        self.set_web_search_provider(settings.web_search_provider);
        warnings.extend(self.commit_agent_generation_context(
            runtime,
            &next_config,
            Some(&connection),
            self.interactive,
            &staged_subagents,
        ));

        let retired_agent = self.session.agent();

        self.subagents().install_runtime_from(&staged_subagents);
        self.subagents()
            .set_max_concurrent(next_config.subagents.max_concurrent.max(1))
            .await
            .map_err(|error| eyre!(error))?;

        self.install_model_configuration(next_config, next_model_provider_registrations);
        self.mode = effective.mode;
        self.connected_credential = credentials.get(connection.provider_id()).cloned();
        self.connected_provider = Some(connection);
        self.session.attach_agent(Arc::new(agent));
        self.session.set_mode(effective.mode);

        self.refresh_persistence_context();

        if let Some(retired_agent) = retired_agent
            && !self.retire_agent_generation(retired_agent).await
        {
            warnings.push("prior agent generation is still retiring".into());
        }
        Ok(warnings)
    }
}
