// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{
    AGENT_RUNTIME_SERVICE, ActivationScope, AppliedEffect, Arc, AtomicBool, AtomicU64, BoxError,
    Component, ComponentResult, Effect, GuestActivation, GuestComponent, GuestContributionHandlers,
    GuestLease, GuestRecoveryLedger, HOST_SYSTEM_SERVICE, HUMAN_COMMANDS_SERVICE, HashSet,
    HostImport, MCP_RUNTIME_SERVICE, MODEL_RUNTIME_SERVICE, Mutex, OperationContext, Ordering,
    PLUGIN_RUNTIME_SERVICE, PLUGIN_STATE_SERVICE, PROMPT_CONTEXT_SERVICE, PROVIDER_CATALOG_SERVICE,
    TOOL_CATALOG_SERVICE, TUI_BROKER_SERVICE, ToolCatalogMutation, async_trait, requirements,
};

use std::sync::PoisonError;

use crate::USAGE_QUERY_SERVICE;

use super::{BusEndpoint, bus_service_key, store::GuestRetirements};

#[expect(
    clippy::too_many_lines,
    reason = "the component lifecycle keeps staged effects and their exact inverse recoveries in one activation operation"
)]
#[async_trait]
impl Component for GuestComponent {
    fn spec(&self) -> mimir_runtime::ComponentSpec {
        let mut spec = requirements(&self.imports);
        if self.observer.is_some() {
            spec = spec.optional(AGENT_RUNTIME_SERVICE);
        }
        let services = &self.factory.package.services;
        for name in &services.provides {
            spec = spec.provide(bus_service_key(name));
        }
        for name in &services.requires {
            spec = spec.require(bus_service_key(name));
        }
        for name in &services.optional {
            spec = spec.optional(bus_service_key(name));
        }
        spec
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let mount_failure = self.mount_failure.begin(scope.generation());
        let imported = |import| self.imports.contains(&import);
        let prompt_owner = mimir_tools::prompt_context::PromptOwner::guest(
            self.plugin_id.clone(),
            format!(
                "{}:{}:{}",
                self.plugin_id,
                scope.owner(),
                scope.generation()
            ),
        );
        let gate = scope.use_gate().await?;
        let deadline = self
            .activation_timeout
            .map(|timeout| tokio::time::Instant::now() + timeout);
        let needs_host_system = self.imports.iter().copied().any(HostImport::is_host_system);
        let host_system = if needs_host_system {
            Some((*scope.require(HOST_SYSTEM_SERVICE).await?).clone())
        } else {
            None
        };

        let needs_plugin_runtime = imported(HostImport::PluginRuntime);
        let plugin_runtime = if needs_plugin_runtime {
            Some((*scope.require(PLUGIN_RUNTIME_SERVICE).await?).clone())
        } else {
            None
        };
        let operation_context = plugin_runtime.as_ref().map_or_else(
            || {
                OperationContext::activation_identity(
                    &self.plugin_id,
                    scope.owner(),
                    scope.generation(),
                    gate.clone(),
                    deadline,
                )
            },
            |service| {
                service.activation(
                    &self.plugin_id,
                    scope.owner(),
                    scope.generation(),
                    gate.clone(),
                    deadline,
                )
            },
        );
        let diagnostics = needs_plugin_runtime.then(|| {
            plugin_runtime
                .as_ref()
                .expect("Plugin Runtime import has its semantic Service")
                .diagnostics()
        });
        if let Some(diagnostics) = &diagnostics {
            mount_failure.log_to(diagnostics.clone(), operation_context.clone());
        }
        let plugin_state = if imported(HostImport::PluginState) {
            Some((*scope.require(PLUGIN_STATE_SERVICE).await?).clone())
        } else {
            None
        };
        let prompt_context = if imported(HostImport::PromptContext) {
            scope
                .try_require(PROMPT_CONTEXT_SERVICE)
                .await?
                .map(|service| (*service).clone())
        } else {
            None
        };
        let human_commands = if imported(HostImport::HumanCommands) {
            scope
                .try_require(HUMAN_COMMANDS_SERVICE)
                .await?
                .map(|service| (*service).clone())
        } else {
            None
        };
        let needs_agent_runtime = imported(HostImport::AgentRuntime)
            || self.observer.is_some()
            || imported(HostImport::AgentInterception);
        let agent_runtime = if needs_agent_runtime {
            scope
                .try_require(AGENT_RUNTIME_SERVICE)
                .await?
                .map(|service| (*service).clone())
        } else {
            None
        };
        let observation_service = agent_runtime
            .as_ref()
            .filter(|_| self.observer.is_some())
            .map(|runtime| runtime.observations.clone());
        let interception_service = agent_runtime
            .as_ref()
            .filter(|_| imported(HostImport::AgentInterception))
            .map(|runtime| runtime.interception.clone());
        let tool_catalog = if imported(HostImport::ToolCatalog) {
            scope
                .try_require(TOOL_CATALOG_SERVICE)
                .await?
                .map(|service| (*service).clone())
        } else {
            None
        };
        let session_control =
            if imported(HostImport::SessionControl) || imported(HostImport::ToolInvocation) {
                Some(
                    (*scope
                        .require(crate::session_control::SESSION_CONTROL_SERVICE)
                        .await?)
                        .clone(),
                )
            } else {
                None
            };
        let model_runtime = if imported(HostImport::ModelRuntime) {
            scope
                .try_require(MODEL_RUNTIME_SERVICE)
                .await?
                .map(|service| (*service).clone())
        } else {
            None
        };
        let provider_catalog = if imported(HostImport::ProviderCatalog) {
            scope
                .try_require(PROVIDER_CATALOG_SERVICE)
                .await?
                .map(|service| (*service).clone())
        } else {
            None
        };

        let mcp_runtime = if imported(HostImport::McpRuntime) {
            scope
                .try_require(MCP_RUNTIME_SERVICE)
                .await?
                .map(|service| (*service).clone())
        } else {
            None
        };

        let tui_broker = if imported(HostImport::TuiBroker) || imported(HostImport::Composer) {
            scope
                .try_require(TUI_BROKER_SERVICE)
                .await?
                .map(|broker| (*broker).clone())
        } else {
            None
        };

        let usage_query = if imported(HostImport::UsageQuery) {
            scope
                .try_require(USAGE_QUERY_SERVICE)
                .await?
                .map(|service| (*service).clone())
        } else {
            None
        };
        let services = self.factory.package.services.clone();
        let mut bus = std::collections::HashMap::new();
        for name in &services.requires {
            let endpoint = scope.require(bus_service_key(name)).await?;
            bus.insert(name.clone(), (*endpoint).clone());
        }
        for name in &services.optional {
            if let Some(endpoint) = scope.try_require(bus_service_key(name)).await? {
                bus.insert(name.clone(), (*endpoint).clone());
            }
        }
        let activation_id = format!("{}:{}", scope.owner(), scope.generation());
        let recovery_ledger = Arc::new(Mutex::new(GuestRecoveryLedger::default()));
        let registered_interception_handlers = Arc::new(Mutex::new(HashSet::new()));
        let publication = Arc::new(AtomicBool::new(false));
        let published = Arc::new(tokio::sync::Notify::new());
        if let Some(registry) = &prompt_context {
            registry.begin_activation(prompt_owner.clone(), Arc::clone(&publication));
        }
        let tool_mutations = Arc::new(Mutex::new(Vec::<ToolCatalogMutation>::new()));

        let tool_checks = Arc::new(Mutex::new(Vec::new()));
        if let Some(host_system) = host_system.as_ref() {
            host_system.emit_recovery_boundary(&operation_context);
        }

        let activation = GuestActivation {
            prompt_owner: prompt_owner.clone(),
            context: operation_context,
            activation_id: activation_id.clone(),
            runtime: tokio::runtime::Handle::current(),
            gate: gate.clone(),
            publication: Arc::clone(&publication),
            published: published.clone(),
            service_work: self.factory.counters.services.clone(),
            mount_failure: mount_failure.clone(),

            host_system,
            diagnostics,
            plugin_state,

            model_runtime,
            provider_catalog,
            session_control,

            mcp_runtime,

            tui_broker,

            usage_query,
            bus: Arc::new(bus),
            prompt_context: prompt_context.clone(),

            agent_runtime,

            interception: interception_service,
            instance: Arc::clone(&self.instance),

            next_operation: Arc::new(AtomicU64::new(1)),
            recovery_ledger: Arc::clone(&recovery_ledger),
            registered_interception_handlers,

            human_commands,

            contribution_handlers: Arc::new(Mutex::new(GuestContributionHandlers::default())),

            tool_catalog,
            tool_mutations: Arc::clone(&tool_mutations),

            tool_checks: Arc::clone(&tool_checks),
        };

        let committed_activation = activation.clone();

        let instance = self.instance.clone();
        let factory = self.factory.clone();
        let configuration = self.configuration.clone();
        // Recovery owns guest cleanup before instantiation, so a failed initializer cannot abort it with the store.
        let retirements = GuestRetirements::default();
        let guest = scope
            .install(Effect::new(move |_| async move {
                let instance_for_recovery = instance.clone();
                Ok(AppliedEffect::new(
                    GuestLease {
                        instance,
                        factory,
                        configuration,
                        retirements: retirements.clone(),
                    },
                    move || async move {
                        // A failed entry never skips the remaining recoveries.
                        let driver = instance_for_recovery
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .take();
                        let mut errors = match driver {
                            Some(driver) => driver.stop().await,
                            None => Vec::new(),
                        };
                        errors.extend(retirements.settle().await);
                        let mut recoveries = std::mem::take(
                            &mut recovery_ledger
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .entries,
                        );
                        while let Some(recovery) = recoveries.pop() {
                            if let Err(error) = recovery.recover().await {
                                errors.push(error);
                            }
                        }

                        if errors.is_empty() {
                            Ok(())
                        } else {
                            Err(Box::new(std::io::Error::other(errors.join("; "))) as BoxError)
                        }
                    },
                ))
            }))
            .await?;
        let _call = gate.acquire()?;
        let execution = guest.initialize(activation, deadline);
        tokio::pin!(execution);
        let expired = async {
            match deadline {
                Some(deadline) => tokio::time::sleep_until(deadline).await,
                None => std::future::pending().await,
            }
        };
        let activation_outcome = tokio::select! {
            biased;
            () = scope.cancelled() => Err(Box::new(std::io::Error::other("guest activation cancelled")) as BoxError),
            () = expired => Err(Box::new(std::io::Error::other("guest activation deadline reached")) as BoxError),
            result = &mut execution => result,
        };
        if let Some(registry) = &prompt_context {
            registry.end_activation(&prompt_owner);
        }

        activation_outcome?;

        let activation = committed_activation;
        if let Some(service) = &activation.tool_catalog {
            let mutations =
                std::mem::take(&mut *activation.tool_mutations.lock().map_err(|_| {
                    Box::new(std::io::Error::other(
                        "guest tool mutation set is unavailable",
                    )) as BoxError
                })?);

            let checks = std::mem::take(&mut *activation.tool_checks.lock().map_err(|_| {
                Box::new(std::io::Error::other(
                    "guest Tool Catalog checks are unavailable",
                )) as BoxError
            })?);
            let owner = activation.tool_owner();
            let registrations = service
                .commit(
                    owner,
                    mutations,
                    checks,
                    &activation.interceptor(),
                    &activation.gate,
                    &activation.publication,
                )
                .map_err(|error| Box::new(std::io::Error::other(error)) as BoxError)?;
            super::tools::retain_tool_registrations(&activation.recovery_ledger, registrations)
                .map_err(|error| Box::new(std::io::Error::other(error)) as BoxError)?;
        }

        if let Some(service) = observation_service {
            let plugin_id = self.plugin_id.clone();
            let activation = activation_id;
            let mut observer = self
                .observer
                .clone()
                .expect("observation capability has a guest observer");
            observer.mount_failure = mount_failure.clone();
            scope
                .install(Effect::new(move |_| async move {
                    let registration = service
                        .register(plugin_id, activation, observer)
                        .map_err(|error| Box::new(std::io::Error::other(error)) as BoxError)?;
                    Ok(AppliedEffect::new((), move || async move {
                        registration
                            .retire()
                            .await
                            .map_err(|error| Box::new(std::io::Error::other(error)) as BoxError)
                    }))
                }))
                .await?;
        }
        let endpoint = BusEndpoint::new(activation.interceptor());
        for name in &services.provides {
            scope
                .provide(bus_service_key(name), endpoint.clone())
                .await?;
        }
        publication.store(true, Ordering::Release);
        published.notify_waiters();
        mount_failure.activated();

        Ok(())
    }
}
