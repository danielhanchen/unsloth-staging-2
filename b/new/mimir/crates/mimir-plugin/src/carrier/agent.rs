// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{
    AgentRun, AgentRunCallContext, AgentRunRequest, AgentRunService, Arc, AtomicBool, Future,
    GuestAgentInterceptorCallback, GuestInterceptor, GuestStore, Ordering, Pin, Resource,
    ServiceKey, SessionObservationService, agent_types, bindings, host_agent_runtime,
};

impl bindings::mimir::agents::agent_runtime::Host for GuestStore {
    fn contribute_profile(
        &mut self,
        profile: bindings::mimir::agents::agent_runtime::Profile,
    ) -> Result<(), String> {
        let activation = self.activation().clone();
        if activation.publication.load(Ordering::Acquire) {
            return Err(
                "Agent Profile contributions are only available during Activation".to_string(),
            );
        }
        let service = activation
            .agent_runtime
            .as_ref()
            .ok_or_else(|| "Agent Runtime is unavailable".to_string())?;
        let registration = service.contribute_profile(
            self.plugin_id.clone(),
            activation.activation_id.clone(),
            profile,
            Arc::clone(&activation.publication),
        )?;
        let generation = registration.generation().to_string();
        activation
            .recovery_ledger
            .lock()
            .map_err(|_| "guest recovery ledger is unavailable".to_string())?
            .push(
                format!("guest Agent Profile generation {generation}"),
                move || async move { registration.retire().await },
            );
        Ok(())
    }

    fn capacity(
        &mut self,
        call_context: super::CallContext,
    ) -> Result<host_agent_runtime::CapacitySnapshot, String> {
        let operation = self.call_context(&call_context)?.operation.clone();
        let activation = self.activation().clone();
        let sequence = activation.next_operation.fetch_add(1, Ordering::Relaxed);
        let context = operation.agent_run_call(&activation.activation_id, sequence);
        activation
            .agent_runtime
            .as_ref()
            .ok_or_else(|| "Agent Runtime is unavailable".to_string())?
            .runs
            .capacity(&context)
    }

    fn start(
        &mut self,
        call_context: super::CallContext,
        request: host_agent_runtime::StartRequest,
    ) -> Result<Resource<host_agent_runtime::Run>, String> {
        self.dropped_agent_runs.retain(|run| {
            !run.collect()
                .ok()
                .flatten()
                .is_some_and(|outcome| outcome.status.terminal())
        });
        let operation = self.call_context(&call_context)?.operation.clone();
        let activation = self.activation().clone();
        let sequence = activation.next_operation.fetch_add(1, Ordering::Relaxed);
        let context = operation.agent_run_call(&activation.activation_id, sequence);
        let run = activation
            .agent_runtime
            .as_ref()
            .ok_or_else(|| "Agent Runtime is unavailable".to_string())?
            .runs
            .start(request, context)?;
        let rep = self.next_agent_run_rep;
        self.next_agent_run_rep = self
            .next_agent_run_rep
            .checked_add(1)
            .ok_or_else(|| "Agent Runtime resource identity exhausted".to_string())?;
        self.agent_runs.insert(rep, run);
        Ok(Resource::new_own(rep))
    }
}

impl host_agent_runtime::HostRun for GuestStore {
    fn id(&mut self, run: Resource<host_agent_runtime::Run>) -> String {
        self.agent_runs
            .get(&run.rep())
            .expect("live Agent Runtime run resource")
            .id()
            .to_string()
    }

    fn observe(
        &mut self,
        run: Resource<host_agent_runtime::Run>,
    ) -> Result<host_agent_runtime::Observation, String> {
        self.agent_runs
            .get(&run.rep())
            .ok_or_else(|| "unknown Agent Runtime run resource".to_string())?
            .observe()
    }

    fn continue_run(
        &mut self,
        run: Resource<host_agent_runtime::Run>,
        call_context: super::CallContext,
        request: host_agent_runtime::Continuation,
    ) -> Result<(), String> {
        let operation = self.call_context(&call_context)?.operation.clone();
        let activation = self.activation().clone();
        let sequence = activation.next_operation.fetch_add(1, Ordering::Relaxed);
        let context = operation.agent_run_call(&activation.activation_id, sequence);
        self.agent_runs
            .get(&run.rep())
            .ok_or_else(|| "unknown Agent Runtime run resource".to_string())?
            .continue_run(request, context)
    }

    fn steer(
        &mut self,
        run: Resource<host_agent_runtime::Run>,
        attempt: u32,
        message: String,
    ) -> Result<(), String> {
        self.agent_runs
            .get(&run.rep())
            .ok_or_else(|| "unknown Agent Runtime run resource".to_string())?
            .steer(attempt, message)
    }

    fn cancel(&mut self, run: Resource<host_agent_runtime::Run>) -> Result<(), String> {
        self.agent_runs
            .get(&run.rep())
            .ok_or_else(|| "unknown Agent Runtime run resource".to_string())?
            .cancel()
    }

    fn drop(&mut self, run: Resource<host_agent_runtime::Run>) -> wasmtime::Result<()> {
        let run = self
            .agent_runs
            .remove(&run.rep())
            .ok_or_else(|| wasmtime::Error::msg("unknown Agent Runtime run resource"))?;
        let _ = run.cancel();
        self.dropped_agent_runs.push(run);
        Ok(())
    }
}

impl host_agent_runtime::HostRunWithStore<GuestStore> for wasmtime::component::HasSelf<GuestStore> {
    async fn wait(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        run: Resource<host_agent_runtime::Run>,
    ) -> Result<host_agent_runtime::Outcome, String> {
        let completion = accessor.with(|mut access| {
            access
                .get()
                .agent_runs
                .get(&run.rep())
                .map(AgentRun::wait)
                .ok_or_else(|| "unknown Agent Runtime run resource".to_string())
        })?;
        completion.await
    }
}

type InterceptionRetirement = Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'static>>;
type InterceptionRegistrar = Arc<
    dyn Fn(
            String,
            String,
            String,
            GuestAgentInterceptorCallback,
            agent_types::Point,
            agent_types::Placement,
            GuestInterceptor,
        ) -> Result<AgentInterceptionRegistration, String>
        + Send
        + Sync,
>;

#[derive(Clone)]
pub struct AgentInterceptionService {
    register: InterceptionRegistrar,
}

impl std::fmt::Debug for AgentInterceptionService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AgentInterceptionService")
            .finish_non_exhaustive()
    }
}

impl AgentInterceptionService {
    #[must_use]
    pub fn new<F>(register: F) -> Self
    where
        F: Fn(
                String,
                String,
                String,
                GuestAgentInterceptorCallback,
                agent_types::Point,
                agent_types::Placement,
                GuestInterceptor,
            ) -> Result<AgentInterceptionRegistration, String>
            + Send
            + Sync
            + 'static,
    {
        Self {
            register: Arc::new(register),
        }
    }

    pub(super) fn register(
        &self,
        plugin_id: String,
        activation: String,
        callback: (String, GuestAgentInterceptorCallback),
        point: agent_types::Point,
        placement: agent_types::Placement,
        interceptor: GuestInterceptor,
    ) -> Result<AgentInterceptionRegistration, String> {
        (self.register)(
            plugin_id,
            activation,
            callback.0,
            callback.1,
            point,
            placement,
            interceptor,
        )
    }
}

pub struct AgentInterceptionRegistration {
    retire: Box<dyn FnOnce() -> InterceptionRetirement + Send + 'static>,
}

impl AgentInterceptionRegistration {
    #[must_use]
    pub fn new<F, Fut>(retire: F) -> Self
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = Result<(), String>> + Send + 'static,
    {
        Self {
            retire: Box::new(move || Box::pin(retire())),
        }
    }

    pub(super) async fn retire(self) -> Result<(), String> {
        (self.retire)().await
    }
}

pub use host_agent_runtime::{
    BackgroundHint as GuestAgentBackgroundHint, Isolation as GuestAgentIsolation,
    Profile as GuestAgentProfile, Requirements as GuestAgentRequirements,
};

type AgentProfileRegistrar = Arc<
    dyn Fn(
            String,
            String,
            GuestAgentProfile,
            Arc<AtomicBool>,
        ) -> Result<AgentProfileRegistration, String>
        + Send
        + Sync,
>;

pub struct AgentProfileRegistration {
    generation: String,
    retire: Box<dyn FnOnce() -> InterceptionRetirement + Send + 'static>,
}

impl AgentProfileRegistration {
    #[must_use]
    pub fn new<F, Fut>(generation: impl Into<String>, retire: F) -> Self
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = Result<(), String>> + Send + 'static,
    {
        Self {
            generation: generation.into(),
            retire: Box::new(move || Box::pin(retire())),
        }
    }

    #[must_use]
    pub fn generation(&self) -> &str {
        &self.generation
    }

    pub(super) async fn retire(self) -> Result<(), String> {
        (self.retire)().await
    }
}

#[derive(Clone)]
pub struct AgentRuntimeService {
    profiles: AgentProfileRegistrar,
    runs: AgentRunService,
    pub(super) observations: SessionObservationService,
    pub(super) interception: AgentInterceptionService,
}

impl std::fmt::Debug for AgentRuntimeService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AgentRuntimeService")
            .finish_non_exhaustive()
    }
}

impl AgentRuntimeService {
    #[must_use]
    pub fn new<F, R, C>(
        profiles: F,
        start_run: R,
        capacity: C,
        observations: SessionObservationService,
        interception: AgentInterceptionService,
    ) -> Self
    where
        F: Fn(
                String,
                String,
                GuestAgentProfile,
                Arc<AtomicBool>,
            ) -> Result<AgentProfileRegistration, String>
            + Send
            + Sync
            + 'static,
        R: Fn(AgentRunRequest, AgentRunCallContext) -> Result<AgentRun, String>
            + Send
            + Sync
            + 'static,
        C: Fn() -> Result<crate::AgentCapacitySnapshot, String> + Send + Sync + 'static,
    {
        Self {
            profiles: Arc::new(profiles),
            runs: AgentRunService::new(start_run, capacity),
            observations,
            interception,
        }
    }

    pub(super) fn contribute_profile(
        &self,
        plugin_id: String,
        activation: String,
        profile: GuestAgentProfile,
        publication: Arc<AtomicBool>,
    ) -> Result<AgentProfileRegistration, String> {
        (self.profiles)(plugin_id, activation, profile, publication)
    }
}

pub const AGENT_RUNTIME_SERVICE: ServiceKey<AgentRuntimeService> =
    ServiceKey::new("mimir.agent-runtime");

impl bindings::mimir::agent::agent_interception::Host for GuestStore {
    fn register(
        &mut self,
        callback: Resource<bindings::mimir::agent::agent_handlers::AgentInterceptor>,
        point: agent_types::Point,
        placement: agent_types::Placement,
    ) -> Result<(), String> {
        let callback_id = self.agent_callback_id(&callback)?.to_string();
        self.require_interceptor_export(point)?;
        let callback = GuestAgentInterceptorCallback(callback.rep());

        let activation = self.activation();
        {
            let handlers = activation
                .registered_interception_handlers
                .lock()
                .map_err(|_| "guest interception handler registry is unavailable".to_string())?;
            if handlers.contains(&callback) {
                return Err(format!(
                    "guest interceptor resource {} is already registered for this activation",
                    callback.0
                ));
            }
        }
        let service = activation
            .interception
            .as_ref()
            .ok_or_else(|| "agent-interception capability is unavailable".to_string())?;
        let interceptor = activation.interceptor();
        let registration = service.register(
            self.plugin_id.clone(),
            activation.activation_id.clone(),
            (callback_id, callback),
            point,
            placement,
            interceptor,
        )?;
        let mut handlers = activation
            .registered_interception_handlers
            .lock()
            .map_err(|_| "guest interception handler registry is unavailable".to_string())?;
        activation
            .recovery_ledger
            .lock()
            .map_err(|_| "guest recovery ledger is unavailable".to_string())?
            .push(
                format!("guest interception resource {}", callback.0),
                move || async move { registration.retire().await },
            );
        handlers.insert(callback);
        Ok(())
    }
}

impl bindings::mimir::agent::agent_interception::HostWithStore<GuestStore>
    for wasmtime::component::HasSelf<GuestStore>
{
    async fn run_next_model_response_stream(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        context: super::CallContext,
    ) -> Result<agent_types::ModelResponseStream, String> {
        let next = accessor
            .with(|mut access| {
                access
                    .get()
                    .call_contexts
                    .get_mut(&context.rep())
                    .and_then(|context| context.model_next.take())
            })
            .ok_or_else(|| "model continuation is unavailable or already called".to_string())?;
        let response = next().await?;
        accessor.with(|mut access| {
            let events =
                super::stream::Events(response.events, &mimir_types::metrics::PLUGIN_MODEL_EVENTS);
            let events = wasmtime::component::StreamReader::new(&mut access, events)
                .map_err(|error| error.to_string())?;
            let completion = wasmtime::component::FutureReader::new(&mut access, async move {
                Ok::<_, wasmtime::Error>(
                    response
                        .completion
                        .await
                        .unwrap_or_else(|_| Err("downstream model response cancelled".to_string())),
                )
            })
            .map_err(|error| error.to_string())?;
            Ok(agent_types::ModelResponseStream { events, completion })
        })
    }

    async fn run_next_tool_execution(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        context: super::CallContext,
        input: agent_types::ToolExecution,
    ) -> Result<agent_types::ToolResult, String> {
        let next = accessor
            .with(|mut access| {
                access
                    .get()
                    .call_contexts
                    .get_mut(&context.rep())
                    .and_then(|context| context.tool_next.take())
            })
            .ok_or_else(|| "tool continuation is unavailable or already called".to_string())?;
        next(input).await
    }
}
