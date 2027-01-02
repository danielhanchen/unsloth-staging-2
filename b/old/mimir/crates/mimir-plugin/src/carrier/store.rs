// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{
    AgentInterceptionService, AgentRuntimeService, AtomicBool, AtomicU64, DiagnosticsService,
    GuestInterceptor, GuestLazySkillCallback, GuestModelStreamNext, GuestRecoveryEntry,
    GuestRecoveryLedger, GuestToolExecutionNext, HumanCommandsService, McpRuntimeService,
    ModelRuntimeService, MountFailure, OwnedProcess, PluginStateService, ProviderCatalogService,
    StateCursor, ToolCatalogService, TuiBrokerService,
};
use super::{
    AgentRun, Arc, GuestAgentInterceptorCallback, GuestHumanCommandCallback, GuestProviderCallback,
    HashMap, HashSet, HostSystemService, HostSystemState, MAX_CORE_INSTANCES, MAX_MEMORIES,
    MAX_TABLE_ELEMENTS, MAX_TABLES, McpOperation, ModelInference, Mutex, OperationContext,
    OptionalExports, Resource, StoreLimitsBuilder, ToolCatalogMutation, agent_types, bindings, tui,
};
use super::{GuestLimits, PluginMemory};
use futures::{
    FutureExt,
    future::{BoxFuture, Shared},
};

pub(super) type RegistrationCompletion = Shared<BoxFuture<'static, Result<(), String>>>;

/// Starting close consumes the ledger entries once; repeated waits and drops share its completion.
#[derive(Default)]
pub(super) struct OwnedRegistration {
    recovery_ids: Vec<u64>,
    closing: Option<RegistrationCompletion>,
}

impl OwnedRegistration {
    pub(super) fn new(recovery_id: u64) -> Self {
        Self {
            recovery_ids: vec![recovery_id],
            closing: None,
        }
    }

    pub(super) fn is_closing(&self) -> bool {
        self.closing.is_some()
    }

    pub(super) fn extend(&mut self, recovery_ids: impl IntoIterator<Item = u64>) {
        self.recovery_ids.extend(recovery_ids);
    }

    pub(super) fn begin_close(
        &mut self,
        ledger: &Mutex<GuestRecoveryLedger>,
        missing_recovery: Option<&str>,
    ) -> Result<(RegistrationCompletion, bool), String> {
        if let Some(completion) = &self.closing {
            return Ok((completion.clone(), false));
        }

        let mut ledger = ledger
            .lock()
            .map_err(|_| "guest recovery ledger is unavailable")?;
        let mut recoveries = Vec::with_capacity(self.recovery_ids.len());
        for id in &self.recovery_ids {
            match ledger.remove(*id) {
                Some(recovery) => recoveries.push(recovery),
                None if missing_recovery.is_some() => {
                    return Err(missing_recovery.expect("checked missing recovery").into());
                }
                None => {}
            }
        }
        drop(ledger);

        let recoveries = recoveries
            .into_iter()
            .rev()
            .map(GuestRecoveryEntry::recover)
            .collect::<Vec<_>>();

        let completion = async move {
            let mut errors = Vec::new();
            for recovery in recoveries {
                if let Err(error) = recovery.await {
                    errors.push(error);
                }
            }
            if errors.is_empty() {
                Ok(())
            } else {
                Err(errors.join("; "))
            }
        }
        .boxed()
        .shared();
        self.closing = Some(completion.clone());
        Ok((completion, true))
    }
}

/// Cleanup a guest started; activation recovery owns it, so losing the store cannot abort or forget it.
#[derive(Clone, Default)]
pub(super) struct GuestRetirements(Arc<Mutex<Retirements>>);

#[derive(Default)]
struct Retirements {
    tasks: tokio::task::JoinSet<Result<(), String>>,
    errors: Vec<String>,
}

impl GuestRetirements {
    pub(super) fn spawn(&self, cleanup: impl Future<Output = Result<(), String>> + Send + 'static) {
        let mut retirements = self.lock();
        while let Some(result) = retirements.tasks.try_join_next() {
            retirements.errors.extend(cleanup_error(result));
        }
        retirements.tasks.spawn(cleanup);
    }

    pub(super) async fn settle(&self) -> Vec<String> {
        let mut errors = Vec::new();
        loop {
            let mut tasks = {
                let mut retirements = self.lock();
                errors.append(&mut retirements.errors);
                std::mem::take(&mut retirements.tasks)
            };
            if tasks.is_empty() {
                return errors;
            }
            while let Some(result) = tasks.join_next().await {
                errors.extend(cleanup_error(result));
            }
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Retirements> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

fn cleanup_error(result: Result<Result<(), String>, tokio::task::JoinError>) -> Option<String> {
    match result {
        Ok(Ok(())) => None,
        Ok(Err(error)) => Some(error),
        Err(error) => Some(format!("plugin cleanup failed: {error}")),
    }
}

impl GuestStore {
    pub(super) fn track_retirement(
        &mut self,
        cleanup: impl Future<Output = Result<(), String>> + Send + 'static,
    ) {
        self.retirements.spawn(cleanup);
    }

    pub(super) fn begin_call(
        &mut self,
        operation: OperationContext,
        tool_context: Option<mimir_tools::ToolContext>,

        tool_generation: Option<mimir_tools::ToolGeneration>,
        model_next: Option<GuestModelStreamNext>,
        tool_next: Option<GuestToolExecutionNext>,
        command_generation: Option<u64>,
    ) -> super::CallContext {
        let rep = self.next_call_context;
        self.next_call_context = rep.checked_add(1).expect("call context identity exhausted");
        self.call_contexts.insert(
            rep,
            GuestCallContext {
                operation,
                tool_context,

                tool_generation,
                model_next,
                tool_next,
                command_generation,
            },
        );
        Resource::new_borrow(rep)
    }

    pub(super) fn finish_call(&mut self, rep: u32) {
        self.call_contexts.remove(&rep);
        self.tool_snapshots.retain(|_, (owner, _)| *owner != rep);
        self.tool_predecessors
            .retain(|_, (owner, _, _)| *owner != rep);
    }

    pub(super) fn call_context(
        &self,
        context: &super::CallContext,
    ) -> Result<&GuestCallContext, String> {
        self.call_contexts
            .get(&context.rep())
            .ok_or_else(|| "call context has expired".into())
    }
}

impl GuestStore {
    pub(super) fn new(
        plugin_id: String,
        plugin_name: String,
        configuration: String,
        activation: Option<GuestActivation>,
        memory_limit: super::GuestMemoryLimit,
        memory_account: Arc<PluginMemory>,
        stdio: Option<crate::FrontendStdio>,
    ) -> Self {
        let process_frontend = stdio.is_some();
        let host_system = activation
            .as_ref()
            .and_then(|activation| {
                activation
                    .host_system
                    .as_ref()
                    .map(|host| host.store_state(&activation.context, stdio))
            })
            .transpose()
            .expect("validated Host System configuration")
            .unwrap_or_else(HostSystemState::unavailable);

        Self {
            host_system,
            process_frontend,
            next_session_rep: 0,
            session_handles: HashMap::new(),
            mcp_attachments: HashMap::new(),
            retirements: GuestRetirements::default(),
            next_service_rep: 0,
            services: HashMap::new(),
            dropped_services: Vec::new(),
            next_process_rep: 0,
            processes: HashMap::new(),
            dropped_processes: Vec::new(),
            next_callback_rep: 0,
            human_callbacks: HashSet::new(),
            provider_callbacks: HashSet::new(),
            prompts: HashMap::new(),
            commands: HashMap::new(),
            provider_registrations: HashMap::new(),

            tool_registrations: HashMap::new(),
            tool_suppressions: HashMap::new(),
            tui_resources: tui::Resources::default(),
            lazy_skill_callbacks: HashSet::new(),
            agent_callbacks: HashMap::new(),
            callback_exports: HashSet::new(),

            next_model_inference_rep: 0,
            model_inferences: HashMap::new(),

            dropped_model_inferences: Vec::new(),

            next_mcp_operation_rep: 0,
            mcp_operations: HashMap::new(),
            dropped_mcp_operations: Vec::new(),
            usage_queries: Vec::new(),

            next_agent_run_rep: 0,
            agent_runs: HashMap::new(),
            dropped_agent_runs: Vec::new(),

            next_state_cursor_rep: 0,
            state_cursors: HashMap::new(),

            next_tool_snapshot_rep: 0,
            tool_snapshots: HashMap::new(),
            next_tool_predecessor_rep: 0,
            tool_predecessors: HashMap::new(),
            limits: GuestLimits::new(
                StoreLimitsBuilder::new()
                    .memory_size(memory_limit.0)
                    .table_elements(MAX_TABLE_ELEMENTS)
                    .instances(MAX_CORE_INSTANCES)
                    .memories(MAX_MEMORIES)
                    .tables(MAX_TABLES)
                    .trap_on_grow_failure(true)
                    .build(),
                memory_account,
            ),
            plugin_id,
            plugin_name,
            configuration,
            next_call_context: 0,
            call_contexts: HashMap::new(),

            activation,
        }
    }
    pub(super) fn take_processes(&mut self) -> Vec<OwnedProcess> {
        let mut processes = std::mem::take(&mut self.dropped_processes);
        processes.extend(self.processes.drain().map(|(_, process)| process));
        processes
    }

    pub(super) fn require_interceptor_export(
        &self,
        point: agent_types::Point,
    ) -> Result<(), String> {
        let name = OptionalExports::interceptor_name(point);
        if self.callback_exports.contains(name) {
            Ok(())
        } else {
            Err(format!("registration requires callback export `{name}`"))
        }
    }

    pub(super) fn take_model_inferences(&mut self) -> Vec<ModelInference> {
        let mut inferences = std::mem::take(&mut self.dropped_model_inferences);
        inferences.extend(
            self.model_inferences
                .drain()
                .map(|(_, inference)| inference),
        );
        inferences
    }

    pub(super) fn take_mcp_operations(&mut self) -> Vec<McpOperation> {
        let mut operations = std::mem::take(&mut self.dropped_mcp_operations);
        operations.extend(self.mcp_operations.drain().map(|(_, operation)| operation));
        operations
    }

    pub(super) fn take_agent_runs(&mut self) -> Vec<AgentRun> {
        let mut runs = std::mem::take(&mut self.dropped_agent_runs);
        runs.extend(self.agent_runs.drain().map(|(_, run)| run));
        runs
    }

    pub(super) fn next_callback_rep(&mut self) -> u32 {
        let rep = self.next_callback_rep;
        self.next_callback_rep = self.next_callback_rep.wrapping_add(1);
        rep
    }

    pub(super) fn new_human_callback(
        &mut self,
    ) -> Resource<bindings::mimir::commands::command_handlers::HumanCommand> {
        let rep = self.next_callback_rep();
        self.human_callbacks.insert(rep);
        Resource::new_own(rep)
    }

    pub(super) fn new_provider_callback(
        &mut self,
    ) -> Resource<bindings::mimir::model_provider::provider_handlers::Provider> {
        let rep = self.next_callback_rep();
        self.provider_callbacks.insert(rep);
        Resource::new_own(rep)
    }

    pub(super) fn new_lazy_skill_callback(
        &mut self,
    ) -> Resource<bindings::mimir::prompt::skill_handlers::LazySkill> {
        let rep = self.next_callback_rep();
        self.lazy_skill_callbacks.insert(rep);
        Resource::new_own(rep)
    }

    pub(super) fn new_agent_callback(
        &mut self,
        id: String,
    ) -> Resource<bindings::mimir::agent::agent_handlers::AgentInterceptor> {
        let rep = self.next_callback_rep();
        self.agent_callbacks.insert(rep, id);
        Resource::new_own(rep)
    }

    pub(super) fn agent_callback_id(
        &self,
        callback: &Resource<bindings::mimir::agent::agent_handlers::AgentInterceptor>,
    ) -> Result<&str, String> {
        self.agent_callbacks
            .get(&callback.rep())
            .map(String::as_str)
            .ok_or_else(|| "unknown Agent Interceptor callback resource".to_string())
    }

    pub(super) fn activation(&self) -> &GuestActivation {
        self.activation
            .as_ref()
            .expect("foundation imports are callable only during activation")
    }
}

/// `close` releases the session while the guest still holds the handle.
pub(super) enum SessionHandle {
    Open(Arc<dyn crate::session_control::PluginSession>),
    Closed(tokio::sync::watch::Receiver<Option<Result<(), String>>>),
}

pub(crate) struct GuestStore {
    pub(super) process_frontend: bool,
    pub(super) next_session_rep: u32,
    pub(super) session_handles: HashMap<u32, SessionHandle>,
    pub(super) mcp_attachments: HashMap<u32, Arc<dyn crate::session_control::PluginMcpAttachment>>,
    pub(super) retirements: GuestRetirements,
    pub(super) next_service_rep: u32,
    pub(super) services: HashMap<u32, super::runtime::OwnedService>,
    pub(super) dropped_services: Vec<super::runtime::OwnedService>,
    pub(super) host_system: HostSystemState,
    pub(super) next_process_rep: u32,
    pub(super) processes: HashMap<u32, OwnedProcess>,
    pub(super) dropped_processes: Vec<OwnedProcess>,
    pub(super) next_callback_rep: u32,
    pub(super) human_callbacks: HashSet<u32>,
    pub(super) provider_callbacks: HashSet<u32>,
    pub(super) prompts: HashMap<u32, super::prompt::RegisteredPrompt>,
    pub(super) commands: HashMap<u32, super::commands::RegisteredCommand>,
    pub(super) provider_registrations: HashMap<u32, super::provider::RegisteredProvider>,

    pub(super) tool_registrations: HashMap<u32, super::tools::RegisteredToolBatch>,
    pub(super) tool_suppressions: HashMap<u32, super::tools::RegisteredToolSuppression>,
    pub(super) tui_resources: tui::Resources,
    pub(super) lazy_skill_callbacks: HashSet<u32>,
    pub(super) agent_callbacks: HashMap<u32, String>,
    pub(super) callback_exports: HashSet<&'static str>,

    pub(super) next_model_inference_rep: u32,
    pub(super) model_inferences: HashMap<u32, ModelInference>,

    pub(super) dropped_model_inferences: Vec<ModelInference>,

    pub(super) next_mcp_operation_rep: u32,
    pub(super) mcp_operations: HashMap<u32, McpOperation>,
    pub(super) dropped_mcp_operations: Vec<McpOperation>,
    pub(super) usage_queries: Vec<(
        tokio_util::sync::CancellationToken,
        tokio::task::JoinHandle<()>,
    )>,

    pub(super) next_agent_run_rep: u32,
    pub(super) agent_runs: HashMap<u32, AgentRun>,
    pub(super) dropped_agent_runs: Vec<AgentRun>,

    pub(super) next_state_cursor_rep: u32,
    pub(super) state_cursors: HashMap<u32, StateCursor>,

    pub(super) next_tool_snapshot_rep: u32,
    pub(super) tool_snapshots: HashMap<u32, (u32, crate::ToolInvocation)>,
    pub(super) next_tool_predecessor_rep: u32,
    pub(super) tool_predecessors:
        HashMap<u32, (u32, mimir_tools::PinnedTool, crate::ToolInvocation)>,
    pub(super) limits: GuestLimits,
    pub(super) plugin_id: String,
    /// The manifest's human-readable name, else the id.
    pub(super) plugin_name: String,
    pub(super) configuration: String,
    pub(super) activation: Option<GuestActivation>,
    next_call_context: u32,
    pub(super) call_contexts: HashMap<u32, GuestCallContext>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct GuestContributionHandlers {
    pub(super) lazy_skill: Option<GuestLazySkillCallback>,
    pub(super) human_command: Option<GuestHumanCommandCallback>,
    pub(super) model_provider: Option<GuestProviderCallback>,
}

type ToolChecks = Arc<Mutex<Vec<(String, Option<mimir_tools::ToolGeneration>)>>>;

#[derive(Clone)]
pub(super) struct GuestActivation {
    pub(super) prompt_owner: mimir_tools::prompt_context::PromptOwner,
    pub(super) context: OperationContext,
    pub(super) activation_id: String,
    pub(super) runtime: tokio::runtime::Handle,
    pub(super) gate: mimir_runtime::UseGate,
    pub(super) publication: Arc<AtomicBool>,
    pub(super) published: Arc<tokio::sync::Notify>,
    pub(super) service_work: tokio::sync::watch::Sender<usize>,
    pub(super) mount_failure: MountFailure,

    pub(super) diagnostics: Option<DiagnosticsService>,
    pub(super) host_system: Option<HostSystemService>,
    pub(super) model_runtime: Option<ModelRuntimeService>,
    pub(super) provider_catalog: Option<ProviderCatalogService>,
    pub(super) session_control: Option<crate::session_control::SessionControlService>,

    pub(super) mcp_runtime: Option<McpRuntimeService>,
    pub(super) tui_broker: Option<TuiBrokerService>,

    pub(super) usage_query: Option<crate::UsageQueryService>,
    pub(super) bus: super::bus::BusEndpoints,

    pub(super) plugin_state: Option<PluginStateService>,
    pub(super) prompt_context: Option<mimir_tools::prompt_context::PromptContextRegistry>,

    pub(super) contribution_handlers: Arc<Mutex<GuestContributionHandlers>>,

    pub(super) agent_runtime: Option<AgentRuntimeService>,

    pub(super) interception: Option<AgentInterceptionService>,
    pub(super) instance: Arc<Mutex<Option<super::driver::Driver>>>,

    pub(super) next_operation: Arc<AtomicU64>,
    pub(super) recovery_ledger: Arc<Mutex<GuestRecoveryLedger>>,
    pub(super) registered_interception_handlers: Arc<Mutex<HashSet<GuestAgentInterceptorCallback>>>,

    pub(super) human_commands: Option<HumanCommandsService>,

    pub(super) tool_catalog: Option<ToolCatalogService>,
    pub(super) tool_mutations: Arc<Mutex<Vec<ToolCatalogMutation>>>,

    pub(super) tool_checks: ToolChecks,
}

impl GuestActivation {
    pub(super) fn tool_owner(&self) -> mimir_tools::ToolOwner {
        mimir_tools::ToolOwner::new(format!(
            "mimir.plugin.{}.{}",
            self.context.plugin_id(),
            self.activation_id
        ))
    }

    pub(super) fn interceptor(&self) -> GuestInterceptor {
        GuestInterceptor {
            mount_failure: self.mount_failure.clone(),
            instance: Arc::clone(&self.instance),
        }
    }
}

/// Authority belongs to one invocation, including its downstream continuations.
pub(super) struct GuestCallContext {
    pub(super) operation: OperationContext,
    pub(super) tool_context: Option<mimir_tools::ToolContext>,

    pub(super) tool_generation: Option<mimir_tools::ToolGeneration>,
    pub(super) model_next: Option<GuestModelStreamNext>,
    pub(super) tool_next: Option<GuestToolExecutionNext>,
    pub(super) command_generation: Option<u64>,
}
