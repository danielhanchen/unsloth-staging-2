// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{
    Arc, AtomicBool, GuestAgentInterceptorCallback, GuestInterceptor, GuestRecoveryLedger,
    GuestStore, Mutex, Resource, ServiceKey, agent_types,
    store::{OwnedRegistration, RegistrationCompletion},
    tool_catalog,
};

use std::collections::{HashMap, HashSet};

#[derive(Default)]
pub(super) struct ToolRegistrationState {
    generations: Vec<u64>,
    cleanup: OwnedRegistration,
}

pub(super) struct RegisteredToolBatch {
    pub(super) state: Arc<Mutex<ToolRegistrationState>>,
}

pub(super) struct RegisteredToolSuppression {
    cleanup: OwnedRegistration,
}

impl GuestStore {
    fn publish_tools(
        &mut self,
        contributions: Vec<tool_catalog::Contribution>,
        expected: Option<&[mimir_tools::ToolGeneration]>,
    ) -> Result<Resource<tool_catalog::Registration>, String> {
        if contributions.is_empty() {
            return Err("tool publication must contain at least one contribution".into());
        }
        if self.activation().tool_catalog.is_none() {
            return Err("Tool Catalog service is unavailable".into());
        }
        if contributions.len() > 64 {
            return Err("tool publication exceeds the 64-tool limit".into());
        }
        if let Some(expected) = expected
            && expected.len() != contributions.len()
        {
            return Err("tool replacement must preserve the registration batch size".into());
        }
        for contribution in &contributions {
            self.agent_callback_id(&contribution.callback)?;
            self.require_interceptor_export(agent_types::Point::ToolExecution)?;
        }
        let activation = self.activation().clone();
        let state = Arc::new(Mutex::new(ToolRegistrationState::default()));
        let mut mutations = Vec::with_capacity(contributions.len());
        for (index, contribution) in contributions.into_iter().enumerate() {
            mutations.push(ToolCatalogMutation {
                callback: GuestAgentInterceptorCallback(contribution.callback.rep()),
                descriptor: contribution.descriptor,
                expected: expected.map(|values| values[index]).or_else(|| {
                    contribution
                        .expected_generation
                        .map(mimir_tools::ToolGeneration::from_raw)
                }),
                pin_predecessor: contribution.pin_predecessor,
                predecessor: Arc::new(Mutex::new(None)),

                generation: Arc::new(Mutex::new(None)),
                registration: Arc::clone(&state),
            });
        }
        let rep = self.next_callback_rep();
        self.tool_registrations.insert(
            rep,
            RegisteredToolBatch {
                state: Arc::clone(&state),
            },
        );
        if activation.publication.load(super::Ordering::Acquire) {
            let result = activation
                .tool_catalog
                .as_ref()
                .ok_or("Tool Catalog service is unavailable")?
                .commit(
                    activation.tool_owner(),
                    mutations,
                    Vec::new(),
                    &activation.interceptor(),
                    &activation.gate,
                    &activation.publication,
                );
            let registrations = match result {
                Ok(registrations) => registrations,
                Err(error) => {
                    self.tool_registrations.remove(&rep);
                    return Err(error);
                }
            };
            retain_tool_registrations(&activation.recovery_ledger, registrations)?;
        } else {
            let mut staged = activation
                .tool_mutations
                .lock()
                .map_err(|_| "guest tool mutation set is unavailable".to_string())?;
            let mut names = HashSet::with_capacity(mutations.len());
            for mutation in &mutations {
                if !names.insert(mutation.descriptor.name.as_str())
                    || staged
                        .iter()
                        .any(|existing| existing.descriptor.name == mutation.descriptor.name)
                {
                    self.tool_registrations.remove(&rep);
                    return Err(format!(
                        "Activation stages tool `{}` more than once",
                        mutation.descriptor.name
                    ));
                }
            }
            staged.extend(mutations);
        }
        Ok(Resource::new_own(rep))
    }

    fn close_tools(&mut self, rep: u32) -> Result<RegistrationCompletion, String> {
        let state = self
            .tool_registrations
            .get(&rep)
            .ok_or("unknown tool registration")?
            .state
            .clone();

        let activation = self.activation().clone();
        if !activation.publication.load(super::Ordering::Acquire) {
            activation
                .tool_mutations
                .lock()
                .map_err(|_| "guest tool mutation set is unavailable")?
                .retain(|mutation| !Arc::ptr_eq(&mutation.registration, &state));
        }
        let (completion, started) = state
            .lock()
            .map_err(|_| "tool registration is unavailable")?
            .cleanup
            .begin_close(&activation.recovery_ledger, None)?;
        if started {
            self.track_retirement(completion.clone());
        }
        Ok(completion)
    }

    fn close_suppression(&mut self, rep: u32) -> Result<RegistrationCompletion, String> {
        let activation = self.activation().clone();
        let (completion, started) = self
            .tool_suppressions
            .get_mut(&rep)
            .ok_or("unknown tool suppression")?
            .cleanup
            .begin_close(
                &activation.recovery_ledger,
                Some("tool suppression has no recovery"),
            )?;
        if started {
            self.track_retirement(completion.clone());
        }
        Ok(completion)
    }
}

impl tool_catalog::Host for GuestStore {
    fn inspect(&mut self, name: String) -> Option<tool_catalog::Inspection> {
        let activation = self.activation();
        let inspection = activation
            .tool_catalog
            .as_ref()
            .and_then(|service| service.catalog.inspect(&name));
        if !activation.publication.load(super::Ordering::Acquire) {
            activation
                .tool_checks
                .lock()
                .expect("guest Tool Catalog checks are available")
                .push((
                    name,
                    inspection
                        .as_ref()
                        .map(mimir_tools::ToolInspection::generation),
                ));
        }
        inspection.map(|inspection| tool_catalog::Inspection {
            generation: inspection.generation().get(),
        })
    }

    fn publish(
        &mut self,
        contributions: Vec<tool_catalog::Contribution>,
    ) -> Result<Resource<tool_catalog::Registration>, String> {
        self.publish_tools(contributions, None)
    }

    fn suppress(&mut self, name: String) -> Result<Resource<tool_catalog::Suppression>, String> {
        let activation = self.activation().clone();
        let catalog = activation
            .tool_catalog
            .as_ref()
            .ok_or("Tool Catalog service is unavailable")?
            .catalog
            .clone();
        let owner = activation.tool_owner();
        let publication = (!activation.publication.load(super::Ordering::Acquire))
            .then(|| Arc::clone(&activation.publication));
        let suppression = catalog
            .suppress(owner.clone(), name, publication)
            .map_err(|error| error.to_string())?;
        let generation = suppression.generation();
        let recovery_id = activation
            .recovery_ledger
            .lock()
            .map_err(|_| "guest recovery ledger is unavailable")?
            .push(
                format!("tool suppression {generation}"),
                move || async move {
                    catalog
                        .withdraw_suppression(&owner, generation)
                        .await
                        .map_err(|error| error.to_string())
                },
            );
        let rep = self.next_callback_rep();
        self.tool_suppressions.insert(
            rep,
            RegisteredToolSuppression {
                cleanup: OwnedRegistration::new(recovery_id),
            },
        );
        Ok(Resource::new_own(rep))
    }
}

impl tool_catalog::HostRegistration for GuestStore {
    fn generations(&mut self, handle: Resource<tool_catalog::Registration>) -> Vec<u64> {
        self.tool_registrations
            .get(&handle.rep())
            .and_then(|registration| {
                registration
                    .state
                    .lock()
                    .ok()
                    .map(|state| state.generations.clone())
            })
            .unwrap_or_default()
    }

    fn replace(
        &mut self,
        handle: Resource<tool_catalog::Registration>,
        contributions: Vec<tool_catalog::Contribution>,
    ) -> Result<Resource<tool_catalog::Registration>, String> {
        let generations = self
            .tool_registrations
            .get(&handle.rep())
            .ok_or("unknown tool registration")?
            .state
            .lock()
            .map_err(|_| "tool registration is unavailable")?
            .generations
            .iter()
            .copied()
            .map(mimir_tools::ToolGeneration::from_raw)
            .collect::<Vec<_>>();
        if generations.is_empty() {
            return Err("tool registration is not published yet".into());
        }
        let replacement = self.publish_tools(contributions, Some(&generations))?;
        drop(self.close_tools(handle.rep())?);
        Ok(replacement)
    }

    fn drop(&mut self, handle: Resource<tool_catalog::Registration>) -> wasmtime::Result<()> {
        drop(
            self.close_tools(handle.rep())
                .map_err(wasmtime::Error::msg)?,
        );
        self.tool_registrations.remove(&handle.rep());
        Ok(())
    }
}

impl tool_catalog::HostRegistrationWithStore<GuestStore>
    for wasmtime::component::HasSelf<GuestStore>
{
    async fn close(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        handle: Resource<tool_catalog::Registration>,
        context: super::CallContext,
    ) -> Result<(), String> {
        let (operation, closes_own_generation) = accessor.with(|mut access| {
            let store = access.get();
            let call = store.call_context(&context)?;
            let operation = call.operation.clone();
            let generation = call.tool_generation;
            let closes_own_generation = store
                .tool_registrations
                .get(&handle.rep())
                .and_then(|registration| registration.state.lock().ok())
                .is_some_and(|state| {
                    generation
                        .is_some_and(|generation| state.generations.contains(&generation.get()))
                });
            Ok::<_, String>((operation, closes_own_generation))
        })?;
        if closes_own_generation {
            return Err("a tool callback cannot await its own registration closure; drop the registration instead".into());
        }
        let completion = accessor.with(|mut access| access.get().close_tools(handle.rep()))?;
        tokio::select! { result = completion => result, () = operation.cancelled() => Err("tool registration close wait cancelled".into()) }
    }
}

impl tool_catalog::HostSuppression for GuestStore {
    fn drop(&mut self, handle: Resource<tool_catalog::Suppression>) -> wasmtime::Result<()> {
        drop(
            self.close_suppression(handle.rep())
                .map_err(wasmtime::Error::msg)?,
        );
        self.tool_suppressions.remove(&handle.rep());
        Ok(())
    }
}

impl tool_catalog::HostSuppressionWithStore<GuestStore>
    for wasmtime::component::HasSelf<GuestStore>
{
    async fn close(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        handle: Resource<tool_catalog::Suppression>,
        context: super::CallContext,
    ) -> Result<(), String> {
        let (completion, operation) = accessor.with(|mut access| {
            let store = access.get();
            let operation = store.call_context(&context)?.operation.clone();
            Ok::<_, String>((store.close_suppression(handle.rep())?, operation))
        })?;
        tokio::select! { result = completion => result, () = operation.cancelled() => Err("tool suppression close wait cancelled".into()) }
    }
}

pub const TOOL_CATALOG_SERVICE: ServiceKey<ToolCatalogService> =
    ServiceKey::new("mimir.tools.catalog");
pub use tool_catalog::Descriptor as ToolCatalogDescriptor;

pub struct ToolCatalogMutation {
    pub callback: GuestAgentInterceptorCallback,
    pub descriptor: ToolCatalogDescriptor,
    pub expected: Option<mimir_tools::ToolGeneration>,
    pub pin_predecessor: bool,
    pub predecessor: Arc<Mutex<Option<mimir_tools::PinnedTool>>>,

    pub generation: Arc<Mutex<Option<mimir_tools::ToolGeneration>>>,
    pub(super) registration: Arc<Mutex<ToolRegistrationState>>,
}

type ToolBuilder = Arc<
    dyn Fn(
            ToolCatalogMutation,
            GuestInterceptor,
            mimir_runtime::UseGate,
            Arc<AtomicBool>,
        ) -> Result<
            (
                Arc<dyn mimir_tools::Tool>,
                Arc<Mutex<Option<mimir_tools::PinnedTool>>>,
            ),
            String,
        > + Send
        + Sync,
>;
#[derive(Clone)]
pub struct ToolCatalogService {
    pub(super) catalog: mimir_tools::ToolCatalog,
    build: ToolBuilder,
}
impl std::fmt::Debug for ToolCatalogService {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolCatalogService").finish_non_exhaustive()
    }
}
impl ToolCatalogService {
    #[must_use]
    pub fn new<B>(catalog: mimir_tools::ToolCatalog, build: B) -> Self
    where
        B: Fn(
                ToolCatalogMutation,
                GuestInterceptor,
                mimir_runtime::UseGate,
                Arc<AtomicBool>,
            ) -> Result<
                (
                    Arc<dyn mimir_tools::Tool>,
                    Arc<Mutex<Option<mimir_tools::PinnedTool>>>,
                ),
                String,
            > + Send
            + Sync
            + 'static,
    {
        Self {
            catalog,
            build: Arc::new(build),
        }
    }
    pub(super) fn commit(
        &self,
        owner: mimir_tools::ToolOwner,
        mutations: Vec<ToolCatalogMutation>,
        checks: Vec<(String, Option<mimir_tools::ToolGeneration>)>,
        guest: &GuestInterceptor,
        gate: &mimir_runtime::UseGate,
        publication: &Arc<AtomicBool>,
    ) -> Result<Vec<ToolCatalogRegistration>, String> {
        let mut batch = self.catalog.begin_batch(owner);
        for (name, expected) in checks {
            batch.check(name, expected);
        }
        let mut built = Vec::with_capacity(mutations.len());
        for mutation in mutations {
            let expected = mutation.expected;
            let pin = mutation.pin_predecessor;
            let registration = Arc::clone(&mutation.registration);

            let generation = Arc::clone(&mutation.generation);
            let (tool, predecessor) = (self.build)(
                mutation,
                guest.clone(),
                gate.clone(),
                Arc::clone(publication),
            )?;
            match expected {
                Some(expected) => batch.takeover(expected, tool, pin),
                None => batch.add(tool),
            }
            .map_err(|error| error.to_string())?;
            built.push((predecessor, generation, registration));
        }
        let committed = batch.commit().map_err(|error| error.to_string())?;
        let mut registrations = Vec::with_capacity(committed.len());
        for (committed, (predecessor, generation, state)) in committed.into_iter().zip(built) {
            let (contribution, pin) = committed.into_parts();
            *generation
                .lock()
                .map_err(|_| "guest tool generation is unavailable")? =
                Some(contribution.generation());
            *predecessor
                .lock()
                .map_err(|_| "guest predecessor pin is unavailable")? = pin;
            state
                .lock()
                .map_err(|_| "tool registration is unavailable")?
                .generations
                .push(contribution.generation().get());
            registrations.push(ToolCatalogRegistration {
                catalog: self.catalog.clone(),
                contribution,
                state,
            });
        }
        Ok(registrations)
    }
}

pub struct ToolCatalogRegistration {
    catalog: mimir_tools::ToolCatalog,
    contribution: mimir_tools::ToolContribution,
    state: Arc<Mutex<ToolRegistrationState>>,
}
impl ToolCatalogRegistration {
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.contribution.generation().get()
    }
    pub(super) async fn retire(self) -> Result<(), String> {
        self.catalog
            .withdraw(self.contribution.owner(), self.contribution.generation())
            .await
            .map_err(|error| error.to_string())
    }
}

pub(super) fn retain_tool_registrations(
    ledger: &Arc<Mutex<GuestRecoveryLedger>>,
    registrations: Vec<ToolCatalogRegistration>,
) -> Result<(), String> {
    let mut ids: HashMap<usize, (Arc<Mutex<ToolRegistrationState>>, Vec<u64>)> = HashMap::new();
    let mut ledger = ledger
        .lock()
        .map_err(|_| "guest recovery ledger is unavailable")?;
    for registration in registrations {
        let key = Arc::as_ptr(&registration.state) as usize;
        let state = Arc::clone(&registration.state);
        let generation = registration.generation();
        let id = ledger.push(
            format!("guest tool generation {generation}"),
            move || async move { registration.retire().await },
        );
        ids.entry(key)
            .or_insert_with(|| (state, Vec::new()))
            .1
            .push(id);
    }
    drop(ledger);
    for (_, (state, new_ids)) in ids {
        state
            .lock()
            .map_err(|_| "tool registration is unavailable")?
            .cleanup
            .extend(new_ids);
    }
    Ok(())
}
