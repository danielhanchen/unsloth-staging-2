// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{
    Arc, AtomicBool, Future, GuestHumanCommandCallback, GuestInterceptor, GuestStore, Pin,
    Resource, ServiceKey, human_commands,
    store::{OwnedRegistration, RegistrationCompletion},
};

pub(super) struct RegisteredCommand {
    pub(super) name: String,
    generation: u64,
    pub(super) closing: OwnedRegistration,
}

impl GuestStore {
    fn register_command(
        &mut self,
        descriptor: human_commands::Descriptor,
        expected: Option<u64>,
    ) -> Result<Resource<human_commands::Registration>, String> {
        let command_name = descriptor.name.clone();
        let activation = self.activation().clone();
        let handler = activation
            .contribution_handlers
            .lock()
            .map_err(|_| "guest contribution handlers are unavailable")?
            .human_command
            .ok_or("guest did not export a Human Command handler")?;
        let service = activation
            .human_commands
            .as_ref()
            .ok_or("Human Commands service is unavailable")?;
        let registration = (service.register)(
            self.plugin_id.clone(),
            activation.activation_id.clone(),
            handler,
            descriptor,
            expected,
            activation.interceptor(),
            activation.gate.clone(),
            Arc::clone(&activation.publication),
        )?;
        let generation = registration.generation();
        let recovery_id = activation
            .recovery_ledger
            .lock()
            .map_err(|_| "guest recovery ledger is unavailable")?
            .push(
                format!("guest command generation {generation}"),
                move || registration.retire(),
            );
        let rep = self.next_callback_rep();
        self.commands.insert(
            rep,
            RegisteredCommand {
                name: command_name,
                generation,
                closing: OwnedRegistration::new(recovery_id),
            },
        );
        Ok(Resource::new_own(rep))
    }

    fn close_command(&mut self, rep: u32) -> Result<RegistrationCompletion, String> {
        let activation = self.activation().clone();
        let (completion, started) = self
            .commands
            .get_mut(&rep)
            .ok_or("unknown command registration")?
            .closing
            .begin_close(
                &activation.recovery_ledger,
                Some("command registration has no recovery"),
            )?;
        // The owned task drives the drain even if the guest cancels or drops its close wait.
        if started {
            self.track_retirement(completion.clone());
        }
        Ok(completion)
    }
}

impl human_commands::Host for GuestStore {
    fn add(
        &mut self,
        descriptor: human_commands::Descriptor,
    ) -> Result<Resource<human_commands::Registration>, String> {
        self.register_command(descriptor, None)
    }
}

impl human_commands::HostRegistration for GuestStore {
    fn replace(
        &mut self,
        handle: Resource<human_commands::Registration>,
        descriptor: human_commands::Descriptor,
    ) -> Result<Resource<human_commands::Registration>, String> {
        let registration = self
            .commands
            .get(&handle.rep())
            .ok_or("unknown command registration")?;
        if registration.closing.is_closing() {
            return Err("command registration is closed".into());
        }
        self.register_command(descriptor, Some(registration.generation))
    }

    fn drop(&mut self, handle: Resource<human_commands::Registration>) -> wasmtime::Result<()> {
        drop(
            self.close_command(handle.rep())
                .map_err(wasmtime::Error::msg)?,
        );
        self.commands.remove(&handle.rep());
        Ok(())
    }
}

impl human_commands::HostRegistrationWithStore<GuestStore>
    for wasmtime::component::HasSelf<GuestStore>
{
    async fn close(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        handle: Resource<human_commands::Registration>,
        context: super::CallContext,
    ) -> Result<(), String> {
        let (completion, operation) = accessor.with(|mut access| {
            let store = access.get();
            let registration = store
                .commands
                .get(&handle.rep())
                .ok_or("unknown command registration")?;
            if store.call_context(&context)?.command_generation == Some(registration.generation) {
                return Err(
                    "a command cannot await its own closure; drop its registration instead"
                        .to_string(),
                );
            }
            let operation = store.call_context(&context)?.operation.clone();
            Ok::<_, String>((store.close_command(handle.rep())?, operation))
        })?;
        tokio::select! { result = completion => result, () = operation.cancelled() => Err("command close wait cancelled".into()) }
    }
}

pub const HUMAN_COMMANDS_SERVICE: ServiceKey<HumanCommandsService> =
    ServiceKey::new("mimir.human-commands");

pub use human_commands::{
    Argument as HumanCommandArgument, Availability as HumanCommandAvailability,
    Descriptor as HumanCommandDescriptor,
};

#[derive(Clone, Debug)]
pub struct HumanCommandInvocation {
    pub id: Arc<str>,
    pub session_id: Option<Arc<str>>,
    pub deadline: Option<tokio::time::Instant>,
}

type CommandRetirement = Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'static>>;
type CommandRegistrar = Arc<
    dyn Fn(
            String,
            String,
            GuestHumanCommandCallback,
            HumanCommandDescriptor,
            Option<u64>,
            GuestInterceptor,
            mimir_runtime::UseGate,
            Arc<AtomicBool>,
        ) -> Result<HumanCommandRegistration, String>
        + Send
        + Sync,
>;

#[derive(Clone)]
pub struct HumanCommandsService {
    pub(super) register: CommandRegistrar,
}

impl std::fmt::Debug for HumanCommandsService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("HumanCommandsService")
            .finish_non_exhaustive()
    }
}

impl HumanCommandsService {
    #[must_use]
    pub fn new<F>(register: F) -> Self
    where
        F: Fn(
                String,
                String,
                GuestHumanCommandCallback,
                HumanCommandDescriptor,
                Option<u64>,
                GuestInterceptor,
                mimir_runtime::UseGate,
                Arc<AtomicBool>,
            ) -> Result<HumanCommandRegistration, String>
            + Send
            + Sync
            + 'static,
    {
        Self {
            register: Arc::new(register),
        }
    }
}

pub struct HumanCommandRegistration {
    generation: u64,
    retire: Box<dyn FnOnce() -> CommandRetirement + Send + 'static>,
}

impl HumanCommandRegistration {
    #[must_use]
    pub fn new<F, Fut>(generation: u64, retire: F) -> Self
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = Result<(), String>> + Send + 'static,
    {
        Self {
            generation,
            retire: Box::new(move || Box::pin(retire())),
        }
    }

    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub(super) fn retire(self) -> CommandRetirement {
        (self.retire)()
    }
}
