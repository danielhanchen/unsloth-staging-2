// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{
    Arc, Future, GuestInterceptor, GuestStore, Pin, Resource, ServiceKey, agent_types, bindings,
};
use tokio_util::sync::CancellationToken;

use bindings::exports::mimir::model_provider::provider_handler;
pub(crate) use bindings::mimir::model_provider::provider_catalog as wit;

pub const PROVIDER_CATALOG_SERVICE: ServiceKey<ProviderCatalogService> =
    ServiceKey::new("mimir.model-provider-catalog");

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct GuestProviderCallback(pub u32);

#[derive(Clone, Debug)]
pub struct ProviderCallContext {
    pub workspace_id: String,
    pub session_id: Option<String>,
    pub conversation_revision: Option<u64>,
    pub operation_id: String,
    pub deadline: Option<tokio::time::Instant>,
    pub cancellation: CancellationToken,
}

pub struct GuestProviderExecution {
    pub events: tokio::sync::mpsc::Receiver<agent_types::ModelStreamEvent>,
    pub outcome: tokio::sync::oneshot::Receiver<provider_handler::Outcome>,
}

#[derive(Clone)]
pub struct GuestProvider {
    callback: GuestProviderCallback,
    interceptor: GuestInterceptor,
}

impl GuestProvider {
    #[must_use]
    pub fn new(callback: GuestProviderCallback, interceptor: GuestInterceptor) -> Self {
        Self {
            callback,
            interceptor,
        }
    }

    pub async fn infer(
        &self,
        request: agent_types::ModelRequest,
        context: ProviderCallContext,
    ) -> Result<GuestProviderExecution, String> {
        let endpoint = self.interceptor.endpoint()?;
        let callback = self.callback;
        let cancellation = context.cancellation.clone();
        endpoint
            .call(
                super::driver::Invocation {
                    point: "model-provider",
                    session_id: context.session_id.clone().map(Into::into),
                    deadline: context.deadline,
                    cancel: context.cancellation,
                    ..Default::default()
                },
                move |bindings, accessor, call_context| {
                    Box::pin(async move {
                        let response = bindings
                            .callbacks
                            .provider()?
                            .call_infer(
                                accessor,
                                Resource::new_borrow(callback.0),
                                call_context,
                                provider_handler::Invocation {
                                    workspace_id: context.workspace_id,
                                    session_id: context.session_id,
                                    conversation_revision: context.conversation_revision,
                                    operation_id: context.operation_id,
                                },
                                request,
                            )
                            .await?
                            .map_err(wasmtime::Error::msg)?;
                        let (events, receiver) = tokio::sync::mpsc::channel(64);
                        let (closed, _stream_closed) = tokio::sync::oneshot::channel();
                        let (finished, outcome) = tokio::sync::oneshot::channel();
                        accessor.with(|mut access| {
                            response
                                .events
                                .pipe(&mut access, super::stream::EventSink::new(events, closed))?;
                            response
                                .completion
                                .pipe(&mut access, super::stream::Completion(Some(finished)))
                        })?;
                        Ok(Ok(GuestProviderExecution {
                            events: receiver,
                            outcome,
                        }))
                    })
                },
            )
            .await
            .inspect_err(|_| cancellation.cancel())
    }
}

type RegistrationFuture =
    Pin<Box<dyn Future<Output = Result<ProviderContributionRegistration, String>> + Send>>;
type ProviderRegistrar = Arc<
    dyn Fn(String, String, String, Vec<wit::Model>, GuestProvider) -> RegistrationFuture
        + Send
        + Sync,
>;
type NativeProviderRegistrar =
    Arc<dyn Fn(String, String, String, wit::NativeProvider) -> RegistrationFuture + Send + Sync>;

#[derive(Clone)]
pub struct ProviderCatalogService {
    register: ProviderRegistrar,
    register_native: NativeProviderRegistrar,
}

impl std::fmt::Debug for ProviderCatalogService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ProviderCatalogService")
            .finish_non_exhaustive()
    }
}

impl ProviderCatalogService {
    #[must_use]
    pub fn new<F, Fut>(register: F) -> Self
    where
        F: Fn(String, String, String, Vec<wit::Model>, GuestProvider) -> Fut
            + Send
            + Sync
            + 'static,
        Fut: Future<Output = Result<ProviderContributionRegistration, String>> + Send + 'static,
    {
        Self {
            register: Arc::new(move |plugin, activation, provider, models, callback| {
                Box::pin(register(plugin, activation, provider, models, callback))
            }),
            register_native: Arc::new(|_, _, _, _| {
                Box::pin(async { Err("native provider registration is unavailable".into()) })
            }),
        }
    }

    #[must_use]
    pub fn with_native<F, Fut, N, NFut>(register: F, register_native: N) -> Self
    where
        F: Fn(String, String, String, Vec<wit::Model>, GuestProvider) -> Fut
            + Send
            + Sync
            + 'static,
        Fut: Future<Output = Result<ProviderContributionRegistration, String>> + Send + 'static,
        N: Fn(String, String, String, wit::NativeProvider) -> NFut + Send + Sync + 'static,
        NFut: Future<Output = Result<ProviderContributionRegistration, String>> + Send + 'static,
    {
        Self {
            register: Arc::new(move |plugin, activation, provider, models, callback| {
                Box::pin(register(plugin, activation, provider, models, callback))
            }),
            register_native: Arc::new(move |plugin, activation, provider, spec| {
                Box::pin(register_native(plugin, activation, provider, spec))
            }),
        }
    }
}

type MutationFuture = Pin<Box<dyn Future<Output = Result<(), String>> + Send>>;
type ProviderMutation = Arc<dyn Fn(Vec<wit::Model>) -> MutationFuture + Send + Sync>;
type NativeProviderMutation = Arc<dyn Fn(wit::NativeProvider) -> MutationFuture + Send + Sync>;
type ProviderRetirement = Pin<Box<dyn Future<Output = Result<(), String>> + Send>>;

pub struct ProviderContributionRegistration {
    generation: u64,
    replace_models: ProviderMutation,
    replace_native: NativeProviderMutation,
    retire: Option<Box<dyn FnOnce() -> ProviderRetirement + Send>>,
}

impl ProviderContributionRegistration {
    #[must_use]
    pub fn new<R, RFut, U, UFut>(generation: u64, replace_models: U, retire: R) -> Self
    where
        R: FnOnce() -> RFut + Send + 'static,
        RFut: Future<Output = Result<(), String>> + Send + 'static,
        U: Fn(Vec<wit::Model>) -> UFut + Send + Sync + 'static,
        UFut: Future<Output = Result<(), String>> + Send + 'static,
    {
        Self {
            generation,
            replace_models: Arc::new(move |models| Box::pin(replace_models(models))),
            replace_native: Arc::new(|_| {
                Box::pin(async { Err("registration is not native-backed".into()) })
            }),
            retire: Some(Box::new(move || Box::pin(retire()))),
        }
    }

    #[must_use]
    pub fn new_native<R, RFut, U, UFut>(generation: u64, replace_native: U, retire: R) -> Self
    where
        R: FnOnce() -> RFut + Send + 'static,
        RFut: Future<Output = Result<(), String>> + Send + 'static,
        U: Fn(wit::NativeProvider) -> UFut + Send + Sync + 'static,
        UFut: Future<Output = Result<(), String>> + Send + 'static,
    {
        Self {
            generation,
            replace_models: Arc::new(|_| {
                Box::pin(async { Err("registration is not callback-backed".into()) })
            }),
            replace_native: Arc::new(move |provider| Box::pin(replace_native(provider))),
            retire: Some(Box::new(move || Box::pin(retire()))),
        }
    }

    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    fn retire(mut self) -> ProviderRetirement {
        self.retire.take().expect("provider retirement used once")()
    }
}

impl Drop for ProviderContributionRegistration {
    fn drop(&mut self) {
        if let Some(retire) = self.retire.take()
            && let Ok(runtime) = tokio::runtime::Handle::try_current()
        {
            runtime.spawn(retire());
        }
    }
}

pub(super) struct RegisteredProvider {
    replace_models: ProviderMutation,
    replace_native: NativeProviderMutation,
    cleanup: super::store::OwnedRegistration,
}

impl GuestStore {
    fn begin_provider_close(
        &mut self,
        rep: u32,
    ) -> Result<super::store::RegistrationCompletion, String> {
        let activation = self.activation().clone();
        let (completion, started) = self
            .provider_registrations
            .get_mut(&rep)
            .ok_or("unknown provider registration")?
            .cleanup
            .begin_close(
                &activation.recovery_ledger,
                Some("provider registration has no recovery"),
            )?;
        if started {
            self.track_retirement(completion.clone());
        }
        Ok(completion)
    }

    fn retain_provider_registration(
        &mut self,
        registration: ProviderContributionRegistration,
    ) -> Result<Resource<wit::Registration>, String> {
        let generation = registration.generation();
        let replace_models = Arc::clone(&registration.replace_models);
        let replace_native = Arc::clone(&registration.replace_native);
        let recovery_id = self
            .activation()
            .recovery_ledger
            .lock()
            .map_err(|_| "guest recovery ledger is unavailable")?
            .push(
                format!("guest provider generation {generation}"),
                move || registration.retire(),
            );
        let rep = self.next_callback_rep();
        self.provider_registrations.insert(
            rep,
            RegisteredProvider {
                replace_models,
                replace_native,
                cleanup: super::store::OwnedRegistration::new(recovery_id),
            },
        );
        Ok(Resource::new_own(rep))
    }
}

impl wit::Host for GuestStore {}

impl wit::HostRegistration for GuestStore {
    fn drop(&mut self, handle: Resource<wit::Registration>) -> wasmtime::Result<()> {
        drop(
            self.begin_provider_close(handle.rep())
                .map_err(wasmtime::Error::msg)?,
        );
        self.provider_registrations.remove(&handle.rep());
        Ok(())
    }
}

impl wit::HostWithStore<GuestStore> for wasmtime::component::HasSelf<GuestStore> {
    async fn add(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        provider_id: String,
        models: Vec<wit::Model>,
    ) -> Result<Resource<wit::Registration>, String> {
        let (service, plugin_id, activation_id, callback, interceptor) =
            accessor.with(|mut access| {
                let store = access.get();
                let activation = store.activation();
                let callback = activation
                    .contribution_handlers
                    .lock()
                    .map_err(|_| "guest contribution handlers are unavailable")?
                    .model_provider
                    .ok_or("guest did not export a Model Provider handler")?;
                Ok::<_, String>((
                    activation
                        .provider_catalog
                        .clone()
                        .ok_or("Model Provider Catalog service is unavailable")?,
                    store.plugin_id.clone(),
                    activation.activation_id.clone(),
                    callback,
                    activation.interceptor(),
                ))
            })?;
        let registration = (service.register)(
            plugin_id,
            activation_id,
            provider_id,
            models,
            GuestProvider::new(callback, interceptor),
        )
        .await?;
        accessor.with(|mut access| access.get().retain_provider_registration(registration))
    }

    async fn add_native(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        provider_id: String,
        provider: wit::NativeProvider,
    ) -> Result<Resource<wit::Registration>, String> {
        let (service, plugin_id, activation_id) = accessor.with(|mut access| {
            let store = access.get();
            let activation = store.activation();
            Ok::<_, String>((
                activation
                    .provider_catalog
                    .clone()
                    .ok_or("Model Provider Catalog service is unavailable")?,
                store.plugin_id.clone(),
                activation.activation_id.clone(),
            ))
        })?;
        let registration =
            (service.register_native)(plugin_id, activation_id, provider_id, provider).await?;
        accessor.with(|mut access| access.get().retain_provider_registration(registration))
    }
}

impl wit::HostRegistrationWithStore<GuestStore> for wasmtime::component::HasSelf<GuestStore> {
    async fn replace_models(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        handle: Resource<wit::Registration>,
        models: Vec<wit::Model>,
    ) -> Result<(), String> {
        let mutation = accessor.with(|mut access| {
            let registration = access
                .get()
                .provider_registrations
                .get(&handle.rep())
                .ok_or("unknown provider registration")?;
            if registration.cleanup.is_closing() {
                return Err("provider registration is closed".to_string());
            }
            Ok::<_, String>(Arc::clone(&registration.replace_models))
        })?;
        mutation(models).await
    }

    async fn replace_native(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        handle: Resource<wit::Registration>,
        provider: wit::NativeProvider,
    ) -> Result<(), String> {
        let mutation = accessor.with(|mut access| {
            let registration = access
                .get()
                .provider_registrations
                .get(&handle.rep())
                .ok_or("unknown provider registration")?;
            if registration.cleanup.is_closing() {
                return Err("provider registration is closed".to_string());
            }
            Ok::<_, String>(Arc::clone(&registration.replace_native))
        })?;
        mutation(provider).await
    }

    async fn close(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        handle: Resource<wit::Registration>,
        context: super::CallContext,
    ) -> Result<(), String> {
        let (completion, operation) = accessor.with(|mut access| {
            let store = access.get();
            let operation = store.call_context(&context)?.operation.clone();
            Ok::<_, String>((store.begin_provider_close(handle.rep())?, operation))
        })?;
        tokio::select! {
            result = completion => result,
            () = operation.cancelled() => Err("provider close wait cancelled".into()),
        }
    }
}
