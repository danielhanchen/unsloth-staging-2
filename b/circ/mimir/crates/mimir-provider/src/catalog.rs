// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! One inference stays pinned to the provider generation it resolved; no lock is held during discovery or calls.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use mimir_types::{MimirError, Result};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

use crate::{
    CompletionRequest, CompletionStream, Provider, ProviderCacheHintPolicy, ProviderCapabilities,
};
const CLEANUP_SETTLE_TIMEOUT: Duration = Duration::from_secs(5);
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelDescriptor {
    pub id: String,
    pub name: Option<String>,
    pub context_window: Option<u64>,
    /// Whether the running server reported this window itself, so that it holds
    /// to the last token.
    pub context_window_measured: bool,
    pub max_output_tokens: Option<u32>,
    pub capabilities: ProviderCapabilities,
    pub thinking_level_map: Option<crate::registry::ThinkingLevelMap>,
    pub thinking_toggle: bool,
    pub cache_hints: ProviderCacheHintPolicy,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogModel {
    pub id: String,
    pub provider_id: String,
    pub provider_display_name: String,
    pub owner: String,
    pub generation: u64,
    pub revision: u64,
    pub model: ModelDescriptor,
}

/// Kept out of [`CompletionRequest`] so serializers cannot put workspace or session identity on the wire.
#[derive(Clone, Debug)]
pub struct InvocationContext {
    pub workspace: PathBuf,
    pub workspace_id: String,
    pub session_id: Option<String>,
    pub conversation_revision: Option<u64>,
    pub operation_id: String,
    pub deadline: Option<tokio::time::Instant>,
    pub cancellation: CancellationToken,
}

#[async_trait]
pub trait ProviderFactory: std::any::Any + Send + Sync {
    /// Whether existing pins can continue executing on the previous factory.
    fn preserves_execution_of(&self, _previous: &dyn ProviderFactory) -> bool {
        false
    }

    fn display_name(&self) -> Option<&str> {
        None
    }

    async fn discover(&self) -> Result<Vec<ModelDescriptor>>;

    /// Start exactly one inference. Implementations must observe context cancellation.
    async fn start(
        &self,
        request: CompletionRequest,
        context: InvocationContext,
    ) -> Result<CompletionStream>;
}

pub struct NativeProviderFactory {
    models: Vec<(ModelDescriptor, Arc<dyn Provider>)>,
}

impl NativeProviderFactory {
    #[must_use]
    pub fn new(provider: Arc<dyn Provider>, models: Vec<String>) -> Self {
        let models = models
            .into_iter()
            .zip(std::iter::repeat(provider))
            .map(|(id, provider)| {
                let descriptor = ModelDescriptor {
                    context_window: Some(provider.context_window(&id)),
                    context_window_measured: false,
                    capabilities: provider.capabilities(&id),
                    thinking_level_map: None,
                    thinking_toggle: false,
                    id,
                    name: None,
                    max_output_tokens: None,
                    cache_hints: provider.cache_hint_policy(),
                };
                (descriptor, provider)
            })
            .collect();
        Self { models }
    }

    #[must_use]
    pub fn from_models(models: Vec<(ModelDescriptor, Arc<dyn Provider>)>) -> Self {
        Self { models }
    }
}

#[async_trait]
impl ProviderFactory for NativeProviderFactory {
    async fn discover(&self) -> Result<Vec<ModelDescriptor>> {
        Ok(self
            .models
            .iter()
            .map(|(descriptor, _)| descriptor.clone())
            .collect())
    }

    async fn start(
        &self,
        request: CompletionRequest,
        context: InvocationContext,
    ) -> Result<CompletionStream> {
        let provider = self
            .models
            .iter()
            .find(|(descriptor, _)| descriptor.id == request.model)
            .map(|(_, provider)| provider)
            .ok_or_else(|| {
                MimirError::Provider(format!("model `{}` is unavailable", request.model))
            })?;
        let completion = provider.complete(request);
        tokio::pin!(completion);
        let mut stream = if let Some(deadline) = context.deadline {
            tokio::select! {
                biased;
                () = context.cancellation.cancelled() => return Err(MimirError::Cancelled),
                () = tokio::time::sleep_until(deadline) => {
                    return Err(MimirError::Provider("provider request deadline expired".into()));
                }
                result = &mut completion => result?,
            }
        } else {
            tokio::select! {
                biased;
                () = context.cancellation.cancelled() => return Err(MimirError::Cancelled),
                result = &mut completion => result?,
            }
        };
        if let Some(transport) = stream.cancellation_token() {
            let context_cancel = context.cancellation.clone();
            tokio::spawn(async move {
                context_cancel.cancelled().await;
                transport.cancel();
            });
        }
        stream.add_cancellation(context.cancellation);
        Ok(stream)
    }
}

/// Does not keep a retired provider admissible; only discovery metadata is pinned.
#[derive(Clone)]
pub struct PinnedModel {
    descriptor: CatalogModel,
    execution_revision: u64,
    entry: Arc<Generation>,
    factory: Arc<dyn ProviderFactory>,
}

impl PinnedModel {
    #[must_use]
    pub fn descriptor(&self) -> &CatalogModel {
        &self.descriptor
    }

    /// Metadata-only changes pass; retirement or factory replacement fails closed.
    pub fn validate(&self) -> Result<()> {
        if !self.entry.accepting.load(Ordering::Acquire) {
            return Err(MimirError::Provider(format!(
                "selected model `{}` provider is retiring",
                self.descriptor.id
            )));
        }
        let snapshot = self
            .entry
            .snapshot
            .read()
            .expect("provider snapshot lock poisoned");
        if snapshot.execution_revision != self.execution_revision {
            return Err(MimirError::Provider(format!(
                "selected model `{}` provider factory snapshot is stale",
                self.descriptor.id
            )));
        }
        Ok(())
    }

    pub async fn infer(
        &self,
        request: CompletionRequest,
        context: InvocationContext,
    ) -> Result<CompletionStream> {
        let lease = self
            .entry
            .admit()
            .ok_or_else(|| MimirError::Provider("selected provider is retiring".into()))?;
        self.validate()?;
        start_inference(
            Arc::clone(&self.entry),
            lease,
            Arc::clone(&self.factory),
            &self.descriptor.model.id,
            request,
            context,
        )
        .await
    }
}

async fn start_inference(
    entry: Arc<Generation>,
    lease: Lease,
    factory: Arc<dyn ProviderFactory>,
    model_id: &str,
    mut request: CompletionRequest,
    mut context: InvocationContext,
) -> Result<CompletionStream> {
    request.model = model_id.to_string();
    let caller_cancel = context.cancellation.clone();
    let call_cancel = CancellationToken::new();
    context.cancellation = call_cancel.clone();
    let retirement = entry.cancellation.clone();
    let start = factory.start(request, context);
    tokio::pin!(start);
    let mut execution = tokio::select! {
        biased;
        () = caller_cancel.cancelled() => {
            call_cancel.cancel();
            return Err(MimirError::Cancelled);
        }
        () = retirement.cancelled() => {
            call_cancel.cancel();
            return Err(MimirError::Cancelled);
        }
        result = &mut start => result?,
    };
    execution.add_cancellation(call_cancel.clone());
    let settlement = execution.settlement();
    relay_call_cancellation(call_cancel, retirement, caller_cancel, settlement.clone());
    execution.set_catalog_identity(entry.provider_id.clone(), entry.id);
    if let Some(settlement) = settlement {
        tokio::spawn(async move {
            settlement.wait().await;
            drop(lease);
        });
    } else {
        execution.set_lifecycle_guard(lease);
    }
    Ok(execution)
}

#[derive(Default)]
struct CatalogState {
    providers: BTreeMap<String, Arc<Generation>>,
}

struct FactorySnapshot {
    execution_revision: u64,
    factory: Arc<dyn ProviderFactory>,
    models: Vec<ModelDescriptor>,
    revision: u64,
}

struct Generation {
    provider_id: String,
    owner: String,
    id: u64,
    snapshot: RwLock<FactorySnapshot>,
    accepting: AtomicBool,
    cancellation: CancellationToken,
    active: AtomicUsize,
    drained: Notify,
}

impl Generation {
    fn admit(self: &Arc<Self>) -> Option<Lease> {
        if !self.accepting.load(Ordering::Acquire) {
            return None;
        }
        self.active.fetch_add(1, Ordering::AcqRel);
        if !self.accepting.load(Ordering::Acquire) {
            self.release();
            return None;
        }
        Some(Lease(Arc::clone(self)))
    }

    fn release(&self) {
        if self.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.drained.notify_waiters();
        }
    }

    async fn wait_drained(&self) {
        loop {
            let notified = self.drained.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.active.load(Ordering::Acquire) == 0 {
                return;
            }
            notified.await;
        }
    }
}

fn relay_call_cancellation(
    cancellation: CancellationToken,
    retirement: CancellationToken,
    caller: CancellationToken,
    settlement: Option<crate::CompletionSettlement>,
) {
    tokio::spawn(async move {
        tokio::select! {
            () = caller.cancelled() => cancellation.cancel(),
            () = retirement.cancelled() => cancellation.cancel(),
            () = cancellation.cancelled() => {},
            () = async {
                match settlement {
                    Some(settlement) => settlement.wait().await,
                    None => std::future::pending().await,
                }
            } => {},
        }
    });
}

struct Lease(Arc<Generation>);
impl Drop for Lease {
    fn drop(&mut self) {
        self.0.release();
    }
}

#[derive(Clone, Default)]
pub struct ModelProviderCatalog {
    state: Arc<Mutex<CatalogState>>,
    next_generation: Arc<AtomicU64>,

    parent: Option<Arc<ModelProviderCatalog>>,
}

impl std::fmt::Debug for ModelProviderCatalog {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ModelProviderCatalog")
            .field("models", &self.models().len())
            .finish_non_exhaustive()
    }
}

impl ModelProviderCatalog {
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(CatalogState::default())),
            next_generation: Arc::new(AtomicU64::new(1)),

            parent: None,
        }
    }

    /// Runtime providers are projected dynamically; native configuration stays local to this session.
    #[must_use]
    pub fn scoped(parent: Self) -> Self {
        Self {
            state: Arc::new(Mutex::new(CatalogState::default())),
            next_generation: Arc::clone(&parent.next_generation),
            parent: Some(Arc::new(parent)),
        }
    }

    /// Identity collisions are always rejected.
    pub async fn register(
        &self,
        owner: impl Into<String>,
        provider_id: impl Into<String>,
        factory: Arc<dyn ProviderFactory>,
    ) -> Result<ProviderRegistration> {
        let models = factory.discover().await?;
        self.register_models(owner, provider_id, factory, models)
    }

    /// Synchronous because the native registry already resolved the metadata; inference is still admitted only here.
    pub fn register_models(
        &self,
        owner: impl Into<String>,
        provider_id: impl Into<String>,
        factory: Arc<dyn ProviderFactory>,
        models: Vec<ModelDescriptor>,
    ) -> Result<ProviderRegistration> {
        let owner = owner.into();
        let provider_id = provider_id.into();
        validate_provider_id(&provider_id)?;

        if self
            .parent
            .as_ref()
            .is_some_and(|parent| parent.provider_owner(&provider_id).is_some())
        {
            return Err(MimirError::Provider(format!(
                "provider identity `{provider_id}` is already registered"
            )));
        }
        let models = validate_models(models)?;
        let generation = self.next_generation.fetch_add(1, Ordering::Relaxed);
        let entry = Arc::new(Generation {
            provider_id: provider_id.clone(),
            owner,
            id: generation,
            snapshot: RwLock::new(FactorySnapshot {
                factory,
                models,
                revision: generation,
                execution_revision: generation,
            }),
            accepting: AtomicBool::new(true),
            cancellation: CancellationToken::new(),
            active: AtomicUsize::new(0),
            drained: Notify::new(),
        });
        let mut state = self.state.lock().expect("provider catalog lock poisoned");
        if state.providers.contains_key(&provider_id) {
            return Err(MimirError::Provider(format!(
                "provider identity `{provider_id}` is already registered"
            )));
        }
        state
            .providers
            .insert(provider_id.clone(), Arc::clone(&entry));
        Ok(ProviderRegistration {
            catalog: self.clone(),
            provider_id,
            generation,
            retired: false,
        })
    }

    #[must_use]
    pub fn models(&self) -> Vec<CatalogModel> {
        let mut models = self
            .parent
            .as_ref()
            .map_or_else(Vec::new, |parent| parent.models());
        let providers = self
            .state
            .lock()
            .expect("provider catalog lock poisoned")
            .providers
            .values()
            .cloned()
            .collect::<Vec<_>>();
        for provider in providers {
            let snapshot = provider
                .snapshot
                .read()
                .expect("provider snapshot lock poisoned");
            let revision = snapshot.revision;
            let provider_display_name = snapshot
                .factory
                .display_name()
                .unwrap_or(&provider.provider_id)
                .to_owned();
            let provider_models = snapshot.models.clone();
            drop(snapshot);
            models.extend(provider_models.into_iter().map(|model| CatalogModel {
                id: format!("{}/{}", provider.provider_id, model.id),
                provider_id: provider.provider_id.clone(),
                provider_display_name: provider_display_name.clone(),
                owner: provider.owner.clone(),
                generation: provider.id,
                revision,
                model,
            }));
        }
        models
    }

    /// Answers even when the last snapshot is empty, so a second native engine cannot claim the identity.
    #[must_use]
    pub fn provider_owner(&self, provider_id: &str) -> Option<String> {
        let owner = self
            .state
            .lock()
            .expect("provider catalog lock poisoned")
            .providers
            .get(provider_id)
            .map(|entry| entry.owner.clone());
        owner.or_else(|| {
            self.parent
                .as_ref()
                .and_then(|parent| parent.provider_owner(provider_id))
        })
    }

    #[must_use]
    pub fn model(&self, qualified_model: &str) -> Option<CatalogModel> {
        self.models()
            .into_iter()
            .find(|model| model.id == qualified_model)
    }

    pub async fn infer(
        &self,
        qualified_model: &str,
        request: CompletionRequest,
        context: InvocationContext,
    ) -> Result<CompletionStream> {
        self.infer_generation(qualified_model, None, request, context)
            .await
    }

    pub async fn infer_exact(
        &self,
        qualified_model: &str,
        generation: u64,
        revision: u64,
        request: CompletionRequest,
        context: InvocationContext,
    ) -> Result<CompletionStream> {
        self.infer_generation(
            qualified_model,
            Some((generation, revision)),
            request,
            context,
        )
        .await
    }

    async fn infer_generation(
        &self,
        qualified_model: &str,
        expected_snapshot: Option<(u64, u64)>,
        request: CompletionRequest,
        context: InvocationContext,
    ) -> Result<CompletionStream> {
        let (provider_id, model_id) = split_qualified_model(qualified_model)?;
        let local = self
            .state
            .lock()
            .expect("provider catalog lock poisoned")
            .providers
            .contains_key(provider_id);
        if !local && let Some(parent) = &self.parent {
            return Box::pin(parent.infer_generation(
                qualified_model,
                expected_snapshot,
                request,
                context,
            ))
            .await;
        }
        let (entry, lease) = {
            let state = self.state.lock().expect("provider catalog lock poisoned");
            let entry = state.providers.get(provider_id).cloned().ok_or_else(|| {
                MimirError::Provider(format!("provider `{provider_id}` is unavailable"))
            })?;
            if expected_snapshot.is_some_and(|(generation, _)| generation != entry.id) {
                return Err(MimirError::Provider(format!(
                    "provider `{provider_id}` generation {} is stale",
                    expected_snapshot.expect("checked").0
                )));
            }
            let lease = entry.admit().ok_or_else(|| {
                MimirError::Provider(format!("provider `{provider_id}` is retiring"))
            })?;
            (entry, lease)
        };
        let factory = {
            let snapshot = entry
                .snapshot
                .read()
                .expect("provider snapshot lock poisoned");
            if expected_snapshot.is_some_and(|(_, revision)| revision != snapshot.revision) {
                return Err(MimirError::Provider(format!(
                    "provider `{provider_id}` snapshot revision {} is stale",
                    expected_snapshot.expect("checked").1
                )));
            }
            if !snapshot.models.iter().any(|model| model.id == model_id) {
                return Err(MimirError::Provider(format!(
                    "model `{qualified_model}` is unavailable"
                )));
            }
            Arc::clone(&snapshot.factory)
        };
        start_inference(entry, lease, factory, model_id, request, context).await
    }

    /// Rediscovery keeps the pin valid; factory replacement or retirement invalidates future calls.
    pub fn pin_model(&self, qualified_model: &str) -> Result<PinnedModel> {
        let (provider_id, _) = split_qualified_model(qualified_model)?;
        let local = self
            .state
            .lock()
            .expect("provider catalog lock poisoned")
            .providers
            .contains_key(provider_id);
        if !local && let Some(parent) = &self.parent {
            return parent.pin_model(qualified_model);
        }
        let descriptor = self
            .model(qualified_model)
            .ok_or_else(|| MimirError::Provider("selected model is unavailable".into()))?;
        let entry = self.exact(&descriptor.provider_id, descriptor.generation)?;
        let (factory, execution_revision) = {
            let snapshot = entry
                .snapshot
                .read()
                .expect("provider snapshot lock poisoned");
            if snapshot.revision != descriptor.revision {
                return Err(MimirError::Provider(
                    "selected model snapshot is stale".into(),
                ));
            }
            (Arc::clone(&snapshot.factory), snapshot.execution_revision)
        };
        Ok(PinnedModel {
            execution_revision,
            descriptor,
            entry,
            factory,
        })
    }

    /// Any discovery or validation error leaves all snapshots unchanged.
    pub async fn refresh_discovery(&self) -> Result<()> {
        let mut entries = Vec::new();
        let mut scope = Some(self);
        while let Some(catalog) = scope {
            entries.extend(
                catalog
                    .state
                    .lock()
                    .expect("provider catalog lock poisoned")
                    .providers
                    .values()
                    .cloned(),
            );
            scope = catalog.parent.as_deref();
        }
        // Concurrent overlapping refreshes acquire snapshot locks in one order.
        entries.sort_by_key(|entry| entry.id);
        let mut staged = Vec::new();
        for entry in &entries {
            let (factory, revision) = {
                let snapshot = entry
                    .snapshot
                    .read()
                    .expect("provider snapshot lock poisoned");
                (Arc::clone(&snapshot.factory), snapshot.revision)
            };
            let models = validate_models(factory.discover().await?)?;
            staged.push((revision, models));
        }
        let mut snapshots = entries
            .iter()
            .map(|entry| {
                entry
                    .snapshot
                    .write()
                    .expect("provider snapshot lock poisoned")
            })
            .collect::<Vec<_>>();
        for ((entry, snapshot), (revision, _)) in entries.iter().zip(&snapshots).zip(&staged) {
            if !entry.accepting.load(Ordering::Acquire) || snapshot.revision != *revision {
                return Err(MimirError::Provider(
                    "provider discovery changed during refresh".into(),
                ));
            }
        }
        for (snapshot, (_, models)) in snapshots.iter_mut().zip(staged) {
            if snapshot.models != models {
                snapshot.models = models;
                snapshot.revision = self.next_generation.fetch_add(1, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    async fn refresh(&self, provider_id: &str, generation: u64) -> Result<Vec<CatalogModel>> {
        let entry = self.exact(provider_id, generation)?;
        let (factory, revision) = {
            let snapshot = entry
                .snapshot
                .read()
                .expect("provider snapshot lock poisoned");
            (Arc::clone(&snapshot.factory), snapshot.revision)
        };
        let models = validate_models(factory.discover().await?)?;
        let current = self.exact(provider_id, generation)?;
        let next_revision = self.next_generation.fetch_add(1, Ordering::Relaxed);
        {
            let mut snapshot = current
                .snapshot
                .write()
                .expect("provider snapshot lock poisoned");
            if snapshot.revision != revision {
                return Err(MimirError::Provider(format!(
                    "provider `{provider_id}` snapshot revision {revision} is stale"
                )));
            }
            snapshot.models = models;
            snapshot.revision = next_revision;
        }
        Ok(self
            .models()
            .into_iter()
            .filter(|model| model.provider_id == provider_id)
            .collect())
    }

    async fn replace_factory(
        &self,
        provider_id: &str,
        generation: u64,
        factory: Arc<dyn ProviderFactory>,
    ) -> Result<Vec<CatalogModel>> {
        let current = self.exact(provider_id, generation)?;
        let revision = current
            .snapshot
            .read()
            .expect("provider snapshot lock poisoned")
            .revision;
        let models = validate_models(factory.discover().await?)?;
        let current = self.exact(provider_id, generation)?;
        let next_revision = self.next_generation.fetch_add(1, Ordering::Relaxed);
        let provider_display_name = factory.display_name().unwrap_or(provider_id).to_string();
        {
            let mut snapshot = current
                .snapshot
                .write()
                .expect("provider snapshot lock poisoned");
            if snapshot.revision != revision {
                return Err(MimirError::Provider(format!(
                    "provider `{provider_id}` snapshot revision {revision} is stale"
                )));
            }
            let execution_revision = if Arc::ptr_eq(&snapshot.factory, &factory)
                || factory.preserves_execution_of(snapshot.factory.as_ref())
            {
                snapshot.execution_revision
            } else {
                next_revision
            };
            *snapshot = FactorySnapshot {
                execution_revision,
                factory,
                models: models.clone(),
                revision: next_revision,
            };
        }
        Ok(models
            .into_iter()
            .map(|model| CatalogModel {
                id: format!("{provider_id}/{}", model.id),
                provider_id: provider_id.to_string(),
                provider_display_name: provider_display_name.clone(),
                owner: current.owner.clone(),
                generation,
                revision: next_revision,
                model,
            })
            .collect())
    }

    fn exact(&self, provider_id: &str, generation: u64) -> Result<Arc<Generation>> {
        let state = self.state.lock().expect("provider catalog lock poisoned");
        let entry = state.providers.get(provider_id).cloned().ok_or_else(|| {
            MimirError::Provider(format!("provider `{provider_id}` is unavailable"))
        })?;
        if entry.id != generation {
            return Err(MimirError::Provider(format!(
                "provider `{provider_id}` generation {generation} is stale"
            )));
        }
        Ok(entry)
    }

    fn begin_retire(&self, provider_id: &str, generation: u64) -> Result<Option<Arc<Generation>>> {
        let mut state = self.state.lock().expect("provider catalog lock poisoned");
        let Some(entry) = state.providers.get(provider_id) else {
            return Ok(None);
        };
        if entry.id != generation {
            return Err(MimirError::Provider(format!(
                "provider `{provider_id}` generation {generation} is stale"
            )));
        }
        let entry = state
            .providers
            .remove(provider_id)
            .expect("checked provider");
        entry.accepting.store(false, Ordering::Release);
        entry.cancellation.cancel();
        Ok(Some(entry))
    }

    async fn retire(&self, provider_id: &str, generation: u64) -> Result<()> {
        if let Some(entry) = self.begin_retire(provider_id, generation)? {
            tokio::time::timeout(CLEANUP_SETTLE_TIMEOUT, entry.wait_drained())
                .await
                .map_err(|_| {
                    MimirError::Provider(format!(
                        "provider `{provider_id}` cleanup did not settle within {}s",
                        CLEANUP_SETTLE_TIMEOUT.as_secs()
                    ))
                })?;
        }
        Ok(())
    }
}

pub struct ProviderRegistration {
    catalog: ModelProviderCatalog,
    provider_id: String,
    generation: u64,
    retired: bool,
}

impl ProviderRegistration {
    #[must_use]
    pub fn provider_id(&self) -> &str {
        &self.provider_id
    }

    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// A failed refresh leaves the prior snapshot visible.
    pub async fn refresh(&self) -> Result<Vec<CatalogModel>> {
        self.catalog
            .refresh(&self.provider_id, self.generation)
            .await
    }

    /// Existing pins keep their descriptor and factory; invalid metadata leaves the prior snapshot intact.
    pub fn replace_models(&self, models: Vec<ModelDescriptor>) -> Result<()> {
        let models = validate_models(models)?;
        let current = self.catalog.exact(&self.provider_id, self.generation)?;
        let mut snapshot = current
            .snapshot
            .write()
            .expect("provider snapshot lock poisoned");
        if !current.accepting.load(Ordering::Acquire) {
            return Err(MimirError::Provider(
                "provider registration is retiring".into(),
            ));
        }
        if snapshot.models != models {
            snapshot.models = models;
            snapshot.revision = self.catalog.next_generation.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Already admitted calls finish on the old factory; later inferences on stale pins fail closed.
    pub async fn replace_factory(
        &self,
        factory: Arc<dyn ProviderFactory>,
    ) -> Result<Vec<CatalogModel>> {
        self.catalog
            .replace_factory(&self.provider_id, self.generation, factory)
            .await
    }

    /// Close admission, cancel admitted calls, and await their cleanup.
    pub async fn retire(mut self) -> Result<()> {
        self.retired = true;
        self.catalog
            .retire(&self.provider_id, self.generation)
            .await
    }
}

impl Drop for ProviderRegistration {
    fn drop(&mut self) {
        if self.retired {
            return;
        }
        let entry = self
            .catalog
            .begin_retire(&self.provider_id, self.generation)
            .ok()
            .flatten();
        if let (Some(entry), Ok(runtime)) = (entry, tokio::runtime::Handle::try_current()) {
            runtime.spawn(async move { entry.wait_drained().await });
        }
    }
}

fn validate_provider_id(id: &str) -> Result<()> {
    if id.is_empty()
        || id.contains('/')
        || !id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_'))
    {
        return Err(MimirError::Provider(format!(
            "invalid provider identity `{id}`"
        )));
    }
    Ok(())
}

fn validate_models(models: Vec<ModelDescriptor>) -> Result<Vec<ModelDescriptor>> {
    let mut ids = BTreeSet::new();
    for model in &models {
        if model.id.is_empty() {
            return Err(MimirError::Provider(format!(
                "invalid provider-local model identity `{}`",
                model.id
            )));
        }
        if !ids.insert(model.id.clone()) {
            return Err(MimirError::Provider(format!(
                "provider publishes model `{}` more than once",
                model.id
            )));
        }
    }
    Ok(models)
}

fn split_qualified_model(id: &str) -> Result<(&str, &str)> {
    let Some((provider, model)) = id.split_once('/') else {
        return Err(MimirError::Provider(format!(
            "model identity `{id}` must be qualified as provider/model"
        )));
    };
    if provider.is_empty() || model.is_empty() {
        return Err(MimirError::Provider(format!(
            "invalid qualified model identity `{id}`"
        )));
    }
    Ok((provider, model))
}
