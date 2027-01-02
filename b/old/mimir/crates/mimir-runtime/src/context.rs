// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;
use std::ops::Deref;
use std::panic::AssertUnwindSafe;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use futures::FutureExt;
use thiserror::Error;
use tokio::sync::{Mutex, Notify, watch};
use tokio::time::Instant;

use crate::effect::Recovery;
use crate::service::{ComponentSpec, ServiceId, ServiceValue};
use crate::{Effect, ServiceKey};

pub type BoxError = Box<dyn std::error::Error + Send + Sync + 'static>;
pub type ComponentResult<T = ()> = Result<T, BoxError>;

const DEFAULT_RETIREMENT_TIMEOUT: Duration = Duration::from_secs(30);

/// Each dependency-satisfied activation of a mount receives a fresh owner-bound scope and recovery ledger.
#[async_trait]
pub trait Component: Send + Sync + 'static {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new()
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult;
}

#[derive(Clone, Copy, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct MountId(u64);

impl fmt::Debug for MountId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "MountId({})", self.0)
    }
}

impl fmt::Display for MountId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiagnosticStage {
    Activation,
    Carrier,
    Recovery,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ContextDiagnostic {
    mount: MountId,
    stage: DiagnosticStage,
    message: String,
}

impl ContextDiagnostic {
    const fn new(mount: MountId, stage: DiagnosticStage, message: String) -> Self {
        Self {
            mount,
            stage,
            message,
        }
    }

    #[must_use]
    pub const fn mount(&self) -> MountId {
        self.mount
    }

    #[must_use]
    pub const fn stage(&self) -> DiagnosticStage {
        self.stage
    }

    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for ContextDiagnostic {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "mount {} {:?} failure: {}",
            self.mount, self.stage, self.message
        )
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DependencyCycle {
    mounts: Vec<MountId>,
}

impl DependencyCycle {
    #[must_use]
    pub fn mounts(&self) -> &[MountId] {
        &self.mounts
    }
}

impl fmt::Display for DependencyCycle {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "dependency cycle prevents activation: ")?;
        for (index, mount) in self.mounts.iter().enumerate() {
            if index > 0 {
                write!(formatter, " -> ")?;
            }
            write!(formatter, "{mount}")?;
        }
        if let Some(first) = self.mounts.first() {
            write!(formatter, " -> {first}")?;
        }
        Ok(())
    }
}

/// Handles retain the outcome after their mount is removed; a completed outcome never changes to `Clean`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Retirement {
    Clean,
    /// Removed, but these inverses failed and their effects may remain.
    Failed(Vec<ContextDiagnostic>),
    /// The deadline expired first; the Context still owns the mount and keeps recovering it.
    Pending,
}

impl FromIterator<Retirement> for Retirement {
    fn from_iter<I: IntoIterator<Item = Retirement>>(outcomes: I) -> Self {
        let mut failures: Option<Vec<ContextDiagnostic>> = None;
        for outcome in outcomes {
            match outcome {
                Self::Clean => {}
                Self::Failed(failed) => failures.get_or_insert_default().extend(failed),
                Self::Pending => return Self::Pending,
            }
        }
        failures.map_or(Self::Clean, Self::Failed)
    }
}

impl Retirement {
    fn of(failures: &[ContextDiagnostic]) -> Self {
        if failures.is_empty() {
            Self::Clean
        } else {
            Self::Failed(failures.to_vec())
        }
    }
}

#[derive(Debug, Error)]
pub enum ContextError {
    #[error("composition Context is shutting down")]
    ShuttingDown,
    #[error("service `{name}` already has a mounted provider")]
    DuplicateService { name: &'static str },
    #[error("mount {mount} did not declare requirement `{name}`")]
    UndeclaredService { mount: MountId, name: &'static str },
    #[error("optional service `{name}` is not available to mount {mount}")]
    ServiceUnavailable { mount: MountId, name: &'static str },
    #[error("mount {mount} did not declare provision `{name}`")]
    UndeclaredProvision { mount: MountId, name: &'static str },
    #[error("mount {mount} provided service `{name}` more than once in one activation")]
    DuplicateProvision { mount: MountId, name: &'static str },
    #[error("activation scope for mount {mount} is no longer accepting work")]
    ScopeClosed { mount: MountId },
    #[error("effect installation for mount {mount} failed: {source}")]
    Effect {
        mount: MountId,
        #[source]
        source: BoxError,
    },
    #[error("mount {mount} did not finish retirement before its deadline")]
    RetirementIncomplete { mount: MountId },
}

/// Retirement closes the gate before withdrawing providers and waits for all leases to drop before recovery.
#[derive(Clone)]
pub struct UseGate {
    inner: Arc<UseState>,
}

struct UseState {
    accepting: AtomicBool,
    active: AtomicUsize,
    changed: Notify,
    admission: std::sync::Mutex<()>,
    frozen: AtomicBool,
    epoch: Arc<AtomicU64>,
}

struct UseFreeze(UseGate);
impl Drop for UseFreeze {
    fn drop(&mut self) {
        self.0.inner.frozen.store(false, Ordering::SeqCst);
    }
}

impl UseGate {
    fn new(epoch: Arc<AtomicU64>) -> Self {
        Self {
            inner: Arc::new(UseState {
                accepting: AtomicBool::new(true),
                active: AtomicUsize::new(0),
                changed: Notify::new(),
                admission: std::sync::Mutex::new(()),
                frozen: AtomicBool::new(false),
                epoch,
            }),
        }
    }

    pub fn acquire(&self) -> Result<UseLease, UseRejected> {
        let _admission = self
            .inner
            .admission
            .lock()
            .expect("use admission mutex poisoned");
        if !self.inner.accepting.load(Ordering::SeqCst) || self.inner.frozen.load(Ordering::SeqCst)
        {
            return Err(UseRejected);
        }
        self.inner.epoch.fetch_add(1, Ordering::SeqCst);
        self.inner.active.fetch_add(1, Ordering::SeqCst);
        if self.inner.accepting.load(Ordering::SeqCst) {
            Ok(UseLease {
                inner: self.inner.clone(),
            })
        } else {
            release_use(&self.inner);
            Err(UseRejected)
        }
    }

    #[must_use]
    pub fn is_accepting(&self) -> bool {
        self.inner.accepting.load(Ordering::SeqCst)
    }

    pub async fn closed(&self) {
        while self.is_accepting() {
            let changed = self.inner.changed.notified();
            if !self.is_accepting() {
                break;
            }
            changed.await;
        }
    }

    fn try_freeze(&self) -> Option<UseFreeze> {
        let _admission = self
            .inner
            .admission
            .lock()
            .expect("use admission mutex poisoned");
        if !self.is_quiescent()
            || !self.is_accepting()
            || self.inner.frozen.swap(true, Ordering::SeqCst)
        {
            return None;
        }
        Some(UseFreeze(self.clone()))
    }

    fn close(&self) {
        let _admission = self
            .inner
            .admission
            .lock()
            .expect("use admission mutex poisoned");
        if self.inner.accepting.swap(false, Ordering::SeqCst) {
            self.inner.changed.notify_waiters();
        }
    }

    fn is_quiescent(&self) -> bool {
        self.inner.active.load(Ordering::SeqCst) == 0
    }

    async fn wait_for_quiescence(&self) {
        while !self.is_quiescent() {
            let changed = self.inner.changed.notified();
            if self.is_quiescent() {
                break;
            }
            changed.await;
        }
    }
}

#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
#[error("activation is no longer accepting work")]
pub struct UseRejected;

pub struct UseLease {
    inner: Arc<UseState>,
}

impl Drop for UseLease {
    fn drop(&mut self) {
        release_use(&self.inner);
    }
}

fn release_use(state: &UseState) {
    let previous = state.active.fetch_sub(1, Ordering::SeqCst);
    debug_assert!(previous > 0, "a use lease is released exactly once");
    if previous == 1 {
        state.changed.notify_waiters();
    }
}

pub struct ServiceBorrow<T> {
    value: T,
    _lease: UseLease,
}

impl<T> Deref for ServiceBorrow<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.value
    }
}

/// Root components enter through the host; descendants only through their owner's [`ActivationScope`].
#[derive(Clone)]
pub struct Context {
    inner: Arc<ContextInner>,
}

/// Holds composition state and every admission gate, so no new mount or use escapes the expiry check.
pub struct ContextQuiescenceGuard<'a> {
    state: tokio::sync::MutexGuard<'a, ContextState>,
    uses: Vec<UseFreeze>,
}
impl ContextQuiescenceGuard<'_> {
    /// Closes permanently; call only after validating the owning attachment.
    pub fn close_admission(&mut self) {
        if !self.state.closed {
            self.state.closed = true;
            let roots = self
                .state
                .mounts
                .iter()
                .filter(|(_, record)| record.parent.is_none())
                .map(|(id, record)| (*id, record.completion.clone()))
                .collect::<Vec<_>>();
            self.state.reported.extend(roots);
        }
        for uses in &self.uses {
            uses.0.close();
        }
    }
}

impl Context {
    #[must_use]
    pub fn new() -> Self {
        Self::with_retirement_timeout(DEFAULT_RETIREMENT_TIMEOUT)
    }

    #[must_use]
    pub fn with_retirement_timeout(retirement_timeout: Duration) -> Self {
        let epoch = Arc::new(AtomicU64::new(0));
        Self {
            inner: Arc::new(ContextInner {
                epoch: epoch.clone(),
                state: Mutex::new(ContextState {
                    epoch,
                    next_mount_id: 1,
                    mounts: HashMap::new(),
                    published: HashMap::new(),
                    closed: false,
                    reported: BTreeMap::new(),
                }),
                changed: Notify::new(),
                retirement_timeout,
            }),
        }
    }

    #[must_use]
    pub fn activity_epoch(&self) -> u64 {
        self.inner.epoch.load(Ordering::SeqCst)
    }

    /// Inspection does not close admission or interrupt a callback.
    #[must_use]
    pub fn is_quiescent(&self) -> bool {
        let Ok(state) = self.inner.state.try_lock() else {
            return false;
        };
        !state.closed
            && state.mounts.values().all(|record| {
                !record.retiring
                    && match &record.state {
                        MountState::Active(activation) => activation.uses.is_quiescent(),
                        MountState::Inactive | MountState::Failed(_) => true,
                        _ => false,
                    }
            })
    }

    /// Fences uses and composition changes without cancelling work; `None` means admitted work is unfinished.
    #[must_use]
    pub fn try_quiescence_guard(&self) -> Option<ContextQuiescenceGuard<'_>> {
        let state = self.inner.state.try_lock().ok()?;
        if state.closed {
            return None;
        }
        let mut uses = Vec::new();
        for record in state.mounts.values() {
            if record.retiring {
                return None;
            }
            match &record.state {
                MountState::Active(activation) => uses.push(activation.uses.try_freeze()?),
                MountState::Inactive | MountState::Failed(_) => {}
                _ => return None,
            }
        }
        Some(ContextQuiescenceGuard { state, uses })
    }

    /// Missing requirements leave the mount inactive rather than failing.
    pub async fn mount(&self, component: Arc<dyn Component>) -> Result<MountHandle, ContextError> {
        self.inner.clone().insert(None, component).await
    }

    /// Lets a carrier or parent coordinator withdraw an activation still in flight; `None` when no such mount remains.
    pub async fn retire(&self, id: MountId) -> Option<Retirement> {
        let completion = self
            .inner
            .state
            .lock()
            .await
            .mounts
            .get(&id)
            .map(|record| record.completion.clone())?;
        Some(self.inner.retire(id, &completion).await)
    }

    /// The mount stays failed for inspection until it is restarted or retired.
    pub async fn carrier_failed(&self, id: MountId, message: impl Into<String>) {
        self.inner.clone().carrier_failed(id, message.into()).await;
    }

    /// Every call reports each root mounted at the first call and each detached root once.
    pub async fn shutdown(&self) -> Retirement {
        let deadline = Instant::now() + self.inner.retirement_timeout;
        let roots = {
            let mut guard = self.inner.state.lock().await;
            let state = &mut *guard;
            if !state.closed {
                state.closed = true;
                for (id, record) in &state.mounts {
                    if record.parent.is_none() {
                        state
                            .reported
                            .entry(*id)
                            .or_insert_with(|| record.completion.clone());
                    }
                }
            }
            let ids = state.mounts.keys().copied().collect::<Vec<_>>();
            for id in ids {
                state.request_retirement(id);
            }
            state.reconcile_withdrawals();
            state.reported.values().cloned().collect::<Vec<_>>()
        };
        self.inner.changed.notify_waiters();
        self.inner.kick();
        let mut outcomes = Vec::with_capacity(roots.len());
        for completion in roots {
            outcomes.push(
                tokio::time::timeout_at(deadline, completion.wait())
                    .await
                    .unwrap_or(Retirement::Pending),
            );
        }
        outcomes.into_iter().collect()
    }

    pub async fn dependency_cycles(&self) -> Vec<DependencyCycle> {
        self.inner.state.lock().await.dependency_cycles()
    }
}

impl Default for Context {
    fn default() -> Self {
        Self::new()
    }
}

struct ScopedService {
    value: ServiceValue,
    provider_uses: UseGate,
}

/// The provider snapshot belongs to one activation generation and component code cannot rebind it.
pub struct ActivationScope {
    context: Arc<ContextInner>,
    owner: MountId,
    parent: Option<MountId>,
    generation: u64,
    declared_requirements: HashSet<ServiceId>,
    declared_provisions: HashSet<ServiceId>,
    services: HashMap<ServiceId, ScopedService>,
    uses: UseGate,
    completion: Arc<Completion>,
}

impl ActivationScope {
    #[must_use]
    pub const fn owner(&self) -> MountId {
        self.owner
    }

    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    #[must_use]
    pub const fn parent(&self) -> Option<MountId> {
        self.parent
    }

    /// Pins the exact provider activation until the returned value is dropped.
    pub async fn require<T>(&self, key: ServiceKey<T>) -> Result<ServiceBorrow<T>, ContextError>
    where
        T: Clone + Send + Sync + 'static,
    {
        self.try_require(key)
            .await?
            .ok_or(ContextError::ServiceUnavailable {
                mount: self.owner,
                name: key.name(),
            })
    }

    /// `None` when an optional service has no provider in this activation.
    pub async fn try_require<T>(
        &self,
        key: ServiceKey<T>,
    ) -> Result<Option<ServiceBorrow<T>>, ContextError>
    where
        T: Clone + Send + Sync + 'static,
    {
        let id = ServiceId::of(key);
        if !self.declared_requirements.contains(&id) {
            return Err(ContextError::UndeclaredService {
                mount: self.owner,
                name: id.name(),
            });
        }
        self.ensure_open().await?;

        let Some(service) = self.services.get(&id) else {
            return Ok(None);
        };
        let lease = service
            .provider_uses
            .acquire()
            .map_err(|_| ContextError::ScopeClosed { mount: self.owner })?;
        let value = service
            .value
            .downcast_ref::<T>()
            .expect("declared service snapshots are type-checked when activation begins")
            .clone();
        Ok(Some(ServiceBorrow {
            value,
            _lease: lease,
        }))
    }

    /// Domain services keep this gate beside owner-attributed callbacks, streams and carrier calls.
    pub async fn use_gate(&self) -> Result<UseGate, ContextError> {
        self.ensure_open().await?;
        Ok(self.uses.clone())
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        !self.uses.is_accepting()
    }

    pub async fn cancelled(&self) {
        self.uses.closed().await;
    }

    /// Staged values do not resolve for consumers until activation completes.
    pub async fn provide<T>(&self, key: ServiceKey<T>, value: T) -> Result<(), ContextError>
    where
        T: Clone + Send + Sync + 'static,
    {
        let id = ServiceId::of(key);
        if !self.declared_provisions.contains(&id) {
            return Err(ContextError::UndeclaredProvision {
                mount: self.owner,
                name: id.name(),
            });
        }

        let mut state = self.context.state.lock().await;
        state.reconcile_withdrawals();
        let is_open = state.activation_is_open(self.owner, self.generation);
        if !is_open {
            return Err(ContextError::ScopeClosed { mount: self.owner });
        }
        let Some(record) = state.mounts.get_mut(&self.owner) else {
            return Err(ContextError::ScopeClosed { mount: self.owner });
        };
        let MountState::Activating(activation) = &mut record.state else {
            return Err(ContextError::ScopeClosed { mount: self.owner });
        };
        if activation.provisions.contains_key(&id) {
            return Err(ContextError::DuplicateProvision {
                mount: self.owner,
                name: id.name(),
            });
        }
        activation.provisions.insert(id, Arc::new(value));
        Ok(())
    }

    /// Applied effects remain owned for recovery even if the activation closes before output is admitted.
    pub async fn install<T>(&self, effect: Effect<T>) -> Result<T, ContextError>
    where
        T: Send + 'static,
    {
        self.ensure_open().await?;
        let applied = effect
            .apply(self.owner)
            .await
            .map_err(|source| ContextError::Effect {
                mount: self.owner,
                source,
            })?;

        let mut state = self.context.state.lock().await;
        state.reconcile_withdrawals();
        let is_open = state.activation_is_open(self.owner, self.generation);
        let accepted = state.mounts.get_mut(&self.owner).and_then(|record| {
            let retiring = record.retiring;
            match &mut record.state {
                MountState::Activating(activation) if activation.generation == self.generation => {
                    Some((activation, retiring))
                }
                _ => None,
            }
        });

        let Some((activation, retiring)) = accepted else {
            drop(state);
            let errors = run_recoveries(vec![applied.recovery]).await;
            self.completion
                .retain(recovery_failures(self.owner, errors));
            return Err(ContextError::ScopeClosed { mount: self.owner });
        };

        activation.recoveries.push(applied.recovery);
        if !is_open || retiring {
            return Err(ContextError::ScopeClosed { mount: self.owner });
        }
        Ok(applied.output)
    }

    pub async fn mount(&self, component: Arc<dyn Component>) -> Result<MountHandle, ContextError> {
        self.ensure_open().await?;
        self.context
            .clone()
            .insert(Some((self.owner, self.generation)), component)
            .await
    }

    async fn ensure_open(&self) -> Result<(), ContextError> {
        let mut state = self.context.state.lock().await;
        state.reconcile_withdrawals();
        if state.activation_is_open(self.owner, self.generation) {
            Ok(())
        } else {
            Err(ContextError::ScopeClosed { mount: self.owner })
        }
    }
}

pub struct MountHandle {
    component: Arc<dyn Component>,
    context: Arc<ContextInner>,
    id: MountId,
    completion: Arc<Completion>,
}

impl MountHandle {
    #[must_use]
    pub const fn id(&self) -> MountId {
        self.id
    }

    /// Withdraws dependents, descendants, and uses before recovering this mount.
    pub async fn retire(&self) -> Retirement {
        self.context.retire(self.id, &self.completion).await
    }

    /// Hands the outcome to the Context, whose shutdown reports it even after removal.
    pub async fn detach(self) {
        {
            let mut state = self.context.state.lock().await;
            debug_assert!(
                state
                    .mounts
                    .get(&self.id)
                    .is_none_or(|record| record.parent.is_none()),
                "a descendant's outcome belongs to its parent"
            );
            state.reported.insert(self.id, Arc::clone(&self.completion));
        }
        self.retire().await;
    }

    /// Replacement waits for recovery to finish, but failed inverses may leave effects behind.
    pub async fn revise(&self) -> Result<(MountHandle, Retirement), ContextError> {
        let retirement = self.retire().await;
        if retirement == Retirement::Pending {
            return Err(ContextError::RetirementIncomplete { mount: self.id });
        }
        let replacement = self
            .context
            .clone()
            .insert(None, Arc::clone(&self.component))
            .await?;
        Ok((replacement, retirement))
    }

    /// `None` while not retiring, `Pending` until removed, then the retained outcome.
    pub async fn retirement(&self) -> Option<Retirement> {
        let state = self.context.state.lock().await;
        match state.mounts.get(&self.id) {
            Some(record) => record.retiring.then_some(Retirement::Pending),
            None => self.completion.outcome(),
        }
    }

    /// Unlike retirement, the withdrawn mount stays failed until it is restarted or retired.
    pub async fn carrier_failed(&self, message: impl Into<String>) {
        self.context
            .clone()
            .carrier_failed(self.id, message.into())
            .await;
    }

    /// Returns `false`, changing nothing, unless the mount is failed and not retiring.
    pub async fn restart(&self) -> bool {
        self.context.clone().restart(self.id).await
    }

    pub async fn failure(&self) -> Option<Vec<ContextDiagnostic>> {
        self.context
            .state
            .lock()
            .await
            .mounts
            .get(&self.id)
            .and_then(|record| match &record.state {
                MountState::Failed(failures) => Some(failures.clone()),
                _ => None,
            })
    }

    pub async fn active_generation(&self) -> Option<u64> {
        let state = self.context.state.lock().await;
        state.mounts.get(&self.id).and_then(|record| {
            if record.retiring {
                return None;
            }
            match &record.state {
                MountState::Active(activation) if activation.uses.is_accepting() => {
                    Some(activation.generation)
                }
                _ => None,
            }
        })
    }

    pub async fn missing_requirements(&self) -> Vec<&'static str> {
        let state = self.context.state.lock().await;
        let providers = &state.published;
        let mut missing = state
            .mounts
            .get(&self.id)
            .map(|record| {
                record
                    .spec
                    .requirements()
                    .iter()
                    .filter(|requirement| !providers.contains_key(requirement))
                    .map(|requirement| requirement.name())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        missing.sort_unstable();
        missing
    }
}

struct ContextInner {
    epoch: Arc<AtomicU64>,
    state: Mutex<ContextState>,
    changed: Notify,

    retirement_timeout: Duration,
}

struct ContextState {
    epoch: Arc<AtomicU64>,
    next_mount_id: u64,
    mounts: HashMap<MountId, MountRecord>,
    published: HashMap<ServiceId, ProviderBinding>,
    closed: bool,
    /// Reported by shutdown: detached roots and, once closed, every root mounted at the first shutdown.
    reported: BTreeMap<MountId, Arc<Completion>>,
}

struct MountRecord {
    parent: Option<MountId>,
    component: Arc<dyn Component>,
    spec: ComponentSpec,
    state: MountState,
    next_activation_generation: u64,
    retiring: bool,
    completion: Arc<Completion>,
}

enum MountState {
    Inactive,
    Activating(ActivationRecord),
    Active(ActivationRecord),
    Draining(ActivationRecord),
    RecoveryRunning(ActivationRecord),
    Failed(Vec<ContextDiagnostic>),
}

impl MountState {
    fn activation(&self) -> Option<&ActivationRecord> {
        match self {
            Self::Activating(activation)
            | Self::Active(activation)
            | Self::Draining(activation)
            | Self::RecoveryRunning(activation) => Some(activation),
            Self::Inactive | Self::Failed(_) => None,
        }
    }

    fn activation_mut(&mut self) -> Option<&mut ActivationRecord> {
        match self {
            Self::Activating(activation)
            | Self::Active(activation)
            | Self::Draining(activation)
            | Self::RecoveryRunning(activation) => Some(activation),
            Self::Inactive | Self::Failed(_) => None,
        }
    }
}

struct ActivationRecord {
    generation: u64,
    target: ActivationTarget,
    provisions: HashMap<ServiceId, ServiceValue>,
    recoveries: Vec<Recovery>,
    uses: UseGate,
    failures: Vec<ContextDiagnostic>,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct ProviderGeneration {
    mount: MountId,
    activation: u64,
}

#[derive(Clone)]
struct ProviderBinding {
    generation: ProviderGeneration,
    value: ServiceValue,
    uses: UseGate,
}

/// `None` records an absent optional service, so its appearance also reactivates.
#[derive(Clone, Debug, Eq, PartialEq)]
struct ActivationTarget(Vec<(ServiceId, Option<ProviderGeneration>)>);

impl ActivationTarget {
    fn matches(&self, providers: &HashMap<ServiceId, ProviderBinding>) -> bool {
        self.0.iter().all(|(key, generation)| {
            providers.get(key).map(|provider| provider.generation) == *generation
        })
    }

    fn depends_on(&self, generation: ProviderGeneration) -> bool {
        self.providers().any(|provider| provider == generation)
    }

    fn providers(&self) -> impl Iterator<Item = ProviderGeneration> + '_ {
        self.0.iter().filter_map(|(_, provider)| *provider)
    }
}

struct ResolvedTarget {
    target: ActivationTarget,
    services: HashMap<ServiceId, ScopedService>,
}

struct Completion {
    state: watch::Sender<CompletionState>,
}

#[derive(Default)]
struct CompletionState {
    removed: bool,
    failures: Vec<ContextDiagnostic>,
}

impl Completion {
    fn new() -> Self {
        let (state, _) = watch::channel(CompletionState::default());
        Self { state }
    }

    fn outcome(&self) -> Option<Retirement> {
        let state = self.state.borrow();
        state.removed.then(|| Retirement::of(&state.failures))
    }

    async fn wait(&self) -> Retirement {
        let mut state = self.state.subscribe();
        let _ = state.wait_for(|state| state.removed).await;
        self.outcome()
            .expect("the shared completion outlives every waiter")
    }

    fn retain(&self, failures: Vec<ContextDiagnostic>) {
        if !failures.is_empty() {
            self.state
                .send_modify(|state| state.failures.extend(failures));
        }
    }

    fn finish(&self, failures: Vec<ContextDiagnostic>) {
        self.state.send_modify(|state| {
            state.failures.extend(failures);
            state.removed = true;
        });
    }
}

struct ActivationStart {
    id: MountId,
    parent: Option<MountId>,
    generation: u64,
    component: Arc<dyn Component>,
    declared_requirements: HashSet<ServiceId>,
    declared_provisions: HashSet<ServiceId>,
    services: HashMap<ServiceId, ScopedService>,
    uses: UseGate,
    completion: Arc<Completion>,
}

enum ActivationOutcome {
    Success,
    Error(String),
    Panic(String),
}

enum Action {
    Activate(ActivationStart),
    Recover {
        id: MountId,
        generation: u64,
        recoveries: Vec<Recovery>,
    },
    WaitForUses(Vec<UseGate>),
    Continue,
    Done,
}

impl ContextInner {
    async fn insert(
        self: Arc<Self>,
        parent: Option<(MountId, u64)>,
        component: Arc<dyn Component>,
    ) -> Result<MountHandle, ContextError> {
        let spec = component.spec();
        let (id, completion) =
            {
                let mut state = self.state.lock().await;

                if state.closed {
                    return Err(ContextError::ShuttingDown);
                }
                state.reconcile_withdrawals();

                for provision in spec.provisions() {
                    if state.mounts.values().any(|record| {
                        !record.retiring && record.spec.provisions().contains(provision)
                    }) {
                        return Err(ContextError::DuplicateService {
                            name: provision.name(),
                        });
                    }
                }

                if let Some((parent_id, generation)) = parent
                    && !state.activation_is_open(parent_id, generation)
                {
                    return Err(ContextError::ScopeClosed { mount: parent_id });
                }

                let id = MountId(state.next_mount_id);
                state.next_mount_id += 1;
                let completion = Arc::new(Completion::new());
                state.mounts.insert(
                    id,
                    MountRecord {
                        parent: parent.map(|(id, _)| id),
                        component: Arc::clone(&component),
                        spec,
                        state: MountState::Inactive,
                        next_activation_generation: 1,
                        retiring: false,
                        completion: completion.clone(),
                    },
                );
                (id, completion)
            };

        self.changed.notify_waiters();
        self.kick();
        self.wait_until_settled_for(id).await;
        Ok(MountHandle {
            context: self,
            id,
            component,
            completion,
        })
    }

    fn kick(self: &Arc<Self>) {
        let context = self.clone();
        tokio::spawn(async move { context.drive().await });
    }

    async fn wait_until_settled_for(&self, id: MountId) {
        loop {
            let changed = self.changed.notified();
            let settled = self.state.lock().await.settled_for(id);
            if settled {
                return;
            }
            changed.await;
        }
    }

    async fn retire(self: &Arc<Self>, id: MountId, completion: &Completion) -> Retirement {
        {
            let mut state = self.state.lock().await;
            state.request_retirement(id);
            state.reconcile_withdrawals();
        }
        self.changed.notify_waiters();
        self.kick();
        tokio::time::timeout(self.retirement_timeout, completion.wait())
            .await
            .unwrap_or(Retirement::Pending)
    }

    async fn carrier_failed(self: Arc<Self>, id: MountId, message: String) {
        {
            let mut state = self.state.lock().await;
            state.request_carrier_failure(id, message);
            state.reconcile_withdrawals();
        }
        self.changed.notify_waiters();
        self.kick();
        let _ = tokio::time::timeout(
            self.retirement_timeout,
            self.wait_until_failed_or_removed(id),
        )
        .await;
    }

    async fn restart(self: Arc<Self>, id: MountId) -> bool {
        let restarted = self.state.lock().await.restart(id);
        if restarted {
            self.changed.notify_waiters();
            self.kick();
            self.wait_until_settled_for(id).await;
        }
        restarted
    }

    async fn wait_until_failed_or_removed(&self, id: MountId) {
        loop {
            let changed = self.changed.notified();
            let settled = self
                .state
                .lock()
                .await
                .mounts
                .get(&id)
                .is_none_or(|record| matches!(record.state, MountState::Failed(_)));
            if settled {
                return;
            }
            changed.await;
        }
    }

    async fn drive(self: Arc<Self>) {
        loop {
            let action = {
                let mut state = self.state.lock().await;
                let action = state.next_action();
                if !matches!(action, Action::Done | Action::WaitForUses(_)) {
                    state.epoch.fetch_add(1, Ordering::SeqCst);
                }
                action
            };
            self.changed.notify_waiters();

            match action {
                Action::Activate(start) => {
                    let scope = ActivationScope {
                        context: self.clone(),
                        owner: start.id,
                        parent: start.parent,
                        generation: start.generation,
                        declared_requirements: start.declared_requirements,
                        declared_provisions: start.declared_provisions,
                        services: start.services,
                        uses: start.uses,
                        completion: start.completion,
                    };
                    let outcome = match AssertUnwindSafe(start.component.activate(scope))
                        .catch_unwind()
                        .await
                    {
                        Ok(Ok(())) => ActivationOutcome::Success,
                        Ok(Err(error)) => ActivationOutcome::Error(error.to_string()),
                        Err(payload) => ActivationOutcome::Panic(panic_message(payload)),
                    };
                    let mut state = self.state.lock().await;
                    state.finish_activation(start.id, start.generation, outcome);
                    drop(state);
                    self.changed.notify_waiters();
                }
                Action::Recover {
                    id,
                    generation,
                    recoveries,
                } => {
                    let errors = run_recoveries(recoveries).await;
                    let mut state = self.state.lock().await;
                    state.finish_recovery(id, generation, errors);
                    drop(state);
                    self.changed.notify_waiters();
                }
                Action::WaitForUses(uses) => {
                    let waits = uses
                        .into_iter()
                        .map(|uses| Box::pin(async move { uses.wait_for_quiescence().await }))
                        .collect::<Vec<_>>();
                    let _ = futures::future::select_all(waits).await;
                }
                Action::Continue => {}
                Action::Done => return,
            }
        }
    }
}

fn recovery_failures(mount: MountId, errors: Vec<String>) -> Vec<ContextDiagnostic> {
    errors
        .into_iter()
        .map(|message| ContextDiagnostic::new(mount, DiagnosticStage::Recovery, message))
        .collect()
}

async fn run_recoveries(mut recoveries: Vec<Recovery>) -> Vec<String> {
    let mut errors = Vec::new();
    while let Some(recovery) = recoveries.pop() {
        match AssertUnwindSafe(recovery.run()).catch_unwind().await {
            Ok(Ok(())) => {}
            Ok(Err(error)) => errors.push(error.to_string()),
            Err(payload) => errors.push(format!("recovery panicked: {}", panic_message(payload))),
        }
    }
    errors
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "the unwind adapter consumes the caught panic payload after rendering its diagnostic"
)]
fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

impl ContextState {
    fn activation_is_open(&self, id: MountId, generation: u64) -> bool {
        self.mounts.get(&id).is_some_and(|record| {
            !record.retiring
                && matches!(
                    &record.state,
                    MountState::Activating(activation)
                        if activation.generation == generation
                            && activation.failures.is_empty()
                            && activation.target.matches(&self.published)
                )
        })
    }

    fn settled_for(&self, id: MountId) -> bool {
        let Some(record) = self.mounts.get(&id) else {
            return true;
        };
        let mut ancestors = HashSet::new();
        let mut parent = record.parent;
        while let Some(parent_id) = parent {
            ancestors.insert(parent_id);
            parent = self.mounts.get(&parent_id).and_then(|record| record.parent);
        }

        let mut relevant = HashSet::from([id]);
        loop {
            let mut changed = false;
            for (mount, record) in &self.mounts {
                if relevant.contains(mount) || ancestors.contains(mount) {
                    continue;
                }
                let target_depends_on_relevant = |target: &ActivationTarget| {
                    target
                        .providers()
                        .any(|provider| relevant.contains(&provider.mount))
                };
                // Consumers of a newly provided optional service reactivate later and are not awaited.
                let depends_on_relevant = if let Some(activation) = record.state.activation() {
                    target_depends_on_relevant(&activation.target)
                } else if matches!(record.state, MountState::Inactive) {
                    Self::resolve_target(&record.spec, &self.published)
                        .is_some_and(|resolved| target_depends_on_relevant(&resolved.target))
                } else {
                    false
                };
                if depends_on_relevant
                    || record
                        .parent
                        .is_some_and(|parent| relevant.contains(&parent))
                {
                    relevant.insert(*mount);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        relevant.into_iter().all(|mount| {
            let Some(record) = self.mounts.get(&mount) else {
                return true;
            };
            match record.state {
                MountState::Active(_) | MountState::Failed(_) => !record.retiring,
                MountState::Inactive => {
                    !record.retiring
                        && Self::resolve_target(&record.spec, &self.published).is_none()
                }
                MountState::Activating(_)
                | MountState::Draining(_)
                | MountState::RecoveryRunning(_) => false,
            }
        })
    }

    fn next_action(&mut self) -> Action {
        self.reconcile_withdrawals();
        let mut ids = self.mounts.keys().copied().collect::<Vec<_>>();
        ids.sort_unstable();

        if let Some(id) = ids.iter().copied().find(|id| {
            self.mounts.get(id).is_some_and(|record| {
                record.retiring
                    && matches!(record.state, MountState::Inactive | MountState::Failed(_))
            })
        }) {
            self.remove_recovered(id);
            return Action::Continue;
        }

        let mut waiting_uses = Vec::new();
        for id in ids.iter().copied() {
            let Some(record) = self.mounts.get(&id) else {
                continue;
            };
            let MountState::Draining(activation) = &record.state else {
                continue;
            };
            let generation = ProviderGeneration {
                mount: id,
                activation: activation.generation,
            };
            let has_dependents = self.mounts.iter().any(|(other_id, other)| {
                other_id != &id
                    && other
                        .state
                        .activation()
                        .is_some_and(|activation| activation.target.depends_on(generation))
            });
            let has_children = self
                .mounts
                .iter()
                .any(|(child, record)| child != &id && record.parent == Some(id));
            if has_dependents || has_children {
                continue;
            }
            if !activation.uses.is_quiescent() {
                waiting_uses.push(activation.uses.clone());
                continue;
            }

            let record = self
                .mounts
                .get_mut(&id)
                .expect("selected recovery mount remains under the same lock");
            let state = std::mem::replace(&mut record.state, MountState::Inactive);
            let MountState::Draining(mut activation) = state else {
                unreachable!("selected mount remains draining under the same lock")
            };
            let generation = activation.generation;
            let recoveries = std::mem::take(&mut activation.recoveries);
            record.state = MountState::RecoveryRunning(activation);
            return Action::Recover {
                id,
                generation,
                recoveries,
            };
        }

        for id in ids {
            let Some(record) = self.mounts.get(&id) else {
                continue;
            };
            if !matches!(record.state, MountState::Inactive) || record.retiring {
                continue;
            }
            if let Some(resolved) = Self::resolve_target(&record.spec, &self.published) {
                return Action::Activate(self.begin_activation(id, resolved));
            }
        }

        if waiting_uses.is_empty() {
            Action::Done
        } else {
            Action::WaitForUses(waiting_uses)
        }
    }

    fn begin_activation(&mut self, id: MountId, resolved: ResolvedTarget) -> ActivationStart {
        let record = self
            .mounts
            .get_mut(&id)
            .expect("selected inactive mount remains under the same lock");
        let generation = record.next_activation_generation;
        record.next_activation_generation += 1;
        let uses = UseGate::new(self.epoch.clone());
        record.state = MountState::Activating(ActivationRecord {
            generation,
            target: resolved.target,
            provisions: HashMap::new(),
            recoveries: Vec::new(),
            uses: uses.clone(),
            failures: Vec::new(),
        });
        ActivationStart {
            id,
            parent: record.parent,
            generation,
            component: record.component.clone(),
            declared_requirements: record.spec.requirement_set(),
            declared_provisions: record.spec.provision_set(),
            services: resolved.services,
            uses,
            completion: record.completion.clone(),
        }
    }

    fn finish_activation(&mut self, id: MountId, generation: u64, outcome: ActivationOutcome) {
        self.reconcile_withdrawals();
        let Some(record) = self.mounts.get_mut(&id) else {
            return;
        };
        let state = std::mem::replace(&mut record.state, MountState::Inactive);
        let MountState::Activating(mut activation) = state else {
            record.state = state;
            return;
        };
        if activation.generation != generation {
            record.state = MountState::Activating(activation);
            return;
        }
        let retiring = record.retiring;
        let spec = record.spec.clone();

        let target_is_current = !retiring
            && activation.failures.is_empty()
            && activation.target.matches(&self.published);
        let missing_provision = spec
            .provisions()
            .iter()
            .find(|provision| !activation.provisions.contains_key(provision))
            .map(|provision| provision.name());
        if target_is_current {
            match outcome {
                ActivationOutcome::Success => {
                    if let Some(name) = missing_provision {
                        activation.failures.push(ContextDiagnostic::new(
                            id,
                            DiagnosticStage::Activation,
                            format!("activation did not provide declared service `{name}`"),
                        ));
                    }
                }
                ActivationOutcome::Error(message) => activation.failures.push(
                    ContextDiagnostic::new(id, DiagnosticStage::Activation, message),
                ),
                ActivationOutcome::Panic(message) => {
                    activation.failures.push(ContextDiagnostic::new(
                        id,
                        DiagnosticStage::Activation,
                        format!("activation panicked: {message}"),
                    ));
                }
            }
        }

        if target_is_current && activation.failures.is_empty() && missing_provision.is_none() {
            let provider = ProviderGeneration {
                mount: id,
                activation: generation,
            };
            for (key, value) in std::mem::take(&mut activation.provisions) {
                self.published.insert(
                    key,
                    ProviderBinding {
                        generation: provider,
                        value,
                        uses: activation.uses.clone(),
                    },
                );
            }
            self.mounts
                .get_mut(&id)
                .expect("activating mount remains present")
                .state = MountState::Active(activation);
        } else {
            activation.uses.close();
            self.mounts
                .get_mut(&id)
                .expect("activating mount remains present")
                .state = MountState::Draining(activation);
            self.retire_children(id);
        }
    }

    fn finish_recovery(&mut self, id: MountId, generation: u64, errors: Vec<String>) {
        let Some(record) = self.mounts.get_mut(&id) else {
            return;
        };
        let state = std::mem::replace(&mut record.state, MountState::Inactive);
        let MountState::RecoveryRunning(mut activation) = state else {
            record.state = state;
            return;
        };
        if activation.generation != generation {
            record.state = MountState::RecoveryRunning(activation);
            return;
        }
        activation.failures.extend(recovery_failures(id, errors));
        let failures = activation.failures;

        if record.retiring {
            self.remove_mount(id, failures);
        } else if failures.is_empty() {
            record.state = MountState::Inactive;
        } else {
            record.state = MountState::Failed(failures);
        }
    }

    fn request_retirement(&mut self, id: MountId) {
        let active = {
            let Some(record) = self.mounts.get_mut(&id) else {
                return;
            };
            record.retiring = true;
            if let Some(activation) = record.state.activation() {
                activation.uses.close();
            }
            matches!(record.state, MountState::Active(_))
        };
        if active {
            self.begin_draining(id);
        } else {
            self.retire_children(id);
        }
    }

    fn request_carrier_failure(&mut self, id: MountId, message: String) {
        let diagnostic = ContextDiagnostic::new(id, DiagnosticStage::Carrier, message);
        let Some(record) = self.mounts.get_mut(&id) else {
            return;
        };
        if record.retiring {
            return;
        }
        let state = std::mem::replace(&mut record.state, MountState::Inactive);
        match state {
            MountState::Inactive => {
                record.state = MountState::Failed(vec![diagnostic]);
            }
            MountState::Activating(mut activation) => {
                activation.failures.push(diagnostic);
                activation.uses.close();
                record.state = MountState::Activating(activation);
                self.retire_children(id);
            }
            MountState::Active(mut activation) => {
                activation.failures.push(diagnostic);
                activation.uses.close();
                let generation = ProviderGeneration {
                    mount: id,
                    activation: activation.generation,
                };
                record.state = MountState::Draining(activation);
                self.unpublish(generation);
                self.retire_children(id);
            }
            MountState::Draining(mut activation) => {
                activation.failures.push(diagnostic);
                activation.uses.close();
                record.state = MountState::Draining(activation);
            }
            MountState::RecoveryRunning(mut activation) => {
                activation.failures.push(diagnostic);
                activation.uses.close();
                record.state = MountState::RecoveryRunning(activation);
            }
            MountState::Failed(mut failures) => {
                failures.push(diagnostic);
                record.state = MountState::Failed(failures);
            }
        }
    }

    fn restart(&mut self, id: MountId) -> bool {
        let Some(record) = self.mounts.get_mut(&id) else {
            return false;
        };
        if self.closed || record.retiring || !matches!(record.state, MountState::Failed(_)) {
            return false;
        }
        let MountState::Failed(failures) =
            std::mem::replace(&mut record.state, MountState::Inactive)
        else {
            unreachable!("restart checked the failed state under the same lock")
        };
        record.completion.retain(
            failures
                .into_iter()
                .filter(|failure| failure.stage == DiagnosticStage::Recovery)
                .collect(),
        );
        true
    }

    fn reconcile_withdrawals(&mut self) {
        loop {
            let invalid_activating = self
                .mounts
                .iter()
                .filter_map(|(id, record)| match &record.state {
                    MountState::Activating(activation)
                        if record.retiring
                            || !activation.failures.is_empty()
                            || !activation.target.matches(&self.published) =>
                    {
                        Some(*id)
                    }
                    _ => None,
                })
                .collect::<Vec<_>>();
            for id in invalid_activating {
                if let Some(activation) = self
                    .mounts
                    .get(&id)
                    .and_then(|record| record.state.activation())
                {
                    activation.uses.close();
                }
                self.retire_children(id);
            }

            let invalid_active = self.mounts.iter().find_map(|(id, record)| {
                let MountState::Active(activation) = &record.state else {
                    return None;
                };
                (record.retiring || !activation.target.matches(&self.published)).then_some(*id)
            });
            let Some(id) = invalid_active else {
                return;
            };
            self.begin_draining(id);
        }
    }

    fn begin_draining(&mut self, id: MountId) {
        let generation = {
            let Some(record) = self.mounts.get_mut(&id) else {
                return;
            };
            let state = std::mem::replace(&mut record.state, MountState::Inactive);
            let MountState::Active(activation) = state else {
                record.state = state;
                return;
            };
            activation.uses.close();
            let generation = ProviderGeneration {
                mount: id,
                activation: activation.generation,
            };
            record.state = MountState::Draining(activation);
            generation
        };
        self.unpublish(generation);
        self.retire_children(id);
    }

    fn unpublish(&mut self, generation: ProviderGeneration) {
        self.published
            .retain(|_, binding| binding.generation != generation);
    }

    fn retire_children(&mut self, id: MountId) {
        let children = self
            .mounts
            .iter()
            .filter_map(|(child, record)| (record.parent == Some(id)).then_some(*child))
            .collect::<Vec<_>>();
        for child in children {
            self.request_retirement(child);
        }
    }

    fn resolve_target(
        spec: &ComponentSpec,
        providers: &HashMap<ServiceId, ProviderBinding>,
    ) -> Option<ResolvedTarget> {
        let mut target = Vec::with_capacity(spec.requirements().len());
        let mut services = HashMap::with_capacity(spec.requirements().len());
        for requirement in spec.requirements() {
            let provider = providers.get(requirement)?;
            target.push((*requirement, Some(provider.generation)));
            services.insert(
                *requirement,
                ScopedService {
                    value: provider.value.clone(),
                    provider_uses: provider.uses.clone(),
                },
            );
        }
        for optional in spec.optional_requirements() {
            let provider = providers.get(optional);
            target.push((*optional, provider.map(|provider| provider.generation)));
            if let Some(provider) = provider {
                services.insert(
                    *optional,
                    ScopedService {
                        value: provider.value.clone(),
                        provider_uses: provider.uses.clone(),
                    },
                );
            }
        }
        Some(ResolvedTarget {
            target: ActivationTarget(target),
            services,
        })
    }

    fn dependency_cycles(&self) -> Vec<DependencyCycle> {
        let mut declared = HashMap::new();
        for (mount, record) in &self.mounts {
            if record.retiring {
                continue;
            }
            for provision in record.spec.provisions() {
                declared.insert(*provision, *mount);
            }
        }

        let mut graph = HashMap::<MountId, Vec<MountId>>::new();
        for (mount, record) in &self.mounts {
            if record.retiring || !matches!(record.state, MountState::Inactive) {
                continue;
            }
            for requirement in record.spec.requirements() {
                if self.published.contains_key(requirement) {
                    continue;
                }
                if let Some(provider) = declared.get(requirement) {
                    graph.entry(*mount).or_default().push(*provider);
                }
            }
        }
        for edges in graph.values_mut() {
            edges.sort_unstable();
            edges.dedup();
        }

        let mut cycles = BTreeSet::new();
        let mut stack = Vec::new();
        let mut positions = HashMap::new();
        let mut visited = HashSet::new();
        let mut nodes = graph.keys().copied().collect::<Vec<_>>();
        nodes.sort_unstable();
        for node in nodes {
            collect_cycles(
                node,
                &graph,
                &mut stack,
                &mut positions,
                &mut visited,
                &mut cycles,
            );
        }
        cycles
            .into_iter()
            .map(|mounts| DependencyCycle { mounts })
            .collect()
    }

    fn remove_recovered(&mut self, id: MountId) {
        let failures = match self.mounts.get_mut(&id).map(|record| &mut record.state) {
            Some(MountState::Failed(failures)) => std::mem::take(failures),
            _ => Vec::new(),
        };
        self.remove_mount(id, failures);
    }

    fn remove_mount(&mut self, id: MountId, failures: Vec<ContextDiagnostic>) {
        let Some(record) = self.mounts.remove(&id) else {
            return;
        };
        record.completion.finish(
            failures
                .into_iter()
                .filter(|failure| failure.stage == DiagnosticStage::Recovery)
                .collect(),
        );
        if let Some(Retirement::Failed(failures)) = record.completion.outcome()
            && let Some(parent) = record
                .parent
                .and_then(|parent| self.mounts.get_mut(&parent))
                .and_then(|parent| parent.state.activation_mut())
                .filter(|activation| !activation.uses.is_accepting())
        {
            parent.failures.extend(failures);
        }
    }
}

fn collect_cycles(
    node: MountId,
    graph: &HashMap<MountId, Vec<MountId>>,
    stack: &mut Vec<MountId>,
    positions: &mut HashMap<MountId, usize>,
    visited: &mut HashSet<MountId>,
    cycles: &mut BTreeSet<Vec<MountId>>,
) {
    if let Some(position) = positions.get(&node).copied() {
        let mut cycle = stack[position..].to_vec();
        if let Some((minimum, _)) = cycle.iter().enumerate().min_by_key(|(_, mount)| **mount) {
            cycle.rotate_left(minimum);
        }
        cycles.insert(cycle);
        return;
    }
    if !visited.insert(node) {
        return;
    }

    positions.insert(node, stack.len());
    stack.push(node);
    if let Some(edges) = graph.get(&node) {
        for next in edges {
            collect_cycles(*next, graph, stack, positions, visited, cycles);
        }
    }
    stack.pop();
    positions.remove(&node);
}
