// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Unchanged healthy mounts are kept before any preparation; a failed preparation keeps the previous mount.

use std::{
    collections::{BTreeMap, BTreeSet},
    future::Future,
    sync::Arc,
};

use mimir_runtime::{
    Component, Context, ContextDiagnostic, DiagnosticStage, MountHandle, MountId, Retirement,
};

const RETIREMENT_PENDING: &str =
    "retirement deadline expired while waiting for admitted work or recovery";

pub(crate) trait ExtensionKind: Sync {
    type Item: Clone + PartialEq + Send + Sync;
    type Prepared: Send + Sync;

    fn id(item: &Self::Item) -> String;

    fn prepare(
        &self,
        item: &Self::Item,
    ) -> impl Future<Output = Result<Self::Prepared, String>> + Send;

    fn component(prepared: &Self::Prepared) -> Arc<dyn Component>;

    fn mounted(&self, _prepared: &Self::Prepared, _mount: &Arc<MountHandle>) {}

    /// Runs once all entries are mounted, before state is reported: consumers mounted before providers are active by now.
    fn settled(&self, _id: &str, _diagnostics: &mut Vec<String>) {}
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) enum Retained {
    #[default]
    None,
    Ids(BTreeSet<String>),
    All,
}

impl Retained {
    pub(crate) fn contains(&self, id: &str) -> bool {
        match self {
            Self::None => false,
            Self::Ids(ids) => ids.contains(id),
            Self::All => true,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Desired<I> {
    pub(crate) items: Vec<I>,
    pub(crate) retained: Retained,
    pub(crate) diagnostics: Vec<String>,
}

impl<I> Default for Desired<I> {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            retained: Retained::None,
            diagnostics: Vec::new(),
        }
    }
}

struct Live<I> {
    applied: I,
    mount: Arc<MountHandle>,
}

impl<I> Live<I> {
    async fn is_healthy(&self) -> bool {
        self.mount.retirement().await.is_none() && self.mount.failure().await.is_none()
    }
}

/// Keeps the attempted item so it is never mistaken for a failure of a newer desired revision.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LoadFailure<I> {
    pub(crate) attempted: I,
    pub(crate) diagnostic: String,
}

/// Mount observations are individually synchronized, not one atomic transaction.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ExtensionSnapshot<I> {
    pub(crate) id: String,
    pub(crate) desired: Option<I>,
    /// Removal is withheld (invalid source): an old mount may outlive its item.
    pub(crate) retained: bool,
    pub(crate) live: Option<MountSnapshot<I>>,
    pub(crate) load_failure: Option<LoadFailure<I>>,
}

impl<I: PartialEq> ExtensionSnapshot<I> {
    pub(crate) fn pending(&self) -> bool {
        match (&self.desired, &self.live) {
            (Some(desired), Some(live)) => *desired != live.applied,
            (Some(_), None) => true,
            (None, live) => live.is_some() && !self.retained,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MountSnapshot<I> {
    pub(crate) applied: I,
    pub(crate) mount_id: MountId,
    pub(crate) active_generation: Option<u64>,
    pub(crate) retirement: Option<Retirement>,
    pub(crate) failures: Option<Vec<ContextDiagnostic>>,
    /// Empty does not prove activation: activation may be in flight.
    pub(crate) missing_requirements: Vec<&'static str>,
}

#[derive(Default)]
pub(crate) struct ReconcileOutcome {
    pub(crate) changed: usize,
    pub(crate) diagnostics: Vec<String>,
    pub(crate) failed: bool,
}

impl ReconcileOutcome {
    pub(crate) fn merge(&mut self, other: Self) {
        self.changed += other.changed;
        self.diagnostics.extend(other.diagnostics);
        self.failed |= other.failed;
    }
}

pub(crate) struct Reconciler<I> {
    entries: BTreeMap<String, Live<I>>,
    load_failures: BTreeMap<String, LoadFailure<I>>,
}

impl<I> Default for Reconciler<I> {
    fn default() -> Self {
        Self {
            entries: BTreeMap::new(),
            load_failures: BTreeMap::new(),
        }
    }
}

impl<I> std::fmt::Debug for Reconciler<I> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Reconciler")
            .field("entries", &self.entries.len())
            .field("load_failures", &self.load_failures.len())
            .finish()
    }
}

impl<I: Clone + PartialEq + Send + Sync> Reconciler<I> {
    pub(crate) async fn reconcile<K: ExtensionKind<Item = I>>(
        &mut self,
        kind: &K,
        context: &Context,
        desired: &Desired<I>,
    ) -> ReconcileOutcome {
        let mut changed = BTreeSet::new();
        let mut diagnostics = desired.diagnostics.clone();
        let mut failed = match &desired.retained {
            Retained::None => false,
            Retained::Ids(ids) => !ids.is_empty(),
            Retained::All => true,
        };
        let ids = desired.items.iter().map(K::id).collect::<BTreeSet<_>>();
        self.load_failures
            .retain(|id, _| ids.contains(id) || desired.retained.contains(id));

        for id in self.entries.keys().cloned().collect::<Vec<_>>() {
            if ids.contains(&id) || desired.retained.contains(&id) {
                continue;
            }
            match self.retire(&id).await {
                Retirement::Pending => {
                    failed = true;
                    diagnostics.push(format!("{id} · retirement: {RETIREMENT_PENDING}"));
                }
                retirement => {
                    changed.insert(id.clone());
                    diagnostics.push(format!("{id} · inactive: removed from desired state"));
                    failed |= matches!(&retirement, Retirement::Failed(_));
                    report_recovery(&id, retirement, &mut diagnostics);
                }
            }
        }

        let mut mounted = Vec::new();
        for item in &desired.items {
            let id = K::id(item);
            if let Some(live) = self.entries.get(&id)
                && live.applied == *item
                && live.is_healthy().await
            {
                self.load_failures.remove(&id);
                continue;
            }
            let prepared = match kind.prepare(item).await {
                Ok(prepared) => prepared,
                Err(error) => {
                    failed = true;
                    diagnostics.push(self.record_failure(id, item, error));
                    continue;
                }
            };
            self.load_failures.remove(&id);
            if self.entries.contains_key(&id) {
                match self.retire(&id).await {
                    Retirement::Pending => {
                        failed = true;
                        diagnostics.push(format!(
                            "{id} · retirement: replacement blocked: {RETIREMENT_PENDING}"
                        ));
                        continue;
                    }
                    retirement => {
                        failed |= matches!(&retirement, Retirement::Failed(_));
                        report_recovery(&id, retirement, &mut diagnostics);
                    }
                }
                changed.insert(id.clone());
            }
            let mount = match context.mount(K::component(&prepared)).await {
                Ok(mount) => Arc::new(mount),
                Err(error) => {
                    failed = true;
                    let diagnostic = format!("{id} · mount: {error}");
                    diagnostics.push(self.record_failure(id, item, diagnostic));
                    continue;
                }
            };
            changed.insert(id.clone());
            kind.mounted(&prepared, &mount);
            mounted.push((id.clone(), Arc::clone(&mount)));
            self.entries.insert(
                id,
                Live {
                    applied: item.clone(),
                    mount,
                },
            );
        }
        // After every mount, so a consumer mounted before its provider is not reported missing it.
        for (id, mount) in mounted {
            kind.settled(&id, &mut diagnostics);
            failed |= mount.failure().await.is_some();
            report_mount_state(&id, &mount, &mut diagnostics).await;
        }
        ReconcileOutcome {
            changed: changed.len(),
            diagnostics,
            failed,
        }
    }

    pub(crate) async fn snapshot<K: ExtensionKind<Item = I>>(
        &self,
        desired: &Desired<I>,
    ) -> Vec<ExtensionSnapshot<I>> {
        let desired_items = desired
            .items
            .iter()
            .map(|item| (K::id(item), item))
            .collect::<BTreeMap<_, _>>();
        let ids = desired_items
            .keys()
            .chain(self.entries.keys())
            .chain(self.load_failures.keys())
            .cloned()
            .collect::<BTreeSet<_>>();
        let mut snapshots = Vec::with_capacity(ids.len());
        for id in ids {
            let live = match self.entries.get(&id) {
                Some(entry) => Some(MountSnapshot {
                    applied: entry.applied.clone(),
                    mount_id: entry.mount.id(),
                    active_generation: entry.mount.active_generation().await,
                    retirement: entry.mount.retirement().await,
                    failures: entry.mount.failure().await,
                    missing_requirements: entry.mount.missing_requirements().await,
                }),
                None => None,
            };
            snapshots.push(ExtensionSnapshot {
                desired: desired_items.get(&id).map(|item| (*item).clone()),
                retained: desired.retained.contains(&id),
                load_failure: self.load_failures.get(&id).cloned(),
                id,
                live,
            });
        }
        snapshots
    }

    pub(crate) fn applied(&self) -> impl Iterator<Item = &I> {
        self.entries.values().map(|entry| &entry.applied)
    }

    #[cfg(test)]
    pub(crate) fn ids(&self) -> Vec<String> {
        self.entries.keys().cloned().collect()
    }

    pub(crate) fn mount(&self, id: &str) -> Option<Arc<MountHandle>> {
        self.entries.get(id).map(|entry| Arc::clone(&entry.mount))
    }

    async fn retire(&mut self, id: &str) -> Retirement {
        let retirement = self.entries[id].mount.retire().await;
        if retirement != Retirement::Pending {
            self.entries.remove(id);
        }
        retirement
    }

    fn record_failure(&mut self, id: String, item: &I, diagnostic: String) -> String {
        self.load_failures.insert(
            id,
            LoadFailure {
                attempted: item.clone(),
                diagnostic: diagnostic.clone(),
            },
        );
        diagnostic
    }
}

fn report_failures(id: &str, failures: Vec<ContextDiagnostic>, diagnostics: &mut Vec<String>) {
    diagnostics.extend(failures.into_iter().map(|failure| {
        let stage = match failure.stage() {
            DiagnosticStage::Activation => "activation",
            DiagnosticStage::Carrier => "carrier",
            DiagnosticStage::Recovery => "recovery",
        };
        format!("{id} · {stage}: {}", failure.message())
    }));
}

fn report_recovery(id: &str, retirement: Retirement, diagnostics: &mut Vec<String>) {
    if let Retirement::Failed(failures) = retirement {
        report_failures(id, failures, diagnostics);
    }
}

async fn report_mount_state(id: &str, mount: &MountHandle, diagnostics: &mut Vec<String>) {
    if let Some(failures) = mount.failure().await {
        report_failures(id, failures, diagnostics);
    }
    let missing = mount.missing_requirements().await;
    if !missing.is_empty() {
        diagnostics.push(format!(
            "{id} · inactive: missing Services: {}",
            missing.join(", ")
        ));
    }
}
