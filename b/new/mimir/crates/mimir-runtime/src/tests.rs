// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use tokio::sync::Notify;

use crate::{
    ActivationScope, AppliedEffect, BoxError, Component, ComponentResult, ComponentSpec, Context,
    ContextError, Effect, MountHandle, MountId, ServiceKey,
};

const REGISTRY: ServiceKey<Registry> = ServiceKey::new("tests.registry");
const FOREIGN_REGISTRY: ServiceKey<Registry> = ServiceKey::new("tests.foreign-registry");
#[derive(Clone, Debug, Eq, PartialEq)]
struct Registration {
    id: u64,
    owner: MountId,
    label: String,
    result: String,
}

#[derive(Default)]
struct RegistryState {
    next_id: u64,
    live: BTreeMap<u64, Registration>,
    installed: Vec<Registration>,
    recovered: Vec<Registration>,
}

#[derive(Clone, Default)]
struct Registry {
    state: Arc<Mutex<RegistryState>>,
}

impl Registry {
    fn effect(
        &self,
        label: impl Into<String>,
        gate: Option<Arc<RecoveryGate>>,
    ) -> Effect<Registration> {
        let registry = self.clone();
        let label = label.into();
        Effect::new(move |owner| async move {
            let registration = {
                let mut state = registry.state.lock().expect("registry lock");
                state.next_id += 1;
                let registration = Registration {
                    id: state.next_id,
                    owner,
                    result: format!("{label}@{owner}"),
                    label,
                };
                state.live.insert(registration.id, registration.clone());
                state.installed.push(registration.clone());
                registration
            };

            let recovery_registry = registry.clone();
            let recovered = registration.clone();
            Ok::<_, BoxError>(AppliedEffect::new(registration, move || async move {
                if let Some(gate) = gate {
                    gate.started.notify_one();
                    gate.release.notified().await;
                }
                let mut state = recovery_registry.state.lock().expect("registry lock");
                let removed = state.live.remove(&recovered.id);
                assert_eq!(removed.as_ref(), Some(&recovered));
                state.recovered.push(recovered);

                Ok::<_, BoxError>(())
            }))
        })
    }

    fn resolve(&self, handle: &Registration) -> Option<String> {
        self.state
            .lock()
            .expect("registry lock")
            .live
            .get(&handle.id)
            .filter(|live| *live == handle)
            .map(|live| live.result.clone())
    }

    fn live(&self) -> Vec<Registration> {
        self.state
            .lock()
            .expect("registry lock")
            .live
            .values()
            .cloned()
            .collect()
    }

    fn installed_labels(&self) -> Vec<String> {
        self.state
            .lock()
            .expect("registry lock")
            .installed
            .iter()
            .map(|registration| registration.label.clone())
            .collect()
    }

    fn recovered_labels(&self) -> Vec<String> {
        self.state
            .lock()
            .expect("registry lock")
            .recovered
            .iter()
            .map(|registration| registration.label.clone())
            .collect()
    }
}

#[derive(Default)]
struct ActivationGate {
    reached: Notify,
    resume: Notify,
}

#[derive(Default)]
struct RecoveryGate {
    started: Notify,
    release: Notify,
}

struct RegistryProvider {
    registry: Registry,
    include_foreign_key: bool,
}

#[async_trait]
impl Component for RegistryProvider {
    fn spec(&self) -> ComponentSpec {
        let spec = ComponentSpec::new().provide(REGISTRY);
        if self.include_foreign_key {
            spec.provide(FOREIGN_REGISTRY)
        } else {
            spec
        }
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope.provide(REGISTRY, self.registry.clone()).await?;
        if self.include_foreign_key {
            scope
                .provide(FOREIGN_REGISTRY, self.registry.clone())
                .await?;
        }
        Ok(())
    }
}

async fn context_with_registry(registry: Registry) -> (Context, MountHandle) {
    let context = Context::new();
    let provider = context
        .mount(Arc::new(RegistryProvider {
            registry,
            include_foreign_key: false,
        }))
        .await
        .expect("registry provider");
    (context, provider)
}

struct Episode {
    labels: Vec<&'static str>,
    outputs: Arc<Mutex<BTreeMap<MountId, Vec<Registration>>>>,
    activation_gate: Option<Arc<ActivationGate>>,
    recovery_gate: Option<(&'static str, Arc<RecoveryGate>)>,
}

impl Episode {
    fn new(labels: impl IntoIterator<Item = &'static str>) -> Self {
        Self {
            labels: labels.into_iter().collect(),
            outputs: Arc::new(Mutex::new(BTreeMap::new())),
            activation_gate: None,
            recovery_gate: None,
        }
    }

    fn with_activation_gate(mut self, gate: Arc<ActivationGate>) -> Self {
        self.activation_gate = Some(gate);
        self
    }

    fn with_recovery_gate(mut self, label: &'static str, gate: Arc<RecoveryGate>) -> Self {
        self.recovery_gate = Some((label, gate));
        self
    }

    fn output(&self, owner: MountId) -> Registration {
        self.outputs
            .lock()
            .expect("outputs lock")
            .get(&owner)
            .expect("owner output")
            .first()
            .expect("registration output")
            .clone()
    }

    fn outputs(&self, owner: MountId) -> Vec<Registration> {
        self.outputs
            .lock()
            .expect("outputs lock")
            .get(&owner)
            .expect("owner outputs")
            .clone()
    }
}

#[async_trait]
impl Component for Episode {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().require(REGISTRY)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let registry = scope.require(REGISTRY).await?;
        for (index, label) in self.labels.iter().enumerate() {
            let recovery_gate = self
                .recovery_gate
                .as_ref()
                .filter(|(gated_label, _)| gated_label == label)
                .map(|(_, gate)| gate.clone());
            let registration = scope
                .install(registry.effect(*label, recovery_gate))
                .await?;
            self.outputs
                .lock()
                .expect("outputs lock")
                .entry(scope.owner())
                .or_default()
                .push(registration);

            if index == 0
                && let Some(gate) = &self.activation_gate
            {
                gate.reached.notify_one();
                gate.resume.notified().await;
            }
        }
        Ok(())
    }
}

async fn assert_foreign_survivor(
    first_label: &'static str,
    second_label: &'static str,
    retire_first: bool,
) {
    let registry = Registry::default();
    let (context, provider) = context_with_registry(registry.clone()).await;
    let first_definition = Arc::new(Episode::new([first_label]));
    let second_definition = Arc::new(Episode::new([second_label]));

    let first = context
        .mount(first_definition.clone())
        .await
        .expect("first mount");
    let second = context
        .mount(second_definition.clone())
        .await
        .expect("second mount");
    let first_registration = first_definition.output(first.id());
    let second_registration = second_definition.output(second.id());

    let (retired, retired_registration, survivor, survivor_registration) = if retire_first {
        (&first, &first_registration, &second, &second_registration)
    } else {
        (&second, &second_registration, &first, &first_registration)
    };
    retired.retire().await;

    assert_eq!(registry.resolve(retired_registration), None);
    assert_eq!(
        registry.resolve(survivor_registration),
        Some(survivor_registration.result.clone())
    );
    assert_eq!(registry.live(), vec![survivor_registration.clone()]);

    survivor.retire().await;
    provider.retire().await;
}

#[tokio::test]
async fn retiring_either_owner_in_either_mount_order_preserves_the_exact_survivor() {
    assert_foreign_survivor("A", "B", true).await;
    assert_foreign_survivor("A", "B", false).await;
    assert_foreign_survivor("B", "A", true).await;
    assert_foreign_survivor("B", "A", false).await;
}

#[tokio::test]
async fn interleaved_effects_recover_lifo_await_each_inverse_and_preserve_foreign_results() {
    let registry = Registry::default();
    let (context, provider) = context_with_registry(registry.clone()).await;
    let activation_gate = Arc::new(ActivationGate::default());
    let recovery_gate = Arc::new(RecoveryGate::default());
    let a_definition = Arc::new(
        Episode::new(["A1", "A2"])
            .with_activation_gate(activation_gate.clone())
            .with_recovery_gate("A2", recovery_gate.clone()),
    );
    let b_definition = Arc::new(Episode::new(["B1"]));

    let a_context = context.clone();
    let a_for_mount = a_definition.clone();
    let a_mount = tokio::spawn(async move { a_context.mount(a_for_mount).await });
    activation_gate.reached.notified().await;

    let b = context
        .mount(b_definition.clone())
        .await
        .expect("foreign mount");
    activation_gate.resume.notify_one();
    let a = a_mount.await.expect("activation task").expect("A mount");

    assert_eq!(registry.installed_labels(), ["A1", "B1", "A2"]);
    let a_outputs = a_definition.outputs(a.id());
    let b_output = b_definition.output(b.id());

    let retirement = tokio::spawn(async move { a.retire().await });
    recovery_gate.started.notified().await;
    assert!(
        !retirement.is_finished(),
        "retirement returned before inverse"
    );
    assert_eq!(
        registry.resolve(&a_outputs[1]),
        Some(a_outputs[1].result.clone())
    );
    assert_eq!(registry.resolve(&b_output), Some(b_output.result.clone()));

    recovery_gate.release.notify_one();
    retirement.await.expect("retirement task");

    assert_eq!(registry.recovered_labels(), ["A2", "A1"]);
    assert_eq!(registry.resolve(&a_outputs[0]), None);
    assert_eq!(registry.resolve(&a_outputs[1]), None);
    assert_eq!(registry.resolve(&b_output), Some(b_output.result.clone()));
    assert_eq!(registry.live(), vec![b_output.clone()]);

    b.retire().await;
    provider.retire().await;
}

#[tokio::test]
async fn two_mounts_of_one_definition_have_independent_owners_and_ledgers() {
    let registry = Registry::default();
    let (context, provider) = context_with_registry(registry.clone()).await;
    let definition = Arc::new(Episode::new(["shared-definition"]));

    let first = context
        .mount(definition.clone())
        .await
        .expect("first instance");
    let second = context
        .mount(definition.clone())
        .await
        .expect("second instance");
    let first_output = definition.output(first.id());
    let second_output = definition.output(second.id());

    assert_ne!(first.id(), second.id());
    assert_ne!(first_output, second_output);
    assert_eq!(first_output.owner, first.id());
    assert_eq!(second_output.owner, second.id());

    first.retire().await;
    assert_eq!(registry.resolve(&first_output), None);
    assert_eq!(
        registry.resolve(&second_output),
        Some(second_output.result.clone())
    );
    assert_eq!(registry.live(), vec![second_output.clone()]);

    second.retire().await;
    provider.retire().await;
}

struct ServiceProbe {
    observed_undeclared: Arc<Mutex<bool>>,
}

#[async_trait]
impl Component for ServiceProbe {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().require(REGISTRY)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let _declared = scope.require(REGISTRY).await?;
        let Err(error) = scope.require(FOREIGN_REGISTRY).await else {
            panic!("undeclared key must be unavailable through this scope")
        };
        *self.observed_undeclared.lock().expect("probe lock") = matches!(
            error,
            ContextError::UndeclaredService { mount, name }
                if mount == scope.owner() && name == FOREIGN_REGISTRY.name()
        );
        Ok(())
    }
}

#[tokio::test]
async fn scope_exposes_only_declared_semantic_service_keys() {
    let registry = Registry::default();
    let context = Context::new();
    let provider = context
        .mount(Arc::new(RegistryProvider {
            registry,
            include_foreign_key: true,
        }))
        .await
        .expect("provider under two semantic keys");
    let observed_undeclared = Arc::new(Mutex::new(false));

    let probe = context
        .mount(Arc::new(ServiceProbe {
            observed_undeclared: observed_undeclared.clone(),
        }))
        .await
        .expect("probe mount");

    assert!(*observed_undeclared.lock().expect("probe lock"));
    probe.retire().await;
    provider.retire().await;
}

struct Parent {
    child: Arc<dyn Component>,
    output: Arc<Mutex<Option<Registration>>>,
}

#[async_trait]
impl Component for Parent {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().require(REGISTRY)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let registry = scope.require(REGISTRY).await?;
        let output = scope.install(registry.effect("parent", None)).await?;
        *self.output.lock().expect("parent output lock") = Some(output);
        scope.mount(self.child.clone()).await?;
        Ok(())
    }
}

#[tokio::test]
async fn child_mount_is_owned_by_its_activation_and_recovers_before_the_parent() {
    let registry = Registry::default();
    let (context, provider) = context_with_registry(registry.clone()).await;
    let child = Arc::new(Episode::new(["child"]));
    let parent_output = Arc::new(Mutex::new(None));
    let parent = context
        .mount(Arc::new(Parent {
            child,
            output: parent_output.clone(),
        }))
        .await
        .expect("parent mount");

    let parent_registration = parent_output
        .lock()
        .expect("parent output lock")
        .clone()
        .expect("parent registration");
    let child_registration = registry
        .live()
        .into_iter()
        .find(|registration| registration.label == "child")
        .expect("child registration");

    parent.retire().await;

    assert_eq!(registry.resolve(&child_registration), None);
    assert_eq!(registry.resolve(&parent_registration), None);
    assert_eq!(registry.recovered_labels(), ["child", "parent"]);
    assert!(registry.live().is_empty());
    provider.retire().await;
}
