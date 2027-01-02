// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_runtime::ServiceKey;

use super::{ActivationScope, Component, ComponentResult, ComponentSpec, async_trait};

pub(super) struct TuiAttachment {
    pub(super) broker: mimir_plugin::TuiBrokerService,
    pub(super) commands: crate::commands::HumanCommandRegistry,
}

#[async_trait]
impl Component for TuiAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(mimir_plugin::TUI_BROKER_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        for (descriptor, parse) in crate::commands::tui_commands() {
            let registry = self.commands.clone();
            scope
                .install(mimir_runtime::Effect::new(move |_| async move {
                    let owner = crate::commands::CommandOwner::native("mimir.tui-commands");
                    let command = registry.add(owner.clone(), descriptor, move |tail| {
                        let result = parse(tail).map(crate::commands::CommandOutcome::Native);
                        async move { result }
                    })?;
                    Ok(mimir_runtime::AppliedEffect::new((), move || async move {
                        registry.withdraw(&owner, command.generation()).await?;
                        Ok(())
                    }))
                }))
                .await?;
        }
        scope
            .provide(mimir_plugin::TUI_BROKER_SERVICE, self.broker.clone())
            .await?;
        Ok(())
    }
}

pub(super) struct ServiceAttachment<T> {
    key: ServiceKey<T>,
    service: T,
}

impl<T> ServiceAttachment<T> {
    pub(super) const fn new(key: ServiceKey<T>, service: T) -> Self {
        Self { key, service }
    }
}

#[async_trait]
impl<T> Component for ServiceAttachment<T>
where
    T: Clone + Send + Sync + 'static,
{
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(self.key)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope.provide(self.key, self.service.clone()).await?;
        Ok(())
    }
}
