// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_provider::{
    CompletionRequest, CompletionStream, ProviderCapabilities,
    catalog::{CatalogModel, InvocationContext, ModelProviderCatalog},
};
use mimir_types::{MimirError, Result};

/// Descriptor and execution generation resolve together; inference never falls back to another provider.
#[derive(Clone)]
pub(crate) struct ModelRuntime {
    catalog: ModelProviderCatalog,
    primary: Option<mimir_provider::catalog::PinnedModel>,
}

impl ModelRuntime {
    pub(crate) fn new(catalog: ModelProviderCatalog) -> Self {
        Self {
            catalog,
            primary: None,
        }
    }

    /// Running tool continuations retain this pin; provider retirement still fails closed.
    pub(crate) fn pin_primary(mut self, qualified_model: &str) -> Result<Self> {
        self.primary = Some(self.catalog.pin_model(qualified_model)?);
        Ok(self)
    }

    /// Compares with this agent's committed primary, not another session's baseline; revisions cover factory changes.
    pub(crate) fn primary_is_current(&self) -> bool {
        self.primary.as_ref().is_none_or(|primary| {
            self.catalog.model(&primary.descriptor().id).as_ref() == Some(primary.descriptor())
        })
    }

    pub(crate) fn resolve(&self, qualified_model: &str) -> Result<CatalogModel> {
        if let Some(primary) = &self.primary
            && primary.descriptor().id == qualified_model
        {
            primary.validate()?;
            return Ok(primary.descriptor().clone());
        }
        self.catalog.model(qualified_model).ok_or_else(|| {
            MimirError::Provider(format!(
                "model `{qualified_model}` is unavailable; use a qualified provider/model identity"
            ))
        })
    }

    pub(crate) fn context_window(&self, qualified_model: &str) -> u64 {
        self.resolve(qualified_model)
            .ok()
            .and_then(|model| model.model.context_window)
            .unwrap_or_default()
    }

    /// The window with its source, for what decides when history is compacted.
    pub(crate) fn window(&self, qualified_model: &str) -> crate::context_analyzer::ContextWindow {
        self.resolve(qualified_model)
            .map(|model| crate::context_analyzer::ContextWindow::of(&model.model))
            .unwrap_or_default()
    }

    pub(crate) fn capabilities(&self, qualified_model: &str) -> ProviderCapabilities {
        self.resolve(qualified_model)
            .ok()
            .map_or_else(ProviderCapabilities::default, |model| {
                model.model.capabilities
            })
    }

    pub(crate) async fn complete_exact(
        &self,
        selection: &CatalogModel,
        request: CompletionRequest,
        context: InvocationContext,
    ) -> Result<CompletionStream> {
        if let Some(primary) = &self.primary
            && primary.descriptor() == selection
        {
            return primary.infer(request, context).await;
        }
        self.catalog
            .infer_exact(
                &selection.id,
                selection.generation,
                selection.revision,
                request,
                context,
            )
            .await
    }
}
