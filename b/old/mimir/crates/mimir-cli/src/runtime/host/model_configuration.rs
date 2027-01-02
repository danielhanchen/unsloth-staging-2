// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::RuntimeHost;

pub(super) fn attach(
    service: mimir_plugin::ModelRuntimeService,
    runtime: RuntimeHost,
) -> mimir_plugin::ModelRuntimeService {
    let store = runtime.config_store().clone();
    service.with_native_configuration(
        move || {
            store
                .native_model_settings()?
                .into_iter()
                .map(guest_settings)
                .collect()
        },
        move |provider, model, patch, remove, _context| {
            let runtime = runtime.clone();
            async move {
                let patch = crate::agent::guest_interception_codec::json_from_wit(patch)?;
                let saved = runtime
                    .save_native_model_settings(&provider, &model, &patch, &remove)
                    .await?;
                guest_settings(saved)
            }
        },
    )
}

impl RuntimeHost {
    pub(crate) async fn save_native_model_settings(
        &self,
        provider: &str,
        model: &str,
        patch: &serde_json::Value,
        remove: &[String],
    ) -> Result<crate::config::NativeModelSettings, String> {
        let saved = self
            .config_store()
            .save_native_model_settings(provider, model, patch, remove)?;
        for controller in self.sessions.live() {
            controller
                .reload_native_model_settings()
                .await
                .map_err(|error| {
                    format!("Model settings were saved, but session refresh failed: {error}")
                })?;
        }
        Ok(saved)
    }
}

fn guest_settings(
    settings: crate::config::NativeModelSettings,
) -> Result<mimir_plugin::NativeModelSettings, String> {
    Ok(mimir_plugin::NativeModelSettings {
        provider_id: settings.provider_id,
        model_id: settings.model_id,
        name: settings.name,
        effective: crate::agent::guest_interception_codec::json_to_wit(&settings.effective)?,
        overrides: crate::agent::guest_interception_codec::json_to_wit(&settings.overrides)?,
    })
}
