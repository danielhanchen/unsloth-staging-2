// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod source;

use crate::runtime::RuntimeHost;
use color_eyre::eyre::{Result, bail, eyre};
use mimir_plugin::Package;

pub(crate) async fn install(
    runtime: &RuntimeHost,
    input: &str,
    sha256: Option<&str>,
) -> Result<Package> {
    let resolved = source::resolve(
        input,
        sha256,
        &runtime.config_store().agent_dir().join("cache"),
    )
    .await?;
    let engine = runtime.plugin_engine()?;
    let checked = engine
        .check_package(&resolved.directory)
        .map_err(|error| eyre!("{error}"))?;
    crate::runtime::check_configuration_schema(&checked.package)
        .map_err(|error| eyre!("{error}"))?;
    if resolved
        .expected_version
        .as_ref()
        .is_some_and(|version| version != &checked.package.version.to_string())
    {
        bail!("plugin manifest version does not match resolved npm package version");
    }
    engine
        .install_with_receipt(
            &resolved.directory,
            &runtime.config_store().agent_dir().join("plugins"),
            Some(&resolved.receipt),
        )
        .map_err(|error| eyre!("{error}"))
}

#[derive(Debug, Clone)]
pub(crate) struct PluginEdit(pub(crate) crate::config::JsonEntry);

impl PluginEdit {
    pub(crate) fn text(&self) -> String {
        serde_json::to_string_pretty(
            self.0
                .value()
                .filter(|value| !value.is_null())
                .unwrap_or(&serde_json::json!({"enabled": true})),
        )
        .expect("JSON value serializes")
    }
    pub(crate) fn save(
        &self,
        store: &crate::config::ConfigStore,
        cwd: &std::path::Path,
        trusted: bool,
        text: &str,
    ) -> Result<(), String> {
        let value = serde_json::from_str(text).map_err(|_| "invalid plugin JSON".to_string())?;
        crate::runtime::save_plugin_settings(store, cwd, trusted, &self.0, value)
    }
    pub(crate) fn set_enabled(
        &self,
        store: &crate::config::ConfigStore,
        cwd: &std::path::Path,
        trusted: bool,
        enabled: bool,
    ) -> Result<(), String> {
        let value = self
            .0
            .with_enabled(enabled)
            .map_err(|error| error.to_string())?;
        crate::runtime::save_plugin_settings(store, cwd, trusted, &self.0, value)
    }
}
