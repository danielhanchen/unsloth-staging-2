// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

pub(crate) mod activity;
pub(crate) mod config;
pub(crate) mod controller;
mod events;
mod host;
pub(crate) use host::studio_local;
pub(crate) mod notices;
mod plugins;
pub(crate) use events::SessionEventPersistence;
pub(crate) use mimir_plugin::Frontend as SessionFrontend;
pub(crate) use plugins::{
    PluginSelectionPlan, check_configuration_schema, log_directory as plugin_log_directory,
    save_plugin_settings, select_plugins,
};

pub(crate) use host::{ConfiguredHooksSnapshot, PluginLoaderSnapshot};
pub(crate) use host::{
    RuntimeHost, SessionHost, SessionHostFollowUp, SessionHostOpen, SessionOpenError,
};

pub(crate) mod session_registry;
