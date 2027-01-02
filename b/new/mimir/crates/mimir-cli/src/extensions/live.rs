// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{collections::BTreeSet, path::Path};

use super::{
    ExtensionDetail, ExtensionEntry, ExtensionInventory, ExtensionScope, ExtensionTab,
    ExtensionTarget,
};
use crate::{
    config::ConfigStore,
    mcp::{McpManagementSnapshot, McpManagementSource, McpServerStatus, inventory::McpConfigState},
    runtime::{PluginLoaderSnapshot, PluginSelectionPlan},
};
use mimir_plugin::{CatalogScan, Frontend, PluginLifetime};
use mimir_runtime::Retirement;

impl ExtensionInventory {
    pub(crate) fn plugins(
        &mut self,
        catalog: &CatalogScan,
        session: &PluginSelectionPlan,
        runtime: &PluginSelectionPlan,
        snapshots: &[PluginLoaderSnapshot],
    ) {
        let ids = catalog
            .packages
            .iter()
            .map(|package| &package.id)
            .chain(
                snapshots
                    .iter()
                    .flat_map(|snapshot| snapshot.entries.iter().map(|entry| &entry.id)),
            )
            .collect::<BTreeSet<_>>();
        for id in ids {
            let package = catalog.packages.iter().find(|package| &package.id == id);
            let is_runtime = package
                .is_some_and(|package| package.lifetime == PluginLifetime::Runtime)
                || (package.is_none()
                    && snapshots
                        .iter()
                        .flat_map(|snapshot| &snapshot.entries)
                        .any(|entry| {
                            &entry.id == id
                                && entry.live.as_ref().is_some_and(|live| {
                                    live.applied.package.lifetime == PluginLifetime::Runtime
                                })
                        }));
            let plan = if is_runtime { runtime } else { session };
            let selected = plan.selected().iter().any(|entry| &entry.package.id == id);
            let status = package.map_or("pending removal", |package| {
                if !package.frontends.contains(&Frontend::Tui) {
                    "inapplicable"
                } else if plan.blocks_removal(id) {
                    "invalid"
                } else if selected {
                    "installed"
                } else {
                    "disabled"
                }
            });
            let mut details =
                package.map_or_else(Vec::new, |package| plugin_details(package, is_runtime));
            let status = plugin_observation(
                id,
                package.map(|package| &package.version),
                snapshots,
                &mut details,
            )
            .unwrap_or(status);
            self.entries.push(ExtensionEntry {
                id: format!("plugin:{id}"),
                tab: ExtensionTab::Plugins,
                scope: ExtensionScope::Global,
                name: plugin_name(id, package),
                description: package
                    .and_then(|package| package.metadata.description.clone())
                    .unwrap_or_default(),
                status: status.into(),
                details,
                target: ExtensionTarget::Plugin {
                    id: id.clone(),
                    runtime: is_runtime,
                },
                enabled: selected,
                editable: true,
            });
        }
        for diagnostic in catalog
            .diagnostics
            .iter()
            .map(mimir_plugin::Diagnostic::attributed)
            .chain(
                session
                    .diagnostics()
                    .iter()
                    .chain(runtime.diagnostics())
                    .cloned(),
            )
        {
            let diagnostic = match diagnostic.split_once(" · ") {
                Some((id, rest)) if mimir_plugin::valid_plugin_id(id) => {
                    let package = catalog.packages.iter().find(|package| package.id == id);
                    format!("{} · {rest}", plugin_name(id, package))
                }
                _ => diagnostic,
            };
            self.diagnostic(ExtensionTab::Plugins, diagnostic);
        }
    }

    pub(crate) fn mcp(
        &mut self,
        store: &ConfigStore,
        cwd: &Path,
        trusted: bool,
        snapshot: Result<McpManagementSnapshot, String>,
    ) {
        use crate::mcp::inventory::McpConfigScope;
        let catalog = crate::mcp::inventory::load(store.agent_dir(), cwd, trusted);
        let mut snapshot = match snapshot {
            Ok(snapshot) => snapshot,
            Err(message) => {
                self.diagnostic(ExtensionTab::Mcp, message);
                McpManagementSnapshot::default()
            }
        };
        for (index, entry) in catalog.entries.iter().enumerate() {
            let document = &catalog.documents[entry.document];
            let effective = catalog.effective.get(&entry.name);
            let state = effective
                .filter(|effective| effective.entry == index)
                .map_or(entry.state, |effective| effective.state);
            let shadowed = !catalog.contributes(index) && document.trusted;
            let mut status = if shadowed {
                "shadowed"
            } else {
                match state {
                    McpConfigState::Enabled => "configured",
                    McpConfigState::Disabled => "disabled",
                    McpConfigState::Tombstoned => "removed",
                    McpConfigState::Invalid => "invalid",
                    McpConfigState::TrustBlocked => "untrusted",
                    McpConfigState::LimitExceeded => "limit exceeded",
                }
            };
            let mut details = vec![ExtensionDetail::Path("Path", document.path.clone())];
            details.extend(config_keys(&entry.redacted_definition()));
            details.extend(
                entry
                    .diagnostics
                    .iter()
                    .cloned()
                    .map(ExtensionDetail::Issue),
            );
            if let Some(position) = snapshot.servers.iter().position(|server| {
                server.source == McpManagementSource::Configured
                    && server.name == entry.name
                    && server.desired_path.as_deref() == Some(document.path.as_path())
            }) {
                let server = snapshot.servers.remove(position);
                details.extend(server.diagnostics.into_iter().map(ExtensionDetail::Issue));
                if let Some(live) = &server.live {
                    mcp_details(&mut details, live);
                }
                if !shadowed
                    && !matches!(
                        state,
                        McpConfigState::Invalid
                            | McpConfigState::TrustBlocked
                            | McpConfigState::LimitExceeded
                    )
                {
                    if server.pending_apply {
                        status = "pending apply";
                    } else if let Some(live) = &server.live {
                        status = live.state.as_str();
                    }
                }
            }
            self.entries.push(ExtensionEntry {
                id: format!("mcp:{}:{}", document.path.display(), entry.name),
                tab: ExtensionTab::Mcp,
                scope: match document.scope {
                    McpConfigScope::Global => ExtensionScope::Global,
                    McpConfigScope::Workspace => ExtensionScope::Workspace,
                },
                name: entry.name.clone(),
                description: effective
                    .and_then(|entry| entry.transport)
                    .unwrap_or_default()
                    .into(),
                status: status.into(),
                details,
                enabled: state == McpConfigState::Enabled,
                editable: document.trusted,
                target: ExtensionTarget::Mcp {
                    name: entry.name.clone(),
                    edit: catalog.begin_edit(index, trusted).ok(),
                },
            });
        }
        self.retained_mcp(snapshot);
        for document in catalog.documents {
            for warning in document.diagnostics {
                self.diagnostic(ExtensionTab::Mcp, warning);
            }
        }
    }

    fn retained_mcp(&mut self, snapshot: McpManagementSnapshot) {
        for server in snapshot.servers {
            let id = match server.source {
                McpManagementSource::Configured => server.desired_path.as_ref().map_or_else(
                    || format!("mcp:retained:{}", server.name),
                    |path| format!("mcp:{}:{}", path.display(), server.name),
                ),
                source => format!("mcp:{source:?}:{}", server.name),
            };
            let source = match server.source {
                McpManagementSource::Configured => "configuration",
                McpManagementSource::Session => "session",
                McpManagementSource::Attachment => "attachment",
            };
            let mut details = vec![ExtensionDetail::Field("Source", source.into())];
            details.extend(server.diagnostics.into_iter().map(ExtensionDetail::Issue));
            if let Some(live) = &server.live {
                mcp_details(&mut details, live);
            }
            let status = if server.pending_apply {
                if server.desired_state.is_none() {
                    "pending removal"
                } else {
                    "pending apply"
                }
            } else {
                server
                    .live
                    .as_ref()
                    .map_or("not connected", |live| live.state.as_str())
            };
            self.entries.push(ExtensionEntry {
                id,
                tab: ExtensionTab::Mcp,
                scope: ExtensionScope::Effective,
                name: server.name.clone(),
                description: source.into(),
                status: status.into(),
                details,
                target: ExtensionTarget::Mcp {
                    name: server.name,
                    edit: None,
                },
                enabled: true,
                editable: false,
            });
        }
        for diagnostic in snapshot.diagnostics {
            self.diagnostic(ExtensionTab::Mcp, diagnostic);
        }
    }
}

fn plugin_name(id: &str, package: Option<&mimir_plugin::Package>) -> String {
    package
        .and_then(|package| package.metadata.name.clone())
        .unwrap_or_else(|| id.rsplit('.').next().unwrap_or(id).to_owned())
}

fn plugin_details(package: &mimir_plugin::Package, runtime: bool) -> Vec<ExtensionDetail> {
    let source = match mimir_plugin::InstallReceipt::read(&package.package_path) {
        Ok(Some(receipt)) => ExtensionDetail::Field("Source", receipt.resolved),
        Ok(None) => ExtensionDetail::Field("Source", "local".into()),
        Err(_) => ExtensionDetail::Issue("Invalid install receipt".into()),
    };
    let metadata = &package.metadata;
    let mut details = vec![
        ExtensionDetail::Field("Id", package.id.clone()),
        ExtensionDetail::Field(
            "Version",
            format!(
                "{} · {}",
                package.version,
                if runtime { "runtime" } else { "session" }
            ),
        ),
        source,
        ExtensionDetail::Path("Path", package.package_path.clone()),
    ];
    details.extend(package.configuration.as_ref().and_then(config_keys));
    for (label, values) in [
        ("Authors", &metadata.authors),
        ("Keywords", &metadata.keywords),
    ] {
        if !values.is_empty() {
            details.push(ExtensionDetail::Field(label, values.join(", ")));
        }
    }
    details.extend(
        metadata
            .license
            .clone()
            .map(|license| ExtensionDetail::Field("License", license)),
    );
    details.extend(
        metadata
            .homepage
            .clone()
            .map(|url| ExtensionDetail::Field("Homepage", url)),
    );
    details
}

/// Lists only top-level keys, never configuration values.
fn config_keys(configuration: &serde_json::Value) -> Option<ExtensionDetail> {
    let keys = configuration
        .as_object()?
        .keys()
        .map(String::as_str)
        .collect::<Vec<_>>();
    (!keys.is_empty()).then(|| ExtensionDetail::Field("Config", keys.join(", ")))
}

fn plugin_observation(
    id: &str,
    installed: Option<&semver::Version>,
    snapshots: &[PluginLoaderSnapshot],
    details: &mut Vec<ExtensionDetail>,
) -> Option<&'static str> {
    let mut status = None;
    for plugin in snapshots
        .iter()
        .flat_map(|snapshot| &snapshot.entries)
        .filter(|entry| entry.id == id)
    {
        if let Some(live) = &plugin.live {
            if installed != Some(&live.applied.package.version) {
                details.push(ExtensionDetail::Field(
                    "Mounted",
                    live.applied.package.version.to_string(),
                ));
            }
            status = Some(match &live.retirement {
                Some(Retirement::Pending) => "retiring",
                Some(Retirement::Clean) => "retired",
                Some(Retirement::Failed(_)) => "retirement failed",
                None if live.failures.is_some() => "failed",
                None if plugin.pending() => "pending apply",
                None if !live.missing_requirements.is_empty() => "inactive",
                None => "mounted",
            });
            if !live.missing_requirements.is_empty() {
                details.push(ExtensionDetail::Field(
                    "Waiting for",
                    live.missing_requirements.join(", "),
                ));
            }
            let retirement_failures = match &live.retirement {
                Some(Retirement::Failed(failures)) => failures.as_slice(),
                _ => &[],
            };
            details.extend(
                live.failures
                    .iter()
                    .flatten()
                    .chain(retirement_failures)
                    .map(|failure| ExtensionDetail::Issue(failure.message().to_owned())),
            );
        } else if plugin.desired.is_some() {
            status = Some("pending apply");
        }
        if let Some(failure) = &plugin.load_failure {
            details.push(ExtensionDetail::Issue(failure.diagnostic.clone()));
            status = Some("load failed");
        }
        if plugin.retained {
            details.push(ExtensionDetail::Issue(
                "Invalid selection; the previous version stays mounted".into(),
            ));
        }
    }
    status
}

fn mcp_details(details: &mut Vec<ExtensionDetail>, live: &McpServerStatus) {
    details.push(ExtensionDetail::Field("Transport", live.transport.into()));
    details.push(ExtensionDetail::Field(
        "Tools",
        live.tool_count
            .map_or_else(|| "unknown".into(), |count| count.to_string()),
    ));
    details.extend(live.error.iter().cloned().map(ExtensionDetail::Issue));
}
