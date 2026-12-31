// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Dismissing the modal never aborts an accepted mutation; shutdown joins every retained task.
use super::App;
use crate::{
    app::events::{AppEvent, Event},
    extensions::{
        ExtensionEntry, ExtensionInventory, ExtensionScope, ExtensionTab, edit::ExtensionEdit,
    },
    state::{ExtensionAction, ExtensionPage, ExtensionsOverlay, Overlay},
};

#[derive(Debug)]
pub(crate) enum ExtensionCompletion {
    Inventory(ExtensionInventory),
    Edit(ExtensionEdit),
    Removal {
        edit: ExtensionEdit,
        name: String,
    },
    Changed {
        inventory: ExtensionInventory,
        message: String,
        warnings: Vec<String>,
    },
}

enum Request {
    Refresh,
    Edit(ExtensionEntry, ExtensionScope),
    New(ExtensionTab, ExtensionScope),
    Save(ExtensionEdit, String),
    Toggle(ExtensionEntry, ExtensionScope),
    PrepareRemoval(ExtensionEntry, ExtensionScope),
    Remove(ExtensionEdit),
    Apply,
    Reconnect(ExtensionEntry),
}

impl App {
    pub(super) fn run_mcp_command(&mut self, command: crate::commands::McpCommand) {
        let controller = self.controller().clone();
        self.start_transition(async move {
            let outcome = match command {
                crate::commands::McpCommand::Reload => controller.reload_mcp().await?,
                crate::commands::McpCommand::Reconnect(server) => {
                    controller.reconnect_mcp(server.as_deref()).await?
                }
            };
            let (message, warnings) = match outcome {
                crate::extensions::ExtensionOutcome::Applied { diagnostics } => {
                    ("MCP reloaded.".to_string(), diagnostics)
                }
                outcome => outcome_message(outcome),
            };
            Ok(super::transition::TransitionResult::Configured {
                message,
                warnings,
                model: false,
                feedback: true,
            })
        });
    }

    pub(super) fn open_extensions(&mut self) {
        self.state.view.overlay = Overlay::Extensions(Box::new(ExtensionsOverlay::loading()));
        self.run_extension_action(ExtensionAction::Refresh);
    }

    pub(super) fn run_extension_action(&mut self, action: ExtensionAction) {
        if self.transition_pending() {
            if let Overlay::Extensions(manager) = &mut self.state.view.overlay {
                manager.error = Some("Session transition in progress; retry when ready".into());
            }
            return;
        }
        let Overlay::Extensions(manager) = &self.state.view.overlay else {
            return;
        };
        if manager.request_id.is_some() {
            return;
        }
        let selected = || manager.selected_entry().cloned();
        let request = match action {
            ExtensionAction::Refresh => Request::Refresh,
            ExtensionAction::Apply => Request::Apply,
            ExtensionAction::Reconnect => {
                let Some(entry) = selected() else {
                    return;
                };
                Request::Reconnect(entry)
            }
            ExtensionAction::Edit => {
                let Some(entry) = selected() else {
                    return;
                };
                Request::Edit(entry, manager.scope)
            }
            ExtensionAction::New => Request::New(manager.tab, manager.scope),
            ExtensionAction::Toggle => {
                let Some(entry) = selected() else {
                    return;
                };
                Request::Toggle(entry, manager.scope)
            }
            ExtensionAction::PrepareRemoval => {
                let Some(entry) = selected() else {
                    return;
                };
                Request::PrepareRemoval(entry, manager.scope)
            }
            ExtensionAction::Save => {
                let ExtensionPage::Editor { edit, text, .. } = &manager.page else {
                    return;
                };
                Request::Save(edit.clone(), text.text())
            }
            ExtensionAction::Remove => {
                let ExtensionPage::Remove { edit, .. } = &manager.page else {
                    return;
                };
                Request::Remove(edit.clone())
            }
        };
        let request_id = self.next_background_request_id();
        let Overlay::Extensions(manager) = &mut self.state.view.overlay else {
            unreachable!()
        };
        manager.request_id = Some(request_id);
        if action == ExtensionAction::Refresh {
            manager.refresh_needed = false;
        }
        manager.error = None;
        let controller = self.controller().clone();
        let session_id = self.session_id().to_string();
        let sender = self.events.sender();
        let task = tokio::spawn(async move {
            let result = execute(&controller, request).await;
            let _ = sender.send(Event::App(AppEvent::ExtensionsFinished {
                request_id,
                session_id,
                result: Box::new(result),
            }));
        });
        self.extension_tasks.insert(request_id, task);
        self.state.request_redraw();
    }

    pub(super) async fn handle_extensions_finished(
        &mut self,
        request_id: u64,
        session_id: &str,
        mut result: Result<ExtensionCompletion, String>,
    ) {
        if let Some(task) = self.extension_tasks.remove(&request_id) {
            let _ = task.await;
        }
        if session_id != self.session_id() {
            return;
        }
        if let Ok(ExtensionCompletion::Changed { warnings, .. }) = &mut result {
            for warning in std::mem::take(warnings) {
                self.state.add_warning(warning);
            }
        }
        let Overlay::Extensions(manager) = &mut self.state.view.overlay else {
            return;
        };
        if manager.request_id != Some(request_id) {
            // Keep the invalidation until the list is visible and no newer request is pending.
            if matches!(result, Ok(ExtensionCompletion::Changed { .. })) {
                manager.refresh_needed = true;
            }
            if manager.needs_refresh() {
                self.run_extension_action(ExtensionAction::Refresh);
            }
            return;
        }
        manager.request_id = None;
        match result {
            Ok(ExtensionCompletion::Inventory(inventory)) => {
                manager.loaded(inventory);
                self.refresh_startup_splash_integrations();
            }
            Ok(ExtensionCompletion::Edit(edit)) => manager.edit(edit),
            Ok(ExtensionCompletion::Removal { edit, name }) => {
                manager.page = ExtensionPage::Remove { edit, name }
            }
            Ok(ExtensionCompletion::Changed {
                inventory, message, ..
            }) => {
                manager.page = ExtensionPage::Report;
                manager.scroll = 0;
                manager.message = Some(message);
                manager.loaded(inventory);
                self.refresh_startup_splash_integrations();
            }
            Err(error) => manager.error = Some(error),
        }
        if let Overlay::Extensions(manager) = &self.state.view.overlay
            && manager.needs_refresh()
        {
            self.run_extension_action(ExtensionAction::Refresh);
        }
        self.state.request_redraw();
    }

    pub(super) async fn drain_extension_tasks(&mut self) {
        for (_, task) in self.extension_tasks.drain() {
            let _ = task.await;
        }
    }
}

async fn execute(
    controller: &crate::runtime::controller::SessionController,
    request: Request,
) -> Result<ExtensionCompletion, String> {
    let outcome = match request {
        Request::Refresh => {
            return Ok(ExtensionCompletion::Inventory(
                controller.extension_inventory().await,
            ));
        }
        Request::Edit(entry, scope) => {
            return controller
                .extension_edit(&entry, scope)
                .map(ExtensionCompletion::Edit);
        }
        Request::New(tab, scope) => {
            return controller
                .extension_new(tab, scope)
                .map(ExtensionCompletion::Edit);
        }
        Request::PrepareRemoval(entry, scope) => {
            let name = entry.name.clone();
            return controller
                .extension_removal(&entry, scope)
                .map(|edit| ExtensionCompletion::Removal { edit, name });
        }
        Request::Save(edit, text) => controller.save_extension(edit, text).await?,
        Request::Toggle(entry, scope) => controller.toggle_extension(entry, scope).await?,
        Request::Remove(edit) => controller.remove_extension(edit).await?,
        Request::Apply => controller.apply_extensions().await?,
        Request::Reconnect(entry) => {
            let crate::extensions::ExtensionTarget::Mcp { name, .. } = entry.target else {
                return Err("select an MCP server".into());
            };
            controller.reconnect_mcp(Some(&name)).await?
        }
    };
    let (message, warnings) = outcome_message(outcome);
    Ok(ExtensionCompletion::Changed {
        inventory: controller.extension_inventory().await,
        message,
        warnings,
    })
}

fn outcome_message(outcome: crate::extensions::ExtensionOutcome) -> (String, Vec<String>) {
    use crate::extensions::ExtensionOutcome;
    let message = match outcome {
        ExtensionOutcome::Saved { removed } => format!(
            "{}. Pending Apply; existing work keeps its current generation. Other sessions require their own reload.{}",
            if removed {
                "Removed selected source"
            } else {
                "Saved"
            },
            if removed {
                "\nInherited entries may reappear. Plugin configuration and private state are preserved."
            } else {
                ""
            }
        ),
        ExtensionOutcome::Applied { diagnostics } => {
            return (
                "Applied to this session and shared runtime plugins. Other sessions/processes require their own reload.".to_string(),
                diagnostics,
            );
        }
        ExtensionOutcome::Reconnected { servers } => {
            let states = servers
                .iter()
                .map(|server| {
                    format!(
                        "{}: {}{}",
                        server.name,
                        server.state.as_str(),
                        server
                            .error
                            .as_ref()
                            .map_or_else(String::new, |error| format!(" · {error}"))
                    )
                })
                .collect::<Vec<_>>();
            format!(
                "MCP reconnect completed using active configuration (not unsaved changes).\n{}",
                states.join("\n")
            )
        }
    };
    (message, Vec::new())
}
