// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{cell::RefCell, collections::HashMap, rc::Rc};

use mimir_plugin_sdk::{
    CallContext, Commands, Plugin,
    exports::human_command_handler::{CommandOutcome, CommandRequest},
    raw::{human_commands, session_control as api, tool_invocation},
};
use serde::Deserialize;
use serde_json::{Value, json};

struct Probe {
    _command: human_commands::Registration,
    sessions: RefCell<HashMap<String, Rc<api::Session>>>,
}

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
enum Action {
    Drain {
        idle_only: bool,
    },
    Tools {
        name: Option<String>,
        tool: Option<String>,
        input: Value,
    },
    List {
        cwd: Option<String>,
        cursor: Option<String>,
    },
    Create {
        name: String,
        cwd: String,
        configuration: api::ConfigurationChange,
    },
    Open {
        name: String,
        id: String,
    },
    Drop {
        name: String,
    },
    Close {
        name: String,
    },
    Quiescence {
        name: String,
    },
    CloseIfQuiescent {
        name: String,
        epoch: u64,
    },
    /// Without a name, the callback's current session.
    Status {
        name: Option<String>,
    },
    Models {
        name: Option<String>,
    },
    RefreshModels {
        name: Option<String>,
    },
    ReadEntries {
        name: Option<String>,
        selection: api::EntrySelection,
    },
    View {
        name: String,
        count: usize,
    },
    /// Without a name, the callback's current session.
    Notify {
        name: Option<String>,
        notice: api::Notice,
    },
    SubmittedRequest {
        name: Option<String>,
        key: String,
    },
    Prompt {
        name: String,
        input: api::Input,
        delivery: api::Delivery,
        #[serde(default)]
        key: Option<String>,
        wait: bool,
    },
}

impl Plugin for Probe {
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT plugin ABI fixes activation as async while this fixture completes synchronously"
    )]
    async fn activate(_: &CallContext) -> Result<Self, String> {
        let command = human_commands::add(&human_commands::Descriptor {
            name: "session-probe".into(),
            description: "Exercise owned session controls".into(),
            aliases: Vec::new(),
            argument: human_commands::Argument::Optional("JSON action".into()),
            // Must remain usable while a model request is in flight.
            availability: human_commands::Availability::Any,
            order: 0,
        })?;
        Ok(Self {
            _command: command,
            sessions: RefCell::new(HashMap::new()),
        })
    }
}

impl Probe {
    fn session(&self, name: &str) -> Result<Rc<api::Session>, String> {
        self.sessions
            .borrow()
            .get(name)
            .cloned()
            .ok_or_else(|| format!("unknown attachment: {name}"))
    }

    fn named_or_current(
        &self,
        context: &CallContext,
        name: Option<String>,
    ) -> Result<Rc<api::Session>, String> {
        match name {
            Some(name) => self.session(&name),
            None => Ok(Rc::new(
                api::current(context)?.ok_or("this call has no associated session")?,
            )),
        }
    }

    async fn attach(
        &self,
        context: &CallContext,
        name: String,
        session: api::Session,
    ) -> Result<Value, String> {
        let state = session.state(context).await?;
        self.sessions.borrow_mut().insert(name, Rc::new(session));
        serde_json::to_value(state).map_err(|error| error.to_string())
    }
}

impl Commands for Probe {
    #[expect(
        clippy::too_many_lines,
        reason = "the fixture dispatches the session-control operations exercised by the integration test"
    )]
    async fn command(
        &self,
        context: &CallContext,
        request: CommandRequest,
    ) -> Result<CommandOutcome, String> {
        let action = serde_json::from_str(&request.tail).map_err(|error| error.to_string())?;
        let result = match action {
            Action::Drain { idle_only } => json!(api::drain(context, idle_only).await?),
            Action::Tools { name, tool, input } => {
                let target = name.as_deref().map(|name| self.session(name)).transpose()?;
                let snapshot = tool_invocation::acquire(context, target.as_deref()).await?;
                if let Some(tool) = tool {
                    let result = snapshot
                        .invoke(tool, mimir_plugin_sdk::json::to_wire(&input)?)
                        .await?;
                    json!(result)
                } else {
                    json!(snapshot.list())
                }
            }
            Action::List { cwd, cursor } => json!(api::list(context, cwd, cursor).await?),
            Action::Models { name } => json!(
                self.named_or_current(context, name)?
                    .models(context)
                    .await?
            ),
            Action::RefreshModels { name } => json!(
                self.named_or_current(context, name)?
                    .refresh_models(context)
                    .await?
            ),
            Action::Create {
                name,
                cwd,
                configuration,
            } => {
                self.attach(
                    context,
                    name,
                    api::create(
                        context,
                        cwd,
                        configuration,
                        None,
                        api::SummaryDefault::Inherit,
                    )
                    .await?,
                )
                .await?
            }
            Action::Open { name, id } => {
                self.attach(
                    context,
                    name,
                    api::open(context, id, None, api::SummaryDefault::Inherit).await?,
                )
                .await?
            }
            Action::Drop { name } => {
                self.sessions
                    .borrow_mut()
                    .remove(&name)
                    .ok_or("unknown attachment")?;
                json!({"released": name})
            }
            Action::Close { name } => {
                self.session(&name)?.close(context).await?;
                self.session(&name)?.close(context).await?;
                let after = match self.session(&name)?.state(context).await {
                    Err(api::SessionError::Closed) => "closed",
                    _ => "open",
                };
                self.sessions.borrow_mut().remove(&name);
                json!({"closed": name, "after": after})
            }
            Action::Quiescence { name } => json!(self.session(&name)?.quiescence(context)?),
            Action::CloseIfQuiescent { name, epoch } => {
                let result = self
                    .session(&name)?
                    .close_if_quiescent(context, epoch)
                    .await?;
                if result.released {
                    self.sessions.borrow_mut().remove(&name);
                }
                json!(result)
            }
            Action::Status { name } => {
                json!(self.named_or_current(context, name)?.state(context).await?)
            }
            Action::SubmittedRequest { name, key } => {
                json!(
                    self.named_or_current(context, name)?
                        .submitted_request(context, key)
                        .await?
                )
            }
            Action::ReadEntries { name, selection } => {
                let page = self
                    .named_or_current(context, name)?
                    .read_entries(context, selection)
                    .await?;
                let bytes: u64 = page
                    .entries
                    .iter()
                    .map(|entry| match entry {
                        api::PageEntry::Entry(entry) => {
                            u64::try_from(serde_json::to_vec(entry).unwrap().len()).unwrap()
                        }
                        api::PageEntry::Oversized(header) => u64::try_from(
                            json!({"id": header.id, "bytes": header.bytes})
                                .to_string()
                                .len(),
                        )
                        .unwrap(),
                    })
                    .sum();
                if bytes != page.bytes {
                    return Err(format!(
                        "host page bytes {} differ from SDK JSON {bytes}",
                        page.bytes
                    ));
                }
                json!(page)
            }
            Action::View { name, count } => {
                let mut view = self.session(&name)?.open_view(api::ViewDetail::Full)?;
                let mut items = Vec::new();
                while items.len() < count {
                    items.push(view.next().await.ok_or("the view ended")?);
                }
                json!(items)
            }
            Action::Notify {
                name: Some(name),
                notice,
            } => {
                self.session(&name)?.notify(&notice)?;
                json!({"notified": true})
            }
            Action::Notify { name: None, notice } => {
                match mimir_plugin_sdk::notify_current(context, &notice) {
                    Ok(notified) => json!({"notified": notified}),
                    Err(api::SessionError::Invalid(message)) => {
                        return Err(format!("invalid: {message}"));
                    }
                    Err(error) => return Err(error.into()),
                }
            }
            Action::Prompt {
                name,
                input,
                delivery,
                key,
                wait,
            } => {
                let session = self.session(&name)?;
                let mut view = session.open_view(api::ViewDetail::Lifecycle)?;
                let id = session.prompt(context, input, delivery, key).await?;
                if wait {
                    loop {
                        let event = view
                            .next()
                            .await
                            .ok_or("the view ended before completion")?;
                        if let api::ViewItem::Completed(completion) = event.item
                            && completion.request_id == id
                        {
                            break json!(completion);
                        }
                    }
                } else {
                    json!({"accepted": id})
                }
            }
        };
        Ok(CommandOutcome::Display(result.to_string()))
    }
}

mimir_plugin_sdk::export!(Probe, commands);
