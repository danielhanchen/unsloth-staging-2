// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use futures::{
    FutureExt as _, StreamExt as _,
    stream::{FuturesUnordered, LocalBoxStream, SelectAll},
};
use mimir_plugin_sdk::{CallContext, Frontend, Plugin, raw::session_control as api};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{cell::RefCell, collections::HashMap, rc::Rc};

struct Fixture(RefCell<HashMap<String, Rc<api::Session>>>);

impl Plugin for Fixture {
    async fn activate(_: &CallContext) -> Result<Self, String> {
        Ok(Self(RefCell::new(HashMap::new())))
    }
}

#[derive(Deserialize)]
struct Request {
    id: u64,
    #[serde(flatten)]
    action: Action,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Action {
    Create {
        handle: String,
        cwd: String,
        configuration: api::ConfigurationChange,
        project_trust: Option<bool>,
    },
    Open {
        handle: String,
        session: String,
        project_trust: Option<bool>,
    },
    List {
        cwd: Option<String>,
        cursor: Option<String>,
    },
    Catalog {
        cwd: String,
        project_trust: Option<bool>,
    },
    Models {
        handle: String,
    },
    RefreshModels {
        handle: String,
    },
    History {
        handle: String,
    },
    State {
        handle: String,
    },
    Children {
        handle: String,
    },
    Commands {
        handle: String,
    },
    Command {
        handle: String,
        name: String,
        tail: String,
    },
    View {
        handle: String,
    },
    Configure {
        handle: String,
        configuration: api::ConfigurationChange,
    },
    Prompt {
        handle: String,
        input: api::Input,
        delivery: api::Delivery,
        #[serde(default)]
        key: Option<String>,
    },
    Cancel {
        handle: String,
        request: String,
    },
    Answer {
        handle: String,
        user_request: String,
        answers: Vec<api::Answer>,
    },
    DecidePlan {
        handle: String,
        plan: String,
        fingerprint: String,
        status: api::PlanStatus,
        decision: api::PlanDecision,
    },
    AttachMcp {
        handle: String,
        servers: Vec<api::McpServer>,
    },
    Close {
        handle: String,
    },
    Release {
        handle: String,
    },
    /// Contract-only check: saved results and live events use one shared profile type.
    ProfileContract,
    Trap,
}

type Subscription = LocalBoxStream<'static, (u64, api::ViewEvent)>;

impl Fixture {
    fn session(&self, handle: &str) -> Result<Rc<api::Session>, String> {
        self.0
            .borrow()
            .get(handle)
            .cloned()
            .ok_or_else(|| "unknown attachment".into())
    }

    async fn attach(
        &self,
        context: &CallContext,
        handle: String,
        session: api::Session,
    ) -> Result<Value, String> {
        let state = session.state(context).await?;
        self.0.borrow_mut().insert(handle, Rc::new(session));
        Ok(json!(state))
    }

    async fn history(&self, context: &CallContext, handle: &str) -> Result<Value, String> {
        let session = self.session(handle)?;
        let mut view = session.open_view(api::ViewDetail::Lifecycle)?;
        let Some(api::ViewEvent {
            item: api::ViewItem::Start(start),
            ..
        }) = view.next().await
        else {
            return Err("a view starts with its capture".into());
        };
        let cut = start.root.cut;
        let page = session
            .read_entries(
                context,
                api::EntrySelection {
                    cut: cut.clone(),
                    anchor: api::EntryAnchor::Latest,
                    max_entries: 4096,
                    max_bytes: 1024 * 1024,
                },
            )
            .await?;
        let mut entries = Vec::new();
        for entry in page.entries {
            entries.push(match entry {
                api::PageEntry::Entry(entry) => json!(entry),
                api::PageEntry::Oversized(header) => {
                    let content = session.public_entry(context, &cut, &header.id)?;
                    let mut data = content.data;
                    let mut text = String::new();
                    while let Some(chunk) = data.next().await {
                        text.push_str(&chunk);
                    }
                    content.completion.await?;
                    let rows: Value =
                        serde_json::from_str(&text).map_err(|error| error.to_string())?;
                    json!({"oversized": header.id, "rows": rows})
                }
            });
        }
        Ok(json!({"cut": cut, "older": page.older, "entries": entries}))
    }

    async fn request(
        &self,
        context: &CallContext,
        request: Request,
    ) -> (Value, Option<Subscription>) {
        let mut subscription = None;
        let result: Result<Value, String> = async {
            Ok(match request.action {
                Action::Create {
                    handle,
                    cwd,
                    configuration,
                    project_trust,
                } => {
                    self.attach(
                        context,
                        handle,
                        api::create(
                            context,
                            cwd,
                            configuration,
                            project_trust,
                            api::SummaryDefault::Inherit,
                        )
                        .await?,
                    )
                    .await?
                }
                Action::Open {
                    handle,
                    session,
                    project_trust,
                } => {
                    self.attach(
                        context,
                        handle,
                        api::open(
                            context,
                            session,
                            project_trust,
                            api::SummaryDefault::Inherit,
                        )
                        .await?,
                    )
                    .await?
                }
                Action::List { cwd, cursor } => json!(api::list(context, cwd, cursor).await?),
                Action::Catalog { cwd, project_trust } => {
                    json!(api::catalog(context, cwd, project_trust).await?)
                }
                Action::Models { handle } => json!(self.session(&handle)?.models(context).await?),
                Action::RefreshModels { handle } => {
                    json!(self.session(&handle)?.refresh_models(context).await?)
                }
                Action::History { handle } => self.history(context, &handle).await?,
                Action::ProfileContract => {
                    use mimir_plugin_sdk::raw::{agent_types, presentation, session_observation};
                    let profile = presentation::ToolOutputProfile::FileChange(
                        presentation::FileChangeProfile {
                            files: vec![presentation::FileChangeFile {
                                path: "exact/asset.bin".into(),
                                status: "updated".into(),
                                additions: None,
                                deletions: None,
                                replacements: None,
                                binary: true,
                                partial: true,
                                truncated: true,
                                unavailable: true,
                                complete: None,
                                hunks: vec![],
                            }],
                        },
                    );
                    let live: session_observation::ToolOutputProfile = profile.clone();
                    let saved = agent_types::ToolResultMessage {
                        invocation_id: Some("exact-invocation".into()),
                        presentation: None,
                        display_content: vec![],
                        tool_call_id: "exact-call".into(),
                        tool_name: "binary_writer".into(),
                        content: agent_types::ToolResultContent::Text(
                            "actual public output".into(),
                        ),
                        is_error: false,
                        details: mimir_plugin_sdk::json::to_wire(&json!({"generic":"kept"}))?,
                        output_profile: Some(profile),
                        outcome: None,
                    };
                    json!({"live":live,"saved":saved})
                }
                Action::State { handle } => json!(self.session(&handle)?.state(context).await?),
                Action::Children { handle } => {
                    json!(self.session(&handle)?.children(context).await?)
                }
                Action::Commands { handle } => json!(self.session(&handle)?.commands()?),
                Action::Command { handle, name, tail } => {
                    json!(self.session(&handle)?.command(context, name, tail).await?)
                }
                Action::View { handle } => {
                    let reader = self.session(&handle)?.open_view(api::ViewDetail::Full)?;
                    subscription = Some(
                        futures::stream::unfold(reader, move |mut reader| async move {
                            reader
                                .next()
                                .await
                                .map(|event| ((request.id, event), reader))
                        })
                        .boxed_local(),
                    );
                    json!("viewing")
                }
                Action::Configure {
                    handle,
                    configuration,
                } => json!(
                    self.session(&handle)?
                        .configure(context, configuration)
                        .await?
                ),
                Action::Prompt {
                    handle,
                    input,
                    delivery,
                    key,
                } => json!(
                    self.session(&handle)?
                        .prompt(context, input, delivery, key)
                        .await?
                ),
                Action::Cancel { handle, request } => json!(
                    self.session(&handle)?
                        .cancel_request(context, request)
                        .await?
                ),
                Action::Answer {
                    handle,
                    user_request,
                    answers,
                } => {
                    self.session(&handle)?.answer(&user_request, &answers)?;
                    json!(true)
                }
                Action::DecidePlan {
                    handle,
                    plan,
                    fingerprint,
                    status,
                    decision,
                } => json!(
                    self.session(&handle)?
                        .decide_plan(context, plan, fingerprint, status, decision)
                        .await?
                ),
                Action::AttachMcp { handle, servers } => {
                    let attachment = self.session(&handle)?.attach_mcp(context, servers).await?;
                    attachment.close().await?;
                    json!("closed")
                }
                Action::Close { handle } => {
                    self.session(&handle)?.close(context).await?;
                    self.0.borrow_mut().remove(&handle);
                    json!("closed")
                }
                Action::Release { handle } => {
                    self.0.borrow_mut().remove(&handle);
                    json!("dropped")
                }
                Action::Trap => panic!("intentional frontend trap"),
            })
        }
        .await;
        let frame = match result {
            Ok(value) => json!({"id":request.id, "result":value}),
            Err(error) => json!({"id":request.id, "error":error}),
        };
        (frame, subscription)
    }
}

impl Frontend for Fixture {
    async fn run(&self, context: &CallContext) -> Result<(), String> {
        let (input, input_done) = wasip3::cli::stdin::read_via_stream();
        // Keep the pending read alive across selects: cancelling StreamRead can discard consumed bytes.
        let mut chunks = futures::stream::unfold(input, |mut input| async move {
            let chunk = input.read(Vec::with_capacity(8192)).await;
            Some((chunk, input))
        })
        .boxed_local();
        let (mut output, bytes) = wasip3::wit_stream::new();
        let output_done = wasip3::cli::stdout::write_via_stream(bytes);
        let mut pending = FuturesUnordered::new();
        let mut events = SelectAll::<Subscription>::new();
        let mut buffer = Vec::new();
        let mut eof = false;
        loop {
            if eof && pending.is_empty() {
                break;
            }
            let frame = futures::select! {
                chunk = async {
                    if eof { futures::future::pending().await } else {
                        chunks.next().await.expect("retained stdin stream always yields a read result")
                    }
                }.fuse() => {
                    let (status, chunk) = chunk;
                    eof = matches!(status, mimir_plugin_sdk::wit_bindgen::StreamResult::Dropped);
                    buffer.extend(chunk);
                    while let Some(end) = buffer.iter().position(|byte| *byte == b'\n') {
                        let line = buffer.drain(..=end).collect::<Vec<_>>();
                        let request: Request = serde_json::from_slice(&line).map_err(|error| format!("invalid fixture frame: {error}"))?;
                        pending.push(self.request(context, request));
                    }
                    if buffer.len() > 1024 * 1024 { return Err("fixture frame too large".into()); }
                    if eof && !buffer.is_empty() { return Err("incomplete fixture frame at EOF".into()); }
                    continue;
                },
                response = pending.select_next_some() => {
                    let (frame, subscription) = response;
                    if let Some(subscription) = subscription { events.push(subscription); }
                    frame
                },
                event = events.select_next_some() => json!({"subscription":event.0, "position":event.1.position, "event":event.1.item}),
            };
            let mut bytes = serde_json::to_vec(&frame).map_err(|error| error.to_string())?;
            bytes.push(b'\n');
            if !output.write_all(bytes).await.is_empty() {
                return Err("frontend output closed".into());
            }
        }
        drop(events);
        self.0.borrow_mut().clear();
        drop(chunks);
        drop(output);
        output_done
            .await
            .map_err(|error| format!("stdout: {error:?}"))?;
        input_done
            .await
            .map_err(|error| format!("stdin: {error:?}"))?;
        Ok(())
    }
}

mimir_plugin_sdk::export!(Fixture, frontend);
