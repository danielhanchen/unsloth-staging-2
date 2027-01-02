// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{future::Future, pin::Pin, sync::Arc};
use wasmtime::component::{Accessor, HasSelf, Resource};

use super::{
    CallContext, GuestStore, agent_types as types,
    bindings::mimir::{
        presentation::types as presentation, sessions::session_control,
        tools::tool_invocation as wit,
    },
};

type Invoke = dyn Fn(
        mimir_tools::PinnedTool,
        types::JsonValue,
        mimir_tools::ToolContext,
    ) -> Pin<Box<dyn Future<Output = Result<types::ToolResult, String>> + Send>>
    + Send
    + Sync;

pub struct ToolCallContext {
    pub plugin_id: String,
    pub command_invocation: Option<Arc<str>>,
    pub cancellation: tokio_util::sync::CancellationToken,
    pub deadline: Option<tokio::time::Instant>,
    pub parent: Option<mimir_tools::ToolContext>,
}

#[derive(Clone)]
pub struct ToolInvocation {
    snapshot: mimir_tools::ToolCatalogSnapshot,
    definitions: Vec<types::ToolDefinition>,
    context: mimir_tools::ToolContext,
    invoke: Arc<Invoke>,
}

impl ToolInvocation {
    pub fn new<F, Fut>(
        snapshot: mimir_tools::ToolCatalogSnapshot,
        definitions: Vec<types::ToolDefinition>,
        context: mimir_tools::ToolContext,
        invoke: F,
    ) -> Self
    where
        F: Fn(mimir_tools::PinnedTool, types::JsonValue, mimir_tools::ToolContext) -> Fut
            + Send
            + Sync
            + 'static,
        Fut: Future<Output = Result<types::ToolResult, String>> + Send + 'static,
    {
        Self {
            snapshot,
            definitions,
            context,
            invoke: Arc::new(move |tool, input, context| Box::pin(invoke(tool, input, context))),
        }
    }
}
/// Longest accepted row texts, in characters.
const ROW_TITLE_CHARS: usize = 120;
const ROW_GROUP_KEY_CHARS: usize = 64;
const ROW_GROUP_LABEL_CHARS: usize = 60;
const ROW_GROUP_ITEM_CHARS: usize = 80;

impl GuestStore {
    fn updatable_tool_call(
        &self,
        context: &CallContext,
    ) -> Result<&mimir_tools::ToolContext, String> {
        let call = self.call_context(context)?;
        if !call.operation.allows_tool_updates() {
            return Err("tool updates are only available during tool execution callbacks".into());
        }
        if call.operation.is_cancelled() {
            return Err("tool update cancelled".into());
        }
        let tool_context = call
            .tool_context
            .as_ref()
            .ok_or("tool updates require an admitted tool execution context")?;
        if tool_context.cancel_token.is_cancelled()
            || tool_context
                .invocation_deadline
                .is_some_and(|deadline| deadline.remaining().is_zero())
        {
            return Err("tool update cancelled".into());
        }
        Ok(tool_context)
    }
}

fn row_text(field: &str, text: String, limit: usize) -> Result<String, String> {
    if text.trim().is_empty() {
        return Err(format!("row {field} must not be blank"));
    }
    if text.contains(['\n', '\r']) {
        return Err(format!("row {field} must be one line"));
    }
    let chars = text.chars().count();
    if chars > limit {
        return Err(format!(
            "row {field} has {chars} characters; the limit is {limit}"
        ));
    }
    Ok(text)
}

fn row_style(
    style: super::bindings::mimir::presentation::types::ToolRowStyle,
) -> Result<mimir_tools::ToolRowStyle, String> {
    Ok(mimir_tools::ToolRowStyle {
        title: style
            .title
            .map(|title| row_text("title", title, ROW_TITLE_CHARS))
            .transpose()?,
        quiet: style.quiet,
        group: style
            .group
            .map(|group| {
                Ok::<_, String>(mimir_tools::ToolRowGroup {
                    key: row_text("group key", group.key, ROW_GROUP_KEY_CHARS)?,
                    label: row_text("group label", group.label, ROW_GROUP_LABEL_CHARS)?,
                    item: row_text("group item", group.item, ROW_GROUP_ITEM_CHARS)?,
                })
            })
            .transpose()?,
        subagent: None,
    })
}

#[must_use]
pub fn subagent_run_from_wit(
    value: presentation::SubagentRunPresentation,
) -> mimir_types::SubagentRunPresentation {
    use mimir_types::SubagentRunStatus as Status;
    use presentation::SubagentRunStatus as Wire;
    mimir_types::SubagentRunPresentation {
        attempt: value.attempt,
        agent_id: value.agent_id,
        agent: value.agent,
        model: value.model,
        description: value.description,
        status: match value.status {
            Wire::Queued => Status::Queued,
            Wire::Running => Status::Running,
            Wire::Completed => Status::Completed,
            Wire::Failed => Status::Failed,
            Wire::Deadline => Status::Deadline,
            Wire::Stopped => Status::Stopped,
            Wire::Interrupted => Status::Interrupted,
        },
        continued: value.continued,
        background: value.background,
        turns: value.turns,
        timeout_ms: value.timeout_ms,
        remaining_ms: value.remaining_ms,
        phase: value.phase,
        tool_uses: value.tool_uses,
        tokens: value.tokens,
        context_percent: value.context_percent,
        compactions: value.compactions,
        elapsed_ms: value.elapsed_ms,
    }
}

/// A live run report's texts render as single transcript lines.
fn reported_run(
    run: presentation::SubagentRunPresentation,
) -> Result<mimir_types::SubagentRunPresentation, String> {
    row_text("run agent", run.agent.clone(), ROW_GROUP_LABEL_CHARS)?;
    row_text("run description", run.description.clone(), ROW_TITLE_CHARS)?;
    if let Some(model) = &run.model {
        row_text("run model", model.clone(), ROW_GROUP_ITEM_CHARS)?;
    }
    if !run.phase.is_empty() {
        row_text("run phase", run.phase.clone(), ROW_GROUP_ITEM_CHARS)?;
    }
    Ok(subagent_run_from_wit(run))
}

/// The row style this call last published; each WIT update replaces its part.
fn latest_style(tool_context: &mimir_tools::ToolContext) -> mimir_tools::ToolRowStyle {
    tool_context
        .extensions
        .get::<mimir_tools::ToolUpdateEmitter>()
        .and_then(|updates| updates.style())
        .unwrap_or_default()
}

impl wit::Host for GuestStore {
    fn report(&mut self, context: CallContext, update: wit::Update) -> Result<(), String> {
        let tool_context = self.updatable_tool_call(&context)?;
        let update = match update {
            wit::Update::Progress(text) => mimir_tools::ToolUpdate::Progress(text),
            wit::Update::Stdout(bytes) => mimir_tools::ToolUpdate::Output {
                stream: mimir_tools::ShellOutputStream::Stdout,
                bytes,
            },
            wit::Update::Stderr(bytes) => mimir_tools::ToolUpdate::Output {
                stream: mimir_tools::ShellOutputStream::Stderr,
                bytes,
            },
            wit::Update::Run(run) => mimir_tools::ToolUpdate::Style(mimir_tools::ToolRowStyle {
                subagent: Some(Box::new(reported_run(run)?)),
                ..latest_style(tool_context)
            }),
        };
        tool_context.report(update);
        Ok(())
    }

    fn style_row(
        &mut self,
        context: CallContext,
        style: super::bindings::mimir::presentation::types::ToolRowStyle,
    ) -> Result<(), String> {
        let tool_context = self.updatable_tool_call(&context)?;
        tool_context.report(mimir_tools::ToolUpdate::Style(mimir_tools::ToolRowStyle {
            subagent: latest_style(tool_context).subagent,
            ..row_style(style)?
        }));
        Ok(())
    }

    fn pinned_predecessor(
        &mut self,
        context: CallContext,
    ) -> Result<Option<Resource<wit::Predecessor>>, String> {
        let call = self.call_context(&context)?;
        let Some(tool_context) = &call.tool_context else {
            return Ok(None);
        };
        let Some(predecessor) = tool_context.extensions.get::<mimir_tools::PinnedTool>() else {
            return Ok(None);
        };
        let invocation = tool_context
            .extensions
            .get::<ToolInvocation>()
            .ok_or("tool invocation is unavailable in this callback")?;
        let rep = self.next_tool_predecessor_rep;
        self.next_tool_predecessor_rep =
            rep.checked_add(1).ok_or("predecessor identity exhausted")?;
        self.tool_predecessors.insert(
            rep,
            (context.rep(), (*predecessor).clone(), (*invocation).clone()),
        );
        Ok(Some(Resource::new_own(rep)))
    }
}

impl wit::HostWithStore<GuestStore> for HasSelf<GuestStore> {
    async fn acquire(
        accessor: &Accessor<GuestStore>,
        context: CallContext,
        target: Option<Resource<session_control::Session>>,
    ) -> Result<Resource<wit::Snapshot>, String> {
        let (operation, call, inherited, target, service) = accessor.with(|mut access| {
            let store = access.get();
            let call = store.call_context(&context)?;
            let inherited = target
                .is_none()
                .then(|| {
                    call.tool_context
                        .as_ref()
                        .and_then(|context| context.extensions.get::<ToolInvocation>())
                })
                .flatten();
            let target = target
                .as_ref()
                .map(|target| match store.session_handles.get(&target.rep()) {
                    Some(super::store::SessionHandle::Open(session)) => Ok(session.clone()),
                    _ => Err("session attachment has been released"),
                })
                .transpose()?;
            Ok::<_, String>((
                call.operation.clone(),
                call.operation.tool_call(call.tool_context.clone()),
                inherited,
                target,
                store.activation().session_control.clone(),
            ))
        })?;
        if operation.is_cancelled() {
            return Err("tool snapshot cancelled".into());
        }
        let invocation = if let Some(inherited) = inherited {
            (*inherited).clone()
        } else {
            let session = if let Some(target) = target {
                target
            } else {
                let id = operation
                    .snapshot()
                    .session_id
                    .ok_or("tool invocation needs a session; open one and pass it as the target")?;
                service
                    .ok_or("Session Control service is unavailable")?
                    .0
                    .current(&id)
                    .map_err(|error| error.message())?
            };
            session.tools(call).await?
        };
        accessor.with(|mut access| {
            let store = access.get();
            store.call_context(&context)?;
            if operation.is_cancelled() {
                return Err("tool snapshot cancelled".into());
            }
            let rep = store.next_tool_snapshot_rep;
            store.next_tool_snapshot_rep =
                rep.checked_add(1).ok_or("snapshot identity exhausted")?;
            store
                .tool_snapshots
                .insert(rep, (context.rep(), invocation));
            Ok(Resource::new_own(rep))
        })
    }
}

impl wit::HostSnapshot for GuestStore {
    fn list(&mut self, snapshot: Resource<wit::Snapshot>) -> Vec<types::ToolDefinition> {
        self.tool_snapshots
            .get(&snapshot.rep())
            .map_or_else(Vec::new, |(_, snapshot)| snapshot.definitions.clone())
    }
    fn drop(&mut self, snapshot: Resource<wit::Snapshot>) -> wasmtime::Result<()> {
        self.tool_snapshots.remove(&snapshot.rep());
        Ok(())
    }
}
impl wit::HostPredecessor for GuestStore {
    fn drop(&mut self, predecessor: Resource<wit::Predecessor>) -> wasmtime::Result<()> {
        self.tool_predecessors.remove(&predecessor.rep());
        Ok(())
    }
}

impl wit::HostSnapshotWithStore<GuestStore> for HasSelf<GuestStore> {
    async fn invoke(
        accessor: &Accessor<GuestStore>,
        snapshot: Resource<wit::Snapshot>,
        name: String,
        input: types::JsonValue,
    ) -> Result<types::ToolResult, String> {
        let (tool, snapshot, operation) = accessor.with(|mut access| {
            let store = access.get();
            let (call, snapshot) = store
                .tool_snapshots
                .get(&snapshot.rep())
                .ok_or("unknown or expired tool snapshot")?;
            let tool = snapshot
                .snapshot
                .get(&name)
                .ok_or_else(|| format!("snapshot does not contain tool `{name}`"))?
                .clone();
            let operation = store
                .call_contexts
                .get(call)
                .ok_or("tool snapshot callback has ended")?
                .operation
                .clone();
            Ok::<_, String>((tool, snapshot.clone(), operation))
        })?;
        invoke(snapshot, tool, input, operation).await
    }
}
impl wit::HostPredecessorWithStore<GuestStore> for HasSelf<GuestStore> {
    async fn invoke(
        accessor: &Accessor<GuestStore>,
        predecessor: Resource<wit::Predecessor>,
        input: types::JsonValue,
    ) -> Result<types::ToolResult, String> {
        let (tool, snapshot, operation) = accessor.with(|mut access| {
            let store = access.get();
            let (call, tool, snapshot) = store
                .tool_predecessors
                .get(&predecessor.rep())
                .ok_or("unknown or expired predecessor")?;
            let operation = store
                .call_contexts
                .get(call)
                .ok_or("predecessor callback has ended")?
                .operation
                .clone();
            Ok::<_, String>((tool.clone(), snapshot.clone(), operation))
        })?;
        invoke(snapshot, tool, input, operation).await
    }
}

async fn invoke(
    snapshot: ToolInvocation,
    tool: mimir_tools::PinnedTool,
    input: types::JsonValue,
    operation: crate::foundation::OperationContext,
) -> Result<types::ToolResult, String> {
    if operation.is_cancelled() {
        return Err("tool invocation cancelled".into());
    }
    let mut context = snapshot.context;
    context.cancel_token = context.cancel_token.child_token();
    let cancel = context.cancel_token.clone();
    let _cancel_on_drop = cancel.clone().drop_guard();
    let invoke = (snapshot.invoke)(tool, input, context);
    tokio::pin!(invoke);
    tokio::select! {
        result = &mut invoke => result,
        () = operation.cancelled() => { cancel.cancel(); invoke.await }
    }
}
