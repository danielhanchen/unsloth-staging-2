// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::sync::Arc;

use wasmtime::component::{Access, Accessor, HasSelf, Resource, StreamReader};

use super::{
    CallContext, GuestStore, bindings::mimir::sessions::session_control as wit,
    store::SessionHandle,
};
use crate::{foundation::OperationContext, session_control::PluginSession};
use wit::SessionError;

fn operation(store: &GuestStore, context: &CallContext) -> Result<OperationContext, SessionError> {
    let operation = store
        .call_context(context)
        .map_err(SessionError::Invalid)?
        .operation
        .clone();
    if operation.is_cancelled() {
        return Err(SessionError::Cancelled);
    }
    Ok(operation)
}

fn executing_mode(
    store: &GuestStore,
    context: &CallContext,
) -> Result<Option<(String, wit::Mode)>, SessionError> {
    operation(store, context)?;
    Ok(store
        .call_context(context)
        .map_err(SessionError::Invalid)?
        .tool_context
        .as_ref()
        .map(|tool| {
            let mode = match tool.session_mode {
                mimir_types::SessionMode::Build => wit::Mode::Build,
                mimir_types::SessionMode::Plan => wit::Mode::Plan,
            };
            (tool.session_id.clone(), mode)
        }))
}

fn project_executing_mode(
    id: &str,
    configuration: &mut wit::Configuration,
    executing: Option<(String, wit::Mode)>,
) {
    // Only the querying tool's own session exposes its executing mode.
    if let Some((_, mode)) = executing.filter(|(session_id, _)| session_id == id) {
        configuration.mode = mode;
    }
}

fn session(
    store: &GuestStore,
    handle: &Resource<wit::Session>,
) -> Result<Arc<dyn PluginSession>, SessionError> {
    match store.session_handles.get(&handle.rep()) {
        Some(SessionHandle::Open(session)) => Ok(session.clone()),
        Some(SessionHandle::Closed(_)) | None => Err(SessionError::Closed),
    }
}

fn attach(
    store: &mut GuestStore,
    session: Arc<dyn PluginSession>,
) -> Result<Resource<wit::Session>, SessionError> {
    let rep = store.next_session_rep;
    store.next_session_rep = rep
        .checked_add(1)
        .ok_or_else(|| SessionError::Failed("session attachment identity exhausted".into()))?;
    store
        .session_handles
        .insert(rep, SessionHandle::Open(session));
    Ok(Resource::new_own(rep))
}

fn service(
    store: &GuestStore,
    context: &CallContext,
) -> Result<crate::session_control::SessionControlService, SessionError> {
    operation(store, context)?;
    Ok(store
        .activation()
        .session_control
        .as_ref()
        .expect("declared Session Control service is available")
        .clone())
}

impl wit::Host for GuestStore {
    fn current(
        &mut self,
        context: CallContext,
    ) -> Result<Option<Resource<wit::Session>>, SessionError> {
        let operation = operation(self, &context)?;
        let Some(id) = operation.snapshot().session_id else {
            return Ok(None);
        };
        let session = self
            .activation()
            .session_control
            .as_ref()
            .expect("declared Session Control service is available")
            .0
            .current(&id)?;
        attach(self, session).map(Some)
    }
}

impl wit::HostWithStore<GuestStore> for HasSelf<GuestStore> {
    async fn drain(
        accessor: &Accessor<GuestStore>,
        context: CallContext,
        idle_only: bool,
    ) -> Result<Vec<String>, SessionError> {
        let service = accessor.with(|mut access| {
            let store = access.get();
            if !store.process_frontend {
                return Err(SessionError::Invalid(
                    "runtime drain requires the selected process frontend".into(),
                ));
            }
            service(store, &context)
        })?;
        service.0.drain(idle_only).await
    }

    async fn catalog(
        accessor: &Accessor<GuestStore>,
        context: CallContext,
        cwd: String,
        project_trust: Option<bool>,
    ) -> Result<Vec<wit::ProviderChoice>, SessionError> {
        let service = accessor.with(|mut access| service(access.get(), &context))?;
        service.0.catalog(cwd, project_trust).await
    }

    async fn list(
        accessor: &Accessor<GuestStore>,
        context: CallContext,
        cwd: Option<String>,
        cursor: Option<String>,
    ) -> Result<wit::SessionPage, SessionError> {
        let service = accessor.with(|mut access| service(access.get(), &context))?;
        service.0.list(cwd, cursor).await
    }

    async fn create(
        accessor: &Accessor<GuestStore>,
        context: CallContext,
        cwd: String,
        configuration: wit::ConfigurationChange,
        project_trust: Option<bool>,
        summary: wit::SummaryDefault,
    ) -> Result<Resource<wit::Session>, SessionError> {
        let (service, operation) = accessor.with(|mut access| {
            let store = access.get();
            let operation = operation(store, &context)?;
            Ok::<_, SessionError>((
                store
                    .activation()
                    .session_control
                    .as_ref()
                    .expect("declared Session Control service is available")
                    .clone(),
                operation,
            ))
        })?;
        let session = service
            .0
            .create_with_summary(cwd, configuration, project_trust, summary)
            .await?;
        if operation.is_cancelled() {
            return Err(SessionError::Cancelled);
        }
        accessor.with(|mut access| attach(access.get(), session))
    }

    async fn open(
        accessor: &Accessor<GuestStore>,
        context: CallContext,
        id: String,
        project_trust: Option<bool>,
        summary: wit::SummaryDefault,
    ) -> Result<Resource<wit::Session>, SessionError> {
        let (service, operation) = accessor.with(|mut access| {
            let store = access.get();
            let operation = operation(store, &context)?;
            Ok::<_, SessionError>((
                store
                    .activation()
                    .session_control
                    .as_ref()
                    .expect("declared Session Control service is available")
                    .clone(),
                operation,
            ))
        })?;
        let session = service
            .0
            .open_with_summary(id, project_trust, summary)
            .await?;
        if operation.is_cancelled() {
            return Err(SessionError::Cancelled);
        }
        accessor.with(|mut access| attach(access.get(), session))
    }

    async fn delete(
        accessor: &Accessor<GuestStore>,
        context: CallContext,
        id: String,
    ) -> Result<(), SessionError> {
        let service = accessor.with(|mut access| service(access.get(), &context))?;
        service.0.delete(id).await
    }
}

impl wit::HostSession for GuestStore {
    fn pending_follow_ups(
        &mut self,
        handle: Resource<wit::Session>,
    ) -> Result<Vec<wit::PendingFollowUp>, SessionError> {
        session(self, &handle)?.pending_follow_ups()
    }
    fn approval_details(
        &mut self,
        handle: Resource<wit::Session>,
        user_request_id: String,
    ) -> Result<Option<wit::ApprovalDetails>, SessionError> {
        session(self, &handle)?.approval_details(&user_request_id)
    }

    fn quiescence(
        &mut self,
        handle: Resource<wit::Session>,
        context: CallContext,
    ) -> Result<wit::Quiescence, SessionError> {
        operation(self, &context)?;
        session(self, &handle)?.quiescence()
    }
    fn commands(
        &mut self,
        handle: Resource<wit::Session>,
    ) -> Result<Vec<super::human_commands::Descriptor>, SessionError> {
        session(self, &handle)?.commands()
    }

    fn steer(&mut self, handle: Resource<wit::Session>, text: String) -> Result<(), SessionError> {
        session(self, &handle)?.steer(text)
    }
    fn notify(
        &mut self,
        handle: Resource<wit::Session>,
        notice: wit::Notice,
    ) -> Result<(), SessionError> {
        session(self, &handle)?.notify(&self.plugin_id, &self.plugin_name, notice)
    }
    fn answer(
        &mut self,
        handle: Resource<wit::Session>,
        user_request_id: String,
        answers: Vec<wit::Answer>,
    ) -> Result<(), SessionError> {
        session(self, &handle)?.answer(&user_request_id, answers)
    }
    fn cancel_all(&mut self, handle: Resource<wit::Session>) {
        if let Ok(session) = session(self, &handle) {
            session.cancel_all();
        }
    }
    fn skills(
        &mut self,
        handle: Resource<wit::Session>,
    ) -> Result<Vec<wit::SkillDescription>, SessionError> {
        session(self, &handle)?.skills()
    }
    fn subagents(
        &mut self,
        handle: Resource<wit::Session>,
    ) -> Result<Vec<wit::SubagentDescription>, SessionError> {
        session(self, &handle)?.subagents()
    }
    fn child_outcome(
        &mut self,
        handle: Resource<wit::Session>,
        child: String,
        attempt: u32,
    ) -> Result<Option<wit::ChildOutcome>, SessionError> {
        session(self, &handle)?.child_outcome(&child, attempt)
    }
    fn steer_child(
        &mut self,
        handle: Resource<wit::Session>,
        child: String,
        attempt: u32,
        text: String,
        source: wit::ControlSource,
    ) -> Result<wit::ChildControl, SessionError> {
        session(self, &handle)?.steer_child(&child, attempt, text, source)
    }
    fn stop_child(
        &mut self,
        handle: Resource<wit::Session>,
        child: String,
        attempt: u32,
        source: wit::ControlSource,
    ) -> Result<wit::ChildControl, SessionError> {
        session(self, &handle)?.stop_child(&child, attempt, source)
    }
    fn terminals(
        &mut self,
        handle: Resource<wit::Session>,
    ) -> Result<Vec<wit::TerminalInfo>, SessionError> {
        session(self, &handle)?.terminals()
    }
    fn terminal_tail(
        &mut self,
        handle: Resource<wit::Session>,
        launch_id: String,
        max_bytes: u32,
    ) -> Result<Option<String>, SessionError> {
        session(self, &handle)?.terminal_tail(&launch_id, max_bytes)
    }
    fn drop(&mut self, handle: Resource<wit::Session>) -> wasmtime::Result<()> {
        match self
            .session_handles
            .remove(&handle.rep())
            .ok_or_else(|| wasmtime::Error::msg("session attachment has been released"))?
        {
            SessionHandle::Open(session) => self.track_retirement(session.release()),
            // `close` already owns the release in this store's retirements.
            SessionHandle::Closed(_) => {}
        }
        Ok(())
    }
}

impl wit::HostSessionWithStore<GuestStore> for HasSelf<GuestStore> {
    async fn files(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        query: String,
        max_results: u32,
    ) -> Result<wit::FilePage, SessionError> {
        let (session, operation) = accessor.with(|mut access| {
            let store = access.get();
            Ok::<_, SessionError>((session(store, &handle)?, operation(store, &context)?))
        })?;
        let cancel = tokio_util::sync::CancellationToken::new();
        let mut work = Box::pin(session.files(query, max_results, cancel.clone()));
        tokio::select! {
            result = &mut work => result,
            () = operation.cancelled() => { cancel.cancel(); work.await }
        }
    }
    async fn models(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
    ) -> Result<Vec<wit::ProviderChoice>, SessionError> {
        let session = accessor.with(|mut access| {
            operation(access.get(), &context)?;
            session(access.get(), &handle)
        })?;
        session.models().await
    }

    async fn refresh_models(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
    ) -> Result<Vec<wit::ProviderChoice>, SessionError> {
        let (session, operation) = accessor.with(|mut access| {
            let store = access.get();
            Ok::<_, SessionError>((session(store, &handle)?, operation(store, &context)?))
        })?;
        tokio::select! {
            biased;
            () = operation.cancelled() => Err(SessionError::Cancelled),
            result = session.refresh_models() => result,
        }
    }

    async fn close_if_quiescent(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        epoch: u64,
    ) -> Result<wit::Retirement, SessionError> {
        let mut completed = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            let session = session(store, &handle)?;
            let (sender, completed) = tokio::sync::watch::channel(None);
            // The store retains the conditional close even if the guest waiter is cancelled.
            store.track_retirement(async move {
                let result = session.close_if_quiescent(epoch).await;
                sender.send_replace(Some(result));
                Ok(())
            });
            Ok::<_, SessionError>(completed)
        })?;
        let result = completed
            .wait_for(Option::is_some)
            .await
            .map_err(|_| SessionError::Failed("conditional retirement completion was lost".into()))?
            .clone()
            .expect("waited for conditional retirement");
        if result.as_ref().is_ok_and(|result| result.released) {
            accessor.with(|mut access| {
                let (sender, completed) = tokio::sync::watch::channel(Some(Ok(())));
                drop(sender);
                access
                    .get()
                    .session_handles
                    .insert(handle.rep(), SessionHandle::Closed(completed));
            });
        }
        result
    }

    async fn command(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        name: String,
        tail: String,
    ) -> Result<wit::CommandResult, SessionError> {
        let (session, operation) = accessor.with(|mut access| {
            let store = access.get();
            Ok::<_, SessionError>((session(store, &handle)?, operation(store, &context)?))
        })?;
        let cancel = tokio_util::sync::CancellationToken::new();
        let _cancel_on_drop = cancel.clone().drop_guard();
        let command = session.command(name, tail, cancel.clone());
        // Close must be able to release the last owner and cancel this same command.
        drop(session);
        tokio::pin!(command);
        tokio::select! {
            result = &mut command => result,
            () = operation.cancelled() => { cancel.cancel(); command.await }
        }
    }

    async fn withdraw(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        id: String,
    ) -> Result<bool, SessionError> {
        let session = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            session(store, &handle)
        })?;
        session.withdraw(&id).await
    }

    async fn cancel_request(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        id: String,
    ) -> Result<bool, SessionError> {
        let session = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            session(store, &handle)
        })?;
        session.cancel_request(&id).await
    }

    async fn stop_terminal(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        launch_id: String,
    ) -> Result<bool, SessionError> {
        let session = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            session(store, &handle)
        })?;
        session.stop_terminal(&launch_id).await
    }

    async fn read_entries(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        selection: wit::EntrySelection,
    ) -> Result<wit::EntryPage, SessionError> {
        let session = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            session(store, &handle)
        })?;
        let page = session.read_entries(selection).await?;
        mimir_types::metrics::PLUGIN_ENTRY_READS.increment();
        mimir_types::metrics::PLUGIN_ENTRY_READ_BYTES
            .add(usize::try_from(page.bytes).unwrap_or(usize::MAX));
        Ok(page)
    }

    fn public_entry(
        mut access: Access<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        cut: wit::JournalCut,
        id: String,
    ) -> Result<wit::EntryContent, SessionError> {
        let owner = session(access.get(), &handle)?;
        let operation = operation(access.get(), &context)?;
        let (output, data) = tokio::sync::mpsc::channel(2);
        let (done, completion) = tokio::sync::oneshot::channel();
        access.get().track_retirement(async move {
            let cancel = tokio_util::sync::CancellationToken::new();
            let producing = owner.public_entry(cut, id, output.clone(), cancel.clone());
            tokio::pin!(producing);
            let result = tokio::select! {
                result = &mut producing => result,
                () = output.closed() => { cancel.cancel(); producing.await },
                () = operation.cancelled() => { cancel.cancel(); producing.await },
            };
            drop(output);
            let _ = done.send(result);
            Ok(())
        });
        let data = StreamReader::new(
            &mut access,
            super::stream::Events(data, &mimir_types::metrics::PLUGIN_ENTRY_READS),
        )
        .map_err(|error| SessionError::Failed(error.to_string()))?;
        let completion = wasmtime::component::FutureReader::new(&mut access, async move {
            Ok::<_, wasmtime::Error>(completion.await.unwrap_or(Err(SessionError::Cancelled)))
        })
        .map_err(|error| SessionError::Failed(error.to_string()))?;
        Ok(wit::EntryContent { data, completion })
    }

    async fn children(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
    ) -> Result<Vec<wit::ChildInfo>, SessionError> {
        let session = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            session(store, &handle)
        })?;
        session.children().await
    }

    async fn close(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
    ) -> Result<(), SessionError> {
        let mut released = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            let entry = store
                .session_handles
                .get_mut(&handle.rep())
                .ok_or(SessionError::Closed)?;
            Ok::<_, SessionError>(match entry {
                SessionHandle::Closed(released) => released.clone(),
                SessionHandle::Open(_) => {
                    let (sender, released) = tokio::sync::watch::channel(None);
                    let SessionHandle::Open(session) =
                        std::mem::replace(entry, SessionHandle::Closed(released.clone()))
                    else {
                        unreachable!("the entry was open")
                    };
                    // The store owns release, so a cancelled close still finishes it.
                    store.track_retirement(async move {
                        let result = session.release().await;
                        sender.send_replace(Some(result.clone()));
                        result
                    });
                    released
                }
            })
        })?;
        let result = released
            .wait_for(Option::is_some)
            .await
            .map_err(|_| SessionError::Failed("session release was lost".into()))?
            .clone()
            .expect("waited for a release result");
        result.map_err(SessionError::Failed)
    }

    async fn context_snapshot(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        selection: wit::ContextSelection,
    ) -> Result<wit::ContextSnapshot, SessionError> {
        let session = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            session(store, &handle)
        })?;
        session.context_snapshot(selection).await
    }

    async fn attach_mcp(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        servers: Vec<wit::McpServer>,
    ) -> Result<Resource<wit::McpAttachment>, SessionError> {
        let cancel = tokio_util::sync::CancellationToken::new();
        let _cancel_on_drop = cancel.clone().drop_guard();
        let (reply, claimed) = accessor.with(|mut access| {
            let store = access.get();
            let session = session(store, &handle)?;
            let operation = operation(store, &context)?;
            let (sender, reply) = tokio::sync::oneshot::channel();
            let (claimed, claim) = tokio::sync::oneshot::channel();
            // Register ownership before admission can spawn work.
            store.track_retirement(async move {
                let admission = session.attach_mcp(servers, cancel.clone());
                tokio::pin!(admission);
                let result = tokio::select! {
                    result = &mut admission => result,
                    () = operation.cancelled() => {
                        cancel.cancel();
                        admission.await
                    }
                };
                let _ = sender.send(result.clone());
                if claim.await.is_ok() {
                    return Ok(());
                }
                match result {
                    Ok(Some(attachment)) => {
                        attachment.close().await.map_err(|error| error.message())
                    }
                    Ok(None) => Ok(()),
                    Err(error) => Err(error.message()),
                }
            });
            Ok::<_, SessionError>((reply, claimed))
        })?;
        let result = reply
            .await
            .map_err(|_| SessionError::Failed("MCP admission completion was lost".into()))?;
        accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            let attachment = match result {
                Ok(Some(attachment)) => attachment,
                other => {
                    let _ = claimed.send(());
                    return Err(other.err().unwrap_or(SessionError::Cancelled));
                }
            };
            let rep = store.next_session_rep;
            store.next_session_rep = rep
                .checked_add(1)
                .ok_or_else(|| SessionError::Failed("MCP identity exhausted".into()))?;
            store.mcp_attachments.insert(rep, attachment);
            // If the hostcall vanished before this, the owned task closes the unclaimed result.
            let _ = claimed.send(());
            Ok(Resource::new_own(rep))
        })
    }

    async fn decide_plan(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        plan_id: String,
        fingerprint: String,
        status: wit::PlanStatus,
        decision: wit::PlanDecision,
    ) -> Result<Option<String>, SessionError> {
        let session = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            session(store, &handle)
        })?;
        session
            .decide_plan(plan_id, fingerprint, status, decision)
            .await
    }

    async fn change_goal(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        revision: String,
        change: wit::GoalChange,
    ) -> Result<Option<String>, SessionError> {
        let session = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            session(store, &handle)
        })?;
        session.change_goal(revision, change).await
    }
    async fn state(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
    ) -> Result<wit::ViewState, SessionError> {
        let (session, executing) = accessor.with(|mut access| {
            let store = access.get();
            Ok::<_, SessionError>((session(store, &handle)?, executing_mode(store, &context)?))
        })?;
        let mut state = session.state().await?;
        project_executing_mode(&state.info.id, &mut state.configuration, executing);
        Ok(state)
    }
    fn open_view(
        mut access: Access<GuestStore>,
        handle: Resource<wit::Session>,
        detail: wit::ViewDetail,
    ) -> Result<StreamReader<wit::ViewEvent>, SessionError> {
        let view = session(access.get(), &handle)?.open_view(detail)?;
        StreamReader::new(&mut access, super::stream::Views::new(view))
            .map_err(|error| SessionError::Failed(error.to_string()))
    }
    async fn submitted_request(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        submission_key: String,
    ) -> Result<Option<String>, SessionError> {
        let session = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            session(store, &handle)
        })?;
        session.submitted_request(submission_key).await
    }
    async fn steer_prompt(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        input: wit::Input,
        submission_key: Option<String>,
    ) -> Result<String, SessionError> {
        let session = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            session(store, &handle)
        })?;
        session.steer_prompt(input, submission_key).await
    }
    async fn prompt(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        input: wit::Input,
        delivery: wit::Delivery,
        submission_key: Option<String>,
    ) -> Result<String, SessionError> {
        let session = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            session(store, &handle)
        })?;
        session.prompt(input, delivery, submission_key).await
    }
    async fn configure(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::Session>,
        context: CallContext,
        change: wit::ConfigurationChange,
    ) -> Result<wit::Configuration, SessionError> {
        let session = accessor.with(|mut access| {
            let store = access.get();
            operation(store, &context)?;
            session(store, &handle)
        })?;
        session.configure(change).await
    }
}

impl wit::HostMcpAttachment for GuestStore {
    fn drop(&mut self, handle: Resource<wit::McpAttachment>) -> wasmtime::Result<()> {
        let attachment = self
            .mcp_attachments
            .remove(&handle.rep())
            .ok_or_else(|| wasmtime::Error::msg("MCP attachment has been released"))?;
        self.retirements
            .spawn(async move { attachment.close().await.map_err(|error| error.message()) });
        Ok(())
    }
}

impl wit::HostMcpAttachmentWithStore<GuestStore> for HasSelf<GuestStore> {
    async fn close(
        accessor: &Accessor<GuestStore>,
        handle: Resource<wit::McpAttachment>,
    ) -> Result<(), SessionError> {
        let attachment = accessor.with(|mut access| {
            access
                .get()
                .mcp_attachments
                .get(&handle.rep())
                .cloned()
                .ok_or(SessionError::Closed)
        })?;
        attachment.close().await
    }
}
