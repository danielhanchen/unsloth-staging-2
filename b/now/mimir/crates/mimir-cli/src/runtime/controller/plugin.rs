// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod children;
mod context;
mod entries;
mod mcp;
use api::PluginMcpAttachment as _;

use std::{path::PathBuf, sync::Arc};

use async_trait::async_trait;
use mimir_agent::{RunSkill, SessionMode};
use mimir_memory::JsonlSessionStore;
use mimir_plugin::session_control::{self as api, PluginSession, SessionControl, SessionError};

use crate::{
    runtime::{
        RuntimeHost, SessionFrontend, SessionHostOpen,
        config::{self, SessionConfigChange, SessionConfiguration},
        session_registry::SessionAttachment,
    },
    session::{SessionConfig, SummaryDefault, SummaryModelSettings, ThinkingEffort},
};

fn skill_descriptions(
    snapshot: &mimir_tools::prompt_context::PromptContextSnapshot,
) -> Vec<api::SkillDescription> {
    snapshot
        .skills()
        .map(|skill| api::SkillDescription {
            name: skill.name().to_string(),
            description: skill.description().to_string(),
            path: skill.source_path().map(str::to_string),
            bundled: skill.bundled(),
        })
        .collect()
}

pub(super) fn selected_skill_from_selection(
    text: &str,
    selection: api::SkillSelection,
) -> Result<RunSkill, String> {
    if selection.name.trim().is_empty()
        || selection.name.trim() != selection.name
        || selection.visible_text.is_empty()
        || selection
            .path
            .as_ref()
            .is_some_and(std::string::String::is_empty)
    {
        return Err("invalid skill selection identity".into());
    }
    let text_range = selection
        .text_range
        .map(|range| -> Result<_, String> {
            let start = usize::try_from(range.start)
                .map_err(|_| "skill selection range is outside the input")?;
            let end = usize::try_from(range.end)
                .map_err(|_| "skill selection range is outside the input")?;
            if start >= end || text.get(start..end) != Some(selection.visible_text.as_str()) {
                return Err("skill selection range does not match visible text".into());
            }
            Ok(start..end)
        })
        .transpose()?;
    Ok(RunSkill::new(
        selection.visible_text,
        selection.name,
        selection.path.map(PathBuf::from),
        text_range,
    ))
}

pub(crate) enum SessionAccess {
    Owned(OwnedAccess),
    Ambient(std::sync::Weak<super::SessionController>),
}

pub(crate) struct OwnedAccess {
    owner: std::sync::Mutex<Option<Arc<SessionAttachment>>>,
    closing: tokio::sync::Mutex<Option<Result<(), String>>>,
}

impl SessionAccess {
    async fn admit_input(
        &self,
        input: api::Input,
        delivery: super::InputDelivery,
        submission_key: Option<String>,
    ) -> Result<String, SessionError> {
        let controller = self.controller()?;
        if let Some(key) = &submission_key {
            validate_submission_key(key)?;
        }
        controller
            .submit_keyed(submission_key, delivery, || {
                let accepts_images = controller
                    .accepts_image_submission()
                    .map_err(|_| SessionError::Closed)?;
                if !accepts_images && !input.images.is_empty() {
                    return Err(SessionError::Invalid(
                        "selected model does not accept image input".into(),
                    ));
                }
                let catalog = self.subagents()?;
                super::plugin_input(
                    input,
                    &catalog,
                    controller.configuration().selected.mode,
                    Some(&controller.cwd),
                )
                .map_err(SessionError::Invalid)
            })
            .await
    }

    fn owned(owner: Arc<SessionAttachment>) -> Self {
        Self::Owned(OwnedAccess {
            owner: std::sync::Mutex::new(Some(owner)),
            closing: tokio::sync::Mutex::new(None),
        })
    }
    /// Only a retired or retiring session fails here, so every failure is `Closed`.
    fn controller(&self) -> Result<Arc<super::SessionController>, SessionError> {
        let controller = match self {
            Self::Owned(attachment) => attachment
                .owner
                .lock()
                .expect("session owner mutex poisoned")
                .as_ref()
                .ok_or(SessionError::Closed)?
                .controller
                .clone(),
            Self::Ambient(controller) => controller.upgrade().ok_or(SessionError::Closed)?,
        };
        controller
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .ensure_active()
            .map_err(|_| SessionError::Closed)?;
        Ok(controller)
    }

    fn owner(&self) -> Result<Arc<SessionAttachment>, SessionError> {
        match self {
            Self::Owned(owner) => owner
                .owner
                .lock()
                .expect("session owner mutex poisoned")
                .clone()
                .ok_or(SessionError::Closed),
            Self::Ambient(_) => {
                let controller = self.controller()?;
                controller
                    .runtime
                    .sessions
                    .get(&controller.session_id)
                    .filter(|owner| Arc::ptr_eq(&owner.controller, &controller))
                    .ok_or(SessionError::Closed)
            }
        }
    }
}

#[async_trait]
impl PluginSession for SessionAccess {
    async fn files(
        &self,
        query: String,
        max_results: u32,
        cancel: tokio_util::sync::CancellationToken,
    ) -> Result<api::FilePage, SessionError> {
        let controller = self.controller()?;
        let root = controller.cwd.clone();
        let cancelled = cancel.clone();
        let result = tokio::task::spawn_blocking(move || {
            crate::file_reference::project::search(&root, &query, max_results, &cancelled)
        })
        .await
        .map_err(|_| SessionError::Failed("project file search failed".into()))?;
        if cancel.is_cancelled() {
            return Err(SessionError::Cancelled);
        }
        result.map_err(SessionError::Invalid)
    }
    async fn models(&self) -> Result<Vec<api::ProviderChoice>, SessionError> {
        self.controller()?.models().await
    }

    async fn refresh_models(&self) -> Result<Vec<api::ProviderChoice>, SessionError> {
        self.controller()?.refresh_models().await
    }

    fn quiescence(&self) -> Result<api::Quiescence, SessionError> {
        self.controller()?.quiescence()
    }

    async fn close_if_quiescent(&self, epoch: u64) -> Result<api::Retirement, SessionError> {
        use crate::runtime::session_registry::IdleRetirement;
        let Self::Owned(access) = self else {
            return Err(SessionError::Invalid(
                "conditional retirement requires an owning attachment".into(),
            ));
        };
        let _serialized = access.closing.lock().await;
        let decision = {
            let owner = access.owner.lock().expect("session owner mutex poisoned");
            let owner = owner.as_ref().ok_or(SessionError::Closed)?;
            owner
                .prepare_idle_retirement(epoch)
                .map_err(SessionError::Failed)?
        };
        let lease_released = match decision {
            IdleRetirement::Refused => {
                return Ok(api::Retirement {
                    released: false,
                    lease_released: false,
                });
            }
            IdleRetirement::RemainingOwners => false,
            IdleRetirement::Cleanup(cleanup) => {
                SessionAttachment::wait_idle_retirement(cleanup)
                    .await
                    .map_err(SessionError::Failed)?;
                true
            }
        };
        access
            .owner
            .lock()
            .expect("session owner mutex poisoned")
            .take();
        Ok(api::Retirement {
            released: true,
            lease_released,
        })
    }
    fn commands(&self) -> Result<Vec<mimir_plugin::human_commands::Descriptor>, SessionError> {
        use crate::commands::{CommandArgument, CommandAvailability};
        use mimir_plugin::human_commands::{Argument, Availability, Descriptor};
        Ok(self
            .controller()?
            .command_snapshot()
            .map_err(|_| SessionError::Closed)?
            .descriptors()
            .filter(|d| !d.terminal_only)
            .map(|d| Descriptor {
                name: d.name.clone(),
                description: d.description.clone(),
                aliases: d.aliases.clone(),
                argument: match &d.argument {
                    CommandArgument::None => Argument::None,
                    CommandArgument::Optional { hint, .. } => Argument::Optional(hint.clone()),
                },
                availability: match d.availability {
                    CommandAvailability::Any => Availability::Any,
                    CommandAvailability::IdleOnly => Availability::IdleOnly,
                },
                order: d.order,
            })
            .collect())
    }

    fn command(
        &self,
        name: String,
        tail: String,
        cancel: tokio_util::sync::CancellationToken,
    ) -> futures::future::BoxFuture<'static, Result<api::CommandResult, SessionError>> {
        let controller = self.controller();
        Box::pin(async move { controller?.invoke_command(&name, &tail, &cancel).await })
    }

    async fn tools(
        self: Arc<Self>,
        call: mimir_plugin::ToolCallContext,
    ) -> Result<mimir_plugin::ToolInvocation, String> {
        let controller = self.controller().map_err(|error| error.message())?;
        controller
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .ensure_active()?;
        let mode = controller
            .config
            .lock()
            .expect("session config mutex poisoned")
            .selected
            .mode;
        let command_invocation = call.command_invocation.or_else(|| {
            call.parent
                .as_ref()
                .and_then(|parent| parent.extensions.get::<mimir_agent::SessionEventEmitter>())
                .and_then(|events| events.command_invocation())
        });
        let mut context = controller
            .tool_runtime
            .context(call.cancellation, controller.tool_extensions.fork());
        context.session_mode = mode;
        context.invocation_deadline = call.deadline.map(mimir_tools::InvocationDeadline::new);
        if let Some(parent) = call.parent {
            mimir_agent::ToolInvocationBroker::inherit_lineage(&parent, &context);
        }
        if let Some(goal) = controller
            .presentation
            .lock()
            .expect("session presentation mutex poisoned")
            .goal
            .clone()
        {
            context.extensions.insert(goal);
        }
        context
            .extensions
            .insert(crate::mcp::McpToolAccess::all(false));
        context
            .extensions
            .insert(mimir_tools::view_image::ImageInputSupport::new(
                controller
                    .supports_images
                    .load(std::sync::atomic::Ordering::Acquire),
            ));
        let broker = mimir_agent::ToolInvocationBroker::for_session(
            controller.tool_catalog.view(),
            controller.tool_interception.clone(),
            controller.tool_runtime.clone(),
            mode,
        );
        context.extensions.insert(broker);
        mimir_agent::SessionEventEmitter::activity(
            controller.observation_broker.clone(),
            controller.session_id.clone(),
            call.plugin_id,
        )
        .with_command_invocation(command_invocation)
        .attach(&context);
        crate::agent::guest_tools::invocation(context, Some(self))
    }

    async fn attach_mcp(
        self: Arc<Self>,
        servers: Vec<api::McpServer>,
        cancel: tokio_util::sync::CancellationToken,
    ) -> Result<Option<Arc<dyn api::PluginMcpAttachment>>, SessionError> {
        let owner = self.owner()?;
        let controller = self.controller()?;
        let servers = crate::mcp::SessionMcpServer::validate(servers.into_iter().map(|server| {
            use crate::mcp::SessionMcpTransport as Transport;
            let transport = match server.transport {
                api::McpTransport::Stdio(value) => Transport::Stdio {
                    command: value.command.into(),
                    args: value.args,
                    env: value.env,
                },
                api::McpTransport::Http(value) => Transport::Http {
                    url: value.url,
                    headers: value.headers,
                },
                api::McpTransport::Sse(value) => Transport::Sse {
                    url: value.url,
                    headers: value.headers,
                },
            };
            (server.name, transport)
        }))
        .map_err(|_| SessionError::Invalid("invalid session MCP declarations".into()))?;
        let _cancel_on_drop = cancel.clone().drop_guard();
        // Spawned so a cancelled guest callback cannot interrupt rollback before staged connections drain.
        tokio::spawn(async move {
            let grant = mcp::McpGrant::new(owner);
            match controller
                .mcp
                .attach_servers(&grant.owner, servers, &cancel)
                .await
            {
                Ok(true) => {
                    controller.refresh_capabilities();
                    Ok(Some(grant as Arc<dyn api::PluginMcpAttachment>))
                }
                result => {
                    grant.close().await?;
                    result.map(|_| None).map_err(SessionError::Failed)
                }
            }
        })
        .await
        .map_err(|_| SessionError::Failed("MCP attachment task failed".into()))?
    }

    async fn decide_plan(
        &self,
        plan_id: String,
        fingerprint: String,
        status: api::PlanStatus,
        decision: api::PlanDecision,
    ) -> Result<Option<String>, SessionError> {
        use mimir_memory::PlanLifecycleStatus as Status;
        let status = match status {
            api::PlanStatus::ReviewPending => Status::ReviewPending,
            api::PlanStatus::SavedStopped => Status::SavedStopped,
            api::PlanStatus::Accepted => Status::Accepted,
            api::PlanStatus::Implementing => Status::Implementing,
            api::PlanStatus::Completed => Status::Completed,
            api::PlanStatus::Abandoned => Status::Abandoned,
        };
        self.controller()?
            .decide_plan(&plan_id, &fingerprint, status, decision)
            .await
            .map_err(|error| match error.as_str() {
                message
                    if message.contains("already active") || message.contains("already queued") =>
                {
                    SessionError::Busy(error)
                }
                "the selected plan is no longer current"
                | "the selected plan has changed"
                | "the selected plan has already been decided"
                | "the selected plan has finished"
                | "plan file is missing" => SessionError::Invalid(error),
                _ => SessionError::Failed(error),
            })
    }

    async fn change_goal(
        &self,
        revision: String,
        change: api::GoalChange,
    ) -> Result<Option<String>, SessionError> {
        use super::goals::GoalCommandError;
        use crate::commands::{GoalCommand, GoalGuidance};
        let terms = |terms: api::GoalTerms| {
            let max_rounds = terms
                .max_rounds
                .map(|max| {
                    std::num::NonZeroU32::new(max).ok_or_else(|| {
                        SessionError::Invalid("a goal round limit must be at least 1".into())
                    })
                })
                .transpose()?;
            mimir_types::GoalTerms::new(terms.objective, terms.done_when, max_rounds)
                .map_err(|reason| SessionError::Invalid(reason.into()))
        };
        let (command, input) = match change {
            api::GoalChange::Start(start) => {
                let start = terms(start)?;
                (
                    GoalCommand::Start {
                        objective: start.objective().to_string(),
                        done_when: start.done_when().to_vec(),
                        max_rounds: start.max_rounds(),
                    },
                    Some(mimir_agent::RunInput::new(start.objective())),
                )
            }
            api::GoalChange::Edit(edit) => {
                let edit = terms(edit)?;
                (
                    GoalCommand::EditTerms {
                        objective: edit.objective().to_string(),
                        done_when: edit.done_when().to_vec(),
                        max_rounds: edit.max_rounds(),
                    },
                    None,
                )
            }
            api::GoalChange::Pause => (GoalCommand::Pause, None),
            api::GoalChange::Resume(guidance) => (
                GoalCommand::Resume {
                    guidance: guidance.map(|guidance| match guidance {
                        api::GoalGuidance::AcceptAlternative => GoalGuidance::AcceptAlternative,
                        api::GoalGuidance::Text(text) => GoalGuidance::Text(text),
                    }),
                },
                None,
            ),
            api::GoalChange::Clear => (GoalCommand::Clear, None),
        };
        let controller = self.controller()?;
        controller
            .execute_goal(command, input, Some(&revision))
            .await
            .map(|result| result.request_id)
            .map_err(|error| match error {
                GoalCommandError::Busy(message) => SessionError::Busy(message),
                GoalCommandError::Closed => SessionError::Closed,
                GoalCommandError::Invalid(message) => SessionError::Invalid(message.into()),
                GoalCommandError::Refused(message) => SessionError::Invalid(message),
                GoalCommandError::Failed(message) => SessionError::Failed(message),
            })
    }
    async fn release(self: Arc<Self>) -> Result<(), String> {
        let Self::Owned(owner) = self.as_ref() else {
            return Ok(());
        };
        let mut completed = owner.closing.lock().await;
        if let Some(result) = completed.as_ref() {
            return result.clone();
        }
        let attachment = owner
            .owner
            .lock()
            .expect("session owner mutex poisoned")
            .take();
        let result = match attachment {
            Some(attachment) => SessionAttachment::release_plugin(attachment).await,
            None => Ok(()),
        };
        *completed = Some(result.clone());
        result
    }

    fn open_view(
        &self,
        detail: api::ViewDetail,
    ) -> Result<Box<dyn mimir_plugin::session_control::SessionView>, SessionError> {
        self.controller()?.open_view(detail)
    }

    fn approval_details(&self, id: &str) -> Result<Option<api::ApprovalDetails>, SessionError> {
        let controller = self.controller()?;
        let request = controller
            .user_requests
            .lock()
            .expect("session question state mutex poisoned")
            .get(id);
        Ok(request
            .and_then(|request| request.approval)
            .map(|details| api::ApprovalDetails {
                tool: details.tool,
                cwd: details.cwd,
                reason: details.reason,
                input_json: details.input_json,
            }))
    }

    async fn state(&self) -> Result<api::ViewState, SessionError> {
        self.controller()?.view_state().await
    }

    async fn read_entries(
        &self,
        selection: api::EntrySelection,
    ) -> Result<api::EntryPage, SessionError> {
        let controller = self.controller()?;
        tokio::task::spawn_blocking(move || {
            tokio::runtime::Handle::current().block_on(entries::read(&controller, selection))
        })
        .await
        .map_err(|error| SessionError::Failed(format!("entry page worker failed: {error}")))?
    }

    async fn public_entry(
        &self,
        cut: api::JournalCut,
        id: String,
        output: tokio::sync::mpsc::Sender<String>,
        cancel: tokio_util::sync::CancellationToken,
    ) -> Result<(), SessionError> {
        entries::produce(self.controller()?, cut, id, output, cancel).await
    }

    async fn context_snapshot(
        &self,
        selection: api::ContextSelection,
    ) -> Result<api::ContextSnapshot, SessionError> {
        let controller = self.controller()?;
        context::snapshot(&controller, selection).await
    }

    fn skills(&self) -> Result<Vec<api::SkillDescription>, SessionError> {
        Ok(skill_descriptions(
            &self.controller()?.presentation().prompt_context,
        ))
    }

    fn subagents(&self) -> Result<Vec<api::SubagentDescription>, SessionError> {
        let controller = self.controller()?;
        if !controller.configuration().settings.subagents.enabled {
            return Ok(Vec::new());
        }
        Ok(controller
            .subagents()
            .types()
            .into_iter()
            .map(|definition| api::SubagentDescription {
                name: definition.name,
                description: definition.description,
                plan_eligible: definition.plan_eligible,
            })
            .collect())
    }

    async fn children(&self) -> Result<Vec<api::ChildInfo>, SessionError> {
        self.controller()?.view_children().await
    }

    fn child_outcome(
        &self,
        handle: &str,
        attempt: u32,
    ) -> Result<Option<api::ChildOutcome>, SessionError> {
        children::outcome(&*self.controller()?, handle, attempt)
    }

    fn steer_child(
        &self,
        handle: &str,
        attempt: u32,
        text: String,
        source: api::ControlSource,
    ) -> Result<api::ChildControl, SessionError> {
        children::steer(&*self.controller()?, handle, attempt, text, source)
    }

    fn stop_child(
        &self,
        handle: &str,
        attempt: u32,
        source: api::ControlSource,
    ) -> Result<api::ChildControl, SessionError> {
        children::stop(&*self.controller()?, handle, attempt, source)
    }

    fn terminals(&self) -> Result<Vec<api::TerminalInfo>, SessionError> {
        Ok(self
            .controller()?
            .retained_terminals()
            .into_iter()
            .map(|(agent, terminal)| terminal_info(&agent, terminal))
            .collect())
    }

    fn terminal_tail(
        &self,
        launch_id: &str,
        max_bytes: u32,
    ) -> Result<Option<String>, SessionError> {
        let launch_id = launch(launch_id)?;
        self.controller()?
            .retained_terminal_tail(launch_id, max_bytes as usize)
            .map_err(|_| SessionError::Failed("terminal output could not be read".into()))
    }

    async fn stop_terminal(&self, launch_id: &str) -> Result<bool, SessionError> {
        let launch_id = launch(launch_id)?;
        for (_, runtime) in self.controller()?.terminal_owners() {
            let stopped = runtime
                .stop_retained_terminal(launch_id, mimir_tools::TerminationReason::StoppedByUser)
                .await
                .map_err(|_| {
                    SessionError::Failed("the terminal's processes could not be stopped".into())
                })?;
            if let Some(stopped) = stopped {
                return Ok(stopped);
            }
        }
        Err(SessionError::NotFound(
            "no retained terminal has that launch id".into(),
        ))
    }

    async fn submitted_request(
        &self,
        submission_key: String,
    ) -> Result<Option<String>, SessionError> {
        let controller = self.controller()?;
        validate_submission_key(&submission_key)?;
        controller
            .memory
            .submitted_request(&controller.session_id, &submission_key)
            .await
            .map_err(|error| SessionError::Failed(format!("failed to read requests: {error}")))
    }

    async fn prompt(
        &self,
        input: api::Input,
        delivery: api::Delivery,
        submission_key: Option<String>,
    ) -> Result<String, SessionError> {
        let delivery = match delivery {
            api::Delivery::Start => super::InputDelivery::Start,
            api::Delivery::FollowUp => super::InputDelivery::FollowUp,
        };
        self.admit_input(input, delivery, submission_key).await
    }

    async fn steer_prompt(
        &self,
        input: api::Input,
        submission_key: Option<String>,
    ) -> Result<String, SessionError> {
        self.admit_input(input, super::InputDelivery::Realtime, submission_key)
            .await
    }

    fn pending_follow_ups(&self) -> Result<Vec<api::PendingFollowUp>, SessionError> {
        Ok(self.controller()?.follow_ups.project_pending(|entry| {
            let input = entry.input();
            input.submission_key().map(|_| api::PendingFollowUp {
                request_id: entry.command_id().into(),
                delivery: if input.prompt_intent() == mimir_types::PromptIntent::RealtimeFollowUp {
                    api::FollowUpKind::Steer
                } else {
                    api::FollowUpKind::Queue
                },
                preview: input.visible_text().chars().take(160).collect(),
            })
        }))
    }

    fn notify(
        &self,
        plugin: &str,
        plugin_name: &str,
        notice: api::Notice,
    ) -> Result<(), SessionError> {
        // After `controller()`, only the notice itself (fields or its plugin's undelivered-key limit) can be rejected.
        self.controller()?
            .notify(
                plugin,
                crate::runtime::notices::PluginNotice {
                    name: plugin_name.to_string(),
                    key: notice.key,
                    title: notice.title,
                    body: notice.body,
                    wake: notice.wake,
                },
            )
            .map_err(SessionError::Invalid)
    }

    fn steer(&self, text: String) -> Result<(), SessionError> {
        let controller = self.controller()?;
        if text.trim().is_empty() {
            return Err(SessionError::Invalid("steering text is empty".into()));
        }
        controller
            .stream_control
            .lock()
            .expect("session stream control mutex poisoned")
            .as_ref()
            .is_some_and(|control| control.steer(mimir_agent::RunInput::new(text)))
            .then_some(())
            .ok_or_else(|| SessionError::Busy("session has no run accepting steering".into()))
    }

    async fn configure(
        &self,
        change: api::ConfigurationChange,
    ) -> Result<api::Configuration, SessionError> {
        let selected = self
            .controller()?
            .configure(configuration_change(change).map_err(SessionError::Invalid)?)
            .await
            .map_err(configuration_error)?;
        Ok(configuration(&selected))
    }

    fn answer(&self, user_request_id: &str, answers: Vec<api::Answer>) -> Result<(), SessionError> {
        let controller = self.controller()?;
        let response = mimir_tools::ask_user::AskUserResponse {
            answers: answers
                .into_iter()
                .map(|answer| mimir_tools::ask_user::AskUserAnswer {
                    question_id: answer.question_id,
                    selected_options: answer.selected_options,
                    freeform_text: answer.freeform_text,
                    none_of_above: answer.none_of_above,
                })
                .collect(),
        };
        let pending = controller
            .user_requests
            .lock()
            .expect("session question state mutex poisoned")
            .get(user_request_id)
            .ok_or_else(|| {
                SessionError::NotFound("question request is no longer pending".into())
            })?;
        mimir_tools::ask_user::validate_response(&pending.questions, &response).map_err(|_| {
            SessionError::Invalid("answer does not match pending question controls".into())
        })?;
        controller
            .answer_user_request(user_request_id, response)
            .then_some(())
            .ok_or_else(|| SessionError::NotFound("question request is no longer pending".into()))
    }

    async fn withdraw(&self, id: &str) -> Result<bool, SessionError> {
        let controller = self.controller()?;
        let withdrawn = controller.follow_ups.cancel_request(id);
        controller
            .flush_cancelled_requests()
            .await
            .map_err(SessionError::Failed)?;
        Ok(withdrawn)
    }

    async fn cancel_request(&self, id: &str) -> Result<bool, SessionError> {
        self.controller()?
            .cancel_request(id)
            .await
            .map_err(|_| SessionError::Closed)
    }

    fn cancel_all(&self) {
        if let Ok(controller) = self.controller() {
            controller.cancel();
        }
    }
}

/// Ignore final tool status: a later failure or Stop does not undo acceptance. Never expose private details.
pub(super) fn accepted_answer(
    name: &str,
    details: &serde_json::Value,
) -> Option<api::AcceptedAnswer> {
    if name != mimir_tools::tool_names::ASK_USER {
        return None;
    }
    let request_id = details.get("ask_user_active_request_id")?.as_str()?;
    let user_request_id = details.get("ask_user_request_id")?.as_str()?;
    if request_id.is_empty() || user_request_id.is_empty() {
        return None;
    }
    let response = mimir_tools::ask_user::AskUserResponse::from_details(details)?;
    Some(api::AcceptedAnswer {
        request_id: request_id.into(),
        user_request_id: user_request_id.into(),
        answers: response
            .answers
            .into_iter()
            .map(|answer| api::Answer {
                question_id: answer.question_id,
                selected_options: answer.selected_options,
                freeform_text: answer.freeform_text,
                none_of_above: answer.none_of_above,
            })
            .collect(),
        questions: mimir_tools::ask_user::questions_from_details(details).map(|questions| {
            questions
                .iter()
                .map(crate::runtime::host::observation::guest_question)
                .collect()
        }),
    })
}

const MAX_SUBMISSION_KEY_BYTES: usize = 256;

fn validate_submission_key(key: &str) -> Result<(), SessionError> {
    if key.is_empty() || key.len() > MAX_SUBMISSION_KEY_BYTES {
        Err(SessionError::Invalid(format!(
            "submission key must be 1..={MAX_SUBMISSION_KEY_BYTES} bytes"
        )))
    } else {
        Ok(())
    }
}

pub(super) fn view_state(
    controller: &super::SessionController,
    projection: &mimir_memory::SessionControlSnapshot,
) -> api::ViewState {
    let lifecycle = controller
        .lifecycle
        .lock()
        .expect("session lifecycle mutex poisoned");
    let user_requests = controller
        .user_requests
        .lock()
        .expect("session question state mutex poisoned")
        .pending();
    let queued = controller.follow_ups.ids();
    api::ViewState {
        info: api::SessionInfo {
            id: controller.session_id.clone(),
            cwd: controller.cwd.display().to_string(),
            title: None,
            live: !lifecycle.retiring,
            updated_at: projection.updated_at.map(|time| time.to_rfc3339()),
        },
        configuration: configuration(&controller.configuration()),
        selection_unavailable: controller.configuration().unavailable,
        running_configuration: lifecycle.running_configuration.as_ref().map(configuration),
        execution_preparation: lifecycle.execution_preparation.clone(),
        active_request: lifecycle.active_request.clone(),
        requests: projection
            .prompt_commands
            .iter()
            .map(|command| {
                use mimir_memory::PromptCommandStatus as Status;
                let status =
                    if lifecycle.active_request.as_deref() == Some(command.command_id.as_str()) {
                        api::RequestStatus::Running
                    } else {
                        match command.status {
                            Status::Completed => api::RequestStatus::Completed,
                            Status::Cancelled => api::RequestStatus::Cancelled,
                            Status::Errored => api::RequestStatus::Failed,
                            Status::Queued if queued.contains(&command.command_id) => {
                                api::RequestStatus::Queued
                            }
                            Status::Queued | Status::Started
                                if controller.follow_ups.is_delivering(&command.command_id) =>
                            {
                                api::RequestStatus::Running
                            }
                            Status::Queued | Status::Started => api::RequestStatus::Interrupted,
                        }
                    };
                api::RequestInfo {
                    id: command.command_id.clone(),
                    status,
                    submission_key: command.submission_key.clone(),
                }
            })
            .collect(),
        todos: controller
            .tool_runtime
            .state()
            .get_status_update()
            .map(todo_list),
        plan: projection.latest_plan_lifecycle.as_ref().map(|plan| {
            let version = projection.latest_plan_version;
            let mut snapshot =
                snapshot_plan(&controller.cwd, &controller.session_id, Some(plan), version)
                    .ok()
                    .flatten()
                    .unwrap_or_else(|| {
                        let mut snapshot = recorded_plan(&controller.cwd, plan, version);
                        snapshot.action_disabled_reason = Some("plan_file_unavailable".into());
                        snapshot
                    });
            if lifecycle.active_request.is_some() || !queued.is_empty() {
                snapshot.action_disabled_reason = Some("busy".into());
            }
            snapshot
        }),
        goal: projection.goal.as_ref().map(goal_info),
        goal_controls: {
            let presentation = controller.presentation();
            controller.goal_controls(
                projection.goal.as_ref(),
                &lifecycle,
                presentation.runtime_state.is_some(),
                presentation.stream_goal.as_ref(),
            )
        },
        user_requests: user_requests
            .iter()
            .map(|request| api::PendingUserRequest {
                request: crate::runtime::host::observation::guest_user_request(request),
                source: session_agent(&request.source),
            })
            .collect(),
    }
}

fn session_agent(agent: &mimir_tools::SessionAgent) -> api::SessionAgent {
    match agent {
        mimir_tools::SessionAgent::Main => api::SessionAgent::Main,
        mimir_tools::SessionAgent::Child { handle, attempt } => {
            api::SessionAgent::Child(api::ChildAttemptRef {
                handle: handle.clone(),
                attempt: *attempt,
            })
        }
    }
}

pub(super) const fn plan_status(status: mimir_memory::PlanLifecycleStatus) -> api::PlanStatus {
    use mimir_memory::PlanLifecycleStatus as Status;
    match status {
        Status::ReviewPending => api::PlanStatus::ReviewPending,
        Status::SavedStopped => api::PlanStatus::SavedStopped,
        Status::Accepted => api::PlanStatus::Accepted,
        Status::Implementing => api::PlanStatus::Implementing,
        Status::Completed => api::PlanStatus::Completed,
        Status::Abandoned => api::PlanStatus::Abandoned,
    }
}

const fn goal_cause(cause: mimir_types::GoalCause) -> api::GoalCause {
    use mimir_types::GoalCause as Cause;
    match cause {
        Cause::Started => api::GoalCause::Started,
        Cause::Edited => api::GoalCause::Edited,
        Cause::Resumed => api::GoalCause::Resumed,
        Cause::NaturalContinuation => api::GoalCause::NaturalContinuation,
        Cause::ReviewGap => api::GoalCause::ReviewGap,
        Cause::ReviewAccepted => api::GoalCause::ReviewAccepted,
        Cause::UserPaused => api::GoalCause::UserPaused,
        Cause::UserInput => api::GoalCause::UserInput,
        Cause::Manual => api::GoalCause::Manual,
        Cause::TimeLimit => api::GoalCause::TimeLimit,
        Cause::RoundLimit => api::GoalCause::RoundLimit,
        Cause::NoProgress => api::GoalCause::NoProgress,
        Cause::RuntimeFailure => api::GoalCause::RuntimeFailure,
        Cause::Restart => api::GoalCause::Restart,
        Cause::Blocked => api::GoalCause::Blocked,
        Cause::ReviewUnavailable => api::GoalCause::ReviewUnavailable,
        Cause::Cleared => api::GoalCause::Cleared,
        Cause::AlternativeAccepted => api::GoalCause::AlternativeAccepted,
    }
}

fn goal_event(goal: &mimir_memory::SessionGoalEvent) -> api::GoalEvent {
    use mimir_types::GoalEvent as Event;
    api::GoalEvent {
        kind: match goal.event {
            Event::Started => api::GoalEventKind::Started,
            Event::Edited => api::GoalEventKind::Edited,
            Event::Paused => api::GoalEventKind::Paused,
            Event::Resumed => api::GoalEventKind::Resumed,
            Event::Cleared => api::GoalEventKind::Cleared,
            Event::Blocked => api::GoalEventKind::Blocked,
            Event::CriteriaMet => api::GoalEventKind::CriteriaMet,
            Event::RoundLimit => api::GoalEventKind::RoundLimit,
            Event::Verified => api::GoalEventKind::Verified,
            Event::AlternativeAccepted => api::GoalEventKind::AlternativeAccepted,
        },
        newly_met: goal
            .change
            .newly_met
            .iter()
            .map(|&index| u32::try_from(index).expect("criteria fit in u32"))
            .collect(),
        goal: goal_info(&goal.change.goal),
    }
}

fn goal_info(record: &mimir_types::GoalRecord) -> api::GoalInfo {
    use mimir_types::GoalPhase as Phase;
    api::GoalInfo {
        id: record.id.as_str().to_string(),
        revision: record.revision,
        objective: record.objective.clone(),
        done_when: record
            .done_when
            .iter()
            .map(|criterion| api::GoalCriterion {
                text: criterion.text.clone(),
                evidence: criterion.evidence.clone(),
            })
            .collect(),
        phase: match record.phase {
            Phase::Active => api::GoalPhase::Active,
            Phase::Paused => api::GoalPhase::Paused,
            Phase::Blocked => api::GoalPhase::Blocked,
            Phase::Complete => api::GoalPhase::Complete,
            Phase::Cleared => api::GoalPhase::Cleared,
        },
        cause: goal_cause(record.cause),
        reason: record.reason.clone(),
        review_gap: record.review_gap.clone(),
        rounds: record.work_rounds_started,
        max_rounds: record.max_rounds.map(std::num::NonZeroU32::get),
        started_at: record.started_at.clone(),
        completion: record
            .completion
            .as_ref()
            .map(crate::runtime::host::observation::guest_goal_completion),
        alternative: record.alternative.clone(),
        accepted_alternatives: record.accepted_alternatives.clone(),
    }
}

pub(super) fn snapshot_plan(
    cwd: &std::path::Path,
    session_id: &str,
    lifecycle: Option<&mimir_memory::SessionPlanLifecycle>,
    version: u32,
) -> Result<Option<api::PlanArtifact>, String> {
    let Some(lifecycle) = lifecycle else {
        return Ok(None);
    };
    if !matches!(
        lifecycle.status,
        mimir_memory::PlanLifecycleStatus::ReviewPending
            | mimir_memory::PlanLifecycleStatus::SavedStopped
    ) {
        return Ok(Some(recorded_plan(cwd, lifecycle, version)));
    }
    let store = crate::plan::PlanStore::for_cwd(cwd);
    let artifact = store.artifact_snapshot(session_id, &lifecycle.artifact);
    let Some(document) =
        crate::plan::PlanStore::load_artifact(&artifact).map_err(|error| error.to_string())?
    else {
        return Ok(None);
    };
    let status = plan_status(lifecycle.status);
    let (sections, stages) =
        crate::runtime::host::observation::guest_plan_parts(&document.proposal);
    Ok(Some(api::PlanArtifact {
        id: lifecycle.artifact.plan_id.clone(),
        name: document.display_name(),
        path: document.path.display().to_string(),
        markdown: crate::plan::strip_frontmatter(&document.markdown)
            .trim()
            .to_string(),
        sections,
        stages,
        status,
        version,
        fingerprint: document.fingerprint(),
        action_disabled_reason: plan_disabled_reason(lifecycle.status),
    }))
}

fn todo_list(snapshot: mimir_tools::status_update::StatusSnapshot) -> api::TodoList {
    use mimir_tools::status_update::StatusItemStatus as Status;
    api::TodoList {
        items: snapshot
            .items
            .into_iter()
            .map(|item| api::TodoItem {
                step: item.step,
                active_form: item.active_form,
                status: match item.status {
                    Status::Pending => api::TodoStatus::Pending,
                    Status::InProgress => api::TodoStatus::InProgress,
                    Status::Completed => api::TodoStatus::Completed,
                    Status::Cancelled => api::TodoStatus::Cancelled,
                    Status::Failed => api::TodoStatus::Failed,
                },
                blocked_by: item
                    .blocked_by
                    .into_iter()
                    .map(|position| u32::try_from(position).unwrap_or(u32::MAX))
                    .collect(),
            })
            .collect(),
        next_step: snapshot.next_step,
    }
}

fn launch(id: &str) -> Result<uuid::Uuid, SessionError> {
    uuid::Uuid::parse_str(id).map_err(|_| SessionError::Invalid("launch id is not a UUID".into()))
}

fn terminal_info(
    agent: &mimir_tools::SessionAgent,
    terminal: mimir_tools::RetainedTerminalSnapshot,
) -> api::TerminalInfo {
    use mimir_tools::RetainedTerminalStatus as Status;
    api::TerminalInfo {
        launch_id: terminal.launch_id.to_string(),
        agent: session_agent(agent),
        session_id: terminal.session_id,
        command: terminal.command,
        cwd: terminal.cwd,
        status: match terminal.status {
            Status::Running => api::TerminalStatus::Running,
            Status::Completed => api::TerminalStatus::Completed,
            Status::Failed => api::TerminalStatus::Failed,
            Status::Terminated => api::TerminalStatus::Terminated,
        },
        exit_code: terminal.exit_code,
        duration_ms: terminal.duration_ms,
        termination_reason: terminal.termination_reason.map(termination_reason),
        unread_output: terminal.has_unread_output,
    }
}

fn termination_reason(reason: mimir_tools::TerminationReason) -> api::TerminationReason {
    use mimir_tools::TerminationReason as Reason;
    match reason {
        Reason::Completed => api::TerminationReason::Completed,
        Reason::Failed => api::TerminationReason::Failed,
        Reason::WaitFailed => api::TerminationReason::WaitFailed,
        Reason::Timeout => api::TerminationReason::Timeout,
        Reason::CleanupFailed => api::TerminationReason::CleanupFailed,
        Reason::Cancelled => api::TerminationReason::Cancelled,
        Reason::SessionTerminated => api::TerminationReason::SessionTerminated,
        Reason::StoppedByAgent => api::TerminationReason::StoppedByAgent,
        Reason::StoppedByUser => api::TerminationReason::StoppedByUser,
    }
}

fn plan_disabled_reason(status: mimir_memory::PlanLifecycleStatus) -> Option<String> {
    use mimir_memory::PlanLifecycleStatus as Status;
    match status {
        Status::ReviewPending | Status::SavedStopped => None,
        Status::Accepted | Status::Implementing => Some("plan_already_accepted".into()),
        Status::Completed | Status::Abandoned => Some("plan_finished".into()),
    }
}

fn recorded_plan(
    cwd: &std::path::Path,
    plan: &mimir_memory::SessionPlanLifecycle,
    version: u32,
) -> api::PlanArtifact {
    let markdown = plan.markdown.as_deref().unwrap_or("");
    let (sections, stages) = mimir_types::PlanProposal::from_markdown(markdown)
        .map(|proposal| crate::runtime::host::observation::guest_plan_parts(&proposal))
        .unwrap_or_default();
    api::PlanArtifact {
        id: plan.artifact.plan_id.clone(),
        name: plan.artifact.display_name.clone(),
        path: plan.artifact.path_in(cwd).display().to_string(),
        markdown: markdown.to_string(),
        sections,
        stages,
        status: plan_status(plan.status),
        version,
        fingerprint: plan.fingerprint.clone(),
        action_disabled_reason: plan_disabled_reason(plan.status),
    }
}

fn summary_default(value: api::SummaryDefault) -> Result<SummaryDefault, SessionError> {
    Ok(match value {
        api::SummaryDefault::Inherit => SummaryDefault::Inherit,
        api::SummaryDefault::Active => SummaryDefault::Hosted(None),
        api::SummaryDefault::Target(target) => {
            for id in [&target.provider, &target.model] {
                if id.is_empty() || id.trim() != id || id.len() > 1024 || id.contains('\0') {
                    return Err(SessionError::Invalid(
                        "invalid summary model identity".into(),
                    ));
                }
            }
            if target.provider == crate::runtime::studio_local::PROVIDER {
                return Err(SessionError::Invalid(
                    "use the active model for Studio local summaries".into(),
                ));
            }
            let thinking_effort = target
                .thinking_effort
                .as_deref()
                .map(|value| {
                    ThinkingEffort::parse(value).ok_or_else(|| {
                        SessionError::Invalid("invalid summary thinking effort".into())
                    })
                })
                .transpose()?;
            SummaryDefault::Hosted(Some(SummaryModelSettings {
                provider: target.provider,
                model: target.model,
                thinking_effort,
            }))
        }
    })
}

#[async_trait]
impl SessionControl for RuntimeHost {
    async fn drain(&self, idle_only: bool) -> Result<Vec<String>, SessionError> {
        self.sessions.drain(idle_only).await
    }

    fn current(&self, id: &str) -> Result<Arc<dyn PluginSession>, SessionError> {
        Ok(Arc::new(SessionAccess::Ambient(self.sessions.current(id)?)))
    }

    async fn catalog(
        &self,
        cwd: String,
        project_trust: Option<bool>,
    ) -> Result<Vec<api::ProviderChoice>, SessionError> {
        let mut config = self
            .plugin_session_config(cwd.into(), project_trust, false, SummaryDefault::Inherit)
            .await?;
        self.refresh_studio_catalog_or_omit(&mut config).await;
        let (credentials, _) = self.config_store().load_auth();
        let providers =
            super::models::usable_choices(&config, config::provider_choices(&config), &credentials);
        Ok(super::models::wire_choices(providers))
    }

    async fn list(
        &self,
        cwd: Option<String>,
        cursor: Option<String>,
    ) -> Result<api::SessionPage, SessionError> {
        let first_page = cursor.is_none();
        // The folder rule keeps listings for removed workspaces.
        let cwd = match cwd {
            Some(cwd) => Some(session_cwd(cwd.into()).await?),
            None => None,
        };
        let listing = self
            .session_discovery
            .list(
                mimir_memory::SessionListRequest {
                    cwd,
                    cursor,
                    ..Default::default()
                },
                &tokio_util::sync::CancellationToken::new(),
            )
            .await
            .map_err(|error| SessionError::Failed(error.to_string()))?;
        if first_page {
            for diagnostic in listing.diagnostics {
                tracing::warn!(path = %diagnostic.path.display(), message = %diagnostic.message, "session discovery");
            }
        }
        Ok(api::SessionPage {
            sessions: listing
                .sessions
                .into_iter()
                .map(|info| api::SessionInfo {
                    live: self.sessions.get(&info.id).is_some(),
                    id: info.id,
                    cwd: info
                        .cwd
                        .map_or_else(String::new, |cwd| cwd.display().to_string()),
                    title: (!info.title.is_empty()).then_some(info.title),
                    updated_at: Some(info.updated_at.to_rfc3339()),
                })
                .collect(),
            next_cursor: listing.next_cursor,
        })
    }

    async fn create_with_summary(
        &self,
        cwd: String,
        change: api::ConfigurationChange,
        project_trust: Option<bool>,
        summary: api::SummaryDefault,
    ) -> Result<Arc<dyn PluginSession>, SessionError> {
        let summary = summary_default(summary)?;
        let change = configuration_change(change).map_err(SessionError::Invalid)?;
        self.plugin_session(None, cwd.into(), change, project_trust, summary)
            .await
    }

    async fn open_with_summary(
        &self,
        id: String,
        project_trust: Option<bool>,
        summary: api::SummaryDefault,
    ) -> Result<Arc<dyn PluginSession>, SessionError> {
        let summary = summary_default(summary)?;
        if let Some(attachment) = self.sessions.get(&id) {
            let cwd = &attachment.controller.cwd;
            if session_directory(cwd.clone()).await? != *cwd {
                return Err(SessionError::Invalid(
                    "saved session working directory resolves to a different folder".into(),
                ));
            }
            let (settings, _) = self.config_store().load_global_settings();
            let (trusted, warnings) = crate::trust::resolve_project_trust(
                cwd,
                &crate::trust::ProjectTrustStore::new(self.config_store().agent_dir()),
                settings.default_project_trust,
                project_trust,
                crate::trust::ProjectTrustInteraction::Headless,
            );
            for warning in warnings {
                tracing::warn!(%warning, "plugin session trust");
            }
            attachment
                .controller
                .check_launch_defaults(trusted, &summary)
                .map_err(SessionError::Invalid)?;
            return Ok(Arc::new(SessionAccess::owned(attachment)));
        }
        let info = JsonlSessionStore::discover_session(self.session_discovery.root(), &id, None)
            .await
            .map_err(|error| SessionError::Failed(error.to_string()))?
            .ok_or_else(|| SessionError::NotFound("saved session does not exist".into()))?;
        let cwd = info
            .cwd
            .ok_or_else(|| SessionError::Failed("saved session has no working directory".into()))?;
        self.plugin_session(
            Some(id),
            cwd,
            SessionConfigChange::default(),
            project_trust,
            summary,
        )
        .await
    }

    async fn delete(&self, id: String) -> Result<(), SessionError> {
        let failed = |error: mimir_types::MimirError| SessionError::Failed(error.to_string());
        let info = JsonlSessionStore::discover_session(self.session_discovery.root(), &id, None)
            .await
            .map_err(failed)?
            .ok_or_else(|| SessionError::NotFound("saved session does not exist".into()))?;
        let dir = info
            .path
            .as_deref()
            .and_then(std::path::Path::parent)
            .ok_or_else(|| SessionError::Failed("saved session has no folder".into()))?;
        // Every executable open holds this lease until the session has shut down.
        let _lease = mimir_memory::SessionLease::try_acquire(dir, &id)
            .map_err(failed)?
            .ok_or_else(|| {
                SessionError::Busy("this conversation is open; close it before deleting".into())
            })?;
        // The journal goes last: an interrupted delete leaves it listed to retry.
        for owned in [
            crate::session::tool_output_artifact_dir(dir, &id).map_err(failed)?,
            crate::session::subagent_journal_dir(dir, &id),
        ] {
            if let Err(error) = tokio::fs::remove_dir_all(&owned).await
                && error.kind() != std::io::ErrorKind::NotFound
            {
                return Err(SessionError::Failed(error.to_string()));
            }
        }
        mimir_memory::DelegationStore::new(dir.join("delegations"), &id)
            .map_err(failed)?
            .delete()
            .await
            .map_err(failed)?;
        JsonlSessionStore::new(dir)
            .delete_session(&id)
            .await
            .map_err(failed)
    }
}

impl RuntimeHost {
    async fn plugin_session_config(
        &self,
        cwd: PathBuf,
        project_trust: Option<bool>,
        restore: bool,
        summary: SummaryDefault,
    ) -> Result<SessionConfig, SessionError> {
        let directory = session_directory(cwd.clone()).await?;
        // A saved folder replaced by a symlink must not retarget the session or load that folder's trusted resources.
        if restore && directory != cwd {
            return Err(SessionError::Invalid(
                "saved session working directory resolves to a different folder".into(),
            ));
        }
        let (mut config, warnings) = SessionConfig::for_cwd_with_summary_default(
            self.config_store(),
            directory,
            project_trust,
            crate::trust::ProjectTrustInteraction::Headless,
            summary,
        );
        config.dir = self
            .session_discovery
            .root()
            .join(mimir_memory::sanitize_session_cwd(&config.cwd));
        config.model_catalog.0 = self.model_catalog().clone();
        // Only explicit discovery or a selected local model may supply this host-owned provider.
        config
            .custom_providers
            .remove(crate::runtime::studio_local::PROVIDER);
        for warning in warnings {
            tracing::warn!(%warning, "plugin session configuration");
        }
        Ok(config)
    }

    /// The returned registrations must survive until assembly owns the replacement catalog.
    async fn plugin_initial_connection(
        &self,
        config: &mut SessionConfig,
    ) -> Result<
        (
            Option<crate::llm::connection::Connection>,
            Vec<mimir_provider::catalog::ProviderRegistration>,
        ),
        SessionError,
    > {
        let (credentials, _) = self.config_store().load_auth();
        let registrations =
            if config.default_provider.as_deref() == Some(crate::runtime::studio_local::PROVIDER) {
                self.prepare_studio_selection(config)
                    .await
                    .map_err(SessionError::Failed)?
            } else {
                Vec::new()
            };
        let (connection, warnings) =
            crate::llm::connection::saved_default_connection_with_discovery(
                self.config_store(),
                config,
                &credentials,
                &tokio_util::sync::CancellationToken::new(),
            )
            .await
            .map_err(|_| SessionError::Failed("Model configuration failed.".into()))?;
        for warning in warnings {
            tracing::warn!(%warning, "plugin session connection");
        }
        Ok((connection, registrations))
    }

    fn plugin_session(
        &self,
        id: Option<String>,
        cwd: PathBuf,
        change: SessionConfigChange,
        project_trust: Option<bool>,
        summary: SummaryDefault,
    ) -> futures::future::BoxFuture<'_, Result<Arc<dyn PluginSession>, SessionError>> {
        Box::pin(async move {
            let restore = id.is_some();
            let mut config = self
                .plugin_session_config(cwd, project_trust, restore, summary)
                .await?;
            if let Some(id) = id {
                config.id = id;
                if let Some(attachment) = self.sessions.get(&config.id) {
                    attachment
                        .controller
                        .check_launch_defaults(config.project_trusted, &config.summary_default)
                        .map_err(SessionError::Invalid)?;
                    return Ok(Arc::new(SessionAccess::owned(attachment)) as Arc<dyn PluginSession>);
                }
            }
            if let Some(provider) = &change.provider {
                config.default_provider = Some(provider.clone());
                config.default_model.clone_from(&change.model);
            } else if let Some(model) = &change.model {
                config.default_model = Some(model.clone());
            }
            if let Some(reasoning) = change.reasoning {
                config.thinking_effort = reasoning;
            }
            let (connection, _selection_registrations) = if restore {
                // `open_controller` resolves the journal's saved selection under the execution lease.
                (None, Vec::new())
            } else {
                self.plugin_initial_connection(&mut config).await?
            };
            if change.provider.as_ref().is_some_and(|id| {
                connection
                    .as_ref()
                    .is_none_or(|connection| id != connection.provider_id())
            }) || change.model.as_ref().is_some_and(|id| {
                connection
                    .as_ref()
                    .is_none_or(|connection| id != connection.model())
            }) {
                return Err(SessionError::Invalid(
                    "requested provider/model is unavailable".into(),
                ));
            }
            let mut selected = SessionConfiguration {
                unavailable: None,
                settings: config.clone(),
                selected: config::EffectiveConfig {
                    preserve_thinking: None,
                    // Left unset so `select_model` below starts reasoning at the model's native default.
                    provider: None,
                    model: None,
                    reasoning: config.thinking_effort,
                    mode: change.mode.unwrap_or(SessionMode::Build),
                },
                providers: config::provider_choices(&config),
            };
            if let Some(connection) = &connection {
                selected
                    .select_model(connection.provider_id(), Some(connection.model()))
                    .map_err(SessionError::Invalid)?;
            }
            selected.apply(&change).map_err(SessionError::Invalid)?;
            config.thinking_effort = selected.selected.reasoning;
            selected.selected.apply_model_preferences(&mut config);
            let (attachment, warnings) = self
                .open_controller(
                    SessionHostOpen {
                        session_config: config,
                        mode: selected.selected.mode,
                        frontend: SessionFrontend::Headless,
                        interactive: true,
                        connection,
                        resolve_default: false,
                        mcp_servers: Vec::new(),
                        require_trace: false,
                        tool_extensions: mimir_tools::Extensions::default(),
                    },
                    restore,
                )
                .await
                .map_err(configuration_error)?;
            for warning in warnings {
                tracing::warn!(%warning, "plugin session initialization");
            }
            Ok(Arc::new(SessionAccess::owned(attachment)) as Arc<dyn PluginSession>)
        })
    }
}

async fn session_cwd(cwd: PathBuf) -> Result<PathBuf, SessionError> {
    tokio::task::spawn_blocking(move || mimir_memory::session_cwd(&cwd))
        .await
        .map_err(|error| SessionError::Failed(format!("folder lookup failed: {error}")))
}

/// Native OS access, not a frontend allowlist or project trust, decides whether a folder can be used.
async fn session_directory(cwd: PathBuf) -> Result<PathBuf, SessionError> {
    tokio::task::spawn_blocking(move || {
        let invalid = |error: std::io::Error| {
            SessionError::Invalid(format!(
                "session directory must be an existing readable/searchable folder: {}: {error}",
                cwd.display()
            ))
        };
        let canonical = std::fs::canonicalize(&cwd).map_err(invalid)?;
        if !std::fs::metadata(&canonical).map_err(invalid)?.is_dir() {
            return Err(SessionError::Invalid(format!(
                "session directory is not an existing folder: {}",
                cwd.display()
            )));
        }
        // Looking up `.` proves search access on Unix, which metadata of the directory alone does not.
        let _reader = std::fs::read_dir(&canonical).map_err(invalid)?;
        std::fs::metadata(canonical.join(".")).map_err(invalid)?;
        Ok(mimir_memory::session_cwd(&canonical))
    })
    .await
    .map_err(|error| SessionError::Failed(format!("folder lookup failed: {error}")))?
}

/// A closed session already failed `controller()`, so an invalid state means a blocking run or opening.
fn configuration_error(error: crate::runtime::config::ConfigurationError) -> SessionError {
    use crate::runtime::config::ConfigurationError as Error;
    match error {
        Error::InvalidSelection(message) => SessionError::Invalid(message),
        Error::InvalidState(message) => SessionError::Busy(message),
        Error::Setup(report) => SessionError::Failed(report.to_string()),
    }
}

pub(super) fn configuration(selected: &SessionConfiguration) -> api::Configuration {
    let controllable = !selected.current_reasoning().is_empty();
    let selected = selected.effective();
    api::Configuration {
        provider: selected.provider,
        model: selected.model,
        reasoning: controllable.then(|| selected.reasoning.as_str().into()),
        preserve_thinking: selected.preserve_thinking,
        mode: match selected.mode {
            SessionMode::Build => api::Mode::Build,
            SessionMode::Plan => api::Mode::Plan,
        },
    }
}

fn configuration_change(change: api::ConfigurationChange) -> Result<SessionConfigChange, String> {
    Ok(SessionConfigChange {
        settings: None,
        provider: change.provider,
        preserve_thinking: change.preserve_thinking,
        model: change.model,
        reasoning: change
            .reasoning
            .as_deref()
            .map(|reasoning| {
                ThinkingEffort::parse(reasoning)
                    .ok_or_else(|| "unknown reasoning level".to_string())
            })
            .transpose()?,
        mode: change.mode.map(|mode| match mode {
            api::Mode::Build => SessionMode::Build,
            api::Mode::Plan => SessionMode::Plan,
        }),
    })
}
