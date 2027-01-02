// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{fmt, ops::Range, path::PathBuf, str::FromStr};

use mimir_memory::{PromptCommandImage, PromptCommandStatus, SessionPromptCommand};
use mimir_types::{
    AcceptedPlanContext, GoalContext, ImageDetail, ImageSource, PlanArtifactIdentity, PluginNotice,
    PromptCommandLineRange, PromptCommandReference, PromptCommandReferenceKind, PromptCommandSkill,
    PromptCommandSubagentCompletion, PromptCommandSubagentMention, PromptCommandTextRange,
    PromptIntent, SubagentRunPresentation, TaskIntent, UserSubagentAction,
};

const MAX_SESSION_WORKER_CONTEXT: usize = 8;

#[derive(Debug, Clone, PartialEq)]
pub struct RunInput {
    visible_text: String,
    references: Vec<RunReference>,
    skills: Vec<RunSkill>,
    subagent_mentions: Vec<RunSubagentMention>,
    subagent_completions: Vec<PromptCommandSubagentCompletion>,
    plugin_notices: Vec<PluginNotice>,
    user_subagent_actions: Vec<UserSubagentAction>,
    session_workers: Vec<SubagentRunPresentation>,
    omitted_session_workers: usize,
    images: Vec<RunImage>,
    prompt_intent: PromptIntent,
    task_intent: TaskIntent,
    plan_markdown: Option<String>,
    subagent_role_context: Option<String>,
    prompt_command_id: Option<String>,
    submission_key: Option<String>,
    execution_window: Option<crate::ExecutionWindow>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DelegationContextSnapshot {
    pub current_request: String,
    pub references: Vec<RunReference>,
    pub skills: Vec<RunSkill>,
    pub task_intent: TaskIntent,
    pub plan_markdown: Option<String>,
    pub plan_artifact: Option<PlanArtifactIdentity>,
    pub issue_updates: Vec<String>,
    pub parent_mode: mimir_types::SessionMode,
}

/// Rendered per request into the `delegation` runtime section, so the `agent` tool description stays fixed.
#[derive(Clone)]
pub struct DelegationCatalog(std::sync::Arc<dyn Fn() -> String + Send + Sync>);

impl DelegationCatalog {
    pub fn new(render: impl Fn() -> String + Send + Sync + 'static) -> Self {
        Self(std::sync::Arc::new(render))
    }

    #[must_use]
    pub fn render(&self) -> String {
        (self.0)()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunReference {
    visible_text: String,
    path: PathBuf,
    kind: RunReferenceKind,
    line_range: Option<LineRange>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunSkill {
    visible_text: String,
    name: String,
    path: Option<PathBuf>,
    text_range: Option<Range<usize>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunSubagentMention {
    visible_text: String,
    name: String,
    description: String,
    text_range: Option<Range<usize>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunImage {
    placeholder: String,
    source: ImageSource,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RunReferenceKind {
    File,
    Directory,
}

/// A one-based inclusive line range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LineRange {
    start: usize,
    end: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseLineRangeError;

const IMPLEMENT_ACCEPTED_PLAN_USER_TURN: &str = "Implement the suggested plan";
impl RunInput {
    pub const ACCEPTED_PLAN_VISIBLE_TEXT: &'static str = IMPLEMENT_ACCEPTED_PLAN_USER_TURN;

    #[must_use]
    pub fn new(visible_text: impl Into<String>) -> Self {
        Self {
            visible_text: visible_text.into(),
            references: Vec::new(),
            skills: Vec::new(),
            subagent_mentions: Vec::new(),
            subagent_completions: Vec::new(),
            plugin_notices: Vec::new(),
            user_subagent_actions: Vec::new(),
            session_workers: Vec::new(),
            omitted_session_workers: 0,
            images: Vec::new(),
            prompt_intent: PromptIntent::Fresh,
            task_intent: TaskIntent::Task,
            plan_markdown: None,

            subagent_role_context: None,
            prompt_command_id: None,
            submission_key: None,
            execution_window: None,
        }
    }

    #[must_use]
    pub fn with_reference(mut self, reference: RunReference) -> Self {
        self.references.push(reference);
        self
    }

    #[must_use]
    pub fn with_references(mut self, references: impl IntoIterator<Item = RunReference>) -> Self {
        self.references.extend(references);
        self
    }

    #[must_use]
    pub fn with_skill(mut self, skill: RunSkill) -> Self {
        self.skills.push(skill);
        self
    }

    #[must_use]
    pub fn with_skills(mut self, skills: impl IntoIterator<Item = RunSkill>) -> Self {
        self.skills.extend(skills);
        self
    }

    #[must_use]
    pub fn with_subagent_mention(mut self, mention: RunSubagentMention) -> Self {
        self.subagent_mentions.push(mention);
        self
    }

    #[must_use]
    pub fn with_subagent_mentions(
        mut self,
        mentions: impl IntoIterator<Item = RunSubagentMention>,
    ) -> Self {
        self.subagent_mentions.extend(mentions);
        self
    }

    /// Hidden boundary input: completions and plugin notices are not user instruction.
    #[must_use]
    pub fn boundary_follow_up(
        completions: impl IntoIterator<Item = PromptCommandSubagentCompletion>,
        notices: impl IntoIterator<Item = PluginNotice>,
    ) -> Self {
        let mut input = Self::continue_task("");
        input.subagent_completions.extend(completions);
        input.plugin_notices.extend(notices);
        input
    }

    /// The parent reads these actions as hidden boundary context.
    #[must_use]
    pub fn with_user_subagent_actions(
        mut self,
        actions: impl IntoIterator<Item = UserSubagentAction>,
    ) -> Self {
        self.user_subagent_actions.extend(actions);
        self
    }

    /// Sets the bounded point-in-time snapshot of session workers.
    #[must_use]
    pub fn with_session_workers(
        mut self,
        subagents: impl IntoIterator<Item = SubagentRunPresentation>,
    ) -> Self {
        self.session_workers.clear();
        let mut workers = subagents.into_iter().collect::<Vec<_>>();
        workers.sort_by_key(|worker| worker.status.is_terminal());
        self.omitted_session_workers = workers.len().saturating_sub(MAX_SESSION_WORKER_CONTEXT);
        self.session_workers
            .extend(workers.into_iter().take(MAX_SESSION_WORKER_CONTEXT));
        self
    }

    #[must_use]
    pub fn with_image(mut self, image: RunImage) -> Self {
        self.images.push(image);
        self
    }

    #[must_use]
    pub fn with_images(mut self, images: impl IntoIterator<Item = RunImage>) -> Self {
        self.images.extend(images);
        self
    }

    #[must_use]
    pub fn with_prompt_intent(mut self, intent: PromptIntent) -> Self {
        self.prompt_intent = intent;
        self
    }

    #[must_use]
    pub fn with_task_intent(mut self, intent: TaskIntent) -> Self {
        self.task_intent = intent;
        self
    }

    #[must_use]
    pub fn with_plan_markdown(mut self, markdown: impl Into<String>) -> Self {
        self.plan_markdown = Some(markdown.into());
        self
    }

    #[must_use]
    pub fn with_subagent_role_context(mut self, context: impl Into<String>) -> Self {
        self.subagent_role_context = Some(context.into());
        self
    }

    /// The prompt command id must already be persisted.
    #[must_use]
    pub fn with_prompt_command_id(mut self, command_id: impl Into<String>) -> Self {
        self.prompt_command_id = Some(command_id.into());
        self
    }

    #[must_use]
    pub fn with_submission_key(mut self, key: impl Into<String>) -> Self {
        self.submission_key = Some(key.into());
        self
    }

    #[must_use]
    pub fn ask_mode(visible_text: impl Into<String>) -> Self {
        Self::new(visible_text).with_prompt_intent(PromptIntent::Ask)
    }

    #[must_use]
    pub fn continue_task(visible_text: impl Into<String>) -> Self {
        Self::new(visible_text).with_prompt_intent(PromptIntent::Continue)
    }

    #[must_use]
    pub const fn goal_context(&self) -> Option<&GoalContext> {
        match &self.task_intent {
            TaskIntent::Goal { goal } => Some(goal),
            _ => None,
        }
    }

    #[must_use]
    pub fn accepted_plan_artifact(
        plan_markdown: impl Into<String>,
        context: AcceptedPlanContext,
        artifact: PlanArtifactIdentity,
    ) -> Self {
        Self::plan_implementation_artifact(
            IMPLEMENT_ACCEPTED_PLAN_USER_TURN,
            plan_markdown,
            context,
            artifact,
        )
    }

    #[must_use]
    pub fn plan_implementation_artifact(
        visible_text: impl Into<String>,
        plan_markdown: impl Into<String>,
        context: AcceptedPlanContext,
        artifact: PlanArtifactIdentity,
    ) -> Self {
        Self::new(visible_text)
            .with_task_intent(TaskIntent::PlanImplement { artifact, context })
            .with_plan_markdown(plan_markdown)
    }

    #[must_use]
    pub fn realtime_follow_up(mut self) -> Self {
        self.prompt_intent = PromptIntent::RealtimeFollowUp;
        self
    }
    #[must_use]
    pub fn visible_text(&self) -> &str {
        &self.visible_text
    }

    #[must_use]
    pub fn with_visible_text(mut self, visible_text: impl Into<String>) -> Self {
        self.visible_text = visible_text.into();
        self
    }

    #[must_use]
    pub fn references(&self) -> &[RunReference] {
        &self.references
    }

    #[must_use]
    pub fn skills(&self) -> &[RunSkill] {
        &self.skills
    }

    #[must_use]
    pub fn subagent_mentions(&self) -> &[RunSubagentMention] {
        &self.subagent_mentions
    }

    pub fn selected_mention_ranges(&self) -> impl Iterator<Item = &Range<usize>> {
        self.skills.iter().filter_map(RunSkill::text_range).chain(
            self.subagent_mentions
                .iter()
                .filter_map(RunSubagentMention::text_range),
        )
    }

    #[must_use]
    pub fn subagent_completions(&self) -> &[PromptCommandSubagentCompletion] {
        &self.subagent_completions
    }

    #[must_use]
    pub fn plugin_notices(&self) -> &[PluginNotice] {
        &self.plugin_notices
    }

    #[must_use]
    pub fn user_subagent_actions(&self) -> &[UserSubagentAction] {
        &self.user_subagent_actions
    }

    #[must_use]
    pub fn has_boundary_updates(&self) -> bool {
        !self.subagent_completions.is_empty()
            || !self.plugin_notices.is_empty()
            || !self.user_subagent_actions.is_empty()
    }

    #[must_use]
    pub fn session_workers(&self) -> &[SubagentRunPresentation] {
        &self.session_workers
    }

    #[must_use]
    pub fn omitted_session_workers(&self) -> usize {
        self.omitted_session_workers
    }

    #[must_use]
    pub fn images(&self) -> &[RunImage] {
        &self.images
    }

    #[must_use]
    pub const fn prompt_intent(&self) -> PromptIntent {
        self.prompt_intent
    }

    #[must_use]
    pub const fn task_intent(&self) -> &TaskIntent {
        &self.task_intent
    }

    #[must_use]
    pub(crate) fn subagent_role_context(&self) -> Option<&str> {
        self.subagent_role_context.as_deref()
    }

    #[must_use]
    pub(crate) fn plan_guidance(&self, cwd: &std::path::Path) -> Option<String> {
        crate::plan_guidance::render(&self.task_intent, self.plan_markdown.as_deref(), cwd)
    }

    #[must_use]
    pub(crate) fn plan_stage_status(&self) -> Option<mimir_tools::status_update::StatusSnapshot> {
        crate::plan_guidance::stage_status(&self.task_intent, self.plan_markdown.as_deref())
    }

    #[must_use]
    pub(crate) fn targets_plan(&self, requested_mode: mimir_types::SessionMode) -> bool {
        match &self.task_intent {
            TaskIntent::PlanDraft => true,
            TaskIntent::PlanImplement { .. } | TaskIntent::Goal { .. } => false,
            TaskIntent::Mode { mode } => *mode == mimir_types::SessionMode::Plan,
            TaskIntent::Task => requested_mode == mimir_types::SessionMode::Plan,
        }
    }

    /// Plan mode is marked per turn so that the cached prefix never changes.
    #[must_use]
    pub(crate) fn model_text(&self, plan: bool) -> String {
        if self.visible_text.is_empty() && self.has_boundary_updates() {
            return String::new();
        }
        let mode = if plan { " mode=\"plan\"" } else { "" };
        let text = self.visible_text.trim();
        match self.prompt_intent {
            PromptIntent::RealtimeFollowUp => format!(
                "<issue_update{mode}>\n<real_time_follow_up>\n{text}\n</real_time_follow_up>\n</issue_update>"
            ),
            PromptIntent::Continue => format!("<issue_update{mode}>\n{text}\n</issue_update>"),
            PromptIntent::Fresh | PromptIntent::Ask => {
                format!("<issue_description{mode}>\n{text}\n</issue_description>")
            }
        }
    }

    /// Captures only typed request-local values safe for delegation.
    #[must_use]
    pub fn delegation_context(
        &self,
        parent_mode: mimir_types::SessionMode,
        history: &[mimir_types::Message],
    ) -> DelegationContextSnapshot {
        let issue_updates = authored_issue_updates(history, Some(&self.visible_text));
        let plan_artifact = match &self.task_intent {
            TaskIntent::PlanImplement { artifact, .. } => Some(artifact.clone()),
            _ => None,
        };
        DelegationContextSnapshot {
            current_request: self.visible_text.clone(),
            references: self.references.clone(),
            skills: self.skills.clone(),
            task_intent: self.task_intent.clone(),
            plan_markdown: self.plan_markdown.clone(),
            plan_artifact,
            issue_updates,
            parent_mode,
        }
    }

    #[must_use]
    pub fn with_execution_window(mut self, window: crate::ExecutionWindow) -> Self {
        self.execution_window = Some(window);
        self
    }

    #[must_use]
    pub const fn execution_window(&self) -> Option<&crate::ExecutionWindow> {
        self.execution_window.as_ref()
    }

    #[must_use]
    pub fn prompt_command_id(&self) -> Option<&str> {
        self.prompt_command_id.as_deref()
    }

    #[must_use]
    pub fn submission_key(&self) -> Option<&str> {
        self.submission_key.as_deref()
    }

    #[must_use]
    pub fn prompt_command(
        &self,
        command_id: impl Into<String>,
        status: PromptCommandStatus,
    ) -> SessionPromptCommand {
        SessionPromptCommand {
            command_id: command_id.into(),
            status,
            text: self.visible_text().to_string(),
            references: self
                .references()
                .iter()
                .map(PromptCommandReference::from)
                .collect(),
            skills: self.skills().iter().map(PromptCommandSkill::from).collect(),
            subagents: self
                .subagent_mentions()
                .iter()
                .map(PromptCommandSubagentMention::from)
                .collect(),
            subagent_completions: self.subagent_completions().to_vec(),
            plugin_notices: self.plugin_notices.clone(),
            images: self.images().iter().map(PromptCommandImage::from).collect(),
            prompt_intent: self.prompt_intent(),
            task_intent: self.task_intent().clone(),
            submission_key: self.submission_key.clone(),
        }
    }

    #[must_use]
    pub(crate) fn with_effective_visible_text(mut self, visible_text: String) -> Self {
        self.visible_text = visible_text;
        self
    }
}
impl RunImage {
    #[must_use]
    pub fn new(placeholder: impl Into<String>, source: ImageSource) -> Self {
        Self {
            placeholder: placeholder.into(),
            source,
        }
    }

    #[must_use]
    pub fn local_path(
        placeholder: impl Into<String>,
        path: impl Into<String>,
        detail: Option<ImageDetail>,
    ) -> Self {
        Self::new(placeholder, ImageSource::local_path(path, detail))
    }

    #[must_use]
    pub fn session_artifact(
        placeholder: impl Into<String>,
        path: impl Into<String>,
        detail: Option<ImageDetail>,
    ) -> Self {
        Self::new(placeholder, ImageSource::session_artifact(path, detail))
    }

    #[must_use]
    pub fn placeholder(&self) -> &str {
        &self.placeholder
    }

    #[must_use]
    pub const fn source(&self) -> &ImageSource {
        &self.source
    }
}

impl RunReference {
    #[must_use]
    pub fn new(
        visible_text: impl Into<String>,
        path: impl Into<PathBuf>,
        kind: RunReferenceKind,
    ) -> Self {
        Self {
            visible_text: visible_text.into(),
            path: path.into(),
            kind,
            line_range: None,
        }
    }

    #[must_use]
    pub fn with_line_range(mut self, line_range: LineRange) -> Self {
        self.line_range = Some(line_range);
        self
    }

    #[must_use]
    pub fn visible_text(&self) -> &str {
        &self.visible_text
    }

    #[must_use]
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    #[must_use]
    pub const fn kind(&self) -> RunReferenceKind {
        self.kind
    }

    #[must_use]
    pub const fn line_range(&self) -> Option<LineRange> {
        self.line_range
    }
}

impl RunSkill {
    #[must_use]
    pub fn new(
        visible_text: impl Into<String>,
        name: impl Into<String>,
        path: Option<PathBuf>,
        text_range: Option<Range<usize>>,
    ) -> Self {
        Self {
            visible_text: visible_text.into(),
            name: name.into(),
            path,
            text_range,
        }
    }

    #[must_use]
    pub fn visible_text(&self) -> &str {
        &self.visible_text
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the exact selected `SKILL.md` path for disk skills.
    #[must_use]
    pub fn path(&self) -> Option<&std::path::Path> {
        self.path.as_deref()
    }

    /// Byte range in the visible prompt.
    #[must_use]
    pub fn text_range(&self) -> Option<&Range<usize>> {
        self.text_range.as_ref()
    }
}

impl RunSubagentMention {
    #[must_use]
    pub fn new(
        visible_text: impl Into<String>,
        name: impl Into<String>,
        description: impl Into<String>,
        text_range: Option<Range<usize>>,
    ) -> Self {
        Self {
            visible_text: visible_text.into(),
            name: name.into(),
            description: description.into(),
            text_range,
        }
    }

    #[must_use]
    pub fn visible_text(&self) -> &str {
        &self.visible_text
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub fn description(&self) -> &str {
        &self.description
    }

    /// Byte range in the visible prompt.
    #[must_use]
    pub fn text_range(&self) -> Option<&Range<usize>> {
        self.text_range.as_ref()
    }
}

impl LineRange {
    #[must_use]
    pub fn new(start: usize, end: usize) -> Self {
        let start = start.max(1);
        let end = end.max(start);
        Self { start, end }
    }

    #[must_use]
    pub const fn start(self) -> usize {
        self.start
    }

    #[must_use]
    pub const fn end(self) -> usize {
        self.end
    }
}

impl From<&RunReference> for PromptCommandReference {
    fn from(reference: &RunReference) -> Self {
        Self {
            visible_text: reference.visible_text().to_string(),
            path: reference.path().to_path_buf(),
            kind: PromptCommandReferenceKind::from(reference.kind()),
            line_range: reference.line_range().map(PromptCommandLineRange::from),
        }
    }
}

impl From<RunReferenceKind> for PromptCommandReferenceKind {
    fn from(kind: RunReferenceKind) -> Self {
        match kind {
            RunReferenceKind::File => Self::File,
            RunReferenceKind::Directory => Self::Directory,
        }
    }
}

impl From<LineRange> for PromptCommandLineRange {
    fn from(range: LineRange) -> Self {
        Self {
            start: range.start(),
            end: range.end(),
        }
    }
}

impl From<&RunSkill> for PromptCommandSkill {
    fn from(skill: &RunSkill) -> Self {
        Self {
            visible_text: skill.visible_text().to_string(),
            name: skill.name().to_string(),
            path: skill.path().map(std::path::Path::to_path_buf),
            text_range: skill.text_range().map(|range| PromptCommandTextRange {
                start: range.start,
                end: range.end,
            }),
        }
    }
}

impl From<&RunSubagentMention> for PromptCommandSubagentMention {
    fn from(mention: &RunSubagentMention) -> Self {
        Self {
            visible_text: mention.visible_text().to_string(),
            name: mention.name().to_string(),
            description: mention.description().to_string(),
            text_range: mention.text_range().map(|range| PromptCommandTextRange {
                start: range.start,
                end: range.end,
            }),
        }
    }
}

impl From<&RunImage> for PromptCommandImage {
    fn from(image: &RunImage) -> Self {
        Self {
            placeholder: image.placeholder().to_string(),
            source: image.source().clone(),
        }
    }
}

impl FromStr for LineRange {
    type Err = ParseLineRangeError;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        if value.is_empty() {
            return Err(ParseLineRangeError);
        }

        if let Some((start, end)) = value.split_once('-') {
            let start = start.parse().map_err(|_| ParseLineRangeError)?;
            let end = end.parse().map_err(|_| ParseLineRangeError)?;
            return Ok(Self::new(start, end));
        }

        let line = value.parse().map_err(|_| ParseLineRangeError)?;
        Ok(Self::new(line, line))
    }
}

impl fmt::Display for ParseLineRangeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("invalid line range")
    }
}

impl std::error::Error for ParseLineRangeError {}

pub(crate) fn authored_issue_updates(
    history: &[mimir_types::Message],
    current_request: Option<&str>,
) -> Vec<String> {
    let mut authored = Vec::new();
    for message in history {
        let mimir_types::Message::User(user) = message else {
            continue;
        };
        let is_checkpoint = user
            .details
            .get("history_checkpoint")
            .and_then(serde_json::Value::as_bool)
            == Some(true);
        if is_checkpoint {
            authored.extend(
                user.details
                    .get(crate::history_compression::CHECKPOINT_ISSUE_UPDATES_KEY)
                    .and_then(serde_json::Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(serde_json::Value::as_str)
                    .map(str::to_string),
            );
            continue;
        }
        if user.details.get("checkpoint_artifacts").is_none() {
            let text = message.display_text();
            if !text.trim().is_empty() && current_request != Some(text.as_str()) {
                authored.push(text);
            }
        }
    }
    crate::history_compression::bounded_issue_updates(authored)
}
