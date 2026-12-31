// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_agent::profiles::{
    AgentBackgroundHint, AgentIsolation, AgentMcpScope, AgentProfileCatalog,
    AgentProfileDescriptor, AgentProfileOwner, AgentProfileRequirements, AgentToolFilter,
    PinnedAgentProfile,
};
use mimir_provider::registry::ProviderCredential;
use mimir_tools::PermissionLevel;
use mimir_types::SessionMode;
use std::collections::{BTreeSet, HashMap};
use std::num::NonZeroU64;
use std::path::PathBuf;
use std::sync::Arc;

use crate::{
    agent::{self, tools::tool_view_for_agent},
    llm::connection::{Connection, connection_for_saved_model, selectable_model_rows},
    session::SessionConfig,
};

use super::{
    catalog::NativeProfileDiscovery,
    model::{ModelResolver, ModelTarget},
    runs::{SubagentLaunch, SubagentRequest, SubagentRuns, SubagentType},
};

pub(crate) fn configure(
    runs: &SubagentRuns,
    parent_connection: &Connection,
    builder: &agent::MimirAgentBuilder,
    credentials: &HashMap<String, ProviderCredential>,
    interactive: bool,
) -> Vec<String> {
    runs.set_inherited_reasoning(builder.session().thinking_effort);
    let warnings = configure_catalog(
        runs,
        parent_connection,
        builder.session(),
        credentials,
        builder.mcp_runtime(),
        builder.tool_catalog(),
        &builder.prompt_context_snapshot(),
        interactive,
    );
    let child_builder = builder.clone();
    runs.set_builder(move |request| {
        let builder = child_builder.clone();
        async move {
            builder
                .build_subagent(request)
                .map(Arc::new)
                .map_err(|error| error.to_string())
        }
    });
    warnings
}

/// Keeps the existing child builder.
#[expect(
    clippy::too_many_arguments,
    reason = "the orchestration boundary names each service, policy input, and lifecycle authority explicitly"
)]
pub(crate) fn refresh_catalog(
    runs: &SubagentRuns,
    parent_connection: &Connection,
    session: &SessionConfig,
    credentials: &HashMap<String, ProviderCredential>,
    mcp: crate::mcp::McpRuntime,
    tool_catalog: &mimir_tools::ToolCatalog,
    prompt_context: &mimir_tools::prompt_context::PromptContextSnapshot,

    interactive: bool,
) -> Vec<String> {
    configure_catalog(
        runs,
        parent_connection,
        session,
        credentials,
        mcp,
        tool_catalog,
        prompt_context,
        interactive,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "the orchestration boundary names each service, policy input, and lifecycle authority explicitly"
)]
#[expect(
    clippy::needless_pass_by_value,
    reason = "the admission boundary accepts owned service and publication snapshots that are cloned into independently retained registrations"
)]
fn configure_catalog(
    runs: &SubagentRuns,
    parent_connection: &Connection,
    session: &SessionConfig,
    credentials: &HashMap<String, ProviderCredential>,
    mcp: crate::mcp::McpRuntime,
    tool_catalog: &mimir_tools::ToolCatalog,
    prompt_context: &mimir_tools::prompt_context::PromptContextSnapshot,
    interactive: bool,
) -> Vec<String> {
    let configured_mcp_servers = mcp.configured_names().into_iter().collect::<Vec<_>>();
    let tool_view = tool_view_for_agent(
        tool_catalog,
        false,
        interactive,
        parent_connection.model_supports_image_input(),
        true,
        session.web_tools,
        None,
        true,
    );
    let tool_snapshot = tool_view.snapshot_where(mimir_tools::Tool::is_available);
    let child_tools = tool_snapshot.names();
    let skills = prompt_context.skills().collect::<Vec<_>>();
    let skill_names = skills
        .iter()
        .map(|skill| skill.name().to_string())
        .collect::<Vec<_>>();
    let discovered = NativeProfileDiscovery::discover(
        session,
        &child_tools,
        &skill_names,
        &configured_mcp_servers,
    );
    let catalog = runs.profiles();
    let mut warnings = discovered
        .warnings()
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>();
    if let Err(error) = install_native_profiles(&catalog, &discovered) {
        warnings.push(error);
    }

    let resolver = ModelResolver::from_selectable_rows(
        selectable_model_rows(session, credentials),
        &session.hidden_models,
    );
    let permission_levels = tool_snapshot
        .iter()
        .map(|tool| {
            (
                tool.name().to_string(),
                tool.descriptor().permission_level(),
            )
        })
        .collect::<HashMap<_, _>>();
    let policy = ProfilePolicy {
        installed_tools: child_tools.clone(),
        skill_names: skill_names.into_iter().collect(),
        mcp_servers: configured_mcp_servers.into_iter().collect(),
        project_trusted: session.project_trusted_now(),
        permission_levels,
    };
    warnings.extend(
        project_types(
            &catalog,
            &policy,
            &resolver,
            parent_connection.provider_id(),
        )
        .1,
    );
    let runtime = Arc::new(CatalogRuntime {
        catalog,
        resolver,
        policy,
        skill_paths: skills
            .into_iter()
            .map(|skill| {
                (
                    skill.name().to_string(),
                    skill.source_path().map(PathBuf::from),
                )
            })
            .collect(),
        parent_connection: parent_connection.clone(),
        session: session.clone(),
        credentials: credentials.clone(),
        warnings: warnings.clone(),
    });
    runs.bind_catalog(runtime);
    warnings
}
fn project_types(
    catalog: &AgentProfileCatalog,
    policy: &ProfilePolicy,
    resolver: &ModelResolver,
    parent_provider: &str,
) -> (Vec<SubagentType>, Vec<String>) {
    let mut rows = Vec::new();
    let mut warnings = Vec::new();
    for profile in catalog.snapshot().profiles() {
        let descriptor = profile.descriptor();
        if unavailable_reason(descriptor, policy).is_some() {
            continue;
        }
        let model_resolution = resolver.resolve_for_profile(descriptor, Some(parent_provider));
        let warning = model_resolution.warning.map(|warning| warning.to_string());
        if descriptor.model_class.is_some() && model_resolution.model.is_none() {
            if let Some(warning) = warning {
                warnings.push(warning);
            }
            continue;
        }
        if let Some(warning) = &warning {
            warnings.push(warning.clone());
        }
        rows.push(SubagentType {
            name: descriptor.name.clone(),
            description: descriptor.description.clone(),
            plan_eligible: plan_eligible(profile.owner(), descriptor, policy),
            built_in: profile.owner().is_built_in(),
            source: profile.owner().source().map(str::to_string),
            effective_tools: descriptor
                .tools
                .effective(policy.installed_tools.iter().map(String::as_str)),
            warning,
        });
    }
    (rows, warnings)
}

fn install_native_profiles(
    catalog: &AgentProfileCatalog,
    discovered: &NativeProfileDiscovery,
) -> Result<(), String> {
    let snapshot = catalog.snapshot();
    for (owner, descriptor) in discovered
        .profiles()
        .iter()
        .filter(|(owner, _)| owner.is_built_in())
    {
        let already_installed = snapshot
            .find(&descriptor.name)
            .is_some_and(|profile| profile.owner().is_built_in());
        if !already_installed {
            catalog
                .add(owner.clone(), descriptor.clone())
                .map_err(|error| error.to_string())?;
        }
    }
    catalog
        .replace_file_profiles(
            discovered
                .profiles()
                .iter()
                .filter(|(owner, _)| !owner.is_built_in())
                .cloned()
                .collect(),
        )
        .map(|_| ())
        .map_err(|error| error.to_string())
}

pub(crate) fn guest_profile_descriptor(
    profile: mimir_plugin::GuestAgentProfile,
) -> Result<AgentProfileDescriptor, String> {
    let timeout_seconds = profile
        .timeout_seconds
        .map(|seconds| {
            NonZeroU64::new(seconds)
                .ok_or_else(|| "Agent Profile timeout must be greater than zero".to_string())
        })
        .transpose()?;
    Ok(AgentProfileDescriptor {
        name: profile.name,
        description: profile.description,
        instructions: profile.instructions,
        tools: match profile.allowed_tools {
            Some(allowed) => AgentToolFilter::only(allowed, profile.denied_tools),
            None => AgentToolFilter::all_except(profile.denied_tools),
        },
        mcp_servers: if profile.mcp_servers.is_empty() {
            AgentMcpScope::None
        } else {
            AgentMcpScope::Named(profile.mcp_servers.into_iter().collect())
        },
        model_class: profile.model_class,
        reasoning_level: profile.reasoning_level,
        timeout_seconds,
        skills: profile.skills,
        background: match profile.background {
            mimir_plugin::GuestAgentBackgroundHint::Either => AgentBackgroundHint::Either,
            mimir_plugin::GuestAgentBackgroundHint::PreferForeground => {
                AgentBackgroundHint::PreferForeground
            }
            mimir_plugin::GuestAgentBackgroundHint::PreferBackground => {
                AgentBackgroundHint::PreferBackground
            }
        },
        isolation: match profile.isolation {
            mimir_plugin::GuestAgentIsolation::SharedWorkspace => AgentIsolation::SharedWorkspace,
            mimir_plugin::GuestAgentIsolation::IsolatedWorkspace => {
                AgentIsolation::IsolatedWorkspace
            }
        },
        requirements: AgentProfileRequirements {
            tools: profile.requirements.tools.into_iter().collect(),
            skills: profile.requirements.skills.into_iter().collect(),
            mcp_servers: profile.requirements.mcp_servers.into_iter().collect(),
            trusted_project: profile.requirements.trusted_project,
        },
        role: None,
    })
}

#[derive(Clone)]
struct ProfilePolicy {
    installed_tools: Vec<String>,
    skill_names: BTreeSet<String>,
    mcp_servers: BTreeSet<String>,
    project_trusted: bool,
    permission_levels: HashMap<String, PermissionLevel>,
}

#[expect(
    clippy::too_many_lines,
    reason = "profile availability is an ordered policy decision table with specific diagnostics"
)]
fn unavailable_reason(
    descriptor: &AgentProfileDescriptor,
    policy: &ProfilePolicy,
) -> Option<String> {
    let installed_tools = policy.installed_tools.iter().collect::<BTreeSet<_>>();
    let missing_tools = descriptor
        .requirements
        .tools
        .iter()
        .filter(|name| !installed_tools.contains(name))
        .cloned()
        .collect::<Vec<_>>();
    let missing_skills = descriptor
        .requirements
        .skills
        .difference(&policy.skill_names)
        .cloned()
        .collect::<Vec<_>>();
    let missing_profile_skills = descriptor
        .skills
        .iter()
        .filter(|name| !policy.skill_names.contains(*name))
        .cloned()
        .collect::<Vec<_>>();
    let missing_mcp = descriptor
        .requirements
        .mcp_servers
        .difference(&policy.mcp_servers)
        .cloned()
        .collect::<Vec<_>>();

    let effective_tools = descriptor
        .tools
        .effective(policy.installed_tools.iter().map(String::as_str))
        .into_iter()
        .collect::<BTreeSet<_>>();
    let excluded_required_tools = descriptor
        .requirements
        .tools
        .difference(&effective_tools)
        .cloned()
        .collect::<Vec<_>>();
    let profile_skills = descriptor.skills.iter().cloned().collect::<BTreeSet<_>>();
    let excluded_required_skills = descriptor
        .requirements
        .skills
        .difference(&profile_skills)
        .cloned()
        .collect::<Vec<_>>();
    let excluded_required_mcp = match &descriptor.mcp_servers {
        AgentMcpScope::None => descriptor
            .requirements
            .mcp_servers
            .iter()
            .cloned()
            .collect(),
        AgentMcpScope::All => Vec::new(),
        AgentMcpScope::Named(names) => descriptor
            .requirements
            .mcp_servers
            .difference(names)
            .cloned()
            .collect(),
    };
    if descriptor.requirements.trusted_project && !policy.project_trusted {
        return Some("requires a trusted project".to_string());
    }
    if !missing_tools.is_empty() {
        return Some(format!(
            "missing required tools: {}",
            missing_tools.join(", ")
        ));
    }

    if !excluded_required_tools.is_empty() {
        return Some(format!(
            "required tools excluded by profile: {}",
            excluded_required_tools.join(", ")
        ));
    }
    if !missing_skills.is_empty() {
        return Some(format!(
            "missing required skills: {}",
            missing_skills.join(", ")
        ));
    }

    if !excluded_required_skills.is_empty() {
        return Some(format!(
            "required skills excluded by profile: {}",
            excluded_required_skills.join(", ")
        ));
    }
    if !missing_profile_skills.is_empty() {
        return Some(format!(
            "missing profile skills: {}",
            missing_profile_skills.join(", ")
        ));
    }
    if !missing_mcp.is_empty() {
        return Some(format!(
            "missing required MCP servers: {}",
            missing_mcp.join(", ")
        ));
    }

    if !excluded_required_mcp.is_empty() {
        return Some(format!(
            "required MCP servers excluded by profile: {}",
            excluded_required_mcp.join(", ")
        ));
    }
    if let AgentMcpScope::Named(names) = &descriptor.mcp_servers {
        let missing = names
            .difference(&policy.mcp_servers)
            .cloned()
            .collect::<Vec<_>>();
        if !missing.is_empty() {
            return Some(format!("missing MCP servers: {}", missing.join(", ")));
        }
    }
    if descriptor.isolation == AgentIsolation::IsolatedWorkspace {
        return Some("isolated workspace execution is unavailable".to_string());
    }

    None
}

fn plan_eligible(
    owner: &AgentProfileOwner,
    descriptor: &AgentProfileDescriptor,
    policy: &ProfilePolicy,
) -> bool {
    descriptor
        .tools
        .effective(policy.installed_tools.iter().map(String::as_str))
        .iter()
        .all(|name| {
            policy.permission_levels.get(name).is_some_and(|level| {
                matches!(level, PermissionLevel::None | PermissionLevel::ReadOnly)
            }) || (!owner.is_built_in() && name == crate::mcp::TOOL_NAME)
                || (descriptor.role == Some(mimir_types::SubagentRole::Review)
                    && name == mimir_tools::tool_names::SHELL)
        })
}

/// Tools of unknown level count as able to modify; Plan mode refuses file-writing tools.
fn can_modify_workspace(
    tools: &[String],
    mode: SessionMode,
    levels: &HashMap<String, PermissionLevel>,
) -> bool {
    tools.iter().any(|name| match levels.get(name) {
        Some(PermissionLevel::None | PermissionLevel::ReadOnly) => false,
        Some(PermissionLevel::Write) => mode == SessionMode::Build,
        Some(PermissionLevel::Execute) | None => true,
    })
}

pub(super) struct CatalogRuntime {
    catalog: AgentProfileCatalog,
    resolver: ModelResolver,
    policy: ProfilePolicy,
    skill_paths: HashMap<String, Option<PathBuf>>,
    parent_connection: Connection,
    session: SessionConfig,
    credentials: HashMap<String, ProviderCredential>,
    warnings: Vec<String>,
}

impl CatalogRuntime {
    pub(super) fn types(&self) -> Vec<SubagentType> {
        project_types(
            &self.catalog,
            &self.policy,
            &self.resolver,
            self.parent_connection.provider_id(),
        )
        .0
    }

    pub(super) fn warnings(&self) -> Vec<String> {
        self.warnings.clone()
    }

    fn definition_models(
        &self,
        descriptor: &AgentProfileDescriptor,
    ) -> Result<HashMap<String, Option<ModelTarget>>, String> {
        if descriptor.model_class.is_none() {
            return Ok(HashMap::new());
        }
        let resolution = self
            .resolver
            .resolve_for_profile(descriptor, Some(self.parent_connection.provider_id()));
        let model = resolution.model.ok_or_else(|| {
            format!(
                "Subagent '{}' is unavailable: {}",
                descriptor.name,
                resolution.warning.map_or_else(
                    || "model class is unavailable".to_string(),
                    |warning| warning.to_string(),
                )
            )
        })?;
        Ok(HashMap::from([(descriptor.name.clone(), Some(model))]))
    }

    pub(super) fn resolve(&self, request: SubagentRequest) -> Result<SubagentLaunch, String> {
        let snapshot = self.catalog.snapshot();
        let profile = snapshot.find(&request.agent).ok_or_else(|| {
            let available = snapshot
                .profiles()
                .filter(|profile| unavailable_reason(profile.descriptor(), &self.policy).is_none())
                .map(PinnedAgentProfile::name)
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "Unknown subagent type '{}'. Available definitions: {available}",
                request.agent
            )
        })?;
        if let Some(reason) = unavailable_reason(profile.descriptor(), &self.policy) {
            return Err(format!(
                "Subagent '{}' is unavailable: {reason}",
                profile.name()
            ));
        }
        let descriptor = profile.descriptor();
        let reasoning = descriptor
            .reasoning_level
            .as_deref()
            .map(|value| {
                crate::session::ThinkingEffort::parse(value)
                    .ok_or_else(|| format!("unknown reasoning level `{value}`"))
            })
            .transpose()?;
        let eligible = plan_eligible(profile.owner(), descriptor, &self.policy);
        if request.plan_mode && !eligible {
            return Err(format!(
                "Subagent '{}' is not Plan-eligible and cannot run in Plan Mode",
                descriptor.name
            ));
        }
        let definition_models = self.definition_models(descriptor)?;
        let connection = resolve_connection(
            descriptor,
            &request,
            &self.resolver,
            &definition_models,
            &self.parent_connection,
            &self.session,
            &self.credentials,
        )?;
        let definition_timeout = descriptor.timeout_seconds;
        let preloaded_skills = descriptor
            .skills
            .iter()
            .map(|name| {
                mimir_agent::RunSkill::new(
                    format!("@{name}"),
                    name,
                    self.skill_paths.get(name).cloned().flatten(),
                    None,
                )
            })
            .collect();
        let mode = if request.plan_mode {
            SessionMode::Plan
        } else {
            SessionMode::Build
        };
        let effective_tools = descriptor
            .tools
            .effective(self.policy.installed_tools.iter().map(String::as_str));
        Ok(SubagentLaunch {
            can_modify_workspace: can_modify_workspace(
                &effective_tools,
                mode,
                &self.policy.permission_levels,
            ),
            agent: descriptor.name.clone(),
            role: descriptor.role,
            _profile: Some(profile.clone()),
            attempt: request.attempt.resolve(definition_timeout)?,
            role_context: None,
            working_dir: self.session.cwd.clone(),
            role_prompt: descriptor.instructions.clone(),
            mode,
            plan_eligible: eligible,
            connection,
            effective_tools,
            mcp_servers: descriptor.mcp_servers.clone(),
            preloaded_skills,
            reasoning_level: reasoning
                .or(request.launch_overrides.reasoning_level)
                .map(|effort| effort.as_str().to_string()),
            definition_timeout,
        })
    }
}

fn resolve_connection(
    descriptor: &AgentProfileDescriptor,
    request: &SubagentRequest,
    resolver: &ModelResolver,
    definition_models: &HashMap<String, Option<ModelTarget>>,
    parent: &Connection,
    session: &SessionConfig,
    credentials: &HashMap<String, ProviderCredential>,
) -> Result<Connection, String> {
    let target = if descriptor.model_class.is_some() {
        definition_models.get(&descriptor.name).cloned().flatten()
    } else if let Some(query) = request.launch_overrides.model.as_deref() {
        Some(
            resolver
                .resolve(query, Some(parent.provider_id()))
                .map_err(|error| error.to_string())?,
        )
    } else {
        None
    };
    let Some(target) = target else {
        return Ok(parent.clone());
    };
    connection_for_saved_model(&target.provider_id, &target.model_id, session, credentials)
        .map_err(|error| error.to_string())
}
