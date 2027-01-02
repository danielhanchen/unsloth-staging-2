// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::*;
use crate::{llm::connection::connection_for_saved_model, session::SessionConfig};
use mimir_provider::registry::{
    ApiFormat, AuthRequirement, CredentialKind, ModelSpec, ProviderCredential, ProviderSpec,
};

fn test_connection() -> Connection {
    let provider_id = "subagent-lifecycle-test";
    let model_id = "test-model";
    let provider = ProviderSpec {
        id: provider_id.to_string(),
        name: "Subagent lifecycle test".to_string(),
        base_url: "http://127.0.0.1".to_string(),
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::None,
        env_keys: Vec::new(),
        headers: Vec::new(),
        cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
        cache_hints_configured: false,
        default_model: model_id.to_string(),
        models: vec![ModelSpec::new(model_id)].into(),
    };
    let mut session = SessionConfig::with_id(".", "subagent-lifecycle-test");
    session
        .custom_providers
        .insert(provider_id.to_string(), provider);
    connection_for_saved_model(
        provider_id,
        model_id,
        &session,
        &HashMap::<String, ProviderCredential>::new(),
    )
    .expect("test connection should resolve")
}

pub(super) fn launch(description: &str, background: bool, timeout_seconds: u32) -> SubagentLaunch {
    SubagentLaunch {
        agent: "general-purpose".to_string(),
        role: None,
        _profile: None,
        attempt: SubagentAttemptInput {
            brief: mimir_types::SubagentBrief {
                objective: format!("Complete {description}"),
                scope: None,
                known_findings: Vec::new(),
                constraints: Vec::new(),
                acceptance_criteria: Vec::new(),
                verification: Vec::new(),
            },
            parent_context: mimir_agent::DelegationContextSnapshot {
                current_request: format!("Complete {description}"),
                references: Vec::new(),
                skills: Vec::new(),
                task_intent: TaskIntent::Task,
                plan_markdown: None,
                plan_artifact: None,
                issue_updates: Vec::new(),
                parent_mode: SessionMode::Build,
            },
            description: description.to_string(),

            operation: DelegationOperation::Launch,
            relations: DelegationRelations::default(),
            handoff: None,
            execution_window: resolve_execution_window(
                NonZeroU64::new(u64::from(timeout_seconds)),
                None,
            )
            .expect("test execution window should resolve"),
            run_in_background: background,
            parent_invocation_id: None,
        },

        role_context: None,
        working_dir: std::env::current_dir().expect("test working directory"),
        role_prompt: "Return the requested test result.".to_string(),
        mode: SessionMode::Build,
        plan_eligible: false,
        connection: test_connection(),
        effective_tools: Vec::new(),
        can_modify_workspace: false,
        mcp_servers: mimir_agent::profiles::AgentMcpScope::None,
        preloaded_skills: Vec::new(),
        reasoning_level: None,
        definition_timeout: NonZeroU64::new(u64::from(timeout_seconds)),
    }
}
