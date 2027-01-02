// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::HashMap,
    future::Future,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use mimir_provider::{
    Provider, ProviderCacheHintPolicy, ProviderCapabilities,
    registry::{
        ApiFormat, AuthRequirement, AuthStore, CredentialKind, ModelSpec, ProviderCredential,
        ProviderRegistry, ProviderSpec, ReasoningEffort, ThinkingLevelMap,
    },
};

use crate::{NormalizationRule, RecordingServer, ReplayServer, TransportOptions};

#[derive(Clone, Copy)]
pub struct ScenarioModel {
    pub provider: &'static str,
    pub model: &'static str,
    pub fixture_dir: &'static str,
    pub upstream: &'static str,
    pub context_window: u64,
    pub reasoning: ReasoningEffort,
}

pub const LUNA: ScenarioModel = ScenarioModel {
    provider: "chatgpt",
    model: "gpt-6-luna",
    fixture_dir: "gpt-6-luna-high",
    upstream: "https://chatgpt.com/backend-api",
    context_window: 272_000,
    reasoning: ReasoningEffort::High,
};
pub const GLM: ScenarioModel = ScenarioModel {
    provider: "ollama-cloud",
    model: "glm-5.3-flash",
    fixture_dir: "ollama-cloud-glm-5.3-flash-high",
    upstream: "https://ollama.com/v1",
    context_window: 372_000,
    reasoning: ReasoningEffort::High,
};
pub const DEEPSEEK: ScenarioModel = ScenarioModel {
    provider: "ollama-cloud",
    model: "deepseek-v4.1-flash",
    fixture_dir: "ollama-cloud-deepseek-v4.1-flash-high",
    upstream: "https://ollama.com/v1",
    context_window: 1_048_576,
    reasoning: ReasoningEffort::High,
};

fn ollama_spec(endpoint: &str, scenario: ScenarioModel) -> ProviderSpec {
    let mut model = ModelSpec::new(scenario.model);
    model.context_window = Some(scenario.context_window);
    model.max_output_tokens = Some(131_072);
    model.capabilities = ProviderCapabilities {
        streaming: true,
        tool_use: true,
        vision: true,
        thinking: true,
        system_prompt: true,
        caching: false,
    };
    model.thinking_level_map = Some(ThinkingLevelMap::from_effort_values([
        "low", "medium", "high", "max",
    ]));
    ProviderSpec {
        id: scenario.provider.to_string(),
        name: "Ollama Cloud".to_string(),
        base_url: endpoint.to_string(),
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        env_keys: vec!["OLLAMA_API_KEY".to_string()],
        headers: Vec::new(),
        cache_hints: ProviderCacheHintPolicy::disabled(),
        cache_hints_configured: false,
        default_model: scenario.model.to_string(),
        models: vec![model].into(),
    }
}

/// # Panics
///
/// Panics on missing/invalid capture credentials or invalid pinned model metadata.
#[must_use]
pub fn provider(endpoint: &str, record: bool, scenario: ScenarioModel) -> Arc<dyn Provider> {
    let credentials: HashMap<String, ProviderCredential> = if record {
        let path = std::env::var_os("MIMIR_RECORD_AUTH_FILE")
            .expect("record mode requires an explicit read-only auth.json path");
        serde_json::from_slice(&std::fs::read(path).expect("read capture credentials"))
            .expect("parse capture credentials")
    } else {
        let credential = if scenario.provider == "chatgpt" {
            ProviderCredential::oauth(
                "replay-access-token",
                "replay-refresh-token",
                u64::MAX,
                Some("replay-account".to_string()),
            )
        } else {
            ProviderCredential::api_key("replay-api-key")
        };
        HashMap::from([(scenario.provider.to_string(), credential)])
    };
    let spec = if scenario.provider == "chatgpt" {
        let mut spec = ProviderRegistry::builtin()
            .provider(scenario.provider)
            .expect("built-in ChatGPT provider")
            .clone();
        spec.base_url = endpoint.to_string();
        spec
    } else {
        ollama_spec(endpoint, scenario)
    };
    let registry = ProviderRegistry::with_configured([spec]);
    let resolved = registry
        .resolve_model(
            scenario.provider,
            scenario.model,
            &AuthStore::with_credentials(&credentials),
        )
        .expect("resolve pinned native provider");
    assert_eq!(resolved.context_window(), Some(scenario.context_window));
    Arc::from(ProviderRegistry::build_provider(&resolved))
}

/// Assert on results after this returns, so failing live runs still leave a candidate.
///
/// # Panics
///
/// Panics on invalid mode, missing fixture, reused candidate path, timeout, or any transport mismatch, extra request, or unconsumed interaction.
pub async fn run<T, F, Fut>(
    model: ScenarioModel,
    name: &str,
    fixture_root: &Path,
    mut options: TransportOptions,
    exercise: F,
) -> T
where
    F: FnOnce(String, bool) -> Fut,
    Fut: Future<Output = T>,
{
    // Timings and host details vary per run.
    options.normalization_rules.extend([
        NormalizationRule::replace(
            "shell-process-duration",
            r"process_duration_ms: \d+",
            "process_duration_ms: <ms>",
        ),
        NormalizationRule::replace(
            "shell-metadata-duration",
            r#"(duration_ms\\*":)\d+"#,
            "$1<ms>",
        ),
        NormalizationRule::replace(
            "listing-total",
            r"total \d+(\\+n[-dlcbps][rwxsStT-]{9})",
            "total <blocks>$1",
        ),
        NormalizationRule::replace(
            "listing-entry",
            r"([-dlcbps])[rwxsStT-]{9}[.+@]? +\d+ +\S+ +\S+ +[\d,]+ +[A-Z][a-z]{2} +\d{1,2} +(?:\d{2}:\d{2}|\d{4}) ",
            "$1<entry> ",
        ),
        NormalizationRule::replace(
            "traceback-markers",
            r"\\+n *[~^][~^ ]*(\\+n)",
            "$1",
        ),
        NormalizationRule::replace(
            "unittest-duration",
            r"Ran (\d+) tests? in \d+\.\d+s",
            "Ran $1 tests in <seconds>s",
        ),
    ]);
    let mode = std::env::var("MIMIR_RECORD_MODE").unwrap_or_else(|_| "replay".to_string());
    match mode.as_str() {
        "record" => {
            let candidate = PathBuf::from(
                std::env::var_os("MIMIR_RECORD_CANDIDATE")
                    .expect("record mode requires an explicit candidate destination"),
            );
            assert!(
                !candidate.exists(),
                "preserve existing candidates; choose a new path"
            );
            let recorder = RecordingServer::start(model.upstream, &candidate, options)
                .await
                .expect("start recorder");
            let result = tokio::time::timeout(
                Duration::from_secs(300),
                exercise(recorder.endpoint(), true),
            )
            .await;
            recorder.finish().await.expect("finalize recording");
            result.expect("bounded live run")
        }
        "replay" => {
            let cassette = std::env::var_os("MIMIR_REPLAY_CASSETTE").map_or_else(
                || {
                    fixture_root
                        .join(model.fixture_dir)
                        .join(format!("{name}.json"))
                },
                PathBuf::from,
            );
            assert!(
                cassette.is_file(),
                "missing required VCR fixture: {}",
                cassette.display()
            );
            let replay = ReplayServer::start(&cassette, options)
                .await
                .expect("start offline replay");
            let result =
                tokio::time::timeout(Duration::from_secs(30), exercise(replay.endpoint(), false))
                    .await;
            replay.finish().await.expect("strict replay verification");
            result.expect("bounded offline replay")
        }
        _ => panic!("MIMIR_RECORD_MODE must be record or replay"),
    }
}
