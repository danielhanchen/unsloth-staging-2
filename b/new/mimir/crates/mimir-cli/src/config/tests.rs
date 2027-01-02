// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::*;

use super::hooks::project_hooks_path;

use mimir_memory::AGENT_DIR_ENV;
use mimir_tools::web_search::WebSearchProvider;
use std::{fs, sync::Mutex, time::Duration};

static ENV_LOCK: Mutex<()> = Mutex::new(());

struct EnvGuard {
    key: &'static str,
    previous: Option<std::ffi::OsString>,
}

impl EnvGuard {
    fn set(key: &'static str, value: &Path) -> Self {
        let previous = std::env::var_os(key);
        // SAFETY: these tests serialize all reads and writes for this env var.
        unsafe {
            std::env::set_var(key, value);
        }
        Self { key, previous }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        // SAFETY: these tests serialize all reads and writes for this env var.
        unsafe {
            match &self.previous {
                Some(value) => std::env::set_var(self.key, value),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

fn load_trusted_settings_for_test(cwd: &Path) -> (MimirSettings, Vec<String>) {
    ConfigStore::from_env().load_settings_with_project(cwd, true)
}

#[test]
fn configured_hooks_load_global_and_trusted_project_files() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let agent_dir = tempdir.path().join("agent");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(cwd.join(".mimir")).expect("project config dir should be created");
    fs::create_dir_all(&agent_dir).expect("agent config dir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, &agent_dir);
    let store = ConfigStore::from_env();

    fs::write(
        store.hooks_path(),
        r#"{"hooks":{"PreToolUse":[{"name":"global-guard","matcher":"^shell$","command":"echo global"}]}}"#,
    )
    .expect("global hooks should be written");
    fs::write(
        project_hooks_path(&cwd),
        r#"{"hooks":{"PostToolUse":[{"name":"project-audit","command":"echo project"}]}}"#,
    )
    .expect("project hooks should be written");

    let catalog = store.hook_catalog(&cwd, true);
    let hooks = catalog.processes();
    let warnings = catalog.warnings;

    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    assert_eq!(hooks.len(), 2);
    assert_eq!(hooks[0].name(), "global-guard");
    assert_eq!(hooks[1].name(), "project-audit");
}

#[test]
fn configured_hooks_skip_untrusted_project_file() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let agent_dir = tempdir.path().join("agent");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(cwd.join(".mimir")).expect("project config dir should be created");
    fs::create_dir_all(&agent_dir).expect("agent config dir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, &agent_dir);
    fs::write(
        project_hooks_path(&cwd),
        r#"{"hooks":{"PreToolUse":[{"name":"project-guard","command":"echo project"}]}}"#,
    )
    .expect("project hooks should be written");

    let catalog = ConfigStore::from_env().hook_catalog(&cwd, false);
    let hooks = catalog.processes();
    let warnings = catalog.warnings;

    assert!(hooks.is_empty());
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("not trusted"));
}

#[test]
fn project_settings_can_turn_change_approval_on_but_not_off() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let store = ConfigStore::from_agent_dir(tempdir.path().join("agent"));
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(cwd.join(".mimir")).expect("project config dir should be created");
    fs::create_dir_all(store.agent_dir()).expect("agent config dir should be created");
    let project = cwd.join(".mimir/settings.json");
    let approval = |global: bool, project_value: bool| {
        fs::write(
            store.settings_path(),
            serde_json::json!({"runtime": {"approveChanges": global}}).to_string(),
        )
        .unwrap();
        fs::write(
            &project,
            serde_json::json!({"runtime": {"approveChanges": project_value}}).to_string(),
        )
        .unwrap();
        store
            .load_settings_with_project(&cwd, true)
            .0
            .approve_changes
    };
    assert!(!approval(false, false));
    assert!(approval(true, false));
    assert!(approval(false, true));
    assert!(!MimirSettings::default().approve_changes);
}

#[test]
fn missing_settings_and_auth_load_defaults() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    let (settings, setting_warnings) = load_trusted_settings_for_test(&cwd);
    let (auth, auth_warnings) = ConfigStore::from_env().load_auth();

    assert_eq!(settings, MimirSettings::default());
    assert_eq!(settings.web_search_provider, WebSearchProvider::Parallel);
    assert!(setting_warnings.is_empty());
    assert!(auth.is_empty());
    assert!(auth_warnings.is_empty());
}

#[test]
fn models_json_provider_credential_kind_defaults_and_overrides() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    fs::write(
        ConfigStore::from_env().models_path(),
        r#"{"providers":{"api":{"name":"API","baseUrl":"https://example.test/v1","api":"openai-chat-completions","auth":"required","models":{"model-a":{}}},"oauth":{"name":"OAuth","baseUrl":"https://example.test","api":"chatgpt-responses","auth":"required","credential":"oauth","models":{"model-b":{}}}}}"#,
    )
    .expect("models should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(warnings.is_empty());
    assert_eq!(
        settings.custom_providers["api"].credential_kind,
        mimir_provider::registry::CredentialKind::ApiKey
    );
    assert_eq!(
        settings.custom_providers["oauth"].credential_kind,
        mimir_provider::registry::CredentialKind::OAuth
    );
}

#[test]
fn a_host_adds_its_providers_to_the_saved_ones() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    let host = tempdir.path().join("host.json");
    let _host = EnvGuard::set("MIMIR_HOST_CONFIG", &host);
    fs::write(
        ConfigStore::from_env().models_path(),
        r#"{"providers":{"mine":{"baseUrl":"https://example.test/v1","api":"openai-chat-completions","auth":"none","models":{"a":{}}}}}"#,
    )
    .expect("models should be written");

    // Code's host file lends only MCP servers and skills.
    fs::write(&host, r#"{"mcpServers":{},"agentSkillDirectories":[]}"#).unwrap();
    let (settings, warnings) = load_trusted_settings_for_test(&cwd);
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(settings.custom_providers.len(), 1);

    fs::write(
        &host,
        r#"{"mcpServers":{},"agentSkillDirectories":[],"providers":{"studio-connection-one":{"name":"Lab","baseUrl":"http://127.0.0.1:8888/api/coding/connections/one/v1","api":"openai-responses","auth":"none","headers":{"Authorization":"Bearer lent"},"models":{"big":{"name":"Big","input":["text","image"],"limit":{"context":128000},"reasoning":true,"reasoningOptions":[{"type":"effort","values":["low","high"]}]}}}}}"#,
    )
    .unwrap();
    let (settings, warnings) = load_trusted_settings_for_test(&cwd);
    assert!(warnings.is_empty(), "{warnings:?}");
    assert!(settings.custom_providers.contains_key("mine"));
    let lent = &settings.custom_providers["studio-connection-one"];
    assert_eq!(lent.headers[0].value, "Bearer lent");
    let model = &lent.models[0];
    assert_eq!(model.context_window, Some(128_000));
    assert!(model.capabilities.vision && model.capabilities.thinking);
}

#[test]
fn models_json_reasoning_toggle_rejects_unencoded_budget_metadata() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    fs::write(
        ConfigStore::from_env().models_path(),
        r#"{"providers":{"alibaba-cn":{"name":"Alibaba","baseUrl":"https://dashscope.aliyuncs.com/compatible-mode/v1","api":"openai-chat-completions","auth":"required","models":{"qwen3.7-max":{"reasoning":true,"reasoningOptions":[{"type":"toggle"},{"type":"budget_tokens","max":262144}],"toolCall":true,"input":["text"]}}}}}"#,
    )
    .expect("models should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("budget_tokens requires")),
        "{warnings:?}"
    );
    assert!(!settings.custom_providers.contains_key("alibaba-cn"));
}

#[test]
fn models_json_budget_only_reasoning_rejects_unknown_endpoint_encoding() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    fs::write(
        ConfigStore::from_env().models_path(),
        r#"{"providers":{"vllm":{"name":"vLLM","baseUrl":"http://localhost:8111/v1","api":"openai-chat-completions","auth":"none","models":{"qwen3.6-27b-fp8":{"reasoning":true,"reasoningOptions":[{"type":"budget_tokens","max":262144}],"toolCall":true}}}}}"#,
    )
    .expect("models should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("budget_tokens requires")),
        "{warnings:?}"
    );
    assert!(!settings.custom_providers.contains_key("vllm"));
}

#[test]
fn repeated_loads_share_catalog_providers_without_leaking_local_overrides() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    fs::create_dir_all(tempdir.path().join("cache")).expect("cache dir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    let cache = ConfigStore::from_env().models_dev_cache_path();
    fs::write(
        &cache,
        r#"{"providers":{
            "openai":{"id":"openai","name":"OpenAI","env":["OPENAI_API_KEY"],"api":null,"models":{"gpt-5.5":{"name":"GPT 5.5","reasoning":false,"tool_call":true,"modalities":{"input":["text"],"output":["text"]},"limit":{"context":128000,"output":8192}}}},
            "empty":{"id":"empty","name":"Empty","env":[],"api":"https://empty.test/v1","npm":"@ai-sdk/openai-compatible","models":{}}
        },"models":{}}"#,
    )
    .expect("models.dev cache should be written");
    fs::File::options()
        .write(true)
        .open(&cache)
        .and_then(|file| {
            file.set_modified(std::time::SystemTime::now() - std::time::Duration::from_mins(1))
        })
        .expect("cache stamp should settle");
    let context = |settings: &MimirSettings| {
        settings.custom_providers["openai"]
            .model("gpt-5.5")
            .and_then(|model| model.context_window)
    };
    let empty_warning =
        "models.dev cache provider 'empty': models must contain at least one model".to_string();

    fs::write(
        ConfigStore::from_env().models_path(),
        r#"{"providers":{"openai":{"models":{"gpt-5.5":{"limit":{"context":300000}}}}}}"#,
    )
    .expect("models override should be written");
    let (overridden, warnings) = load_trusted_settings_for_test(&cwd);
    assert_eq!(warnings, std::slice::from_ref(&empty_warning));
    assert_eq!(context(&overridden), Some(300_000));

    fs::remove_file(ConfigStore::from_env().models_path()).expect("override should be removed");
    let (catalog_only, warnings) = load_trusted_settings_for_test(&cwd);
    assert_eq!(warnings, [empty_warning]);
    assert_eq!(context(&catalog_only), Some(128_000));
    assert_eq!(context(&overridden), Some(300_000));
}

#[tokio::test]
async fn models_dev_refresh_atomically_replaces_stale_cache() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cache_path = tempdir.path().join("models.dev.catalog.json");
    fs::write(
        &cache_path,
        r#"{"providers":{"openai":{"name":"stale"}},"models":{}}"#,
    )
    .expect("cache should be written");
    let options = super::models_dev::ModelsDevOptions::for_test(cache_path.clone())
        .with_url("https://models.example.test/catalog.json")
        .with_ttl(Duration::ZERO);
    let cancellation = tokio_util::sync::CancellationToken::new();

    let snapshot =
        super::models_dev::refresh_models_dev_catalog_with_fetch(&options, &cancellation, |url| {
            assert_eq!(url, "https://models.example.test/catalog.json");
            async { Ok(r#"{"providers":{"openai":{"name":"fresh"}},"models":{}}"#.to_string()) }
        })
        .await
        .expect("refresh should succeed");

    assert!(snapshot.is_some());
    assert!(fs::read_to_string(&cache_path).unwrap().contains("fresh"));
    assert!(fs::read_dir(tempdir.path()).unwrap().all(|entry| {
        !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with(".tmp")
    }));
}

#[test]
fn failed_atomic_replacement_preserves_existing_cache() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cache_path = tempdir.path().join("models.dev.catalog.json");
    let missing_source = tempdir.path().join("missing.tmp");
    let stale = r#"{"providers":{"openai":{"name":"stale"}},"models":{}}"#;
    fs::write(&cache_path, stale).expect("cache should be written");

    let result = mimir_memory::atomic_file::replace(&missing_source, &cache_path);

    assert!(result.is_err());
    assert_eq!(fs::read_to_string(cache_path).unwrap(), stale);
}

#[tokio::test]
async fn models_dev_refresh_cancels_while_waiting_for_cache_lock() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cache_path = tempdir.path().join("models.dev.catalog.json");
    let lock_path = cache_path.with_extension("json.lock");
    let lock = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(lock_path)
        .expect("lock file should open");
    lock.lock().expect("test should hold cache lock");
    let options =
        super::models_dev::ModelsDevOptions::for_test(cache_path).with_ttl(Duration::ZERO);
    let cancellation = tokio_util::sync::CancellationToken::new();
    let cancellation_trigger = cancellation.clone();
    let cancel_task = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(10)).await;
        cancellation_trigger.cancel();
    });

    let result = super::models_dev::refresh_models_dev_catalog_with_fetch(
        &options,
        &cancellation,
        |_| async { panic!("refresh must not fetch while another process holds the lock") },
    )
    .await;
    cancel_task
        .await
        .expect("cancellation task should complete");

    assert_eq!(result.unwrap_err(), "models.dev refresh cancelled");
}

#[test]
fn malformed_auth_falls_back_and_is_not_rewritten_on_save() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    let path = ConfigStore::from_env().auth_path();
    fs::write(&path, "{bad json").expect("bad auth should be written");

    let (auth, warnings) = ConfigStore::from_env().load_auth();
    let save_error = ConfigStore::from_env()
        .save_provider_api_key("openrouter", "sk-test")
        .unwrap_err();

    assert!(auth.is_empty());
    assert_eq!(warnings.len(), 1);
    assert!(save_error.to_string().contains("failed to parse"));
    assert_eq!(fs::read_to_string(path).unwrap(), "{bad json");
}

#[test]
fn malformed_auth_provider_entry_warns_without_hiding_valid_keys() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    fs::write(
        ConfigStore::from_env().auth_path(),
        r#"{"openrouter":{"type":"api_key","key":"sk-test"},"broken":{"type":"api_key","key":7}}"#,
    )
    .expect("auth should be written");

    let (auth, warnings) = ConfigStore::from_env().load_auth();

    assert!(matches!(
        auth.get("openrouter"),
        Some(ProviderCredential::ApiKey(key)) if key.key() == "sk-test"
    ));
    assert!(!auth.contains_key("broken"));

    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("broken"));
    assert!(warnings[0].contains("invalid"));
}

#[test]
fn auth_key_persists_and_loads() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    ConfigStore::from_env()
        .save_provider_api_key("openrouter", "sk-test")
        .expect("auth should save");
    let (auth, warnings) = ConfigStore::from_env().load_auth();

    assert!(warnings.is_empty());
    assert!(matches!(
        auth.get("openrouter"),
        Some(ProviderCredential::ApiKey(key)) if key.key() == "sk-test"
    ));
}

#[test]
fn oauth_auth_persists_and_loads() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    ConfigStore::from_env()
        .save_provider_credential(
            "chatgpt",
            &ProviderCredential::oauth(
                "access-token",
                "refresh-token",
                1_800_000_000_000,
                Some("account-123".to_string()),
            ),
        )
        .expect("auth should save");

    let (auth, warnings) = ConfigStore::from_env().load_auth();

    assert!(warnings.is_empty());
    assert!(matches!(
        auth.get("chatgpt"),
        Some(ProviderCredential::OAuth(credential))
            if credential.access() == "access-token"
                && credential.refresh() == "refresh-token"
                && credential.expires() == 1_800_000_000_000
                && credential.account_id() == Some("account-123")
    ));
}

#[test]
fn auth_and_default_helpers_update_files() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    let provider_id = "ollama";
    ConfigStore::from_env()
        .save_provider_api_key(provider_id, "sk-test")
        .expect("auth should save");
    ConfigStore::from_env()
        .save_global_default_model(provider_id, "model-a")
        .expect("default should save");

    ConfigStore::from_env()
        .remove_provider_api_key(provider_id)
        .expect("auth should remove");
    ConfigStore::from_env()
        .clear_global_default_model()
        .expect("default should clear");

    let (settings, setting_warnings) = load_trusted_settings_for_test(&cwd);
    let (auth, auth_warnings) = ConfigStore::from_env().load_auth();
    assert!(setting_warnings.is_empty());
    assert!(auth_warnings.is_empty());
    assert!(!auth.contains_key(provider_id));
    assert_eq!(settings.default_provider, None);
    assert_eq!(settings.default_model, None);
}

#[test]
fn save_custom_provider_writes_models_without_api_key() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    fs::write(
        ConfigStore::from_env().models_path(),
        r#"{"providers":{"custom-local":{"apiKey":"old-key"}}}"#,
    )
    .expect("old models should be written");

    ConfigStore::from_env()
        .save_custom_provider(
            "custom-local",
            "Local",
            "http://localhost:11434/v1",
            AuthRequirement::Required,
            Some("model-a"),
            &[mimir_provider::DiscoveredModel {
                id: "model-a".into(),
                metadata: mimir_provider::DiscoveredModelMetadata::default(),
            }],
        )
        .expect("custom provider should save");
    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(warnings.is_empty());
    let provider = settings.custom_providers.get("custom-local").unwrap();
    assert_eq!(provider.name, "Local");
    assert_eq!(provider.models[0].id, "model-a");
    assert!(
        !fs::read_to_string(ConfigStore::from_env().models_path())
            .unwrap()
            .contains("apiKey")
    );
}

#[test]
fn canonical_portable_metadata_matches_unique_suffix_and_filters_non_chat_models() {
    let models = serde_json::json!({
        "deepseek/deepseek-v4-pro": {
            "name": "DeepSeek V4 Pro",
            "reasoning": true,
            "tool_call": true,
            "modalities": { "input": ["text"], "output": ["text"] },
            "limit": { "context": 1_000_000, "output": 384_000 }
        },
        "acme/embed": {
            "name": "Embed",
            "tool_call": false,
            "modalities": { "input": ["text"], "output": ["embedding"] }
        }
    });
    let models = super::provider_models::CanonicalModels::new(
        models.as_object().expect("fixture must be an object"),
    );

    let model = models
        .model("deepseek-v4-pro")
        .expect("unique suffix should match");

    assert_eq!(model.id, "deepseek-v4-pro");
    assert_eq!(model.name.as_deref(), Some("DeepSeek V4 Pro"));
    assert_eq!(model.context_window, Some(1_000_000));
    assert_eq!(model.max_output_tokens, Some(384_000));
    assert!(model.capabilities.thinking);
    assert!(model.capabilities.tool_use);
    assert!(model.thinking_level_map.is_none());
    assert!(!model.thinking_toggle);
    for id in [
        "dashscope/deepseek-v4-pro",
        "proxy/deepseek/deepseek-v4-pro",
        "dashscope/DeepSeek-V4-Pro",
    ] {
        let matched = models
            .model(id)
            .expect("unique model name should match through proxy namespaces");
        assert_eq!(matched.id, id, "preserve the proxy's API model ID");
        assert_eq!(matched.context_window, model.context_window);
        assert_eq!(matched.capabilities, model.capabilities);
        assert!(matched.thinking_level_map.is_none());
    }
    for id in [
        "dashscope/deepseek-v4-flash",
        "dashscope/deepseek-v4-pro:free",
        "dashscope/",
    ] {
        assert!(models.model(id).is_none());
    }
    assert!(
        models.model("embed").is_none(),
        "non-text/tool models must not be materialized"
    );

    let ambiguous = serde_json::json!({
        "one/shared": {
            "tool_call": true,
            "modalities": { "output": ["text"] }
        },
        "two/shared": {
            "tool_call": true,
            "modalities": { "output": ["text"] }
        }
    });
    let ambiguous = super::provider_models::CanonicalModels::new(ambiguous.as_object().unwrap());
    assert!(ambiguous.model("proxy/shared").is_none());
    assert!(
        ambiguous.model("one/shared").is_some(),
        "exact identity takes precedence over ambiguous names"
    );
    assert!(ambiguous.model("shared").is_none());
}

#[test]
fn malformed_settings_and_auth_are_not_rewritten_by_new_mutators() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    fs::write(ConfigStore::from_env().settings_path(), "{bad settings")
        .expect("bad settings should be written");
    fs::write(ConfigStore::from_env().auth_path(), "{bad auth")
        .expect("bad auth should be written");

    assert!(
        ConfigStore::from_env()
            .clear_global_default_model()
            .is_err()
    );
    assert!(
        ConfigStore::from_env()
            .toggle_hidden_model("openrouter", "anthropic/claude-sonnet-4.5")
            .is_err()
    );
    assert!(
        ConfigStore::from_env()
            .remove_provider_api_key("openrouter")
            .is_err()
    );

    assert_eq!(
        fs::read_to_string(ConfigStore::from_env().settings_path()).unwrap(),
        "{bad settings"
    );
    assert_eq!(
        fs::read_to_string(ConfigStore::from_env().auth_path()).unwrap(),
        "{bad auth"
    );
}

#[cfg(unix)]
#[test]
fn auth_file_is_user_only_on_unix() {
    use std::os::unix::fs::PermissionsExt;

    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    ConfigStore::from_env()
        .save_provider_api_key("openrouter", "sk-test")
        .expect("auth should save");

    let mode = fs::metadata(ConfigStore::from_env().auth_path())
        .expect("auth metadata should load")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600);
}
