// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod bootstrap;
pub(crate) use bootstrap::Bootstrap;
use mimir_provider::{
    CompletionRequest, CompletionStream,
    catalog::{InvocationContext, ModelDescriptor, ProviderFactory},
    registry::{
        ApiFormat, AuthRequirement, CredentialKind, ModelSpec, ProviderSpec, ThinkingLevelMap,
    },
};
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::Duration,
};

pub(crate) const PROVIDER: &str = "studio-local";
const TIMEOUT: Duration = Duration::from_secs(15);
const LOADING_POLL: Duration = Duration::from_millis(500);
/// Studio can be too busy with a large load to answer every question about it.
const LOST_ANSWERS: u32 = 4;

#[derive(Clone)]
pub(crate) struct StudioLocal(Arc<Inner>);
struct Inner {
    origin: String,
    key: String,
    incarnation: String,
    client: reqwest::Client,
    operations: Mutex<HashMap<String, Protection>>,
    /// Thinking controls the catalog has declared per model, the only ones native transport may use.
    /// Loading a model can change them, and another chat may still hold the earlier ones.
    thinking: Mutex<HashMap<String, Vec<NativeThinking>>>,
}

#[derive(Default, PartialEq)]
struct NativeThinking {
    toggle: bool,
    levels: Option<ThinkingLevelMap>,
    preserve: Option<bool>,
}

impl NativeThinking {
    fn of(model: &ModelSpec) -> Self {
        Self {
            toggle: model.thinking_toggle,
            levels: model.thinking_level_map.clone(),
            preserve: model.preserve_thinking_default,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StudioError {
    /// Another Studio workload holds the model runtime; the same request can succeed later.
    pub(crate) busy: bool,
    pub(crate) message: String,
}
impl From<String> for StudioError {
    fn from(message: String) -> Self {
        Self {
            busy: false,
            message,
        }
    }
}
impl From<&str> for StudioError {
    fn from(message: &str) -> Self {
        message.to_string().into()
    }
}
impl std::fmt::Debug for StudioLocal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StudioLocal").finish_non_exhaustive()
    }
}
#[derive(Clone, Debug)]
pub(crate) struct Protection {
    pub(crate) operation_id: String,
    pub(crate) model_id: String,
    pub(crate) api_model: String,
    pub(crate) protected: bool,
    pub(crate) request_id: String,
    inferences: Arc<Mutex<Inferences>>,
}
#[derive(Default)]
struct Inferences {
    accepting: bool,
    starting: usize,
    transports: Vec<(
        tokio_util::sync::CancellationToken,
        mimir_provider::CompletionSettlement,
    )>,
}
impl std::fmt::Debug for Inferences {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Inferences")
            .field("accepting", &self.accepting)
            .field("starting", &self.starting)
            .field("transports", &self.transports.len())
            .finish()
    }
}
struct InferenceStart(Arc<Mutex<Inferences>>);
impl Drop for InferenceStart {
    fn drop(&mut self) {
        self.0.lock().expect("Studio inferences poisoned").starting -= 1;
    }
}
#[derive(Deserialize)]
struct Catalog {
    id: String,
    name: String,
    models: Vec<CatalogModel>,
}
#[derive(Deserialize)]
struct CatalogModel {
    id: String,
    name: String,
    api_model: String,
    reasoning: CatalogReasoning,
    supports_vision: bool,
    context_length: Option<std::num::NonZeroU64>,
}
#[derive(Deserialize)]
struct CatalogReasoning {
    thinking: bool,
    toggle: bool,
    levels: Vec<String>,
    preserve: Option<bool>,
}
#[derive(Deserialize)]
struct Acquired {
    token: String,
    model_id: String,
    api_model: String,
}
#[derive(Deserialize)]
struct Inspected {
    state: String,
    model_id: Option<String>,
    api_model: Option<String>,
}

impl StudioLocal {
    pub(crate) fn new(origin: &str, key: String, incarnation: String) -> Result<Self, String> {
        let url = url::Url::parse(origin).map_err(|_| "Studio local origin is invalid.")?;
        let loopback = match url.host() {
            Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
            Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
            _ => false,
        };
        if !loopback
            || url.scheme() != "http"
            || url.port_or_known_default().is_none_or(|port| port == 0)
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
            || url.path() != "/"
            || key.trim().is_empty()
            || uuid::Uuid::parse_str(&incarnation).is_err()
        {
            return Err(
                "Studio local needs a loopback HTTP address, a key and a valid instance ID.".into(),
            );
        }
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(TIMEOUT)
            .build()
            .map_err(|_| "Studio local HTTP setup failed.")?;
        Ok(Self(Arc::new(Inner {
            origin: origin.trim_end_matches('/').into(),
            key,
            incarnation,
            client,
            operations: Mutex::new(HashMap::new()),
            thinking: Mutex::new(HashMap::new()),
        })))
    }
    pub(crate) async fn catalog(&self) -> Result<ProviderSpec, String> {
        let response = self
            .0
            .client
            .get(format!("{}/api/coding/local-models/catalog", self.0.origin))
            .bearer_auth(&self.0.key)
            .send()
            .await
            .map_err(|_| "Studio local catalog is unavailable.")?;
        if !response.status().is_success() {
            return Err(failure(response).await.message);
        }
        let catalog: Catalog = response
            .json()
            .await
            .map_err(|_| "Studio local catalog is invalid.")?;
        if catalog.id != PROVIDER || catalog.name != "Studio local" {
            return Err("Studio local catalog identity is invalid.".into());
        }
        let models = native_models(catalog.models)?;
        let mut thinking = self.0.thinking.lock().expect("Studio thinking poisoned");
        for model in &models {
            let controls = NativeThinking::of(model);
            let declared = thinking.entry(model.id.clone()).or_default();
            if !declared.contains(&controls) {
                declared.push(controls);
            }
        }
        drop(thinking);
        Ok(ProviderSpec {
            id: PROVIDER.into(),
            name: "Studio local".into(),
            base_url: format!("{}/v1", self.0.origin),
            api_format: ApiFormat::OpenAiChatCompletions,
            credential_kind: CredentialKind::ApiKey,
            auth: AuthRequirement::Required,
            env_keys: Vec::new(),
            headers: Vec::new(),
            cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
            cache_hints_configured: false,
            default_model: models
                .first()
                .map_or_else(String::new, |model| model.id.clone()),
            models: models.into(),
        })
    }
    pub(crate) fn authenticate_native(
        &self,
        provider: &ProviderSpec,
        auth: &mut mimir_provider::registry::AuthStore,
    ) -> Result<(), String> {
        let thinking = self.0.thinking.lock().expect("Studio thinking poisoned");
        if provider.base_url != format!("{}/v1", self.0.origin)
            || provider.api_format != ApiFormat::OpenAiChatCompletions
            || provider.auth != AuthRequirement::Required
            || !provider.headers.is_empty()
            || provider.models.iter().any(|model| {
                let controls = NativeThinking::of(model);
                model.api_format.is_some()
                    || !model.headers.is_empty()
                    || model.body_params.iter().any(|(key, value)| {
                        key != "preserve_thinking"
                            || !value.is_boolean()
                            || controls.preserve.is_none()
                    })
                    // Only the thinking controls Studio's catalog declared for this model.
                    || thinking.get(&model.id).map_or(
                        controls != NativeThinking::default(),
                        |declared| !declared.contains(&controls),
                    )
            })
        {
            return Err(
                "Studio local model settings cannot be changed in Mimir's model configuration."
                    .into(),
            );
        }
        auth.insert_provider_key(PROVIDER, self.0.key.clone());
        Ok(())
    }
    pub(crate) fn protection(&self, conversation: &str) -> Option<Protection> {
        self.0
            .operations
            .lock()
            .expect("Studio operations poisoned")
            .get(conversation)
            .cloned()
    }
    async fn post(
        &self,
        endpoint: &str,
        body: serde_json::Value,
    ) -> Result<reqwest::Response, StudioError> {
        let response = self
            .0
            .client
            .post(format!(
                "{}/api/coding/local-models/{endpoint}",
                self.0.origin
            ))
            .bearer_auth(&self.0.key)
            .json(&body)
            .send()
            .await
            .map_err(|_| "Studio did not respond. Try again.")?;
        if !response.status().is_success() {
            return Err(failure(response).await);
        }
        Ok(response)
    }
    fn operation_body(&self, operation: &Protection) -> serde_json::Value {
        json!({"incarnation": self.0.incarnation, "operation_id": operation.operation_id})
    }
    async fn inspect(&self, operation: &Protection) -> Result<Inspected, String> {
        self.post("inspect", self.operation_body(operation))
            .await
            .map_err(|error| error.message)?
            .json()
            .await
            .map_err(|_| "Studio did not respond. Try again.".into())
    }
    fn exact(operation: &Protection, inspection: &Inspected) -> bool {
        inspection.model_id.as_deref() == Some(&operation.model_id)
            && inspection.api_model.as_deref() == Some(&operation.api_model)
    }
    /// Waits as long as Studio says that the model is loading; the caller sets the limit.
    /// Dropping this keeps the operation, so `release` can still let go of it.
    pub(crate) async fn acquire(
        &self,
        conversation: &str,
        request: &str,
        model: &str,
        api_model: &str,
    ) -> Result<(), StudioError> {
        let operation = Protection {
            operation_id: uuid::Uuid::new_v4().to_string(),
            model_id: model.into(),
            api_model: api_model.into(),
            protected: false,
            request_id: request.into(),
            inferences: Arc::new(Mutex::new(Inferences::default())),
        };
        {
            let mut operations = self
                .0
                .operations
                .lock()
                .expect("Studio operations poisoned");
            if operations.contains_key(conversation) {
                return Err(
                    "The local model is still being released. Try again in a moment.".into(),
                );
            }
            operations.insert(conversation.into(), operation.clone());
        }
        let body = json!({"incarnation": self.0.incarnation, "operation_id": operation.operation_id, "conversation_id": conversation, "request_id": request, "model_id": model, "api_model": api_model});
        let refused = match self.post("acquire", body.clone()).await {
            Ok(response) => match response.json::<Acquired>().await {
                Ok(acquired)
                    if acquired.token == operation.operation_id
                        && acquired.model_id == model
                        && acquired.api_model == api_model =>
                {
                    self.mark_protected(conversation);
                    return Ok(());
                }
                _ => "Studio local admission identity is invalid.".into(),
            },
            Err(error) => error,
        };
        // Never interpret a lost reply as non-admission. Reconcile this exact UUID.
        let (mut lost, mut waited) = (0, false);
        loop {
            let inspected = match self.inspect(&operation).await {
                Ok(inspected) => inspected,
                Err(_) if lost < LOST_ANSWERS => {
                    lost += 1;
                    tokio::time::sleep(LOADING_POLL).await;
                    continue;
                }
                Err(error) => return Err(error.into()),
            };
            lost = 0;
            match inspected.state.as_str() {
                "protected" if Self::exact(&operation, &inspected) => {
                    self.mark_protected(conversation);
                    return Ok(());
                }
                "released" | "failed" => {
                    self.0
                        .operations
                        .lock()
                        .expect("Studio operations poisoned")
                        .remove(conversation);
                    if waited && inspected.state == "failed" {
                        // The first reply was lost, and Studio repeats why this exact load failed.
                        return Err(self.post("acquire", body).await.err().unwrap_or(refused));
                    }
                    return Err(refused);
                }
                // Missing is not a terminal tombstone: an in-flight acquire may arrive later.
                "pending" => {
                    waited = true;
                    tokio::time::sleep(LOADING_POLL).await;
                }
                _ => return Err(refused),
            }
        }
    }
    fn mark_protected(&self, conversation: &str) {
        if let Some(operation) = self
            .0
            .operations
            .lock()
            .expect("Studio operations poisoned")
            .get_mut(conversation)
        {
            operation.protected = true;
            operation
                .inferences
                .lock()
                .expect("Studio inferences poisoned")
                .accepting = true;
        }
    }
    pub(crate) fn close_inference_admission(&self, conversation: &str) {
        if let Some(operation) = self.protection(conversation) {
            let mut inferences = operation
                .inferences
                .lock()
                .expect("Studio inferences poisoned");
            inferences.accepting = false;
            for (cancel, _) in &inferences.transports {
                cancel.cancel();
            }
        }
    }
    async fn settle_inferences(&self, operation: &Protection) -> Result<(), String> {
        let settle = async {
            loop {
                let ready = operation
                    .inferences
                    .lock()
                    .expect("Studio inferences poisoned")
                    .starting
                    == 0;
                if ready {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            let transports = operation
                .inferences
                .lock()
                .expect("Studio inferences poisoned")
                .transports
                .clone();
            for (cancel, _) in &transports {
                cancel.cancel();
            }
            futures::future::join_all(
                transports
                    .into_iter()
                    .map(|(_, settlement)| settlement.wait()),
            )
            .await;
        };
        tokio::time::timeout(Duration::from_secs(5), settle)
            .await
            .map_err(|_| {
                "The model response did not stop in time, so the local model is still in use. Try again in a moment.".into()
            })
    }
    pub(crate) async fn release(&self, conversation: &str) -> Result<(), String> {
        let Some(operation) = self.protection(conversation) else {
            return Ok(());
        };
        self.close_inference_admission(conversation);
        self.settle_inferences(&operation).await?;
        // Studio release tombstones unknown UUIDs, fencing a delayed acquire; always use this retained operation.
        match self.post("release", self.operation_body(&operation)).await {
            Ok(_) => {}
            Err(_) => {
                if self.inspect(&operation).await?.state != "released" {
                    return Err("Studio could not release the local model. Try again.".into());
                }
            }
        }
        self.0
            .operations
            .lock()
            .expect("Studio operations poisoned")
            .remove(conversation);
        Ok(())
    }
    pub(crate) fn guard(
        &self,
        native: Arc<dyn ProviderFactory>,
        conversation: String,
        provider: &ProviderSpec,
    ) -> Arc<dyn ProviderFactory> {
        Arc::new(ProtectedNative {
            native,
            studio: self.clone(),
            conversation,
            api_models: provider
                .models
                .iter()
                .map(|model| {
                    (
                        model.id.clone(),
                        model
                            .api_model_id
                            .clone()
                            .unwrap_or_else(|| model.id.clone()),
                    )
                })
                .collect(),
        })
    }
}
fn native_models(rows: Vec<CatalogModel>) -> Result<Vec<ModelSpec>, String> {
    let mut models: Vec<ModelSpec> = Vec::new();
    for row in rows {
        let reasoning = row.reasoning;
        if row.id.trim().is_empty()
            || row.api_model.trim().is_empty()
            || models.iter().any(|model| model.id == row.id)
        {
            return Err("Studio local catalog model identity is invalid.".into());
        }
        if (!reasoning.thinking && (reasoning.toggle || !reasoning.levels.is_empty()))
            || reasoning.levels.iter().any(|level| {
                !["none", "minimal", "low", "medium", "high", "xhigh", "max"]
                    .contains(&level.as_str())
            })
        {
            return Err("Studio local catalog reasoning controls are invalid.".into());
        }
        let mut model = ModelSpec::new(row.id);
        model.name = Some(row.name);
        model.api_model_id = Some(row.api_model);
        model.capabilities.thinking = reasoning.thinking;
        model.capabilities.vision = row.supports_vision;
        model.context_window = row.context_length.map(std::num::NonZeroU64::get);
        model.thinking_toggle = reasoning.toggle;
        model.preserve_thinking_default = reasoning.preserve;
        if let Some(preserve) = reasoning.preserve {
            model
                .body_params
                .insert("preserve_thinking".into(), json!(preserve));
        }
        model.thinking_level_map = (!reasoning.levels.is_empty()).then(|| {
            ThinkingLevelMap::from_effort_values(reasoning.levels.iter().map(String::as_str))
        });
        models.push(model);
    }
    Ok(models)
}
/// Studio sends `{"detail": "..."}` or `{"detail": {"message": "..."}}`.
async fn failure(response: reqwest::Response) -> StudioError {
    let status = response.status().as_u16();
    let detail = response
        .json::<serde_json::Value>()
        .await
        .ok()
        .and_then(|body| {
            let detail = body.get("detail")?;
            detail
                .as_str()
                .or_else(|| detail.get("message")?.as_str())
                .map(str::trim)
                .filter(|message| !message.is_empty())
                .map(|message| message.chars().take(500).collect::<String>())
        });
    let message = match (status, detail) {
        (401 | 403, _) => "Studio local authentication failed; reconnect Studio.".into(),
        (_, Some(detail)) => detail,
        (409, None) => "Studio is busy with another task. Retry when it finishes.".into(),
        (_, None) => "Studio local is unavailable; retry when serving is available.".into(),
    };
    StudioError {
        busy: status == 409,
        message,
    }
}
struct ProtectedNative {
    native: Arc<dyn ProviderFactory>,
    studio: StudioLocal,
    conversation: String,
    api_models: HashMap<String, String>,
}
#[async_trait::async_trait]
impl ProviderFactory for ProtectedNative {
    async fn discover(&self) -> mimir_types::Result<Vec<ModelDescriptor>> {
        self.native.discover().await
    }
    async fn start(
        &self,
        request: CompletionRequest,
        context: InvocationContext,
    ) -> mimir_types::Result<CompletionStream> {
        let unavailable = || {
            mimir_types::MimirError::Provider(
                "The local model is not loaded for this request. Try again.".into(),
            )
        };
        let operation = self
            .studio
            .protection(&self.conversation)
            .ok_or_else(unavailable)?;
        if !operation.protected
            || operation.model_id != request.model
            || self.api_models.get(&request.model) != Some(&operation.api_model)
        {
            return Err(unavailable());
        }
        {
            let mut inferences = operation
                .inferences
                .lock()
                .expect("Studio inferences poisoned");
            if !inferences.accepting {
                return Err(unavailable());
            }
            inferences.starting += 1;
        }
        let _start = InferenceStart(operation.inferences.clone());
        let stream = self.native.start(request, context).await?;
        let settlement = stream.settlement().ok_or_else(|| {
            mimir_types::MimirError::Provider(
                "This local model connection cannot report when it finishes.".into(),
            )
        })?;
        let cancel = stream.cancellation_token().ok_or_else(|| {
            mimir_types::MimirError::Provider(
                "This local model connection cannot be stopped.".into(),
            )
        })?;
        let mut inferences = operation
            .inferences
            .lock()
            .expect("Studio inferences poisoned");
        if !inferences.accepting {
            cancel.cancel();
        }
        inferences.transports.push((cancel, settlement));
        drop(inferences);
        Ok(stream)
    }
}

impl super::RuntimeHost {
    pub(crate) async fn prepare_studio_selection(
        &self,
        config: &mut crate::session::SessionConfig,
    ) -> Result<Vec<mimir_provider::catalog::ProviderRegistration>, String> {
        self.refresh_studio_catalog(config).await?;
        let (credentials, _) = self.config_store().load_auth();
        crate::llm::connection::prepare_session_catalog(
            config,
            self.model_catalog().clone(),
            &credentials,
            None,
            self.studio(),
        )
        .await
        .map_err(|_| {
            "Selected Studio local model cannot be configured. Refresh models, then retry.".into()
        })
    }

    /// When Studio's catalog fails, list every other provider rather than failing the whole picker.
    pub(crate) async fn refresh_studio_catalog_or_omit(
        &self,
        config: &mut crate::session::SessionConfig,
    ) {
        if let Err(error) = self.refresh_studio_catalog(config).await {
            tracing::warn!(%error, "Studio local models are unavailable");
            config.custom_providers.remove(PROVIDER);
        }
    }

    pub(crate) async fn refresh_studio_catalog(
        &self,
        config: &mut crate::session::SessionConfig,
    ) -> Result<(), String> {
        if let Some(studio) = self.studio() {
            config
                .custom_providers
                .insert(PROVIDER.into(), studio.catalog().await?);
        } else {
            config.custom_providers.remove(PROVIDER);
        }
        Ok(())
    }
}
