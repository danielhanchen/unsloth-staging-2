// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{AgentTraceRecorder, Arc};

type ModelCatalogSource = Arc<std::sync::RwLock<mimir_provider::catalog::ModelProviderCatalog>>;

pub(super) fn model_catalog_source(session: &crate::session::SessionConfig) -> ModelCatalogSource {
    Arc::new(std::sync::RwLock::new(session.model_catalog.0.clone()))
}

pub(super) fn model_runtime_service(
    session: &crate::session::SessionConfig,
    catalog_source: ModelCatalogSource,
    memory: Arc<mimir_memory::JsonlSessionStore>,
    trace: Option<AgentTraceRecorder>,
) -> mimir_plugin::ModelRuntimeService {
    let descriptor_catalog = Arc::clone(&catalog_source);
    let inference_catalog = catalog_source;
    let workspace = session.cwd.clone();
    let workspace_id = workspace.display().to_string();
    let session_id = session.id.clone();
    mimir_plugin::ModelRuntimeService::dynamic(
        move || {
            descriptor_catalog
                .read()
                .expect("model catalog source poisoned")
                .models()
                .into_iter()
                .map(|entry| {
                    let capabilities = entry.model.capabilities;
                    mimir_plugin::ModelDescriptor {
                        id: entry.id,
                        name: entry.model.name,
                        context_window: entry.model.context_window,
                        max_output_tokens: entry.model.max_output_tokens,
                        capabilities: mimir_plugin::ModelCapabilities {
                            streaming: capabilities.streaming,
                            tool_use: capabilities.tool_use,
                            vision: capabilities.vision,
                            thinking: capabilities.thinking,
                            system_prompt: capabilities.system_prompt,
                            caching: capabilities.caching,
                        },
                    }
                })
                .collect()
        },
        move |request, context| {
            let catalog = inference_catalog
                .read()
                .expect("model catalog source poisoned")
                .clone();
            let trace = trace.clone();
            let workspace = workspace.clone();
            let workspace_id = workspace_id.clone();
            let session_id = session_id.clone();
            let memory = Arc::clone(&memory);
            async move {
                let qualified_model = request.model.clone();
                let mut request = crate::agent::guest_interception_codec::apply_model_request(
                    mimir_provider::CompletionRequest::new(&qualified_model),
                    request,
                )
                .map_err(model_runtime_failure)?;
                request.model.clone_from(&qualified_model);
                if let Some(trace) = trace {
                    trace.record_plugin_model_request(
                        &context.plugin_id,
                        &context.activation_id,
                        &context.operation_id,
                        &request,
                    );
                }
                let conversation_revision = current_revision(&memory, &session_id).await;
                let inference = catalog
                    .infer(
                        &qualified_model,
                        request,
                        mimir_provider::catalog::InvocationContext {
                            workspace,
                            workspace_id,
                            session_id: Some(session_id),
                            conversation_revision,
                            operation_id: context.operation_id,
                            deadline: context.deadline,
                            cancellation: context.cancellation,
                        },
                    )
                    .await
                    .map_err(model_runtime_provider_error)?;
                Ok(catalog_model_event_stream(inference))
            }
        },
    )
}

async fn current_revision(
    memory: &mimir_memory::JsonlSessionStore,
    session_id: &str,
) -> Option<u64> {
    let target = memory.active_leaf_target(session_id).await.ok()?;
    memory
        .project_session(session_id, target)
        .await
        .ok()
        .map(|projection| projection.generation)
}

fn catalog_model_event_stream(
    inference: mimir_provider::CompletionStream,
) -> mimir_plugin::ModelEventStream {
    // One retained owner drives transport, so no detached pump survives cancellation or recovery.
    let inference = Arc::new(tokio::sync::Mutex::new(Some(inference)));
    let cleanup = Arc::clone(&inference);
    mimir_plugin::ModelEventStream::new(move || {
        let inference = Arc::clone(&inference);
        async move {
            let mut slot = inference.lock().await;
            let stream = slot.as_mut()?;
            if let Some(event) = stream.recv().await {
                return Some(
                    crate::agent::guest_interception_codec::stream_event_to_wit(&event)
                        .unwrap_or_else(|_| {
                            mimir_plugin::agent_types::ModelStreamEvent::Error(
                                model_runtime_failure("provider stream conversion failed"),
                            )
                        }),
                );
            }
            let outcome = stream.finish().await;
            slot.take();
            Some(model_completion_event(outcome))
        }
    })
    .with_cleanup(move || async move {
        let mut slot = cleanup.lock().await;
        if let Some(stream) = slot.as_mut() {
            stream.cancel();
            stream.finish().await;
        }
        slot.take();
    })
}

fn model_completion_event(
    outcome: mimir_provider::CompletionOutcome,
) -> mimir_plugin::agent_types::ModelStreamEvent {
    match outcome.terminal {
        mimir_provider::CompletionTerminal::End(reason) => {
            crate::agent::guest_interception_codec::stream_event_to_wit(
                &mimir_types::StreamEvent::MessageDelta {
                    stop_reason: Some(reason),
                    usage: outcome.usage,
                },
            )
            .unwrap_or_else(|_| {
                mimir_plugin::agent_types::ModelStreamEvent::Error(model_runtime_failure(
                    "provider completion conversion failed",
                ))
            })
        }
        mimir_provider::CompletionTerminal::Cancelled => {
            mimir_plugin::agent_types::ModelStreamEvent::Error(model_runtime_failure(
                "provider request was cancelled",
            ))
        }
        mimir_provider::CompletionTerminal::Deadline => {
            mimir_plugin::agent_types::ModelStreamEvent::Error(model_runtime_failure(
                "provider request deadline expired",
            ))
        }
        mimir_provider::CompletionTerminal::Failed(failure) => {
            mimir_plugin::agent_types::ModelStreamEvent::Error(model_runtime_classified_failure(
                &failure,
            ))
        }
    }
}

pub(super) fn model_runtime_failure(
    message: impl Into<String>,
) -> mimir_plugin::agent_types::ProviderFailure {
    mimir_plugin::agent_types::ProviderFailure {
        kind: mimir_plugin::agent_types::ProviderFailureKind::Fatal,
        message: message.into(),
        retry_after_ms: None,
    }
}

pub(super) fn model_runtime_provider_error(
    error: mimir_types::MimirError,
) -> mimir_plugin::agent_types::ProviderFailure {
    if error.is_context_limit() {
        return mimir_plugin::agent_types::ProviderFailure {
            kind: mimir_plugin::agent_types::ProviderFailureKind::ContextOverflow,
            message: "model context window exceeded".to_string(),
            retry_after_ms: None,
        };
    }
    if error.is_retryable() {
        return mimir_plugin::agent_types::ProviderFailure {
            kind: mimir_plugin::agent_types::ProviderFailureKind::Retryable,
            message: "provider request temporarily failed".to_string(),
            retry_after_ms: error
                .retry_after()
                .map(|duration| u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)),
        };
    }

    match error {
        mimir_types::MimirError::ProviderStream { failure } => {
            model_runtime_classified_failure(&failure)
        }
        mimir_types::MimirError::Auth(_) => model_runtime_failure("provider authentication failed"),
        mimir_types::MimirError::Cancelled => {
            model_runtime_failure("provider request was cancelled")
        }
        _ => model_runtime_failure("provider request failed"),
    }
}

pub(super) fn model_runtime_classified_failure(
    failure: &mimir_types::ProviderFailure,
) -> mimir_plugin::agent_types::ProviderFailure {
    let (kind, message) = if failure.is_retryable() {
        (
            mimir_plugin::agent_types::ProviderFailureKind::Retryable,
            "provider stream temporarily failed",
        )
    } else if failure.is_context_overflow() {
        (
            mimir_plugin::agent_types::ProviderFailureKind::ContextOverflow,
            "model context window exceeded",
        )
    } else {
        (
            mimir_plugin::agent_types::ProviderFailureKind::Fatal,
            "provider stream failed",
        )
    };
    mimir_plugin::agent_types::ProviderFailure {
        kind,
        message: message.to_string(),
        retry_after_ms: failure
            .retry_after()
            .map(|duration| u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)),
    }
}

struct GuestCatalogFactory {
    models: std::sync::RwLock<Vec<mimir_provider::catalog::ModelDescriptor>>,
    provider: mimir_plugin::GuestProvider,
}

#[async_trait::async_trait]
impl mimir_provider::catalog::ProviderFactory for GuestCatalogFactory {
    async fn discover(&self) -> mimir_types::Result<Vec<mimir_provider::catalog::ModelDescriptor>> {
        Ok(self
            .models
            .read()
            .expect("guest model metadata lock poisoned")
            .clone())
    }

    async fn start(
        &self,
        request: mimir_provider::CompletionRequest,
        context: mimir_provider::catalog::InvocationContext,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        let request = crate::agent::guest_interception_codec::model_request_to_wit(&request)
            .map_err(mimir_types::MimirError::Provider)?;
        let cancellation = context.cancellation.clone();
        let execution = self
            .provider
            .infer(
                request,
                mimir_plugin::ProviderCallContext {
                    workspace_id: context.workspace_id,
                    session_id: context.session_id,
                    conversation_revision: context.conversation_revision,
                    operation_id: context.operation_id,
                    deadline: context.deadline,
                    cancellation: context.cancellation,
                },
            )
            .await
            .map_err(mimir_types::MimirError::Provider)?;
        let (events, receiver) = tokio::sync::mpsc::channel(64);
        let (stream, completion) =
            mimir_provider::CompletionStream::pending(receiver, cancellation);
        tokio::spawn(async move {
            let mut source = execution.events;
            while let Some(event) = source.recv().await {
                let event =
                    match crate::agent::guest_interception_codec::stream_event_from_wit(event) {
                        Ok(event) => event,
                        Err(error) => {
                            completion.finish(mimir_provider::CompletionOutcome {
                                terminal: mimir_provider::CompletionTerminal::Failed(
                                    mimir_types::ProviderFailure::fatal(error, None),
                                ),
                                usage: None,
                            });
                            return;
                        }
                    };
                if events.send(event).await.is_err() {
                    return;
                }
            }
            let Ok(outcome) = execution.outcome.await else {
                completion.finish(mimir_provider::CompletionOutcome {
                    terminal: mimir_provider::CompletionTerminal::Failed(
                        mimir_types::ProviderFailure::fatal(
                            "guest provider dropped its outcome",
                            None,
                        ),
                    ),
                    usage: None,
                });
                return;
            };
            let usage = outcome
                .usage
                .map(crate::agent::guest_interception_codec::usage_from_wit)
                .transpose();
            let terminal = match outcome.terminal {
                mimir_plugin::ModelTerminal::End(reason) => {
                    mimir_provider::CompletionTerminal::End(
                        crate::agent::guest_interception_codec::stop_reason_from_wit(reason),
                    )
                }
                mimir_plugin::ModelTerminal::Cancelled => {
                    mimir_provider::CompletionTerminal::Cancelled
                }
                mimir_plugin::ModelTerminal::Deadline => {
                    mimir_provider::CompletionTerminal::Deadline
                }
                mimir_plugin::ModelTerminal::Failed(failure) => {
                    match crate::agent::guest_interception_codec::stream_event_from_wit(
                        mimir_plugin::agent_types::ModelStreamEvent::Error(failure),
                    ) {
                        Ok(mimir_types::StreamEvent::Error { failure }) => {
                            mimir_provider::CompletionTerminal::Failed(failure)
                        }
                        Ok(_) => unreachable!(),
                        Err(error) => mimir_provider::CompletionTerminal::Failed(
                            mimir_types::ProviderFailure::fatal(error, None),
                        ),
                    }
                }
            };
            completion.finish(match usage {
                Ok(usage) => mimir_provider::CompletionOutcome { terminal, usage },
                Err(error) => mimir_provider::CompletionOutcome {
                    terminal: mimir_provider::CompletionTerminal::Failed(
                        mimir_types::ProviderFailure::fatal(error, None),
                    ),
                    usage: None,
                },
            });
        });
        Ok(stream)
    }
}
#[derive(Clone)]
struct NativeCatalogFactory {
    provider: mimir_provider::registry::ProviderSpec,
}

#[async_trait::async_trait]
impl mimir_provider::catalog::ProviderFactory for NativeCatalogFactory {
    fn preserves_execution_of(
        &self,
        previous: &dyn mimir_provider::catalog::ProviderFactory,
    ) -> bool {
        let Some(previous) = (previous as &dyn std::any::Any).downcast_ref::<Self>() else {
            return false;
        };
        let mut spec = previous.provider.clone();
        spec.name.clone_from(&self.provider.name);
        for (old, new) in Arc::make_mut(&mut spec.models)
            .iter_mut()
            .zip(self.provider.models.iter())
        {
            old.name.clone_from(&new.name);
        }
        spec == self.provider
    }

    fn display_name(&self) -> Option<&str> {
        Some(&self.provider.name)
    }

    async fn discover(&self) -> mimir_types::Result<Vec<mimir_provider::catalog::ModelDescriptor>> {
        Ok(self
            .provider
            .models
            .iter()
            .map(|model| {
                native_model_descriptor(
                    model,
                    self.provider.effective_cache_hints(
                        model.api_format.unwrap_or(self.provider.api_format),
                    ),
                )
            })
            .collect())
    }

    async fn start(
        &self,
        request: mimir_provider::CompletionRequest,
        context: mimir_provider::catalog::InvocationContext,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        let spec = &self.provider;
        let registry = mimir_provider::registry::ProviderRegistry::with_configured([spec.clone()]);
        let qualified_local_model = format!("{}/{}", spec.id, request.model);
        let resolved = registry.resolve_model(
            &spec.id,
            &qualified_local_model,
            &mimir_provider::registry::AuthStore::environment(),
        )?;
        let descriptor = native_model_descriptor(&resolved.model, resolved.cache_hints);
        let provider = Arc::from(mimir_provider::registry::ProviderRegistry::build_provider(
            &resolved,
        ));
        mimir_provider::catalog::NativeProviderFactory::from_models(vec![(descriptor, provider)])
            .start(request, context)
            .await
    }
}

fn native_model_descriptor(
    model: &mimir_provider::registry::ModelSpec,
    cache_hints: mimir_provider::ProviderCacheHintPolicy,
) -> mimir_provider::catalog::ModelDescriptor {
    mimir_provider::catalog::ModelDescriptor {
        id: model.id.clone(),
        name: model.name.clone(),
        context_window: model.context_window,
        context_window_measured: model.context_window_measured,
        max_output_tokens: model.max_output_tokens,
        capabilities: model.capabilities,
        thinking_level_map: model.thinking_level_map.clone(),
        thinking_toggle: model.thinking_toggle,
        cache_hints,
    }
}

pub(super) fn provider_catalog_service(
    catalog: mimir_provider::catalog::ModelProviderCatalog,
) -> mimir_plugin::ProviderCatalogService {
    let native_catalog = catalog.clone();
    mimir_plugin::ProviderCatalogService::with_native(
        move |plugin_id, activation_id, provider_id, models, provider| {
            let catalog = catalog.clone();
            async move {
                let models = models.into_iter().map(provider_model_from_wit).collect();
                let factory = Arc::new(GuestCatalogFactory {
                    models: std::sync::RwLock::new(models),
                    provider,
                });
                let registration = catalog
                    .register(
                        format!("{plugin_id}:{activation_id}"),
                        provider_id,
                        factory.clone(),
                    )
                    .await
                    .map_err(|error| error.to_string())?;
                let generation = registration.generation();
                let registration = Arc::new(tokio::sync::Mutex::new(Some(registration)));
                let replacement = Arc::clone(&registration);
                Ok(mimir_plugin::ProviderContributionRegistration::new(
                    generation,
                    move |next| {
                        let factory = Arc::clone(&factory);
                        let registration = Arc::clone(&replacement);
                        async move {
                            let models: Vec<_> =
                                next.into_iter().map(provider_model_from_wit).collect();
                            let registration = registration.lock().await;
                            let registration = registration
                                .as_ref()
                                .ok_or_else(|| "provider registration is closed".to_string())?;
                            // Hold the lock across both updates so discovery's source and publication stay coherent.
                            let mut source = factory
                                .models
                                .write()
                                .expect("guest model metadata lock poisoned");
                            registration
                                .replace_models(models.clone())
                                .map_err(|error| error.to_string())?;
                            *source = models;
                            Ok(())
                        }
                    },
                    move || async move {
                        if let Some(registration) = registration.lock().await.take() {
                            registration
                                .retire()
                                .await
                                .map_err(|error| error.to_string())?;
                        }
                        Ok(())
                    },
                ))
            }
        },
        move |plugin_id, activation_id, provider_id, provider| {
            let catalog = native_catalog.clone();
            async move {
                register_native_provider(
                    catalog,
                    format!("{plugin_id}:{activation_id}"),
                    provider_id,
                    provider,
                )
                .await
            }
        },
    )
}
async fn register_native_provider(
    catalog: mimir_provider::catalog::ModelProviderCatalog,
    owner: String,
    provider_id: String,
    provider: mimir_plugin::provider_catalog::NativeProvider,
) -> Result<mimir_plugin::ProviderContributionRegistration, String> {
    let provider = native_provider_from_wit(provider_id.clone(), provider)?;
    let registration = catalog
        .register(
            owner,
            provider_id.clone(),
            Arc::new(NativeCatalogFactory { provider }),
        )
        .await
        .map_err(|error| error.to_string())?;
    let generation = registration.generation();
    let registration = Arc::new(tokio::sync::Mutex::new(Some(registration)));
    let replacement = Arc::clone(&registration);
    Ok(mimir_plugin::ProviderContributionRegistration::new_native(
        generation,
        move |next| {
            let next_provider = native_provider_from_wit(provider_id.clone(), next);
            let registration = Arc::clone(&replacement);
            async move {
                let next_provider = next_provider?;
                registration
                    .lock()
                    .await
                    .as_ref()
                    .ok_or_else(|| "provider registration is closed".to_string())?
                    .replace_factory(Arc::new(NativeCatalogFactory {
                        provider: next_provider,
                    }))
                    .await
                    .map(|_| ())
                    .map_err(|error| error.to_string())
            }
        },
        move || async move {
            if let Some(registration) = registration.lock().await.take() {
                registration
                    .retire()
                    .await
                    .map_err(|error| error.to_string())?;
            }
            Ok(())
        },
    ))
}

fn native_provider_from_wit(
    provider_id: String,
    provider: mimir_plugin::provider_catalog::NativeProvider,
) -> Result<mimir_provider::registry::ProviderSpec, String> {
    use mimir_provider::registry::{ApiFormat, AuthRequirement, CredentialKind, HeaderSpec};
    let api_format = match provider.api_format {
        mimir_plugin::provider_catalog::NativeApiFormat::AnthropicMessages => {
            ApiFormat::AnthropicMessages
        }
        mimir_plugin::provider_catalog::NativeApiFormat::OpenaiChatCompletions => {
            ApiFormat::OpenAiChatCompletions
        }
        mimir_plugin::provider_catalog::NativeApiFormat::OpenaiResponses => {
            ApiFormat::OpenAiResponses
        }
        mimir_plugin::provider_catalog::NativeApiFormat::GoogleGenerativeAi => {
            ApiFormat::GoogleGenerativeAi
        }
    };
    let base_url = provider.base_url.trim();
    if base_url.is_empty() {
        return Err("native provider base URL must not be empty".into());
    }
    let base_url = if api_format == ApiFormat::OpenAiChatCompletions {
        mimir_provider::registry::normalize_openai_chat_base_url(base_url)
            .map_err(|error| error.to_string())?
    } else {
        base_url.trim_end_matches('/').to_string()
    };
    let env_keys = provider.api_key_env.into_iter().collect::<Vec<_>>();
    Ok(mimir_provider::registry::ProviderSpec {
        id: provider_id.clone(),
        name: if provider.name.trim().is_empty() {
            provider_id
        } else {
            provider.name
        },
        base_url,
        api_format,
        credential_kind: CredentialKind::ApiKey,
        auth: if env_keys.is_empty() {
            AuthRequirement::None
        } else {
            AuthRequirement::Required
        },
        env_keys,
        headers: provider
            .headers
            .into_iter()
            .map(|header| HeaderSpec {
                name: header.name,
                value: header.value,
            })
            .collect(),
        cache_hints: provider.cache_hints.map_or_else(
            || api_format.default_cache_hint_policy(),
            cache_hint_policy_from_wit,
        ),
        cache_hints_configured: provider.cache_hints.is_some(),
        default_model: provider
            .models
            .first()
            .map_or_else(String::new, |model| model.descriptor.id.clone()),
        models: provider
            .models
            .into_iter()
            .map(native_model_from_wit)
            .collect::<Result<Vec<_>, _>>()?
            .into(),
    })
}

fn cache_hint_policy_from_wit(
    hints: mimir_plugin::provider_catalog::NativeCacheHints,
) -> mimir_provider::ProviderCacheHintPolicy {
    let enabled = hints.enabled;
    mimir_provider::ProviderCacheHintPolicy {
        enabled,
        prompt_cache_key: enabled && hints.prompt_cache_key,
        session_id: enabled && hints.session_id,
        system_cache_control: enabled && hints.system_cache_control,
        local_cache_prompt: enabled && hints.local_cache_prompt,
        prompt_cache_breakpoint: enabled && hints.prompt_cache_breakpoint,
    }
}

fn native_model_from_wit(
    model: mimir_plugin::provider_catalog::NativeModel,
) -> Result<mimir_provider::registry::ModelSpec, String> {
    use mimir_provider::registry::{
        HeaderSpec, ReasoningEffort, ThinkingLevelMap, ThinkingLevelValue,
    };
    let descriptor = model.descriptor;
    let mut levels = [None, None, None, None, None, None, None];
    let has_levels = !model.thinking_levels.is_empty();
    for level in model.thinking_levels {
        let index = match level.effort {
            mimir_plugin::provider_catalog::ReasoningEffort::Off => 0,
            mimir_plugin::provider_catalog::ReasoningEffort::Minimal => 1,
            mimir_plugin::provider_catalog::ReasoningEffort::Low => 2,
            mimir_plugin::provider_catalog::ReasoningEffort::Medium => 3,
            mimir_plugin::provider_catalog::ReasoningEffort::High => 4,
            mimir_plugin::provider_catalog::ReasoningEffort::XHigh => 5,
            mimir_plugin::provider_catalog::ReasoningEffort::Max => 6,
        };
        levels[index] = level.value.map(ThinkingLevelValue::label);
    }
    let body_params = crate::agent::guest_interception_codec::json_from_wit(model.body_params)?;
    let serde_json::Value::Object(body_params) = body_params else {
        return Err("native model body parameters must be a JSON object".into());
    };
    Ok(mimir_provider::registry::ModelSpec {
        preserve_thinking_default: None,
        id: descriptor.id,
        name: descriptor.name,
        api_model_id: model.api_model_id,
        catalog_model_id: None,
        api_format: None,
        context_window: descriptor.context_window,
        context_window_measured: false,
        max_output_tokens: descriptor.max_output_tokens,
        input_modalities: None,
        capabilities: mimir_provider::ProviderCapabilities {
            streaming: descriptor.capabilities.streaming,
            tool_use: descriptor.capabilities.tool_use,
            vision: descriptor.capabilities.vision,
            thinking: descriptor.capabilities.thinking,
            system_prompt: descriptor.capabilities.system_prompt,
            caching: descriptor.capabilities.caching,
        },
        thinking_level_map: has_levels.then(|| {
            ThinkingLevelMap::new(
                levels[ReasoningEffort::Off as usize].clone(),
                levels[ReasoningEffort::Minimal as usize].clone(),
                levels[ReasoningEffort::Low as usize].clone(),
                levels[ReasoningEffort::Medium as usize].clone(),
                levels[ReasoningEffort::High as usize].clone(),
                levels[ReasoningEffort::XHigh as usize].clone(),
                levels[ReasoningEffort::Max as usize].clone(),
            )
        }),
        thinking_toggle: model.thinking_toggle,
        headers: model
            .headers
            .into_iter()
            .map(|header| HeaderSpec {
                name: header.name,
                value: header.value,
            })
            .collect(),
        body_params,
    })
}

fn provider_model_from_wit(
    model: mimir_plugin::provider_catalog::Model,
) -> mimir_provider::catalog::ModelDescriptor {
    mimir_provider::catalog::ModelDescriptor {
        id: model.id,
        name: model.name,
        context_window: model.context_window,
        context_window_measured: false,
        max_output_tokens: model.max_output_tokens,
        capabilities: mimir_provider::ProviderCapabilities {
            streaming: model.capabilities.streaming,
            tool_use: model.capabilities.tool_use,
            vision: model.capabilities.vision,
            thinking: model.capabilities.thinking,
            system_prompt: model.capabilities.system_prompt,
            caching: model.capabilities.caching,
        },
        thinking_level_map: None,
        thinking_toggle: false,
        cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
    }
}
